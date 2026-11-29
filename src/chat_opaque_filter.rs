//! High-performance, zero-dependency generic Rust filter that converts any
//! semi-translucent chat background into a high-contrast opaque backdrop for
//! OCR (including CJK/non-Latin scripts) and frame diff detection.
//!
//! # Pipeline Integration Example
//! ```rust,ignore
//! use chat_opaque_filter::{ChatOpaqueFilter, FilterConfig};
//!
//! let mut filter = ChatOpaqueFilter::new(FilterConfig::default());
//! let polarity = filter.filter_bgra_in_place(&mut frame_bgra, width, height);
//! ```

use std::thread;

/// Backdrop polarity automatically detected for the current frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackdropPolarity {
    /// Dark translucent backdrop -> filled with opaque black (`#000000`).
    Dark,
    /// Light/frosted translucent backdrop -> filled with opaque white (`#FFFFFF`).
    Light,
}

/// Input pixel buffer channel layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum PixelFormat {
    Rgb,
    Rgba,
    Bgra,
}

/// Configuration for the generic chat filter.
///
/// `FilterConfig::default()` preserves the exact calibrated defaults. For a simple
/// single-slider UI, use [`FilterConfig::with_intensity`].
#[derive(Debug, Clone)]
pub struct FilterConfig {
    /// Strong per-channel local contrast (`|pixel - local_blur|`) for text stroke cores.
    /// Higher values remove more background noise; lower values keep fainter text.
    pub text_strong_threshold: i32,
    /// Soft local contrast used to preserve anti-aliasing around strong strokes
    /// (essential to avoid eroding Japanese, Korean, and Chinese glyphs).
    pub text_soft_threshold: i32,
    /// Local background blur kernel ratio relative to `min(width, height)` (default `0.018`).
    pub blur_radius_scale: f32,
    /// Luminance cutoff separating `Dark` vs `Light` translucent backdrops (default `128`).
    pub backdrop_luma_split: i32,
    /// Optional manual backdrop polarity override; when `None`, auto-detects from median luma.
    pub override_polarity: Option<BackdropPolarity>,
    /// Optional explicit opaque RGB fill color; when `None`, auto-selects `#000000` or `#FFFFFF`.
    pub override_opaque_rgb: Option<[u8; 3]>,
    /// Enable horizontal word-cluster speckle suppression (default `true`).
    pub enable_speckle_filter: bool,
    /// Minimum pixel area fraction for a word cluster to survive speckle suppression.
    pub speckle_min_word_ratio: f32,
    /// Minimum peak global contrast (2nd highest per-channel delta from `bg_luma`) required for
    /// a word cluster outside contrasting bubbles to survive speckle suppression (default `68`).
    /// Eliminates attenuated background/3D-world text behind translucent chat panels without
    /// eroding thin CJK strokes or anti-aliasing. Set to `0` to disable.
    pub min_cluster_fg_contrast: i32,
    /// Discard ultra-thin text slivers (`<= 2` ds px tall) clipped at the top or bottom border
    /// of the capture region (default `true`).
    pub drop_clipped_edge_slivers: bool,
    /// Enable opaque speech-bubble detection (default `true`).
    /// Disabling on bubble-less chats (e.g., LoL, WoW, RS3) further reduces latency.
    pub enable_bubbles: bool,
    /// Maximum per-channel tolerance relative to the seed pixel when growing a speech bubble.
    pub bubble_color_tolerance: i32,
    /// Maximum allowed per-channel standard deviation inside a uniform UI bubble fill.
    pub max_bubble_color_std: f32,
    /// Minimum directional luminance separation from `bg_luma` required for border-touching
    /// speech bubble candidates (`bubble_luma >= bg_luma + delta` on dark backdrops,
    /// `<= bg_luma - delta` on light; default `18`). Prevents dark/shadowed background patches
    /// at the crop edges from being misclassified as bubbles while preserving interior dark-grey
    /// bubbles even over brighter translucent scenes.
    pub min_bubble_luma_delta: i32,
    /// Minimum bounding-box fill ratio to accept a compact speech bubble (default `0.58`).
    pub min_bubble_fill_ratio: f32,
    /// Minimum area fraction (`width * height`) to accept an opaque bubble or highlight banner.
    pub min_bubble_ratio: f32,
    /// Maximum area fraction to avoid classifying the entire background as a bubble.
    pub max_bubble_ratio: f32,
    /// Enable horizontal highlight/megaphone banner detection (default `true`).
    pub enable_banners: bool,
    /// Enable large non-text UI block preservation (stickers/emojis) (default `true`).
    pub enable_stickers: bool,
    /// Minimum area fraction to preserve large non-text UI blocks (stickers/emojis).
    pub min_sticker_ratio: f32,
    /// Pixel count above which the `1/2x` auxiliary grid is enabled (default `300_000`).
    /// Set to `usize::MAX` for full `1x` precision or `0` to always use `1/2x`.
    pub downsample_pixel_threshold: usize,
    /// Optional cap on worker threads used by `std::thread::scope` (`None` = auto, clamped to 1..=8).
    pub max_threads: Option<usize>,
}

impl Default for FilterConfig {
    fn default() -> Self {
        Self {
            text_strong_threshold: 36,
            text_soft_threshold: 12,
            blur_radius_scale: 0.018,
            backdrop_luma_split: 128,
            override_polarity: None,
            override_opaque_rgb: None,
            enable_speckle_filter: true,
            speckle_min_word_ratio: 0.00004,
            min_cluster_fg_contrast: 68,
            drop_clipped_edge_slivers: true,
            enable_bubbles: true,
            bubble_color_tolerance: 6,
            max_bubble_color_std: 3.0,
            min_bubble_luma_delta: 18,
            min_bubble_fill_ratio: 0.58,
            min_bubble_ratio: 0.0012,
            max_bubble_ratio: 0.25,
            enable_banners: true,
            enable_stickers: true,
            min_sticker_ratio: 0.005,
            downsample_pixel_threshold: 300_000,
            max_threads: None,
        }
    }
}

impl FilterConfig {
    /// Builds a config scaled by a single normalized `intensity` knob in `0.0..=1.0`:
    /// - `0.5` -> exact [`FilterConfig::default()`] values.
    /// - `< 0.5` -> gentler (keeps fainter text and softer edges).
    /// - `> 0.5` -> more aggressive (cleans busier 2D/3D backgrounds).
    #[allow(dead_code)]
    pub fn with_intensity(intensity: f32) -> Self {
        let t = intensity.clamp(0.0, 1.0);
        let lerp2 = |a: f32, b: f32, c: f32| {
            if t <= 0.5 { a + (t / 0.5) * (b - a) } else { b + ((t - 0.5) / 0.5) * (c - b) }
        };
        Self {
            text_strong_threshold: lerp2(22.0, 36.0, 64.0).round() as i32,
            text_soft_threshold: lerp2(8.0, 12.0, 22.0).round() as i32,
            speckle_min_word_ratio: lerp2(0.00002, 0.00004, 0.00010),
            min_cluster_fg_contrast: lerp2(45.0, 68.0, 96.0).round() as i32,
            ..Self::default()
        }
    }
}

#[derive(Default)]
struct Scratch {
    width: usize,
    height: usize,
    ds_w: usize,
    ds_h: usize,
    flags_1x: Vec<u8>,
    ring_1x: Vec<u8>,
    ds_rgb: Vec<u8>,
    ds_blur_tmp: Vec<u8>,
    ds_blur: Vec<u8>,
    ds_tc_raw: Vec<u8>,
    ds_tc: Vec<u8>,
    ds_word_keep: Vec<u8>,
    ds_in_cb: Vec<u8>,
    ds_sec_strong: Vec<u8>,
    ds_global_fg: Vec<u8>,
    ds_dil_tmp: Vec<u8>,
    ds_dil_out: Vec<u8>, // aliased: speckle dil_out -> bubble near_text -> sticker dil_out -> dil_aa
    ds_bubble_mask: Vec<u8>,
    ds_coarse_mask: Vec<u8>,
    ds_visited: Vec<u8>, // aliased across disjoint DFS passes
    blur_acc_r: Vec<u32>,
    blur_acc_g: Vec<u32>,
    blur_acc_b: Vec<u32>,
    row_acc_ds: Vec<u16>,
    stack: Vec<(u16, u16)>,
    comp_coords: Vec<(u16, u16)>,
    sub_mask: Vec<u8>,
    sub_visited: Vec<u8>,
    pad_a: Vec<u8>,
    pad_b: Vec<u8>,
    pad_c: Vec<u8>,
    pad_acc: Vec<u16>,
}

impl Scratch {
    fn ensure(&mut self, width: usize, height: usize, dw: usize, dh: usize, threads: usize) {
        let ring_len = threads * 3 * width;
        if self.ring_1x.len() < ring_len {
            self.ring_1x.resize(ring_len, 0);
        }
        let n = width * height;
        if self.width == width
            && self.height == height
            && self.ds_w == dw
            && self.ds_h == dh
            && self.flags_1x.len() == n
        {
            return;
        }
        (self.width, self.height, self.ds_w, self.ds_h) = (width, height, dw, dh);
        let dn = dw * dh;
        self.flags_1x.resize(n, 0);
        for v in [&mut self.ds_rgb, &mut self.ds_blur_tmp, &mut self.ds_blur] {
            v.resize(dn * 3, 0);
        }
        for v in [
            &mut self.ds_tc_raw, &mut self.ds_tc, &mut self.ds_word_keep, &mut self.ds_in_cb,
            &mut self.ds_sec_strong, &mut self.ds_global_fg, &mut self.ds_dil_tmp,
            &mut self.ds_dil_out, &mut self.ds_bubble_mask, &mut self.ds_coarse_mask,
            &mut self.ds_visited,
        ] {
            v.resize(dn, 0);
        }
        for v in [&mut self.blur_acc_r, &mut self.blur_acc_g, &mut self.blur_acc_b] {
            v.resize(dw, 0);
        }
        self.row_acc_ds.resize(dw, 0);
    }
}

/// Reusable filter with pre-allocated scratch buffers (zero allocations per frame after warmup).
pub struct ChatOpaqueFilter {
    config: FilterConfig,
    num_threads: usize,
    s: Scratch,
}

impl ChatOpaqueFilter {
    pub fn new(config: FilterConfig) -> Self {
        let auto = thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 8);
        let num_threads = config.max_threads.unwrap_or(auto).max(1);
        Self { config, num_threads, s: Scratch::default() }
    }

    #[allow(dead_code)]
    pub fn config_mut(&mut self) -> &mut FilterConfig { &mut self.config }

    #[allow(dead_code)]
    pub fn filter_rgba_in_place(&mut self, data: &mut [u8], w: usize, h: usize) -> BackdropPolarity {
        self.filter_in_place(data, w, h, PixelFormat::Rgba)
    }

    #[allow(dead_code)]
    pub fn filter_bgra_in_place(&mut self, data: &mut [u8], w: usize, h: usize) -> BackdropPolarity {
        self.filter_in_place(data, w, h, PixelFormat::Bgra)
    }

    #[allow(dead_code)]
    pub fn filter_rgb_in_place(&mut self, data: &mut [u8], w: usize, h: usize) -> BackdropPolarity {
        self.filter_in_place(data, w, h, PixelFormat::Rgb)
    }

    /// Runs the full filter in-place and returns the detected backdrop polarity.
    pub fn filter_in_place(
        &mut self,
        data: &mut [u8],
        width: usize,
        height: usize,
        format: PixelFormat,
    ) -> BackdropPolarity {
        let stride = if format == PixelFormat::Rgb { 3 } else { 4 };
        let n = width.saturating_mul(height);
        let needed = n.saturating_mul(stride);
        if n == 0 || width > u16::MAX as usize || height > u16::MAX as usize || data.len() < needed {
            return BackdropPolarity::Dark;
        }
        let data = &mut data[..needed];

        let shift: usize = usize::from(n > self.config.downsample_pixel_threshold);
        let dw = (width + (1 << shift) - 1) >> shift;
        let dh = (height + (1 << shift) - 1) >> shift;
        let dn = dw * dh;
        let active_threads = self.config.max_threads.unwrap_or(self.num_threads).max(1);
        let threads = if n >= 200_000 { active_threads } else { 1 };
        let extract_threads = if dn >= 150_000 { threads } else { 1 };
        self.s.ensure(width, height, dw, dh, threads);

        // 1 + 2a. Fused ds extraction, histograms, and horizontal RGB box blur
        let blur_r = (((dw.min(dh) as f32 * self.config.blur_radius_scale) as usize).clamp(5, 11) | 1) / 2;
        let (hl, hr, hg, hb) = extract_and_hblur_parallel(
            data, &mut self.s.ds_rgb[..dn * 3], &mut self.s.ds_blur_tmp[..dn * 3],
            width, dw, dh, shift, blur_r, format, extract_threads,
        );

        let bg_luma = histogram_median(&hl, dn) as i32;
        let bg_med = [
            histogram_median(&hr, dn) as i32,
            histogram_median(&hg, dn) as i32,
            histogram_median(&hb, dn) as i32,
        ];
        let polarity = self.config.override_polarity.unwrap_or(
            if bg_luma < self.config.backdrop_luma_split {
                BackdropPolarity::Dark
            } else {
                BackdropPolarity::Light
            },
        );
        let is_dark_bg = polarity == BackdropPolarity::Dark;
        let opaque_rgb = self.config.override_opaque_rgb
            .unwrap_or(if is_dark_bg { [0, 0, 0] } else { [255, 255, 255] });

        // 2b. Vertical RGB box blur fused with ds_in_cb
        box_blur_rgb_vertical_and_cb(
            &self.s.ds_blur_tmp, &mut self.s.ds_blur, &mut self.s.ds_in_cb,
            &mut self.s.blur_acc_r, &mut self.s.blur_acc_g, &mut self.s.blur_acc_b,
            dw, dh, blur_r, is_dark_bg,
            (bg_luma + 55).max(135), (bg_luma + 65).max(165), (bg_luma - 55).min(120),
        );
        self.s.ds_bubble_mask[..dn].fill(0);
        self.s.ds_coarse_mask[..dn].fill(0);

        // 3. Multi-threaded 1x text hysteresis
        let band_ds_rows = dh.div_ceil(threads).max(1);
        let band_1x_rows = band_ds_rows << shift;
        let sec_strong_count = classify_parallel(
            data, &self.s.ds_blur, &self.s.ds_in_cb, &mut self.s.flags_1x,
            &mut self.s.ds_tc_raw, &mut self.s.ds_sec_strong,
            width, dw, shift, band_1x_rows, band_ds_rows,
            self.config.text_strong_threshold, self.config.text_soft_threshold,
            bg_luma, format, is_dark_bg, threads,
        );

        // 3b. Isolated-speckle & dim ghost-text suppression
        let has_text = if self.config.enable_speckle_filter {
            self.suppress_isolated_speckles_ds()
        } else {
            self.s.ds_word_keep[..dn].fill(1);
            self.s.ds_tc[..dn].copy_from_slice(&self.s.ds_tc_raw[..dn]);
            self.s.ds_tc_raw[..dn].iter().any(|&v| v != 0)
        };

        // 4, 4b, 5. Bubbles, highlight banners (requires >= 6 sec pixels), and stickers
        if self.config.enable_bubbles && has_text {
            self.detect_opaque_bubbles_ds(bg_med, bg_luma, is_dark_bg);
        }
        if self.config.enable_banners && sec_strong_count >= 6 {
            self.detect_highlight_banners_ds();
        }
        if self.config.enable_stickers {
            self.detect_stickers_ds(is_dark_bg, (bg_luma + 55).max(115), (bg_luma - 55).min(140));
        }
        if self.config.enable_bubbles || self.config.enable_banners {
            for (c, &b) in self.s.ds_coarse_mask[..dn].iter_mut().zip(&self.s.ds_bubble_mask[..dn]) {
                *c |= b;
            }
        }

        // 6. Anti-aliasing hysteresis radius on ds (reusing ds_dil_out as ds_dil_aa)
        if has_text {
            let ds_aa_r = if shift == 0 { (dw.min(dh) / 360).clamp(2, 3) } else { 1 };
            morph_box_row_major::<false>(
                &self.s.ds_tc, &mut self.s.ds_dil_tmp, &mut self.s.ds_dil_out,
                &mut self.s.row_acc_ds, dw, dh, ds_aa_r, ds_aa_r,
            );
        } else {
            self.s.ds_dil_out[..dn].fill(0);
        }

        // 7. Parallel in-place masking fused with 3x3 dilation via L1 ring buffer
        mask_fused_parallel(
            data, &self.s.flags_1x, &self.s.ds_word_keep, &self.s.ds_coarse_mask,
            &self.s.ds_dil_out, &mut self.s.ring_1x, width, height, dw, shift,
            band_1x_rows, opaque_rgb, format, threads,
        );
        polarity
    }

    fn suppress_isolated_speckles_ds(&mut self) -> bool {
        let (w, h) = (self.s.ds_w, self.s.ds_h);
        let n = w * h;
        let rx = (w / 90).clamp(2, 8);
        let ry = (h / 200).clamp(1, 3);
        let min_word_px = ((n as f32 * self.config.speckle_min_word_ratio) as usize).max(4);
        let min_fg_contrast = self.config.min_cluster_fg_contrast;
        let drop_edge_slivers = self.config.drop_clipped_edge_slivers;

        morph_box_row_major::<false>(
            &self.s.ds_tc_raw, &mut self.s.ds_dil_tmp, &mut self.s.ds_dil_out,
            &mut self.s.row_acc_ds, w, h, rx, ry,
        );
        self.s.ds_tc[..n].fill(0);
        self.s.ds_word_keep[..n].fill(0);
        self.s.ds_visited[..n].fill(0);

        let (dil, tc_raw, in_cb) = (&self.s.ds_dil_out[..n], &self.s.ds_tc_raw[..n], &self.s.ds_in_cb[..n]);
        let (vis, ds_tc, ds_keep) = (&mut self.s.ds_visited[..n], &mut self.s.ds_tc[..n], &mut self.s.ds_word_keep[..n]);
        let (stack, comp) = (&mut self.s.stack, &mut self.s.comp_coords);
        let mut any_kept = false;

        for sy in 0..h {
            for sx in 0..w {
                let start = sy * w + sx;
                if dil[start] == 0 || vis[start] != 0 { continue; }
                comp.clear();
                stack.clear();
                vis[start] = 1;
                stack.push((sx as u16, sy as u16));

                let (mut raw_cnt, mut in_cb_cnt, mut peak1, mut peak2) = (0usize, 0usize, 0i32, 0i32);
                let (mut raw_min_y, mut raw_max_y) = (h, 0usize);
                while let Some((cx, cy)) = stack.pop() {
                    let (x, y) = (cx as usize, cy as usize);
                    let idx = y * w + x;
                    comp.push((cx, cy));
                    let tc_val = tc_raw[idx];
                    if tc_val != 0 {
                        raw_cnt += 1;
                        raw_min_y = raw_min_y.min(y);
                        raw_max_y = raw_max_y.max(y);
                        if in_cb[idx] != 0 {
                            in_cb_cnt += 1;
                        } else {
                            let d = tc_val as i32;
                            if d > peak1 { peak2 = peak1; peak1 = d; } else if d > peak2 { peak2 = d; }
                        }
                    }
                    push_4_neighbors(cx, cy, idx, w, h, vis, stack, |nb| dil[nb] != 0);
                }

                let is_sliver = drop_edge_slivers && raw_cnt > 0
                    && (raw_min_y <= 1 || raw_max_y + 2 >= h)
                    && (raw_max_y - raw_min_y + 1) <= 2;
                let passes_fg = min_fg_contrast <= 0 || in_cb_cnt > 0 || peak2 >= min_fg_contrast;
                if comp.len() >= min_word_px * 3 && raw_cnt >= min_word_px && passes_fg && !is_sliver {
                    any_kept = true;
                    for &(cx, cy) in comp.iter() {
                        let idx = (cy as usize) * w + (cx as usize);
                        ds_keep[idx] = 1;
                        if tc_raw[idx] != 0 { ds_tc[idx] = 1; }
                    }
                }
            }
        }
        any_kept
    }

    fn detect_opaque_bubbles_ds(&mut self, bg_med: [i32; 3], bg_luma: i32, is_dark_bg: bool) {
        let (w, h) = (self.s.ds_w, self.s.ds_h);
        let n = w * h;
        let seed_r = (w.min(h) / 160).clamp(2, 3);
        morph_box_row_major::<false>(
            &self.s.ds_tc, &mut self.s.ds_dil_tmp, &mut self.s.ds_dil_out,
            &mut self.s.row_acc_ds, w, h, seed_r, seed_r,
        );

        // 3x3 local uniformity check with per-row early exit
        {
            let (rgb, tc, near) = (&self.s.ds_rgb[..n * 3], &self.s.ds_tc[..n], &mut self.s.ds_dil_out[..n]);
            for y in 0..h {
                let (y0, y1, row) = (y.saturating_sub(1), (y + 1).min(h - 1), y * w);
                for x in 0..w {
                    let idx = row + x;
                    if near[idx] == 0 || tc[idx] != 0 { near[idx] = 0; continue; }
                    let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
                    let (mut r_lo, mut r_hi) = (255u8, 0u8);
                    let (mut g_lo, mut g_hi) = (255u8, 0u8);
                    let (mut b_lo, mut b_hi) = (255u8, 0u8);
                    for yy in y0..=y1 {
                        for xx in x0..=x1 {
                            let o = (yy * w + xx) * 3;
                            r_lo = r_lo.min(rgb[o]);     r_hi = r_hi.max(rgb[o]);
                            g_lo = g_lo.min(rgb[o + 1]); g_hi = g_hi.max(rgb[o + 1]);
                            b_lo = b_lo.min(rgb[o + 2]); b_hi = b_hi.max(rgb[o + 2]);
                        }
                        if (r_hi - r_lo) > 4 || (g_hi - g_lo) > 4 || (b_hi - b_lo) > 4 {
                            near[idx] = 0;
                            break;
                        }
                    }
                }
            }
        }

        let min_area = ((n as f32 * self.config.min_bubble_ratio) as usize).max(80);
        let max_area = (n as f32 * self.config.max_bubble_ratio) as usize;
        let tol = self.config.bubble_color_tolerance;
        if tol < 0 { return; }
        let max_border_gap = (w / 16).max(6);
        let open_r = (w.min(h) / 260).clamp(1, 4);
        self.s.ds_visited[..n].fill(0);

        for sy in 0..h {
            for sx in 0..w {
                let seed = sy * w + sx;
                if self.s.ds_dil_out[seed] == 0 || self.s.ds_visited[seed] != 0 { continue; }
                let so = seed * 3;
                let (sr, sg, sb) = (self.s.ds_rgb[so] as i32, self.s.ds_rgb[so + 1] as i32, self.s.ds_rgb[so + 2] as i32);
                if (sr - bg_med[0]).abs().max((sg - bg_med[1]).abs()).max((sb - bg_med[2]).abs()) <= 10 {
                    self.s.ds_visited[seed] = 1;
                    continue;
                }
                let seed_luma = (77 * sr + 150 * sg + 29 * sb) >> 8;
                let luma_sep = if is_dark_bg { seed_luma - bg_luma } else { bg_luma - seed_luma };
                let r_lo = (sr - tol).clamp(0, 255) as u8;
                let r_sp = ((sr + tol).clamp(0, 255) as u8) - r_lo;
                let g_lo = (sg - tol).clamp(0, 255) as u8;
                let g_sp = ((sg + tol).clamp(0, 255) as u8) - g_lo;
                let b_lo = (sb - tol).clamp(0, 255) as u8;
                let b_sp = ((sb + tol).clamp(0, 255) as u8) - b_lo;

                self.s.comp_coords.clear();
                self.s.stack.clear();
                self.s.ds_visited[seed] = 1;
                self.s.stack.push((sx as u16, sy as u16));
                let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0usize, 0usize);
                let (mut sum_r, mut sum_g, mut sum_b) = (0u64, 0u64, 0u64);
                let (mut sq_r, mut sq_g, mut sq_b) = (0u64, 0u64, 0u64);
                {
                    let rgb = &self.s.ds_rgb[..n * 3];
                    let vis = &mut self.s.ds_visited[..n];
                    let (stack, comp) = (&mut self.s.stack, &mut self.s.comp_coords);
                    while let Some((cx, cy)) = stack.pop() {
                        let (x, y) = (cx as usize, cy as usize);
                        let idx = y * w + x;
                        comp.push((cx, cy));
                        min_x = min_x.min(x); max_x = max_x.max(x);
                        min_y = min_y.min(y); max_y = max_y.max(y);
                        let o = idx * 3;
                        let (pr, pg, pb) = (rgb[o] as u64, rgb[o + 1] as u64, rgb[o + 2] as u64);
                        sum_r += pr; sum_g += pg; sum_b += pb;
                        sq_r += pr * pr; sq_g += pg * pg; sq_b += pb * pb;
                        push_4_neighbors(cx, cy, idx, w, h, vis, stack, |nb| {
                            let no = nb * 3;
                            rgb[no].wrapping_sub(r_lo) <= r_sp
                                && rgb[no + 1].wrapping_sub(g_lo) <= g_sp
                                && rgb[no + 2].wrapping_sub(b_lo) <= b_sp
                        });
                    }
                }

                let area = self.s.comp_coords.len();
                if area < min_area || area > max_area { continue; }
                let (bw, bh) = (max_x - min_x + 1, max_y - min_y + 1);
                if (min_x == 0 && max_x + 1 >= w) || (bh > (h * 45) / 100 && bw > (w * 55) / 100) {
                    continue;
                }
                let af = area as f64;
                let ch_std = |sum: u64, sq: u64| ((sq as f64 / af) - (sum as f64 / af).powi(2)).max(0.0).sqrt() as f32;
                if ch_std(sum_r, sq_r).max(ch_std(sum_g, sq_g)).max(ch_std(sum_b, sq_b)) > self.config.max_bubble_color_std {
                    continue;
                }
                let clipped_vert = min_y <= 3 || max_y + 4 >= h;
                if (clipped_vert || min_x == 0 || max_x + 1 == w) && luma_sep < self.config.min_bubble_luma_delta {
                    continue;
                }

                let sub_n = bw * bh;
                self.s.sub_mask.resize(sub_n, 0);
                self.s.sub_mask[..sub_n].fill(0);
                for &(cx, cy) in &self.s.comp_coords {
                    self.s.sub_mask[(cy as usize - min_y) * bw + (cx as usize - min_x)] = 1;
                }
                if clipped_vert {
                    close_horizontal_border_gaps(&mut self.s.sub_mask[..sub_n], bw, bh, max_border_gap);
                }
                self.s.sub_visited.resize(sub_n, 0);
                fill_holes_submask(&self.s.sub_mask[..sub_n], &mut self.s.sub_visited[..sub_n], &mut self.s.stack, bw, bh);

                // Morphological opening with replicated border padding
                let pad = open_r + 1;
                let (pw, ph) = (bw + 2 * pad, bh + 2 * pad);
                let pn = pw * ph;
                self.s.pad_a.resize(pn, 0);
                self.s.pad_b.resize(pn, 0);
                self.s.pad_c.resize(pn, 0);
                self.s.pad_acc.resize(pw, 0);
                for py in 0..ph {
                    let src_r = py.saturating_sub(pad).min(bh - 1) * bw;
                    let dst_r = py * pw;
                    for px in 0..pw {
                        self.s.pad_a[dst_r + px] = u8::from(self.s.sub_visited[src_r + px.saturating_sub(pad).min(bw - 1)] == 0);
                    }
                }
                morph_box_row_major::<true>(&self.s.pad_a[..pn], &mut self.s.pad_b[..pn], &mut self.s.pad_c[..pn], &mut self.s.pad_acc[..pw], pw, ph, open_r, open_r);
                morph_box_row_major::<false>(&self.s.pad_c[..pn], &mut self.s.pad_b[..pn], &mut self.s.pad_a[..pn], &mut self.s.pad_acc[..pw], pw, ph, open_r, open_r);

                let (mut c_min_x, mut c_min_y, mut c_max_x, mut c_max_y) = (bw, bh, 0usize, 0usize);
                let (mut filled_area, mut text_in_holes, mut text_total) = (0usize, 0usize, 0usize);
                for ly in 0..bh {
                    let (g_row, l_row, p_row) = ((min_y + ly) * w + min_x, ly * bw, (ly + pad) * pw + pad);
                    for lx in 0..bw {
                        if self.s.pad_a[p_row + lx] != 0 {
                            filled_area += 1;
                            c_min_x = c_min_x.min(lx); c_max_x = c_max_x.max(lx);
                            c_min_y = c_min_y.min(ly); c_max_y = c_max_y.max(ly);
                            if self.s.ds_tc[g_row + lx] != 0 {
                                text_total += 1;
                                if self.s.sub_mask[l_row + lx] == 0 { text_in_holes += 1; }
                            }
                        }
                    }
                }
                if filled_area == 0 { continue; }
                let fill_ratio = (filled_area as f32) / (((c_max_x - c_min_x + 1) * (c_max_y - c_min_y + 1)) as f32);
                if fill_ratio >= self.config.min_bubble_fill_ratio
                    && text_total >= ((filled_area * 2) / 100).max(4)
                    && (text_in_holes >= 4 || clipped_vert)
                {
                    for ly in 0..bh {
                        let (g_row, p_row) = ((min_y + ly) * w + min_x, (ly + pad) * pw + pad);
                        for lx in 0..bw {
                            if self.s.pad_a[p_row + lx] != 0 { self.s.ds_bubble_mask[g_row + lx] = 1; }
                        }
                    }
                }
            }
        }
    }

    fn detect_highlight_banners_ds(&mut self) {
        let (w, h) = (self.s.ds_w, self.s.ds_h);
        let n = w * h;
        let min_area = ((n as f32 * self.config.min_bubble_ratio) as usize).max(80);
        let max_area = (n as f32 * self.config.max_bubble_ratio) as usize;
        self.s.ds_visited[..n].fill(0);

        for sy in 0..h {
            for sx in 0..w {
                let start = sy * w + sx;
                if self.s.ds_in_cb[start] == 0 || self.s.ds_bubble_mask[start] != 0 || self.s.ds_visited[start] != 0 {
                    continue;
                }
                self.s.comp_coords.clear();
                self.s.stack.clear();
                self.s.ds_visited[start] = 1;
                self.s.stack.push((sx as u16, sy as u16));
                let (mut min_x, mut min_y, mut max_x, mut max_y, mut sec_cnt) = (w, h, 0usize, 0usize, 0usize);
                {
                    let (in_cb, bmask, sec) = (&self.s.ds_in_cb[..n], &self.s.ds_bubble_mask[..n], &self.s.ds_sec_strong[..n]);
                    let (vis, stack, comp) = (&mut self.s.ds_visited[..n], &mut self.s.stack, &mut self.s.comp_coords);
                    while let Some((cx, cy)) = stack.pop() {
                        let (x, y) = (cx as usize, cy as usize);
                        let idx = y * w + x;
                        comp.push((cx, cy));
                        sec_cnt += usize::from(sec[idx] != 0);
                        min_x = min_x.min(x); max_x = max_x.max(x);
                        min_y = min_y.min(y); max_y = max_y.max(y);
                        push_4_neighbors(cx, cy, idx, w, h, vis, stack, |nb| in_cb[nb] != 0 && bmask[nb] == 0);
                    }
                }
                let area = self.s.comp_coords.len();
                let (bw, bh) = (max_x - min_x + 1, max_y - min_y + 1);
                if area < min_area || area > max_area || bh > (h * 30) / 100 || bw < (w * 40) / 100 {
                    continue;
                }
                if sec_cnt >= ((area * 2) / 100).max(6) && (area as f32) / ((bw * bh) as f32) >= 0.55 {
                    fill_comp_into_mask(
                        &self.s.comp_coords, &mut self.s.sub_mask, &mut self.s.sub_visited,
                        &mut self.s.stack, &mut self.s.ds_bubble_mask, w, min_x, min_y, bw, bh,
                    );
                }
            }
        }
    }

    fn detect_stickers_ds(&mut self, is_dark_bg: bool, global_bright_thr: i32, global_dark_thr: i32) {
        let (w, h) = (self.s.ds_w, self.s.ds_h);
        let n = w * h;
        let mut fg_count = 0usize;
        let thr = if is_dark_bg { global_bright_thr } else { global_dark_thr }.clamp(0, 255) as u8;
        for ((dst, &bmask), px) in self.s.ds_global_fg[..n]
            .iter_mut()
            .zip(&self.s.ds_bubble_mask[..n])
            .zip(self.s.ds_rgb[..n * 3].chunks_exact(3))
        {
            let on = bmask == 0 && if is_dark_bg { px[0].max(px[1]).max(px[2]) > thr } else { px[0].min(px[1]).min(px[2]) < thr };
            *dst = u8::from(on);
            fg_count += usize::from(on);
        }

        let dil_r = (w / 420).clamp(1, 2);
        let min_area = ((n as f32 * self.config.min_sticker_ratio) as usize).max(120);
        if fg_count.saturating_mul((2 * dil_r + 1) * (2 * dil_r + 1)) < min_area {
            return;
        }
        morph_box_row_major::<false>(
            &self.s.ds_global_fg, &mut self.s.ds_dil_tmp, &mut self.s.ds_dil_out,
            &mut self.s.row_acc_ds, w, h, dil_r, dil_r,
        );
        self.s.ds_visited[..n].fill(0);

        for sy in 0..h {
            for sx in 0..w {
                let start = sy * w + sx;
                if self.s.ds_dil_out[start] == 0 || self.s.ds_visited[start] != 0 { continue; }
                self.s.comp_coords.clear();
                self.s.stack.clear();
                self.s.ds_visited[start] = 1;
                self.s.stack.push((sx as u16, sy as u16));
                let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0usize, 0usize);
                {
                    let dil = &self.s.ds_dil_out[..n];
                    let (vis, stack, comp) = (&mut self.s.ds_visited[..n], &mut self.s.stack, &mut self.s.comp_coords);
                    while let Some((cx, cy)) = stack.pop() {
                        let (x, y) = (cx as usize, cy as usize);
                        let idx = y * w + x;
                        comp.push((cx, cy));
                        min_x = min_x.min(x); max_x = max_x.max(x);
                        min_y = min_y.min(y); max_y = max_y.max(y);
                        push_4_neighbors(cx, cy, idx, w, h, vis, stack, |nb| dil[nb] != 0);
                    }
                }
                let (bw, bh) = (max_x - min_x + 1, max_y - min_y + 1);
                if self.s.comp_coords.len() < min_area || (bh > (h * 55) / 100 && bw > (w * 55) / 100) {
                    continue;
                }
                fill_comp_into_mask(
                    &self.s.comp_coords, &mut self.s.sub_mask, &mut self.s.sub_visited,
                    &mut self.s.stack, &mut self.s.ds_coarse_mask, w, min_x, min_y, bw, bh,
                );
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn push_4_neighbors(
    cx: u16, cy: u16, idx: usize, w: usize, h: usize,
    vis: &mut [u8], stack: &mut Vec<(u16, u16)>, mut pred: impl FnMut(usize) -> bool,
) {
    let (x, y) = (cx as usize, cy as usize);
    if x > 0 && vis[idx - 1] == 0 && pred(idx - 1) { vis[idx - 1] = 1; stack.push((cx - 1, cy)); }
    if x + 1 < w && vis[idx + 1] == 0 && pred(idx + 1) { vis[idx + 1] = 1; stack.push((cx + 1, cy)); }
    if y > 0 && vis[idx - w] == 0 && pred(idx - w) { vis[idx - w] = 1; stack.push((cx, cy - 1)); }
    if y + 1 < h && vis[idx + w] == 0 && pred(idx + w) { vis[idx + w] = 1; stack.push((cx, cy + 1)); }
}

#[allow(clippy::too_many_arguments)]
fn fill_comp_into_mask(
    comp: &[(u16, u16)], sub_mask: &mut Vec<u8>, sub_visited: &mut Vec<u8>,
    stack: &mut Vec<(u16, u16)>, target: &mut [u8],
    w: usize, min_x: usize, min_y: usize, bw: usize, bh: usize,
) {
    let sub_n = bw * bh;
    sub_mask.resize(sub_n, 0);
    sub_mask[..sub_n].fill(0);
    for &(cx, cy) in comp {
        sub_mask[(cy as usize - min_y) * bw + (cx as usize - min_x)] = 1;
    }
    sub_visited.resize(sub_n, 0);
    fill_holes_submask(&sub_mask[..sub_n], &mut sub_visited[..sub_n], stack, bw, bh);
    for ly in 0..bh {
        let (g_row, l_row) = ((min_y + ly) * w + min_x, ly * bw);
        for lx in 0..bw {
            if sub_visited[l_row + lx] == 0 { target[g_row + lx] = 1; }
        }
    }
}

macro_rules! dispatch_fmt_shift {
    ($fmt:expr, $shift:expr, $f:ident, $($arg:expr),+) => {
        match ($fmt, $shift) {
            (PixelFormat::Rgba, 0) => $f::<4, 0, 1, 2, 0>($($arg),+),
            (PixelFormat::Rgba, _) => $f::<4, 0, 1, 2, 1>($($arg),+),
            (PixelFormat::Bgra, 0) => $f::<4, 2, 1, 0, 0>($($arg),+),
            (PixelFormat::Bgra, _) => $f::<4, 2, 1, 0, 1>($($arg),+),
            (PixelFormat::Rgb, 0)  => $f::<3, 0, 1, 2, 0>($($arg),+),
            (PixelFormat::Rgb, _)  => $f::<3, 0, 1, 2, 1>($($arg),+),
        }
    };
}

type Hist4 = ([u32; 256], [u32; 256], [u32; 256], [u32; 256]);

#[allow(clippy::too_many_arguments)]
fn extract_and_hblur_parallel(
    data: &[u8], ds_rgb: &mut [u8], ds_blur_tmp: &mut [u8],
    width: usize, dw: usize, dh: usize, shift: usize, blur_r: usize,
    format: PixelFormat, threads: usize,
) -> Hist4 {
    dispatch_fmt_shift!(
        format, shift, extract_and_hblur_dispatch,
        data, ds_rgb, ds_blur_tmp, width, dw, dh, blur_r, threads
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_and_hblur_dispatch<const STRIDE: usize, const R: usize, const G: usize, const B: usize, const SHIFT: usize>(
    data: &[u8], ds_rgb: &mut [u8], ds_blur_tmp: &mut [u8],
    width: usize, dw: usize, dh: usize, blur_r: usize, threads: usize,
) -> Hist4 {
    if threads <= 1 {
        return extract_and_hblur_band::<STRIDE, R, G, B, SHIFT>(data, ds_rgb, ds_blur_tmp, width, dw, blur_r, 0);
    }
    let band_ds_rows = dh.div_ceil(threads).max(1);
    let ds_chunk = band_ds_rows * dw * 3;
    let mut total = ([0u32; 256], [0u32; 256], [0u32; 256], [0u32; 256]);
    thread::scope(|s| {
        let handles: Vec<_> = ds_rgb.chunks_mut(ds_chunk).zip(ds_blur_tmp.chunks_mut(ds_chunk))
            .enumerate()
            .map(|(t, (rc, tc))| {
                let dy0 = t * band_ds_rows;
                s.spawn(move || extract_and_hblur_band::<STRIDE, R, G, B, SHIFT>(data, rc, tc, width, dw, blur_r, dy0))
            })
            .collect();
        for h in handles {
            let (hl, hr, hg, hb) = h.join().unwrap();
            for i in 0..256 {
                total.0[i] += hl[i]; total.1[i] += hr[i]; total.2[i] += hg[i]; total.3[i] += hb[i];
            }
        }
    });
    total
}

#[allow(clippy::too_many_arguments)]
fn extract_and_hblur_band<const STRIDE: usize, const R: usize, const G: usize, const B: usize, const SHIFT: usize>(
    data: &[u8], ds_rgb: &mut [u8], ds_blur_tmp: &mut [u8],
    width: usize, dw: usize, blur_r: usize, dy_offset: usize,
) -> Hist4 {
    let (mut hl, mut hr, mut hg, mut hb) = ([0u32; 256], [0u32; 256], [0u32; 256], [0u32; 256]);
    let full_win = (2 * blur_r + 1) as u32;
    let inv_full = ((1u32 << 20) + (full_win >> 1)) / full_win;
    let (src_row_bytes, ds_row_bytes) = (width * STRIDE, dw * 3);
    let band_dh = ds_rgb.len() / ds_row_bytes;

    for ldy in 0..band_dh {
        let sy = (dy_offset + ldy) << SHIFT;
        let src_row = &data[sy * src_row_bytes..(sy + 1) * src_row_bytes];
        let rgb_row = &mut ds_rgb[ldy * ds_row_bytes..(ldy + 1) * ds_row_bytes];
        let tmp_row = &mut ds_blur_tmp[ldy * ds_row_bytes..(ldy + 1) * ds_row_bytes];

        let mut push_px = |px: &[u8], dst: &mut [u8]| {
            let (r, g, b) = (px[R], px[G], px[B]);
            dst[0] = r; dst[1] = g; dst[2] = b;
            hl[((77u32 * r as u32 + 150u32 * g as u32 + 29u32 * b as u32) >> 8) as usize] += 1;
            hr[r as usize] += 1; hg[g as usize] += 1; hb[b as usize] += 1;
        };

        if SHIFT == 0 {
            for (px, dst) in src_row.chunks_exact(STRIDE).zip(rgb_row.chunks_exact_mut(3)) {
                push_px(px, dst);
            }
        } else {
            let pairs = width >> 1;
            for (pair, dst) in src_row.chunks_exact(STRIDE * 2).zip(rgb_row[..pairs * 3].chunks_exact_mut(3)) {
                push_px(pair, dst);
            }
            if (width & 1) != 0 {
                push_px(&src_row[(width - 1) * STRIDE..], &mut rgb_row[pairs * 3..]);
            }
        }
        hblur_rgb_row(rgb_row, tmp_row, dw, blur_r, full_win, inv_full);
    }
    (hl, hr, hg, hb)
}

#[inline]
fn hblur_rgb_row(src: &[u8], tmp: &mut [u8], width: usize, radius: usize, full_win: u32, inv_full: u32) {
    let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
    let init_end = radius.min(width - 1);
    for px in src[..(init_end + 1) * 3].chunks_exact(3) {
        sr += px[0] as u32; sg += px[1] as u32; sb += px[2] as u32;
    }
    let mut cnt = (init_end + 1) as u32;

    if width > 2 * radius + 1 {
        for (x, dst) in tmp[..radius * 3].chunks_exact_mut(3).enumerate() {
            dst[0] = (sr / cnt) as u8; dst[1] = (sg / cnt) as u8; dst[2] = (sb / cnt) as u8;
            let hi = (x + radius + 1) * 3;
            sr += src[hi] as u32; sg += src[hi + 1] as u32; sb += src[hi + 2] as u32;
            cnt += 1;
        }
        let mid_end = width - radius - 1;
        let mid_len = mid_end - radius;
        for ((dst, lo), hi) in tmp[radius * 3..mid_end * 3].chunks_exact_mut(3)
            .zip(src[..mid_len * 3].chunks_exact(3))
            .zip(src[(2 * radius + 1) * 3..(2 * radius + 1 + mid_len) * 3].chunks_exact(3))
        {
            dst[0] = ((sr * inv_full) >> 20) as u8;
            dst[1] = ((sg * inv_full) >> 20) as u8;
            dst[2] = ((sb * inv_full) >> 20) as u8;
            sr = sr + hi[0] as u32 - lo[0] as u32;
            sg = sg + hi[1] as u32 - lo[1] as u32;
            sb = sb + hi[2] as u32 - lo[2] as u32;
        }
        let o = mid_end * 3;
        tmp[o] = ((sr * inv_full) >> 20) as u8;
        tmp[o + 1] = ((sg * inv_full) >> 20) as u8;
        tmp[o + 2] = ((sb * inv_full) >> 20) as u8;
        let lo = (mid_end - radius) * 3;
        sr -= src[lo] as u32; sg -= src[lo + 1] as u32; sb -= src[lo + 2] as u32;
        cnt -= 1;

        let right_start = width - radius;
        for (dst, lo) in tmp[right_start * 3..width * 3].chunks_exact_mut(3)
            .zip(src[(right_start - radius) * 3..(width - radius) * 3].chunks_exact(3))
        {
            dst[0] = (sr / cnt) as u8; dst[1] = (sg / cnt) as u8; dst[2] = (sb / cnt) as u8;
            sr -= lo[0] as u32; sg -= lo[1] as u32; sb -= lo[2] as u32;
            cnt -= 1;
        }
    } else {
        for x in 0..width {
            let o = x * 3;
            if cnt == full_win {
                tmp[o] = ((sr * inv_full) >> 20) as u8;
                tmp[o + 1] = ((sg * inv_full) >> 20) as u8;
                tmp[o + 2] = ((sb * inv_full) >> 20) as u8;
            } else {
                tmp[o] = (sr / cnt) as u8; tmp[o + 1] = (sg / cnt) as u8; tmp[o + 2] = (sb / cnt) as u8;
            }
            if x >= radius {
                let lo = (x - radius) * 3;
                sr -= src[lo] as u32; sg -= src[lo + 1] as u32; sb -= src[lo + 2] as u32;
                cnt -= 1;
            }
            if x + radius + 1 < width {
                let hi = (x + radius + 1) * 3;
                sr += src[hi] as u32; sg += src[hi + 1] as u32; sb += src[hi + 2] as u32;
                cnt += 1;
            }
        }
    }
}

#[inline(always)]
fn emit_blur_cb<const DARK: bool>(
    dpx: &mut [u8], cb: &mut u8, r: u32, g: u32, b: u32, inv: u32,
    bright_luma: i32, bright_max: i32, dark_luma: i32,
) {
    let (br, bg, bb) = (((r * inv) >> 20) as u8, ((g * inv) >> 20) as u8, ((b * inv) >> 20) as u8);
    dpx[0] = br; dpx[1] = bg; dpx[2] = bb;
    let bl = (77 * br as i32 + 150 * bg as i32 + 29 * bb as i32) >> 8;
    *cb = if DARK {
        u8::from(bl > bright_luma || br.max(bg).max(bb) as i32 > bright_max)
    } else {
        u8::from(bl < dark_luma)
    };
}

#[allow(clippy::too_many_arguments)]
fn box_blur_rgb_vertical_and_cb(
    tmp: &[u8], dst: &mut [u8], ds_in_cb: &mut [u8],
    acc_r: &mut [u32], acc_g: &mut [u32], acc_b: &mut [u32],
    width: usize, height: usize, radius: usize, is_dark_bg: bool,
    bright_luma: i32, bright_max: i32, dark_luma: i32,
) {
    if is_dark_bg {
        vblur_cb::<true>(tmp, dst, ds_in_cb, acc_r, acc_g, acc_b, width, height, radius, bright_luma, bright_max, dark_luma);
    } else {
        vblur_cb::<false>(tmp, dst, ds_in_cb, acc_r, acc_g, acc_b, width, height, radius, bright_luma, bright_max, dark_luma);
    }
}

#[allow(clippy::too_many_arguments)]
fn vblur_cb<const DARK: bool>(
    tmp: &[u8], dst: &mut [u8], ds_in_cb: &mut [u8],
    acc_r: &mut [u32], acc_g: &mut [u32], acc_b: &mut [u32],
    width: usize, height: usize, radius: usize,
    bright_luma: i32, bright_max: i32, dark_luma: i32,
) {
    let full_win = (2 * radius + 1) as u32;
    let inv_full = ((1u32 << 20) + (full_win >> 1)) / full_win;
    let row_bytes = width * 3;
    let (ar, ag, ab) = (&mut acc_r[..width], &mut acc_g[..width], &mut acc_b[..width]);
    ar.fill(0); ag.fill(0); ab.fill(0);

    let init_end = radius.min(height - 1);
    let mut cnt = (init_end + 1) as u32;
    for y in 0..=init_end {
        for (px, ((r, g), b)) in tmp[y * row_bytes..(y + 1) * row_bytes].chunks_exact(3)
            .zip(ar.iter_mut().zip(ag.iter_mut()).zip(ab.iter_mut()))
        {
            *r += px[0] as u32; *g += px[1] as u32; *b += px[2] as u32;
        }
    }

    for y in 0..height {
        let inv = if cnt == full_win { inv_full } else { ((1u32 << 20) + (cnt >> 1)) / cnt };
        let d_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
        let cb_row = &mut ds_in_cb[y * width..(y + 1) * width];
        let sub = y >= radius && y + 1 < height;
        let add = y + radius + 1 < height;
        match (sub, add) {
            (true, true) => {
                let lo_row = &tmp[(y - radius) * row_bytes..(y - radius + 1) * row_bytes];
                let hi_row = &tmp[(y + radius + 1) * row_bytes..(y + radius + 2) * row_bytes];
                for ((((dpx, cb), lo), hi), ((r, g), b)) in d_row.chunks_exact_mut(3)
                    .zip(cb_row).zip(lo_row.chunks_exact(3)).zip(hi_row.chunks_exact(3))
                    .zip(ar.iter_mut().zip(ag.iter_mut()).zip(ab.iter_mut()))
                {
                    emit_blur_cb::<DARK>(dpx, cb, *r, *g, *b, inv, bright_luma, bright_max, dark_luma);
                    *r = *r + hi[0] as u32 - lo[0] as u32;
                    *g = *g + hi[1] as u32 - lo[1] as u32;
                    *b = *b + hi[2] as u32 - lo[2] as u32;
                }
            }
            (false, true) => {
                let hi_row = &tmp[(y + radius + 1) * row_bytes..(y + radius + 2) * row_bytes];
                for (((dpx, cb), hi), ((r, g), b)) in d_row.chunks_exact_mut(3)
                    .zip(cb_row).zip(hi_row.chunks_exact(3))
                    .zip(ar.iter_mut().zip(ag.iter_mut()).zip(ab.iter_mut()))
                {
                    emit_blur_cb::<DARK>(dpx, cb, *r, *g, *b, inv, bright_luma, bright_max, dark_luma);
                    *r += hi[0] as u32; *g += hi[1] as u32; *b += hi[2] as u32;
                }
                cnt += 1;
            }
            (true, false) => {
                let lo_row = &tmp[(y - radius) * row_bytes..(y - radius + 1) * row_bytes];
                for (((dpx, cb), lo), ((r, g), b)) in d_row.chunks_exact_mut(3)
                    .zip(cb_row).zip(lo_row.chunks_exact(3))
                    .zip(ar.iter_mut().zip(ag.iter_mut()).zip(ab.iter_mut()))
                {
                    emit_blur_cb::<DARK>(dpx, cb, *r, *g, *b, inv, bright_luma, bright_max, dark_luma);
                    *r -= lo[0] as u32; *g -= lo[1] as u32; *b -= lo[2] as u32;
                }
                cnt -= 1;
            }
            (false, false) => {
                for ((dpx, cb), ((&r, &g), &b)) in d_row.chunks_exact_mut(3)
                    .zip(cb_row).zip(ar.iter().zip(ag.iter()).zip(ab.iter()))
                {
                    emit_blur_cb::<DARK>(dpx, cb, r, g, b, inv, bright_luma, bright_max, dark_luma);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_parallel(
    data: &[u8], ds_blur: &[u8], ds_in_cb: &[u8],
    flags_1x: &mut [u8], ds_tc_raw: &mut [u8], ds_sec_strong: &mut [u8],
    width: usize, dw: usize, shift: usize, band_1x_rows: usize, band_ds_rows: usize,
    strong_thr: i32, soft_thr: i32, bg_luma: i32,
    format: PixelFormat, is_dark_bg: bool, threads: usize,
) -> usize {
    if is_dark_bg {
        dispatch_fmt_shift!(
            format, shift, classify_dispatch_dark,
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong,
            width, dw, band_1x_rows, band_ds_rows, strong_thr, soft_thr, bg_luma, threads
        )
    } else {
        dispatch_fmt_shift!(
            format, shift, classify_dispatch_light,
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong,
            width, dw, band_1x_rows, band_ds_rows, strong_thr, soft_thr, bg_luma, threads
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_dispatch_dark<const S: usize, const R: usize, const G: usize, const B: usize, const SH: usize>(
    data: &[u8], ds_blur: &[u8], ds_in_cb: &[u8],
    flags_1x: &mut [u8], ds_tc_raw: &mut [u8], ds_sec_strong: &mut [u8],
    width: usize, dw: usize, band_1x_rows: usize, band_ds_rows: usize,
    strong_thr: i32, soft_thr: i32, bg_luma: i32, threads: usize,
) -> usize {
    classify_dispatch::<S, R, G, B, true, SH>(
        data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong,
        width, dw, band_1x_rows, band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
    )
}

#[allow(clippy::too_many_arguments)]
fn classify_dispatch_light<const S: usize, const R: usize, const G: usize, const B: usize, const SH: usize>(
    data: &[u8], ds_blur: &[u8], ds_in_cb: &[u8],
    flags_1x: &mut [u8], ds_tc_raw: &mut [u8], ds_sec_strong: &mut [u8],
    width: usize, dw: usize, band_1x_rows: usize, band_ds_rows: usize,
    strong_thr: i32, soft_thr: i32, bg_luma: i32, threads: usize,
) -> usize {
    classify_dispatch::<S, R, G, B, false, SH>(
        data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong,
        width, dw, band_1x_rows, band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
    )
}

#[allow(clippy::too_many_arguments)]
fn classify_dispatch<const STRIDE: usize, const R: usize, const G: usize, const B: usize, const DARK: bool, const SHIFT: usize>(
    data: &[u8], ds_blur: &[u8], ds_in_cb: &[u8],
    flags_1x: &mut [u8], ds_tc_raw: &mut [u8], ds_sec_strong: &mut [u8],
    width: usize, dw: usize, band_1x_rows: usize, band_ds_rows: usize,
    strong_thr: i32, soft_thr: i32, bg_luma: i32, threads: usize,
) -> usize {
    if threads <= 1 {
        return classify_band::<STRIDE, R, G, B, DARK, SHIFT>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong,
            width, dw, strong_thr, soft_thr, bg_luma,
        );
    }
    let (data_chunk, flags_chunk, ds_chunk) = (band_1x_rows * width * STRIDE, band_1x_rows * width, band_ds_rows * dw);
    let mut total_sec = 0usize;
    thread::scope(|s| {
        let handles: Vec<_> = data.chunks(data_chunk)
            .zip(ds_blur.chunks(ds_chunk * 3)).zip(ds_in_cb.chunks(ds_chunk))
            .zip(flags_1x.chunks_mut(flags_chunk)).zip(ds_tc_raw.chunks_mut(ds_chunk))
            .zip(ds_sec_strong.chunks_mut(ds_chunk))
            .map(|(((((d, b), cb), f), tc), sec)| {
                s.spawn(move || classify_band::<STRIDE, R, G, B, DARK, SHIFT>(d, b, cb, f, tc, sec, width, dw, strong_thr, soft_thr, bg_luma))
            })
            .collect();
        for h in handles { total_sec += h.join().unwrap(); }
    });
    total_sec
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn classify_px<const R: usize, const G: usize, const B: usize, const DARK: bool, const CB: bool>(
    px: &[u8], br: i32, bg: i32, bb: i32, strong_thr: i32, soft_thr: i32, bg_luma: i32,
    cell_peak: &mut u8, any_sec: &mut u8,
) -> u8 {
    let (ri, gi, bi) = (px[R] as i32, px[G] as i32, px[B] as i32);
    let prim = if DARK { (ri - br).max(gi - bg).max(bi - bb) } else { (br - ri).max(bg - gi).max(bb - bi) };
    let mut f = u8::from(prim > strong_thr) | (u8::from(prim > soft_thr) << 1);
    if CB {
        let sec = if DARK { (br - ri).max(bg - gi).max(bb - bi) } else { (ri - br).max(gi - bg).max(bi - bb) };
        if sec > strong_thr { f |= 1; *any_sec = 1; }
        if sec > soft_thr { f |= 2; }
    }
    if (f & 1) != 0 {
        let fg_delta = if DARK { ri.max(gi).max(bi) - bg_luma } else { bg_luma - ri.min(gi).min(bi) };
        *cell_peak = (*cell_peak).max(fg_delta.clamp(1, 255) as u8);
    }
    f
}

#[allow(clippy::too_many_arguments)]
fn classify_band<const STRIDE: usize, const R: usize, const G: usize, const B: usize, const DARK: bool, const SHIFT: usize>(
    data: &[u8], ds_blur: &[u8], ds_in_cb: &[u8],
    flags_1x: &mut [u8], ds_tc_raw: &mut [u8], ds_sec_strong: &mut [u8],
    width: usize, dw: usize, strong_thr: i32, soft_thr: i32, bg_luma: i32,
) -> usize {
    let row_bytes = width * STRIDE;
    let band_h = flags_1x.len() / width;
    let mut sec_count = 0usize;

    if SHIFT == 0 {
        for y in 0..band_h {
            let ds_row = y * dw;
            for (((((px, bpx), &cb), fl), tc), sec) in data[y * row_bytes..(y + 1) * row_bytes].chunks_exact(STRIDE)
                .zip(ds_blur[ds_row * 3..(ds_row + dw) * 3].chunks_exact(3))
                .zip(&ds_in_cb[ds_row..ds_row + dw])
                .zip(&mut flags_1x[y * width..(y + 1) * width])
                .zip(&mut ds_tc_raw[ds_row..ds_row + dw])
                .zip(&mut ds_sec_strong[ds_row..ds_row + dw])
            {
                let (br, bg, bb) = (bpx[0] as i32, bpx[1] as i32, bpx[2] as i32);
                let (mut peak, mut asec) = (0u8, 0u8);
                *fl = if cb == 0 {
                    classify_px::<R, G, B, DARK, false>(px, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec)
                } else {
                    classify_px::<R, G, B, DARK, true>(px, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec)
                };
                *tc = peak;
                *sec = asec;
                sec_count += asec as usize;
            }
        }
        return sec_count;
    }

    // SHIFT == 1: process 2x2 pixel blocks per ds cell (plus odd width/height tails)
    let (pairs_y, pairs_x) = (band_h >> 1, width >> 1);
    for dy in 0..pairs_y {
        let (y0, ds_row) = (dy << 1, dy * dw);
        let blur_row = &ds_blur[ds_row * 3..(ds_row + dw) * 3];
        let in_cb_row = &ds_in_cb[ds_row..ds_row + dw];
        let tc_row = &mut ds_tc_raw[ds_row..ds_row + dw];
        let sec_row = &mut ds_sec_strong[ds_row..ds_row + dw];
        let d0 = &data[y0 * row_bytes..(y0 + 1) * row_bytes];
        let d1 = &data[(y0 + 1) * row_bytes..(y0 + 2) * row_bytes];
        let (f0, f1) = flags_1x[y0 * width..(y0 + 2) * width].split_at_mut(width);

        for ((((((p0, p1), bpx), &cb), (fl0, fl1)), tc), sec) in d0.chunks_exact(STRIDE * 2)
            .zip(d1.chunks_exact(STRIDE * 2))
            .zip(blur_row[..pairs_x * 3].chunks_exact(3))
            .zip(&in_cb_row[..pairs_x])
            .zip(f0[..pairs_x * 2].chunks_exact_mut(2).zip(f1[..pairs_x * 2].chunks_exact_mut(2)))
            .zip(&mut tc_row[..pairs_x])
            .zip(&mut sec_row[..pairs_x])
        {
            let (br, bg, bb) = (bpx[0] as i32, bpx[1] as i32, bpx[2] as i32);
            let (mut peak, mut asec) = (0u8, 0u8);
            if cb == 0 {
                fl0[0] = classify_px::<R, G, B, DARK, false>(&p0[..STRIDE], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec);
                fl0[1] = classify_px::<R, G, B, DARK, false>(&p0[STRIDE..], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec);
                fl1[0] = classify_px::<R, G, B, DARK, false>(&p1[..STRIDE], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec);
                fl1[1] = classify_px::<R, G, B, DARK, false>(&p1[STRIDE..], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec);
            } else {
                fl0[0] = classify_px::<R, G, B, DARK, true>(&p0[..STRIDE], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec);
                fl0[1] = classify_px::<R, G, B, DARK, true>(&p0[STRIDE..], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec);
                fl1[0] = classify_px::<R, G, B, DARK, true>(&p1[..STRIDE], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec);
                fl1[1] = classify_px::<R, G, B, DARK, true>(&p1[STRIDE..], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec);
            }
            *tc = peak; *sec = asec; sec_count += asec as usize;
        }
        if (width & 1) != 0 {
            let (dx, x) = (pairs_x, width - 1);
            let (br, bg, bb) = (blur_row[dx * 3] as i32, blur_row[dx * 3 + 1] as i32, blur_row[dx * 3 + 2] as i32);
            let (mut peak, mut asec) = (0u8, 0u8);
            let (p0, p1) = (&d0[x * STRIDE..], &d1[x * STRIDE..]);
            if in_cb_row[dx] == 0 {
                f0[x] = classify_px::<R, G, B, DARK, false>(p0, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec);
                f1[x] = classify_px::<R, G, B, DARK, false>(p1, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec);
            } else {
                f0[x] = classify_px::<R, G, B, DARK, true>(p0, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec);
                f1[x] = classify_px::<R, G, B, DARK, true>(p1, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec);
            }
            tc_row[dx] = peak; sec_row[dx] = asec; sec_count += asec as usize;
        }
    }
    if (band_h & 1) != 0 {
        let (y, ds_row) = (band_h - 1, pairs_y * dw);
        let blur_row = &ds_blur[ds_row * 3..(ds_row + dw) * 3];
        let in_cb_row = &ds_in_cb[ds_row..ds_row + dw];
        let tc_row = &mut ds_tc_raw[ds_row..ds_row + dw];
        let sec_row = &mut ds_sec_strong[ds_row..ds_row + dw];
        let d0 = &data[y * row_bytes..(y + 1) * row_bytes];
        let f0 = &mut flags_1x[y * width..(y + 1) * width];
        for dx in 0..dw {
            let (br, bg, bb) = (blur_row[dx * 3] as i32, blur_row[dx * 3 + 1] as i32, blur_row[dx * 3 + 2] as i32);
            let (mut peak, mut asec) = (0u8, 0u8);
            let x0 = dx << 1;
            let x1 = (x0 + 2).min(width);
            for x in x0..x1 {
                let px = &d0[x * STRIDE..];
                f0[x] = if in_cb_row[dx] == 0 {
                    classify_px::<R, G, B, DARK, false>(px, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec)
                } else {
                    classify_px::<R, G, B, DARK, true>(px, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut peak, &mut asec)
                };
            }
            tc_row[dx] = peak; sec_row[dx] = asec; sec_count += asec as usize;
        }
    }
    sec_count
}

#[inline]
fn compute_dh_row<const SHIFT: usize>(flags: &[u8], keep: &[u8], out: &mut [u8], width: usize) {
    if width == 1 {
        out[0] = (flags[0] & 1) & keep[0];
        return;
    }
    if SHIFT == 0 {
        let (mut prev, mut curr) = (0u8, (flags[0] & 1) & keep[0]);
        for ((&fnx, &knx), dst) in flags[1..].iter().zip(&keep[1..width]).zip(&mut out[..width - 1]) {
            let next = (fnx & 1) & knx;
            *dst = prev | curr | next;
            prev = curr; curr = next;
        }
        out[width - 1] = prev | curr;
    } else {
        let k0 = keep[0];
        let (mut prev, mut curr) = ((flags[0] & 1) & k0, (flags[1] & 1) & k0);
        out[0] = prev | curr;
        for ((fp, &k), op) in flags[2..].chunks_exact(2).zip(&keep[1..]).zip(out[1..].chunks_exact_mut(2)) {
            let (n0, n1) = ((fp[0] & 1) & k, (fp[1] & 1) & k);
            op[0] = prev | curr | n0;
            op[1] = curr | n0 | n1;
            prev = n0; curr = n1;
        }
        if (width & 1) != 0 {
            let last = (flags[width - 1] & 1) & keep[width >> 1];
            out[width - 2] = prev | curr | last;
            out[width - 1] = curr | last;
        } else {
            out[width - 1] = prev | curr;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mask_fused_parallel(
    data: &mut [u8], flags_1x: &[u8], ds_word_keep: &[u8], ds_coarse: &[u8], ds_aa: &[u8],
    ring_1x: &mut [u8], width: usize, height: usize, dw: usize, shift: usize,
    band_1x_rows: usize, opaque_rgb: [u8; 3], format: PixelFormat, threads: usize,
) {
    dispatch_fmt_shift!(
        format, shift, mask_fused_dispatch,
        data, flags_1x, ds_word_keep, ds_coarse, ds_aa, ring_1x,
        width, height, dw, band_1x_rows, opaque_rgb, threads
    )
}

#[allow(clippy::too_many_arguments)]
fn mask_fused_dispatch<const STRIDE: usize, const R: usize, const G: usize, const B: usize, const SHIFT: usize>(
    data: &mut [u8], flags_1x: &[u8], ds_word_keep: &[u8], ds_coarse: &[u8], ds_aa: &[u8],
    ring_1x: &mut [u8], width: usize, height: usize, dw: usize,
    band_1x_rows: usize, opaque_rgb: [u8; 3], threads: usize,
) {
    let ring_stride = 3 * width;
    if threads <= 1 {
        mask_fused_band::<STRIDE, R, G, B, SHIFT>(
            data, flags_1x, ds_word_keep, ds_coarse, ds_aa, &mut ring_1x[..ring_stride],
            width, height, dw, 0, opaque_rgb,
        );
        return;
    }
    let chunk = band_1x_rows * width * STRIDE;
    thread::scope(|s| {
        for (t, (d_c, r_c)) in data.chunks_mut(chunk).zip(ring_1x.chunks_mut(ring_stride)).enumerate() {
            let y0 = t * band_1x_rows;
            s.spawn(move || {
                mask_fused_band::<STRIDE, R, G, B, SHIFT>(
                    d_c, flags_1x, ds_word_keep, ds_coarse, ds_aa, r_c, width, height, dw, y0, opaque_rgb,
                );
            });
        }
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mask_row<const STRIDE: usize, const SHIFT: usize>(
    data_row: &mut [u8], flags_row: &[u8], dh_p: &[u8], dh_c: &[u8], dh_n: &[u8],
    coarse_row: &[u8], aa_row: &[u8], width: usize, opaque_px: &[u8; STRIDE],
) {
    if SHIFT == 0 {
        for (((((px, &fl), (&dp, &dc)), &dn), &coarse), &aa) in data_row.chunks_exact_mut(STRIDE)
            .zip(flags_row).zip(dh_p.iter().zip(dh_c)).zip(dh_n).zip(coarse_row).zip(aa_row)
        {
            if (coarse | dp | dc | dn) == 0 && !(aa != 0 && (fl & 2) != 0) {
                px.copy_from_slice(opaque_px);
            }
        }
    } else {
        let pairs = width >> 1;
        for (((((px2, fl2), (dp2, dc2)), dn2), &coarse), &aa) in data_row.chunks_exact_mut(STRIDE * 2)
            .zip(flags_row.chunks_exact(2))
            .zip(dh_p.chunks_exact(2).zip(dh_c.chunks_exact(2)))
            .zip(dh_n.chunks_exact(2))
            .zip(&coarse_row[..pairs])
            .zip(&aa_row[..pairs])
        {
            if coarse != 0 { continue; }
            let mask_aa = if aa != 0 { 2u8 } else { 0u8 };
            if (dp2[0] | dc2[0] | dn2[0] | (fl2[0] & mask_aa)) == 0 { px2[..STRIDE].copy_from_slice(opaque_px); }
            if (dp2[1] | dc2[1] | dn2[1] | (fl2[1] & mask_aa)) == 0 { px2[STRIDE..].copy_from_slice(opaque_px); }
        }
        if (width & 1) != 0 {
            let (x, dx) = (width - 1, pairs);
            if (coarse_row[dx] | dh_p[x] | dh_c[x] | dh_n[x]) == 0 && !(aa_row[dx] != 0 && (flags_row[x] & 2) != 0) {
                data_row[x * STRIDE..(x + 1) * STRIDE].copy_from_slice(opaque_px);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mask_fused_band<const STRIDE: usize, const R: usize, const G: usize, const B: usize, const SHIFT: usize>(
    data: &mut [u8], flags_1x: &[u8], ds_word_keep: &[u8], ds_coarse: &[u8], ds_aa: &[u8],
    ring: &mut [u8], width: usize, height: usize, dw: usize, y_offset: usize, opaque_rgb: [u8; 3],
) {
    let mut opaque_px = [255u8; STRIDE];
    opaque_px[R] = opaque_rgb[0]; opaque_px[G] = opaque_rgb[1]; opaque_px[B] = opaque_rgb[2];
    let row_bytes = width * STRIDE;
    let band_h = data.len() / row_bytes;
    if band_h == 0 { return; }

    let (mut buf_prev, rest) = ring.split_at_mut(width);
    let (mut buf_curr, mut buf_next) = rest.split_at_mut(width);

    let dy0 = y_offset >> SHIFT;
    compute_dh_row::<SHIFT>(&flags_1x[y_offset * width..(y_offset + 1) * width], &ds_word_keep[dy0 * dw..(dy0 + 1) * dw], buf_curr, width);
    if y_offset == 0 {
        buf_prev.copy_from_slice(buf_curr);
    } else {
        let (y_p, dy_p) = (y_offset - 1, (y_offset - 1) >> SHIFT);
        compute_dh_row::<SHIFT>(&flags_1x[y_p * width..(y_p + 1) * width], &ds_word_keep[dy_p * dw..(dy_p + 1) * dw], buf_prev, width);
    }

    for ly in 0..band_h {
        let (y, dy) = (y_offset + ly, (y_offset + ly) >> SHIFT);
        let coarse_row = &ds_coarse[dy * dw..(dy + 1) * dw];
        let aa_row = &ds_aa[dy * dw..(dy + 1) * dw];
        let flags_row = &flags_1x[y * width..(y + 1) * width];
        let data_row = &mut data[ly * row_bytes..(ly + 1) * row_bytes];
        if y + 1 < height {
            let (y_n, dy_n) = (y + 1, (y + 1) >> SHIFT);
            compute_dh_row::<SHIFT>(&flags_1x[y_n * width..(y_n + 1) * width], &ds_word_keep[dy_n * dw..(dy_n + 1) * dw], buf_next, width);
            mask_row::<STRIDE, SHIFT>(data_row, flags_row, buf_prev, buf_curr, buf_next, coarse_row, aa_row, width, &opaque_px);
            std::mem::swap(&mut buf_prev, &mut buf_curr);
            std::mem::swap(&mut buf_curr, &mut buf_next);
        } else {
            mask_row::<STRIDE, SHIFT>(data_row, flags_row, buf_prev, buf_curr, buf_curr, coarse_row, aa_row, width, &opaque_px);
        }
    }
}

fn histogram_median(hist: &[u32; 256], total: usize) -> u8 {
    let half = (total / 2) as u32;
    let mut acc = 0u32;
    for (v, &c) in hist.iter().enumerate() {
        acc += c;
        if acc > half { return v as u8; }
    }
    255
}

/// Separable row-major binary dilation (`ERODE=false`) or erosion (`ERODE=true`).
#[allow(clippy::too_many_arguments)]
fn morph_box_row_major<const ERODE: bool>(
    src: &[u8], tmp: &mut [u8], dst: &mut [u8], acc: &mut [u16],
    width: usize, height: usize, rx: usize, ry: usize,
) {
    if width == 0 || height == 0 { return; }
    let hit = |v: u8| u16::from(if ERODE { v == 0 } else { v != 0 });
    let out_bit = |c: u16| u8::from(if ERODE { c == 0 } else { c > 0 });

    // Horizontal pass
    if width > 2 * rx + 1 {
        let (mid_end, mid_len) = (width - rx - 1, width - 2 * rx - 1);
        for y in 0..height {
            let s_row = &src[y * width..(y + 1) * width];
            let t_row = &mut tmp[y * width..(y + 1) * width];
            let mut count: u16 = s_row[..=rx].iter().map(|&v| hit(v)).sum();
            for (x, t) in t_row[..rx].iter_mut().enumerate() {
                *t = out_bit(count);
                count += hit(s_row[x + rx + 1]);
            }
            for ((t, &lo), &hi) in t_row[rx..mid_end].iter_mut().zip(&s_row[..mid_len]).zip(&s_row[2 * rx + 1..2 * rx + 1 + mid_len]) {
                *t = out_bit(count);
                count = count + hit(hi) - hit(lo);
            }
            for (t, &lo) in t_row[mid_end..width].iter_mut().zip(&s_row[mid_end - rx..width - rx]) {
                *t = out_bit(count);
                count -= hit(lo);
            }
        }
    } else {
        for y in 0..height {
            let (row, init_end) = (y * width, rx.min(width - 1));
            let mut count: u16 = src[row..=row + init_end].iter().map(|&v| hit(v)).sum();
            for x in 0..width {
                tmp[row + x] = out_bit(count);
                if x >= rx { count -= hit(src[row + x - rx]); }
                if x + rx + 1 < width { count += hit(src[row + x + rx + 1]); }
            }
        }
    }

    // SIMD-friendly bitwise vertical fast paths (tmp values are 0 or 1)
    if ry == 1 {
        for y in 0..height {
            let r0 = &tmp[y.saturating_sub(1) * width..(y.saturating_sub(1) + 1) * width];
            let r1 = &tmp[y * width..(y + 1) * width];
            let r2 = &tmp[(y + 1).min(height - 1) * width..((y + 1).min(height - 1) + 1) * width];
            for (((d, &a), &b), &c) in dst[y * width..(y + 1) * width].iter_mut().zip(r0).zip(r1).zip(r2) {
                *d = if ERODE { a & b & c } else { a | b | c };
            }
        }
        return;
    }
    if !ERODE && ry == 2 && height >= 5 {
        for y in 0..height {
            let r0 = &tmp[y.saturating_sub(2) * width..(y.saturating_sub(2) + 1) * width];
            let r1 = &tmp[y.saturating_sub(1) * width..(y.saturating_sub(1) + 1) * width];
            let r2 = &tmp[y * width..(y + 1) * width];
            let r3 = &tmp[(y + 1).min(height - 1) * width..((y + 1).min(height - 1) + 1) * width];
            let r4 = &tmp[(y + 2).min(height - 1) * width..((y + 2).min(height - 1) + 1) * width];
            for (((((d, &a), &b), &c), &e), &f) in dst[y * width..(y + 1) * width].iter_mut().zip(r0).zip(r1).zip(r2).zip(r3).zip(r4) {
                *d = a | b | c | e | f;
            }
        }
        return;
    }

    // General fused vertical pass (`tmp` is 0/1 so ERODE uses `v ^ 1`)
    let acc_w = &mut acc[..width];
    acc_w.fill(0);
    let tmp_hit = |v: u8| if ERODE { (v ^ 1) as u16 } else { v as u16 };
    for y in 0..=ry.min(height - 1) {
        for (a, &v) in acc_w.iter_mut().zip(&tmp[y * width..(y + 1) * width]) { *a += tmp_hit(v); }
    }
    for y in 0..height {
        let d_row = &mut dst[y * width..(y + 1) * width];
        let (sub, add) = (y >= ry && y + 1 < height, y + ry + 1 < height);
        match (sub, add) {
            (true, true) => {
                let lo = &tmp[(y - ry) * width..(y - ry + 1) * width];
                let hi = &tmp[(y + ry + 1) * width..(y + ry + 2) * width];
                for (((d, a), &l), &h) in d_row.iter_mut().zip(acc_w.iter_mut()).zip(lo).zip(hi) {
                    *d = out_bit(*a);
                    *a = *a + tmp_hit(h) - tmp_hit(l);
                }
            }
            (false, true) => {
                let hi = &tmp[(y + ry + 1) * width..(y + ry + 2) * width];
                for ((d, a), &h) in d_row.iter_mut().zip(acc_w.iter_mut()).zip(hi) {
                    *d = out_bit(*a);
                    *a += tmp_hit(h);
                }
            }
            (true, false) => {
                let lo = &tmp[(y - ry) * width..(y - ry + 1) * width];
                for ((d, a), &l) in d_row.iter_mut().zip(acc_w.iter_mut()).zip(lo) {
                    *d = out_bit(*a);
                    *a -= tmp_hit(l);
                }
            }
            (false, false) => {
                for (d, &a) in d_row.iter_mut().zip(acc_w.iter()) { *d = out_bit(a); }
            }
        }
    }
}

/// Division-free scanline border flood-fill using a `(u16, u16)` DFS stack.
fn fill_holes_submask(mask: &[u8], visited: &mut [u8], stack: &mut Vec<(u16, u16)>, w: usize, h: usize) {
    visited.fill(0);
    stack.clear();
    if w == 0 || h == 0 { return; }
    let mut seed = |x: usize, y: usize| {
        let idx = y * w + x;
        if mask[idx] == 0 && visited[idx] == 0 {
            visited[idx] = 1;
            stack.push((x as u16, y as u16));
        }
    };
    for x in 0..w { seed(x, 0); seed(x, h - 1); }
    for y in 0..h { seed(0, y); seed(w - 1, y); }

    while let Some((cx, cy)) = stack.pop() {
        let (y, row) = (cy as usize, cy as usize * w);
        let mut lx = cx as usize;
        while lx > 0 && mask[row + lx - 1] == 0 && visited[row + lx - 1] == 0 {
            lx -= 1; visited[row + lx] = 1;
        }
        let mut rx = cx as usize;
        while rx + 1 < w && mask[row + rx + 1] == 0 && visited[row + rx + 1] == 0 {
            rx += 1; visited[row + rx] = 1;
        }
        for ny in [y.checked_sub(1), (y + 1 < h).then_some(y + 1)].into_iter().flatten() {
            let nrow = ny * w;
            let mut in_span = false;
            for x in lx..=rx {
                let idx = nrow + x;
                if mask[idx] == 0 && visited[idx] == 0 {
                    if !in_span { visited[idx] = 1; stack.push((x as u16, ny as u16)); in_span = true; }
                } else {
                    in_span = false;
                }
            }
        }
    }
}

fn close_horizontal_border_gaps(mask: &mut [u8], width: usize, height: usize, max_gap: usize) {
    if width == 0 || height == 0 { return; }
    for row_y in [0, height - 1] {
        let row = row_y * width;
        let mut last_on: Option<usize> = None;
        for x in 0..width {
            if mask[row + x] != 0 {
                if let Some(prev) = last_on {
                    if x - prev > 1 && x - prev <= max_gap { mask[row + prev + 1..row + x].fill(1); }
                }
                last_on = Some(x);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_and_light_backdrops_invert_to_high_contrast_opaque_fill() {
        let (w, h) = (160usize, 80usize);
        let mut filter = ChatOpaqueFilter::new(FilterConfig::default());

        let mut dark_frame = vec![0u8; w * h * 4];
        for px in dark_frame.chunks_exact_mut(4) { px.copy_from_slice(&[45, 50, 60, 255]); }
        for y in 30..36 {
            for x in 20..120 { dark_frame[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&[230, 230, 230, 255]); }
        }
        assert_eq!(filter.filter_rgba_in_place(&mut dark_frame, w, h), BackdropPolarity::Dark);
        assert_eq!(&dark_frame[0..4], &[0, 0, 0, 255]);
        let text_px = (33 * w + 50) * 4;
        assert_eq!(&dark_frame[text_px..text_px + 4], &[230, 230, 230, 255]);

        let mut light_frame = vec![0u8; w * h * 4];
        for px in light_frame.chunks_exact_mut(4) { px.copy_from_slice(&[215, 220, 226, 255]); }
        for y in 30..36 {
            for x in 20..120 { light_frame[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&[25, 30, 35, 255]); }
        }
        assert_eq!(filter.filter_rgba_in_place(&mut light_frame, w, h), BackdropPolarity::Light);
        assert_eq!(&light_frame[0..4], &[255, 255, 255, 255]);
        assert_eq!(&light_frame[text_px..text_px + 4], &[25, 30, 35, 255]);
    }

    #[test]
    fn dim_background_ghost_text_is_removed_while_real_text_survives() {
        let (w, h) = (160usize, 100usize);
        let mut filter = ChatOpaqueFilter::new(FilterConfig::default());
        let mut frame = vec![0u8; w * h * 4];
        for px in frame.chunks_exact_mut(4) { px.copy_from_slice(&[38, 35, 59, 255]); }
        for y in 20..26 {
            for x in 20..80 { frame[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&[78, 78, 88, 255]); }
        }
        for y in 60..66 {
            for x in 20..80 { frame[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&[205, 205, 210, 255]); }
        }
        assert_eq!(filter.filter_rgba_in_place(&mut frame, w, h), BackdropPolarity::Dark);
        assert_eq!(&frame[(23 * w + 50) * 4..(23 * w + 50) * 4 + 4], &[0, 0, 0, 255]);
        assert_eq!(&frame[(63 * w + 50) * 4..(63 * w + 50) * 4 + 4], &[205, 205, 210, 255]);
    }

    #[test]
    fn odd_dimensions_and_downsampled_multithreaded_path_preserve_text() {
        let (w, h) = (641usize, 481usize);
        let mut cfg = FilterConfig::default();
        cfg.downsample_pixel_threshold = 0;
        cfg.max_threads = Some(2);
        let mut filter = ChatOpaqueFilter::new(cfg);
        let mut frame = vec![0u8; w * h * 4];
        for px in frame.chunks_exact_mut(4) { px.copy_from_slice(&[40, 44, 52, 255]); }
        for y in 200..216 {
            for x in 100..400 { frame[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&[235, 235, 240, 255]); }
        }
        assert_eq!(filter.filter_bgra_in_place(&mut frame, w, h), BackdropPolarity::Dark);
        assert_eq!(&frame[0..4], &[0, 0, 0, 255]);
        let text_px = (208 * w + 250) * 4;
        assert_eq!(&frame[text_px..text_px + 4], &[235, 235, 240, 255]);
    }
}