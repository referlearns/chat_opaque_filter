//! High-performance, zero-dependency generic Rust filter that converts any
//! semi-translucent chat background into a high-contrast opaque backdrop for
//! OCR (including CJK/non-Latin scripts) and frame diff detection.
//!
//! Performance optimizations included:
//! - **Multi-threading via `std::thread::scope`** (no external crates):
//!   full-resolution 1x passes (classification, horizontal dilation, and in-place
//!   masking) run across disjoint horizontal row bands with zero locks or contention.
//! - **`const`-generic specialization** (`STRIDE`, `R`, `G`, `B`, `DARK`):
//!   eliminates per-pixel branches and bounds checks in hot loops.
//! - **Adaptive auxiliary grid (`ds`) downsampling**:
//!   `<= 300k px` -> `1x`, `> 300k px` -> `1/2x` (4x fewer pixels for blur,
//!   speech bubbles, banners, stickers, and speckle filtering).
//! - **Minimal 1x memory traffic**: `text_core` and `text_soft` are packed into a
//!   single `flags_1x` buffer, vertical 3x3 dilation is fused into the final
//!   in-place pass, and zero heap allocations occur after the first tick.
//!
//! # Pipeline Integration Example
//! ```rust,ignore
//! use chat_opaque_filter::{ChatOpaqueFilter, FilterConfig};
//!
//! let mut filter = ChatOpaqueFilter::new(FilterConfig::default());
//!
//! // Right after capturing the chat region:
//! let mut frame_bgra: Vec<u8> = capturer.capture_region()?;
//! let polarity = filter.filter_bgra_in_place(&mut frame_bgra, width, height);
//!
//! if diff_detector.has_changed(&frame_bgra) {
//!     // Forward to OCR / cache / LLM / overlay
//! }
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
        let mut cfg = Self::default();
        // 0.0 -> 22, 0.5 -> 36, 1.0 -> 64
        cfg.text_strong_threshold = if t <= 0.5 {
            (22.0 + (t / 0.5) * 14.0).round() as i32
        } else {
            (36.0 + ((t - 0.5) / 0.5) * 28.0).round() as i32
        };
        // 0.0 -> 8, 0.5 -> 12, 1.0 -> 22
        cfg.text_soft_threshold = if t <= 0.5 {
            (8.0 + (t / 0.5) * 4.0).round() as i32
        } else {
            (12.0 + ((t - 0.5) / 0.5) * 10.0).round() as i32
        };
        // 0.0 -> 0.00002, 0.5 -> 0.00004, 1.0 -> 0.00010
        cfg.speckle_min_word_ratio = if t <= 0.5 {
            0.00002 + (t / 0.5) * 0.00002
        } else {
            0.00004 + ((t - 0.5) / 0.5) * 0.00006
        };
        // 0.0 -> 45, 0.5 -> 68, 1.0 -> 96
        cfg.min_cluster_fg_contrast = if t <= 0.5 {
            (45.0 + (t / 0.5) * 23.0).round() as i32
        } else {
            (68.0 + ((t - 0.5) / 0.5) * 28.0).round() as i32
        };
        cfg
    }
}

/// Reusable filter with pre-allocated scratch buffers (zero allocations per frame after warmup).
pub struct ChatOpaqueFilter {
    config: FilterConfig,
    num_threads: usize,
    width: usize,
    height: usize,
    ds_w: usize,
    ds_h: usize,
    // Only 2 full-resolution 1x buffers
    flags_1x: Vec<u8>,
    dil_h_1x: Vec<u8>,
    // Auxiliary grid `ds` buffers (1x or 1/2x depending on resolution)
    ds_rgb: Vec<u8>,
    ds_blur_tmp: Vec<u8>,
    ds_blur: Vec<u8>,
    ds_tc_raw: Vec<u8>,
    ds_tc: Vec<u8>,
    ds_word_keep: Vec<u8>,
    ds_dil_aa: Vec<u8>,
    ds_in_cb: Vec<u8>,
    ds_sec_strong: Vec<u8>,
    ds_global_fg: Vec<u8>,
    ds_near_text: Vec<u8>,
    ds_dil_tmp: Vec<u8>,
    ds_dil_out: Vec<u8>,
    ds_bubble_mask: Vec<u8>,
    ds_coarse_mask: Vec<u8>,
    ds_visited: Vec<u8>,
    ds_bubble_visited: Vec<u8>,
    // Row-major accumulators and reusable DFS stacks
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

impl ChatOpaqueFilter {
    pub fn new(config: FilterConfig) -> Self {
        let auto_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8);
        let num_threads = config.max_threads.unwrap_or(auto_threads).max(1);
        Self {
            config,
            num_threads,
            width: 0,
            height: 0,
            ds_w: 0,
            ds_h: 0,
            flags_1x: Vec::new(),
            dil_h_1x: Vec::new(),
            ds_rgb: Vec::new(),
            ds_blur_tmp: Vec::new(),
            ds_blur: Vec::new(),
            ds_tc_raw: Vec::new(),
            ds_tc: Vec::new(),
            ds_word_keep: Vec::new(),
            ds_dil_aa: Vec::new(),
            ds_in_cb: Vec::new(),
            ds_sec_strong: Vec::new(),
            ds_global_fg: Vec::new(),
            ds_near_text: Vec::new(),
            ds_dil_tmp: Vec::new(),
            ds_dil_out: Vec::new(),
            ds_bubble_mask: Vec::new(),
            ds_coarse_mask: Vec::new(),
            ds_visited: Vec::new(),
            ds_bubble_visited: Vec::new(),
            blur_acc_r: Vec::new(),
            blur_acc_g: Vec::new(),
            blur_acc_b: Vec::new(),
            row_acc_ds: Vec::new(),
            stack: Vec::new(),
            comp_coords: Vec::new(),
            sub_mask: Vec::new(),
            sub_visited: Vec::new(),
            pad_a: Vec::new(),
            pad_b: Vec::new(),
            pad_c: Vec::new(),
            pad_acc: Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub fn config_mut(&mut self) -> &mut FilterConfig {
        &mut self.config
    }

    #[allow(dead_code)]
    pub fn filter_rgba_in_place(
        &mut self,
        data: &mut [u8],
        width: usize,
        height: usize,
    ) -> BackdropPolarity {
        self.filter_in_place(data, width, height, PixelFormat::Rgba)
    }

    #[allow(dead_code)]
    pub fn filter_bgra_in_place(
        &mut self,
        data: &mut [u8],
        width: usize,
        height: usize,
    ) -> BackdropPolarity {
        self.filter_in_place(data, width, height, PixelFormat::Bgra)
    }

    #[allow(dead_code)]
    pub fn filter_rgb_in_place(
        &mut self,
        data: &mut [u8],
        width: usize,
        height: usize,
    ) -> BackdropPolarity {
        self.filter_in_place(data, width, height, PixelFormat::Rgb)
    }

    /// Runs the full filter in-place and returns the detected backdrop polarity.
    pub fn filter_in_place(
        &mut self,
        data: &mut [u8],
        width: usize,
        height: usize,
        format: PixelFormat,
    ) -> BackdropPolarity {
        let stride = match format {
            PixelFormat::Rgb => 3,
            PixelFormat::Rgba | PixelFormat::Bgra => 4,
        };
        let n = width.saturating_mul(height);
        if n == 0
            || width > u16::MAX as usize
            || height > u16::MAX as usize
            || data.len() < n.saturating_mul(stride)
        {
            return BackdropPolarity::Dark;
        }

        // Adaptive downsampling for the auxiliary `ds` grid:
        // > 300k px -> 1/2x (4x fewer pixels, best balance between sharpness and speed), else -> 1x
        let shift: usize = if n > self.config.downsample_pixel_threshold { 1 } else { 0 };
        let scale: usize = 1 << shift;
        let dw = (width + scale - 1) >> shift;
        let dh = (height + scale - 1) >> shift;
        let dn = dw * dh;
        let active_threads = self.config.max_threads.unwrap_or(self.num_threads).max(1);
        let threads = if n >= 200_000 { active_threads } else { 1 };

        self.ensure_buffers(width, height, dw, dh);

        // 1. Extract `ds_rgb` grid and compute global medians in O(dn) via histograms
        let mut hist_luma = [0u32; 256];
        let mut hist_r = [0u32; 256];
        let mut hist_g = [0u32; 256];
        let mut hist_b = [0u32; 256];

        let (r_off, g_off, b_off) = match format {
            PixelFormat::Rgb | PixelFormat::Rgba => (0usize, 1usize, 2usize),
            PixelFormat::Bgra => (2usize, 1usize, 0usize),
        };

        for dy in 0..dh {
            let sy = (dy << shift).min(height - 1);
            let src_row = sy * width;
            let dst_row = dy * dw;
            for dx in 0..dw {
                let sx = (dx << shift).min(width - 1);
                let base = (src_row + sx) * stride;
                let r = data[base + r_off];
                let g = data[base + g_off];
                let b = data[base + b_off];
                let o = (dst_row + dx) * 3;
                self.ds_rgb[o] = r;
                self.ds_rgb[o + 1] = g;
                self.ds_rgb[o + 2] = b;

                let luma = ((77u32 * r as u32 + 150u32 * g as u32 + 29u32 * b as u32) >> 8) as usize;
                hist_luma[luma] += 1;
                hist_r[r as usize] += 1;
                hist_g[g as usize] += 1;
                hist_b[b as usize] += 1;
            }
        }

        let bg_luma = histogram_median(&hist_luma, dn) as i32;
        let bg_med = [
            histogram_median(&hist_r, dn) as i32,
            histogram_median(&hist_g, dn) as i32,
            histogram_median(&hist_b, dn) as i32,
        ];
        let polarity = self.config.override_polarity.unwrap_or(
            if bg_luma < self.config.backdrop_luma_split {
                BackdropPolarity::Dark
            } else {
                BackdropPolarity::Light
            },
        );
        let is_dark_bg = polarity == BackdropPolarity::Dark;
        let opaque_rgb = self.config.override_opaque_rgb.unwrap_or(if is_dark_bg {
            [0, 0, 0]
        } else {
            [255, 255, 255]
        });

        // 2. Separable row-major RGB box blur on `ds_rgb`
        let blur_k = ((dw.min(dh) as f32 * self.config.blur_radius_scale) as usize).clamp(5, 11) | 1;
        let blur_r = blur_k / 2;
        box_blur_rgb_row_major(
            &self.ds_rgb,
            &mut self.ds_blur_tmp,
            &mut self.ds_blur,
            &mut self.blur_acc_r,
            &mut self.blur_acc_g,
            &mut self.blur_acc_b,
            dw,
            dh,
            blur_r,
        );

        let bright_bubble_luma = (bg_luma + 55).max(135);
        let bright_banner_max = (bg_luma + 65).max(165);
        let dark_bubble_luma = (bg_luma - 55).min(120);
        let global_bright_thr = (bg_luma + 55).max(115);
        let global_dark_thr = (bg_luma - 55).min(140);

        for idx in 0..dn {
            let o = idx * 3;
            let br = self.ds_blur[o] as i32;
            let bg = self.ds_blur[o + 1] as i32;
            let bb = self.ds_blur[o + 2] as i32;
            let bl = (77 * br + 150 * bg + 29 * bb) >> 8;
            let bm = br.max(bg).max(bb);

            let r = self.ds_rgb[o] as i32;
            let g = self.ds_rgb[o + 1] as i32;
            let b = self.ds_rgb[o + 2] as i32;
            let (in_cb, gfg) = if is_dark_bg {
                (
                    bl > bright_bubble_luma || bm > bright_banner_max,
                    r.max(g).max(b) > global_bright_thr,
                )
            } else {
                (bl < dark_bubble_luma, r.min(g).min(b) < global_dark_thr)
            };
            self.ds_in_cb[idx] = u8::from(in_cb);
            self.ds_global_fg[idx] = u8::from(gfg);
            self.ds_tc_raw[idx] = 0;
            self.ds_sec_strong[idx] = 0;
            self.ds_bubble_mask[idx] = 0;
            self.ds_coarse_mask[idx] = 0;
        }

        // 3. Multi-threaded 1x text hysteresis across row bands (`const` generics)
        let strong_thr = self.config.text_strong_threshold;
        let soft_thr = self.config.text_soft_threshold;
        let band_ds_rows = dh.div_ceil(threads).max(1);
        let band_1x_rows = band_ds_rows << shift;

        classify_parallel(
            data,
            &self.ds_blur,
            &self.ds_in_cb,
            &mut self.flags_1x,
            &mut self.ds_tc_raw,
            &mut self.ds_sec_strong,
            width,
            dw,
            shift,
            band_1x_rows,
            band_ds_rows,
            strong_thr,
            soft_thr,
            bg_luma,
            format,
            is_dark_bg,
            threads,
        );

        // 3b. Isolated-speckle & dim ghost-text suppression on the `ds` grid
        if self.config.enable_speckle_filter {
            self.suppress_isolated_speckles_ds();
        } else {
            self.ds_word_keep[..dn].fill(1);
            self.ds_tc[..dn].copy_from_slice(&self.ds_tc_raw[..dn]);
        }

        // OPTIONAL IMPROVEMENT 1 (single-frame, 100% generic and adaptive):
        // On highly transparent chats over busy 2D/pixel-art scenes with sharp local contrast (e.g., MapleStory),
        // small sprites/leaves/bricks can exceed `text_strong_threshold` and cluster into speckles.
        // To clean these up without hardcoding game-specific colors:
        //   a) Noise-adaptive threshold: estimate the ~85-90th percentile of `pos_diff` (or `neg_diff`
        //      on light backdrops) across the crop and dynamically raise `strong_thr` on textured scenes
        //      (e.g., `strong_thr = config.text_strong_threshold.max(bg_noise_p90 + 15)`), or raise
        //      `FilterConfig::text_strong_threshold` to ~55-65 for such games.
        //   b) Horizontal text-line density profile: project `ds_tc` per row (`row_sum[y]`) and retain
        //      only horizontal bands that form continuous text lines (plus `ds_bubble_mask` / `ds_coarse_mask`),
        //      discarding scattered patches that do not belong to any chat row.

        // 4. Generic opaque speech-bubble detection + morphological opening on `ds`
        if self.config.enable_bubbles {
            self.detect_opaque_bubbles_ds(bg_med, bg_luma, is_dark_bg);
        }

        // 4b. Preserve horizontal highlight/megaphone banners containing inverted-contrast text
        if self.config.enable_banners {
            self.detect_highlight_banners_ds();
        }

        // 5. Preserve large non-text UI blocks (stickers/emojis) outside bubbles
        if self.config.enable_stickers {
            self.detect_stickers_ds();
        }

        for idx in 0..dn {
            if self.ds_bubble_mask[idx] != 0 {
                self.ds_coarse_mask[idx] = 1;
            }
        }

        // 6. Anti-aliasing hysteresis radius on `ds` + parallel 3-tap horizontal dilation at 1x
        let ds_aa_r = if shift == 0 { (dw.min(dh) / 360).clamp(2, 3) } else { 1 };
        dilate_box_row_major(
            &self.ds_tc,
            &mut self.ds_dil_tmp,
            &mut self.ds_dil_aa,
            &mut self.row_acc_ds,
            dw,
            dh,
            ds_aa_r,
            ds_aa_r,
        );

        dilate_horiz_3tap_parallel(
            &self.flags_1x,
            &self.ds_word_keep,
            &mut self.dil_h_1x,
            width,
            dw,
            shift,
            band_1x_rows,
            threads,
        );

        // OPTIONAL IMPROVEMENT 2 (temporal stability across ticks, 100% generic for any chat):
        // Because this filter runs periodically in a real-time capture loop, you can store `prev_ds_rgb: Vec<u8>`
        // and `prev_ds_mask: Vec<u8>` inside `ChatOpaqueFilter` to separate static UI from moving backgrounds
        // regardless of color or transparency:
        //   - Compute `frame_diff(idx) = max(|r - prev_r|, |g - prev_g|, |b - prev_b|)`.
        //   - When the chat has not scrolled (low global fraction of strongly changed pixels in text rows),
        //     keep only temporally stable foreground pixels (`frame_diff <= 12` present in consecutive ticks,
        //     or a temporal intersection that resets automatically upon scroll or new-message arrival).
        //   - This removes even near-transparent high-contrast backgrounds (2D sprites, 3D particles,
        //     cobblestones, or moving camera) while keeping chat text intact for OCR.

        // 7. Parallel in-place masking fused with the 3-tap vertical dilation pass
        mask_parallel(
            data,
            &self.flags_1x,
            &self.dil_h_1x,
            &self.ds_coarse_mask,
            &self.ds_dil_aa,
            width,
            height,
            dw,
            shift,
            band_1x_rows,
            opaque_rgb,
            format,
            threads,
        );

        polarity
    }

    fn ensure_buffers(&mut self, width: usize, height: usize, dw: usize, dh: usize) {
        let n = width * height;
        let dn = dw * dh;
        if self.width == width
            && self.height == height
            && self.ds_w == dw
            && self.ds_h == dh
            && self.flags_1x.len() == n
        {
            return;
        }
        self.width = width;
        self.height = height;
        self.ds_w = dw;
        self.ds_h = dh;

        self.flags_1x.resize(n, 0);
        self.dil_h_1x.resize(n, 0);

        self.ds_rgb.resize(dn * 3, 0);
        self.ds_blur_tmp.resize(dn * 3, 0);
        self.ds_blur.resize(dn * 3, 0);
        self.ds_tc_raw.resize(dn, 0);
        self.ds_tc.resize(dn, 0);
        self.ds_word_keep.resize(dn, 0);
        self.ds_dil_aa.resize(dn, 0);
        self.ds_in_cb.resize(dn, 0);
        self.ds_sec_strong.resize(dn, 0);
        self.ds_global_fg.resize(dn, 0);
        self.ds_near_text.resize(dn, 0);
        self.ds_dil_tmp.resize(dn, 0);
        self.ds_dil_out.resize(dn, 0);
        self.ds_bubble_mask.resize(dn, 0);
        self.ds_coarse_mask.resize(dn, 0);
        self.ds_visited.resize(dn, 0);
        self.ds_bubble_visited.resize(dn, 0);

        self.blur_acc_r.resize(dw, 0);
        self.blur_acc_g.resize(dw, 0);
        self.blur_acc_b.resize(dw, 0);
        self.row_acc_ds.resize(dw, 0);
    }

    fn suppress_isolated_speckles_ds(&mut self) {
        let w = self.ds_w;
        let h = self.ds_h;
        let n = w * h;
        let rx = (w / 90).clamp(2, 8);
        let ry = (h / 200).clamp(1, 3);
        let min_word_px = ((n as f32 * self.config.speckle_min_word_ratio) as usize).max(4);
        let min_fg_contrast = self.config.min_cluster_fg_contrast;
        let drop_edge_slivers = self.config.drop_clipped_edge_slivers;

        dilate_box_row_major(
            &self.ds_tc_raw,
            &mut self.ds_dil_tmp,
            &mut self.ds_dil_out,
            &mut self.row_acc_ds,
            w,
            h,
            rx,
            ry,
        );
        self.ds_tc[..n].fill(0);
        self.ds_word_keep[..n].fill(0);
        self.ds_visited[..n].fill(0);

        for sy in 0..h {
            let row = sy * w;
            for sx in 0..w {
                let start = row + sx;
                if self.ds_dil_out[start] == 0 || self.ds_visited[start] != 0 {
                    continue;
                }
                self.comp_coords.clear();
                self.stack.clear();
                self.ds_visited[start] = 1;
                self.stack.push((sx as u16, sy as u16));

                let mut raw_cnt = 0usize;
                let mut in_cb_cnt = 0usize;
                let mut peak1 = 0i32;
                let mut peak2 = 0i32;
                let (mut raw_min_y, mut raw_max_y) = (h, 0usize);
                while let Some((cx, cy)) = self.stack.pop() {
                    let x = cx as usize;
                    let y = cy as usize;
                    let idx = y * w + x;
                    self.comp_coords.push((cx, cy));
                    let tc_val = self.ds_tc_raw[idx];
                    if tc_val != 0 {
                        raw_cnt += 1;
                        raw_min_y = raw_min_y.min(y);
                        raw_max_y = raw_max_y.max(y);
                        if self.ds_in_cb[idx] != 0 {
                            in_cb_cnt += 1;
                        } else {
                            let delta = tc_val as i32;
                            if delta > peak1 {
                                peak2 = peak1;
                                peak1 = delta;
                            } else if delta > peak2 {
                                peak2 = delta;
                            }
                        }
                    }
                    if x > 0 && self.ds_dil_out[idx - 1] != 0 && self.ds_visited[idx - 1] == 0 {
                        self.ds_visited[idx - 1] = 1;
                        self.stack.push((cx - 1, cy));
                    }
                    if x + 1 < w && self.ds_dil_out[idx + 1] != 0 && self.ds_visited[idx + 1] == 0 {
                        self.ds_visited[idx + 1] = 1;
                        self.stack.push((cx + 1, cy));
                    }
                    if y > 0 && self.ds_dil_out[idx - w] != 0 && self.ds_visited[idx - w] == 0 {
                        self.ds_visited[idx - w] = 1;
                        self.stack.push((cx, cy - 1));
                    }
                    if y + 1 < h && self.ds_dil_out[idx + w] != 0 && self.ds_visited[idx + w] == 0 {
                        self.ds_visited[idx + w] = 1;
                        self.stack.push((cx, cy + 1));
                    }
                }

                let is_clipped_sliver = drop_edge_slivers
                    && raw_cnt > 0
                    && (raw_min_y <= 1 || raw_max_y + 2 >= h)
                    && (raw_max_y - raw_min_y + 1) <= 2;
                let passes_fg_contrast =
                    min_fg_contrast <= 0 || in_cb_cnt > 0 || peak2 >= min_fg_contrast;

                if self.comp_coords.len() >= min_word_px * 3
                    && raw_cnt >= min_word_px
                    && passes_fg_contrast
                    && !is_clipped_sliver
                {
                    for &(cx, cy) in &self.comp_coords {
                        let idx = (cy as usize) * w + (cx as usize);
                        self.ds_word_keep[idx] = 1;
                        if self.ds_tc_raw[idx] != 0 {
                            self.ds_tc[idx] = 1;
                        }
                    }
                }
            }
        }
    }

    fn detect_opaque_bubbles_ds(&mut self, bg_med: [i32; 3], bg_luma: i32, is_dark_bg: bool) {
        let w = self.ds_w;
        let h = self.ds_h;
        let n = w * h;

        let seed_r = (w.min(h) / 160).clamp(2, 3);
        dilate_box_row_major(
            &self.ds_tc,
            &mut self.ds_dil_tmp,
            &mut self.ds_near_text,
            &mut self.row_acc_ds,
            w,
            h,
            seed_r,
            seed_r,
        );

        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                if self.ds_near_text[idx] == 0 || self.ds_tc[idx] != 0 {
                    self.ds_near_text[idx] = 0;
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let (mut r_min, mut r_max) = (255u8, 0u8);
                let (mut g_min, mut g_max) = (255u8, 0u8);
                let (mut b_min, mut b_max) = (255u8, 0u8);
                for yy in y0..=y1 {
                    let rrow = yy * w;
                    for xx in x0..=x1 {
                        let o = (rrow + xx) * 3;
                        let (r, g, b) = (self.ds_rgb[o], self.ds_rgb[o + 1], self.ds_rgb[o + 2]);
                        r_min = r_min.min(r);
                        r_max = r_max.max(r);
                        g_min = g_min.min(g);
                        g_max = g_max.max(g);
                        b_min = b_min.min(b);
                        b_max = b_max.max(b);
                    }
                }
                if (r_max - r_min).max(g_max - g_min).max(b_max - b_min) > 4 {
                    self.ds_near_text[idx] = 0;
                }
            }
        }

        let min_bubble_area = ((n as f32 * self.config.min_bubble_ratio) as usize).max(80);
        let max_bubble_area = (n as f32 * self.config.max_bubble_ratio) as usize;
        let tol = self.config.bubble_color_tolerance;
        let max_std = self.config.max_bubble_color_std;
        let max_border_gap = (w / 16).max(6);
        let open_r = (w.min(h) / 260).clamp(1, 4);

        self.ds_bubble_visited[..n].fill(0);

        for sy in 0..h {
            let row = sy * w;
            for sx in 0..w {
                let seed = row + sx;
                if self.ds_near_text[seed] == 0 || self.ds_bubble_visited[seed] != 0 {
                    continue;
                }
                let so = seed * 3;
                let sr = self.ds_rgb[so] as i32;
                let sg = self.ds_rgb[so + 1] as i32;
                let sb = self.ds_rgb[so + 2] as i32;

                let dist_bg = (sr - bg_med[0])
                    .abs()
                    .max((sg - bg_med[1]).abs())
                    .max((sb - bg_med[2]).abs());
                if dist_bg <= 10 {
                    self.ds_bubble_visited[seed] = 1;
                    continue;
                }
                let seed_luma = (77 * sr + 150 * sg + 29 * sb) >> 8;
                let luma_sep = if is_dark_bg {
                    seed_luma - bg_luma
                } else {
                    bg_luma - seed_luma
                };

                self.comp_coords.clear();
                self.stack.clear();
                self.ds_bubble_visited[seed] = 1;
                self.stack.push((sx as u16, sy as u16));

                let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0usize, 0usize);
                let (mut sum_r, mut sum_g, mut sum_b) = (0u64, 0u64, 0u64);
                let (mut sq_r, mut sq_g, mut sq_b) = (0u64, 0u64, 0u64);

                while let Some((cx, cy)) = self.stack.pop() {
                    let x = cx as usize;
                    let y = cy as usize;
                    let idx = y * w + x;
                    self.comp_coords.push((cx, cy));
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);

                    let o = idx * 3;
                    let pr = self.ds_rgb[o] as u64;
                    let pg = self.ds_rgb[o + 1] as u64;
                    let pb = self.ds_rgb[o + 2] as u64;
                    sum_r += pr;
                    sum_g += pg;
                    sum_b += pb;
                    sq_r += pr * pr;
                    sq_g += pg * pg;
                    sq_b += pb * pb;

                    if x > 0 {
                        let nb = idx - 1;
                        if self.ds_bubble_visited[nb] == 0
                            && within_tol(&self.ds_rgb, nb * 3, sr, sg, sb, tol)
                        {
                            self.ds_bubble_visited[nb] = 1;
                            self.stack.push((cx - 1, cy));
                        }
                    }
                    if x + 1 < w {
                        let nb = idx + 1;
                        if self.ds_bubble_visited[nb] == 0
                            && within_tol(&self.ds_rgb, nb * 3, sr, sg, sb, tol)
                        {
                            self.ds_bubble_visited[nb] = 1;
                            self.stack.push((cx + 1, cy));
                        }
                    }
                    if y > 0 {
                        let nb = idx - w;
                        if self.ds_bubble_visited[nb] == 0
                            && within_tol(&self.ds_rgb, nb * 3, sr, sg, sb, tol)
                        {
                            self.ds_bubble_visited[nb] = 1;
                            self.stack.push((cx, cy - 1));
                        }
                    }
                    if y + 1 < h {
                        let nb = idx + w;
                        if self.ds_bubble_visited[nb] == 0
                            && within_tol(&self.ds_rgb, nb * 3, sr, sg, sb, tol)
                        {
                            self.ds_bubble_visited[nb] = 1;
                            self.stack.push((cx, cy + 1));
                        }
                    }
                }

                let area = self.comp_coords.len();
                if area < min_bubble_area || area > max_bubble_area {
                    continue;
                }
                let bw = max_x - min_x + 1;
                let bh = max_y - min_y + 1;
                if (min_x == 0 && max_x + 1 >= w) || (bh > (h * 45) / 100 && bw > (w * 55) / 100) {
                    continue;
                }

                let af = area as f64;
                let std_r = ((sq_r as f64 / af) - (sum_r as f64 / af).powi(2))
                    .max(0.0)
                    .sqrt() as f32;
                let std_g = ((sq_g as f64 / af) - (sum_g as f64 / af).powi(2))
                    .max(0.0)
                    .sqrt() as f32;
                let std_b = ((sq_b as f64 / af) - (sum_b as f64 / af).powi(2))
                    .max(0.0)
                    .sqrt() as f32;
                if std_r.max(std_g).max(std_b) > max_std {
                    continue;
                }

                let sub_n = bw * bh;
                self.sub_mask.resize(sub_n, 0);
                self.sub_mask[..sub_n].fill(0);
                for &(cx, cy) in &self.comp_coords {
                    let lx = (cx as usize) - min_x;
                    let ly = (cy as usize) - min_y;
                    self.sub_mask[ly * bw + lx] = 1;
                }

                let clipped_vert = min_y <= 3 || max_y + 4 >= h;
                let touches_border = clipped_vert || min_x == 0 || max_x + 1 == w;
                if touches_border && luma_sep < self.config.min_bubble_luma_delta {
                    continue;
                }
                if clipped_vert {
                    close_horizontal_border_gaps(&mut self.sub_mask[..sub_n], bw, bh, max_border_gap);
                }

                self.sub_visited.resize(sub_n, 0);
                fill_holes_submask(
                    &self.sub_mask[..sub_n],
                    &mut self.sub_visited[..sub_n],
                    &mut self.stack,
                    bw,
                    bh,
                );

                // Row-major morphological opening with replicated border padding
                let pad = open_r + 1;
                let pw = bw + 2 * pad;
                let ph = bh + 2 * pad;
                let pn = pw * ph;
                self.pad_a.resize(pn, 0);
                self.pad_b.resize(pn, 0);
                self.pad_c.resize(pn, 0);
                self.pad_acc.resize(pw, 0);

                for py in 0..ph {
                    let y_src = py.saturating_sub(pad).min(bh - 1);
                    let src_r = y_src * bw;
                    let dst_r = py * pw;
                    for px in 0..pw {
                        let x_src = px.saturating_sub(pad).min(bw - 1);
                        self.pad_a[dst_r + px] = u8::from(self.sub_visited[src_r + x_src] == 0);
                    }
                }
                erode_box_row_major(
                    &self.pad_a[..pn],
                    &mut self.pad_b[..pn],
                    &mut self.pad_c[..pn],
                    &mut self.pad_acc[..pw],
                    pw,
                    ph,
                    open_r,
                );
                dilate_box_row_major(
                    &self.pad_c[..pn],
                    &mut self.pad_b[..pn],
                    &mut self.pad_a[..pn],
                    &mut self.pad_acc[..pw],
                    pw,
                    ph,
                    open_r,
                    open_r,
                );

                let (mut c_min_x, mut c_min_y, mut c_max_x, mut c_max_y) = (bw, bh, 0usize, 0usize);
                let mut filled_area = 0usize;
                let mut text_in_holes = 0usize;
                let mut text_total = 0usize;

                for ly in 0..bh {
                    let global_row = (min_y + ly) * w + min_x;
                    let local_row = ly * bw;
                    let pad_row = (ly + pad) * pw + pad;
                    for lx in 0..bw {
                        if self.pad_a[pad_row + lx] != 0 {
                            filled_area += 1;
                            c_min_x = c_min_x.min(lx);
                            c_max_x = c_max_x.max(lx);
                            c_min_y = c_min_y.min(ly);
                            c_max_y = c_max_y.max(ly);
                            if self.ds_tc[global_row + lx] != 0 {
                                text_total += 1;
                                if self.sub_mask[local_row + lx] == 0 {
                                    text_in_holes += 1;
                                }
                            }
                        }
                    }
                }
                if filled_area == 0 {
                    continue;
                }

                let cbw = c_max_x - c_min_x + 1;
                let cbh = c_max_y - c_min_y + 1;
                let fill_ratio = (filled_area as f32) / ((cbw * cbh) as f32);
                let min_text = ((filled_area * 2) / 100).max(4);

                if fill_ratio >= self.config.min_bubble_fill_ratio
                    && text_total >= min_text
                    && (text_in_holes >= 4 || clipped_vert)
                {
                    for ly in 0..bh {
                        let global_row = (min_y + ly) * w + min_x;
                        let pad_row = (ly + pad) * pw + pad;
                        for lx in 0..bw {
                            if self.pad_a[pad_row + lx] != 0 {
                                self.ds_bubble_mask[global_row + lx] = 1;
                            }
                        }
                    }
                }
            }
        }
    }

    fn detect_highlight_banners_ds(&mut self) {
        let w = self.ds_w;
        let h = self.ds_h;
        let n = w * h;
        let min_area = ((n as f32 * self.config.min_bubble_ratio) as usize).max(80);
        let max_area = (n as f32 * self.config.max_bubble_ratio) as usize;

        self.ds_visited[..n].fill(0);
        for sy in 0..h {
            let row = sy * w;
            for sx in 0..w {
                let start = row + sx;
                if self.ds_in_cb[start] == 0
                    || self.ds_bubble_mask[start] != 0
                    || self.ds_visited[start] != 0
                {
                    continue;
                }
                self.comp_coords.clear();
                self.stack.clear();
                self.ds_visited[start] = 1;
                self.stack.push((sx as u16, sy as u16));

                let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0usize, 0usize);
                let mut sec_cnt = 0usize;

                while let Some((cx, cy)) = self.stack.pop() {
                    let x = cx as usize;
                    let y = cy as usize;
                    let idx = y * w + x;
                    self.comp_coords.push((cx, cy));
                    if self.ds_sec_strong[idx] != 0 {
                        sec_cnt += 1;
                    }
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);

                    if x > 0
                        && self.ds_in_cb[idx - 1] != 0
                        && self.ds_bubble_mask[idx - 1] == 0
                        && self.ds_visited[idx - 1] == 0
                    {
                        self.ds_visited[idx - 1] = 1;
                        self.stack.push((cx - 1, cy));
                    }
                    if x + 1 < w
                        && self.ds_in_cb[idx + 1] != 0
                        && self.ds_bubble_mask[idx + 1] == 0
                        && self.ds_visited[idx + 1] == 0
                    {
                        self.ds_visited[idx + 1] = 1;
                        self.stack.push((cx + 1, cy));
                    }
                    if y > 0
                        && self.ds_in_cb[idx - w] != 0
                        && self.ds_bubble_mask[idx - w] == 0
                        && self.ds_visited[idx - w] == 0
                    {
                        self.ds_visited[idx - w] = 1;
                        self.stack.push((cx, cy - 1));
                    }
                    if y + 1 < h
                        && self.ds_in_cb[idx + w] != 0
                        && self.ds_bubble_mask[idx + w] == 0
                        && self.ds_visited[idx + w] == 0
                    {
                        self.ds_visited[idx + w] = 1;
                        self.stack.push((cx, cy + 1));
                    }
                }

                let area = self.comp_coords.len();
                if area < min_area || area > max_area {
                    continue;
                }
                let bw = max_x - min_x + 1;
                let bh = max_y - min_y + 1;
                if bh > (h * 30) / 100 || bw < (w * 40) / 100 {
                    continue;
                }
                let min_sec = ((area * 2) / 100).max(6);
                if sec_cnt >= min_sec && (area as f32) / ((bw * bh) as f32) >= 0.55 {
                    let sub_n = bw * bh;
                    self.sub_mask.resize(sub_n, 0);
                    self.sub_mask[..sub_n].fill(0);
                    for &(cx, cy) in &self.comp_coords {
                        let lx = (cx as usize) - min_x;
                        let ly = (cy as usize) - min_y;
                        self.sub_mask[ly * bw + lx] = 1;
                    }
                    self.sub_visited.resize(sub_n, 0);
                    fill_holes_submask(
                        &self.sub_mask[..sub_n],
                        &mut self.sub_visited[..sub_n],
                        &mut self.stack,
                        bw,
                        bh,
                    );
                    for ly in 0..bh {
                        let global_row = (min_y + ly) * w + min_x;
                        let local_row = ly * bw;
                        for lx in 0..bw {
                            if self.sub_visited[local_row + lx] == 0 {
                                self.ds_bubble_mask[global_row + lx] = 1;
                            }
                        }
                    }
                }
            }
        }
    }

    fn detect_stickers_ds(&mut self) {
        let w = self.ds_w;
        let h = self.ds_h;
        let n = w * h;

        for idx in 0..n {
            if self.ds_bubble_mask[idx] != 0 {
                self.ds_global_fg[idx] = 0;
            }
        }

        let dil_r = (w / 420).clamp(1, 2);
        dilate_box_row_major(
            &self.ds_global_fg,
            &mut self.ds_dil_tmp,
            &mut self.ds_dil_out,
            &mut self.row_acc_ds,
            w,
            h,
            dil_r,
            dil_r,
        );

        let min_sticker_area = ((n as f32 * self.config.min_sticker_ratio) as usize).max(120);
        self.ds_visited[..n].fill(0);

        for sy in 0..h {
            let row = sy * w;
            for sx in 0..w {
                let start = row + sx;
                if self.ds_dil_out[start] == 0 || self.ds_visited[start] != 0 {
                    continue;
                }
                self.comp_coords.clear();
                self.stack.clear();
                self.ds_visited[start] = 1;
                self.stack.push((sx as u16, sy as u16));

                let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0usize, 0usize);
                while let Some((cx, cy)) = self.stack.pop() {
                    let x = cx as usize;
                    let y = cy as usize;
                    let idx = y * w + x;
                    self.comp_coords.push((cx, cy));
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);

                    if x > 0 && self.ds_dil_out[idx - 1] != 0 && self.ds_visited[idx - 1] == 0 {
                        self.ds_visited[idx - 1] = 1;
                        self.stack.push((cx - 1, cy));
                    }
                    if x + 1 < w && self.ds_dil_out[idx + 1] != 0 && self.ds_visited[idx + 1] == 0 {
                        self.ds_visited[idx + 1] = 1;
                        self.stack.push((cx + 1, cy));
                    }
                    if y > 0 && self.ds_dil_out[idx - w] != 0 && self.ds_visited[idx - w] == 0 {
                        self.ds_visited[idx - w] = 1;
                        self.stack.push((cx, cy - 1));
                    }
                    if y + 1 < h && self.ds_dil_out[idx + w] != 0 && self.ds_visited[idx + w] == 0 {
                        self.ds_visited[idx + w] = 1;
                        self.stack.push((cx, cy + 1));
                    }
                }

                if self.comp_coords.len() < min_sticker_area {
                    continue;
                }
                let bw = max_x - min_x + 1;
                let bh = max_y - min_y + 1;
                if bh > (h * 55) / 100 && bw > (w * 55) / 100 {
                    continue;
                }

                let sub_n = bw * bh;
                self.sub_mask.resize(sub_n, 0);
                self.sub_mask[..sub_n].fill(0);
                for &(cx, cy) in &self.comp_coords {
                    let lx = (cx as usize) - min_x;
                    let ly = (cy as usize) - min_y;
                    self.sub_mask[ly * bw + lx] = 1;
                }
                self.sub_visited.resize(sub_n, 0);
                fill_holes_submask(
                    &self.sub_mask[..sub_n],
                    &mut self.sub_visited[..sub_n],
                    &mut self.stack,
                    bw,
                    bh,
                );
                for ly in 0..bh {
                    let global_row = (min_y + ly) * w + min_x;
                    let local_row = ly * bw;
                    for lx in 0..bw {
                        if self.sub_visited[local_row + lx] == 0 {
                            self.ds_coarse_mask[global_row + lx] = 1;
                        }
                    }
                }
            }
        }
    }
}

/// Dispatches 1x text classification in parallel across row bands aligned to `ds`.
#[allow(clippy::too_many_arguments)]
fn classify_parallel(
    data: &[u8],
    ds_blur: &[u8],
    ds_in_cb: &[u8],
    flags_1x: &mut [u8],
    ds_tc_raw: &mut [u8],
    ds_sec_strong: &mut [u8],
    width: usize,
    dw: usize,
    shift: usize,
    band_1x_rows: usize,
    band_ds_rows: usize,
    strong_thr: i32,
    soft_thr: i32,
    bg_luma: i32,
    format: PixelFormat,
    is_dark_bg: bool,
    threads: usize,
) {
    match (format, is_dark_bg) {
        (PixelFormat::Rgba, true) => classify_dispatch::<4, 0, 1, 2, true>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, shift,
            band_1x_rows, band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Rgba, false) => classify_dispatch::<4, 0, 1, 2, false>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, shift,
            band_1x_rows, band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Bgra, true) => classify_dispatch::<4, 2, 1, 0, true>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, shift,
            band_1x_rows, band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Bgra, false) => classify_dispatch::<4, 2, 1, 0, false>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, shift,
            band_1x_rows, band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Rgb, true) => classify_dispatch::<3, 0, 1, 2, true>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, shift,
            band_1x_rows, band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Rgb, false) => classify_dispatch::<3, 0, 1, 2, false>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, shift,
            band_1x_rows, band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_dispatch<const STRIDE: usize, const R: usize, const G: usize, const B: usize, const DARK: bool>(
    data: &[u8],
    ds_blur: &[u8],
    ds_in_cb: &[u8],
    flags_1x: &mut [u8],
    ds_tc_raw: &mut [u8],
    ds_sec_strong: &mut [u8],
    width: usize,
    dw: usize,
    shift: usize,
    band_1x_rows: usize,
    band_ds_rows: usize,
    strong_thr: i32,
    soft_thr: i32,
    bg_luma: i32,
    threads: usize,
) {
    if threads <= 1 {
        classify_band::<STRIDE, R, G, B, DARK>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, shift,
            strong_thr, soft_thr, bg_luma,
        );
        return;
    }

    let data_chunk = band_1x_rows * width * STRIDE;
    let flags_chunk = band_1x_rows * width;
    let ds_chunk = band_ds_rows * dw;

    thread::scope(|s| {
        for (((((d_c, b_c), cb_c), f_c), tc_c), sec_c) in data
            .chunks(data_chunk)
            .zip(ds_blur.chunks(ds_chunk * 3))
            .zip(ds_in_cb.chunks(ds_chunk))
            .zip(flags_1x.chunks_mut(flags_chunk))
            .zip(ds_tc_raw.chunks_mut(ds_chunk))
            .zip(ds_sec_strong.chunks_mut(ds_chunk))
        {
            s.spawn(move || {
                classify_band::<STRIDE, R, G, B, DARK>(
                    d_c, b_c, cb_c, f_c, tc_c, sec_c, width, dw, shift, strong_thr, soft_thr,
                    bg_luma,
                );
            });
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn classify_band<const STRIDE: usize, const R: usize, const G: usize, const B: usize, const DARK: bool>(
    data: &[u8],
    ds_blur: &[u8],
    ds_in_cb: &[u8],
    flags_1x: &mut [u8],
    ds_tc_raw: &mut [u8],
    ds_sec_strong: &mut [u8],
    width: usize,
    dw: usize,
    shift: usize,
    strong_thr: i32,
    soft_thr: i32,
    bg_luma: i32,
) {
    let scale = 1usize << shift;
    let row_bytes = width * STRIDE;
    let band_h = flags_1x.len() / width;

    for y in 0..band_h {
        let dy = y >> shift;
        let ds_row = dy * dw;
        let blur_row = &ds_blur[ds_row * 3..(ds_row + dw) * 3];
        let in_cb_row = &ds_in_cb[ds_row..ds_row + dw];
        let tc_row = &mut ds_tc_raw[ds_row..ds_row + dw];
        let sec_row = &mut ds_sec_strong[ds_row..ds_row + dw];
        let flags_row = &mut flags_1x[y * width..(y + 1) * width];
        let data_row = &data[y * row_bytes..(y + 1) * row_bytes];

        // Process `scale` pixels (1 or 2) that share the same `br, bg, bb` blur cell
        let mut x = 0usize;
        for dx in 0..dw {
            let x_end = (x + scale).min(width);
            let bo = dx * 3;
            let br = blur_row[bo] as i32;
            let bg = blur_row[bo + 1] as i32;
            let bb = blur_row[bo + 2] as i32;
            let in_cb = in_cb_row[dx] != 0;

            let mut cell_peak = 0u8;
            let mut any_sec = 0u8;

            let px_slice = &data_row[x * STRIDE..x_end * STRIDE];
            let fl_slice = &mut flags_row[x..x_end];
            for (px, fl) in px_slice.chunks_exact(STRIDE).zip(fl_slice.iter_mut()) {
                let ri = px[R] as i32;
                let gi = px[G] as i32;
                let bi = px[B] as i32;
                let (prim, sec) = if DARK {
                    (
                        (ri - br).max(gi - bg).max(bi - bb),
                        (br - ri).max(bg - gi).max(bb - bi),
                    )
                } else {
                    (
                        (br - ri).max(bg - gi).max(bb - bi),
                        (ri - br).max(gi - bg).max(bi - bb),
                    )
                };

                let mut f = u8::from(prim > strong_thr) | (u8::from(prim > soft_thr) << 1);
                if in_cb {
                    if sec > strong_thr {
                        f |= 1;
                        any_sec = 1;
                    }
                    if sec > soft_thr {
                        f |= 2;
                    }
                }
                *fl = f;
                if (f & 1) != 0 {
                    let fg_delta = if DARK {
                        ri.max(gi).max(bi) - bg_luma
                    } else {
                        bg_luma - ri.min(gi).min(bi)
                    };
                    cell_peak = cell_peak.max(fg_delta.clamp(1, 255) as u8);
                }
            }
            if cell_peak != 0 && cell_peak > tc_row[dx] {
                tc_row[dx] = cell_peak;
            }
            if any_sec != 0 {
                sec_row[dx] = 1;
            }
            x = x_end;
        }
    }
}

/// Parallel 3-tap horizontal dilation at 1x (`|`) fused with `ds_word_keep`.
#[allow(clippy::too_many_arguments)]
fn dilate_horiz_3tap_parallel(
    flags: &[u8],
    ds_keep: &[u8],
    dst: &mut [u8],
    width: usize,
    dw: usize,
    shift: usize,
    band_1x_rows: usize,
    threads: usize,
) {
    if threads <= 1 {
        dilate_horiz_3tap_band(flags, ds_keep, dst, width, dw, shift, 0);
        return;
    }
    let chunk = band_1x_rows * width;
    thread::scope(|s| {
        for (t, (f_c, d_c)) in flags.chunks(chunk).zip(dst.chunks_mut(chunk)).enumerate() {
            let y0 = t * band_1x_rows;
            s.spawn(move || {
                dilate_horiz_3tap_band(f_c, ds_keep, d_c, width, dw, shift, y0);
            });
        }
    });
}

fn dilate_horiz_3tap_band(
    flags: &[u8],
    ds_keep: &[u8],
    dst: &mut [u8],
    width: usize,
    dw: usize,
    shift: usize,
    y_offset: usize,
) {
    let band_h = dst.len() / width;
    for ly in 0..band_h {
        let f_row = &flags[ly * width..(ly + 1) * width];
        let d_row = &mut dst[ly * width..(ly + 1) * width];
        let dy = (y_offset + ly) >> shift;
        let k_row = &ds_keep[dy * dw..(dy + 1) * dw];

        if width == 1 {
            d_row[0] = (f_row[0] & 1) & k_row[0];
            continue;
        }
        let mut prev = 0u8;
        let mut curr = (f_row[0] & 1) & k_row[0];
        for x in 0..width - 1 {
            let next = (f_row[x + 1] & 1) & k_row[(x + 1) >> shift];
            d_row[x] = prev | curr | next;
            prev = curr;
            curr = next;
        }
        d_row[width - 1] = prev | curr;
    }
}

/// Parallel in-place masking fused with the 3-tap vertical dilation pass.
#[allow(clippy::too_many_arguments)]
fn mask_parallel(
    data: &mut [u8],
    flags_1x: &[u8],
    dil_h_1x: &[u8],
    ds_coarse: &[u8],
    ds_aa: &[u8],
    width: usize,
    height: usize,
    dw: usize,
    shift: usize,
    band_1x_rows: usize,
    opaque_rgb: [u8; 3],
    format: PixelFormat,
    threads: usize,
) {
    match format {
        PixelFormat::Rgba => mask_dispatch::<4, 0, 1, 2>(
            data, flags_1x, dil_h_1x, ds_coarse, ds_aa, width, height, dw, shift, band_1x_rows,
            opaque_rgb, threads,
        ),
        PixelFormat::Bgra => mask_dispatch::<4, 2, 1, 0>(
            data, flags_1x, dil_h_1x, ds_coarse, ds_aa, width, height, dw, shift, band_1x_rows,
            opaque_rgb, threads,
        ),
        PixelFormat::Rgb => mask_dispatch::<3, 0, 1, 2>(
            data, flags_1x, dil_h_1x, ds_coarse, ds_aa, width, height, dw, shift, band_1x_rows,
            opaque_rgb, threads,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn mask_dispatch<const STRIDE: usize, const R: usize, const G: usize, const B: usize>(
    data: &mut [u8],
    flags_1x: &[u8],
    dil_h_1x: &[u8],
    ds_coarse: &[u8],
    ds_aa: &[u8],
    width: usize,
    height: usize,
    dw: usize,
    shift: usize,
    band_1x_rows: usize,
    opaque_rgb: [u8; 3],
    threads: usize,
) {
    if threads <= 1 {
        mask_band::<STRIDE, R, G, B>(
            data, flags_1x, dil_h_1x, ds_coarse, ds_aa, width, height, dw, shift, 0, opaque_rgb,
        );
        return;
    }
    let chunk = band_1x_rows * width * STRIDE;
    thread::scope(|s| {
        for (t, d_c) in data.chunks_mut(chunk).enumerate() {
            let y0 = t * band_1x_rows;
            s.spawn(move || {
                mask_band::<STRIDE, R, G, B>(
                    d_c, flags_1x, dil_h_1x, ds_coarse, ds_aa, width, height, dw, shift, y0,
                    opaque_rgb,
                );
            });
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn mask_band<const STRIDE: usize, const R: usize, const G: usize, const B: usize>(
    data: &mut [u8],
    flags_1x: &[u8],
    dil_h_1x: &[u8],
    ds_coarse: &[u8],
    ds_aa: &[u8],
    width: usize,
    height: usize,
    dw: usize,
    shift: usize,
    y_offset: usize,
    opaque_rgb: [u8; 3],
) {
    let [or, og, ob] = opaque_rgb;
    let row_bytes = width * STRIDE;
    let band_h = data.len() / row_bytes;
    let scale = 1usize << shift;

    for ly in 0..band_h {
        let y = y_offset + ly;
        let dy = y >> shift;
        let coarse_row = &ds_coarse[dy * dw..(dy + 1) * dw];
        let aa_row = &ds_aa[dy * dw..(dy + 1) * dw];
        let flags_row = &flags_1x[y * width..(y + 1) * width];

        let y_prev = y.saturating_sub(1);
        let y_next = (y + 1).min(height - 1);
        let dh_prev = &dil_h_1x[y_prev * width..(y_prev + 1) * width];
        let dh_curr = &dil_h_1x[y * width..(y + 1) * width];
        let dh_next = &dil_h_1x[y_next * width..(y_next + 1) * width];
        let data_row = &mut data[ly * row_bytes..(ly + 1) * row_bytes];

        let mut x = 0usize;
        for dx in 0..dw {
            let x_end = (x + scale).min(width);
            if coarse_row[dx] != 0 {
                x = x_end;
                continue;
            }
            let aa_on = aa_row[dx] != 0;
            let px_slice = &mut data_row[x * STRIDE..x_end * STRIDE];
            for (k, px) in px_slice.chunks_exact_mut(STRIDE).enumerate() {
                let xx = x + k;
                let dil1 = dh_prev[xx] | dh_curr[xx] | dh_next[xx];
                if dil1 == 0 && !(aa_on && (flags_row[xx] & 2) != 0) {
                    px[R] = or;
                    px[G] = og;
                    px[B] = ob;
                    if STRIDE == 4 {
                        px[3] = 255;
                    }
                }
            }
            x = x_end;
        }
    }
}

#[inline(always)]
fn within_tol(rgb: &[u8], o: usize, sr: i32, sg: i32, sb: i32, tol: i32) -> bool {
    (rgb[o] as i32 - sr).abs() <= tol
        && (rgb[o + 1] as i32 - sg).abs() <= tol
        && (rgb[o + 2] as i32 - sb).abs() <= tol
}

fn histogram_median(hist: &[u32; 256], total: usize) -> u8 {
    let half = (total / 2) as u32;
    let mut acc = 0u32;
    for (v, &c) in hist.iter().enumerate() {
        acc += c;
        if acc > half {
            return v as u8;
        }
    }
    255
}

/// Separable row-major RGB box blur using fixed-point reciprocals (division-free interior).
#[allow(clippy::too_many_arguments)]
fn box_blur_rgb_row_major(
    src: &[u8],
    tmp: &mut [u8],
    dst: &mut [u8],
    acc_r: &mut [u32],
    acc_g: &mut [u32],
    acc_b: &mut [u32],
    width: usize,
    height: usize,
    radius: usize,
) {
    let full_win = (2 * radius + 1) as u32;
    let inv_full = ((1u32 << 20) + (full_win >> 1)) / full_win;

    for y in 0..height {
        let row = y * width;
        let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
        let mut cnt = 0u32;
        let init_end = radius.min(width - 1);
        for x in 0..=init_end {
            let o = (row + x) * 3;
            sr += src[o] as u32;
            sg += src[o + 1] as u32;
            sb += src[o + 2] as u32;
            cnt += 1;
        }
        for x in 0..width {
            let o = (row + x) * 3;
            if cnt == full_win {
                tmp[o] = ((sr * inv_full) >> 20) as u8;
                tmp[o + 1] = ((sg * inv_full) >> 20) as u8;
                tmp[o + 2] = ((sb * inv_full) >> 20) as u8;
            } else {
                tmp[o] = (sr / cnt) as u8;
                tmp[o + 1] = (sg / cnt) as u8;
                tmp[o + 2] = (sb / cnt) as u8;
            }
            if x >= radius {
                let lo = (row + x - radius) * 3;
                sr -= src[lo] as u32;
                sg -= src[lo + 1] as u32;
                sb -= src[lo + 2] as u32;
                cnt -= 1;
            }
            if x + radius + 1 < width {
                let hi = (row + x + radius + 1) * 3;
                sr += src[hi] as u32;
                sg += src[hi + 1] as u32;
                sb += src[hi + 2] as u32;
                cnt += 1;
            }
        }
    }

    acc_r[..width].fill(0);
    acc_g[..width].fill(0);
    acc_b[..width].fill(0);

    let init_end = radius.min(height - 1);
    let mut cnt = (init_end + 1) as u32;
    for y in 0..=init_end {
        let row = y * width;
        for x in 0..width {
            let o = (row + x) * 3;
            acc_r[x] += tmp[o] as u32;
            acc_g[x] += tmp[o + 1] as u32;
            acc_b[x] += tmp[o + 2] as u32;
        }
    }

    for y in 0..height {
        let inv = if cnt == full_win {
            inv_full
        } else {
            ((1u32 << 20) + (cnt >> 1)) / cnt
        };
        let dst_row = y * width;
        for x in 0..width {
            let o = (dst_row + x) * 3;
            dst[o] = ((acc_r[x] * inv) >> 20) as u8;
            dst[o + 1] = ((acc_g[x] * inv) >> 20) as u8;
            dst[o + 2] = ((acc_b[x] * inv) >> 20) as u8;
        }
        if y >= radius {
            let lo_row = (y - radius) * width;
            for x in 0..width {
                let o = (lo_row + x) * 3;
                acc_r[x] -= tmp[o] as u32;
                acc_g[x] -= tmp[o + 1] as u32;
                acc_b[x] -= tmp[o + 2] as u32;
            }
            cnt -= 1;
        }
        if y + radius + 1 < height {
            let hi_row = (y + radius + 1) * width;
            for x in 0..width {
                let o = (hi_row + x) * 3;
                acc_r[x] += tmp[o] as u32;
                acc_g[x] += tmp[o + 1] as u32;
                acc_b[x] += tmp[o + 2] as u32;
            }
            cnt += 1;
        }
    }
}

/// Separable 100% row-major binary dilation.
#[allow(clippy::too_many_arguments)]
fn dilate_box_row_major(
    src: &[u8],
    tmp: &mut [u8],
    dst: &mut [u8],
    acc: &mut [u16],
    width: usize,
    height: usize,
    rx: usize,
    ry: usize,
) {
    if width == 0 || height == 0 {
        return;
    }
    for y in 0..height {
        let row = y * width;
        let mut count = 0u16;
        let init_end = rx.min(width - 1);
        for x in 0..=init_end {
            count += u16::from(src[row + x] != 0);
        }
        for x in 0..width {
            tmp[row + x] = u8::from(count > 0);
            if x >= rx {
                count -= u16::from(src[row + x - rx] != 0);
            }
            if x + rx + 1 < width {
                count += u16::from(src[row + x + rx + 1] != 0);
            }
        }
    }

    acc[..width].fill(0);
    let init_end = ry.min(height - 1);
    for y in 0..=init_end {
        let row = y * width;
        for x in 0..width {
            acc[x] += u16::from(tmp[row + x] != 0);
        }
    }
    for y in 0..height {
        let dst_row = y * width;
        for x in 0..width {
            dst[dst_row + x] = u8::from(acc[x] > 0);
        }
        if y >= ry {
            let lo_row = (y - ry) * width;
            for x in 0..width {
                acc[x] -= u16::from(tmp[lo_row + x] != 0);
            }
        }
        if y + ry + 1 < height {
            let hi_row = (y + ry + 1) * width;
            for x in 0..width {
                acc[x] += u16::from(tmp[hi_row + x] != 0);
            }
        }
    }
}

/// Separable 100% row-major binary erosion.
fn erode_box_row_major(
    src: &[u8],
    tmp: &mut [u8],
    dst: &mut [u8],
    acc: &mut [u16],
    width: usize,
    height: usize,
    radius: usize,
) {
    if width == 0 || height == 0 {
        return;
    }
    for y in 0..height {
        let row = y * width;
        let mut zeros = 0u16;
        let init_end = radius.min(width - 1);
        for x in 0..=init_end {
            zeros += u16::from(src[row + x] == 0);
        }
        for x in 0..width {
            tmp[row + x] = u8::from(zeros == 0);
            if x >= radius {
                zeros -= u16::from(src[row + x - radius] == 0);
            }
            if x + radius + 1 < width {
                zeros += u16::from(src[row + x + radius + 1] == 0);
            }
        }
    }

    acc[..width].fill(0);
    let init_end = radius.min(height - 1);
    for y in 0..=init_end {
        let row = y * width;
        for x in 0..width {
            acc[x] += u16::from(tmp[row + x] == 0);
        }
    }
    for y in 0..height {
        let dst_row = y * width;
        for x in 0..width {
            dst[dst_row + x] = u8::from(acc[x] == 0);
        }
        if y >= radius {
            let lo_row = (y - radius) * width;
            for x in 0..width {
                acc[x] -= u16::from(tmp[lo_row + x] == 0);
            }
        }
        if y + radius + 1 < height {
            let hi_row = (y + radius + 1) * width;
            for x in 0..width {
                acc[x] += u16::from(tmp[hi_row + x] == 0);
            }
        }
    }
}

/// Division-free border flood-fill using a `(u16, u16)` DFS stack.
fn fill_holes_submask(
    mask: &[u8],
    visited: &mut [u8],
    stack: &mut Vec<(u16, u16)>,
    w: usize,
    h: usize,
) {
    visited.fill(0);
    stack.clear();

    for x in 0..w {
        if mask[x] == 0 && visited[x] == 0 {
            visited[x] = 1;
            stack.push((x as u16, 0));
        }
        let bot = (h - 1) * w + x;
        if mask[bot] == 0 && visited[bot] == 0 {
            visited[bot] = 1;
            stack.push((x as u16, (h - 1) as u16));
        }
    }
    for y in 0..h {
        let left = y * w;
        if mask[left] == 0 && visited[left] == 0 {
            visited[left] = 1;
            stack.push((0, y as u16));
        }
        let right = left + (w - 1);
        if mask[right] == 0 && visited[right] == 0 {
            visited[right] = 1;
            stack.push(((w - 1) as u16, y as u16));
        }
    }

    while let Some((cx, cy)) = stack.pop() {
        let x = cx as usize;
        let y = cy as usize;
        let idx = y * w + x;
        if x > 0 && mask[idx - 1] == 0 && visited[idx - 1] == 0 {
            visited[idx - 1] = 1;
            stack.push((cx - 1, cy));
        }
        if x + 1 < w && mask[idx + 1] == 0 && visited[idx + 1] == 0 {
            visited[idx + 1] = 1;
            stack.push((cx + 1, cy));
        }
        if y > 0 && mask[idx - w] == 0 && visited[idx - w] == 0 {
            visited[idx - w] = 1;
            stack.push((cx, cy - 1));
        }
        if y + 1 < h && mask[idx + w] == 0 && visited[idx + w] == 0 {
            visited[idx + w] = 1;
            stack.push((cx, cy + 1));
        }
    }
}

fn close_horizontal_border_gaps(mask: &mut [u8], width: usize, height: usize, max_gap: usize) {
    if width == 0 || height == 0 {
        return;
    }
    for &row_y in &[0usize, height - 1] {
        let row = row_y * width;
        let mut last_on: Option<usize> = None;
        for x in 0..width {
            if mask[row + x] != 0 {
                if let Some(prev) = last_on {
                    if x - prev > 1 && x - prev <= max_gap {
                        mask[row + prev + 1..row + x].fill(1);
                    }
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
        for px in dark_frame.chunks_exact_mut(4) {
            px.copy_from_slice(&[45, 50, 60, 255]);
        }
        for y in 30..36 {
            for x in 20..120 {
                let i = (y * w + x) * 4;
                dark_frame[i..i + 4].copy_from_slice(&[230, 230, 230, 255]);
            }
        }
        assert_eq!(
            filter.filter_rgba_in_place(&mut dark_frame, w, h),
            BackdropPolarity::Dark
        );
        assert_eq!(&dark_frame[0..4], &[0, 0, 0, 255]);
        let text_px = (33 * w + 50) * 4;
        assert_eq!(&dark_frame[text_px..text_px + 4], &[230, 230, 230, 255]);

        let mut light_frame = vec![0u8; w * h * 4];
        for px in light_frame.chunks_exact_mut(4) {
            px.copy_from_slice(&[215, 220, 226, 255]);
        }
        for y in 30..36 {
            for x in 20..120 {
                let i = (y * w + x) * 4;
                light_frame[i..i + 4].copy_from_slice(&[25, 30, 35, 255]);
            }
        }
        assert_eq!(
            filter.filter_rgba_in_place(&mut light_frame, w, h),
            BackdropPolarity::Light
        );
        assert_eq!(&light_frame[0..4], &[255, 255, 255, 255]);
        assert_eq!(&light_frame[text_px..text_px + 4], &[25, 30, 35, 255]);
    }

    #[test]
    fn dim_background_ghost_text_is_removed_while_real_text_survives() {
        let (w, h) = (160usize, 100usize);
        let mut filter = ChatOpaqueFilter::new(FilterConfig::default());

        let mut frame = vec![0u8; w * h * 4];
        for px in frame.chunks_exact_mut(4) {
            px.copy_from_slice(&[38, 35, 59, 255]);
        }
        // Dim background ghost text (exceeds local threshold ~36, but stays low vs bg_luma=38)
        for y in 20..26 {
            for x in 20..80 {
                let i = (y * w + x) * 4;
                frame[i..i + 4].copy_from_slice(&[78, 78, 88, 255]);
            }
        }
        // Real foreground chat text
        for y in 60..66 {
            for x in 20..80 {
                let i = (y * w + x) * 4;
                frame[i..i + 4].copy_from_slice(&[205, 205, 210, 255]);
            }
        }

        assert_eq!(
            filter.filter_rgba_in_place(&mut frame, w, h),
            BackdropPolarity::Dark
        );
        let ghost_px = (23 * w + 50) * 4;
        assert_eq!(&frame[ghost_px..ghost_px + 4], &[0, 0, 0, 255]);
        let real_px = (63 * w + 50) * 4;
        assert_eq!(&frame[real_px..real_px + 4], &[205, 205, 210, 255]);
    }
}