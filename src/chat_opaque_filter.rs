//! High-performance, zero-dependency generic Rust filter that converts any
//! semi-translucent chat background into a high-contrast opaque backdrop for
//! OCR (including CJK/non-Latin scripts) and frame diff detection.
//!
//! Performance optimizations included (all bit-exact with zero quality loss):
//! - **Multi-threading via `std::thread::scope`** (no external crates):
//!   parallel extraction + horizontal box blur, 1x classification, and fused
//!   3x3 dilation + in-place masking run across disjoint horizontal row bands
//!   with zero locks or contention.
//! - **Full `const`-generic specialization** (`STRIDE`, `R`, `G`, `B`, `DARK`, `SHIFT`):
//!   eliminates per-pixel branches, dynamic shift loops, and bounds checks in
//!   every hot loop, including 2x2 block processing at `1/2x`.
//! - **Fused passes & minimal memory traffic**:
//!   - `ds_rgb` extraction + 4 histograms + horizontal RGB box blur run in a
//!     single cache-hot pass per row.
//!   - Vertical RGB box blur is fused with `ds_in_cb` computation and single-pass
//!     accumulator updates (3x fewer accumulator loads/stores).
//!   - 3-tap horizontal dilation and 3-tap vertical dilation are fused directly
//!     into the final in-place masking pass via a tiny 3-row L1-resident ring
//!     buffer per thread, eliminating the full-resolution `dil_h_1x` buffer and
//!     an entire 1x memory pass + thread-spawn cycle.
//!   - Scratch `ds` buffers (`ds_dil_out`/`ds_near_text`/`ds_dil_aa` and
//!     `ds_visited`/`ds_bubble_visited`) are aliased across disjoint phases,
//!     cutting working-set RAM by ~35-40% with zero heap allocations after warmup.
//! - **Branchless interior kernels & SIMD-friendly bitwise morphology**:
//!   box blur, dilation, and erosion split into left/interior/right and
//!   top/interior/bottom phases with specialized bitwise OR/AND vertical passes
//!   for `radius <= 2` (auto-vectorizing to AVX2/NEON).
//! - **Exact mathematical fast-skips & scanline flood-fill**:
//!   skips highlight-banner detection when `< 6` secondary-strong pixels exist,
//!   skips bubble/AA dilation when no text exists, skips sticker dilation when
//!   foreground pixel count cannot reach `min_sticker_area`, and uses scanline
//!   flood-fill for hole filling.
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
    // Single full-resolution 1x buffer + tiny 3-row ring buffer per worker thread
    flags_1x: Vec<u8>,
    ring_1x: Vec<u8>,
    // Auxiliary grid `ds` buffers (1x or 1/2x depending on resolution)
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
    // Reused across disjoint phases: speckle dil_out -> bubble near_text -> sticker dil_out -> dil_aa
    ds_dil_out: Vec<u8>,
    ds_bubble_mask: Vec<u8>,
    ds_coarse_mask: Vec<u8>,
    // Reused across disjoint phases: speckle -> bubble -> banner -> sticker DFS
    ds_visited: Vec<u8>,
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
            ring_1x: Vec::new(),
            ds_rgb: Vec::new(),
            ds_blur_tmp: Vec::new(),
            ds_blur: Vec::new(),
            ds_tc_raw: Vec::new(),
            ds_tc: Vec::new(),
            ds_word_keep: Vec::new(),
            ds_in_cb: Vec::new(),
            ds_sec_strong: Vec::new(),
            ds_global_fg: Vec::new(),
            ds_dil_tmp: Vec::new(),
            ds_dil_out: Vec::new(),
            ds_bubble_mask: Vec::new(),
            ds_coarse_mask: Vec::new(),
            ds_visited: Vec::new(),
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
        let needed_bytes = n.saturating_mul(stride);
        if n == 0
            || width > u16::MAX as usize
            || height > u16::MAX as usize
            || data.len() < needed_bytes
        {
            return BackdropPolarity::Dark;
        }
        let data = &mut data[..needed_bytes];

        // Adaptive downsampling for the auxiliary `ds` grid:
        // > 300k px -> 1/2x (4x fewer pixels, best balance between sharpness and speed), else -> 1x
        let shift: usize = if n > self.config.downsample_pixel_threshold { 1 } else { 0 };
        let scale: usize = 1 << shift;
        let dw = (width + scale - 1) >> shift;
        let dh = (height + scale - 1) >> shift;
        let dn = dw * dh;
        let active_threads = self.config.max_threads.unwrap_or(self.num_threads).max(1);
        let threads = if n >= 200_000 { active_threads } else { 1 };
        let extract_threads = if dn >= 150_000 { threads } else { 1 };

        self.ensure_buffers(width, height, dw, dh, threads);

        // 1 + 2a. Fused `ds_rgb` extraction, O(dn) histograms, and horizontal RGB box blur
        let blur_k = ((dw.min(dh) as f32 * self.config.blur_radius_scale) as usize).clamp(5, 11) | 1;
        let blur_r = blur_k / 2;
        let (hist_luma, hist_r, hist_g, hist_b) = extract_and_hblur_parallel(
            data,
            &mut self.ds_rgb[..dn * 3],
            &mut self.ds_blur_tmp[..dn * 3],
            width,
            dw,
            dh,
            shift,
            blur_r,
            format,
            extract_threads,
        );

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

        let bright_bubble_luma = (bg_luma + 55).max(135);
        let bright_banner_max = (bg_luma + 65).max(165);
        let dark_bubble_luma = (bg_luma - 55).min(120);
        let global_bright_thr = (bg_luma + 55).max(115);
        let global_dark_thr = (bg_luma - 55).min(140);

        // 2b. Vertical RGB box blur fused with `ds_in_cb` computation (single accumulator pass)
        box_blur_rgb_vertical_and_cb(
            &self.ds_blur_tmp,
            &mut self.ds_blur,
            &mut self.ds_in_cb,
            &mut self.blur_acc_r,
            &mut self.blur_acc_g,
            &mut self.blur_acc_b,
            dw,
            dh,
            blur_r,
            is_dark_bg,
            bright_bubble_luma,
            bright_banner_max,
            dark_bubble_luma,
        );

        self.ds_bubble_mask[..dn].fill(0);
        self.ds_coarse_mask[..dn].fill(0);

        // 3. Multi-threaded 1x text hysteresis across row bands (`const` generics including SHIFT)
        let strong_thr = self.config.text_strong_threshold;
        let soft_thr = self.config.text_soft_threshold;
        let band_ds_rows = dh.div_ceil(threads).max(1);
        let band_1x_rows = band_ds_rows << shift;

        let sec_strong_count = classify_parallel(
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
        let has_text = if self.config.enable_speckle_filter {
            self.suppress_isolated_speckles_ds()
        } else {
            self.ds_word_keep[..dn].fill(1);
            let mut any_tc = false;
            for (dst, &src) in self.ds_tc[..dn].iter_mut().zip(&self.ds_tc_raw[..dn]) {
                *dst = src;
                if src != 0 {
                    any_tc = true;
                }
            }
            any_tc
        };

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
        if self.config.enable_bubbles && has_text {
            self.detect_opaque_bubbles_ds(bg_med, bg_luma, is_dark_bg);
        }

        // 4b. Preserve horizontal highlight/megaphone banners containing inverted-contrast text
        // Exact fast-skip: a banner requires `sec_cnt >= max(6, area * 2 / 100)`.
        if self.config.enable_banners && sec_strong_count >= 6 {
            self.detect_highlight_banners_ds();
        }

        // 5. Preserve large non-text UI blocks (stickers/emojis) outside bubbles
        if self.config.enable_stickers {
            self.detect_stickers_ds(is_dark_bg, global_bright_thr, global_dark_thr);
        }

        if self.config.enable_bubbles || self.config.enable_banners {
            for (c, &b) in self.ds_coarse_mask[..dn]
                .iter_mut()
                .zip(&self.ds_bubble_mask[..dn])
            {
                *c |= b;
            }
        }

        // 6. Anti-aliasing hysteresis radius on `ds` (reusing `ds_dil_out` as `ds_dil_aa`)
        if has_text {
            let ds_aa_r = if shift == 0 { (dw.min(dh) / 360).clamp(2, 3) } else { 1 };
            dilate_box_row_major(
                &self.ds_tc,
                &mut self.ds_dil_tmp,
                &mut self.ds_dil_out,
                &mut self.row_acc_ds,
                dw,
                dh,
                ds_aa_r,
                ds_aa_r,
            );
        } else {
            self.ds_dil_out[..dn].fill(0);
        }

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

        // 7. Parallel in-place masking fused with 3-tap horizontal + vertical dilation via L1 ring buffer
        mask_fused_parallel(
            data,
            &self.flags_1x,
            &self.ds_word_keep,
            &self.ds_coarse_mask,
            &self.ds_dil_out,
            &mut self.ring_1x,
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

    fn ensure_buffers(
        &mut self,
        width: usize,
        height: usize,
        dw: usize,
        dh: usize,
        threads: usize,
    ) {
        let n = width * height;
        let dn = dw * dh;
        let ring_len = threads * 3 * width;
        if self.ring_1x.len() < ring_len {
            self.ring_1x.resize(ring_len, 0);
        }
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

        self.ds_rgb.resize(dn * 3, 0);
        self.ds_blur_tmp.resize(dn * 3, 0);
        self.ds_blur.resize(dn * 3, 0);
        self.ds_tc_raw.resize(dn, 0);
        self.ds_tc.resize(dn, 0);
        self.ds_word_keep.resize(dn, 0);
        self.ds_in_cb.resize(dn, 0);
        self.ds_sec_strong.resize(dn, 0);
        self.ds_global_fg.resize(dn, 0);
        self.ds_dil_tmp.resize(dn, 0);
        self.ds_dil_out.resize(dn, 0);
        self.ds_bubble_mask.resize(dn, 0);
        self.ds_coarse_mask.resize(dn, 0);
        self.ds_visited.resize(dn, 0);

        self.blur_acc_r.resize(dw, 0);
        self.blur_acc_g.resize(dw, 0);
        self.blur_acc_b.resize(dw, 0);
        self.row_acc_ds.resize(dw, 0);
    }

    fn suppress_isolated_speckles_ds(&mut self) -> bool {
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

        let dil_out = &self.ds_dil_out[..n];
        let tc_raw = &self.ds_tc_raw[..n];
        let in_cb = &self.ds_in_cb[..n];
        let visited = &mut self.ds_visited[..n];
        let ds_tc = &mut self.ds_tc[..n];
        let ds_word_keep = &mut self.ds_word_keep[..n];
        let stack = &mut self.stack;
        let comp_coords = &mut self.comp_coords;

        let mut any_kept = false;
        let min_comp_len = min_word_px * 3;

        for sy in 0..h {
            let row = sy * w;
            for sx in 0..w {
                let start = row + sx;
                if dil_out[start] == 0 || visited[start] != 0 {
                    continue;
                }
                comp_coords.clear();
                stack.clear();
                visited[start] = 1;
                stack.push((sx as u16, sy as u16));

                let mut raw_cnt = 0usize;
                let mut in_cb_cnt = 0usize;
                let mut peak1 = 0i32;
                let mut peak2 = 0i32;
                let (mut raw_min_y, mut raw_max_y) = (h, 0usize);
                while let Some((cx, cy)) = stack.pop() {
                    let x = cx as usize;
                    let y = cy as usize;
                    let idx = y * w + x;
                    comp_coords.push((cx, cy));
                    let tc_val = tc_raw[idx];
                    if tc_val != 0 {
                        raw_cnt += 1;
                        raw_min_y = raw_min_y.min(y);
                        raw_max_y = raw_max_y.max(y);
                        if in_cb[idx] != 0 {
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
                    if x > 0 && dil_out[idx - 1] != 0 && visited[idx - 1] == 0 {
                        visited[idx - 1] = 1;
                        stack.push((cx - 1, cy));
                    }
                    if x + 1 < w && dil_out[idx + 1] != 0 && visited[idx + 1] == 0 {
                        visited[idx + 1] = 1;
                        stack.push((cx + 1, cy));
                    }
                    if y > 0 && dil_out[idx - w] != 0 && visited[idx - w] == 0 {
                        visited[idx - w] = 1;
                        stack.push((cx, cy - 1));
                    }
                    if y + 1 < h && dil_out[idx + w] != 0 && visited[idx + w] == 0 {
                        visited[idx + w] = 1;
                        stack.push((cx, cy + 1));
                    }
                }

                let is_clipped_sliver = drop_edge_slivers
                    && raw_cnt > 0
                    && (raw_min_y <= 1 || raw_max_y + 2 >= h)
                    && (raw_max_y - raw_min_y + 1) <= 2;
                let passes_fg_contrast =
                    min_fg_contrast <= 0 || in_cb_cnt > 0 || peak2 >= min_fg_contrast;

                if comp_coords.len() >= min_comp_len
                    && raw_cnt >= min_word_px
                    && passes_fg_contrast
                    && !is_clipped_sliver
                {
                    any_kept = true;
                    for &(cx, cy) in comp_coords.iter() {
                        let idx = (cy as usize) * w + (cx as usize);
                        ds_word_keep[idx] = 1;
                        if tc_raw[idx] != 0 {
                            ds_tc[idx] = 1;
                        }
                    }
                }
            }
        }
        any_kept
    }

    fn detect_opaque_bubbles_ds(&mut self, bg_med: [i32; 3], bg_luma: i32, is_dark_bg: bool) {
        let w = self.ds_w;
        let h = self.ds_h;
        let n = w * h;

        // Reuse `ds_dil_out` as `ds_near_text`
        let seed_r = (w.min(h) / 160).clamp(2, 3);
        dilate_box_row_major(
            &self.ds_tc,
            &mut self.ds_dil_tmp,
            &mut self.ds_dil_out,
            &mut self.row_acc_ds,
            w,
            h,
            seed_r,
            seed_r,
        );

        // 3x3 local uniformity check with early-exit per row
        {
            let rgb = &self.ds_rgb[..n * 3];
            let tc = &self.ds_tc[..n];
            let near = &mut self.ds_dil_out[..n];
            for y in 0..h {
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(h - 1);
                let row = y * w;
                for x in 0..w {
                    let idx = row + x;
                    if near[idx] == 0 || tc[idx] != 0 {
                        near[idx] = 0;
                        continue;
                    }
                    let x0 = x.saturating_sub(1);
                    let x1 = (x + 1).min(w - 1);
                    let (mut r_min, mut r_max) = (255u8, 0u8);
                    let (mut g_min, mut g_max) = (255u8, 0u8);
                    let (mut b_min, mut b_max) = (255u8, 0u8);
                    let mut non_uniform = false;
                    for yy in y0..=y1 {
                        let rrow = yy * w;
                        for xx in x0..=x1 {
                            let o = (rrow + xx) * 3;
                            let r = rgb[o];
                            let g = rgb[o + 1];
                            let b = rgb[o + 2];
                            r_min = r_min.min(r);
                            r_max = r_max.max(r);
                            g_min = g_min.min(g);
                            g_max = g_max.max(g);
                            b_min = b_min.min(b);
                            b_max = b_max.max(b);
                        }
                        if (r_max - r_min) > 4 || (g_max - g_min) > 4 || (b_max - b_min) > 4 {
                            non_uniform = true;
                            break;
                        }
                    }
                    if non_uniform {
                        near[idx] = 0;
                    }
                }
            }
        }

        let min_bubble_area = ((n as f32 * self.config.min_bubble_ratio) as usize).max(80);
        let max_bubble_area = (n as f32 * self.config.max_bubble_ratio) as usize;
        let tol = self.config.bubble_color_tolerance;
        if tol < 0 {
            return;
        }
        let max_std = self.config.max_bubble_color_std;
        let max_border_gap = (w / 16).max(6);
        let open_r = (w.min(h) / 260).clamp(1, 4);

        // Reuse `ds_visited` as `ds_bubble_visited`
        self.ds_visited[..n].fill(0);

        for sy in 0..h {
            let row = sy * w;
            for sx in 0..w {
                let seed = row + sx;
                if self.ds_dil_out[seed] == 0 || self.ds_visited[seed] != 0 {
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
                    self.ds_visited[seed] = 1;
                    continue;
                }
                let seed_luma = (77 * sr + 150 * sg + 29 * sb) >> 8;
                let luma_sep = if is_dark_bg {
                    seed_luma - bg_luma
                } else {
                    bg_luma - seed_luma
                };

                // Precompute unsigned range bounds for branchless tolerance checks
                let r_lo = (sr - tol).clamp(0, 255) as u8;
                let r_span = ((sr + tol).clamp(0, 255) as u8) - r_lo;
                let g_lo = (sg - tol).clamp(0, 255) as u8;
                let g_span = ((sg + tol).clamp(0, 255) as u8) - g_lo;
                let b_lo = (sb - tol).clamp(0, 255) as u8;
                let b_span = ((sb + tol).clamp(0, 255) as u8) - b_lo;

                self.comp_coords.clear();
                self.stack.clear();
                self.ds_visited[seed] = 1;
                self.stack.push((sx as u16, sy as u16));

                let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0usize, 0usize);
                let (mut sum_r, mut sum_g, mut sum_b) = (0u64, 0u64, 0u64);
                let (mut sq_r, mut sq_g, mut sq_b) = (0u64, 0u64, 0u64);

                {
                    let rgb = &self.ds_rgb[..n * 3];
                    let vis = &mut self.ds_visited[..n];
                    let stack = &mut self.stack;
                    let comp_coords = &mut self.comp_coords;

                    while let Some((cx, cy)) = stack.pop() {
                        let x = cx as usize;
                        let y = cy as usize;
                        let idx = y * w + x;
                        comp_coords.push((cx, cy));
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);

                        let o = idx * 3;
                        let pr = rgb[o] as u64;
                        let pg = rgb[o + 1] as u64;
                        let pb = rgb[o + 2] as u64;
                        sum_r += pr;
                        sum_g += pg;
                        sum_b += pb;
                        sq_r += pr * pr;
                        sq_g += pg * pg;
                        sq_b += pb * pb;

                        if x > 0 {
                            let nb = idx - 1;
                            if vis[nb] == 0
                                && within_bounds(rgb, nb * 3, r_lo, r_span, g_lo, g_span, b_lo, b_span)
                            {
                                vis[nb] = 1;
                                stack.push((cx - 1, cy));
                            }
                        }
                        if x + 1 < w {
                            let nb = idx + 1;
                            if vis[nb] == 0
                                && within_bounds(rgb, nb * 3, r_lo, r_span, g_lo, g_span, b_lo, b_span)
                            {
                                vis[nb] = 1;
                                stack.push((cx + 1, cy));
                            }
                        }
                        if y > 0 {
                            let nb = idx - w;
                            if vis[nb] == 0
                                && within_bounds(rgb, nb * 3, r_lo, r_span, g_lo, g_span, b_lo, b_span)
                            {
                                vis[nb] = 1;
                                stack.push((cx, cy - 1));
                            }
                        }
                        if y + 1 < h {
                            let nb = idx + w;
                            if vis[nb] == 0
                                && within_bounds(rgb, nb * 3, r_lo, r_span, g_lo, g_span, b_lo, b_span)
                            {
                                vis[nb] = 1;
                                stack.push((cx, cy + 1));
                            }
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

                let clipped_vert = min_y <= 3 || max_y + 4 >= h;
                let touches_border = clipped_vert || min_x == 0 || max_x + 1 == w;
                if touches_border && luma_sep < self.config.min_bubble_luma_delta {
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

                {
                    let in_cb = &self.ds_in_cb[..n];
                    let bmask = &self.ds_bubble_mask[..n];
                    let sec = &self.ds_sec_strong[..n];
                    let vis = &mut self.ds_visited[..n];
                    let stack = &mut self.stack;
                    let comp_coords = &mut self.comp_coords;

                    while let Some((cx, cy)) = stack.pop() {
                        let x = cx as usize;
                        let y = cy as usize;
                        let idx = y * w + x;
                        comp_coords.push((cx, cy));
                        if sec[idx] != 0 {
                            sec_cnt += 1;
                        }
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);

                        if x > 0 && in_cb[idx - 1] != 0 && bmask[idx - 1] == 0 && vis[idx - 1] == 0 {
                            vis[idx - 1] = 1;
                            stack.push((cx - 1, cy));
                        }
                        if x + 1 < w
                            && in_cb[idx + 1] != 0
                            && bmask[idx + 1] == 0
                            && vis[idx + 1] == 0
                        {
                            vis[idx + 1] = 1;
                            stack.push((cx + 1, cy));
                        }
                        if y > 0 && in_cb[idx - w] != 0 && bmask[idx - w] == 0 && vis[idx - w] == 0 {
                            vis[idx - w] = 1;
                            stack.push((cx, cy - 1));
                        }
                        if y + 1 < h
                            && in_cb[idx + w] != 0
                            && bmask[idx + w] == 0
                            && vis[idx + w] == 0
                        {
                            vis[idx + w] = 1;
                            stack.push((cx, cy + 1));
                        }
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

    fn detect_stickers_ds(
        &mut self,
        is_dark_bg: bool,
        global_bright_thr: i32,
        global_dark_thr: i32,
    ) {
        let w = self.ds_w;
        let h = self.ds_h;
        let n = w * h;

        // Compute `ds_global_fg` fused with bubble-mask exclusion
        let mut fg_count = 0usize;
        if is_dark_bg {
            let thr = global_bright_thr.clamp(0, 255) as u8;
            for ((dst, &bmask), px) in self.ds_global_fg[..n]
                .iter_mut()
                .zip(&self.ds_bubble_mask[..n])
                .zip(self.ds_rgb[..n * 3].chunks_exact(3))
            {
                let on = bmask == 0 && px[0].max(px[1]).max(px[2]) > thr;
                *dst = u8::from(on);
                fg_count += usize::from(on);
            }
        } else {
            let thr = global_dark_thr.clamp(0, 255) as u8;
            for ((dst, &bmask), px) in self.ds_global_fg[..n]
                .iter_mut()
                .zip(&self.ds_bubble_mask[..n])
                .zip(self.ds_rgb[..n * 3].chunks_exact(3))
            {
                let on = bmask == 0 && px[0].min(px[1]).min(px[2]) < thr;
                *dst = u8::from(on);
                fg_count += usize::from(on);
            }
        }

        let dil_r = (w / 420).clamp(1, 2);
        let min_sticker_area = ((n as f32 * self.config.min_sticker_ratio) as usize).max(120);
        let max_dil_area = fg_count.saturating_mul((2 * dil_r + 1) * (2 * dil_r + 1));
        if max_dil_area < min_sticker_area {
            return;
        }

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
                {
                    let dil = &self.ds_dil_out[..n];
                    let vis = &mut self.ds_visited[..n];
                    let stack = &mut self.stack;
                    let comp_coords = &mut self.comp_coords;

                    while let Some((cx, cy)) = stack.pop() {
                        let x = cx as usize;
                        let y = cy as usize;
                        let idx = y * w + x;
                        comp_coords.push((cx, cy));
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);

                        if x > 0 && dil[idx - 1] != 0 && vis[idx - 1] == 0 {
                            vis[idx - 1] = 1;
                            stack.push((cx - 1, cy));
                        }
                        if x + 1 < w && dil[idx + 1] != 0 && vis[idx + 1] == 0 {
                            vis[idx + 1] = 1;
                            stack.push((cx + 1, cy));
                        }
                        if y > 0 && dil[idx - w] != 0 && vis[idx - w] == 0 {
                            vis[idx - w] = 1;
                            stack.push((cx, cy - 1));
                        }
                        if y + 1 < h && dil[idx + w] != 0 && vis[idx + w] == 0 {
                            vis[idx + w] = 1;
                            stack.push((cx, cy + 1));
                        }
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

type Hist4 = ([u32; 256], [u32; 256], [u32; 256], [u32; 256]);

/// Fused `ds_rgb` extraction, 4x histograms, and horizontal RGB box blur across row bands.
#[allow(clippy::too_many_arguments)]
fn extract_and_hblur_parallel(
    data: &[u8],
    ds_rgb: &mut [u8],
    ds_blur_tmp: &mut [u8],
    width: usize,
    dw: usize,
    dh: usize,
    shift: usize,
    blur_r: usize,
    format: PixelFormat,
    threads: usize,
) -> Hist4 {
    match (format, shift) {
        (PixelFormat::Rgba, 0) => extract_and_hblur_dispatch::<4, 0, 1, 2, 0>(
            data, ds_rgb, ds_blur_tmp, width, dw, dh, blur_r, threads,
        ),
        (PixelFormat::Rgba, _) => extract_and_hblur_dispatch::<4, 0, 1, 2, 1>(
            data, ds_rgb, ds_blur_tmp, width, dw, dh, blur_r, threads,
        ),
        (PixelFormat::Bgra, 0) => extract_and_hblur_dispatch::<4, 2, 1, 0, 0>(
            data, ds_rgb, ds_blur_tmp, width, dw, dh, blur_r, threads,
        ),
        (PixelFormat::Bgra, _) => extract_and_hblur_dispatch::<4, 2, 1, 0, 1>(
            data, ds_rgb, ds_blur_tmp, width, dw, dh, blur_r, threads,
        ),
        (PixelFormat::Rgb, 0) => extract_and_hblur_dispatch::<3, 0, 1, 2, 0>(
            data, ds_rgb, ds_blur_tmp, width, dw, dh, blur_r, threads,
        ),
        (PixelFormat::Rgb, _) => extract_and_hblur_dispatch::<3, 0, 1, 2, 1>(
            data, ds_rgb, ds_blur_tmp, width, dw, dh, blur_r, threads,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_and_hblur_dispatch<
    const STRIDE: usize,
    const R: usize,
    const G: usize,
    const B: usize,
    const SHIFT: usize,
>(
    data: &[u8],
    ds_rgb: &mut [u8],
    ds_blur_tmp: &mut [u8],
    width: usize,
    dw: usize,
    dh: usize,
    blur_r: usize,
    threads: usize,
) -> Hist4 {
    if threads <= 1 {
        return extract_and_hblur_band::<STRIDE, R, G, B, SHIFT>(
            data, ds_rgb, ds_blur_tmp, width, dw, blur_r, 0,
        );
    }

    let band_ds_rows = dh.div_ceil(threads).max(1);
    let ds_chunk_bytes = band_ds_rows * dw * 3;
    let mut total = ([0u32; 256], [0u32; 256], [0u32; 256], [0u32; 256]);

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for (t, (rgb_c, tmp_c)) in ds_rgb
            .chunks_mut(ds_chunk_bytes)
            .zip(ds_blur_tmp.chunks_mut(ds_chunk_bytes))
            .enumerate()
        {
            let dy0 = t * band_ds_rows;
            handles.push(s.spawn(move || {
                extract_and_hblur_band::<STRIDE, R, G, B, SHIFT>(
                    data, rgb_c, tmp_c, width, dw, blur_r, dy0,
                )
            }));
        }
        for h in handles {
            let (hl, hr, hg, hb) = h.join().unwrap();
            for i in 0..256 {
                total.0[i] += hl[i];
                total.1[i] += hr[i];
                total.2[i] += hg[i];
                total.3[i] += hb[i];
            }
        }
    });

    total
}

#[allow(clippy::too_many_arguments)]
fn extract_and_hblur_band<
    const STRIDE: usize,
    const R: usize,
    const G: usize,
    const B: usize,
    const SHIFT: usize,
>(
    data: &[u8],
    ds_rgb: &mut [u8],
    ds_blur_tmp: &mut [u8],
    width: usize,
    dw: usize,
    blur_r: usize,
    dy_offset: usize,
) -> Hist4 {
    let mut hist_luma = [0u32; 256];
    let mut hist_r = [0u32; 256];
    let mut hist_g = [0u32; 256];
    let mut hist_b = [0u32; 256];

    let full_win = (2 * blur_r + 1) as u32;
    let inv_full = ((1u32 << 20) + (full_win >> 1)) / full_win;
    let src_row_bytes = width * STRIDE;
    let ds_row_bytes = dw * 3;
    let band_dh = ds_rgb.len() / ds_row_bytes;

    for ldy in 0..band_dh {
        let sy = (dy_offset + ldy) << SHIFT;
        let src_row = &data[sy * src_row_bytes..(sy + 1) * src_row_bytes];
        let rgb_row = &mut ds_rgb[ldy * ds_row_bytes..(ldy + 1) * ds_row_bytes];
        let tmp_row = &mut ds_blur_tmp[ldy * ds_row_bytes..(ldy + 1) * ds_row_bytes];

        // 1. Extract row into `rgb_row` and accumulate histograms
        if SHIFT == 0 {
            for (px, dst) in src_row.chunks_exact(STRIDE).zip(rgb_row.chunks_exact_mut(3)) {
                let r = px[R];
                let g = px[G];
                let b = px[B];
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
                let luma = ((77u32 * r as u32 + 150u32 * g as u32 + 29u32 * b as u32) >> 8) as usize;
                hist_luma[luma] += 1;
                hist_r[r as usize] += 1;
                hist_g[g as usize] += 1;
                hist_b[b as usize] += 1;
            }
        } else {
            let pairs = width >> 1;
            for (pair, dst) in src_row
                .chunks_exact(STRIDE * 2)
                .zip(rgb_row[..pairs * 3].chunks_exact_mut(3))
            {
                let r = pair[R];
                let g = pair[G];
                let b = pair[B];
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
                let luma = ((77u32 * r as u32 + 150u32 * g as u32 + 29u32 * b as u32) >> 8) as usize;
                hist_luma[luma] += 1;
                hist_r[r as usize] += 1;
                hist_g[g as usize] += 1;
                hist_b[b as usize] += 1;
            }
            if (width & 1) != 0 {
                let base = (width - 1) * STRIDE;
                let r = src_row[base + R];
                let g = src_row[base + G];
                let b = src_row[base + B];
                let o = pairs * 3;
                rgb_row[o] = r;
                rgb_row[o + 1] = g;
                rgb_row[o + 2] = b;
                let luma = ((77u32 * r as u32 + 150u32 * g as u32 + 29u32 * b as u32) >> 8) as usize;
                hist_luma[luma] += 1;
                hist_r[r as usize] += 1;
                hist_g[g as usize] += 1;
                hist_b[b as usize] += 1;
            }
        }

        // 2. Horizontal RGB box blur immediately while `rgb_row` is hot in L1 cache
        hblur_rgb_row(rgb_row, tmp_row, dw, blur_r, full_win, inv_full);
    }

    (hist_luma, hist_r, hist_g, hist_b)
}

#[inline]
fn hblur_rgb_row(
    src_row: &[u8],
    tmp_row: &mut [u8],
    width: usize,
    radius: usize,
    full_win: u32,
    inv_full: u32,
) {
    let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
    let init_end = radius.min(width - 1);
    for px in src_row[..(init_end + 1) * 3].chunks_exact(3) {
        sr += px[0] as u32;
        sg += px[1] as u32;
        sb += px[2] as u32;
    }
    let mut cnt = (init_end + 1) as u32;

    if width > 2 * radius + 1 {
        // Left ramp: 0..radius
        for (x, dst) in tmp_row[..radius * 3].chunks_exact_mut(3).enumerate() {
            dst[0] = (sr / cnt) as u8;
            dst[1] = (sg / cnt) as u8;
            dst[2] = (sb / cnt) as u8;
            let hi = (x + radius + 1) * 3;
            sr += src_row[hi] as u32;
            sg += src_row[hi + 1] as u32;
            sb += src_row[hi + 2] as u32;
            cnt += 1;
        }
        // Branchless interior: radius .. width - radius - 1 (cnt == full_win)
        let mid_end = width - radius - 1;
        let mid_len = mid_end - radius;
        let lo_slice = &src_row[..mid_len * 3];
        let hi_slice = &src_row[(2 * radius + 1) * 3..(2 * radius + 1 + mid_len) * 3];
        let dst_slice = &mut tmp_row[radius * 3..mid_end * 3];
        for ((dst, lo), hi) in dst_slice
            .chunks_exact_mut(3)
            .zip(lo_slice.chunks_exact(3))
            .zip(hi_slice.chunks_exact(3))
        {
            dst[0] = ((sr * inv_full) >> 20) as u8;
            dst[1] = ((sg * inv_full) >> 20) as u8;
            dst[2] = ((sb * inv_full) >> 20) as u8;
            sr = sr + hi[0] as u32 - lo[0] as u32;
            sg = sg + hi[1] as u32 - lo[1] as u32;
            sb = sb + hi[2] as u32 - lo[2] as u32;
        }
        // Transition pixel: x = width - radius - 1 (cnt == full_win, no hi add)
        {
            let o = mid_end * 3;
            tmp_row[o] = ((sr * inv_full) >> 20) as u8;
            tmp_row[o + 1] = ((sg * inv_full) >> 20) as u8;
            tmp_row[o + 2] = ((sb * inv_full) >> 20) as u8;
            let lo = (mid_end - radius) * 3;
            sr -= src_row[lo] as u32;
            sg -= src_row[lo + 1] as u32;
            sb -= src_row[lo + 2] as u32;
            cnt -= 1;
        }
        // Right ramp: width - radius .. width
        let right_start = width - radius;
        let lo_right = &src_row[(right_start - radius) * 3..(width - radius) * 3];
        for (dst, lo) in tmp_row[right_start * 3..width * 3]
            .chunks_exact_mut(3)
            .zip(lo_right.chunks_exact(3))
        {
            dst[0] = (sr / cnt) as u8;
            dst[1] = (sg / cnt) as u8;
            dst[2] = (sb / cnt) as u8;
            sr -= lo[0] as u32;
            sg -= lo[1] as u32;
            sb -= lo[2] as u32;
            cnt -= 1;
        }
    } else {
        for x in 0..width {
            let o = x * 3;
            if cnt == full_win {
                tmp_row[o] = ((sr * inv_full) >> 20) as u8;
                tmp_row[o + 1] = ((sg * inv_full) >> 20) as u8;
                tmp_row[o + 2] = ((sb * inv_full) >> 20) as u8;
            } else {
                tmp_row[o] = (sr / cnt) as u8;
                tmp_row[o + 1] = (sg / cnt) as u8;
                tmp_row[o + 2] = (sb / cnt) as u8;
            }
            if x >= radius {
                let lo = (x - radius) * 3;
                sr -= src_row[lo] as u32;
                sg -= src_row[lo + 1] as u32;
                sb -= src_row[lo + 2] as u32;
                cnt -= 1;
            }
            if x + radius + 1 < width {
                let hi = (x + radius + 1) * 3;
                sr += src_row[hi] as u32;
                sg += src_row[hi + 1] as u32;
                sb += src_row[hi + 2] as u32;
                cnt += 1;
            }
        }
    }
}

#[inline(always)]
fn cb_flag<const DARK: bool>(
    br: u8,
    bg: u8,
    bb: u8,
    bright_bubble_luma: i32,
    bright_banner_max: i32,
    dark_bubble_luma: i32,
) -> u8 {
    let bl = (77 * br as i32 + 150 * bg as i32 + 29 * bb as i32) >> 8;
    if DARK {
        let bm = br.max(bg).max(bb) as i32;
        u8::from(bl > bright_bubble_luma || bm > bright_banner_max)
    } else {
        u8::from(bl < dark_bubble_luma)
    }
}

/// Vertical RGB box blur fused with `ds_in_cb` computation (single accumulator pass per row).
#[allow(clippy::too_many_arguments)]
fn box_blur_rgb_vertical_and_cb(
    tmp: &[u8],
    dst: &mut [u8],
    ds_in_cb: &mut [u8],
    acc_r: &mut [u32],
    acc_g: &mut [u32],
    acc_b: &mut [u32],
    width: usize,
    height: usize,
    radius: usize,
    is_dark_bg: bool,
    bright_bubble_luma: i32,
    bright_banner_max: i32,
    dark_bubble_luma: i32,
) {
    if is_dark_bg {
        box_blur_rgb_vertical_and_cb_inner::<true>(
            tmp,
            dst,
            ds_in_cb,
            acc_r,
            acc_g,
            acc_b,
            width,
            height,
            radius,
            bright_bubble_luma,
            bright_banner_max,
            dark_bubble_luma,
        );
    } else {
        box_blur_rgb_vertical_and_cb_inner::<false>(
            tmp,
            dst,
            ds_in_cb,
            acc_r,
            acc_g,
            acc_b,
            width,
            height,
            radius,
            bright_bubble_luma,
            bright_banner_max,
            dark_bubble_luma,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn box_blur_rgb_vertical_and_cb_inner<const DARK: bool>(
    tmp: &[u8],
    dst: &mut [u8],
    ds_in_cb: &mut [u8],
    acc_r: &mut [u32],
    acc_g: &mut [u32],
    acc_b: &mut [u32],
    width: usize,
    height: usize,
    radius: usize,
    bright_bubble_luma: i32,
    bright_banner_max: i32,
    dark_bubble_luma: i32,
) {
    let full_win = (2 * radius + 1) as u32;
    let inv_full = ((1u32 << 20) + (full_win >> 1)) / full_win;
    let row_bytes = width * 3;

    let ar = &mut acc_r[..width];
    let ag = &mut acc_g[..width];
    let ab = &mut acc_b[..width];
    ar.fill(0);
    ag.fill(0);
    ab.fill(0);

    let init_end = radius.min(height - 1);
    let mut cnt = (init_end + 1) as u32;
    for y in 0..=init_end {
        let row = &tmp[y * row_bytes..(y + 1) * row_bytes];
        for (px, ((r, g), b)) in row
            .chunks_exact(3)
            .zip(ar.iter_mut().zip(ag.iter_mut()).zip(ab.iter_mut()))
        {
            *r += px[0] as u32;
            *g += px[1] as u32;
            *b += px[2] as u32;
        }
    }

    if height > 2 * radius + 1 {
        // Top ramp: 0..radius (add hi row only)
        for y in 0..radius {
            let inv = ((1u32 << 20) + (cnt >> 1)) / cnt;
            let dst_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
            let cb_row = &mut ds_in_cb[y * width..(y + 1) * width];
            let hi_row = &tmp[(y + radius + 1) * row_bytes..(y + radius + 2) * row_bytes];
            for (((dpx, cb), hi), ((r, g), b)) in dst_row
                .chunks_exact_mut(3)
                .zip(cb_row.iter_mut())
                .zip(hi_row.chunks_exact(3))
                .zip(ar.iter_mut().zip(ag.iter_mut()).zip(ab.iter_mut()))
            {
                let br = ((*r * inv) >> 20) as u8;
                let bg = ((*g * inv) >> 20) as u8;
                let bb = ((*b * inv) >> 20) as u8;
                dpx[0] = br;
                dpx[1] = bg;
                dpx[2] = bb;
                *cb = cb_flag::<DARK>(
                    br,
                    bg,
                    bb,
                    bright_bubble_luma,
                    bright_banner_max,
                    dark_bubble_luma,
                );
                *r += hi[0] as u32;
                *g += hi[1] as u32;
                *b += hi[2] as u32;
            }
            cnt += 1;
        }

        // Branchless interior: radius .. height - radius - 1 (cnt == full_win, sub lo + add hi)
        let mid_end = height - radius - 1;
        for y in radius..mid_end {
            let dst_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
            let cb_row = &mut ds_in_cb[y * width..(y + 1) * width];
            let lo_row = &tmp[(y - radius) * row_bytes..(y - radius + 1) * row_bytes];
            let hi_row = &tmp[(y + radius + 1) * row_bytes..(y + radius + 2) * row_bytes];
            for ((((dpx, cb), lo), hi), ((r, g), b)) in dst_row
                .chunks_exact_mut(3)
                .zip(cb_row.iter_mut())
                .zip(lo_row.chunks_exact(3))
                .zip(hi_row.chunks_exact(3))
                .zip(ar.iter_mut().zip(ag.iter_mut()).zip(ab.iter_mut()))
            {
                let br = ((*r * inv_full) >> 20) as u8;
                let bg = ((*g * inv_full) >> 20) as u8;
                let bb = ((*b * inv_full) >> 20) as u8;
                dpx[0] = br;
                dpx[1] = bg;
                dpx[2] = bb;
                *cb = cb_flag::<DARK>(
                    br,
                    bg,
                    bb,
                    bright_bubble_luma,
                    bright_banner_max,
                    dark_bubble_luma,
                );
                *r = *r + hi[0] as u32 - lo[0] as u32;
                *g = *g + hi[1] as u32 - lo[1] as u32;
                *b = *b + hi[2] as u32 - lo[2] as u32;
            }
        }

        // Transition row + bottom ramp: height - radius - 1 .. height (sub lo only)
        for y in mid_end..height {
            let inv = if cnt == full_win {
                inv_full
            } else {
                ((1u32 << 20) + (cnt >> 1)) / cnt
            };
            let dst_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
            let cb_row = &mut ds_in_cb[y * width..(y + 1) * width];
            if y + 1 < height {
                let lo_row = &tmp[(y - radius) * row_bytes..(y - radius + 1) * row_bytes];
                for (((dpx, cb), lo), ((r, g), b)) in dst_row
                    .chunks_exact_mut(3)
                    .zip(cb_row.iter_mut())
                    .zip(lo_row.chunks_exact(3))
                    .zip(ar.iter_mut().zip(ag.iter_mut()).zip(ab.iter_mut()))
                {
                    let br = ((*r * inv) >> 20) as u8;
                    let bg = ((*g * inv) >> 20) as u8;
                    let bb = ((*b * inv) >> 20) as u8;
                    dpx[0] = br;
                    dpx[1] = bg;
                    dpx[2] = bb;
                    *cb = cb_flag::<DARK>(
                        br,
                        bg,
                        bb,
                        bright_bubble_luma,
                        bright_banner_max,
                        dark_bubble_luma,
                    );
                    *r -= lo[0] as u32;
                    *g -= lo[1] as u32;
                    *b -= lo[2] as u32;
                }
                cnt -= 1;
            } else {
                for ((dpx, cb), ((r, g), b)) in dst_row
                    .chunks_exact_mut(3)
                    .zip(cb_row.iter_mut())
                    .zip(ar.iter().zip(ag.iter()).zip(ab.iter()))
                {
                    let br = ((*r * inv) >> 20) as u8;
                    let bg = ((*g * inv) >> 20) as u8;
                    let bb = ((*b * inv) >> 20) as u8;
                    dpx[0] = br;
                    dpx[1] = bg;
                    dpx[2] = bb;
                    *cb = cb_flag::<DARK>(
                        br,
                        bg,
                        bb,
                        bright_bubble_luma,
                        bright_banner_max,
                        dark_bubble_luma,
                    );
                }
            }
        }
    } else {
        for y in 0..height {
            let inv = if cnt == full_win {
                inv_full
            } else {
                ((1u32 << 20) + (cnt >> 1)) / cnt
            };
            let dst_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
            let cb_row = &mut ds_in_cb[y * width..(y + 1) * width];
            for ((dpx, cb), ((r, g), b)) in dst_row
                .chunks_exact_mut(3)
                .zip(cb_row.iter_mut())
                .zip(ar.iter().zip(ag.iter()).zip(ab.iter()))
            {
                let br = ((*r * inv) >> 20) as u8;
                let bg = ((*g * inv) >> 20) as u8;
                let bb = ((*b * inv) >> 20) as u8;
                dpx[0] = br;
                dpx[1] = bg;
                dpx[2] = bb;
                *cb = cb_flag::<DARK>(
                    br,
                    bg,
                    bb,
                    bright_bubble_luma,
                    bright_banner_max,
                    dark_bubble_luma,
                );
            }
            if y >= radius {
                let lo_row = &tmp[(y - radius) * row_bytes..(y - radius + 1) * row_bytes];
                for (lo, ((r, g), b)) in lo_row
                    .chunks_exact(3)
                    .zip(ar.iter_mut().zip(ag.iter_mut()).zip(ab.iter_mut()))
                {
                    *r -= lo[0] as u32;
                    *g -= lo[1] as u32;
                    *b -= lo[2] as u32;
                }
                cnt -= 1;
            }
            if y + radius + 1 < height {
                let hi_row = &tmp[(y + radius + 1) * row_bytes..(y + radius + 2) * row_bytes];
                for (hi, ((r, g), b)) in hi_row
                    .chunks_exact(3)
                    .zip(ar.iter_mut().zip(ag.iter_mut()).zip(ab.iter_mut()))
                {
                    *r += hi[0] as u32;
                    *g += hi[1] as u32;
                    *b += hi[2] as u32;
                }
                cnt += 1;
            }
        }
    }
}

/// Dispatches 1x text classification in parallel across row bands aligned to `ds`.
/// Returns the total count of `ds` cells with `ds_sec_strong != 0`.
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
) -> usize {
    match (format, is_dark_bg, shift) {
        (PixelFormat::Rgba, true, 0) => classify_dispatch::<4, 0, 1, 2, true, 0>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, band_1x_rows,
            band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Rgba, true, _) => classify_dispatch::<4, 0, 1, 2, true, 1>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, band_1x_rows,
            band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Rgba, false, 0) => classify_dispatch::<4, 0, 1, 2, false, 0>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, band_1x_rows,
            band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Rgba, false, _) => classify_dispatch::<4, 0, 1, 2, false, 1>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, band_1x_rows,
            band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Bgra, true, 0) => classify_dispatch::<4, 2, 1, 0, true, 0>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, band_1x_rows,
            band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Bgra, true, _) => classify_dispatch::<4, 2, 1, 0, true, 1>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, band_1x_rows,
            band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Bgra, false, 0) => classify_dispatch::<4, 2, 1, 0, false, 0>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, band_1x_rows,
            band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Bgra, false, _) => classify_dispatch::<4, 2, 1, 0, false, 1>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, band_1x_rows,
            band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Rgb, true, 0) => classify_dispatch::<3, 0, 1, 2, true, 0>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, band_1x_rows,
            band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Rgb, true, _) => classify_dispatch::<3, 0, 1, 2, true, 1>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, band_1x_rows,
            band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Rgb, false, 0) => classify_dispatch::<3, 0, 1, 2, false, 0>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, band_1x_rows,
            band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
        (PixelFormat::Rgb, false, _) => classify_dispatch::<3, 0, 1, 2, false, 1>(
            data, ds_blur, ds_in_cb, flags_1x, ds_tc_raw, ds_sec_strong, width, dw, band_1x_rows,
            band_ds_rows, strong_thr, soft_thr, bg_luma, threads,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_dispatch<
    const STRIDE: usize,
    const R: usize,
    const G: usize,
    const B: usize,
    const DARK: bool,
    const SHIFT: usize,
>(
    data: &[u8],
    ds_blur: &[u8],
    ds_in_cb: &[u8],
    flags_1x: &mut [u8],
    ds_tc_raw: &mut [u8],
    ds_sec_strong: &mut [u8],
    width: usize,
    dw: usize,
    band_1x_rows: usize,
    band_ds_rows: usize,
    strong_thr: i32,
    soft_thr: i32,
    bg_luma: i32,
    threads: usize,
) -> usize {
    if threads <= 1 {
        return classify_band::<STRIDE, R, G, B, DARK, SHIFT>(
            data,
            ds_blur,
            ds_in_cb,
            flags_1x,
            ds_tc_raw,
            ds_sec_strong,
            width,
            dw,
            strong_thr,
            soft_thr,
            bg_luma,
        );
    }

    let data_chunk = band_1x_rows * width * STRIDE;
    let flags_chunk = band_1x_rows * width;
    let ds_chunk = band_ds_rows * dw;
    let mut total_sec = 0usize;

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for (((((d_c, b_c), cb_c), f_c), tc_c), sec_c) in data
            .chunks(data_chunk)
            .zip(ds_blur.chunks(ds_chunk * 3))
            .zip(ds_in_cb.chunks(ds_chunk))
            .zip(flags_1x.chunks_mut(flags_chunk))
            .zip(ds_tc_raw.chunks_mut(ds_chunk))
            .zip(ds_sec_strong.chunks_mut(ds_chunk))
        {
            handles.push(s.spawn(move || {
                classify_band::<STRIDE, R, G, B, DARK, SHIFT>(
                    d_c, b_c, cb_c, f_c, tc_c, sec_c, width, dw, strong_thr, soft_thr, bg_luma,
                )
            }));
        }
        for h in handles {
            total_sec += h.join().unwrap();
        }
    });

    total_sec
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn classify_pixel_no_cb<
    const STRIDE: usize,
    const R: usize,
    const G: usize,
    const B: usize,
    const DARK: bool,
>(
    px: &[u8],
    br: i32,
    bg: i32,
    bb: i32,
    strong_thr: i32,
    soft_thr: i32,
    bg_luma: i32,
    cell_peak: &mut u8,
) -> u8 {
    let ri = px[R] as i32;
    let gi = px[G] as i32;
    let bi = px[B] as i32;
    let prim = if DARK {
        (ri - br).max(gi - bg).max(bi - bb)
    } else {
        (br - ri).max(bg - gi).max(bb - bi)
    };
    let f = u8::from(prim > strong_thr) | (u8::from(prim > soft_thr) << 1);
    if (f & 1) != 0 {
        let fg_delta = if DARK {
            ri.max(gi).max(bi) - bg_luma
        } else {
            bg_luma - ri.min(gi).min(bi)
        };
        let peak = fg_delta.clamp(1, 255) as u8;
        if peak > *cell_peak {
            *cell_peak = peak;
        }
    }
    f
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn classify_pixel_with_cb<
    const STRIDE: usize,
    const R: usize,
    const G: usize,
    const B: usize,
    const DARK: bool,
>(
    px: &[u8],
    br: i32,
    bg: i32,
    bb: i32,
    strong_thr: i32,
    soft_thr: i32,
    bg_luma: i32,
    cell_peak: &mut u8,
    any_sec: &mut u8,
) -> u8 {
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
    if sec > strong_thr {
        f |= 1;
        *any_sec = 1;
    }
    if sec > soft_thr {
        f |= 2;
    }
    if (f & 1) != 0 {
        let fg_delta = if DARK {
            ri.max(gi).max(bi) - bg_luma
        } else {
            bg_luma - ri.min(gi).min(bi)
        };
        let peak = fg_delta.clamp(1, 255) as u8;
        if peak > *cell_peak {
            *cell_peak = peak;
        }
    }
    f
}

#[allow(clippy::too_many_arguments)]
fn classify_band<
    const STRIDE: usize,
    const R: usize,
    const G: usize,
    const B: usize,
    const DARK: bool,
    const SHIFT: usize,
>(
    data: &[u8],
    ds_blur: &[u8],
    ds_in_cb: &[u8],
    flags_1x: &mut [u8],
    ds_tc_raw: &mut [u8],
    ds_sec_strong: &mut [u8],
    width: usize,
    dw: usize,
    strong_thr: i32,
    soft_thr: i32,
    bg_luma: i32,
) -> usize {
    let row_bytes = width * STRIDE;
    let band_h = flags_1x.len() / width;
    let mut sec_count = 0usize;

    if SHIFT == 0 {
        for y in 0..band_h {
            let ds_row = y * dw;
            let blur_row = &ds_blur[ds_row * 3..(ds_row + dw) * 3];
            let in_cb_row = &ds_in_cb[ds_row..ds_row + dw];
            let tc_row = &mut ds_tc_raw[ds_row..ds_row + dw];
            let sec_row = &mut ds_sec_strong[ds_row..ds_row + dw];
            let flags_row = &mut flags_1x[y * width..(y + 1) * width];
            let data_row = &data[y * row_bytes..(y + 1) * row_bytes];

            for (((((px, bpx), &cb), fl), tc), sec) in data_row
                .chunks_exact(STRIDE)
                .zip(blur_row.chunks_exact(3))
                .zip(in_cb_row.iter())
                .zip(flags_row.iter_mut())
                .zip(tc_row.iter_mut())
                .zip(sec_row.iter_mut())
            {
                let br = bpx[0] as i32;
                let bg = bpx[1] as i32;
                let bb = bpx[2] as i32;
                let mut cell_peak = 0u8;
                if cb == 0 {
                    *fl = classify_pixel_no_cb::<STRIDE, R, G, B, DARK>(
                        px,
                        br,
                        bg,
                        bb,
                        strong_thr,
                        soft_thr,
                        bg_luma,
                        &mut cell_peak,
                    );
                    *tc = cell_peak;
                    *sec = 0;
                } else {
                    let mut any_sec = 0u8;
                    *fl = classify_pixel_with_cb::<STRIDE, R, G, B, DARK>(
                        px,
                        br,
                        bg,
                        bb,
                        strong_thr,
                        soft_thr,
                        bg_luma,
                        &mut cell_peak,
                        &mut any_sec,
                    );
                    *tc = cell_peak;
                    *sec = any_sec;
                    sec_count += any_sec as usize;
                }
            }
        }
    } else {
        // SHIFT == 1: process 2x2 pixel blocks per `ds` cell in a single pass
        let pairs_y = band_h >> 1;
        let pairs_x = width >> 1;

        for dy in 0..pairs_y {
            let y0 = dy << 1;
            let ds_row = dy * dw;
            let blur_row = &ds_blur[ds_row * 3..(ds_row + dw) * 3];
            let in_cb_row = &ds_in_cb[ds_row..ds_row + dw];
            let tc_row = &mut ds_tc_raw[ds_row..ds_row + dw];
            let sec_row = &mut ds_sec_strong[ds_row..ds_row + dw];

            let d0 = &data[y0 * row_bytes..(y0 + 1) * row_bytes];
            let d1 = &data[(y0 + 1) * row_bytes..(y0 + 2) * row_bytes];
            let (f0_full, f1_full) =
                flags_1x[y0 * width..(y0 + 2) * width].split_at_mut(width);

            for ((((((p0, p1), bpx), &cb), (fl0, fl1)), tc), sec) in d0
                .chunks_exact(STRIDE * 2)
                .zip(d1.chunks_exact(STRIDE * 2))
                .zip(blur_row[..pairs_x * 3].chunks_exact(3))
                .zip(in_cb_row[..pairs_x].iter())
                .zip(
                    f0_full[..pairs_x * 2]
                        .chunks_exact_mut(2)
                        .zip(f1_full[..pairs_x * 2].chunks_exact_mut(2)),
                )
                .zip(tc_row[..pairs_x].iter_mut())
                .zip(sec_row[..pairs_x].iter_mut())
            {
                let br = bpx[0] as i32;
                let bg = bpx[1] as i32;
                let bb = bpx[2] as i32;
                let mut cell_peak = 0u8;
                if cb == 0 {
                    fl0[0] = classify_pixel_no_cb::<STRIDE, R, G, B, DARK>(
                        &p0[..STRIDE], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                    );
                    fl0[1] = classify_pixel_no_cb::<STRIDE, R, G, B, DARK>(
                        &p0[STRIDE..], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                    );
                    fl1[0] = classify_pixel_no_cb::<STRIDE, R, G, B, DARK>(
                        &p1[..STRIDE], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                    );
                    fl1[1] = classify_pixel_no_cb::<STRIDE, R, G, B, DARK>(
                        &p1[STRIDE..], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                    );
                    *tc = cell_peak;
                    *sec = 0;
                } else {
                    let mut any_sec = 0u8;
                    fl0[0] = classify_pixel_with_cb::<STRIDE, R, G, B, DARK>(
                        &p0[..STRIDE], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                        &mut any_sec,
                    );
                    fl0[1] = classify_pixel_with_cb::<STRIDE, R, G, B, DARK>(
                        &p0[STRIDE..], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                        &mut any_sec,
                    );
                    fl1[0] = classify_pixel_with_cb::<STRIDE, R, G, B, DARK>(
                        &p1[..STRIDE], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                        &mut any_sec,
                    );
                    fl1[1] = classify_pixel_with_cb::<STRIDE, R, G, B, DARK>(
                        &p1[STRIDE..], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                        &mut any_sec,
                    );
                    *tc = cell_peak;
                    *sec = any_sec;
                    sec_count += any_sec as usize;
                }
            }

            if (width & 1) != 0 {
                let dx = pairs_x;
                let x = width - 1;
                let bo = dx * 3;
                let br = blur_row[bo] as i32;
                let bg = blur_row[bo + 1] as i32;
                let bb = blur_row[bo + 2] as i32;
                let mut cell_peak = 0u8;
                let p0 = &d0[x * STRIDE..(x + 1) * STRIDE];
                let p1 = &d1[x * STRIDE..(x + 1) * STRIDE];
                if in_cb_row[dx] == 0 {
                    f0_full[x] = classify_pixel_no_cb::<STRIDE, R, G, B, DARK>(
                        p0, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                    );
                    f1_full[x] = classify_pixel_no_cb::<STRIDE, R, G, B, DARK>(
                        p1, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                    );
                    tc_row[dx] = cell_peak;
                    sec_row[dx] = 0;
                } else {
                    let mut any_sec = 0u8;
                    f0_full[x] = classify_pixel_with_cb::<STRIDE, R, G, B, DARK>(
                        p0, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak, &mut any_sec,
                    );
                    f1_full[x] = classify_pixel_with_cb::<STRIDE, R, G, B, DARK>(
                        p1, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak, &mut any_sec,
                    );
                    tc_row[dx] = cell_peak;
                    sec_row[dx] = any_sec;
                    sec_count += any_sec as usize;
                }
            }
        }

        // Optional trailing odd 1x row
        if (band_h & 1) != 0 {
            let y = band_h - 1;
            let dy = pairs_y;
            let ds_row = dy * dw;
            let blur_row = &ds_blur[ds_row * 3..(ds_row + dw) * 3];
            let in_cb_row = &ds_in_cb[ds_row..ds_row + dw];
            let tc_row = &mut ds_tc_raw[ds_row..ds_row + dw];
            let sec_row = &mut ds_sec_strong[ds_row..ds_row + dw];
            let d0 = &data[y * row_bytes..(y + 1) * row_bytes];
            let f0 = &mut flags_1x[y * width..(y + 1) * width];

            for (((((p0, bpx), &cb), fl0), tc), sec) in d0
                .chunks_exact(STRIDE * 2)
                .zip(blur_row[..pairs_x * 3].chunks_exact(3))
                .zip(in_cb_row[..pairs_x].iter())
                .zip(f0[..pairs_x * 2].chunks_exact_mut(2))
                .zip(tc_row[..pairs_x].iter_mut())
                .zip(sec_row[..pairs_x].iter_mut())
            {
                let br = bpx[0] as i32;
                let bg = bpx[1] as i32;
                let bb = bpx[2] as i32;
                let mut cell_peak = 0u8;
                if cb == 0 {
                    fl0[0] = classify_pixel_no_cb::<STRIDE, R, G, B, DARK>(
                        &p0[..STRIDE], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                    );
                    fl0[1] = classify_pixel_no_cb::<STRIDE, R, G, B, DARK>(
                        &p0[STRIDE..], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                    );
                    *tc = cell_peak;
                    *sec = 0;
                } else {
                    let mut any_sec = 0u8;
                    fl0[0] = classify_pixel_with_cb::<STRIDE, R, G, B, DARK>(
                        &p0[..STRIDE], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                        &mut any_sec,
                    );
                    fl0[1] = classify_pixel_with_cb::<STRIDE, R, G, B, DARK>(
                        &p0[STRIDE..], br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                        &mut any_sec,
                    );
                    *tc = cell_peak;
                    *sec = any_sec;
                    sec_count += any_sec as usize;
                }
            }

            if (width & 1) != 0 {
                let dx = pairs_x;
                let x = width - 1;
                let bo = dx * 3;
                let br = blur_row[bo] as i32;
                let bg = blur_row[bo + 1] as i32;
                let bb = blur_row[bo + 2] as i32;
                let mut cell_peak = 0u8;
                let p0 = &d0[x * STRIDE..(x + 1) * STRIDE];
                if in_cb_row[dx] == 0 {
                    f0[x] = classify_pixel_no_cb::<STRIDE, R, G, B, DARK>(
                        p0, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak,
                    );
                    tc_row[dx] = cell_peak;
                    sec_row[dx] = 0;
                } else {
                    let mut any_sec = 0u8;
                    f0[x] = classify_pixel_with_cb::<STRIDE, R, G, B, DARK>(
                        p0, br, bg, bb, strong_thr, soft_thr, bg_luma, &mut cell_peak, &mut any_sec,
                    );
                    tc_row[dx] = cell_peak;
                    sec_row[dx] = any_sec;
                    sec_count += any_sec as usize;
                }
            }
        }
    }

    sec_count
}

/// Computes one row of 3-tap horizontal dilation of `(flags_1x & 1) & ds_word_keep`.
#[inline]
fn compute_dh_row<const SHIFT: usize>(
    flags_row: &[u8],
    keep_row: &[u8],
    out: &mut [u8],
    width: usize,
) {
    if width == 1 {
        out[0] = (flags_row[0] & 1) & keep_row[0];
        return;
    }
    if SHIFT == 0 {
        let mut prev = 0u8;
        let mut curr = (flags_row[0] & 1) & keep_row[0];
        for ((&f_next, &k_next), dst) in flags_row[1..]
            .iter()
            .zip(&keep_row[1..width])
            .zip(&mut out[..width - 1])
        {
            let next = (f_next & 1) & k_next;
            *dst = prev | curr | next;
            prev = curr;
            curr = next;
        }
        out[width - 1] = prev | curr;
    } else {
        let k0 = keep_row[0];
        let c0 = (flags_row[0] & 1) & k0;
        let c1 = (flags_row[1] & 1) & k0;
        out[0] = c0 | c1;
        let mut prev = c0;
        let mut curr = c1;
        for ((fp, &k), op) in flags_row[2..]
            .chunks_exact(2)
            .zip(&keep_row[1..])
            .zip(out[1..].chunks_exact_mut(2))
        {
            let n0 = (fp[0] & 1) & k;
            let n1 = (fp[1] & 1) & k;
            op[0] = prev | curr | n0;
            op[1] = curr | n0 | n1;
            prev = n0;
            curr = n1;
        }
        if (width & 1) != 0 {
            let last = (flags_row[width - 1] & 1) & keep_row[width >> 1];
            out[width - 2] = prev | curr | last;
            out[width - 1] = curr | last;
        } else {
            out[width - 1] = prev | curr;
        }
    }
}

/// Parallel in-place masking fused with 3-tap horizontal + vertical dilation via L1 ring buffers.
#[allow(clippy::too_many_arguments)]
fn mask_fused_parallel(
    data: &mut [u8],
    flags_1x: &[u8],
    ds_word_keep: &[u8],
    ds_coarse: &[u8],
    ds_aa: &[u8],
    ring_1x: &mut [u8],
    width: usize,
    height: usize,
    dw: usize,
    shift: usize,
    band_1x_rows: usize,
    opaque_rgb: [u8; 3],
    format: PixelFormat,
    threads: usize,
) {
    match (format, shift) {
        (PixelFormat::Rgba, 0) => mask_fused_dispatch::<4, 0, 1, 2, 0>(
            data, flags_1x, ds_word_keep, ds_coarse, ds_aa, ring_1x, width, height, dw,
            band_1x_rows, opaque_rgb, threads,
        ),
        (PixelFormat::Rgba, _) => mask_fused_dispatch::<4, 0, 1, 2, 1>(
            data, flags_1x, ds_word_keep, ds_coarse, ds_aa, ring_1x, width, height, dw,
            band_1x_rows, opaque_rgb, threads,
        ),
        (PixelFormat::Bgra, 0) => mask_fused_dispatch::<4, 2, 1, 0, 0>(
            data, flags_1x, ds_word_keep, ds_coarse, ds_aa, ring_1x, width, height, dw,
            band_1x_rows, opaque_rgb, threads,
        ),
        (PixelFormat::Bgra, _) => mask_fused_dispatch::<4, 2, 1, 0, 1>(
            data, flags_1x, ds_word_keep, ds_coarse, ds_aa, ring_1x, width, height, dw,
            band_1x_rows, opaque_rgb, threads,
        ),
        (PixelFormat::Rgb, 0) => mask_fused_dispatch::<3, 0, 1, 2, 0>(
            data, flags_1x, ds_word_keep, ds_coarse, ds_aa, ring_1x, width, height, dw,
            band_1x_rows, opaque_rgb, threads,
        ),
        (PixelFormat::Rgb, _) => mask_fused_dispatch::<3, 0, 1, 2, 1>(
            data, flags_1x, ds_word_keep, ds_coarse, ds_aa, ring_1x, width, height, dw,
            band_1x_rows, opaque_rgb, threads,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn mask_fused_dispatch<
    const STRIDE: usize,
    const R: usize,
    const G: usize,
    const B: usize,
    const SHIFT: usize,
>(
    data: &mut [u8],
    flags_1x: &[u8],
    ds_word_keep: &[u8],
    ds_coarse: &[u8],
    ds_aa: &[u8],
    ring_1x: &mut [u8],
    width: usize,
    height: usize,
    dw: usize,
    band_1x_rows: usize,
    opaque_rgb: [u8; 3],
    threads: usize,
) {
    let ring_stride = 3 * width;
    if threads <= 1 {
        mask_fused_band::<STRIDE, R, G, B, SHIFT>(
            data,
            flags_1x,
            ds_word_keep,
            ds_coarse,
            ds_aa,
            &mut ring_1x[..ring_stride],
            width,
            height,
            dw,
            0,
            opaque_rgb,
        );
        return;
    }
    let chunk = band_1x_rows * width * STRIDE;
    thread::scope(|s| {
        for (t, (d_c, ring_c)) in data
            .chunks_mut(chunk)
            .zip(ring_1x.chunks_mut(ring_stride))
            .enumerate()
        {
            let y0 = t * band_1x_rows;
            s.spawn(move || {
                mask_fused_band::<STRIDE, R, G, B, SHIFT>(
                    d_c,
                    flags_1x,
                    ds_word_keep,
                    ds_coarse,
                    ds_aa,
                    ring_c,
                    width,
                    height,
                    dw,
                    y0,
                    opaque_rgb,
                );
            });
        }
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mask_row<
    const STRIDE: usize,
    const R: usize,
    const G: usize,
    const B: usize,
    const SHIFT: usize,
>(
    data_row: &mut [u8],
    flags_row: &[u8],
    dh_prev: &[u8],
    dh_curr: &[u8],
    dh_next: &[u8],
    coarse_row: &[u8],
    aa_row: &[u8],
    width: usize,
    opaque_px: &[u8; STRIDE],
) {
    if SHIFT == 0 {
        for (((((px, &fl), (&dp, &dc)), &dn), &coarse), &aa) in data_row
            .chunks_exact_mut(STRIDE)
            .zip(flags_row.iter())
            .zip(dh_prev.iter().zip(dh_curr.iter()))
            .zip(dh_next.iter())
            .zip(coarse_row.iter())
            .zip(aa_row.iter())
        {
            if (coarse | dp | dc | dn) == 0 && !(aa != 0 && (fl & 2) != 0) {
                px.copy_from_slice(opaque_px);
            }
        }
    } else {
        let pairs = width >> 1;
        for (((((px2, fl2), (dp2, dc2)), dn2), &coarse), &aa) in data_row
            .chunks_exact_mut(STRIDE * 2)
            .zip(flags_row.chunks_exact(2))
            .zip(dh_prev.chunks_exact(2).zip(dh_curr.chunks_exact(2)))
            .zip(dh_next.chunks_exact(2))
            .zip(&coarse_row[..pairs])
            .zip(&aa_row[..pairs])
        {
            if coarse != 0 {
                continue;
            }
            if aa == 0 {
                if (dp2[0] | dc2[0] | dn2[0]) == 0 {
                    px2[..STRIDE].copy_from_slice(opaque_px);
                }
                if (dp2[1] | dc2[1] | dn2[1]) == 0 {
                    px2[STRIDE..].copy_from_slice(opaque_px);
                }
            } else {
                if (dp2[0] | dc2[0] | dn2[0]) == 0 && (fl2[0] & 2) == 0 {
                    px2[..STRIDE].copy_from_slice(opaque_px);
                }
                if (dp2[1] | dc2[1] | dn2[1]) == 0 && (fl2[1] & 2) == 0 {
                    px2[STRIDE..].copy_from_slice(opaque_px);
                }
            }
        }
        if (width & 1) != 0 {
            let x = width - 1;
            let dx = pairs;
            if (coarse_row[dx] | dh_prev[x] | dh_curr[x] | dh_next[x]) == 0
                && !(aa_row[dx] != 0 && (flags_row[x] & 2) != 0)
            {
                data_row[x * STRIDE..(x + 1) * STRIDE].copy_from_slice(opaque_px);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mask_fused_band<
    const STRIDE: usize,
    const R: usize,
    const G: usize,
    const B: usize,
    const SHIFT: usize,
>(
    data: &mut [u8],
    flags_1x: &[u8],
    ds_word_keep: &[u8],
    ds_coarse: &[u8],
    ds_aa: &[u8],
    ring: &mut [u8],
    width: usize,
    height: usize,
    dw: usize,
    y_offset: usize,
    opaque_rgb: [u8; 3],
) {
    let mut opaque_px = [255u8; STRIDE];
    opaque_px[R] = opaque_rgb[0];
    opaque_px[G] = opaque_rgb[1];
    opaque_px[B] = opaque_rgb[2];

    let row_bytes = width * STRIDE;
    let band_h = data.len() / row_bytes;
    if band_h == 0 {
        return;
    }

    let (r0, rest) = ring.split_at_mut(width);
    let (r1, r2) = rest.split_at_mut(width);
    let mut buf_prev = r0;
    let mut buf_curr = r1;
    let mut buf_next = r2;

    // Seed `buf_curr` (y_offset) and `buf_prev` (y_offset.saturating_sub(1))
    {
        let dy0 = y_offset >> SHIFT;
        compute_dh_row::<SHIFT>(
            &flags_1x[y_offset * width..(y_offset + 1) * width],
            &ds_word_keep[dy0 * dw..(dy0 + 1) * dw],
            buf_curr,
            width,
        );
        if y_offset == 0 {
            buf_prev.copy_from_slice(buf_curr);
        } else {
            let y_p = y_offset - 1;
            let dy_p = y_p >> SHIFT;
            compute_dh_row::<SHIFT>(
                &flags_1x[y_p * width..(y_p + 1) * width],
                &ds_word_keep[dy_p * dw..(dy_p + 1) * dw],
                buf_prev,
                width,
            );
        }
    }

    for ly in 0..band_h {
        let y = y_offset + ly;
        let dy = y >> SHIFT;
        let coarse_row = &ds_coarse[dy * dw..(dy + 1) * dw];
        let aa_row = &ds_aa[dy * dw..(dy + 1) * dw];
        let flags_row = &flags_1x[y * width..(y + 1) * width];
        let data_row = &mut data[ly * row_bytes..(ly + 1) * row_bytes];

        if y + 1 < height {
            let y_n = y + 1;
            let dy_n = y_n >> SHIFT;
            compute_dh_row::<SHIFT>(
                &flags_1x[y_n * width..(y_n + 1) * width],
                &ds_word_keep[dy_n * dw..(dy_n + 1) * dw],
                buf_next,
                width,
            );
            mask_row::<STRIDE, R, G, B, SHIFT>(
                data_row, flags_row, buf_prev, buf_curr, buf_next, coarse_row, aa_row, width,
                &opaque_px,
            );
            std::mem::swap(&mut buf_prev, &mut buf_curr);
            std::mem::swap(&mut buf_curr, &mut buf_next);
        } else {
            // Very last row of the image: `y_next == y`, so `dh_next` is `buf_curr`
            mask_row::<STRIDE, R, G, B, SHIFT>(
                data_row, flags_row, buf_prev, buf_curr, buf_curr, coarse_row, aa_row, width,
                &opaque_px,
            );
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn within_bounds(
    rgb: &[u8],
    o: usize,
    r_lo: u8,
    r_span: u8,
    g_lo: u8,
    g_span: u8,
    b_lo: u8,
    b_span: u8,
) -> bool {
    rgb[o].wrapping_sub(r_lo) <= r_span
        && rgb[o + 1].wrapping_sub(g_lo) <= g_span
        && rgb[o + 2].wrapping_sub(b_lo) <= b_span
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

/// Separable 100% row-major binary dilation with branchless interior and bitwise-OR vertical fast paths.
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

    // Horizontal pass
    if width > 2 * rx + 1 {
        let mid_end = width - rx - 1;
        let mid_len = mid_end - rx;
        for y in 0..height {
            let row = y * width;
            let s_row = &src[row..row + width];
            let t_row = &mut tmp[row..row + width];
            let mut count = 0u16;
            for &v in &s_row[..=rx] {
                count += u16::from(v != 0);
            }
            // Left ramp: 0..rx
            for (x, t) in t_row[..rx].iter_mut().enumerate() {
                *t = u8::from(count > 0);
                count += u16::from(s_row[x + rx + 1] != 0);
            }
            // Branchless interior: rx .. width - rx - 1
            for ((t, &lo), &hi) in t_row[rx..mid_end]
                .iter_mut()
                .zip(&s_row[..mid_len])
                .zip(&s_row[2 * rx + 1..2 * rx + 1 + mid_len])
            {
                *t = u8::from(count > 0);
                count = count + u16::from(hi != 0) - u16::from(lo != 0);
            }
            // Right ramp: width - rx - 1 .. width
            for (t, &lo) in t_row[mid_end..width]
                .iter_mut()
                .zip(&s_row[mid_end - rx..width - rx])
            {
                *t = u8::from(count > 0);
                count -= u16::from(lo != 0);
            }
        }
    } else {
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
    }

    // Vertical pass: SIMD-friendly bitwise OR fast paths for ry == 1 and ry == 2
    if ry == 1 {
        if height == 1 {
            dst[..width].copy_from_slice(&tmp[..width]);
            return;
        }
        // y = 0
        for ((d, &r0), &r1) in dst[..width]
            .iter_mut()
            .zip(&tmp[..width])
            .zip(&tmp[width..2 * width])
        {
            *d = r0 | r1;
        }
        // Interior: 1 .. height - 1
        for y in 1..height - 1 {
            let r0 = &tmp[(y - 1) * width..y * width];
            let r1 = &tmp[y * width..(y + 1) * width];
            let r2 = &tmp[(y + 1) * width..(y + 2) * width];
            let d_row = &mut dst[y * width..(y + 1) * width];
            for (((d, &a), &b), &c) in d_row.iter_mut().zip(r0).zip(r1).zip(r2) {
                *d = a | b | c;
            }
        }
        // y = height - 1
        let last = (height - 1) * width;
        for ((d, &r0), &r1) in dst[last..last + width]
            .iter_mut()
            .zip(&tmp[last - width..last])
            .zip(&tmp[last..last + width])
        {
            *d = r0 | r1;
        }
        return;
    }

    if ry == 2 && height >= 5 {
        // y = 0
        for (((d, &a), &b), &c) in dst[..width]
            .iter_mut()
            .zip(&tmp[..width])
            .zip(&tmp[width..2 * width])
            .zip(&tmp[2 * width..3 * width])
        {
            *d = a | b | c;
        }
        // y = 1
        for ((((d, &a), &b), &c), &e) in dst[width..2 * width]
            .iter_mut()
            .zip(&tmp[..width])
            .zip(&tmp[width..2 * width])
            .zip(&tmp[2 * width..3 * width])
            .zip(&tmp[3 * width..4 * width])
        {
            *d = a | b | c | e;
        }
        // Interior: 2 .. height - 2
        for y in 2..height - 2 {
            let r0 = &tmp[(y - 2) * width..(y - 1) * width];
            let r1 = &tmp[(y - 1) * width..y * width];
            let r2 = &tmp[y * width..(y + 1) * width];
            let r3 = &tmp[(y + 1) * width..(y + 2) * width];
            let r4 = &tmp[(y + 2) * width..(y + 3) * width];
            let d_row = &mut dst[y * width..(y + 1) * width];
            for (((((d, &a), &b), &c), &e), &f) in
                d_row.iter_mut().zip(r0).zip(r1).zip(r2).zip(r3).zip(r4)
            {
                *d = a | b | c | e | f;
            }
        }
        // y = height - 2
        let y2 = (height - 2) * width;
        for ((((d, &a), &b), &c), &e) in dst[y2..y2 + width]
            .iter_mut()
            .zip(&tmp[y2 - 2 * width..y2 - width])
            .zip(&tmp[y2 - width..y2])
            .zip(&tmp[y2..y2 + width])
            .zip(&tmp[y2 + width..y2 + 2 * width])
        {
            *d = a | b | c | e;
        }
        // y = height - 1
        let y1 = (height - 1) * width;
        for (((d, &a), &b), &c) in dst[y1..y1 + width]
            .iter_mut()
            .zip(&tmp[y1 - 2 * width..y1 - width])
            .zip(&tmp[y1 - width..y1])
            .zip(&tmp[y1..y1 + width])
        {
            *d = a | b | c;
        }
        return;
    }

    // General fused vertical pass (`tmp` values are guaranteed 0 or 1)
    let acc_w = &mut acc[..width];
    acc_w.fill(0);
    let init_end = ry.min(height - 1);
    for y in 0..=init_end {
        for (a, &v) in acc_w.iter_mut().zip(&tmp[y * width..(y + 1) * width]) {
            *a += v as u16;
        }
    }

    if height > 2 * ry + 1 {
        for y in 0..ry {
            let d_row = &mut dst[y * width..(y + 1) * width];
            let hi_row = &tmp[(y + ry + 1) * width..(y + ry + 2) * width];
            for ((d, a), &hi) in d_row.iter_mut().zip(acc_w.iter_mut()).zip(hi_row) {
                *d = u8::from(*a > 0);
                *a += hi as u16;
            }
        }
        let mid_end = height - ry - 1;
        for y in ry..mid_end {
            let d_row = &mut dst[y * width..(y + 1) * width];
            let lo_row = &tmp[(y - ry) * width..(y - ry + 1) * width];
            let hi_row = &tmp[(y + ry + 1) * width..(y + ry + 2) * width];
            for (((d, a), &lo), &hi) in d_row
                .iter_mut()
                .zip(acc_w.iter_mut())
                .zip(lo_row)
                .zip(hi_row)
            {
                *d = u8::from(*a > 0);
                *a = *a + hi as u16 - lo as u16;
            }
        }
        for y in mid_end..height {
            let d_row = &mut dst[y * width..(y + 1) * width];
            if y + 1 < height {
                let lo_row = &tmp[(y - ry) * width..(y - ry + 1) * width];
                for ((d, a), &lo) in d_row.iter_mut().zip(acc_w.iter_mut()).zip(lo_row) {
                    *d = u8::from(*a > 0);
                    *a -= lo as u16;
                }
            } else {
                for (d, &a) in d_row.iter_mut().zip(acc_w.iter()) {
                    *d = u8::from(a > 0);
                }
            }
        }
    } else {
        for y in 0..height {
            let d_row = &mut dst[y * width..(y + 1) * width];
            for (d, &a) in d_row.iter_mut().zip(acc_w.iter()) {
                *d = u8::from(a > 0);
            }
            if y >= ry {
                let lo_row = &tmp[(y - ry) * width..(y - ry + 1) * width];
                for (a, &lo) in acc_w.iter_mut().zip(lo_row) {
                    *a -= lo as u16;
                }
            }
            if y + ry + 1 < height {
                let hi_row = &tmp[(y + ry + 1) * width..(y + ry + 2) * width];
                for (a, &hi) in acc_w.iter_mut().zip(hi_row) {
                    *a += hi as u16;
                }
            }
        }
    }
}

/// Separable 100% row-major binary erosion with branchless interior and bitwise-AND fast path.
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

    // Horizontal pass
    if width > 2 * radius + 1 {
        let mid_end = width - radius - 1;
        let mid_len = mid_end - radius;
        for y in 0..height {
            let row = y * width;
            let s_row = &src[row..row + width];
            let t_row = &mut tmp[row..row + width];
            let mut zeros = 0u16;
            for &v in &s_row[..=radius] {
                zeros += u16::from(v == 0);
            }
            for (x, t) in t_row[..radius].iter_mut().enumerate() {
                *t = u8::from(zeros == 0);
                zeros += u16::from(s_row[x + radius + 1] == 0);
            }
            for ((t, &lo), &hi) in t_row[radius..mid_end]
                .iter_mut()
                .zip(&s_row[..mid_len])
                .zip(&s_row[2 * radius + 1..2 * radius + 1 + mid_len])
            {
                *t = u8::from(zeros == 0);
                zeros = zeros + u16::from(hi == 0) - u16::from(lo == 0);
            }
            for (t, &lo) in t_row[mid_end..width]
                .iter_mut()
                .zip(&s_row[mid_end - radius..width - radius])
            {
                *t = u8::from(zeros == 0);
                zeros -= u16::from(lo == 0);
            }
        }
    } else {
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
    }

    // Vertical pass: bitwise AND fast path for radius == 1
    if radius == 1 {
        if height == 1 {
            dst[..width].copy_from_slice(&tmp[..width]);
            return;
        }
        for ((d, &r0), &r1) in dst[..width]
            .iter_mut()
            .zip(&tmp[..width])
            .zip(&tmp[width..2 * width])
        {
            *d = r0 & r1;
        }
        for y in 1..height - 1 {
            let r0 = &tmp[(y - 1) * width..y * width];
            let r1 = &tmp[y * width..(y + 1) * width];
            let r2 = &tmp[(y + 1) * width..(y + 2) * width];
            let d_row = &mut dst[y * width..(y + 1) * width];
            for (((d, &a), &b), &c) in d_row.iter_mut().zip(r0).zip(r1).zip(r2) {
                *d = a & b & c;
            }
        }
        let last = (height - 1) * width;
        for ((d, &r0), &r1) in dst[last..last + width]
            .iter_mut()
            .zip(&tmp[last - width..last])
            .zip(&tmp[last..last + width])
        {
            *d = r0 & r1;
        }
        return;
    }

    // General fused vertical pass (`tmp` values are guaranteed 0 or 1, so `v == 0` is `v ^ 1`)
    let acc_w = &mut acc[..width];
    acc_w.fill(0);
    let init_end = radius.min(height - 1);
    for y in 0..=init_end {
        for (a, &v) in acc_w.iter_mut().zip(&tmp[y * width..(y + 1) * width]) {
            *a += (v ^ 1) as u16;
        }
    }

    if height > 2 * radius + 1 {
        for y in 0..radius {
            let d_row = &mut dst[y * width..(y + 1) * width];
            let hi_row = &tmp[(y + radius + 1) * width..(y + radius + 2) * width];
            for ((d, a), &hi) in d_row.iter_mut().zip(acc_w.iter_mut()).zip(hi_row) {
                *d = u8::from(*a == 0);
                *a += (hi ^ 1) as u16;
            }
        }
        let mid_end = height - radius - 1;
        for y in radius..mid_end {
            let d_row = &mut dst[y * width..(y + 1) * width];
            let lo_row = &tmp[(y - radius) * width..(y - radius + 1) * width];
            let hi_row = &tmp[(y + radius + 1) * width..(y + radius + 2) * width];
            for (((d, a), &lo), &hi) in d_row
                .iter_mut()
                .zip(acc_w.iter_mut())
                .zip(lo_row)
                .zip(hi_row)
            {
                *d = u8::from(*a == 0);
                *a = *a + (hi ^ 1) as u16 - (lo ^ 1) as u16;
            }
        }
        for y in mid_end..height {
            let d_row = &mut dst[y * width..(y + 1) * width];
            if y + 1 < height {
                let lo_row = &tmp[(y - radius) * width..(y - radius + 1) * width];
                for ((d, a), &lo) in d_row.iter_mut().zip(acc_w.iter_mut()).zip(lo_row) {
                    *d = u8::from(*a == 0);
                    *a -= (lo ^ 1) as u16;
                }
            } else {
                for (d, &a) in d_row.iter_mut().zip(acc_w.iter()) {
                    *d = u8::from(a == 0);
                }
            }
        }
    } else {
        for y in 0..height {
            let d_row = &mut dst[y * width..(y + 1) * width];
            for (d, &a) in d_row.iter_mut().zip(acc_w.iter()) {
                *d = u8::from(a == 0);
            }
            if y >= radius {
                let lo_row = &tmp[(y - radius) * width..(y - radius + 1) * width];
                for (a, &lo) in acc_w.iter_mut().zip(lo_row) {
                    *a -= (lo ^ 1) as u16;
                }
            }
            if y + radius + 1 < height {
                let hi_row = &tmp[(y + radius + 1) * width..(y + radius + 2) * width];
                for (a, &hi) in acc_w.iter_mut().zip(hi_row) {
                    *a += (hi ^ 1) as u16;
                }
            }
        }
    }
}

/// Division-free scanline border flood-fill using a `(u16, u16)` DFS stack.
fn fill_holes_submask(
    mask: &[u8],
    visited: &mut [u8],
    stack: &mut Vec<(u16, u16)>,
    w: usize,
    h: usize,
) {
    visited.fill(0);
    stack.clear();
    if w == 0 || h == 0 {
        return;
    }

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
        let y = cy as usize;
        let row = y * w;
        let mut lx = cx as usize;
        while lx > 0 && mask[row + lx - 1] == 0 && visited[row + lx - 1] == 0 {
            lx -= 1;
            visited[row + lx] = 1;
        }
        let mut rx = cx as usize;
        while rx + 1 < w && mask[row + rx + 1] == 0 && visited[row + rx + 1] == 0 {
            rx += 1;
            visited[row + rx] = 1;
        }

        if y > 0 {
            let up = row - w;
            let mut in_span = false;
            for x in lx..=rx {
                let idx = up + x;
                if mask[idx] == 0 && visited[idx] == 0 {
                    if !in_span {
                        visited[idx] = 1;
                        stack.push((x as u16, (y - 1) as u16));
                        in_span = true;
                    }
                } else {
                    in_span = false;
                }
            }
        }
        if y + 1 < h {
            let dn = row + w;
            let mut in_span = false;
            for x in lx..=rx {
                let idx = dn + x;
                if mask[idx] == 0 && visited[idx] == 0 {
                    if !in_span {
                        visited[idx] = 1;
                        stack.push((x as u16, (y + 1) as u16));
                        in_span = true;
                    }
                } else {
                    in_span = false;
                }
            }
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

    #[test]
    fn odd_dimensions_and_downsampled_multithreaded_path_preserve_text() {
        let (w, h) = (641usize, 481usize);
        let mut cfg = FilterConfig::default();
        cfg.downsample_pixel_threshold = 0;
        cfg.max_threads = Some(2);
        let mut filter = ChatOpaqueFilter::new(cfg);

        let mut frame = vec![0u8; w * h * 4];
        for px in frame.chunks_exact_mut(4) {
            px.copy_from_slice(&[40, 44, 52, 255]);
        }
        for y in 200..216 {
            for x in 100..400 {
                let i = (y * w + x) * 4;
                frame[i..i + 4].copy_from_slice(&[235, 235, 240, 255]);
            }
        }

        assert_eq!(
            filter.filter_bgra_in_place(&mut frame, w, h),
            BackdropPolarity::Dark
        );
        assert_eq!(&frame[0..4], &[0, 0, 0, 255]);
        let text_px = (208 * w + 250) * 4;
        assert_eq!(&frame[text_px..text_px + 4], &[235, 235, 240, 255]);
    }
}