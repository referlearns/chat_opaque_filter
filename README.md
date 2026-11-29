# Chat Opaque Filter (Rust)

A generic, **zero-dependency** Rust filter that converts semi-translucent chat backgrounds in games or apps into a high-contrast opaque backdrop (`#000000` or `#FFFFFF`).

![alt text](filter_demo.png "Result demo")

## Benchmark (5-run average · 260 samples)

**Normalized average latency: `0.31 ms` per `100×100 px` (10,000 px²)** · Overall average: **`8.34 ms`** (`p50: 8.31 ms` · `p90: 10.69 ms` · `p95: 11.18 ms` · `min: 4.69 ms`).

| Image | Resolution | avg | p50 | p90 | p95 | ms / 100×100 px |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `input_1.png` | 621×577 | 5.10 ms | 5.00 ms | 5.57 ms | 6.05 ms | 0.14 ms |
| `input_2.png` | 680×251 | 9.75 ms | 9.63 ms | 10.26 ms | 10.95 ms | 0.57 ms |
| `input_3.png` | 664×631 | 8.06 ms | 7.34 ms | 11.62 ms | 12.29 ms | 0.19 ms |
| `input_4.png` | 639×226 | 10.44 ms | 10.37 ms | 11.12 ms | 11.37 ms | 0.72 ms |
| **Global (52×5)** | **~273k px/img** | **8.34 ms** | **8.31 ms** | **10.69 ms** | **11.18 ms** | **0.31 ms** |

*(Note: `input_1` and `input_3` exceed 300k px and automatically enable the `1/2×` auxiliary grid + multi-threading, which yields lower per-pixel cost than smaller crops running at `1×`.)*

## Features

- **Automatic polarity:** fills dark translucent backdrops with black (`#000000`) or light/frosted backdrops with white (`#FFFFFF`) to maximize OCR contrast.
- **Generic and adaptive:** preserves floating text of any color, CJK and Latin characters with hysteresis anti-aliasing, opaque speech bubbles, highlighted banners, and stickers.
- **High performance:** multi-threaded with `std::thread::scope`, row-major passes, `1/2×` auxiliary grid (>300k px), and zero heap allocations per frame after the first tick.
- **Supported formats:** `RGBA`, `BGRA`, and `RGB` in-place.

## Integration

```rust
use chat_opaque_filter::{ChatOpaqueFilter, FilterConfig};

let mut filter = ChatOpaqueFilter::new(FilterConfig::default());
let polarity = filter.filter_bgra_in_place(&mut frame_bgra, width, height);
```

## Configuration

Use `FilterConfig::default()` for the calibrated defaults, `FilterConfig::with_intensity(0.0..=1.0)` for a single aggressiveness knob (`0.5` = default, `< 0.5` = gentler for faint text, `> 0.5` = stricter on busy 2D/3D scenes), or tune individual fields directly (also editable at runtime via `filter.config_mut()`):

```rust
let mut cfg = FilterConfig::with_intensity(0.7);
cfg.enable_bubbles = false; // faster on bubble-less chats (LoL, WoW, RS3)
cfg.max_threads = Some(4);  // cap CPU threads to avoid competing with the game
let mut filter = ChatOpaqueFilter::new(cfg);
```

| Parameter | Default | Purpose |
| :--- | :--- | :--- |
| `text_strong_threshold` | `36` | Local contrast threshold for text stroke cores (higher removes more background noise). |
| `text_soft_threshold` | `12` | Soft contrast threshold for anti-aliasing around strokes (key for CJK legibility). |
| `blur_radius_scale` | `0.018` | Local background blur kernel ratio relative to `min(width, height)`. |
| `backdrop_luma_split` | `128` | Median luminance split between `Dark` and `Light` backdrop modes. |
| `override_polarity` | `None` | Forces `Dark` or `Light` polarity manually instead of auto-detecting. |
| `override_opaque_rgb` | `None` | Custom opaque fill color `[R, G, B]` instead of auto `#000000` / `#FFFFFF`. |
| `enable_speckle_filter` | `true` | Toggles horizontal word-cluster suppression of stray background speckles. |
| `speckle_min_word_ratio` | `0.00004` | Minimum area fraction for a word cluster to survive speckle suppression. |
| `min_cluster_fg_contrast` | `68` | Minimum peak global contrast (2nd highest per-channel delta from `bg_luma`) for a word cluster outside contrasting bubbles to survive; removes attenuated background text without eroding CJK strokes (`0` to disable, scaled by `with_intensity`). |
| `drop_clipped_edge_slivers` | `true` | Discards ultra-thin text slivers (`<= 2` `ds` px tall) clipped at the top or bottom border of the crop. |
| `enable_bubbles` | `true` | Toggles opaque speech-bubble detection (disable for extra speed on bubble-less chats). |
| `bubble_color_tolerance` | `6` | Max per-channel tolerance relative to the seed pixel when growing a bubble. |
| `max_bubble_color_std` | `3.0` | Max per-channel standard deviation allowed inside a uniform UI bubble fill. |
| `min_bubble_luma_delta` | `18` | Minimum directional luminance separation from `bg_luma` for border-touching bubble candidates; prevents dark/shadowed edge patches from being misclassified as bubbles while keeping interior dark-grey bubbles. |
| `min_bubble_fill_ratio` | `0.58` | Minimum bounding-box compactness required to accept a speech bubble. |
| `min_bubble_ratio` / `max_bubble_ratio` | `0.0012` / `0.25` | Min and max frame area fractions for valid speech bubbles and highlight banners. |
| `enable_banners` | `true` | Toggles detection of horizontal highlighted/megaphone bars with inverted text. |
| `enable_stickers` | `true` | Toggles preservation of large non-text UI blocks (stickers/emojis). |
| `min_sticker_ratio` | `0.005` | Minimum frame area fraction to keep a sticker/emoji block. |
| `downsample_pixel_threshold` | `300_000` | Pixel count above which the `1/2×` auxiliary grid is used (`usize::MAX` forces `1×`, `0` always uses `1/2×`). |
| `max_threads` | `None` | Caps worker threads (`None` = auto, clamped to `1..=8`). |

## Running the Benchmark

Place chat-cropped screenshots in `input/input_X.png` and run:

```bash
cargo test
cargo run --release
```

The benchmark runs at least 50 samples distributed across all images (minimum 10 per image) and saves the left-to-right concatenated results to `output.png`.

## Disclaimer

All test images used in this project were obtained from the internet and are used solely for technical testing and demonstration of the filter.
