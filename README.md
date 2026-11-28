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

## Running the Benchmark

Place chat-cropped screenshots in `input/input_X.png` and run:

```bash
cargo test
cargo run --release
```

The benchmark runs at least 50 samples distributed across all images (minimum 10 per image) and saves the left-to-right concatenated results to `output.png`.

## Disclaimer

All test images used in this project were obtained from the internet and are used solely for technical testing and demonstration of the filter.