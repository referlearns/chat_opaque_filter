# Chat Opaque Filter (Rust)

Filtro genérico en Rust **sin dependencias externas** para convertir fondos semi-traslúcidos de chats en videojuegos o apps en un fondo opaco de alto contraste (`#000000` o `#FFFFFF`).

![alt text](filter_demo.png "Result demo")

## Características

- **Polaridad automática:** rellena con negro (`#000000`) en fondos traslúcidos oscuros o blanco (`#FFFFFF`) en fondos blanquecinos para maximizar el contraste del OCR.
- **Genérico y adaptativo:** conserva texto flotante de cualquier color, caracteres CJK y latinos con *anti-aliasing* por histéresis, burbujas opacas, barras resaltadas y stickers.
- **Alto rendimiento:** paralelismo con `std::thread::scope`, pasadas *row-major*, rejilla auxiliar `1/2×` (>300k px) y cero asignaciones por frame tras el primer tick.
- **Formatos soportados:** `RGBA`, `BGRA` y `RGB` *in-place*.

## Integración

```rust
use chat_opaque_filter::{ChatOpaqueFilter, FilterConfig};

let mut filter = ChatOpaqueFilter::new(FilterConfig::default());
let polarity = filter.filter_bgra_in_place(&mut frame_bgra, width, height);
```

## Benchmark

Coloca capturas recortadas al área del chat en `input/input_X.png` y ejecuta:

```bash
cargo test
cargo run --release
```

El programa mide al menos 50 ejecuciones (`avg`, `p50`, `p90`, `p95`) y guarda los resultados concatenados de izquierda a derecha en `output.png`. En pruebas con 4 juegos (52 muestras), promedió ~11–12 ms en recortes estándar y 19.4 ms global.