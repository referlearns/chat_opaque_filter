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

## Configuración

Usa `FilterConfig::default()` para los valores calibrados por defecto, `FilterConfig::with_intensity(0.0..=1.0)` para ajustar la agresividad con un solo control (`0.5` = default exacto, `< 0.5` = más suave para texto tenue, `> 0.5` = más estricto en fondos 2D/3D muy cargados), o modifica cada parámetro individualmente (también en caliente con `filter.config_mut()`):

```rust
let mut cfg = FilterConfig::with_intensity(0.7);
cfg.enable_bubbles = false; // más rápido en chats sin burbujas (LoL, WoW, RS3)
cfg.max_threads = Some(4);  // limita los hilos para no competir con el juego
let mut filter = ChatOpaqueFilter::new(cfg);
```

| Parámetro | Default | Función |
| :--- | :--- | :--- |
| `text_strong_threshold` | `36` | Contraste local fuerte para el núcleo del texto (más alto elimina más ruido de fondo). |
| `text_soft_threshold` | `12` | Contraste suave para conservar el *anti-aliasing* de los trazos (clave en caracteres CJK). |
| `blur_radius_scale` | `0.018` | Escala del kernel de blur local respecto a `min(width, height)`. |
| `backdrop_luma_split` | `128` | Umbral de luminancia mediana que separa fondos `Dark` y `Light`. |
| `override_polarity` | `None` | Fuerza manualmente la polaridad (`Dark` o `Light`) en lugar de detectarla automáticamente. |
| `override_opaque_rgb` | `None` | Color opaco personalizado `[R, G, B]` en vez de `#000000` / `#FFFFFF` automáticos. |
| `enable_speckle_filter` | `true` | Activa la supresión de motas aisladas por agrupación horizontal de palabras. |
| `speckle_min_word_ratio` | `0.00004` | Fracción mínima de área para conservar un bloque de palabra frente al ruido. |
| `min_cluster_fg_contrast` | `68` | Contraste pico global mínimo (2.º mayor delta por canal respecto a `bg_luma`) para conservar un clúster de palabra fuera de burbujas contrastadas; elimina texto atenuado detrás del chat sin erosionar trazos CJK (`0` para desactivar, escalado por `with_intensity`). |
| `drop_clipped_edge_slivers` | `true` | Descarta tiras muy finas de texto (`<= 2` px en `ds`) cortadas en el borde superior o inferior del recorte. |
| `enable_bubbles` | `true` | Activa la detección de burbujas opacas (desactívalo para ganar velocidad en chats sin burbujas). |
| `bubble_color_tolerance` | `6` | Tolerancia máxima por canal respecto a la semilla al expandir una burbuja. |
| `max_bubble_color_std` | `3.0` | Desviación estándar máxima por canal permitida dentro del relleno uniforme de una burbuja. |
| `min_bubble_luma_delta` | `18` | Separación direccional mínima de luminancia respecto a `bg_luma` para candidatas de burbuja que tocan los bordes; evita clasificar manchas oscuras del fondo como burbujas sin afectar burbujas grises interiores. |
| `min_bubble_fill_ratio` | `0.58` | Compacidad mínima del *bounding box* para aceptar una burbuja de chat. |
| `min_bubble_ratio` / `max_bubble_ratio` | `0.0012` / `0.25` | Fracciones mínima y máxima de área del frame para burbujas y barras resaltadas. |
| `enable_banners` | `true` | Activa la detección de franjas/megáfonos horizontales resaltados con texto invertido. |
| `enable_stickers` | `true` | Activa la conservación de bloques UI grandes no textuales (stickers/emojis). |
| `min_sticker_ratio` | `0.005` | Fracción mínima de área del frame para conservar un sticker o emoji. |
| `downsample_pixel_threshold` | `300_000` | Píxeles a partir de los cuales se activa la rejilla auxiliar `1/2×` (`usize::MAX` fuerza `1×`, `0` siempre usa `1/2×`). |
| `max_threads` | `None` | Límite de hilos de trabajo (`None` = automático, entre `1` y `8`). |

## Benchmark

Coloca capturas recortadas al área del chat en `input/input_X.png` y ejecuta:

```bash
cargo test
cargo run --release
```

El programa mide al menos 50 ejecuciones (`avg`, `p50`, `p90`, `p95`) y guarda los resultados concatenados de izquierda a derecha en `output.png`. En pruebas con 4 juegos (52 muestras), promedió ~11–12 ms en recortes estándar y 19.4 ms global.
