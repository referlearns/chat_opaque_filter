mod chat_opaque_filter;

use chat_opaque_filter::{ChatOpaqueFilter, FilterConfig};
use image::{imageops, Rgba, RgbaImage};
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn parse_input_index(path: &PathBuf) -> Option<u32> {
    let stem = path.file_stem()?.to_str()?;
    stem.strip_prefix("input_")?.parse::<u32>().ok()
}

fn percentile(sorted: &[Duration], p: usize) -> Duration {
    let idx = ((sorted.len() * p).div_ceil(100)).saturating_sub(1);
    sorted[idx.min(sorted.len() - 1)]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut entries: Vec<(u32, PathBuf)> = fs::read_dir("input")?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
        .filter_map(|p| parse_input_index(&p).map(|idx| (idx, p)))
        .collect();

    if entries.is_empty() {
        return Err("No input_X.png files found in ./input".into());
    }

    entries.sort_by_key(|(idx, _)| *idx);

    let n_inputs = entries.len();
    let loops_per_image = 50usize.div_ceil(n_inputs).max(10);
    let total_samples = n_inputs * loops_per_image;

    let mut filter = ChatOpaqueFilter::new(FilterConfig::default());
    let mut processed: Vec<RgbaImage> = Vec::with_capacity(n_inputs);
    let mut all_times: Vec<Duration> = Vec::with_capacity(total_samples);

    println!("Images: {n_inputs} | Loops/image: {loops_per_image} | Total samples: {total_samples}\n");

    for (_, path) in &entries {
        let original = image::open(path)?.to_rgba8();
        let (w, h) = (original.width() as usize, original.height() as usize);
        let mut work = original.clone();

        // Warm-up pass to size internal buffers for this image
        let polarity = filter.filter_rgba_in_place(&mut work, w, h);

        let mut img_times = Vec::with_capacity(loops_per_image);
        for _ in 0..loops_per_image {
            work.copy_from_slice(&original);
            let start = Instant::now();
            black_box(filter.filter_rgba_in_place(&mut work, w, h));
            let elapsed = start.elapsed();
            img_times.push(elapsed);
            all_times.push(elapsed);
        }

        img_times.sort_unstable();
        let avg = img_times.iter().sum::<Duration>() / loops_per_image as u32;
        println!(
            "{} ({w}x{h}, {polarity:?}) -> avg: {:.2?} | p50: {:.2?} | p90: {:.2?} | p95: {:.2?}",
            path.display(),
            avg,
            percentile(&img_times, 50),
            percentile(&img_times, 90),
            percentile(&img_times, 95),
        );

        processed.push(work);
    }

    all_times.sort_unstable();
    let global_avg = all_times.iter().sum::<Duration>() / all_times.len() as u32;
    println!("\nGlobal summary ({} samples):", all_times.len());
    println!("min: {:.2?}", all_times[0]);
    println!("avg: {:.2?}", global_avg);
    println!("p50: {:.2?}", percentile(&all_times, 50));
    println!("p90: {:.2?}", percentile(&all_times, 90));
    println!("p95: {:.2?}", percentile(&all_times, 95));
    println!("max: {:.2?}", all_times[all_times.len() - 1]);

    let total_w: u32 = processed.iter().map(|img| img.width()).sum();
    let max_h: u32 = processed.iter().map(|img| img.height()).max().unwrap_or(0);

    let mut canvas = RgbaImage::from_pixel(total_w, max_h, Rgba([0, 255, 0, 255]));
    let mut x_offset: i64 = 0;
    for img in &processed {
        imageops::replace(&mut canvas, img, x_offset, 0);
        x_offset += img.width() as i64;
    }

    canvas.save("output.png")?;
    println!("\nSaved to output.png ({total_w}x{max_h})");
    Ok(())
}