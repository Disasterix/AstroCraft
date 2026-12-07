//! Runs a learned noise reduction model on raw float data, to check an exported model against
//! the framework it was trained in.
//!
//! `cargo run --release -p photocraft-algo --example denoise_model_check -- <model.safetensors> <in.f32> <width> <height> <out.f32>`
//!
//! `in.f32` and `out.f32` are little-endian float32 samples, row by row.

use photocraft_algo::astro::learned::Denoiser;
use photocraft_algo::astro::stack::Plane;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, model, input, w, h, output] = &args[..] else {
        return Err("usage: denoise_model_check <model.safetensors> <in.f32> <width> <height> <out.f32>".into());
    };
    let model = Denoiser::from_safetensors(&std::fs::read(model)?)?;
    let bytes = std::fs::read(input)?;
    let data: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let (w, h): (usize, usize) = (w.parse()?, h.parse()?);
    if data.len() != w * h {
        return Err(format!("{input}: {} samples, not {w} x {h}", data.len()).into());
    }
    let started = std::time::Instant::now();
    let out = model.denoise(&Plane { w, h, data }, 1.0, &|_| true).ok_or("cancelled")?;
    eprintln!("{w} x {h} in {:.2} s", started.elapsed().as_secs_f32());
    std::fs::write(output, out.data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    Ok(())
}
