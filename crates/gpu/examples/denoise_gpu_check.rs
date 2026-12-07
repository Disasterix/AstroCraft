//! Runs learned noise reduction on the GPU, times it, and compares it with the CPU forward pass.
//!
//! `cargo run --release -p photocraft-gpu --features native --example denoise_gpu_check -- <model.safetensors> <in.f32> <width> <height> <out.f32> [--cpu] [--budget MB]`
//!
//! `in.f32` and `out.f32` are little-endian float32 samples, row by row; `out.f32` gets the GPU's
//! result. With `--cpu` the CPU result is computed too and the largest difference printed; `--budget` is the GPU memory for feature maps (default 1024 MB).

use photocraft_algo::astro::learned::Denoiser;
use photocraft_algo::astro::stack::Plane;
use photocraft_gpu::GpuDenoiser;
use photocraft_gpu::context::NativeContext;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, model, input, w, h, output, rest @ ..] = &args[..] else {
        return Err("usage: denoise_gpu_check <model.safetensors> <in.f32> <width> <height> <out.f32> [--cpu]".into());
    };
    let model = Denoiser::from_safetensors(&std::fs::read(model)?)?;
    let bytes = std::fs::read(input)?;
    let data: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let (w, h): (usize, usize) = (w.parse()?, h.parse()?);
    if data.len() != w * h {
        return Err(format!("{input}: {} samples, not {w} x {h}", data.len()).into());
    }
    let plane = Plane { w, h, data };
    let ctx = NativeContext::new()?;
    let started = std::time::Instant::now();
    let budget_mb: u64 = rest.iter().position(|a| a == "--budget").and_then(|i| rest.get(i + 1)).map_or(Ok(1024), |v| v.parse())?;
    let gpu = GpuDenoiser::new(ctx.device(), ctx.queue(), &model, budget_mb << 20).map_err(|e| e.0)?;
    eprintln!(
        "{} ({:?}): {} tiles a run, set up in {:.2} s",
        ctx.adapter_name(),
        ctx.backend(),
        photocraft_algo::astro::learned::TileNetwork::batch(&gpu),
        started.elapsed().as_secs_f32()
    );
    // The first run compiles the kernels in the driver; time the second.
    let first = std::time::Instant::now();
    let out = model.denoise_on(&gpu, &plane, 1.0, &|_| true)?.ok_or("cancelled")?;
    eprintln!("first run {:.2} s", first.elapsed().as_secs_f32());
    let again = std::time::Instant::now();
    let out2 = model.denoise_on(&gpu, &plane, 1.0, &|_| true)?.ok_or("cancelled")?;
    eprintln!("{w} x {h} in {:.2} s", again.elapsed().as_secs_f32());
    if out.data != out2.data {
        eprintln!("note: two GPU runs differ");
    }
    if rest.iter().any(|a| a == "--cpu") {
        let cpu_started = std::time::Instant::now();
        let cpu = model.denoise(&plane, 1.0, &|_| true).ok_or("cancelled")?;
        let cpu_secs = cpu_started.elapsed().as_secs_f32();
        let diff = out.data.iter().zip(&cpu.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let change = out.data.iter().zip(&plane.data).map(|(a, b)| (a - b).abs()).sum::<f32>() / plane.data.len() as f32;
        eprintln!("cpu {cpu_secs:.2} s; largest |gpu - cpu| {diff:.3e} (mean change made {change:.3e})");
    }
    std::fs::write(output, out.data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    Ok(())
}
