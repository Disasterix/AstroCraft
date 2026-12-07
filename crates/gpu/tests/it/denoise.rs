//! Learned noise reduction's GPU kernels against the CPU forward pass (the oracle), on a small
//! network of pseudo-random weights. Skips, with a message, when there is no adapter or device;
//! with `WGPU_BACKEND` set those fail instead, as in `camera_raw.rs`. The shader is validated
//! without a GPU, so a WGSL error fails on every runner.

use photocraft_algo::astro::learned::{Denoiser, TileNetwork};
use photocraft_algo::astro::stack::Plane;
use photocraft_gpu::GpuDenoiser;

/// A safetensors file of the training script's network with `base` channels and small
/// pseudo-random weights. A `base` that isn't a multiple of 8 leaves the kernels' last group of
/// output channels part empty.
fn model(base: usize) -> Denoiser {
    let ch = [base, base * 2, base * 4, base * 8, base * 8];
    let mut shapes: Vec<(String, Vec<usize>)> = Vec::new();
    let mut conv = |name: String, shape: [usize; 4]| {
        shapes.push((format!("{name}.weight"), shape.to_vec()));
        shapes.push((format!("{name}.bias"), vec![if name.starts_with("up.") { shape[1] } else { shape[0] }]));
    };
    for i in 0..5 {
        let cin = if i == 0 { 1 } else { ch[i - 1] };
        conv(format!("enc.{i}.0"), [ch[i], cin, 3, 3]);
        conv(format!("enc.{i}.2"), [ch[i], ch[i], 3, 3]);
    }
    for (k, i) in (0..4).rev().enumerate() {
        conv(format!("up.{k}"), [ch[i + 1], ch[i], 2, 2]);
        conv(format!("dec.{k}.0"), [ch[i], ch[i] * 2, 3, 3]);
        conv(format!("dec.{k}.2"), [ch[i], ch[i], 3, 3]);
    }
    conv("out".into(), [1, ch[0], 1, 1]);
    let mut header = Vec::new();
    let mut data: Vec<u8> = Vec::new();
    let mut seed = 1u32;
    for (name, shape) in shapes {
        let n: usize = shape.iter().product();
        let scale = 1.5 / (shape.iter().skip(1).product::<usize>().max(1) as f32).sqrt();
        let start = data.len();
        for _ in 0..n {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            data.extend((((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale).to_le_bytes());
        }
        let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
        header.push(format!(r#""{name}":{{"dtype":"F32","shape":[{}],"data_offsets":[{start},{}]}}"#, dims.join(","), data.len()));
    }
    let header = format!("{{{}}}", header.join(","));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend(data);
    Denoiser::from_safetensors(&bytes).unwrap_or_else(|e| panic!("the test model doesn't load: {e}"))
}

/// Sky at 0.05 with two stars and noise of sigma about 0.01.
fn noisy(w: usize, h: usize) -> Plane {
    let mut seed = 7u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let data = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let star = |cx: f32, cy: f32| 0.8 * (-((x - cx).powi(2) + (y - cy).powi(2)) / 4.0).exp();
            0.05 + star(50.0, 40.0) + star(470.0, 330.0) + 0.01 * (rnd() + rnd() + rnd()) * 2.0
        })
        .collect();
    Plane { w, h, data }
}

/// The kernels parse and validate (naga, as wgpu does before any driver sees them) with no
/// adapter: the GPU test below skips on runners without one.
#[test]
fn the_denoise_shader_validates_without_a_gpu() {
    let src = photocraft_gpu::DENOISE_SHADER;
    let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
}

/// Several tiles a run, a run that isn't full, tiles cut by the image's edge, and output channels
/// that don't fill the kernels' groups: the GPU gives the CPU's result to rounding, and the
/// network does change the image (so agreeing isn't trivial).
#[test]
fn the_gpu_network_gives_the_cpu_result() {
    let _lock = crate::GPU_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let required = std::env::var_os("WGPU_BACKEND").is_some();
    let fallback = std::env::var_os("PHOTOCRAFT_TEST_FALLBACK_ADAPTER").is_some();
    let options = wgpu::RequestAdapterOptions { force_fallback_adapter: fallback, ..Default::default() };
    let adapter = match pollster::block_on(crate::instance().request_adapter(&options)) {
        Ok(a) => a,
        Err(e) => {
            assert!(!required, "WGPU_BACKEND is set but has no adapter: {e}");
            eprintln!("skipping the denoise GPU test: no adapter ({e})");
            return;
        }
    };
    let (device, queue) = match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())) {
        Ok(d) => d,
        Err(e) => {
            assert!(!required, "WGPU_BACKEND is set but has no device: {e}");
            eprintln!("skipping the denoise GPU test: no device ({e})");
            return;
        }
    };
    let net = model(3);
    // Two tiles a run, and an image of three tiles: one full run and one part-full.
    let budget = (1..1024u64).map(|mb| mb << 20).find(|&b| GpuDenoiser::batch_for(&net, &device.limits(), b) == 2);
    let gpu = GpuDenoiser::new(&device, &queue, &net, budget.unwrap_or(1 << 30)).unwrap_or_else(|e| panic!("the kernels didn't build: {}", e.0));
    assert_eq!(gpu.batch(), 2, "the test needs runs of two tiles");
    let plane = noisy(1000, 400);
    let cpu = net.denoise(&plane, 1.0, &|_| true).unwrap_or_else(|| panic!("the CPU run was cancelled"));
    let on_gpu = net.denoise_on(&gpu, &plane, 1.0, &|_| true).unwrap_or_else(|e| panic!("the GPU run failed: {e}")).unwrap_or_else(|| panic!("cancelled"));
    let diff = cpu.data.iter().zip(&on_gpu.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let change = cpu.data.iter().zip(&plane.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(change > 1e-3, "the test network should change the image (largest change {change})");
    assert!(diff < change * 1e-3, "GPU and CPU differ by up to {diff} (the network changes the image by up to {change})");
}
