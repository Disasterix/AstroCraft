use serde_json::{Map, json};

use super::*;

/// A safetensors file of the training script's network with `base` channels; weights are small
/// pseudo-random values, and the output layer's are `out_scale` times that.
fn model_bytes(base: usize, out_scale: f32) -> Vec<u8> {
    model_bytes_in(base, out_scale, 1)
}

/// As [`model_bytes`], taking `inputs` channels (the image and `inputs - 1` settings).
fn model_bytes_in(base: usize, out_scale: f32, inputs: usize) -> Vec<u8> {
    let ch = [base, base * 2, base * 4, base * 8, base * 8];
    let mut shapes: Vec<(String, Vec<usize>)> = Vec::new();
    let mut conv = |name: String, shape: [usize; 4], out: usize| {
        shapes.push((format!("{name}.weight"), shape.to_vec()));
        shapes.push((format!("{name}.bias"), vec![out]));
    };
    for i in 0..5 {
        let cin = if i == 0 { inputs } else { ch[i - 1] };
        conv(format!("enc.{i}.0"), [ch[i], cin, 3, 3], ch[i]);
        conv(format!("enc.{i}.2"), [ch[i], ch[i], 3, 3], ch[i]);
    }
    for (k, i) in (0..4).rev().enumerate() {
        conv(format!("up.{k}"), [ch[i + 1], ch[i], 2, 2], ch[i]);
        conv(format!("dec.{k}.0"), [ch[i], ch[i] * 2, 3, 3], ch[i]);
        conv(format!("dec.{k}.2"), [ch[i], ch[i], 3, 3], ch[i]);
    }
    conv("out".into(), [1, ch[0], 1, 1], 1);
    let mut header = Map::new();
    let mut data: Vec<u8> = Vec::new();
    let mut seed = 1u32;
    for (name, shape) in shapes {
        let n: usize = shape.iter().product();
        let scale = if name.starts_with("out.") { out_scale } else { 1.0 } / (shape.iter().skip(1).product::<usize>().max(1) as f32).sqrt();
        let start = data.len();
        for _ in 0..n {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale;
            data.extend(v.to_le_bytes());
        }
        header.insert(name, json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}));
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(data);
    bytes
}

/// Sky at 0.05 with stars and Gaussian-like noise of sigma about 0.01.
fn noisy(w: usize, h: usize) -> Plane {
    let mut seed = 7u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let data = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let star = 0.8 * (-((x - 50.0).powi(2) + (y - 40.0).powi(2)) / 4.0).exp();
            0.05 + star + 0.01 * (rnd() + rnd() + rnd()) * 2.0
        })
        .collect();
    Plane { w, h, data }
}

#[test]
fn a_network_that_adds_nothing_gives_back_its_input() {
    // The output layer's weights are zero: the network's correction is only its bias, which is
    // also small, so the units it works in must be undone exactly.
    let model = Denoiser::from_safetensors(&model_bytes(4, 0.0)).unwrap();
    let p = noisy(300, 210);
    let out = model.denoise(&p, 1.0, &|_| true).unwrap();
    let worst = p.data.iter().zip(&out.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let bias = 0.5 / (4.0f32).sqrt(); // the largest the output bias can be, in network units
    assert!(worst < 0.05 * bias.max(1.0), "the input comes back: off by {worst}");
}

#[test]
fn a_network_changes_the_image_everywhere_but_keeps_its_size_and_level() {
    let model = Denoiser::from_safetensors(&model_bytes(4, 1.0)).unwrap();
    let p = noisy(300, 210);
    let out = model.denoise(&p, 1.0, &|_| true).unwrap();
    assert_eq!((out.w, out.h), (p.w, p.h));
    assert!(out.data.iter().all(|v| v.is_finite()));
    // Every tile was written (a missed tile would equal the input exactly).
    for (x, y) in [(5, 5), (295, 5), (5, 205), (295, 205), (150, 105)] {
        assert_ne!(out.data[y * 300 + x], p.data[y * 300 + x], "pixel ({x}, {y}) went through the network");
    }
    let half = model.denoise(&p, 0.5, &|_| true).unwrap();
    let i = 105 * 300 + 150;
    assert!((half.data[i] - (p.data[i] + out.data[i]) / 2.0).abs() < 1e-5, "amount blends");
}

#[test]
fn cancelling_stops_the_run() {
    let model = Denoiser::from_safetensors(&model_bytes(4, 1.0)).unwrap();
    assert!(model.denoise(&noisy(600, 400), 1.0, &|_| false).is_none());
}

#[test]
fn files_that_are_not_models_are_errors_not_panics() {
    let good = model_bytes(4, 1.0);
    for bad in [&b""[..], &b"12345678"[..], &good[..good.len() / 2], &good[..40], b"\xff\xff\xff\xff\xff\xff\xff\xff{}"] {
        assert!(Denoiser::from_safetensors(bad).is_err());
    }
}

#[test]
fn the_noise_estimate_ignores_a_smooth_gradient_and_a_star() {
    let p = noisy(300, 210);
    let flat = Plane { data: p.data.iter().enumerate().map(|(i, v)| v + 0.3 * (i % 300) as f32 / 300.0).collect(), ..p.clone() };
    let (a, b) = (noise_sigma(&p), noise_sigma(&flat));
    assert!((a - b).abs() < 0.05 * a, "{a} vs {b}");
}

/// Data where most neighbours are equal (quantised, or smoothed before) measures no noise by the
/// median: the network's units then come from the mean difference, so the result is finite and
/// the network still runs, instead of every value turning huge.
#[test]
fn data_without_measurable_noise_still_gets_finite_units() {
    let (w, h) = (96, 80);
    let data: Vec<f32> = (0..w * h).map(|i| if i % 7 == 0 { 0.11 } else { 0.1 }).collect();
    let p = Plane { w, h, data };
    assert_eq!(noise_sigma(&p), 0.0, "the case under test");
    assert!(noise_scale(&p) > 0.0);
    let model = Denoiser::from_safetensors(&model_bytes(2, 1.0)).unwrap();
    let out = model.denoise(&p, 1.0, &|_| true).unwrap();
    assert!(out.data.iter().all(|v| v.is_finite() && (-1.0..2.0).contains(v)), "values stay near the data");
}

/// A setting folded into the first layer's bias gives what feeding it as a constant input plane
/// gives, away from the tile's edge (where the zero padding cuts the plane); and it changes the
/// result, so it isn't simply dropped.
#[test]
fn a_setting_folded_into_the_bias_matches_a_constant_input_plane() {
    let model = Denoiser::from_safetensors(&model_bytes_in(4, 1.0, 2)).unwrap();
    assert_eq!(model.conditions(), 1);
    let side = 320;
    let image = noisy(side, side).data;
    let mut both = image.clone();
    both.extend(std::iter::repeat_n(0.7f32, side * side));
    let fed = model.forward(&Maps { c: 2, h: side, w: side, data: both });
    let folded = model.conditioned(&[0.7]).forward(&Maps { c: 1, h: side, w: side, data: image.clone() });
    let at_zero = model.conditioned(&[0.0]).forward(&Maps { c: 1, h: side, w: side, data: image });
    let (mut worst, mut changed) = (0.0f32, 0.0f32);
    for y in 140..180 {
        for x in 140..180 {
            let i = y * side + x;
            worst = worst.max((fed[i] - folded[i]).abs());
            changed = changed.max((folded[i] - at_zero[i]).abs());
        }
    }
    assert!(worst < 1e-3 * changed.max(1e-6) + 1e-5, "folded differs from fed by {worst} (the setting moves it by {changed})");
    // The untrained test network damps what reaches it, so the move is small; it must still be far
    // above the rounding that separates the folded and the fed result.
    assert!(changed > 100.0 * worst.max(1e-8), "the setting must change the result (moved {changed}, folded vs fed {worst})");
}
