use super::combine::{Combine, FrameScale, Integration, Normalization, Rejection, combine_pixel};
use super::resample::{Interpolation, warp};
use super::transform::{Transform, TransformKind, fit};
use super::*;

const W: usize = 160;
const H: usize = 120;

fn hash(i: u32, salt: u32) -> f32 {
    let mut h = i.wrapping_mul(0x9E37_79B9) ^ salt.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xffff) as f32 / 65_536.0
}

/// Star positions and brightnesses in sky coordinates (the reference frame).
fn sky_stars() -> Vec<(f64, f64, f32)> {
    (0..70).map(|i| (10.0 + f64::from(hash(i, 1)) * 140.0, 10.0 + f64::from(hash(i, 2)) * 100.0, 0.05 + 0.6 * hash(i, 3).powi(2))).collect()
}

/// A frame seeing the sky through `to_frame` (reference → frame coordinates), with noise.
fn render(to_frame: &Transform, noise: f32, seed: u32) -> Plane {
    let s = 2.6f64 / 2.354_82;
    let stars: Vec<(f64, f64, f32)> = sky_stars().into_iter().filter_map(|(x, y, b)| to_frame.apply(x, y).map(|(u, v)| (u, v, b))).collect();
    let mut data = vec![0.0f32; W * H];
    for (i, v) in data.iter_mut().enumerate() {
        let (x, y) = ((i % W) as f64, (i / W) as f64);
        let mut sum = 0.1;
        for &(u, vv, b) in &stars {
            let r2 = (x - u).powi(2) + (y - vv).powi(2);
            if r2 < 64.0 {
                sum += f64::from(b) * (-r2 / (2.0 * s * s)).exp();
            }
        }
        *v = sum as f32 + noise * (hash(i as u32, seed) - 0.5) * 3.46;
    }
    Plane { w: W, h: H, data }
}

fn rotation(deg: f64, dx: f64, dy: f64) -> Transform {
    let (s, c) = deg.to_radians().sin_cos();
    let (cx, cy) = (W as f64 / 2.0, H as f64 / 2.0);
    Transform::translation(cx + dx, cy + dy).compose(&Transform { m: [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0] }).compose(&Transform::translation(-cx, -cy))
}

/// Largest distance between where two transforms send a grid of points.
fn worst_error(a: &Transform, b: &Transform) -> f64 {
    let mut worst = 0.0f64;
    for (x, y) in [(10.0, 10.0), (150.0, 10.0), (10.0, 110.0), (150.0, 110.0), (80.0, 60.0)] {
        let (p, q) = (a.apply(x, y).unwrap_or_default(), b.apply(x, y).unwrap_or_default());
        worst = worst.max((p.0 - q.0).hypot(p.1 - q.1));
    }
    worst
}

#[test]
fn transforms_fit_exactly_and_invert() {
    let t = rotation(3.0, 4.5, -2.25);
    let from: Vec<(f64, f64)> = [(0.0, 0.0), (100.0, 5.0), (30.0, 80.0), (140.0, 110.0), (70.0, 40.0)].to_vec();
    let to: Vec<(f64, f64)> = from.iter().map(|&(x, y)| t.apply(x, y).unwrap_or_default()).collect();
    for kind in [TransformKind::Similarity, TransformKind::Affine, TransformKind::Projective] {
        let f = fit(kind, &from, &to).unwrap_or(Transform::IDENTITY);
        assert!(worst_error(&f, &t) < 1e-6, "{kind:?}");
    }
    let back = t.inverse().unwrap_or(Transform::IDENTITY).compose(&t);
    assert!(worst_error(&back, &Transform::IDENTITY) < 1e-9);
}

#[test]
fn stars_are_found_with_their_size() {
    let p = render(&Transform::IDENTITY, 0.002, 7);
    let info = analyze(&p);
    assert!(info.field.stars.len() > 30, "{} stars", info.field.stars.len());
    let fwhm = info.field.median_fwhm().unwrap_or(0.0);
    assert!((2.0..3.5).contains(&fwhm), "FWHM near 2.6: {fwhm}");
    assert!(quality(&info) > 0.0);
}

#[test]
fn hot_pixels_and_cosmic_rays_are_not_stars() {
    let clean = analyze(&render(&Transform::IDENTITY, 0.002, 7));
    let mut p = render(&Transform::IDENTITY, 0.002, 7);
    // Many bright single pixels and short two-pixel streaks, brighter than most stars.
    for i in 0..300u32 {
        let (x, y) = (12 + (hash(i, 40) * 135.0) as usize, 12 + (hash(i, 41) * 95.0) as usize);
        p.data[y * W + x] = 0.9;
        if i % 3 == 0 {
            p.data[y * W + x + 1] = 0.8;
        }
    }
    let info = analyze(&p);
    let fwhm = info.field.median_fwhm().unwrap_or(0.0);
    assert!((2.0..3.5).contains(&fwhm), "the stars' size, not the hot pixels': {fwhm}");
    assert!(info.field.stars.len() <= clean.field.stars.len() + 3, "{} stars with hot pixels, {} without", info.field.stars.len(), clean.field.stars.len());
}

#[test]
fn trailed_stars_are_more_elongated_than_round_ones() {
    let round = render(&Transform::IDENTITY, 0.002, 7);
    // A tracking error: the sky drifts 5 pixels sideways during the exposure.
    let steps = 11;
    let mut trailed = Plane { w: W, h: H, data: vec![0.0; W * H] };
    for k in 0..steps {
        let shifted = render(&Transform::translation(5.0 * k as f64 / (steps - 1) as f64, 0.0), 0.002, 7 + k as u32);
        trailed.data.iter_mut().zip(&shifted.data).for_each(|(t, s)| *t += s / steps as f32);
    }
    let measure = |p: &Plane| stars::elongation(p, &analyze(p).field).unwrap_or(f32::NAN);
    let (r, t) = (measure(&round), measure(&trailed));
    assert!(r < 0.15, "round stars: {r}");
    assert!(t > r + 0.2, "trailed {t} vs round {r}");
}

#[test]
fn small_round_stars_measure_round_wherever_they_fall_on_the_pixel_grid() {
    // Stars two pixels wide (FWHM 2) at random sub-pixel positions: a wide lens on a large sensor.
    let s = 2.0f64 / 2.354_82;
    let mut p = Plane { w: W, h: H, data: vec![0.0; W * H] };
    for (i, v) in p.data.iter_mut().enumerate() {
        let (x, y) = ((i % W) as f64, (i / W) as f64);
        let mut sum = 0.1;
        for &(u, vv, b) in &sky_stars() {
            let r2 = (x - u).powi(2) + (y - vv).powi(2);
            if r2 < 36.0 {
                sum += f64::from(b) * (-r2 / (2.0 * s * s)).exp();
            }
        }
        *v = sum as f32 + 0.002 * (hash(i as u32, 9) - 0.5) * 3.46;
    }
    let e = stars::elongation(&p, &analyze(&p).field).unwrap_or(f32::NAN);
    assert!(e < 0.15, "round, if small: {e}");
}

#[test]
fn alignment_recovers_a_shift_and_rotation() {
    let truth = rotation(2.0, 7.3, -4.1);
    let reference = analyze(&render(&Transform::IDENTITY, 0.002, 1));
    let frame = analyze(&render(&truth, 0.002, 2));
    for kind in [TransformKind::Similarity, TransformKind::Affine, TransformKind::Projective] {
        let a = register::align(&reference.field.stars, &frame.field.stars, kind, 2.0).unwrap_or_else(|| panic!("{kind:?}: not aligned"));
        assert!(a.matched >= 20, "{kind:?}: {} matched", a.matched);
        // Projective's extra freedom extrapolates centroid noise to the corners a little more.
        let limit = if kind == TransformKind::Projective { 0.6 } else { 0.3 };
        assert!(worst_error(&a.transform, &truth) < limit, "{kind:?}: off by {}", worst_error(&a.transform, &truth));
    }
}

#[test]
fn unrelated_frames_do_not_align() {
    let reference = analyze(&render(&Transform::IDENTITY, 0.002, 1));
    // Another sky: as many stars, elsewhere.
    let other: Vec<stars::Star> = (0..60)
        .map(|i| stars::Star { x: f64::from(hash(i, 91)) * 150.0, y: f64::from(hash(i, 92)) * 110.0, flux: f64::from(60 - i), fwhm: 2.6 })
        .collect();
    assert!(register::align(&reference.field.stars, &other, TransformKind::Affine, 2.0).is_none());
}

#[test]
fn warping_through_the_identity_keeps_the_frame() {
    let p = render(&Transform::IDENTITY, 0.002, 5);
    for kernel in [Interpolation::Nearest, Interpolation::Bilinear, Interpolation::Bicubic, Interpolation::Lanczos3] {
        let out = warp(&p, &Transform::IDENTITY, Grid { x0: 0.0, y0: 0.0, w: W, h: H }, kernel, true);
        let worst = out.data.iter().zip(&p.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-5, "{kernel:?}: {worst}");
    }
    // Shifted half a frame: the left half has no data.
    let out = warp(&p, &Transform::translation(-80.0, 0.0), Grid { x0: 0.0, y0: 0.0, w: W, h: H }, Interpolation::Lanczos3, true);
    assert!(out.data[10].is_nan() && out.data[W - 10].is_finite());
}

#[test]
fn clamping_stops_ringing() {
    // A sharp step sampled half-way: Lanczos overshoots without the clamp.
    let data: Vec<f32> = (0..W * H).map(|i| if i % W < 80 { 0.0 } else { 1.0 }).collect();
    let p = Plane { w: W, h: H, data };
    let shift = Transform::translation(0.5, 0.0);
    let ringing = warp(&p, &shift, Grid { x0: 0.0, y0: 0.0, w: W, h: H }, Interpolation::Lanczos3, false);
    let clamped = warp(&p, &shift, Grid { x0: 0.0, y0: 0.0, w: W, h: H }, Interpolation::Lanczos3, true);
    let range = |q: &Plane| q.data.iter().filter(|v| v.is_finite()).fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    let (lo, hi) = range(&ringing);
    assert!(lo < -0.01 || hi > 1.01, "Lanczos rings without the clamp");
    let (lo, hi) = range(&clamped);
    assert!(lo >= 0.0 && hi <= 1.0, "no overshoot with it: {lo}..{hi}");
}

fn spread(v: &[f32]) -> f32 {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / v.len() as f32).sqrt()
}

#[test]
fn rejection_removes_a_trail_and_stacking_lowers_noise() {
    let truth = 0.2f32;
    let frames: Vec<Vec<f32>> = (0..15u32)
        .map(|f| {
            (0..400u32)
                .map(|i| {
                    let trail = f == 4 && i % 20 == 7; // a bright line through one frame
                    truth + 0.02 * (hash(i, f + 10) - 0.5) * 3.46 + if trail { 0.8 } else { 0.0 }
                })
                .collect()
        })
        .collect();
    let slices: Vec<&[f32]> = frames.iter().map(Vec::as_slice).collect();
    let scales = vec![FrameScale { scale: 1.0, offset: 0.0, weight: 1.0 }; 15];
    for rejection in [Rejection::Sigma, Rejection::Winsorized, Rejection::LinearFit, Rejection::Percentile, Rejection::MinMax] {
        let (low, high) = match rejection {
            Rejection::Percentile => (0.5, 0.5),
            Rejection::MinMax => (1.0, 1.0),
            _ => (4.0, 3.0),
        };
        let p = Integration { combine: Combine::Average, rejection, low, high };
        let out = combine_rows(&slices, &scales, &p, 400);
        let on_trail = out[7].value;
        assert!((on_trail - truth).abs() < 0.03, "{rejection:?}: the trail is gone ({on_trail})");
        assert!(out[7].high >= 1, "{rejection:?}: it was counted as rejected high");
        let values: Vec<f32> = out.iter().map(|c| c.value).collect();
        assert!(spread(&values) < spread(&frames[0]) * 0.5, "{rejection:?}: stacking 15 frames lowers the noise");
    }
    let none = combine_rows(&slices, &scales, &Integration { combine: Combine::Average, rejection: Rejection::None, low: 3.0, high: 3.0 }, 400);
    assert!(none[7].value > truth + 0.03, "without rejection the trail shows");
}

#[test]
fn combining_keeps_two_values_and_weights_count() {
    let mut v = vec![(1.0, 1.0), (100.0, 1.0)];
    let c = combine_pixel(&mut v, &Integration { combine: Combine::Average, rejection: Rejection::Sigma, low: 0.1, high: 0.1 });
    assert_eq!(c.kept, 2);
    let mut v = vec![(0.0, 1.0), (1.0, 3.0)];
    let c = combine_pixel(&mut v, &Integration { combine: Combine::Average, rejection: Rejection::None, low: 0.0, high: 0.0 });
    assert!(c.value > 0.5, "the heavier frame pulls the average: {}", c.value);
    let s = FrameScale::new(Normalization::Scaled, 0.3, 0.02, 0.2, 0.01, 1.0);
    assert!((0.3 * s.scale + s.offset - 0.2).abs() < 1e-6, "the sky level maps to the reference's");
}

#[test]
fn output_area_grows_for_a_union_and_shrinks_for_the_overlap() {
    let shifted = (Transform::translation(20.0, 10.0), W, H);
    let identity = (Transform::IDENTITY, W, H);
    let frames = [identity, shifted];
    let Grid { w, h, .. } = output_area(W, H, &frames, OutputFrame::Reference, 100_000);
    assert_eq!((w, h), (W, H));
    let Grid { w: uw, h: uh, .. } = output_area(W, H, &frames, OutputFrame::Union, 100_000);
    assert!(uw > W && uh > H);
    let Grid { w: ow, h: oh, .. } = output_area(W, H, &frames, OutputFrame::Overlap, 100_000);
    assert!(ow < W && oh < H);
}
