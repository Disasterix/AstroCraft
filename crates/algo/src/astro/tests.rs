use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_geom::Rect;
use photocraft_raster::Surface;

use super::expr::{Chan, Program};
use super::*;
use crate::{FilterParams, apply, apply_tiled, output_area};

const R: Rect = Rect { x0: 0, y0: 0, x1: 96, y1: 64 };

fn rgb(s: SampleType) -> PixelFormat {
    PixelFormat::new(ColorMode::Rgb, s, true)
}

/// A surface whose pixel at `(x, y)` is `f(x, y)`.
fn image(fmt: PixelFormat, f: impl Fn(i32, i32) -> [f32; 4]) -> Surface {
    let mut surf = Surface::new(fmt);
    let mut v = Vec::new();
    for y in R.y0..R.y1 {
        for x in R.x0..R.x1 {
            v.extend_from_slice(&f(x, y));
        }
    }
    surf.write_region(R, &v);
    surf
}

fn run(s: &Surface, p: &FilterParams) -> Surface {
    let area = output_area(p, s.content_bounds(), R, None);
    apply(s, p, area, R, None)
}

/// A dim sky with a left-to-right gradient, a few stars and a bright "nebula" blob.
fn sky(x: i32, y: i32) -> [f32; 4] {
    let gradient = 0.05 + 0.15 * x as f32 / R.x1 as f32;
    let star = if (x * 7 + y * 13) % 97 == 0 { 0.6 } else { 0.0 };
    let (dx, dy) = ((x - 60) as f32, (y - 30) as f32);
    let nebula = 0.3 * (-(dx * dx + dy * dy) / 120.0).exp();
    let v = gradient + star + nebula;
    [v, v * 1.1, v * 0.9, 1.0]
}

/// Spread (max − min) of channel `c` over the left and right sky strips, away from the blob.
fn sky_spread(s: &Surface, c: usize) -> f32 {
    let mut vals = Vec::new();
    for y in [4, 60] {
        for x in (2..94).step_by(6) {
            vals.push(s.rgba(x, y)[c]);
        }
    }
    let (lo, hi) = vals.iter().fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
    hi - lo
}

#[test]
fn background_extraction_flattens_a_gradient_and_keeps_the_object() {
    let s = image(rgb(SampleType::F32), sky);
    for model in [BackgroundModel::Polynomial, BackgroundModel::Smooth] {
        let p = FilterParams::BackgroundExtraction(Background { model, grid_size: 12, ..Background::default() });
        let out = run(&s, &p);
        assert!(sky_spread(&out, 0) < sky_spread(&s, 0) * 0.3, "{model:?}: the gradient is mostly gone");
        let blob = out.rgba(60, 30)[0] - out.rgba(30, 30)[0];
        assert!(blob > 0.2, "{model:?}: the nebula is kept ({blob})");
    }
}

#[test]
fn background_extraction_neutralize_equalizes_the_channels_and_can_output_the_model() {
    let s = image(rgb(SampleType::F32), sky);
    let p = FilterParams::BackgroundExtraction(Background { neutralize: true, ..Background::default() });
    let px = run(&s, &p).rgba(4, 4);
    assert!((px[0] - px[1]).abs() < 0.02 && (px[1] - px[2]).abs() < 0.02, "neutral sky: {px:?}");
    let model = run(&s, &FilterParams::BackgroundExtraction(Background { output: BackgroundOutput::Background, ..Background::default() }));
    assert!(model.rgba(90, 10)[0] > model.rgba(5, 10)[0], "the model follows the gradient");
}

/// A gradient with a faint glow wider than a few cells, which the automatic rejection can't
/// tell from the sky: its peak brightness above the sky.
const GLOW: f32 = 0.06;
/// Twice the glow's variance, in square pixels: it fills most of the right half.
const GLOW_SPREAD: f32 = 600.0;

fn sky_with_glow(x: i32, y: i32) -> [f32; 4] {
    let gradient = 0.05 + 0.15 * x as f32 / R.x1 as f32;
    let (dx, dy) = ((x - 80) as f32, (y - 32) as f32);
    let v = gradient + GLOW * (-(dx * dx + dy * dy) / GLOW_SPREAD).exp();
    [v, v, v, 1.0]
}

/// How much of the glow is left: its centre above the far-left sky.
fn glow_kept(s: &Surface) -> f32 {
    s.rgba(80, 32)[0] - s.rgba(4, 32)[0]
}

/// [`glow_kept`] of the glow alone, with no gradient.
fn glow_truth() -> f32 {
    GLOW * (1.0 - (-(76.0f32 * 76.0) / GLOW_SPREAD).exp())
}

fn with_areas(sample_areas: SampleAreas, rects: &[[f32; 4]]) -> FilterParams {
    let mask = AreaMask::from_rects(rects, R.x1 as u32, R.y1 as u32);
    FilterParams::BackgroundExtraction(Background { sample_areas, area_mask: Some(mask), degree: 1.0, ..Background::default() })
}

#[test]
fn avoiding_or_keeping_to_areas_keeps_a_faint_glow_the_automatic_rejection_removes() {
    let s = image(rgb(SampleType::F32), sky_with_glow);
    let auto = run(&s, &FilterParams::BackgroundExtraction(Background { degree: 1.0, ..Background::default() }));
    // The glow's region avoided, or only the empty sky around it sampled.
    let avoid = run(&s, &with_areas(SampleAreas::Avoid, &[[0.45, 0.0, 0.55, 1.0]]));
    let only = run(&s, &with_areas(SampleAreas::Only, &[[0.0, 0.0, 0.35, 1.0]]));
    for (name, out) in [("avoid", &avoid), ("only", &only)] {
        assert!(glow_kept(out) > glow_kept(&auto) + 0.01, "{name}: more glow than automatic ({} vs {})", glow_kept(out), glow_kept(&auto));
        assert!(glow_kept(out) > 0.8 * glow_truth(), "{name}: most of the glow is kept ({} of {})", glow_kept(out), glow_truth());
        assert!(sky_spread(out, 0) < sky_spread(&s, 0) * 0.3, "{name}: the gradient is still removed");
    }
}

#[test]
fn the_samples_output_outlines_the_sampled_cells_and_none_in_an_avoided_area() {
    let s = image(rgb(SampleType::F32), sky_with_glow);
    let FilterParams::BackgroundExtraction(mut p) = with_areas(SampleAreas::Avoid, &[[0.45, 0.0, 0.55, 1.0]]) else { panic!("not background extraction") };
    p.output = BackgroundOutput::Samples;
    let out = run(&s, &FilterParams::BackgroundExtraction(p));
    let corner = out.rgba(0, 0);
    assert!(corner[1] > 0.99 && corner[0] < 0.01, "the first sky cell is outlined in green: {corner:?}");
    assert_eq!(out.rgba(66, 30), s.rgba(66, 30), "no cell inside the avoided area is outlined");
}

#[test]
fn a_stacks_empty_border_is_never_sampled() {
    // A stack's border where frames didn't overlap: exactly zero, 12 pixels wide on the left.
    let s = image(rgb(SampleType::F32), |x, y| if x < 12 { [0.0, 0.0, 0.0, 1.0] } else { sky_with_glow(x, y) });
    let p = Background { grid_size: 16, degree: 1.0, ..Background::default() };
    let cells = run(&s, &FilterParams::BackgroundExtraction(Background { output: BackgroundOutput::Samples, ..p.clone() }));
    assert_eq!(cells.rgba(0, 20), s.rgba(0, 20), "no cell in the border is outlined");
    let out = run(&s, &FilterParams::BackgroundExtraction(p));
    let sky: Vec<f32> = (14..44).step_by(6).map(|x| out.rgba(x, 4)[0]).collect();
    let spread = sky.iter().fold(f32::MIN, |a, b| a.max(*b)) - sky.iter().fold(f32::MAX, |a, b| a.min(*b));
    assert!(spread < 0.01, "the black border didn't pull the model down: {sky:?}");
}

#[test]
fn a_removed_cell_is_left_out_whole_and_can_be_brought_back() {
    let s = image(rgb(SampleType::F32), sky_with_glow);
    let (w, h) = (R.x1 as u32, R.y1 as u32);
    let cell = cell_rect(w, h, 16, 3.0, 3.0).unwrap_or_default();
    assert!(cell[0] <= 3.0 && cell[2] > 3.0 && cell[1] <= 3.0 && cell[3] > 3.0, "the cell holds the point: {cell:?}");
    assert_eq!(cell_rect(w, h, 16, -1.0, 3.0), None);
    let removed = AreaMask::paint(None, w, h, cell, true);
    assert!(removed.any());
    let samples = |mask: AreaMask| {
        let p = Background { grid_size: 16, output: BackgroundOutput::Samples, sample_areas: SampleAreas::Avoid, area_mask: Some(mask), ..Background::default() };
        run(&s, &FilterParams::BackgroundExtraction(p))
    };
    assert_eq!(samples(removed.clone()).rgba(0, 0), s.rgba(0, 0), "the removed cell is not outlined");
    let back = AreaMask::paint(Some(&removed), w, h, cell, false);
    assert!(!back.any(), "removing and restoring the same cell leaves nothing removed");
}

#[test]
fn an_empty_or_broken_mask_falls_back_to_automatic_sampling() {
    let s = image(rgb(SampleType::F32), sky_with_glow);
    let auto = run(&s, &FilterParams::BackgroundExtraction(Background { degree: 1.0, ..Background::default() }));
    let broken = AreaMask { w: 4, h: 4, runs: vec![3, 100] };
    let p = FilterParams::BackgroundExtraction(Background { sample_areas: SampleAreas::Only, area_mask: Some(broken), degree: 1.0, ..Background::default() });
    assert_eq!(run(&s, &p).rgba(70, 32), auto.rgba(70, 32));
    assert!(!AreaMask::from_rects(&[], 96, 64).any());
}

#[test]
fn remove_green_caps_green_and_leaves_red_and_blue() {
    let s = image(rgb(SampleType::U16), |x, y| [x as f32 / 96.0, 0.8, y as f32 / 64.0, 1.0]);
    for method in [CastMethod::Average, CastMethod::Maximum, CastMethod::Minimum, CastMethod::AdditiveMask, CastMethod::MaximumMask] {
        let out = run(&s, &FilterParams::RemoveColorCast(RemoveCast { method, ..RemoveCast::default() }));
        for (x, y) in [(5, 5), (50, 30), (90, 60)] {
            let (a, b) = (s.rgba(x, y), out.rgba(x, y));
            assert!(b[1] <= a[1] + 1e-4, "{method:?}: green never rises");
            assert!((a[0] - b[0]).abs() < 1e-4 && (a[2] - b[2]).abs() < 1e-4, "{method:?}: red and blue stay");
        }
    }
    let avg = run(&s, &FilterParams::RemoveColorCast(RemoveCast::default())).rgba(10, 10);
    assert!(avg[1] <= (avg[0] + avg[2]) / 2.0 + 1e-4, "average: green at most the mean of red and blue");
}

#[test]
fn remove_magenta_turns_a_magenta_star_toward_white() {
    let s = image(rgb(SampleType::U8), |_, _| [1.0, 0.4, 1.0, 1.0]);
    let out = run(&s, &FilterParams::RemoveColorCast(RemoveCast { color: CastColor::Magenta, ..RemoveCast::default() }));
    assert!(out.rgba(3, 3)[1] > 0.95, "{:?}", out.rgba(3, 3));
}

#[test]
fn synthetic_green_builds_green_from_ha_and_oiii() {
    // Left: Hα only; right: OIII only.
    let s = image(rgb(SampleType::U16), |x, _| if x < 48 { [0.8, 0.0, 0.0, 1.0] } else { [0.0, 0.6, 0.6, 1.0] });
    let hoo = run(&s, &FilterParams::SyntheticGreen(SyntheticGreen::default()));
    assert!(hoo.rgba(10, 10)[1] > 0.3, "Hα feeds green");
    assert!(hoo.rgba(80, 10)[1] < 0.6 && hoo.rgba(80, 10)[1] > 0.2, "green blends OIII with Hα");
    let sho = run(&s, &FilterParams::SyntheticGreen(SyntheticGreen { palette: Palette::ShoLike, ..SyntheticGreen::default() }));
    let gold = sho.rgba(10, 10);
    assert!(gold[0] > gold[1] && gold[1] > gold[2], "Hα regions turn gold to orange: {gold:?}");
    let blue = sho.rgba(80, 10);
    assert!(blue[2] > blue[1] && blue[1] >= blue[0], "OIII regions turn blue to teal: {blue:?}");
}

#[test]
fn geometric_green_needs_both_lines() {
    let s = image(rgb(SampleType::F32), |x, _| if x < 48 { [0.8, 0.0, 0.0, 1.0] } else { [0.5, 0.5, 0.5, 1.0] });
    let out = run(&s, &FilterParams::SyntheticGreen(SyntheticGreen { method: GreenMethod::Geometric, ..SyntheticGreen::default() }));
    assert!(out.rgba(10, 10)[1] < 1e-4, "no OIII, no green");
    assert!(out.rgba(80, 10)[1] > 0.4);
}

#[test]
fn ha_modulated_green_follows_ha_and_has_no_steps() {
    // Hα rises left to right, OIII top to bottom.
    let s = image(rgb(SampleType::F32), |x, y| {
        let (ha, o) = (x as f32 / 95.0, y as f32 / 63.0);
        [ha, o, o, 1.0]
    });
    let out = run(&s, &FilterParams::SyntheticGreen(SyntheticGreen { method: GreenMethod::HaModulated, ..SyntheticGreen::default() }));
    let (faint, bright) = (out.rgba(10, 40), out.rgba(90, 40));
    let oiii = s.rgba(10, 40)[2];
    assert!(faint[1] < oiii, "faint Hα darkens green: {faint:?}");
    assert!(bright[1] > oiii, "bright Hα lightens green: {bright:?}");
    assert!(out.rgba(5, 60)[0] > s.rgba(5, 60)[0], "faint red borrows from strong OIII");
    // Neighbouring pixels differ by little more than the input gradient: no threshold steps.
    let mut worst = 0.0f32;
    for y in 0..64 {
        for x in 1..96 {
            let (a, b) = (out.rgba(x - 1, y), out.rgba(x, y));
            (0..3).for_each(|c| worst = worst.max((a[c] - b[c]).abs()));
        }
    }
    for x in 0..96 {
        for y in 1..64 {
            let (a, b) = (out.rgba(x, y - 1), out.rgba(x, y));
            (0..3).for_each(|c| worst = worst.max((a[c] - b[c]).abs()));
        }
    }
    // Hard thresholds would jump by up to about 0.2 here.
    assert!(worst < 0.1, "largest neighbour step {worst}");
}

#[test]
fn auto_stretch_lifts_the_median_to_the_target() {
    let s = image(rgb(SampleType::F32), |x, y| {
        let v = 0.02 + 0.004 * ((x * 31 + y * 17) % 11) as f32;
        [v, v, v, 1.0]
    });
    let out = run(&s, &FilterParams::AstroStretch(Stretch::default()));
    let mut vals: Vec<f32> = (0..96).map(|x| out.rgba(x, 20)[0]).collect();
    vals.sort_by(f32::total_cmp);
    let median = vals[vals.len() / 2];
    assert!((median - 0.25).abs() < 0.08, "median lands near the target: {median}");
}

#[test]
fn arcsinh_brightens_faint_signal_and_keeps_colour_ratios() {
    let s = image(rgb(SampleType::F32), |_, _| [0.02, 0.01, 0.005, 1.0]);
    let p = FilterParams::AstroStretch(Stretch { method: StretchMethod::Arcsinh, ..Stretch::default() });
    let px = run(&s, &p).rgba(1, 1);
    assert!(px[0] > 0.1, "faint signal is lifted: {px:?}");
    assert!((px[0] / px[1] - 2.0).abs() < 0.05 && (px[1] / px[2] - 2.0).abs() < 0.05, "hue is kept: {px:?}");
}

#[test]
fn expressions_compute_per_channel_and_use_statistics() {
    let s = image(rgb(SampleType::F32), |x, _| [x as f32 / 96.0, 0.5, 0.25, 1.0]);
    let swap = FilterParams::PixelExpression(Expression { expression: "v".into(), red: Some("b".into()), green: None, blue: Some("r".into()) });
    let out = run(&s, &swap);
    assert_eq!(out.rgba(48, 3)[0], 0.25);
    assert_eq!(out.rgba(48, 3)[2], 0.5);
    let centred = FilterParams::PixelExpression(Expression { expression: "v - median(v) + 0.5".into(), ..Expression::default() });
    let out = run(&s, &centred);
    assert!((out.rgba(48, 3)[0] - 0.5).abs() < 0.02, "the median of red is subtracted: {:?}", out.rgba(48, 3));
    assert!((out.rgba(48, 3)[1] - 0.5).abs() < 1e-4);
}

#[test]
fn expression_language_parses_precedence_functions_and_reports_errors() {
    let eval = |src: &str| {
        let p = Program::compile(src, Chan::R).unwrap_or_else(|e| panic!("{src}: {e}"));
        let mut vars = [0.0f32; 10];
        vars[0] = 0.5;
        p.eval(&vars)
    };
    assert_eq!(eval("1 + 2 * 3"), 7.0);
    assert_eq!(eval("-2 ^ 2"), -4.0);
    assert_eq!(eval("2 ^ 3 ^ 2"), 512.0);
    assert_eq!(eval("r > 0.25 ? 1 : 2"), 1.0);
    assert_eq!(eval("max(1, 5, 3) + min(4, 2)"), 7.0);
    assert_eq!(eval("clamp(3, 0, 1) + iif(0, 5, 6)"), 7.0);
    assert!((eval("mtf(0.25, 0.25)") - 0.5).abs() < 1e-6, "mtf maps m to one half");
    assert_eq!(eval("1 / 0"), 0.0, "non-finite results are 0");
    for bad in ["", "1 +", "foo", "sqrt(1, 2)", "median(x)", "(1", "1 2", "max()", "r $ g", "mean"] {
        assert!(Program::compile(bad, Chan::R).is_err(), "`{bad}` is rejected");
    }
    let deep = "(".repeat(200) + "1" + &")".repeat(200);
    assert!(Program::compile(&deep, Chan::R).is_err(), "deep nesting is refused, not a stack overflow");
    assert!(Program::compile(&"1+".repeat(3000), Chan::R).is_err(), "over-long input is refused");
}

/// A small deterministic noise value in about ±1 for pixel `(x, y)`.
fn noise(x: i32, y: i32) -> f32 {
    let h = (x as u32).wrapping_mul(374_761_393) ^ (y as u32).wrapping_mul(668_265_263);
    let h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0xffff) as f32 / 32_768.0 - 1.0
}

/// A Gaussian star of `peak` and `fwhm` centred at `(cx, cy)`, sampled at `(x, y)`.
fn star(x: i32, y: i32, cx: i32, cy: i32, peak: f32, fwhm: f32) -> f32 {
    let s = fwhm / 2.354_82;
    let r2 = ((x - cx).pow(2) + (y - cy).pow(2)) as f32;
    peak * (-r2 / (2.0 * s * s)).exp()
}

/// A starfield: background 0.05, stars of FWHM 3 on a grid, faint noise.
fn starfield(x: i32, y: i32) -> [f32; 4] {
    let mut v = 0.05 + 0.002 * noise(x, y);
    for cy in (8..64).step_by(16) {
        for cx in (8..96).step_by(16) {
            v += star(x, y, cx, cy, 0.4, 3.0);
        }
    }
    [v, v, v, 1.0]
}

/// Standard deviation of channel `c` over a rectangle.
fn spread_in(s: &Surface, c: usize, r: Rect) -> f32 {
    let vals: Vec<f32> = (r.y0..r.y1).flat_map(|y| (r.x0..r.x1).map(move |x| (x, y))).map(|(x, y)| s.rgba(x, y)[c]).collect();
    let mean = vals.iter().sum::<f32>() / vals.len() as f32;
    (vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32).sqrt()
}

#[test]
fn noise_reduction_quiets_the_background_and_keeps_stars() {
    let s = image(rgb(SampleType::F32), |x, y| {
        let [v, ..] = starfield(x, y);
        let n = 0.02 * noise(x, y);
        [v + n, v + 0.02 * noise(y + 300, x), v - n, 1.0]
    });
    let out = run(&s, &FilterParams::AstroNoiseReduction(NoiseReduction::default()));
    let sky = Rect::new(13, 13, 19, 19); // between stars
    for c in 0..3 {
        assert!(spread_in(&out, c, sky) < spread_in(&s, c, sky) * 0.5, "channel {c}: noise roughly halved or better");
    }
    let (before, after) = (s.rgba(40, 24)[1] - 0.05, out.rgba(40, 24)[1] - 0.05);
    assert!(after > before * 0.7, "a star keeps most of its peak: {before} → {after}");
    let off = run(&s, &FilterParams::AstroNoiseReduction(NoiseReduction { amount: 0.0, color_amount: 0.0, ..NoiseReduction::default() }));
    assert!((off.rgba(15, 15)[0] - s.rgba(15, 15)[0]).abs() < 1e-4, "amount 0 changes nothing");
}

#[test]
fn deconvolution_measures_the_stars_and_tightens_them() {
    let s = image(rgb(SampleType::F32), starfield);
    let lum = plane::Plane::luminance(&crate::image::Image::read(&s, R), 3);
    let fwhm = deconv::measure_fwhm(&lum).unwrap_or(0.0);
    assert!((2.0..4.5).contains(&fwhm), "measured FWHM near 3: {fwhm}");
    let out = run(&s, &FilterParams::AstroDeconvolution(Deconvolution::default()));
    let (peak0, peak1) = (s.rgba(40, 24)[0], out.rgba(40, 24)[0]);
    assert!(peak1 > peak0 * 1.2, "the star peak rises: {peak0} → {peak1}");
    let (wing0, wing1) = (s.rgba(43, 24)[0], out.rgba(43, 24)[0]);
    assert!(wing1 < wing0, "its wings narrow: {wing0} → {wing1}");
    assert!((out.rgba(15, 15)[0] - s.rgba(15, 15)[0]).abs() < 0.005, "the protected background stays");
    assert!(out.read_region(R).iter().all(|v| v.is_finite()));
}

#[test]
fn deconvolution_falls_back_to_the_manual_psf_without_stars() {
    let s = image(rgb(SampleType::F32), |x, _| [0.2 + 0.3 * x as f32 / 96.0, 0.3, 0.4, 1.0]);
    let p = Deconvolution { protect_background: false, ..Deconvolution::default() };
    let out = run(&s, &FilterParams::AstroDeconvolution(p));
    // A smooth ramp has nothing to sharpen: it stays (nearly) as it was, with no blow-up.
    assert!((out.rgba(50, 30)[0] - s.rgba(50, 30)[0]).abs() < 0.01);
}

#[test]
fn astro_filters_are_tile_independent_and_respect_an_empty_selection() {
    let s = image(rgb(SampleType::U16), sky);
    let none = Surface::new(PixelFormat::GRAY8);
    for p in [
        FilterParams::RemoveColorCast(RemoveCast::default()),
        FilterParams::SyntheticGreen(SyntheticGreen { palette: Palette::ShoLike, ..SyntheticGreen::default() }),
        FilterParams::PixelExpression(Expression { expression: "mtf(0.2, v) * (1 - mad(l))".into(), ..Expression::default() }),
        FilterParams::BackgroundExtraction(Background { model: BackgroundModel::Smooth, ..Background::default() }),
        FilterParams::AstroStretch(Stretch { linked: false, ..Stretch::default() }),
        FilterParams::AstroDeconvolution(Deconvolution { protect_background: false, ..Deconvolution::default() }),
        FilterParams::AstroNoiseReduction(NoiseReduction::default()),
    ] {
        let area = output_area(&p, s.content_bounds(), R, None);
        let a = apply_tiled(&s, &p, area, R, None, 256, None);
        let b = apply_tiled(&s, &p, area, R, None, 13, None);
        assert_eq!(a.read_region(R), b.read_region(R), "{} differs between tile sizes", p.label());
        assert!(a != s, "{} did nothing", p.label());
        let masked = apply(&s, &p, area, R, Some(&none));
        assert_eq!(masked.read_region(area), s.read_region(area), "{} ignored an empty selection", p.label());
    }
}

#[test]
fn unsupported_colour_models_are_left_alone() {
    let fmt = PixelFormat::new(ColorMode::Cmyk, SampleType::U8, true);
    let mut s = Surface::new(fmt);
    s.fill_rect(R, &[0.2, 0.4, 0.6, 0.1, 1.0]);
    for p in [FilterParams::RemoveColorCast(RemoveCast::default()), FilterParams::AstroStretch(Stretch::default())] {
        assert_eq!(run(&s, &p).read_region(R), s.read_region(R), "{}", p.label());
    }
}

#[test]
fn params_round_trip_through_json() {
    for p in [
        FilterParams::RemoveColorCast(RemoveCast { color: CastColor::Magenta, method: CastMethod::MaximumMask, amount: 0.5, preserve_lightness: true }),
        FilterParams::PixelExpression(Expression { expression: "v".into(), red: Some("r*2".into()), green: None, blue: None }),
        FilterParams::BackgroundExtraction(Background::default()),
        FilterParams::AstroStretch(Stretch::default()),
        FilterParams::SyntheticGreen(SyntheticGreen::default()),
        FilterParams::AstroDeconvolution(Deconvolution { psf: PsfSource::Manual, ..Deconvolution::default() }),
        FilterParams::AstroNoiseReduction(NoiseReduction::default()),
    ] {
        let json = serde_json::to_value(&p).unwrap_or_default();
        let back: FilterParams = serde_json::from_value(json.clone()).unwrap_or_else(|e| panic!("{json}: {e}"));
        assert_eq!(back, p);
    }
}
