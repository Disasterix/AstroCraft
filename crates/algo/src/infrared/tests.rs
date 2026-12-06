use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_geom::Rect;
use photocraft_raster::Surface;

use super::*;
use crate::{FilterParams, apply, apply_tiled, output_area};

const R: Rect = Rect { x0: 0, y0: 0, x1: 96, y1: 64 };

fn image(f: impl Fn(i32, i32) -> [f32; 4]) -> Surface {
    let mut surf = Surface::new(PixelFormat::new(ColorMode::Rgb, SampleType::F32, true));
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

/// An infrared-looking scene: warm "sky" on top, bright reddish "foliage" below.
fn scene(_: i32, y: i32) -> [f32; 4] {
    if y < 24 { [0.45, 0.30, 0.20, 1.0] } else { [0.85, 0.55, 0.40, 1.0] }
}

#[test]
fn swap_turns_a_warm_sky_blue_and_amount_zero_changes_nothing() {
    let s = image(scene);
    let out = run(&s, &FilterParams::SwapChannels(SwapChannels::default()));
    let sky = out.rgba(10, 5);
    assert!(sky[2] > sky[0], "red↔blue: the sky turns blue {sky:?}");
    let none = run(&s, &FilterParams::SwapChannels(SwapChannels { amount: 0.0, ..SwapChannels::default() }));
    assert_eq!(none.rgba(10, 5), s.rgba(10, 5));
}

#[test]
fn swap_can_keep_luminance() {
    let s = image(scene);
    let lum = |p: [f32; 4]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    let p = SwapChannels { red: Channel::Green, green: Channel::Red, preserve_luminance: true, ..SwapChannels::default() };
    let out = run(&s, &FilterParams::SwapChannels(p));
    let (a, b) = (s.rgba(10, 40), out.rgba(10, 40));
    assert!((lum(a) - lum(b)).abs() < 1e-4, "luminance kept: {a:?} → {b:?}");
    assert!((a[1] - b[1]).abs() > 0.05, "colours still moved");
}

#[test]
fn white_balance_neutralizes_what_it_measures() {
    let s = image(scene);
    let spread = |p: [f32; 4]| p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
    // Brightest: the foliage turns neutral.
    let out = run(&s, &FilterParams::InfraredWhiteBalance(InfraredWhiteBalance::default()));
    assert!(spread(out.rgba(10, 40)) < 0.01, "foliage neutral: {:?}", out.rgba(10, 40));
    // Point on the sky: the sky turns neutral instead.
    let p = InfraredWhiteBalance { method: WhiteBalanceMethod::Point, x: 0.5, y: 0.1, ..InfraredWhiteBalance::default() };
    let out = run(&s, &FilterParams::InfraredWhiteBalance(p));
    assert!(spread(out.rgba(80, 5)) < 0.01, "sky neutral: {:?}", out.rgba(80, 5));
    assert!(spread(out.rgba(10, 40)) > 0.05, "foliage keeps some colour");
    // Average: the whole-image mean turns neutral, so the cast shrinks on both.
    let p = InfraredWhiteBalance { method: WhiteBalanceMethod::Average, ..InfraredWhiteBalance::default() };
    let out = run(&s, &FilterParams::InfraredWhiteBalance(p));
    assert!(spread(out.rgba(10, 40)) < spread(s.rgba(10, 40)) && spread(out.rgba(10, 5)) < spread(s.rgba(10, 5)));
}

#[test]
fn white_balance_tiles_agree_with_a_whole_image_run() {
    let s = image(|x, y| [0.3 + 0.5 * x as f32 / 96.0, 0.2 + 0.3 * y as f32 / 64.0, 0.15, 1.0]);
    let p = FilterParams::InfraredWhiteBalance(InfraredWhiteBalance::default());
    let area = output_area(&p, s.content_bounds(), R, None);
    let whole = apply(&s, &p, area, R, None);
    let tiled = apply_tiled(&s, &p, area, R, None, 16, None);
    for (x, y) in [(3, 3), (50, 20), (90, 60)] {
        let (a, b) = (whole.rgba(x, y), tiled.rgba(x, y));
        assert!((0..3).all(|c| (a[c] - b[c]).abs() < 1e-4), "({x},{y}) {a:?} vs {b:?}");
    }
}

#[test]
fn false_colour_turns_foliage_red_and_keeps_visible_colour_below() {
    // Foliage: strong infrared everywhere (blue = infrared only), little visible light.
    // Sky: little infrared, more visible red and green.
    let s = image(|_, y| if y < 24 { [0.5, 0.6, 0.1, 1.0] } else { [0.8, 0.75, 0.7, 1.0] });
    let out = run(&s, &FilterParams::InfraredFalseColor(FalseColor::default()));
    let foliage = out.rgba(10, 40);
    assert!(foliage[0] > foliage[1] + 0.3 && foliage[0] > foliage[2] + 0.3, "foliage red: {foliage:?}");
    let sky = out.rgba(10, 5);
    assert!(sky[1] > sky[0] && sky[2] > sky[0], "low-infrared areas turn green-blue: {sky:?}");
    assert!(sky.iter().all(|v| *v >= 0.0));
}

#[test]
fn json_names_round_trip() {
    let p = FilterParams::SwapChannels(SwapChannels::default());
    let json = serde_json::to_value(&p).unwrap_or_default();
    assert_eq!(json["filter"], "swapChannels");
    let back: FilterParams = serde_json::from_value(json.clone()).unwrap_or_else(|e| panic!("{json}: {e}"));
    assert_eq!(back, p);
}
