//! Synthetic Green: builds a green channel for a two-line narrowband image. In an HOO image red
//! holds hydrogen-alpha and green and blue both hold oxygen III, so green carries no information
//! of its own. This filter rebuilds green as a blend of the two lines.
//!
//! * **HOO**: red = Hα, green = the blend, blue = OIII. The result has more tonal separation
//!   than a plain HOO.
//! * **SHO-like**: the same channels, followed by a cap on green toward the average of red and
//!   blue (the cast removal of [`super::cast`]). Hα-dominated regions turn gold to orange,
//!   OIII-dominated ones blue to teal, and mixed regions stay near neutral: the look of a
//!   three-line palette from two lines. There is no sulphur data, so it is an approximation.
//!
//! The Hα-modulated method also rewrites red and blue slightly in faint areas, and expects
//! stretched (non-linear) data, since its pivot and floors are display levels.

use photocraft_color::ColorMode;
use photocraft_geom::Rect;
use serde::{Deserialize, Serialize};

use super::cast::{CastMethod, limit_green};
use crate::Ctx;
use crate::image::Image;

/// Where the oxygen III signal is in the source image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum OiiiSource {
    /// The average of green and blue (an HOO image: lowest noise).
    #[default]
    Average,
    Green,
    Blue,
}

/// How Hα and OIII are blended into green.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum GreenMethod {
    /// `w·Hα + (1−w)·OIII`.
    #[default]
    Linear,
    /// `Hα^w · OIII^(1−w)`: green only where both lines are present.
    Geometric,
    /// A linear blend whose weight leans, per pixel, toward the stronger line, so each region's
    /// green follows the line that dominates it.
    Adaptive,
    /// For stretched data: Hα shapes the OIII, much like a soft-light blend. Below `pivot` green
    /// is OIII darkened in proportion to how faint Hα is; above it, OIII is screened with the Hα
    /// excess, so bright Hα with OIII turns warm-white. Faint red and blue also borrow a little of
    /// the other line (`cross_mix`), fading out smoothly by `red_floor` and `blue_floor`.
    HaModulated,
}

/// The output palette.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum Palette {
    #[default]
    Hoo,
    ShoLike,
}

/// Synthetic Green parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SyntheticGreen {
    #[serde(default)]
    pub oiii: OiiiSource,
    #[serde(default)]
    pub method: GreenMethod,
    /// 0–1: the weight of Hα in the blend (OIII gets the rest).
    pub ha_weight: f32,
    #[serde(default)]
    pub palette: Palette,
    /// 0–1, SHO-like only: how far green is pulled down toward neutral (more is more orange).
    pub remove_green: f32,
    /// Hα-modulated only, 0–1: the Hα level at which green is plain OIII; fainter Hα darkens
    /// green, brighter Hα lightens it.
    #[serde(default = "default_pivot")]
    pub pivot: f32,
    /// Hα-modulated only, 0–1: how much faint red and blue borrow from the other line.
    #[serde(default = "default_cross_mix")]
    pub cross_mix: f32,
    /// Hα-modulated only, 0–1: the Hα level from which red is pure Hα.
    #[serde(default = "default_red_floor")]
    pub red_floor: f32,
    /// Hα-modulated only, 0–1: the OIII level from which blue is pure OIII.
    #[serde(default = "default_blue_floor")]
    pub blue_floor: f32,
}

fn default_pivot() -> f32 {
    0.5
}

fn default_cross_mix() -> f32 {
    1.0
}

fn default_red_floor() -> f32 {
    0.15
}

fn default_blue_floor() -> f32 {
    0.1
}

impl Default for SyntheticGreen {
    fn default() -> Self {
        SyntheticGreen {
            oiii: OiiiSource::Average,
            method: GreenMethod::Linear,
            ha_weight: 0.5,
            palette: Palette::Hoo,
            remove_green: 0.7,
            pivot: default_pivot(),
            cross_mix: default_cross_mix(),
            red_floor: default_red_floor(),
            blue_floor: default_blue_floor(),
        }
    }
}

/// Smooth 0→1 ramp over `[0, edge]` (a step at 0 when `edge` is 0).
fn ramp(x: f32, edge: f32) -> f32 {
    if edge <= 0.0 {
        return if x > 0.0 { 1.0 } else { 0.0 };
    }
    let t = (x / edge).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Green modulated by Hα around `pivot`: continuous at the pivot, where it equals OIII.
fn modulated(ha: f32, o: f32, pivot: f32) -> f32 {
    let (ha, o, p) = (ha.clamp(0.0, 1.0), o.clamp(0.0, 1.0), pivot.clamp(0.0, 1.0));
    if ha > p { 1.0 - (1.0 - o) * (1.0 - (ha - p)) } else { o * (ha + 1.0 - p) }
}

/// Hα-modulated red, green and blue for one pixel.
fn ha_modulated(ha: f32, o: f32, p: &SyntheticGreen) -> [f32; 3] {
    let c = p.cross_mix.clamp(0.0, 1.0);
    // Faint areas: red takes a fifth of OIII, blue a share of Hα (and dims slightly), scaled by
    // the cross mix; the ramp hands over to the pure line by the floor, with no step.
    let red_faint = ha * (1.0 - 0.2 * c) + o * 0.2 * c;
    let blue_faint = o * (1.0 - 0.8 * c) + ha * 0.3 * c;
    let tr = ramp(ha, p.red_floor.clamp(0.0, 1.0));
    let tb = ramp(o, p.blue_floor.clamp(0.0, 1.0));
    [red_faint + (ha - red_faint) * tr, modulated(ha, o, p.pivot), blue_faint + (o - blue_faint) * tb]
}

/// The blended green for one pixel's Hα and OIII.
pub(crate) fn blend(ha: f32, oiii: f32, method: GreenMethod, w: f32) -> f32 {
    let (ha, o, w) = (ha.max(0.0), oiii.max(0.0), w.clamp(0.0, 1.0));
    match method {
        GreenMethod::Linear => w * ha + (1.0 - w) * o,
        GreenMethod::Geometric => {
            if (w > 0.0 && ha <= 0.0) || (w < 1.0 && o <= 0.0) {
                0.0
            } else {
                ha.powf(w) * o.powf(1.0 - w)
            }
        }
        GreenMethod::Adaptive => {
            let (a, b) = (w * ha, (1.0 - w) * o);
            if a + b <= 1e-12 {
                0.0
            } else {
                let t = a / (a + b);
                t * ha + (1.0 - t) * o
            }
        }
        GreenMethod::HaModulated => modulated(ha, o, 0.5),
    }
}

/// One RGB pixel mapped to the palette.
pub(crate) fn map(px: &mut [f32], p: &SyntheticGreen) {
    let ha = px[0];
    let oiii = match p.oiii {
        OiiiSource::Average => (px[1] + px[2]) * 0.5,
        OiiiSource::Green => px[1],
        OiiiSource::Blue => px[2],
    };
    let [red, mut green, blue] =
        if p.method == GreenMethod::HaModulated { ha_modulated(ha.max(0.0), oiii.max(0.0), p) } else { [ha, blend(ha, oiii, p.method, p.ha_weight), oiii] };
    if p.palette == Palette::ShoLike {
        green = limit_green(red, green, blue, CastMethod::Average, p.remove_green);
    }
    px[0] = red;
    px[1] = green;
    px[2] = blue;
}

/// The kernel: RGB only (other colour models are returned unchanged; the command refuses them).
pub(crate) fn run(src: &Image, out: Rect, ctx: &Ctx, p: &SyntheticGreen) -> Vec<f32> {
    let mut res = src.crop(out);
    let cc = if ctx.alpha { src.ch.saturating_sub(1) } else { src.ch };
    if ctx.mode != ColorMode::Rgb || cc < 3 {
        return res;
    }
    for px in res.chunks_exact_mut(src.ch) {
        map(px, p);
    }
    res
}
