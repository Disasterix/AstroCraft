//! Remove Green Cast: lowers green where it exceeds what red and blue support. Deep-sky images
//! rarely contain real green, so a green excess is noise or a colour cast; the same limit on the
//! inverted image removes a magenta cast (common on stars in narrowband palettes).
//!
//! The neutral methods cap green at a neutral level built from red and blue (their average,
//! maximum or minimum). The mask methods instead scale green down where red and blue are weak,
//! by how weak they are (their sum or maximum, as a 0–1 mask).

use photocraft_color::ColorMode;
use photocraft_geom::Rect;
use serde::{Deserialize, Serialize};

use super::stats::luminance;
use crate::Ctx;
use crate::image::Image;

/// The cast to remove.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum CastColor {
    #[default]
    Green,
    /// Red and blue together above green: removed by limiting green on the inverted image.
    Magenta,
}

/// How the green limit is found.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum CastMethod {
    /// Green is capped at the average of red and blue.
    #[default]
    Average,
    /// Green is capped at the larger of red and blue (the gentlest cap).
    Maximum,
    /// Green is capped at the smaller of red and blue (the strongest cap).
    Minimum,
    /// Green is scaled down where red + blue is low.
    AdditiveMask,
    /// Green is scaled down where the larger of red and blue is low.
    MaximumMask,
}

/// Remove Green Cast parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RemoveCast {
    #[serde(default)]
    pub color: CastColor,
    #[serde(default)]
    pub method: CastMethod,
    /// 0–1: how much of the reduction is applied.
    pub amount: f32,
    /// Scale the result back to the pixel's original luminance.
    #[serde(default)]
    pub preserve_lightness: bool,
}

impl Default for RemoveCast {
    fn default() -> Self {
        RemoveCast { color: CastColor::Green, method: CastMethod::Average, amount: 1.0, preserve_lightness: false }
    }
}

#[inline]
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// The reduced green for one pixel.
#[inline]
pub(crate) fn limit_green(r: f32, g: f32, b: f32, method: CastMethod, amount: f32) -> f32 {
    let a = amount.clamp(0.0, 1.0);
    match method {
        CastMethod::Average => mix(g, g.min((r + b) * 0.5), a),
        CastMethod::Maximum => mix(g, g.min(r.max(b)), a),
        CastMethod::Minimum => mix(g, g.min(r.min(b)), a),
        CastMethod::AdditiveMask => g * (1.0 - a * (1.0 - (r + b).clamp(0.0, 1.0))),
        CastMethod::MaximumMask => g * (1.0 - a * (1.0 - r.max(b).clamp(0.0, 1.0))),
    }
}

/// One RGB pixel with the cast removed.
pub(crate) fn remove(px: &mut [f32], p: &RemoveCast) {
    let (r, g, b) = (px[0], px[1], px[2]);
    let before = luminance(px, 3);
    match p.color {
        CastColor::Green => px[1] = limit_green(r, g, b, p.method, p.amount),
        CastColor::Magenta => px[1] = 1.0 - limit_green(1.0 - r, 1.0 - g, 1.0 - b, p.method, p.amount),
    }
    // Magenta: limiting green on the negative raises it toward red and blue, so a magenta star
    // turns white. Red and blue are unchanged either way; only green moves.
    if p.preserve_lightness {
        let after = luminance(px, 3);
        if after > 1e-6 && before.is_finite() {
            let k = before / after;
            px.iter_mut().take(3).for_each(|v| *v *= k);
        }
    }
}

/// The kernel: RGB only (other colour models are returned unchanged; the command refuses them).
pub(crate) fn run(src: &Image, out: Rect, ctx: &Ctx, p: &RemoveCast) -> Vec<f32> {
    let mut res = src.crop(out);
    let cc = if ctx.alpha { src.ch.saturating_sub(1) } else { src.ch };
    if ctx.mode != ColorMode::Rgb || cc < 3 {
        return res;
    }
    for px in res.chunks_exact_mut(src.ch) {
        remove(px, p);
    }
    res
}
