//! Infrared photography tools (Filter › Infrared).
//!
//! * [`SwapChannels`]: route any source channel to each output channel. The red↔blue swap is
//!   the usual first step for colour infrared: it turns the warm sky of a converted camera blue.
//! * [`InfraredWhiteBalance`]: neutralizes the strong cast of infrared captures, which in-camera
//!   white balance often cannot reach, from the image average, its brightest areas (foliage, in
//!   most infrared scenes) or a chosen point.
//! * [`FalseColor`]: for a full-spectrum camera behind a blue-blocking filter, where blue holds
//!   almost only infrared and red and green hold visible light plus infrared. Infrared becomes
//!   red and is subtracted from the visible channels, which move down to green and blue, so
//!   foliage turns red: the look of colour infrared film.
//!
//! All three work in RGB; other colour models are returned unchanged (the commands refuse them).
//! Samples are read and written unclamped except where a subtraction would go negative.

use photocraft_geom::Rect;
use serde::{Deserialize, Serialize};

use crate::astro::colour_channels;
use crate::astro::stats::luminance;
use crate::image::Image;
use crate::{Ctx, FilterParams, Halo};

#[cfg(test)]
mod tests;

/// One of the colour channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Channel {
    Red,
    Green,
    Blue,
}

impl Channel {
    fn index(self) -> usize {
        match self {
            Channel::Red => 0,
            Channel::Green => 1,
            Channel::Blue => 2,
        }
    }
}

/// Swap Channels parameters: the source of each output channel.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SwapChannels {
    pub red: Channel,
    pub green: Channel,
    pub blue: Channel,
    /// 0–1: how far toward the swapped colours (0 leaves the image as it was).
    pub amount: f32,
    /// Keep each pixel's original luminance, so only the colours move.
    #[serde(default)]
    pub preserve_luminance: bool,
}

impl Default for SwapChannels {
    fn default() -> Self {
        SwapChannels { red: Channel::Blue, green: Channel::Green, blue: Channel::Red, amount: 1.0, preserve_luminance: false }
    }
}

/// Where Infrared White Balance measures the colour that should be neutral.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum WhiteBalanceMethod {
    /// The average of the brightest `percent` of the image (foliage in most infrared scenes).
    #[default]
    Brightest,
    /// The average of the whole image.
    Average,
    /// The average around one point.
    Point,
}

/// Infrared White Balance parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InfraredWhiteBalance {
    #[serde(default)]
    pub method: WhiteBalanceMethod,
    /// Brightest only, 0.1–50: the share of pixels (by luminance) that is measured.
    pub percent: f32,
    /// Point only, 0–1: the point's position across and down the canvas.
    pub x: f32,
    pub y: f32,
    /// Point only, in pixels: the half-size of the measured square.
    pub radius: u32,
    /// 0–1: how far toward neutral.
    pub amount: f32,
}

impl Default for InfraredWhiteBalance {
    fn default() -> Self {
        InfraredWhiteBalance { method: WhiteBalanceMethod::Brightest, percent: 5.0, x: 0.5, y: 0.5, radius: 5, amount: 1.0 }
    }
}

/// Infrared False Colour parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FalseColor {
    /// The channel that holds (mostly) infrared: blue behind a blue-blocking filter.
    pub infrared: Channel,
    /// 0–1.5: how much of the infrared channel is subtracted from the visible channels.
    pub ir_subtract: f32,
    /// 0–1: how far toward the false-colour result.
    pub amount: f32,
}

impl Default for FalseColor {
    fn default() -> Self {
        FalseColor { infrared: Channel::Blue, ir_subtract: 1.0, amount: 1.0 }
    }
}

/// How far outside an output tile an infrared filter reads; `None` for other filters.
pub(crate) fn halo(p: &FilterParams) -> Option<Halo> {
    Some(match p {
        FilterParams::SwapChannels(_) | FilterParams::InfraredFalseColor(_) => Halo::Radius(0),
        FilterParams::InfraredWhiteBalance(_) => Halo::Bounds,
        _ => return None,
    })
}

/// Whether `p` is an infrared filter.
pub(crate) fn is_infrared(p: &FilterParams) -> bool {
    halo(p).is_some()
}

/// The kernel of an infrared filter; `None` for other filters.
pub(crate) fn kernel(p: &FilterParams, src: &Image, out: Rect, ctx: &Ctx) -> Option<Vec<f32>> {
    Some(match p {
        FilterParams::SwapChannels(s) => map_rgb(src, out, ctx, |px| swap(px, s)),
        FilterParams::InfraredFalseColor(f) => map_rgb(src, out, ctx, |px| false_color(px, f)),
        FilterParams::InfraredWhiteBalance(w) => match gains(w, src, ctx) {
            Some(g) => apply_gains(src, out, ctx, g),
            None => src.crop(out),
        },
        _ => return None,
    })
}

/// White balance gains measured once from the shared read of the canvas.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Prepared([f32; 3]);

impl Prepared {
    /// The preparation of `p` from `src` (which covers the canvas); `None` for filters that need
    /// none, or when the image is not RGB.
    pub(crate) fn new(p: &FilterParams, src: &Image, ctx: &Ctx) -> Option<Prepared> {
        match p {
            FilterParams::InfraredWhiteBalance(w) => gains(w, src, ctx).map(Prepared),
            _ => None,
        }
    }

    /// One output tile.
    pub(crate) fn run(&self, src: &Image, out: Rect, ctx: &Ctx) -> Vec<f32> {
        apply_gains(src, out, ctx, self.0)
    }
}

/// `out` cropped from `src` with `f` applied to each pixel's RGB; unchanged unless RGB.
fn map_rgb(src: &Image, out: Rect, ctx: &Ctx, f: impl Fn(&mut [f32; 3])) -> Vec<f32> {
    let mut res = src.crop(out);
    if colour_channels(src, ctx) != Some(3) {
        return res;
    }
    for px in res.chunks_exact_mut(src.ch) {
        let mut rgb = [px[0], px[1], px[2]];
        f(&mut rgb);
        px[..3].copy_from_slice(&rgb);
    }
    res
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn swap(px: &mut [f32; 3], p: &SwapChannels) {
    let old = *px;
    let mut new = [old[p.red.index()], old[p.green.index()], old[p.blue.index()]];
    if p.preserve_luminance {
        let dy = luminance(&old, 3) - luminance(&new, 3);
        new.iter_mut().for_each(|v| *v += dy);
    }
    let t = p.amount.clamp(0.0, 1.0);
    for c in 0..3 {
        px[c] = lerp(old[c], new[c], t);
    }
}

fn false_color(px: &mut [f32; 3], p: &FalseColor) {
    let old = *px;
    let ir_c = p.infrared.index();
    let ir = old[ir_c];
    let k = p.ir_subtract.clamp(0.0, 1.5);
    // The two visible channels in order (red, green with the usual blue infrared channel).
    let mut vis = (0..3).filter(|&c| c != ir_c).map(|c| (old[c] - k * ir).max(0.0));
    let new = [ir, vis.next().unwrap_or(0.0), vis.next().unwrap_or(0.0)];
    let t = p.amount.clamp(0.0, 1.0);
    for c in 0..3 {
        px[c] = lerp(old[c], new[c], t);
    }
}

/// Pixels at or above this in any channel are treated as clipped and not measured.
const CLIPPED: f32 = 0.98;

/// Calls `f` with the RGB of every measurable pixel of `region`: covered, finite, not clipped.
fn each_rgb(src: &Image, region: Rect, alpha: bool, mut f: impl FnMut([f32; 3])) {
    let region = region.intersect(&src.rect);
    if region.is_empty() {
        return;
    }
    let n = src.ch;
    for y in region.y0..region.y1 {
        for px in src.row(Rect::new(region.x0, y, region.x1, y + 1)).chunks_exact(n) {
            if alpha && px[n - 1] <= 0.0 {
                continue;
            }
            let rgb = [px[0], px[1], px[2]];
            if rgb.iter().all(|v| v.is_finite() && *v < CLIPPED) {
                f(rgb);
            }
        }
    }
}

/// The per-channel gains that make the measured colour neutral at its own mean brightness.
fn gains(p: &InfraredWhiteBalance, src: &Image, ctx: &Ctx) -> Option<[f32; 3]> {
    if colour_channels(src, ctx) != Some(3) {
        return None;
    }
    let bounds = ctx.bounds;
    let region = match p.method {
        WhiteBalanceMethod::Point => {
            let cx = bounds.x0 + (p.x.clamp(0.0, 1.0) * bounds.width() as f32) as i32;
            let cy = bounds.y0 + (p.y.clamp(0.0, 1.0) * bounds.height() as f32) as i32;
            let r = p.radius.min(4096) as i32;
            Rect::new(cx - r, cy - r, cx + r + 1, cy + r + 1)
        }
        _ => bounds,
    };
    let floor = match p.method {
        WhiteBalanceMethod::Brightest => {
            let mut lum = Vec::new();
            each_rgb(src, region, ctx.alpha, |rgb| lum.push(luminance(&rgb, 3)));
            if lum.is_empty() {
                return None;
            }
            let share = p.percent.clamp(0.1, 50.0) / 100.0;
            let rank = ((lum.len() as f32 * (1.0 - share)) as usize).min(lum.len() - 1);
            *lum.select_nth_unstable_by(rank, f32::total_cmp).1
        }
        _ => f32::NEG_INFINITY,
    };
    let (mut sum, mut count) = ([0.0f64; 3], 0usize);
    each_rgb(src, region, ctx.alpha, |rgb| {
        if luminance(&rgb, 3) >= floor {
            (0..3).for_each(|c| sum[c] += f64::from(rgb[c]));
            count += 1;
        }
    });
    if count == 0 {
        return None;
    }
    let mean = sum.map(|s| (s / count as f64) as f32);
    let target = (mean[0] + mean[1] + mean[2]) / 3.0;
    let t = p.amount.clamp(0.0, 1.0);
    Some(mean.map(|m| if m > 1e-6 && target > 1e-6 { lerp(1.0, (target / m).clamp(0.05, 20.0), t) } else { 1.0 }))
}

fn apply_gains(src: &Image, out: Rect, ctx: &Ctx, g: [f32; 3]) -> Vec<f32> {
    map_rgb(src, out, ctx, |px| (0..3).for_each(|c| px[c] *= g[c]))
}
