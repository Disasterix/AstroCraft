//! Stretch: brings linear (just-stacked) astro data, which looks almost black, to a visible
//! tonal range.
//!
//! * **Auto**: per channel, the black point is set `shadowsClipping` robust sigmas below the
//!   median (clipped to 0), and the midtones balance is chosen so that the median lands on
//!   `targetBackground`. Linked, the channels share one black point and balance (the averages),
//!   which keeps the colour balance. Unlinked, each channel is stretched on its own, which also
//!   neutralizes the background colour.
//! * **Midtones**: the same transfer with a set black point, white point and midtones balance.
//! * **Arcsinh**: `asinh(k·x) / asinh(k)` on the pixel's intensity (the mean of its channels
//!   above the black point), with every channel scaled by the same factor, so stars keep their
//!   colour instead of washing out to white.

use photocraft_geom::Rect;
use serde::{Deserialize, Serialize};

use super::colour_channels;
use super::expr::mtf;
use super::stats::{self, Source};
use crate::Ctx;
use crate::image::Image;

/// Robust sigma from a raw median absolute deviation.
const MAD_SIGMA: f32 = 1.4826;

/// The stretch method.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum StretchMethod {
    #[default]
    Auto,
    Midtones,
    Arcsinh,
}

/// Stretch parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Stretch {
    #[serde(default)]
    pub method: StretchMethod,
    /// Auto: where the median lands (0.01–0.5).
    pub target_background: f32,
    /// Auto: the black point in robust sigmas from the median (−10–0).
    pub shadows_clipping: f32,
    /// Auto: one transfer for all channels.
    pub linked: bool,
    /// Midtones and Arcsinh: input black point (0–1).
    pub black_point: f32,
    /// Midtones: input white point (0–1).
    pub white_point: f32,
    /// Midtones: the balance (0–1; 0.5 is linear, lower brightens).
    pub midtones: f32,
    /// Arcsinh: stretch factor (1–10000).
    pub stretch: f32,
}

impl Default for Stretch {
    fn default() -> Self {
        Stretch {
            method: StretchMethod::Auto,
            target_background: 0.25,
            shadows_clipping: -2.8,
            linked: true,
            black_point: 0.0,
            white_point: 1.0,
            midtones: 0.5,
            stretch: 100.0,
        }
    }
}

impl Stretch {
    /// Whether the stretch reads statistics of the whole canvas.
    pub fn uses_stats(&self) -> bool {
        self.method == StretchMethod::Auto
    }
}

/// One channel's transfer: input black and white points and the midtones balance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Transfer {
    black: f32,
    white: f32,
    midtones: f32,
}

impl Transfer {
    #[inline]
    fn apply(&self, v: f32) -> f32 {
        let span = (self.white - self.black).max(1e-6);
        mtf(self.midtones, ((v - self.black) / span).clamp(0.0, 1.0))
    }
}

/// A stretch prepared for an image.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Plan {
    Transfer(Vec<Transfer>),
    Arcsinh { black: f32, k: f32 },
}

/// The automatic transfer for a channel with these statistics.
fn auto_transfer(s: &stats::Stats, p: &Stretch) -> Transfer {
    let black = (s.median + p.shadows_clipping.min(0.0) * MAD_SIGMA * s.mad).clamp(0.0, 1.0);
    let x0 = ((s.median - black) / (1.0 - black).max(1e-6)).clamp(0.0, 1.0);
    // The balance m with mtf(m, x0) = t is mtf(t, x0): solving the transfer for m gives the
    // transfer itself with the roles swapped.
    let target = p.target_background.clamp(0.001, 0.999);
    let midtones = if x0 > 0.0 { mtf(target, x0).clamp(1e-5, 1.0 - 1e-5) } else { 0.5 };
    Transfer { black, white: 1.0, midtones }
}

impl Plan {
    /// The plan for `src`; `None` for unsupported colour models.
    pub(crate) fn new(p: &Stretch, src: &Image, ctx: &Ctx) -> Option<Plan> {
        let cc = colour_channels(src, ctx)?;
        Some(match p.method {
            StretchMethod::Midtones => {
                let black = p.black_point.clamp(0.0, 1.0);
                let white = p.white_point.clamp(0.0, 1.0).max(black + 1e-4);
                Plan::Transfer(vec![Transfer { black, white, midtones: p.midtones.clamp(1e-5, 1.0 - 1e-5) }; cc])
            }
            StretchMethod::Arcsinh => Plan::Arcsinh { black: p.black_point.clamp(0.0, 0.999), k: p.stretch.clamp(1.0, 10_000.0) },
            StretchMethod::Auto => {
                let region = ctx.bounds.intersect(&src.rect);
                let per: Vec<Transfer> = (0..cc).map(|c| auto_transfer(&stats::of(src, region, ctx.alpha, cc, Source::Channel(c)), p)).collect();
                if p.linked && cc > 1 {
                    let n = cc as f32;
                    let black = per.iter().map(|t| t.black).sum::<f32>() / n;
                    let midtones = per.iter().map(|t| t.midtones).sum::<f32>() / n;
                    Plan::Transfer(vec![Transfer { black, white: 1.0, midtones }; cc])
                } else {
                    Plan::Transfer(per)
                }
            }
        })
    }

    /// The stretched pixels of `out`.
    pub(crate) fn run(&self, src: &Image, out: Rect, ctx: &Ctx) -> Vec<f32> {
        let mut res = src.crop(out);
        let Some(cc) = colour_channels(src, ctx) else { return res };
        for px in res.chunks_exact_mut(src.ch) {
            match self {
                Plan::Transfer(t) => px.iter_mut().zip(t).for_each(|(v, t)| *v = t.apply(*v)),
                Plan::Arcsinh { black, k } => arcsinh(&mut px[..cc], *black, *k),
            }
        }
        res
    }
}

/// Colour-preserving arcsinh stretch of one pixel's colour channels.
fn arcsinh(px: &mut [f32], black: f32, k: f32) {
    let span = 1.0 - black;
    px.iter_mut().for_each(|v| *v = ((*v - black) / span).max(0.0));
    let intensity = px.iter().sum::<f32>() / px.len().max(1) as f32;
    if intensity <= 1e-9 {
        px.fill(0.0);
        return;
    }
    let f = (k * intensity).asinh() / (k.asinh() * intensity);
    px.iter_mut().for_each(|v| *v *= f);
    // A saturated colour can push one channel past white: scale it back, keeping the hue.
    let most = px.iter().copied().fold(0.0f32, f32::max);
    if most > 1.0 {
        px.iter_mut().for_each(|v| *v /= most);
    }
}

/// The kernel without shared preparation: plans for this call.
pub(crate) fn kernel(src: &Image, out: Rect, ctx: &Ctx, p: &Stretch) -> Vec<f32> {
    match Plan::new(p, src, ctx) {
        Some(plan) => plan.run(src, out, ctx),
        None => src.crop(out),
    }
}
