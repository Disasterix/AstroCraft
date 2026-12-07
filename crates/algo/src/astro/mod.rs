//! Astrophotography tools (Filter › Astro): green cast removal, a synthetic green channel for
//! two-line narrowband images, per-pixel expressions, background gradient removal and stretching
//! of linear data.
//!
//! All of them work in RGB; Pixel Expression, Remove Background Gradient and Stretch also work in
//! Grayscale. Other colour models are returned unchanged (the commands refuse them). Samples are
//! read and written unclamped, so 32-bit documents keep values above 1.
//!
//! The filters that adapt to the whole image (Remove Background Gradient, Stretch's Auto method,
//! expressions with statistics) read the whole canvas ([`crate::Halo::Bounds`]). The tiled runner
//! prepares their model once from that read ([`Prepared`]), so every tile uses the same one.

use photocraft_color::ColorMode;
use photocraft_geom::Rect;

use crate::image::Image;
use crate::{Ctx, FilterParams, Halo};

mod background;
mod cast;
mod deconv;
mod denoise;
pub mod expr;
pub mod learned;
mod palette;
mod par;
mod plane;
pub mod stack;
pub mod stats;
mod stretch;

#[cfg(test)]
mod tests;

pub use background::{AreaMask, Background, BackgroundModel, BackgroundOutput, Correction, MASK_SIDE, SampleAreas, cell_rect};
pub use cast::{CastColor, CastMethod, RemoveCast};
pub use deconv::{Deconvolution, DeconvolutionMethod, PsfSource};
pub use denoise::{DenoiseMethod, NoiseReduction};
pub use expr::Expression;
pub use palette::{GreenMethod, OiiiSource, Palette, SyntheticGreen};
pub use stretch::{Stretch, StretchMethod};

/// Colour channels of a supported image (RGB 3, Grayscale 1), `None` for other colour models.
pub(crate) fn colour_channels(src: &Image, ctx: &Ctx) -> Option<usize> {
    let cc = if ctx.alpha { src.ch.checked_sub(1)? } else { src.ch };
    match ctx.mode {
        ColorMode::Rgb if cc >= 3 => Some(3),
        ColorMode::Grayscale if cc >= 1 => Some(1),
        _ => None,
    }
}

/// How far outside an output tile an astro filter reads; `None` for other filters.
pub(crate) fn halo(p: &FilterParams) -> Option<Halo> {
    Some(match p {
        FilterParams::RemoveColorCast(_) | FilterParams::SyntheticGreen(_) => Halo::Radius(0),
        FilterParams::PixelExpression(e) if e.uses_stats() => Halo::Bounds,
        FilterParams::PixelExpression(_) => Halo::Radius(0),
        FilterParams::BackgroundExtraction(_) | FilterParams::AstroDeconvolution(_) | FilterParams::AstroNoiseReduction(_) => Halo::Bounds,
        FilterParams::AstroStretch(s) if s.uses_stats() => Halo::Bounds,
        FilterParams::AstroStretch(_) => Halo::Radius(0),
        _ => return None,
    })
}

/// Whether `p` is an astro filter.
pub(crate) fn is_astro(p: &FilterParams) -> bool {
    halo(p).is_some()
}

/// The kernel of an astro filter; `None` for other filters.
pub(crate) fn kernel(p: &FilterParams, src: &Image, out: Rect, ctx: &Ctx) -> Option<Vec<f32>> {
    Some(match p {
        FilterParams::RemoveColorCast(c) => cast::run(src, out, ctx, c),
        FilterParams::SyntheticGreen(s) => palette::run(src, out, ctx, s),
        FilterParams::PixelExpression(e) => expr::kernel(src, out, ctx, e),
        FilterParams::BackgroundExtraction(b) => background::kernel(src, out, ctx, b),
        FilterParams::AstroStretch(s) => stretch::kernel(src, out, ctx, s),
        FilterParams::AstroDeconvolution(_) | FilterParams::AstroNoiseReduction(_) => match Prepared::new(p, src, ctx) {
            Some(prepared) => prepared.run(src, out, ctx),
            None => src.crop(out),
        },
        _ => return None,
    })
}

/// A whole-image astro filter prepared once from the shared read of the canvas.
#[derive(Clone, Debug)]
pub(crate) enum Prepared {
    Background(background::Model),
    Stretch(stretch::Plan),
    Expression(expr::Bound),
    /// The whole result, computed once (Deconvolution, Noise Reduction); tiles are cut from it.
    Rendered(Image),
}

impl Prepared {
    /// The preparation of `p` from `src` (which covers the canvas); `None` for filters that need
    /// none, or when the image's colour model is unsupported.
    pub(crate) fn new(p: &FilterParams, src: &Image, ctx: &Ctx) -> Option<Prepared> {
        match p {
            FilterParams::BackgroundExtraction(b) => background::Model::fit(b, src, ctx).map(Prepared::Background),
            FilterParams::AstroStretch(s) if s.uses_stats() => stretch::Plan::new(s, src, ctx).map(Prepared::Stretch),
            FilterParams::PixelExpression(e) if e.uses_stats() => expr::prepare(e, src, ctx).map(Prepared::Expression),
            FilterParams::AstroDeconvolution(d) => deconv::render(d, src, ctx).map(Prepared::Rendered),
            FilterParams::AstroNoiseReduction(n) => denoise::render(n, src, ctx).map(Prepared::Rendered),
            _ => None,
        }
    }

    /// One output tile.
    pub(crate) fn run(&self, src: &Image, out: Rect, ctx: &Ctx) -> Vec<f32> {
        match self {
            Prepared::Background(m) => m.run(src, out),
            Prepared::Stretch(plan) => plan.run(src, out, ctx),
            Prepared::Expression(bound) => expr::run(bound, src, out, ctx),
            Prepared::Rendered(img) => img.crop(out),
        }
    }
}
