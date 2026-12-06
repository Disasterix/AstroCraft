//! Aligning and stacking (integrating) many frames of one target into a single deep image.
//!
//! The pieces, used in this order by the engine's stacking command (which reads the files,
//! keeps the aligned frames out of memory and writes the result):
//!
//! 1. [`analyze`] each frame: its stars ([`stars`]), sky level, spread and noise, and a
//!    [`quality`] score from them.
//! 2. [`register::align`] each frame to the reference frame by star triangles, with a
//!    [`transform`] fitted to the matched stars.
//! 3. [`output_area`] decides the result's extent (the reference frame, every frame's union,
//!    or only where all frames overlap), and [`resample::warp`] maps each frame onto it.
//! 4. [`combine_rows`] combines the aligned frames pixel by pixel, with the normalization,
//!    weights and outlier rejection of [`combine`].

pub mod combine;
pub mod register;
pub mod resample;
pub mod stars;
pub mod transform;

#[cfg(test)]
mod tests;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::plane::median_of;
use combine::{Combined, FrameScale, Integration, combine_pixel};
use stars::StarField;
use transform::Transform;

pub use super::plane::Plane;

/// What is learned about one frame before stacking.
#[derive(Clone, Debug, Default)]
pub struct FrameInfo {
    pub field: StarField,
    /// Median of all samples (the sky level, for normalization).
    pub median: f32,
    /// Median absolute deviation from the median (the spread, for normalization).
    pub mad: f32,
    /// Noise sigma estimated from pixel-to-pixel differences, which structure barely affects.
    pub noise: f32,
}

/// Stars detected per frame (the brightest).
const MAX_STARS: usize = 400;

/// Measures one frame.
pub fn analyze(p: &Plane) -> FrameInfo {
    analyze_with(p, MAX_STARS)
}

/// [`analyze`], keeping up to `max_stars` stars (more to count them, as when grading frames).
pub fn analyze_with(p: &Plane, max_stars: usize) -> FrameInfo {
    let field = stars::detect(p, 5.0, max_stars);
    let median = median_of(p.data.iter().copied());
    let mad = median_of(p.data.iter().map(|v| (v - median).abs()));
    // Differences of horizontal neighbours: their MAD over 0.6745 is √2 times the noise.
    let diffs = p.data.chunks_exact(p.w.max(1)).flat_map(|row| row.windows(2).map(|w| (w[1] - w[0]).abs()));
    let noise = median_of(diffs.collect::<Vec<_>>().into_iter()) / 0.6745 / std::f32::consts::SQRT_2;
    FrameInfo { field, median, mad, noise }
}

/// A frame's quality: higher for more stars, tighter stars and less noise relative to its sky
/// spread. Comparable between frames of the same target, telescope and filter.
pub fn quality(info: &FrameInfo) -> f32 {
    let Some(fwhm) = info.field.median_fwhm() else { return 0.0 };
    let stars = info.field.stars.len() as f32;
    let snr = if info.noise > 0.0 { info.mad.max(info.noise) / info.noise } else { 1.0 };
    stars.sqrt() * snr / fwhm.max(0.5).powi(2)
}

/// Which part of the sky the result covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum OutputFrame {
    /// The reference frame's extent.
    #[default]
    Reference,
    /// Every pixel any frame covers (a mosaic).
    Union,
    /// Only where every frame covers.
    Overlap,
}

/// The result's pixel grid: `w` × `h` pixels whose pixel `(x, y)` is at `(x0 + x, y0 + y)` in
/// reference coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub x0: f64,
    pub y0: f64,
    pub w: usize,
    pub h: usize,
}

/// The result's grid, for a reference of `ref_w` × `ref_h` and frames of the given sizes whose
/// transforms map reference coordinates into each frame. `max_side` bounds a union, which a bad
/// alignment could make huge.
pub fn output_area(ref_w: usize, ref_h: usize, frames: &[(Transform, usize, usize)], frame: OutputFrame, max_side: usize) -> Grid {
    let reference: (f64, f64, f64, f64) = (0.0, 0.0, ref_w as f64, ref_h as f64);
    // Each frame's corners, carried into reference coordinates.
    let boxes: Vec<(f64, f64, f64, f64)> = frames
        .iter()
        .filter_map(|(t, w, h)| {
            let inv = t.inverse()?;
            let corners = [(-0.5, -0.5), (*w as f64 - 0.5, -0.5), (-0.5, *h as f64 - 0.5), (*w as f64 - 0.5, *h as f64 - 0.5)];
            let pts: Vec<(f64, f64)> = corners.iter().filter_map(|&(x, y)| inv.apply(x, y)).collect();
            (pts.len() == 4).then(|| {
                let xs = pts.iter().map(|p| p.0);
                let ys = pts.iter().map(|p| p.1);
                (xs.clone().fold(f64::MAX, f64::min), ys.clone().fold(f64::MAX, f64::min), xs.fold(f64::MIN, f64::max), ys.fold(f64::MIN, f64::max))
            })
        })
        .collect();
    let (x0, y0, x1, y1) = match frame {
        OutputFrame::Reference => (reference.0, reference.1, reference.2, reference.3),
        OutputFrame::Union => boxes.iter().fold(reference, |a, b| (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3))),
        // Bounding boxes only: the caller trims the corners that rotation leaves uncovered.
        OutputFrame::Overlap => boxes.iter().fold(reference, |a, b| (a.0.max(b.0), a.1.max(b.1), a.2.min(b.2), a.3.min(b.3))),
    };
    let (x0, y0) = (x0.ceil(), y0.ceil());
    let w = ((x1 - x0).floor().max(1.0) as usize).min(max_side.max(1));
    let h = ((y1 - y0).floor().max(1.0) as usize).min(max_side.max(1));
    Grid { x0, y0, w, h }
}

/// Combines one strip: `frames[i]` holds frame `i`'s aligned samples for the strip (row-major,
/// NaN where it has no data), all of `len` samples.
pub fn combine_rows(frames: &[&[f32]], scales: &[FrameScale], p: &Integration, len: usize) -> Vec<Combined> {
    let mut out = vec![Combined::default(); len];
    out.par_chunks_mut(4096).enumerate().for_each(|(chunk, dst)| {
        let mut values: Vec<(f32, f32)> = Vec::with_capacity(frames.len());
        for (k, px) in dst.iter_mut().enumerate() {
            let i = chunk * 4096 + k;
            values.clear();
            for (f, s) in frames.iter().zip(scales) {
                let v = f[i];
                if v.is_finite() {
                    values.push((v * s.scale + s.offset, s.weight));
                }
            }
            *px = combine_pixel(&mut values, p);
        }
    });
    out
}
