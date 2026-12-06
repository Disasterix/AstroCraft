//! Remove Background Gradient: models the sky background (light pollution, moonlight, vignetting
//! and amp glow) as a smooth surface, then subtracts it from the image or divides it out.
//!
//! 1. **Samples.** The canvas is cut into a grid of square cells. Each cell's background is
//!    the per-channel median of its pixels after clipping bright outliers (stars).
//! 2. **Rejection.** Cells much brighter than the rest (nebulae, galaxies, bright stars) are
//!    dropped. A first model is fitted, then cells whose brightness lies more than `tolerance`
//!    robust sigmas above the model are dropped and the model refitted, a few times.
//! 3. **Model.** Either a 2-D polynomial (degree 1–4: a plane up to a quartic) by least
//!    squares, or a smooth surface by locally weighted linear regression. The polynomial suits
//!    simple gradients; the smooth surface follows complex ones, and `smoothing` sets its reach.
//! 4. **Correction.** The model is evaluated on a coarse lattice (half a cell apart) and read
//!    back per pixel by bilinear interpolation. Subtraction suits additive light (light
//!    pollution); division suits multiplicative falloff (vignetting). Either way the background's
//!    median level is added back, so the result keeps its brightness. With `neutralize` that
//!    level is the same for every channel, which also removes a background colour cast.
//!
//! The model is fitted once per run from the whole canvas ([`Model::fit`]); tiles only read it.

use photocraft_geom::Rect;
use serde::{Deserialize, Serialize};

use super::colour_channels;
use super::stats::median_mad;
use crate::Ctx;
use crate::image::Image;

/// The background model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum BackgroundModel {
    #[default]
    Polynomial,
    Smooth,
}

/// How the model is removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum Correction {
    #[default]
    Subtract,
    Divide,
}

/// What the filter writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum BackgroundOutput {
    /// The image with the background removed.
    #[default]
    Corrected,
    /// The background model itself (to inspect it, or keep it on a layer).
    Background,
}

/// Remove Background Gradient parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Background {
    /// Cells across the longer side of the canvas (2–64).
    pub grid_size: u32,
    /// Rejection threshold in robust sigmas (0.5–10): lower rejects more.
    pub tolerance: f32,
    #[serde(default)]
    pub model: BackgroundModel,
    /// Polynomial degree, 1–4; a fraction rounds to the nearest whole degree.
    pub degree: f32,
    /// Smooth model reach, 0–1 (about 0.75 to 4 cells).
    pub smoothing: f32,
    #[serde(default)]
    pub correction: Correction,
    #[serde(default)]
    pub neutralize: bool,
    #[serde(default)]
    pub output: BackgroundOutput,
}

impl Default for Background {
    fn default() -> Self {
        Background {
            grid_size: 16,
            tolerance: 2.0,
            model: BackgroundModel::Polynomial,
            degree: 2.0,
            smoothing: 0.5,
            correction: Correction::Subtract,
            neutralize: false,
            output: BackgroundOutput::Corrected,
        }
    }
}

/// Robust sigma from a raw median absolute deviation.
const MAD_SIGMA: f32 = 1.4826;
/// Rejection rounds after the first fit.
const ROUNDS: usize = 4;

/// One background sample: a cell's centre and per-channel level.
#[derive(Clone, Debug, PartialEq)]
struct Sample {
    x: f32,
    y: f32,
    values: Vec<f32>,
}

impl Sample {
    fn brightness(&self) -> f32 {
        self.values.iter().sum::<f32>() / self.values.len().max(1) as f32
    }
}

/// The background level of one cell, or `None` when too little of it is covered.
fn cell_sample(src: &Image, cell: Rect, ctx: &Ctx, cc: usize) -> Option<Sample> {
    let n = src.ch;
    // At most about 48 × 48 reads per cell.
    let stride = ((cell.width().max(cell.height()) as usize) / 48).max(1);
    let mut chans: Vec<Vec<f32>> = vec![Vec::new(); cc];
    let mut seen = 0usize;
    for y in (cell.y0..cell.y1).step_by(stride) {
        for x in (cell.x0..cell.x1).step_by(stride) {
            seen += 1;
            let px = src.px(x, y);
            if (ctx.alpha && px[n - 1] < 0.5) || px[..cc].iter().any(|v| !v.is_finite()) {
                continue;
            }
            chans.iter_mut().zip(px).for_each(|(c, v)| c.push(*v));
        }
    }
    if chans[0].len() < 4 || chans[0].len() * 2 < seen {
        return None;
    }
    let values = chans.iter_mut().map(clipped_median).collect::<Option<Vec<f32>>>()?;
    Some(Sample { x: (cell.x0 + cell.x1) as f32 * 0.5, y: (cell.y0 + cell.y1) as f32 * 0.5, values })
}

/// Median after dropping values more than 2.5 robust sigmas above it (stars).
fn clipped_median(v: &mut Vec<f32>) -> Option<f32> {
    let (med, mad) = median_mad(v)?;
    let cut = med + 2.5 * MAD_SIGMA * mad;
    v.retain(|x| *x <= cut);
    median_mad(v).map(|(m, _)| m)
}

/// Background samples of the grid over `region`.
fn samples(src: &Image, region: Rect, ctx: &Ctx, cc: usize, grid: u32) -> (Vec<Sample>, f32) {
    let long = region.width().max(region.height()) as f32;
    let cell = (long / grid.clamp(2, 64) as f32).ceil().max(2.0) as i32;
    let mut out = Vec::new();
    let mut y = region.y0;
    while y < region.y1 {
        let mut x = region.x0;
        while x < region.x1 {
            let r = Rect::new(x, y, x.saturating_add(cell).min(region.x1), y.saturating_add(cell).min(region.y1));
            out.extend(cell_sample(src, r, ctx, cc));
            x = x.saturating_add(cell);
        }
        y = y.saturating_add(cell);
    }
    (out, cell as f32)
}

/// Solves the square system `a x = b` (row-major, `n × n`) by Gaussian elimination with partial
/// pivoting. `None` when singular.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))?;
        if a[piv * n + col].abs() < 1e-12 {
            return None;
        }
        if piv != col {
            for k in 0..n {
                a.swap(piv * n + k, col * n + k);
            }
            b.swap(piv, col);
        }
        for row in col + 1..n {
            let f = a[row * n + col] / a[col * n + col];
            if f == 0.0 {
                continue;
            }
            for k in col..n {
                a[row * n + k] -= f * a[col * n + k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let s: f64 = (row + 1..n).map(|k| a[row * n + k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row * n + row];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// A fitted surface for every channel.
#[derive(Clone, Debug)]
enum Surface {
    /// Polynomial coefficients per channel over the terms `u^i v^j`, `i + j ≤ degree`.
    Poly { degree: usize, coeffs: Vec<Vec<f64>>, cx: f64, cy: f64, scale: f64 },
    /// Locally weighted linear regression over the accepted samples.
    Smooth { samples: Vec<Sample>, sigma: f32 },
}

/// Polynomial terms `u^i v^j` (`i + j ≤ degree`), written to `out`.
fn terms(u: f64, v: f64, degree: usize, out: &mut Vec<f64>) {
    out.clear();
    for total in 0..=degree {
        for j in 0..=total {
            out.push(u.powi((total - j) as i32) * v.powi(j as i32));
        }
    }
}

fn term_count(degree: usize) -> usize {
    (degree + 1) * (degree + 2) / 2
}

/// Least-squares polynomial of `degree` per channel, lowering the degree until the system is
/// solvable (a constant always is, with at least one sample).
fn fit_poly(samples: &[Sample], degree: usize, region: Rect, cc: usize) -> Option<Surface> {
    let cx = (region.x0 + region.x1) as f64 * 0.5;
    let cy = (region.y0 + region.y1) as f64 * 0.5;
    let scale = (region.width().max(region.height()) as f64 * 0.5).max(1.0);
    let mut row = Vec::new();
    for degree in (0..=degree).rev() {
        let n = term_count(degree);
        if samples.len() < n + 1 && degree > 0 {
            continue;
        }
        let mut ata = vec![0.0f64; n * n];
        let mut atb = vec![vec![0.0f64; n]; cc];
        for s in samples {
            terms((f64::from(s.x) - cx) / scale, (f64::from(s.y) - cy) / scale, degree, &mut row);
            for i in 0..n {
                for j in 0..n {
                    ata[i * n + j] += row[i] * row[j];
                }
                for (c, b) in atb.iter_mut().enumerate() {
                    b[i] += row[i] * f64::from(s.values[c]);
                }
            }
        }
        let coeffs: Option<Vec<Vec<f64>>> = atb.into_iter().map(|b| solve(ata.clone(), b, n)).collect();
        if let Some(coeffs) = coeffs {
            return Some(Surface::Poly { degree, coeffs, cx, cy, scale });
        }
    }
    None
}

impl Surface {
    /// The model's value of every channel at `(x, y)`, written to `out`.
    fn eval(&self, x: f32, y: f32, out: &mut [f32], row: &mut Vec<f64>) {
        match self {
            Surface::Poly { degree, coeffs, cx, cy, scale } => {
                terms((f64::from(x) - cx) / scale, (f64::from(y) - cy) / scale, *degree, row);
                for (o, c) in out.iter_mut().zip(coeffs) {
                    *o = c.iter().zip(row.iter()).map(|(a, t)| a * t).sum::<f64>() as f32;
                }
            }
            Surface::Smooth { samples, sigma } => local_linear(samples, *sigma, x, y, out),
        }
    }
}

/// Locally weighted plane fit at `(x, y)` (Gaussian weights of reach `sigma`): unlike a weighted
/// mean it does not flatten toward the inside at the canvas edges. Falls back to the weighted
/// mean where the samples nearby are too few to fit a plane.
fn local_linear(samples: &[Sample], sigma: f32, x: f32, y: f32, out: &mut [f32]) {
    let d2 = |s: &Sample| (s.x - x).powi(2) + (s.y - y).powi(2);
    // Weights relative to the nearest sample, so far-away points never underflow to all zero.
    let nearest = samples.iter().map(d2).fold(f32::INFINITY, f32::min);
    let inv = 1.0 / (2.0 * f64::from(sigma).powi(2)).max(1e-12);
    let mut m = [0.0f64; 9];
    let mut rhs = vec![[0.0f64; 3]; out.len()];
    for s in samples {
        let w = (-(f64::from(d2(s) - nearest)) * inv).exp();
        let (dx, dy) = (f64::from(s.x - x), f64::from(s.y - y));
        let t = [1.0, dx, dy];
        for i in 0..3 {
            for j in 0..3 {
                m[i * 3 + j] += w * t[i] * t[j];
            }
            for (r, v) in rhs.iter_mut().zip(&s.values) {
                r[i] += w * t[i] * f64::from(*v);
            }
        }
    }
    for (o, r) in out.iter_mut().zip(&rhs) {
        *o = match solve(m.to_vec(), r.to_vec(), 3) {
            Some(c) => c[0] as f32,
            None if m[0] > 0.0 => (r[0] / m[0]) as f32,
            None => 0.0,
        };
    }
}

/// The polynomial degree as a whole number, 1–4 (non-finite reads as 2).
fn degree(p: &Background) -> usize {
    if p.degree.is_finite() { p.degree.round().clamp(1.0, 4.0) as usize } else { 2 }
}

/// Fits the configured model to `samples`.
fn fit(samples: &[Sample], p: &Background, region: Rect, cell: f32, cc: usize) -> Option<Surface> {
    match p.model {
        BackgroundModel::Polynomial => fit_poly(samples, degree(p), region, cc),
        BackgroundModel::Smooth => {
            (!samples.is_empty()).then(|| Surface::Smooth { samples: samples.to_vec(), sigma: cell * (0.75 + 3.25 * p.smoothing.clamp(0.0, 1.0)) })
        }
    }
}

/// Drops samples far brighter than the rest before any model exists: a lenient cut, since a
/// steep gradient spreads the honest samples too.
fn reject_bright(samples: &mut Vec<Sample>, tolerance: f32, keep: usize) {
    let mut b: Vec<f32> = samples.iter().map(Sample::brightness).collect();
    let Some((med, mad)) = median_mad(&mut b) else { return };
    let cut = med + 2.0 * tolerance * MAD_SIGMA * mad.max(1e-6);
    let kept: Vec<Sample> = samples.iter().filter(|s| s.brightness() <= cut).cloned().collect();
    if kept.len() >= keep {
        *samples = kept;
    }
}

/// One rejection round against `model`: drops samples more than `tolerance` robust sigmas above
/// it (and far below it). Returns whether any sample was dropped.
fn reject_residuals(samples: &mut Vec<Sample>, model: &Surface, tolerance: f32, keep: usize, cc: usize) -> bool {
    let mut at = vec![0.0f32; cc];
    let mut row = Vec::new();
    let res: Vec<f32> = samples
        .iter()
        .map(|s| {
            model.eval(s.x, s.y, &mut at, &mut row);
            s.brightness() - at.iter().sum::<f32>() / cc as f32
        })
        .collect();
    let mut sorted = res.clone();
    let Some((_, mad)) = median_mad(&mut sorted) else { return false };
    let sigma = MAD_SIGMA * mad.max(1e-7);
    let kept: Vec<Sample> =
        samples.iter().zip(&res).filter(|(_, r)| **r <= tolerance * sigma && **r >= -3.0 * tolerance * sigma).map(|(s, _)| s.clone()).collect();
    if kept.len() == samples.len() || kept.len() < keep {
        return false;
    }
    *samples = kept;
    true
}

/// A fitted background, sampled on a lattice for fast per-pixel reads.
#[derive(Clone, Debug)]
pub(crate) struct Model {
    origin: (f32, f32),
    step: f32,
    lw: usize,
    lh: usize,
    cc: usize,
    /// `lw × lh` nodes, `cc` values each.
    lattice: Vec<f32>,
    /// The level added back per channel.
    level: Vec<f32>,
    params: Background,
}

impl Model {
    /// Fits the background of the canvas part of `src`. `None` for unsupported colour models
    /// or an image with no usable samples.
    pub(crate) fn fit(p: &Background, src: &Image, ctx: &Ctx) -> Option<Model> {
        let cc = colour_channels(src, ctx)?;
        let region = ctx.bounds.intersect(&src.rect);
        if region.is_empty() {
            return None;
        }
        let (mut samples, cell) = samples(src, region, ctx, cc, p.grid_size);
        let keep = (samples.len() / 4).max(term_count(degree(p)) + 1).min(samples.len());
        reject_bright(&mut samples, p.tolerance, keep);
        let mut model = fit(&samples, p, region, cell, cc)?;
        for _ in 0..ROUNDS {
            if !reject_residuals(&mut samples, &model, p.tolerance, keep, cc) {
                break;
            }
            model = fit(&samples, p, region, cell, cc)?;
        }
        Some(Self::sampled(&model, &samples, region, cell, cc, *p))
    }

    /// The lattice of `model` over `region` and the level to add back.
    fn sampled(model: &Surface, samples: &[Sample], region: Rect, cell: f32, cc: usize, params: Background) -> Model {
        let step = (cell * 0.5).max(4.0);
        let lw = (region.width() as f32 / step).ceil() as usize + 2;
        let lh = (region.height() as f32 / step).ceil() as usize + 2;
        let origin = (region.x0 as f32, region.y0 as f32);
        let mut lattice = vec![0.0f32; lw * lh * cc];
        let mut row = Vec::new();
        for j in 0..lh {
            for i in 0..lw {
                let at = (j * lw + i) * cc;
                model.eval(origin.0 + i as f32 * step, origin.1 + j as f32 * step, &mut lattice[at..at + cc], &mut row);
            }
        }
        let mut at = vec![0.0f32; cc];
        let mut per: Vec<Vec<f32>> = vec![Vec::with_capacity(samples.len()); cc];
        for s in samples {
            model.eval(s.x, s.y, &mut at, &mut row);
            per.iter_mut().zip(&at).for_each(|(v, x)| v.push(*x));
        }
        let mut level: Vec<f32> = per.iter_mut().map(|v| median_mad(v).map_or(0.0, |(m, _)| m)).collect();
        if params.neutralize {
            let common = level.iter().sum::<f32>() / cc as f32;
            level.iter_mut().for_each(|l| *l = common);
        }
        Model { origin, step, lw, lh, cc, lattice, level, params }
    }

    /// The model at pixel `(x, y)` (its centre), bilinear between lattice nodes.
    fn at(&self, x: i32, y: i32, out: &mut [f32]) {
        let fx = ((x as f32 + 0.5 - self.origin.0) / self.step).clamp(0.0, (self.lw - 1) as f32);
        let fy = ((y as f32 + 0.5 - self.origin.1) / self.step).clamp(0.0, (self.lh - 1) as f32);
        let (i0, j0) = (fx.floor() as usize, fy.floor() as usize);
        let (i1, j1) = ((i0 + 1).min(self.lw - 1), (j0 + 1).min(self.lh - 1));
        let (tx, ty) = (fx - i0 as f32, fy - j0 as f32);
        let node = |i: usize, j: usize, c: usize| self.lattice[(j * self.lw + i) * self.cc + c];
        for (c, o) in out.iter_mut().enumerate().take(self.cc) {
            let top = node(i0, j0, c) + (node(i1, j0, c) - node(i0, j0, c)) * tx;
            let bottom = node(i0, j1, c) + (node(i1, j1, c) - node(i0, j1, c)) * tx;
            *o = top + (bottom - top) * ty;
        }
    }

    /// The corrected (or background) pixels of `out`.
    pub(crate) fn run(&self, src: &Image, out: Rect) -> Vec<f32> {
        let mut res = src.crop(out);
        let n = src.ch;
        let cc = self.cc.min(n);
        let mut bg = vec![0.0f32; self.cc];
        let mut i = 0;
        for y in out.y0..out.y1 {
            for x in out.x0..out.x1 {
                let px = &mut res[i..i + n];
                i += n;
                self.at(x, y, &mut bg);
                for c in 0..cc {
                    px[c] = match (self.params.output, self.params.correction) {
                        (BackgroundOutput::Background, _) => bg[c],
                        (BackgroundOutput::Corrected, Correction::Subtract) => px[c] - bg[c] + self.level[c],
                        (BackgroundOutput::Corrected, Correction::Divide) => px[c] / bg[c].max(1e-6) * self.level[c],
                    };
                }
            }
        }
        res
    }
}

/// The kernel without shared preparation: fits from `src` for this call.
pub(crate) fn kernel(src: &Image, out: Rect, ctx: &Ctx, p: &Background) -> Vec<f32> {
    match Model::fit(p, src, ctx) {
        Some(model) => model.run(src, out),
        None => src.crop(out),
    }
}
