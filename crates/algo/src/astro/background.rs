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
//! **Sample areas.** The automatic rejection can't tell faint nebulosity from sky, so the user can
//! steer it with an [`AreaMask`] over the canvas: [`SampleAreas::Avoid`] keeps every masked pixel
//! out of the samples (a nebula, a galaxy, a dust lane), [`SampleAreas::Only`] samples nothing
//! else (a few patches of known empty sky). A cell partly in the mask is sampled from its allowed
//! pixels, at their centroid. With only chosen areas the first brightness cut is skipped: the
//! user has already said they are sky.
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
    /// The image with the outline of every cell the model was fitted to, to check the sampling.
    Samples,
}

/// Which pixels may be sampled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum SampleAreas {
    /// The whole canvas, with automatic rejection only.
    #[default]
    Auto,
    /// Everywhere except the mask.
    Avoid,
    /// Only inside the mask.
    Only,
}

/// A coarse mask over the canvas, `w` × `h` cells, as run lengths: alternately cells outside
/// and inside, row after row, starting with outside. Cells map to fractions of the canvas, so
/// one mask serves the full image and its previews.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct AreaMask {
    pub w: u32,
    pub h: u32,
    pub runs: Vec<u32>,
}

/// Largest side of a mask made from a selection or rectangles.
pub const MASK_SIDE: u32 = 512;

impl AreaMask {
    /// The mask of `inside(x, y)` over a `w` × `h` grid of cells.
    pub fn from_fn(w: u32, h: u32, mut inside: impl FnMut(u32, u32) -> bool) -> AreaMask {
        let mut runs = Vec::new();
        let (mut state, mut run) = (false, 0u32);
        for y in 0..h {
            for x in 0..w {
                if inside(x, y) != state {
                    runs.push(run);
                    state = !state;
                    run = 0;
                }
                run += 1;
            }
        }
        runs.push(run);
        AreaMask { w, h, runs }
    }

    /// The grid a mask of a `width` × `height` canvas uses: at most [`MASK_SIDE`] cells a side.
    pub fn grid(width: u32, height: u32) -> (u32, u32) {
        let long = width.max(height).max(1) as f32;
        let k = (MASK_SIDE as f32 / long).min(1.0);
        (((width as f32 * k).round() as u32).max(1), ((height as f32 * k).round() as u32).max(1))
    }

    /// The mask of rectangles `[x, y, w, h]`, fractions of a `width` × `height` canvas.
    pub fn from_rects(rects: &[[f32; 4]], width: u32, height: u32) -> AreaMask {
        let (w, h) = AreaMask::grid(width, height);
        AreaMask::from_fn(w, h, |x, y| {
            let (fx, fy) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            rects.iter().any(|r| fx >= r[0] && fx < r[0] + r[2] && fy >= r[1] && fy < r[1] + r[3])
        })
    }

    /// The cells, row-major; `None` when the runs don't add up to the grid.
    fn cells(&self) -> Option<Vec<bool>> {
        let n = (self.w as usize).checked_mul(self.h as usize)?;
        let mut cells = Vec::with_capacity(n);
        for (i, run) in self.runs.iter().enumerate() {
            if cells.len() + *run as usize > n {
                return None;
            }
            cells.extend(std::iter::repeat_n(i % 2 == 1, *run as usize));
        }
        (cells.len() == n && n > 0).then_some(cells)
    }

    /// Whether any cell is inside.
    pub fn any(&self) -> bool {
        self.runs.iter().skip(1).step_by(2).any(|r| *r > 0)
    }

    /// `mask` (or an empty mask, when it is `None` or broken) of a `width` × `height` canvas
    /// with the cells whose centres lie in `rect` (`[x0, y0, x1, y1]`, canvas pixels) set
    /// `inside` or not: how a click on the image adds or removes an area.
    pub fn paint(mask: Option<&AreaMask>, width: u32, height: u32, rect: [f64; 4], inside: bool) -> AreaMask {
        let (w, h) = AreaMask::grid(width, height);
        let cells = mask.filter(|m| m.w == w && m.h == h).and_then(AreaMask::cells).unwrap_or_else(|| vec![false; (w * h) as usize]);
        let (sx, sy) = (f64::from(width.max(1)) / f64::from(w), f64::from(height.max(1)) / f64::from(h));
        AreaMask::from_fn(w, h, |x, y| {
            let (cx, cy) = ((f64::from(x) + 0.5) * sx, (f64::from(y) + 0.5) * sy);
            if cx >= rect[0] && cx < rect[2] && cy >= rect[1] && cy < rect[3] { inside } else { cells[(y * w + x) as usize] }
        })
    }
}

/// The sample cell of a `width` × `height` canvas at `grid` cells across its longer side that
/// holds canvas point `(x, y)`, as `[x0, y0, x1, y1]` in canvas pixels: the cells the filter
/// samples and [`BackgroundOutput::Samples`] outlines. `None` off the canvas.
pub fn cell_rect(width: u32, height: u32, grid: u32, x: f64, y: f64) -> Option<[f64; 4]> {
    if !(x >= 0.0 && y >= 0.0 && x < f64::from(width) && y < f64::from(height)) {
        return None;
    }
    let side = f64::from(cell_side(width.max(height), grid));
    let (cx, cy) = ((x / side).floor() * side, (y / side).floor() * side);
    Some([cx, cy, (cx + side).min(f64::from(width)), (cy + side).min(f64::from(height))])
}

/// The side of a sample cell, in pixels, for a canvas `long` pixels on its longer side.
fn cell_side(long: u32, grid: u32) -> i32 {
    (long as f32 / grid.clamp(2, 64) as f32).ceil().max(2.0) as i32
}

/// The mask decoded over a canvas region, for per-pixel reads.
struct Areas {
    cells: Vec<bool>,
    w: usize,
    h: usize,
    region: Rect,
    avoid: bool,
}

impl Areas {
    fn new(p: &Background, region: Rect) -> Option<Areas> {
        let avoid = match p.sample_areas {
            SampleAreas::Auto => return None,
            SampleAreas::Avoid => true,
            SampleAreas::Only => false,
        };
        let mask = p.area_mask.as_ref()?;
        Some(Areas { cells: mask.cells()?, w: mask.w as usize, h: mask.h as usize, region, avoid })
    }

    /// Whether pixel `(x, y)` may be sampled.
    fn allows(&self, x: i32, y: i32) -> bool {
        let fx = (x - self.region.x0) as f32 / self.region.width().max(1) as f32;
        let fy = (y - self.region.y0) as f32 / self.region.height().max(1) as f32;
        let cx = ((fx.max(0.0) * self.w as f32) as usize).min(self.w - 1);
        let cy = ((fy.max(0.0) * self.h as f32) as usize).min(self.h - 1);
        self.cells[cy * self.w + cx] != self.avoid
    }
}

/// Remove Background Gradient parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    #[serde(default)]
    pub sample_areas: SampleAreas,
    /// The areas [`sample_areas`](Self::sample_areas) avoids or keeps to.
    #[serde(default)]
    pub area_mask: Option<AreaMask>,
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
            sample_areas: SampleAreas::Auto,
            area_mask: None,
        }
    }
}

/// Robust sigma from a raw median absolute deviation.
const MAD_SIGMA: f32 = 1.4826;
/// Rejection rounds after the first fit.
const ROUNDS: usize = 4;

/// One background sample: where it was taken, its per-channel level and its cell.
#[derive(Clone, Debug, PartialEq)]
struct Sample {
    x: f32,
    y: f32,
    values: Vec<f32>,
    cell: Rect,
}

impl Sample {
    fn brightness(&self) -> f32 {
        self.values.iter().sum::<f32>() / self.values.len().max(1) as f32
    }
}

/// The background level of one cell, or `None` when too little of it is covered. With `areas`,
/// only the pixels it allows count, and the sample sits at their centroid.
fn cell_sample(src: &Image, cell: Rect, ctx: &Ctx, cc: usize, areas: Option<&Areas>) -> Option<Sample> {
    let n = src.ch;
    // At most about 48 × 48 reads per cell.
    let stride = ((cell.width().max(cell.height()) as usize) / 48).max(1);
    let mut chans: Vec<Vec<f32>> = vec![Vec::new(); cc];
    let (mut total, mut seen, mut sx, mut sy) = (0usize, 0usize, 0.0f64, 0.0f64);
    for y in (cell.y0..cell.y1).step_by(stride) {
        for x in (cell.x0..cell.x1).step_by(stride) {
            total += 1;
            if areas.is_some_and(|a| !a.allows(x, y)) {
                continue;
            }
            seen += 1;
            let px = src.px(x, y);
            // Exactly zero in every channel is no data (the empty border a stack leaves where
            // frames don't overlap), not sky.
            if (ctx.alpha && px[n - 1] < 0.5) || px[..cc].iter().any(|v| !v.is_finite()) || px[..cc].iter().all(|v| *v == 0.0) {
                continue;
            }
            chans.iter_mut().zip(px).for_each(|(c, v)| c.push(*v));
            sx += f64::from(x) + 0.5;
            sy += f64::from(y) + 0.5;
        }
    }
    let used = chans[0].len();
    if used < 4 || used * 2 < seen {
        return None;
    }
    // A cell mostly in an avoided area is left out whole, so removing a cell removes all of it.
    if areas.is_some_and(|a| a.avoid) && seen * 2 < total {
        return None;
    }
    let (x, y) = if areas.is_some() {
        ((sx / used as f64) as f32, (sy / used as f64) as f32)
    } else {
        ((cell.x0 + cell.x1) as f32 * 0.5, (cell.y0 + cell.y1) as f32 * 0.5)
    };
    let values = chans.iter_mut().map(clipped_median).collect::<Option<Vec<f32>>>()?;
    Some(Sample { x, y, values, cell })
}

/// Median after dropping values more than 2.5 robust sigmas above it (stars).
fn clipped_median(v: &mut Vec<f32>) -> Option<f32> {
    let (med, mad) = median_mad(v)?;
    let cut = med + 2.5 * MAD_SIGMA * mad;
    v.retain(|x| *x <= cut);
    median_mad(v).map(|(m, _)| m)
}

/// Background samples of the grid over `region`.
fn samples(src: &Image, region: Rect, ctx: &Ctx, cc: usize, grid: u32, areas: Option<&Areas>) -> (Vec<Sample>, f32) {
    let cell = cell_side(region.width().max(region.height()), grid);
    let mut out = Vec::new();
    let mut y = region.y0;
    while y < region.y1 {
        let mut x = region.x0;
        while x < region.x1 {
            let r = Rect::new(x, y, x.saturating_add(cell).min(region.x1), y.saturating_add(cell).min(region.y1));
            out.extend(cell_sample(src, r, ctx, cc, areas));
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
    /// The cells the model was fitted to.
    cells: Vec<Rect>,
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
        let areas = Areas::new(p, region);
        let (mut samples, cell) = samples(src, region, ctx, cc, p.grid_size, areas.as_ref());
        let keep = (samples.len() / 4).max(term_count(degree(p)) + 1).min(samples.len());
        // Areas the user chose as sky skip the first, coarse cut.
        if p.sample_areas != SampleAreas::Only || areas.is_none() {
            reject_bright(&mut samples, p.tolerance, keep);
        }
        let mut model = fit(&samples, p, region, cell, cc)?;
        for _ in 0..ROUNDS {
            if !reject_residuals(&mut samples, &model, p.tolerance, keep, cc) {
                break;
            }
            model = fit(&samples, p, region, cell, cc)?;
        }
        Some(Self::sampled(&model, &samples, region, cell, cc, p.clone()))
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
        let cells = samples.iter().map(|s| s.cell).collect();
        Model { origin, step, lw, lh, cc, lattice, level, cells, params }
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
        if self.params.output == BackgroundOutput::Samples {
            self.outline_cells(&mut res, out, n, cc);
            return res;
        }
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
                        (_, Correction::Subtract) => px[c] - bg[c] + self.level[c],
                        (_, Correction::Divide) => px[c] / bg[c].max(1e-6) * self.level[c],
                    };
                }
            }
        }
        res
    }

    /// Draws a two-pixel outline around every sampled cell into `res` (pixels of `out`, `n`
    /// channels): green in colour, white in grey.
    fn outline_cells(&self, res: &mut [f32], out: Rect, n: usize, cc: usize) {
        let colour: Vec<f32> = if cc >= 3 { (0..cc).map(|c| if c == 1 { 1.0 } else { 0.0 }).collect() } else { vec![1.0; cc] };
        let w = out.width() as i32;
        for cell in &self.cells {
            let edge = cell.intersect(&out);
            for y in edge.y0..edge.y1 {
                for x in edge.x0..edge.x1 {
                    let border = x - cell.x0 < 2 || cell.x1 - 1 - x < 2 || y - cell.y0 < 2 || cell.y1 - 1 - y < 2;
                    if border {
                        let at = (((y - out.y0) * w + (x - out.x0)) as usize) * n;
                        res[at..at + cc].copy_from_slice(&colour);
                    }
                }
            }
        }
    }
}

/// The kernel without shared preparation: fits from `src` for this call.
pub(crate) fn kernel(src: &Image, out: Rect, ctx: &Ctx, p: &Background) -> Vec<f32> {
    match Model::fit(p, src, ctx) {
        Some(model) => model.run(src, out),
        None => src.crop(out),
    }
}
