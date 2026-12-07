//! Deconvolution: undoes the blur of seeing, optics and guiding on linear data.
//!
//! 1. **Point spread function (PSF).** How a point of light is spread, modelled as a Gaussian of
//!    a given full width at half maximum (FWHM). Automatic mode measures the FWHM from the
//!    image's own stars: local maxima well above the background, not clipped (no flat top) and isolated,
//!    each sized by its intensity-weighted second moment; the median of them is used. Without
//!    enough stars, the manual FWHM is used.
//! 2. **Richardson–Lucy.** The estimate `u` starts as the image `d` and is refined
//!    `iterations` times by `u ← u · P ⊛ (d / (P ⊛ u))`. Each pass restores detail the PSF
//!    smeared, and also amplifies noise, so a total variation term (`regularization`) damps
//!    small oscillations at each step.
//! 3. **Deringing.** Sharpening digs dark rings around bright stars. `deringing` limits how far
//!    any pixel may become darker than it was (1: never darker).
//! 4. **Background protection.** The sky background is mostly noise, which deconvolution only
//!    makes worse; it is left as it was, fading in the result over a smooth signal mask.
//!
//! The learned method ([`DeconvolutionMethod::Learned`]) replaces step 2 with a trained network
//! ([`super::learned`], [`super::learned::ModelKind::Deconvolution`]) that learned to sharpen
//! soft, elongated and comatic stars (as poorly flattened fields have in the corners) from pairs
//! made by blurring sharp data. It needs no PSF: the network judges the blur where it looks, so it
//! can treat corners and centre differently. Models that take a Strength setting (the second and
//! later) are asked for star shapes only (0) up to stars about 0.6 times as wide (1); the first
//! model only corrects shapes. Only strength, luminance only and amount apply to it: it doesn't
//! ring, and it sharpens a star by moving light from the halo into the core, which deringing would
//! mostly undo; it leaves the noise as it was, so the background needs no protection (which would
//! also leave faint stars soft).
//!
//! In RGB, `luminance_only` deconvolves the luminance and scales the channels by its change,
//! which keeps colours and noise in the colour channels as they were; otherwise every channel is
//! deconvolved on its own.

use serde::{Deserialize, Serialize};

use super::colour_channels;
use super::plane::{Plane, convolve, gaussian, median_of};
use crate::Ctx;
use crate::image::Image;

/// Where the PSF width comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum PsfSource {
    /// Measured from the image's stars (the manual FWHM if there are too few).
    #[default]
    Auto,
    Manual,
}

/// How the image is deconvolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum DeconvolutionMethod {
    /// Richardson–Lucy with a Gaussian PSF.
    #[default]
    RichardsonLucy,
    /// The trained network loaded with [`super::learned::load`] for
    /// [`super::learned::ModelKind::Deconvolution`]; the PSF, iterations, regularization,
    /// deringing and background protection don't apply.
    Learned,
}

/// Deconvolution parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Deconvolution {
    /// Richardson–Lucy unless set (filters saved before the learned method read as it).
    #[serde(default)]
    pub method: DeconvolutionMethod,
    #[serde(default)]
    pub psf: PsfSource,
    /// 0.5–20 pixels: the star FWHM for the manual PSF.
    pub fwhm: f32,
    /// 1–100 Richardson–Lucy passes.
    pub iterations: u32,
    /// 0–0.05: total variation damping (more: smoother, fewer artefacts).
    pub regularization: f32,
    /// 0–1: how far pixels are kept from becoming darker than they were.
    pub deringing: f32,
    /// RGB: deconvolve luminance only and keep the colours.
    pub luminance_only: bool,
    /// Leave the sky background (below the signal mask) as it was.
    pub protect_background: bool,
    /// 0–1: how far toward the deconvolved image.
    pub amount: f32,
    /// 0–1, learned method only, for models that take it: 0 corrects the star shapes to those of
    /// the field's sharpest area; 1 also makes stars about 0.6 times as wide.
    #[serde(default = "default_strength")]
    pub strength: f32,
}

fn default_strength() -> f32 {
    0.5
}

impl Default for Deconvolution {
    fn default() -> Self {
        Deconvolution {
            method: DeconvolutionMethod::RichardsonLucy,
            psf: PsfSource::Auto,
            fwhm: 2.5,
            iterations: 20,
            regularization: 0.002,
            deringing: 0.7,
            luminance_only: true,
            protect_background: true,
            amount: 1.0,
            strength: default_strength(),
        }
    }
}

/// Fewest measured stars for an automatic PSF.
const MIN_STARS: usize = 5;
/// Half-size of the window a star is measured in.
const STAR_R: usize = 7;
/// A tiny floor that keeps Richardson–Lucy away from zero and division by zero.
const EPS: f32 = 1e-5;

/// Median and robust sigma (1.4826 · MAD) of a plane.
fn background(p: &Plane) -> (f32, f32) {
    let med = median_of(p.data.iter().copied());
    let mad = median_of(p.data.iter().map(|v| (v - med).abs()));
    (med, 1.4826 * mad)
}

/// The median FWHM of the plane's measurable stars; `None` with fewer than [`MIN_STARS`].
pub(crate) fn measure_fwhm(p: &Plane) -> Option<f32> {
    let (w, h) = (p.w, p.h);
    if w <= 2 * STAR_R + 2 || h <= 2 * STAR_R + 2 {
        return None;
    }
    let (bg, sigma) = background(p);
    let floor = bg + 8.0 * sigma.max(1e-6);
    let at = |x: usize, y: usize| p.data[y * w + x];
    // A clipped star has a flat top: several pixels around its peak at almost the same value.
    let saturated = |x: usize, y: usize, v: f32| {
        v >= 0.99 || (y - 1..=y + 1).flat_map(|yy| (x - 1..=x + 1).map(move |xx| (xx, yy))).filter(|&(xx, yy)| at(xx, yy) >= 0.98 * v).count() >= 3
    };
    let mut peaks = Vec::new();
    for y in STAR_R..h - STAR_R {
        for x in STAR_R..w - STAR_R {
            let v = at(x, y);
            if v <= floor || at(x - 1, y) > v || at(x + 1, y) > v || at(x, y - 1) > v || at(x, y + 1) > v || saturated(x, y, v) {
                continue;
            }
            // The brightest pixel of its window (ties broken toward the first), so each star is
            // counted once and close pairs are skipped.
            let isolated = (y - STAR_R..=y + STAR_R).all(|yy| {
                (x - STAR_R..=x + STAR_R).all(|xx| {
                    let o = at(xx, yy);
                    o < v || (o == v && (yy, xx) >= (y, x))
                })
            });
            if isolated {
                peaks.push((v, x, y));
            }
        }
    }
    peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut widths: Vec<f32> = peaks
        .iter()
        .take(300)
        .filter_map(|&(_, x, y)| {
            let (mut sum, mut moment) = (0.0f64, 0.0f64);
            for yy in y - STAR_R..=y + STAR_R {
                for xx in x - STAR_R..=x + STAR_R {
                    let v = f64::from((at(xx, yy) - bg).max(0.0));
                    let r2 = (xx as f64 - x as f64).powi(2) + (yy as f64 - y as f64).powi(2);
                    sum += v;
                    moment += v * r2;
                }
            }
            // For a 2-D Gaussian the mean squared radius is 2σ².
            let sigma = (moment / (2.0 * sum)).sqrt() as f32;
            let fwhm = 2.354_82 * sigma;
            (sum > 0.0 && (0.5..=20.0).contains(&fwhm)).then_some(fwhm)
        })
        .collect();
    if widths.len() < MIN_STARS {
        return None;
    }
    let mid = widths.len() / 2;
    Some(*widths.select_nth_unstable_by(mid, f32::total_cmp).1)
}

/// Total variation factor `1 / (1 − λ·div(∇u/|∇u|))` per pixel, its correction bounded.
fn tv_factor(u: &Plane, lambda: f32) -> Plane {
    let (w, h) = (u.w, u.h);
    let at = |x: usize, y: usize| u.data[y * w + x];
    // Unit gradient (forward differences), then its divergence (backward differences).
    let mut nx = vec![0.0f32; w * h];
    let mut ny = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let v = at(x, y);
            let gx = if x + 1 < w { at(x + 1, y) - v } else { 0.0 };
            let gy = if y + 1 < h { at(x, y + 1) - v } else { 0.0 };
            let mag = (gx * gx + gy * gy + 1e-6).sqrt();
            nx[y * w + x] = gx / mag;
            ny[y * w + x] = gy / mag;
        }
    }
    u.with_fn(|i| {
        let (x, y) = (i % w, i / w);
        let dx = nx[i] - if x > 0 { nx[i - 1] } else { 0.0 };
        let dy = ny[i] - if y > 0 { ny[i - w] } else { 0.0 };
        1.0 / (1.0 - (lambda * (dx + dy)).clamp(-0.5, 0.5))
    })
}

/// `d` deconvolved by the Gaussian `kernel`.
pub(crate) fn richardson_lucy(d: &Plane, kernel: &[f32], iterations: u32, regularization: f32) -> Plane {
    let d = d.with_fn(|i| d.data[i].max(0.0) + EPS);
    let mut u = d.clone();
    let lambda = regularization.clamp(0.0, 0.05);
    for _ in 0..iterations.clamp(1, 100) {
        let est = convolve(&u, kernel, 1);
        let ratio = d.with_fn(|i| d.data[i] / est.data[i].max(EPS));
        let corr = convolve(&ratio, kernel, 1);
        let tv = (lambda > 0.0).then(|| tv_factor(&u, lambda));
        u = u.with_fn(|i| (u.data[i] * corr.data[i] * tv.as_ref().map_or(1.0, |t| t.data[i])).max(EPS));
    }
    u.with_fn(|i| u.data[i] - EPS)
}

/// The signal mask: 0 on the background, 1 on clear signal, smooth between.
fn signal_mask(lum: &Plane, fwhm: f32) -> Plane {
    let smooth = convolve(lum, &gaussian(fwhm.max(1.0) * 2.0), 1);
    let (bg, sigma) = background(&smooth);
    let (lo, hi) = (bg + 2.0 * sigma, bg + 8.0 * sigma.max(1e-6));
    smooth.with_fn(|i| {
        let t = ((smooth.data[i] - lo) / (hi - lo)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    })
}

/// The whole of `src` deconvolved; `None` for unsupported colour models, and for the learned
/// method when no model is loaded.
pub(crate) fn render(p: &Deconvolution, src: &Image, ctx: &Ctx) -> Option<Image> {
    let cc = colour_channels(src, ctx)?;
    let model = match p.method {
        DeconvolutionMethod::Learned => Some(super::learned::loaded(super::learned::ModelKind::Deconvolution)?),
        DeconvolutionMethod::RichardsonLucy => None,
    };
    let lum = Plane::luminance(src, cc);
    let manual = p.fwhm.clamp(0.5, 20.0);
    let fwhm = match p.psf {
        PsfSource::Auto => measure_fwhm(&lum).unwrap_or(manual),
        PsfSource::Manual => manual,
    };
    let kernel = gaussian(fwhm);
    let sharpen = |plane: &Plane| match &model {
        Some(model) => model.run_with(plane, 1.0, &[p.strength.clamp(0.0, 1.0)]),
        None => richardson_lucy(plane, &kernel, p.iterations, p.regularization),
    };
    let classical = model.is_none();
    let mask = (classical && p.protect_background).then(|| signal_mask(&lum, fwhm));
    let amount = p.amount.clamp(0.0, 1.0);
    let keep = if classical { p.deringing.clamp(0.0, 1.0) } else { 0.0 };
    // The final value of one sample from its original and deconvolved values.
    let finish = |i: usize, before: f32, after: f32| {
        let after = if after < before { before - (1.0 - keep) * (before - after) } else { after };
        let weight = amount * mask.as_ref().map_or(1.0, |m| m.data[i]);
        before + weight * (after - before)
    };
    let mut out = src.clone();
    let n = src.ch;
    if cc == 3 && p.luminance_only {
        let new_lum = sharpen(&lum);
        for (i, px) in out.data.chunks_exact_mut(n).enumerate() {
            let (l0, l1) = (lum.data[i], finish(i, lum.data[i], new_lum.data[i]));
            for v in &mut px[..3] {
                *v = if l0 > EPS { *v * l1 / l0 } else { *v + (l1 - l0) };
            }
        }
    } else {
        for c in 0..cc {
            let plane = Plane::channel(src, c);
            let new = sharpen(&plane);
            for (i, px) in out.data.chunks_exact_mut(n).enumerate() {
                px[c] = finish(i, plane.data[i], new.data[i]);
            }
        }
    }
    Some(out)
}
