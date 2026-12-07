//! Noise Reduction: multiscale wavelet thresholding.
//!
//! Each plane is split by the à trous (starlet) wavelet transform, with a B3-spline kernel, into
//! detail layers at scales of 1, 2, 4, 8… pixels plus a smooth residual. The noise level is
//! measured from the finest layer, by its median absolute deviation (MAD), which stars and
//! nebulae barely move. Each layer's coefficients are then shrunk toward zero by `threshold`
//! times the noise expected at that scale (soft thresholding), and the layers are added back.
//! Fine noise goes; structure, which is far above the noise at its scale, stays.
//!
//! In RGB the luminance and the colour differences (each channel minus the luminance) are
//! treated separately: `amount` applies to luminance and `color_amount` to colour, whose noise
//! is usually the more objectionable. The filter works on linear or stretched data.
//!
//! The learned method ([`DenoiseMethod::Learned`]) runs a trained network instead
//! ([`super::learned`]), on each colour channel apart; it was trained on linear data.

use serde::{Deserialize, Serialize};

use super::colour_channels;
use super::plane::{Plane, convolve, median_of};
use crate::Ctx;
use crate::image::Image;

/// How Noise Reduction removes the noise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DenoiseMethod {
    /// Multiscale wavelet thresholding (this module).
    #[default]
    Wavelet,
    /// The trained network loaded with [`super::learned::load`], on each colour channel apart;
    /// only `amount` applies. Without a loaded model the image is left as it is.
    Learned,
}

/// Noise Reduction parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NoiseReduction {
    /// Wavelet unless set (filters saved before the learned method read as wavelet).
    #[serde(default)]
    pub method: DenoiseMethod,
    /// 0–1: how far luminance noise is removed (with the learned method, all noise).
    pub amount: f32,
    /// 0.5–10: the shrink, in noise sigmas; higher removes more, and fainter detail with it.
    pub threshold: f32,
    /// 1–6: how many wavelet scales are treated (1: pixel-level noise only; 6: up to blotches of
    /// about 64 pixels). A fraction rounds to the nearest whole number.
    pub scales: f32,
    /// 0–1, RGB only: how far colour noise is removed.
    pub color_amount: f32,
}

impl Default for NoiseReduction {
    fn default() -> Self {
        NoiseReduction { method: DenoiseMethod::Wavelet, amount: 0.8, threshold: 3.0, scales: 4.0, color_amount: 1.0 }
    }
}

/// The B3-spline smoothing kernel of the starlet transform.
const B3: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];

/// Standard deviation of white noise of unit sigma in each starlet detail layer.
const NOISE_PER_SCALE: [f32; 6] = [0.889, 0.200, 0.086, 0.041, 0.020, 0.010];

/// `p` with its noise removed: `amount` (0–1) of the soft-thresholded wavelet layers.
pub(crate) fn denoise_plane(p: &Plane, scales: f32, threshold: f32, amount: f32) -> Plane {
    let amount = amount.clamp(0.0, 1.0);
    if amount <= 0.0 || amount.is_nan() {
        return p.clone();
    }
    let scales = if scales.is_finite() { scales.round().clamp(1.0, NOISE_PER_SCALE.len() as f32) as usize } else { 4 };
    let threshold = threshold.clamp(0.0, 20.0);
    let mut smooth = p.clone();
    let mut out = vec![0.0f32; p.data.len()];
    let mut sigma = 0.0f32;
    for (j, factor) in NOISE_PER_SCALE.iter().enumerate().take(scales) {
        let next = convolve(&smooth, &B3, 1 << j);
        if j == 0 {
            // The finest layer is almost all noise: its MAD over 0.6745 is the noise sigma there.
            let mad = median_of(smooth.data.iter().zip(&next.data).map(|(a, b)| (a - b).abs()));
            sigma = mad / 0.6745 / NOISE_PER_SCALE[0];
        }
        let t = threshold * sigma * factor;
        for ((o, a), b) in out.iter_mut().zip(&smooth.data).zip(&next.data) {
            let w = a - b;
            let shrunk = w.signum() * (w.abs() - t).max(0.0);
            *o += w - amount * (w - shrunk);
        }
        smooth = next;
    }
    out.iter_mut().zip(&smooth.data).for_each(|(o, s)| *o += s);
    Plane { w: p.w, h: p.h, data: out }
}

/// The whole of `src` with its noise reduced; `None` for unsupported colour models.
pub(crate) fn render(p: &NoiseReduction, src: &Image, ctx: &Ctx) -> Option<Image> {
    let cc = colour_channels(src, ctx)?;
    let mut out = src.clone();
    let n = src.ch;
    if p.method == DenoiseMethod::Learned {
        let model = super::learned::loaded(super::learned::ModelKind::NoiseReduction)?;
        for c in 0..cc {
            let clean = model.run(&Plane::channel(src, c), p.amount);
            out.data.chunks_exact_mut(n).zip(&clean.data).for_each(|(px, v)| px[c] = *v);
        }
        return Some(out);
    }
    if cc == 1 {
        let g = denoise_plane(&Plane::channel(src, 0), p.scales, p.threshold, p.amount);
        out.data.chunks_exact_mut(n).zip(&g.data).for_each(|(px, v)| px[0] = *v);
        return Some(out);
    }
    let lum = Plane::luminance(src, cc);
    let new_lum = denoise_plane(&lum, p.scales, p.threshold, p.amount);
    for c in 0..3 {
        let diff = Plane {
            w: lum.w,
            h: lum.h,
            data: src.data.chunks_exact(n).zip(&lum.data).map(|(px, l)| if px[c].is_finite() { px[c] - l } else { 0.0 }).collect(),
        };
        let new_diff = denoise_plane(&diff, p.scales, p.threshold, p.color_amount);
        for (i, px) in out.data.chunks_exact_mut(n).enumerate() {
            px[c] = new_lum.data[i] + new_diff.data[i];
        }
    }
    Some(out)
}
