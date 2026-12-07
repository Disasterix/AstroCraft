//! Single-channel float planes and the filters Deconvolution and Noise Reduction build on:
//! separable convolution with clamped edges (also with holes, for the à trous wavelet
//! transform), Gaussian kernels and a sampled median.

use super::par::for_chunks;
use super::stats::luminance;
use crate::image::Image;

/// One channel of an image, row by row.
#[derive(Clone, Debug)]
pub struct Plane {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl Plane {
    /// Channel `c` of the whole of `src` (non-finite samples read as 0).
    pub(crate) fn channel(src: &Image, c: usize) -> Plane {
        let data = src.data.chunks_exact(src.ch).map(|px| finite(px[c])).collect();
        Plane { w: src.rect.width() as usize, h: src.rect.height() as usize, data }
    }

    /// Rec. 709 luminance of the whole of `src` (the grey value with one colour channel).
    pub(crate) fn luminance(src: &Image, cc: usize) -> Plane {
        let data = src.data.chunks_exact(src.ch).map(|px| finite(luminance(px, cc))).collect();
        Plane { w: src.rect.width() as usize, h: src.rect.height() as usize, data }
    }

    /// A plane of the same size from `f(i)` for every sample index.
    pub(crate) fn with_fn(&self, f: impl Fn(usize) -> f32 + Sync) -> Plane {
        let mut data = vec![0.0; self.data.len()];
        for_chunks(&mut data, 4096, |k, chunk| chunk.iter_mut().enumerate().for_each(|(i, v)| *v = f(k * 4096 + i)));
        Plane { w: self.w, h: self.h, data }
    }
}

fn finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// `p` convolved with the symmetric 1-D kernel `k` along both axes, its taps `step` pixels
/// apart (1 for an ordinary convolution; 2^j for scale j of the à trous transform). Edges repeat
/// the nearest pixel.
pub(crate) fn convolve(p: &Plane, k: &[f32], step: usize) -> Plane {
    let (w, h) = (p.w, p.h);
    if w == 0 || h == 0 {
        return p.clone();
    }
    let r = (k.len() / 2) as isize;
    let offset = |i: usize| (i as isize - r) * step as isize;
    let mut tmp = vec![0.0f32; w * h];
    for_chunks(&mut tmp, w, |y, row| {
        let src = &p.data[y * w..(y + 1) * w];
        for (x, out) in row.iter_mut().enumerate() {
            let mut s = 0.0;
            for (i, kv) in k.iter().enumerate() {
                let xx = (x as isize + offset(i)).clamp(0, w as isize - 1) as usize;
                s += kv * src[xx];
            }
            *out = s;
        }
    });
    let mut out = vec![0.0f32; w * h];
    for_chunks(&mut out, w, |y, row| {
        for (i, kv) in k.iter().enumerate() {
            let yy = (y as isize + offset(i)).clamp(0, h as isize - 1) as usize;
            let src = &tmp[yy * w..(yy + 1) * w];
            row.iter_mut().zip(src).for_each(|(o, s)| *o += kv * s);
        }
    });
    Plane { w, h, data: out }
}

/// A normalized Gaussian kernel for `fwhm` pixels, out to three sigma (at least one tap each
/// side, at most 64).
pub(crate) fn gaussian(fwhm: f32) -> Vec<f32> {
    let sigma = (fwhm / 2.354_82).max(0.1);
    let r = ((3.0 * sigma).ceil() as usize).clamp(1, 64);
    let mut k: Vec<f32> = (0..=2 * r).map(|i| (-((i as f32 - r as f32).powi(2)) / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= sum);
    k
}

/// The median of `values`, from at most about a million evenly spaced samples; 0 when empty.
pub(crate) fn median_of(values: impl ExactSizeIterator<Item = f32>) -> f32 {
    let n = values.len();
    let stride = (n / 1_000_000).max(1);
    let mut v: Vec<f32> = values.step_by(stride).filter(|v| v.is_finite()).collect();
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, f32::total_cmp).1
}
