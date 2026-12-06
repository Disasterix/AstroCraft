//! Robust whole-image statistics (median and median absolute deviation by histogram), shared by
//! the astro filters that adapt to the image: Stretch's automatic black point and midtones, and
//! the statistics functions of Pixel Expression.

use photocraft_geom::Rect;

use crate::image::Image;

/// Histogram resolution for the median and MAD: 2^16 bins between the sample minimum and
/// maximum, so the error is below 1/65536 of the data range (finer than a 16-bit level).
const BINS: usize = 1 << 16;

/// Statistics of one sample stream.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub count: usize,
    pub mean: f32,
    pub median: f32,
    /// Median absolute deviation from the median (raw: multiply by 1.4826 for a Gaussian σ).
    pub mad: f32,
    /// Standard deviation.
    pub sdev: f32,
    pub min: f32,
    pub max: f32,
}

/// Which value of a pixel the statistics are taken over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// A sample channel (colour or alpha) by index.
    Channel(usize),
    /// Rec. 709 luminance of the colour channels (the grey value in a Grayscale image).
    Luminance,
}

/// Rec. 709 luminance of the first `cc` samples of `px` (the value itself for one channel).
#[inline]
pub(crate) fn luminance(px: &[f32], cc: usize) -> f32 {
    if cc >= 3 { 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2] } else { px.first().copied().unwrap_or(0.0) }
}

/// Calls `f` with the value `source` selects from every pixel of `region` (inside `src`) that has
/// coverage. Non-finite samples are skipped.
fn each(src: &Image, region: Rect, alpha: bool, cc: usize, source: Source, mut f: impl FnMut(f32)) {
    let region = region.intersect(&src.rect);
    if region.is_empty() {
        return;
    }
    let n = src.ch;
    for y in region.y0..region.y1 {
        let row = src.row(Rect::new(region.x0, y, region.x1, y + 1));
        for px in row.chunks_exact(n) {
            if alpha && px[n - 1] <= 0.0 {
                continue;
            }
            let v = match source {
                Source::Channel(c) => px.get(c).copied().unwrap_or(0.0),
                Source::Luminance => luminance(px, cc),
            };
            if v.is_finite() {
                f(v);
            }
        }
    }
}

/// The value at rank `rank` (0-based) of a histogram over `[lo, hi]`, interpolated inside its bin.
fn histogram_rank(hist: &[u32], lo: f64, hi: f64, rank: f64) -> f64 {
    let width = (hi - lo) / hist.len() as f64;
    let mut seen = 0.0;
    for (i, &count) in hist.iter().enumerate() {
        let c = f64::from(count);
        if c > 0.0 && seen + c > rank {
            return lo + (i as f64 + (rank - seen + 0.5) / c) * width;
        }
        seen += c;
    }
    hi
}

/// Bin of `v` in a histogram of `bins` bins over `[lo, lo + span]`.
#[inline]
fn bin(v: f64, lo: f64, span: f64) -> usize {
    if span <= 0.0 { 0 } else { (((v - lo) / span) * BINS as f64).clamp(0.0, (BINS - 1) as f64) as usize }
}

/// Statistics of `source` over the covered pixels of `region`. `cc` is the number of colour
/// channels, `alpha` whether the last sample is alpha. Zero counts give all-zero statistics.
pub fn of(src: &Image, region: Rect, alpha: bool, cc: usize, source: Source) -> Stats {
    let (mut count, mut sum, mut sum2) = (0usize, 0.0f64, 0.0f64);
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    each(src, region, alpha, cc, source, |v| {
        let v = f64::from(v);
        count += 1;
        sum += v;
        sum2 += v * v;
        min = min.min(v);
        max = max.max(v);
    });
    if count == 0 {
        return Stats::default();
    }
    let mean = sum / count as f64;
    let sdev = (sum2 / count as f64 - mean * mean).max(0.0).sqrt();
    let span = max - min;
    let mid = (count as f64 - 1.0) / 2.0;
    let mut hist = vec![0u32; BINS];
    each(src, region, alpha, cc, source, |v| hist[bin(f64::from(v), min, span)] += 1);
    let median = if span > 0.0 { histogram_rank(&hist, min, max, mid).clamp(min, max) } else { min };
    // Deviations from the median lie in [0, max deviation].
    let dev_span = (max - median).max(median - min);
    hist.fill(0);
    each(src, region, alpha, cc, source, |v| hist[bin((f64::from(v) - median).abs(), 0.0, dev_span)] += 1);
    let mad = if dev_span > 0.0 { histogram_rank(&hist, 0.0, dev_span, mid).clamp(0.0, dev_span) } else { 0.0 };
    Stats { count, mean: mean as f32, median: median as f32, mad: mad as f32, sdev: sdev as f32, min: min as f32, max: max as f32 }
}

/// Median of a small sample set, reordering it (NaN-free input). `None` when empty.
pub(crate) fn median_in_place(v: &mut [f32]) -> Option<f32> {
    if v.is_empty() {
        return None;
    }
    let mid = v.len() / 2;
    let (_, m, _) = v.select_nth_unstable_by(mid, f32::total_cmp);
    let upper = *m;
    if v.len() % 2 == 1 {
        return Some(upper);
    }
    let lower = v[..mid].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    Some((lower + upper) * 0.5)
}

/// Median and raw MAD of a small sample set (reorders it). `None` when empty.
pub(crate) fn median_mad(v: &mut [f32]) -> Option<(f32, f32)> {
    let med = median_in_place(v)?;
    let mut dev: Vec<f32> = v.iter().map(|x| (x - med).abs()).collect();
    let mad = median_in_place(&mut dev)?;
    Some((med, mad))
}
