//! Combining aligned frames pixel by pixel: outlier rejection, then a weighted average or a
//! median of what is left.
//!
//! Each pixel position has one value per frame that covers it (already normalized to the
//! reference's level and scale, see [`Normalization`]). Rejection removes values that don't
//! belong to the sky there (satellite and aircraft trails, cosmic rays, hot pixels the
//! calibration missed):
//!
//! * **Sigma clipping**: values more than `low` (below) or `high` (above) standard deviations
//!   from the median are removed, and the test repeats until nothing more goes.
//! * **Winsorized sigma clipping**: the same, with the deviation measured after pulling extreme
//!   values in to 1.5 deviations (winsorizing), which a bright outlier then can't inflate. The
//!   most robust choice for 10 or more frames.
//! * **Linear-fit clipping**: the sorted values are fitted by a straight line, and values far
//!   from the line are removed; suited to many frames whose sky level drifted.
//! * **Percentile clipping**: values below `median · (1 − low)` or above `median · (1 + high)`
//!   are removed in one pass; for few frames.
//! * **Min/max**: the `low` lowest and `high` highest values are removed.
//!
//! At least two values always remain.

use serde::{Deserialize, Serialize};

/// How kept values are combined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum Combine {
    #[default]
    Average,
    Median,
}

/// The outlier rejection method.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum Rejection {
    None,
    MinMax,
    Percentile,
    Sigma,
    #[default]
    Winsorized,
    LinearFit,
}

/// How each frame is brought to the reference's level: `v · scale + offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum Normalization {
    None,
    /// Match the sky level (median) only.
    Additive,
    /// Match the sky level and the spread (median and MAD).
    #[default]
    Scaled,
    /// Match the sky level by multiplying.
    Multiplicative,
}

/// The per-pixel combination settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Integration {
    pub combine: Combine,
    pub rejection: Rejection,
    /// Sigmas (clipping methods), a fraction (percentile) or a count (min/max) below.
    pub low: f32,
    /// The same above.
    pub high: f32,
}

/// One frame's normalization and weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameScale {
    pub scale: f32,
    pub offset: f32,
    pub weight: f32,
}

impl FrameScale {
    /// The normalization that brings a frame of sky `median` and spread `mad` to the
    /// reference's `ref_median` and `ref_mad`.
    pub fn new(method: Normalization, median: f32, mad: f32, ref_median: f32, ref_mad: f32, weight: f32) -> FrameScale {
        let (scale, offset) = match method {
            Normalization::None => (1.0, 0.0),
            Normalization::Additive => (1.0, ref_median - median),
            Normalization::Scaled => {
                let s = if mad > 1e-9 { ref_mad / mad } else { 1.0 };
                (s, ref_median - median * s)
            }
            Normalization::Multiplicative => (if median.abs() > 1e-9 { ref_median / median } else { 1.0 }, 0.0),
        };
        FrameScale { scale, offset, weight }
    }
}

/// One combined pixel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Combined {
    pub value: f32,
    /// Values kept.
    pub kept: u16,
    /// Values rejected below and above.
    pub low: u16,
    pub high: u16,
    /// Sum of the kept values' weights.
    pub weight: f32,
}

fn median_sorted(v: &[(f32, f32)]) -> f32 {
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2].0
    } else {
        0.5 * (v[n / 2 - 1].0 + v[n / 2].0)
    }
}

fn deviation(v: &[(f32, f32)], centre: f32) -> f32 {
    (v.iter().map(|(x, _)| (x - centre).powi(2)).sum::<f32>() / v.len().max(1) as f32).sqrt()
}

/// Removes values outside `[lo, hi]` from sorted `v`; returns how many went below and above.
fn cut(v: &mut Vec<(f32, f32)>, lo: f32, hi: f32) -> (u16, u16) {
    let below = v.partition_point(|(x, _)| *x < lo);
    let above = v.len() - v.partition_point(|(x, _)| *x <= hi);
    // Keep at least two.
    if v.len() - below - above < 2 {
        return (0, 0);
    }
    v.truncate(v.len() - above);
    v.drain(..below);
    (below as u16, above as u16)
}

/// Combines one pixel's `(value, weight)` pairs; `values` is reordered and shortened.
pub fn combine_pixel(values: &mut Vec<(f32, f32)>, p: &Integration) -> Combined {
    values.retain(|(v, w)| v.is_finite() && w.is_finite() && *w > 0.0);
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut low, mut high) = (0u16, 0u16);
    let (kl, kh) = (p.low.max(0.0), p.high.max(0.0));
    match p.rejection {
        Rejection::None => {}
        Rejection::MinMax => {
            let (nl, nh) = (kl.round() as usize, kh.round() as usize);
            if values.len() >= nl + nh + 2 {
                values.truncate(values.len() - nh);
                values.drain(..nl);
                (low, high) = (nl as u16, nh as u16);
            }
        }
        Rejection::Percentile => {
            if values.len() >= 3 {
                let m = median_sorted(values);
                let (l, h) = cut(values, m - m.abs() * kl, m + m.abs() * kh);
                (low, high) = (l, h);
            }
        }
        Rejection::Sigma | Rejection::Winsorized => {
            for _ in 0..10 {
                if values.len() < 3 {
                    break;
                }
                let m = median_sorted(values);
                let mut sigma = deviation(values, m);
                if p.rejection == Rejection::Winsorized {
                    // Pull extremes in to 1.5 σ, measure again, until the deviation settles.
                    for _ in 0..5 {
                        let (lo, hi) = (m - 1.5 * sigma, m + 1.5 * sigma);
                        let clipped: Vec<(f32, f32)> = values.iter().map(|&(x, w)| (x.clamp(lo, hi), w)).collect();
                        let next = 1.134 * deviation(&clipped, m);
                        if (next - sigma).abs() <= 1e-4 * sigma.max(1e-12) {
                            sigma = next;
                            break;
                        }
                        sigma = next;
                    }
                }
                if sigma <= 0.0 {
                    break;
                }
                let (l, h) = cut(values, m - kl * sigma, m + kh * sigma);
                if l + h == 0 {
                    break;
                }
                (low, high) = (low + l, high + h);
            }
        }
        Rejection::LinearFit => {
            for _ in 0..10 {
                let n = values.len();
                if n < 4 {
                    break;
                }
                // Fit value = a + b·i over the sorted values.
                let nf = n as f32;
                let (si, sv) = ((nf - 1.0) * nf / 2.0, values.iter().map(|v| v.0).sum::<f32>());
                let sii = (0..n).map(|i| (i * i) as f32).sum::<f32>();
                let siv = values.iter().enumerate().map(|(i, v)| i as f32 * v.0).sum::<f32>();
                let den = nf * sii - si * si;
                if den.abs() < 1e-12 {
                    break;
                }
                let b = (nf * siv - si * sv) / den;
                let a = (sv - b * si) / nf;
                let sigma = values.iter().enumerate().map(|(i, v)| (v.0 - (a + b * i as f32)).abs()).sum::<f32>() / nf;
                if sigma <= 0.0 {
                    break;
                }
                // -1 below the line, 1 above, 0 kept.
                let side: Vec<i8> = values
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let line = a + b * i as f32;
                        if v.0 < line - kl * sigma {
                            -1
                        } else if v.0 > line + kh * sigma {
                            1
                        } else {
                            0
                        }
                    })
                    .collect();
                let (l, h) = (side.iter().filter(|s| **s < 0).count(), side.iter().filter(|s| **s > 0).count());
                if l + h == 0 || n - l - h < 2 {
                    break;
                }
                let mut it = side.iter();
                values.retain(|_| it.next() == Some(&0));
                (low, high) = (low + l as u16, high + h as u16);
            }
        }
    }
    if values.is_empty() {
        return Combined { value: f32::NAN, ..Combined::default() };
    }
    let weight: f32 = values.iter().map(|v| v.1).sum();
    let value = match p.combine {
        Combine::Average => values.iter().map(|(x, w)| x * w).sum::<f32>() / weight,
        Combine::Median => median_sorted(values),
    };
    Combined { value, kept: values.len() as u16, low, high, weight }
}
