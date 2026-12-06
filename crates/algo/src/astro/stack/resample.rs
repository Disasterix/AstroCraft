//! Resampling a frame onto the output grid through its alignment.
//!
//! Each output pixel is mapped into the frame and the frame is interpolated there: nearest
//! pixel, bilinear (2×2), bicubic (4×4, the Keys kernel with a = −0.5) or Lanczos-3 (6×6, a
//! windowed sinc). Bicubic and Lanczos keep detail best but ring around sharp stars; with
//! `clamp`, a result is kept within the range of the four nearest frame pixels, which removes
//! the dark and bright rings. Output pixels that fall outside the frame are NaN: "no data".

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::Grid;
use super::super::plane::Plane;
use super::transform::Transform;

/// The interpolation kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum Interpolation {
    Nearest,
    Bilinear,
    Bicubic,
    #[default]
    Lanczos3,
}

impl Interpolation {
    fn radius(self) -> i64 {
        match self {
            Interpolation::Nearest | Interpolation::Bilinear => 1,
            Interpolation::Bicubic => 2,
            Interpolation::Lanczos3 => 3,
        }
    }

    fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            Interpolation::Nearest => f64::from(u8::from(x < 0.5)),
            Interpolation::Bilinear => (1.0 - x).max(0.0),
            Interpolation::Bicubic => {
                let a = -0.5;
                if x < 1.0 {
                    (a + 2.0) * x.powi(3) - (a + 3.0) * x * x + 1.0
                } else if x < 2.0 {
                    a * x.powi(3) - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a
                } else {
                    0.0
                }
            }
            Interpolation::Lanczos3 => {
                if x < 1e-9 {
                    1.0
                } else if x < 3.0 {
                    let px = std::f64::consts::PI * x;
                    3.0 * px.sin() * (px / 3.0).sin() / (px * px)
                } else {
                    0.0
                }
            }
        }
    }
}

/// `src` resampled onto `grid`; `to_src` maps reference coordinates into `src`.
pub fn warp(src: &Plane, to_src: &Transform, grid: Grid, kernel: Interpolation, clamp: bool) -> Plane {
    let Grid { x0, y0, w, h } = grid;
    let mut data = vec![f32::NAN; w * h];
    let (sw, sh) = (src.w as i64, src.h as i64);
    if sw == 0 || sh == 0 {
        return Plane { w, h, data };
    }
    let r = kernel.radius();
    let at = |x: i64, y: i64| src.data[(y.clamp(0, sh - 1) * sw + x.clamp(0, sw - 1)) as usize];
    data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            let Some((u, v)) = to_src.apply(x0 + x as f64, y0 + y as f64) else { continue };
            if !(u >= -0.5 && v >= -0.5 && u <= sw as f64 - 0.5 && v <= sh as f64 - 0.5) {
                continue;
            }
            let value = if kernel == Interpolation::Nearest {
                f64::from(at(u.round() as i64, v.round() as i64))
            } else {
                let (fu, fv) = (u.floor() as i64, v.floor() as i64);
                let (mut sum, mut wsum) = (0.0f64, 0.0f64);
                for yy in fv - r + 1..=fv + r {
                    let wy = kernel.weight(v - yy as f64);
                    if wy == 0.0 {
                        continue;
                    }
                    for xx in fu - r + 1..=fu + r {
                        let wgt = wy * kernel.weight(u - xx as f64);
                        sum += wgt * f64::from(at(xx, yy));
                        wsum += wgt;
                    }
                }
                let mut v2 = if wsum.abs() > 1e-12 { sum / wsum } else { f64::from(at(fu, fv)) };
                if clamp {
                    let near = [at(fu, fv), at(fu + 1, fv), at(fu, fv + 1), at(fu + 1, fv + 1)].map(f64::from);
                    let lo = near.iter().copied().fold(f64::MAX, f64::min);
                    let hi = near.iter().copied().fold(f64::MIN, f64::max);
                    v2 = v2.clamp(lo, hi);
                }
                v2
            };
            *out = value as f32;
        }
    });
    Plane { w, h, data }
}
