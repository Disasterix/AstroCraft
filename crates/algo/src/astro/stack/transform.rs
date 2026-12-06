//! Plane transforms between frames, as 3×3 matrices in homogeneous coordinates, and their
//! least-squares fits to matched star positions.
//!
//! * **Similarity**: shift, rotation and one scale (4 parameters). Right for frames from one
//!   telescope and camera.
//! * **Affine**: adds shear and separate scales (6 parameters), for small optical differences.
//! * **Projective**: adds perspective (8 parameters), for wide fields or different optics.
//!
//! Coordinates are centred and scaled before fitting, which keeps the equations well
//! conditioned for frames of any size.

use serde::{Deserialize, Serialize};

/// Which family of transform alignment fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum TransformKind {
    Similarity,
    #[default]
    Affine,
    Projective,
}

impl TransformKind {
    /// The fewest point pairs that determine a transform of this kind.
    pub fn min_points(self) -> usize {
        match self {
            TransformKind::Similarity => 2,
            TransformKind::Affine => 3,
            TransformKind::Projective => 4,
        }
    }
}

/// A plane transform: `(x, y) ↦ (m0 x + m1 y + m2, m3 x + m4 y + m5) / (m6 x + m7 y + m8)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub m: [f64; 9],
}

impl Transform {
    pub const IDENTITY: Transform = Transform { m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] };

    /// The image of `(x, y)`; `None` behind the projective horizon.
    #[inline]
    pub fn apply(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let m = &self.m;
        let d = m[6] * x + m[7] * y + m[8];
        if d.abs() < 1e-12 {
            return None;
        }
        Some(((m[0] * x + m[1] * y + m[2]) / d, (m[3] * x + m[4] * y + m[5]) / d))
    }

    /// `self` after `other`: `(self ∘ other)(p) = self(other(p))`.
    pub fn compose(&self, other: &Transform) -> Transform {
        let (a, b) = (&self.m, &other.m);
        let mut m = [0.0; 9];
        for r in 0..3 {
            for c in 0..3 {
                m[r * 3 + c] = (0..3).map(|k| a[r * 3 + k] * b[k * 3 + c]).sum();
            }
        }
        Transform { m }
    }

    /// The inverse transform; `None` when singular.
    pub fn inverse(&self) -> Option<Transform> {
        let m = &self.m;
        let c = [
            m[4] * m[8] - m[5] * m[7],
            m[2] * m[7] - m[1] * m[8],
            m[1] * m[5] - m[2] * m[4],
            m[5] * m[6] - m[3] * m[8],
            m[0] * m[8] - m[2] * m[6],
            m[2] * m[3] - m[0] * m[5],
            m[3] * m[7] - m[4] * m[6],
            m[1] * m[6] - m[0] * m[7],
            m[0] * m[4] - m[1] * m[3],
        ];
        let det = m[0] * c[0] + m[1] * c[3] + m[2] * c[6];
        if det.abs() < 1e-15 || !det.is_finite() {
            return None;
        }
        Some(Transform { m: c.map(|v| v / det) })
    }

    /// A shift by `(dx, dy)`.
    pub fn translation(dx: f64, dy: f64) -> Transform {
        Transform { m: [1.0, 0.0, dx, 0.0, 1.0, dy, 0.0, 0.0, 1.0] }
    }

    /// A uniform scale about the origin.
    pub fn scale(s: f64) -> Transform {
        Transform { m: [s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 1.0] }
    }
}

/// Solves the square system `a · x = b` by Gaussian elimination with partial pivoting.
pub(crate) fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-14 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            for k in col..n {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let s: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row][row];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Least squares for rows `(coefficients, target)`: the normal equations, solved.
fn least_squares(rows: &[(Vec<f64>, f64)], n: usize) -> Option<Vec<f64>> {
    let mut ata = vec![vec![0.0; n]; n];
    let mut atb = vec![0.0; n];
    for (r, t) in rows {
        for i in 0..n {
            atb[i] += r[i] * t;
            for j in 0..n {
                ata[i][j] += r[i] * r[j];
            }
        }
    }
    solve(ata, atb)
}

/// The centring and scaling that maps `points` to mean 0 and mean distance √2.
fn normalizer(points: impl Iterator<Item = (f64, f64)> + Clone) -> Transform {
    let n = points.clone().count().max(1) as f64;
    let (mx, my) = points.clone().fold((0.0, 0.0), |(a, b), (x, y)| (a + x / n, b + y / n));
    let d = points.map(|(x, y)| ((x - mx).powi(2) + (y - my).powi(2)).sqrt()).sum::<f64>() / n;
    let s = if d > 1e-12 { std::f64::consts::SQRT_2 / d } else { 1.0 };
    Transform::scale(s).compose(&Transform::translation(-mx, -my))
}

/// The transform of `kind` that best maps each `from[i]` to `to[i]` (least squares); `None` with
/// too few pairs or a degenerate configuration.
pub fn fit(kind: TransformKind, from: &[(f64, f64)], to: &[(f64, f64)]) -> Option<Transform> {
    if from.len() != to.len() || from.len() < kind.min_points() {
        return None;
    }
    let nf = normalizer(from.iter().copied());
    let nt = normalizer(to.iter().copied());
    let pairs: Vec<((f64, f64), (f64, f64))> = from.iter().zip(to).filter_map(|(&f, &t)| Some((nf.apply(f.0, f.1)?, nt.apply(t.0, t.1)?))).collect();
    let m = match kind {
        TransformKind::Similarity => {
            // x' = a x − b y + c, y' = b x + a y + d
            let rows: Vec<(Vec<f64>, f64)> =
                pairs.iter().flat_map(|&((x, y), (u, v))| [(vec![x, -y, 1.0, 0.0], u), (vec![y, x, 0.0, 1.0], v)]).collect();
            let p = least_squares(&rows, 4)?;
            [p[0], -p[1], p[2], p[1], p[0], p[3], 0.0, 0.0, 1.0]
        }
        TransformKind::Affine => {
            let rows_x: Vec<(Vec<f64>, f64)> = pairs.iter().map(|&((x, y), (u, _))| (vec![x, y, 1.0], u)).collect();
            let rows_y: Vec<(Vec<f64>, f64)> = pairs.iter().map(|&((x, y), (_, v))| (vec![x, y, 1.0], v)).collect();
            let (a, b) = (least_squares(&rows_x, 3)?, least_squares(&rows_y, 3)?);
            [a[0], a[1], a[2], b[0], b[1], b[2], 0.0, 0.0, 1.0]
        }
        TransformKind::Projective => {
            // u (g x + h y + 1) = a x + b y + c, likewise v: linear in the 8 unknowns.
            let rows: Vec<(Vec<f64>, f64)> = pairs
                .iter()
                .flat_map(|&((x, y), (u, v))| {
                    [(vec![x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u], u), (vec![0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v], v)]
                })
                .collect();
            let p = least_squares(&rows, 8)?;
            [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], 1.0]
        }
    };
    // Undo the normalizations: to = nt⁻¹ ∘ m ∘ nf.
    let t = nt.inverse()?.compose(&Transform { m }).compose(&nf);
    t.m.iter().all(|v| v.is_finite()).then_some(t)
}
