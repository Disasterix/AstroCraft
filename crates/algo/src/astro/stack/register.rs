//! Alignment by star triangles, after the triangle-matching approach of Groth (1986, AJ 91,
//! 1244) and Valdes et al. (1995, PASP 107, 1119).
//!
//! 1. Each bright star and its nearest neighbours form triangles. A triangle's shape, the
//!    ratios of its sides, doesn't change under shift, rotation or scale, so the same triangle
//!    has the same shape in both frames.
//! 2. Triangles of the reference and of the frame with nearly the same shape are paired; each
//!    pair proposes three star correspondences.
//! 3. Each proposal gives a similarity transform, which is scored by how many reference stars
//!    it carries onto a frame star (a random sample consensus over the proposals). The best one
//!    wins: wrong pairings agree with few stars, the right one with most.
//! 4. The winner's matches are refitted with the requested transform kind, by least squares,
//!    re-matching stars a few times.

use super::stars::Star;
use super::transform::{Transform, TransformKind, fit};

/// How a frame lines up with the reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Alignment {
    /// Reference coordinates to frame coordinates.
    pub transform: Transform,
    /// Stars matched between the frames.
    pub matched: usize,
    /// Root mean square distance of the matched stars after the fit, in pixels.
    pub rms: f64,
}

/// Stars used to build triangles (the brightest).
const TRIANGLE_STARS: usize = 50;
/// Each star's triangle partners: its nearest neighbours.
const NEIGHBOURS: usize = 5;
/// Stars used to score and refine a proposal.
const SCORE_STARS: usize = 300;
/// Largest difference of triangle shapes that still pairs them.
const SHAPE_TOLERANCE: f64 = 0.01;
/// Proposals tried, best shape matches first.
const PROPOSALS: usize = 4000;

/// A triangle: its star indices, ordered by the length of the opposite side (shortest first),
/// and its shape (shortest / longest, middle / longest side).
#[derive(Clone, Copy, Debug)]
struct Triangle {
    stars: [usize; 3],
    shape: (f64, f64),
}

fn dist(a: &Star, b: &Star) -> f64 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt()
}

/// The triangles among `stars` (each star with pairs of its nearest neighbours).
fn triangles(stars: &[Star]) -> Vec<Triangle> {
    let n = stars.len();
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for i in 0..n {
        let mut near: Vec<usize> = (0..n).filter(|&j| j != i).collect();
        near.sort_by(|&a, &b| dist(&stars[i], &stars[a]).total_cmp(&dist(&stars[i], &stars[b])));
        near.truncate(NEIGHBOURS);
        for a in 0..near.len() {
            for b in a + 1..near.len() {
                let mut key = [i, near[a], near[b]];
                key.sort_unstable();
                if !seen.insert(key) {
                    continue;
                }
                let [p, q, r] = key;
                // Side opposite each vertex.
                let mut sides = [(dist(&stars[q], &stars[r]), p), (dist(&stars[p], &stars[r]), q), (dist(&stars[p], &stars[q]), r)];
                sides.sort_by(|a, b| a.0.total_cmp(&b.0));
                let longest = sides[2].0;
                // Too small or too thin to have a reliable shape.
                if longest < 10.0 || sides[0].0 / longest < 0.1 {
                    continue;
                }
                out.push(Triangle { stars: [sides[0].1, sides[1].1, sides[2].1], shape: (sides[0].0 / longest, sides[1].0 / longest) });
            }
        }
    }
    out
}

/// Frame stars sorted by x, for quick nearest-star lookups.
struct Index<'a> {
    stars: &'a [Star],
    by_x: Vec<usize>,
}

impl<'a> Index<'a> {
    fn new(stars: &'a [Star]) -> Self {
        let mut by_x: Vec<usize> = (0..stars.len()).collect();
        by_x.sort_by(|&a, &b| stars[a].x.total_cmp(&stars[b].x));
        Index { stars, by_x }
    }

    /// The star nearest `(x, y)` within `tol` pixels, with its distance.
    fn nearest(&self, x: f64, y: f64, tol: f64) -> Option<(usize, f64)> {
        let start = self.by_x.partition_point(|&i| self.stars[i].x < x - tol);
        let mut best: Option<(usize, f64)> = None;
        for &i in &self.by_x[start..] {
            let s = &self.stars[i];
            if s.x > x + tol {
                break;
            }
            let d = ((s.x - x).powi(2) + (s.y - y).powi(2)).sqrt();
            if d <= tol && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        best
    }
}

/// The reference stars `t` carries onto a frame star, as (reference, frame, distance).
fn matches(t: &Transform, reference: &[Star], frame: &Index, tol: f64) -> Vec<(usize, usize, f64)> {
    let mut used = vec![false; frame.stars.len()];
    let mut out = Vec::new();
    for (i, s) in reference.iter().enumerate() {
        if let Some((x, y)) = t.apply(s.x, s.y)
            && let Some((j, d)) = frame.nearest(x, y, tol)
            && !used[j]
        {
            used[j] = true;
            out.push((i, j, d));
        }
    }
    out
}

/// How `frame` lines up with `reference` (both brightest first); `None` when too few stars
/// agree. `tolerance` is the largest distance, in pixels, at which two stars still match.
pub fn align(reference: &[Star], frame: &[Star], kind: TransformKind, tolerance: f64) -> Option<Alignment> {
    let tol = tolerance.clamp(0.5, 20.0);
    let ref_tri = triangles(&reference[..reference.len().min(TRIANGLE_STARS)]);
    let frame_tri = triangles(&frame[..frame.len().min(TRIANGLE_STARS)]);
    if ref_tri.is_empty() || frame_tri.is_empty() {
        return None;
    }
    // Pair triangles of nearly the same shape, closest shapes first.
    let mut sorted = ref_tri.clone();
    sorted.sort_by(|a, b| a.shape.0.total_cmp(&b.shape.0));
    let mut pairs = Vec::new();
    for f in &frame_tri {
        let start = sorted.partition_point(|r| r.shape.0 < f.shape.0 - SHAPE_TOLERANCE);
        for r in &sorted[start..] {
            if r.shape.0 > f.shape.0 + SHAPE_TOLERANCE {
                break;
            }
            let d = (r.shape.0 - f.shape.0).hypot(r.shape.1 - f.shape.1);
            if d < SHAPE_TOLERANCE {
                pairs.push((d, *r, *f));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    pairs.truncate(PROPOSALS);

    let score_ref = &reference[..reference.len().min(SCORE_STARS)];
    let score_frame = &frame[..frame.len().min(SCORE_STARS)];
    let index = Index::new(score_frame);
    let mut best: Option<(usize, Transform)> = None;
    for (_, r, f) in &pairs {
        let from: Vec<(f64, f64)> = r.stars.iter().map(|&i| (reference[i].x, reference[i].y)).collect();
        let to: Vec<(f64, f64)> = f.stars.iter().map(|&i| (frame[i].x, frame[i].y)).collect();
        let Some(t) = fit(TransformKind::Similarity, &from, &to) else { continue };
        let count = matches(&t, score_ref, &index, tol).len();
        if best.as_ref().is_none_or(|(c, _)| count > *c) {
            best = Some((count, t));
        }
    }
    let (count, mut t) = best?;
    // Chance agreements among unrelated stars stay a few; a real alignment matches a good share.
    let share = (score_ref.len().min(score_frame.len()) as f64 * 0.2).ceil() as usize;
    let needed = (kind.min_points() + 3).max(6).max(share);
    if count < needed {
        return None;
    }
    // Refine with the requested kind on every match, re-matching as the fit improves.
    let mut found = matches(&t, score_ref, &index, tol);
    for _ in 0..3 {
        let from: Vec<(f64, f64)> = found.iter().map(|&(i, _, _)| (score_ref[i].x, score_ref[i].y)).collect();
        let to: Vec<(f64, f64)> = found.iter().map(|&(_, j, _)| (score_frame[j].x, score_frame[j].y)).collect();
        t = fit(kind, &from, &to).unwrap_or(t);
        found = matches(&t, score_ref, &index, tol);
    }
    if found.len() < needed {
        return None;
    }
    let rms = (found.iter().map(|&(_, _, d)| d * d).sum::<f64>() / found.len() as f64).sqrt();
    Some(Alignment { transform: t, matched: found.len(), rms })
}
