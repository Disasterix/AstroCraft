//! Star detection: positions, brightness and sizes of the stars of one frame, for alignment and
//! frame quality.
//!
//! The frame is smoothed slightly (against single-pixel noise), and its sky level and noise are
//! measured by median and MAD. A star is a local maximum of the smoothed frame that is the
//! brightest pixel within [`ISOLATION`] pixels, at least `sigma` noise levels above the sky, not
//! clipped (no flat top), and spread into at least three of its four edge neighbours: bright hot
//! pixels and cosmic-ray hits survive the smoothing but not that test. Its position is the
//! intensity-weighted centroid of the unsmoothed frame around it (sub-pixel, from pixels clearly
//! above the noise), its flux the sum above the sky, and its FWHM comes from the area above half
//! its peak.

use super::super::plane::{Plane, convolve, gaussian, median_of};

/// One detected star.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Star {
    pub x: f64,
    pub y: f64,
    /// Sum above the sky in the measuring window.
    pub flux: f64,
    /// Full width at half maximum, in pixels.
    pub fwhm: f32,
}

/// A frame's stars with its sky level and noise.
#[derive(Clone, Debug, Default)]
pub struct StarField {
    /// Brightest first.
    pub stars: Vec<Star>,
    pub sky: f32,
    /// Robust noise sigma of the sky (1.4826 · MAD).
    pub noise: f32,
}

impl StarField {
    /// The median FWHM of the stars; `None` without stars.
    pub fn median_fwhm(&self) -> Option<f32> {
        (!self.stars.is_empty()).then(|| median_of(self.stars.iter().map(|s| s.fwhm)))
    }
}

/// Half-size of the window a star is measured in.
const WINDOW: usize = 6;
/// A star must be the brightest pixel this far around.
const ISOLATION: usize = 4;
/// The share of the peak (above the sky) that at least three edge neighbours of a star reach.
const SHOULDER: f32 = 0.15;

/// The stars of `p` at least `sigma` noise levels above the sky, at most `max` of them,
/// brightest first.
pub fn detect(p: &Plane, sigma: f32, max: usize) -> StarField {
    let (w, h) = (p.w, p.h);
    let sky = median_of(p.data.iter().copied());
    let noise = 1.4826 * median_of(p.data.iter().map(|v| (v - sky).abs()));
    let mut field = StarField { stars: Vec::new(), sky, noise };
    let margin = WINDOW.max(ISOLATION) + 1;
    if w <= 2 * margin || h <= 2 * margin {
        return field;
    }
    let smooth = convolve(p, &gaussian(1.5), 1);
    // The smoothed frame's own noise is lower; measure it the same way.
    let s_sky = median_of(smooth.data.iter().copied());
    let s_noise = 1.4826 * median_of(smooth.data.iter().map(|v| (v - s_sky).abs()));
    let floor = s_sky + sigma.max(1.0) * s_noise.max(1e-7);
    let at = |x: usize, y: usize| smooth.data[y * w + x];
    let raw = |x: usize, y: usize| p.data[y * w + x];
    let mut candidates = Vec::new();
    for y in margin..h - margin {
        for x in margin..w - margin {
            let v = at(x, y);
            if v <= floor || at(x - 1, y) > v || at(x + 1, y) > v || at(x, y - 1) > v || at(x, y + 1) > v {
                continue;
            }
            let brightest = (y - ISOLATION..=y + ISOLATION)
                .all(|yy| (x - ISOLATION..=x + ISOLATION).all(|xx| at(xx, yy) < v || (at(xx, yy) == v && (yy, xx) >= (y, x))));
            if brightest {
                candidates.push((v, x, y));
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    // The clip level: a flat top at the brightest values the frame reaches.
    let top = p.data.iter().copied().filter(|v| v.is_finite()).fold(f32::MIN, f32::max);
    for (_, x, y) in candidates {
        if field.stars.len() >= max {
            break;
        }
        let peak = raw(x, y);
        let near_top = (y - 1..=y + 1).flat_map(|yy| (x - 1..=x + 1).map(move |xx| (xx, yy))).filter(|&(xx, yy)| raw(xx, yy) >= 0.995 * top).count();
        if near_top >= 2 {
            continue; // clipped
        }
        // Only pixels clearly above the noise weigh in, so noise doesn't pull the centroid.
        let level = sky + 2.0 * noise;
        let (mut sum, mut sx, mut sy, mut flux) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for yy in y - WINDOW..=y + WINDOW {
            for xx in x - WINDOW..=x + WINDOW {
                let r = raw(xx, yy);
                flux += f64::from((r - sky).max(0.0));
                let v = f64::from((r - level).max(0.0));
                sum += v;
                sx += v * xx as f64;
                sy += v * yy as f64;
            }
        }
        if sum <= 0.0 || peak <= level {
            continue;
        }
        // A star spreads into its neighbours: even at 1.5 pixels FWHM each edge neighbour keeps
        // about 30 % of the peak. A hot pixel keeps none, a cosmic-ray streak at most two.
        let shoulder = sky + SHOULDER * (peak - sky);
        let spread = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)].iter().filter(|&&(xx, yy)| raw(xx, yy) >= shoulder).count();
        if spread < 3 {
            continue;
        }
        let (cx, cy) = (sx / sum, sy / sum);
        // FWHM from the area above half the peak: π (FWHM / 2)² for a round profile. Noise
        // barely moves that count, unlike a second moment.
        let half = sky + 0.5 * (peak - sky);
        let area = (y - WINDOW..=y + WINDOW).flat_map(|yy| (x - WINDOW..=x + WINDOW).map(move |xx| (xx, yy))).filter(|&(xx, yy)| raw(xx, yy) >= half).count();
        let fwhm = 2.0 * (area as f32 / std::f32::consts::PI).sqrt();
        field.stars.push(Star { x: cx, y: cy, flux, fwhm });
    }
    field
}

/// How stretched the stars of `field` (detected in `p`) are, as the median over its brightest
/// 200 of 1 − minor / major axis of each star: about 0 for round stars, toward 1 for lines
/// (trailing from tracking errors or wind, or tilted optics). The axes come from the second
/// moments of the whole star above the sky (pixels clearly above the noise, within a round
/// aperture of 1.5 FWHM): a star only two pixels wide still spreads over a dozen pixels that way,
/// where its core alone would look lopsided depending on where it falls on the pixel grid.
/// `None` without stars.
pub fn elongation(p: &Plane, field: &StarField) -> Option<f32> {
    let (w, h) = (p.w, p.h);
    let floor = field.sky + 3.0 * field.noise.max(1e-7);
    let values: Vec<f32> = field
        .stars
        .iter()
        .take(200)
        .filter_map(|s| {
            let (x, y) = (s.x.round() as usize, s.y.round() as usize);
            if x < WINDOW || y < WINDOW || x + WINDOW >= w || y + WINDOW >= h {
                return None;
            }
            let radius = f64::from((1.5 * s.fwhm).clamp(2.5, WINDOW as f32));
            let (mut m, mut mx, mut my) = (0.0f64, 0.0f64, 0.0f64);
            let (mut mxx, mut myy, mut mxy) = (0.0f64, 0.0f64, 0.0f64);
            for yy in y - WINDOW..=y + WINDOW {
                for xx in x - WINDOW..=x + WINDOW {
                    let (fx, fy) = (xx as f64, yy as f64);
                    if (fx - s.x).hypot(fy - s.y) > radius {
                        continue;
                    }
                    let v = p.data[yy * w + xx];
                    if v <= floor {
                        continue;
                    }
                    let v = f64::from(v - field.sky);
                    m += v;
                    mx += v * fx;
                    my += v * fy;
                    mxx += v * fx * fx;
                    myy += v * fy * fy;
                    mxy += v * fx * fy;
                }
            }
            if m <= 0.0 {
                return None;
            }
            let (cx, cy) = (mx / m, my / m);
            // Central second moments, plus 1/12 pixel² for each pixel's own extent.
            let (a, b, c) = (mxx / m - cx * cx + 1.0 / 12.0, myy / m - cy * cy + 1.0 / 12.0, mxy / m - cx * cy);
            let root = (((a - b) / 2.0).powi(2) + c * c).sqrt();
            let (major, minor) = ((a + b) / 2.0 + root, ((a + b) / 2.0 - root).max(0.0));
            (major > 0.0).then(|| (1.0 - (minor / major).sqrt()) as f32)
        })
        .collect();
    (!values.is_empty()).then(|| median_of(values.into_iter()))
}
