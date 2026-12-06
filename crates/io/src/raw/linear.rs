//! Camera raw sensor data as linear colour planes, for measuring and stacking astronomical
//! frames: no white balance, colour conversion, tone curve or demosaicing. Each 2×2 Bayer cell
//! becomes one pixel (a "superpixel": its red, the mean of its greens, its blue), so the planes
//! are half the sensor's width and height and every value is a real measurement.

use photocraft_raw::Sensor;

use crate::IoError;

/// Linear planes of a raw file, in 0..1 of the sensor's white level (after the black level).
#[derive(Debug, Clone, PartialEq)]
pub struct LinearPlanes {
    pub width: usize,
    pub height: usize,
    /// Three planes (red, green, blue) for colour sensors, one for monochrome ones;
    /// each `width * height`, row-major.
    pub planes: Vec<Vec<f32>>,
    /// The share of sensor samples at or near the white level (clipped).
    pub clipped: f32,
    pub make: Option<String>,
    pub model: Option<String>,
}

/// The linear planes of the camera raw `bytes`. Fails for files `photocraft-raw` cannot decode,
/// and for colour filter arrays other than Bayer (X-Trans), which have no 2×2 cell.
pub fn linear_planes(bytes: &[u8]) -> Result<LinearPlanes, IoError> {
    let sensor = photocraft_raw::decode(bytes, &super::limits()).map_err(IoError::Raw)?;
    from_sensor(&sensor)
}

fn unsupported(why: &str) -> IoError {
    IoError::Unsupported(why.to_owned())
}

fn from_sensor(s: &Sensor) -> Result<LinearPlanes, IoError> {
    let crop = s.crop;
    let inside = crop.x.saturating_add(crop.width) <= s.width && crop.y.saturating_add(crop.height) <= s.height;
    if crop.is_empty() || !inside || s.sample_count() < s.width.saturating_mul(s.height).saturating_mul(s.samples) {
        return Err(unsupported("raw sensor data is smaller than its image area"));
    }
    let lin = |v: f32| match &s.linearization {
        Some(t) if !t.is_empty() => f32::from(t[(v.max(0.0) as usize).min(t.len() - 1)]),
        _ => v,
    };
    // Value at data coordinates (x, y), sample `c`: black-subtracted and scaled to 0..1.
    let value = |x: usize, y: usize, c: usize, clipped: &mut usize| -> f32 {
        let raw = lin(s.sample((y * s.width + x) * s.samples + c));
        let (ax, ay) = (x.saturating_sub(s.active.x), y.saturating_sub(s.active.y));
        let black = s.black.at(ax, ay, c, s.samples);
        let white = s.white[c.min(2)];
        if raw >= white * 0.98 {
            *clipped += 1;
        }
        let range = (white - black).max(1.0);
        ((raw - black) / range).clamp(0.0, 1.0)
    };
    let mut clipped = 0usize;
    let (planes, w, h, samples) = match (&s.cfa, s.samples) {
        (Some(cfa), 1) => {
            if !cfa.is_bayer() {
                return Err(unsupported("only Bayer colour filter arrays have 2×2 cells"));
            }
            let (w, h) = (crop.width / 2, crop.height / 2);
            let mut planes = vec![vec![0.0f32; w * h]; 3];
            for py in 0..h {
                for px in 0..w {
                    let (x0, y0) = (crop.x + 2 * px, crop.y + 2 * py);
                    let colours = cfa.phase(x0, y0);
                    let mut sum = [0.0f32; 3];
                    let mut count = [0u8; 3];
                    for (k, (dx, dy)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
                        let c = usize::from(colours[k].min(2));
                        sum[c] += value(x0 + dx, y0 + dy, 0, &mut clipped);
                        count[c] += 1;
                    }
                    for c in 0..3 {
                        planes[c][py * w + px] = sum[c] / f32::from(count[c].max(1));
                    }
                }
            }
            (planes, w, h, 4 * w * h)
        }
        (None, n @ (1 | 3)) => {
            let (w, h) = (crop.width, crop.height);
            let mut planes = vec![vec![0.0f32; w * h]; n];
            for y in 0..h {
                for x in 0..w {
                    for (c, plane) in planes.iter_mut().enumerate() {
                        plane[y * w + x] = value(crop.x + x, crop.y + y, c, &mut clipped);
                    }
                }
            }
            (planes, w, h, n * w * h)
        }
        _ => return Err(unsupported("unexpected raw sample layout")),
    };
    if w == 0 || h == 0 {
        return Err(unsupported("raw image area is too small"));
    }
    Ok(LinearPlanes { width: w, height: h, planes, clipped: clipped as f32 / samples.max(1) as f32, make: s.make.clone(), model: s.model.clone() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_raw::testgen::DngSpec;

    /// An RGGB mosaic of a scene whose red is `r`, greens `g` and blue `b` (of 65535), with one
    /// clipped 2×2 cell at the top left.
    fn mosaic(w: usize, h: usize, r: u16, g: u16, b: u16) -> Vec<u16> {
        let mut data: Vec<u16> = (0..w * h)
            .map(|i| match ((i % w) % 2, (i / w) % 2) {
                (0, 0) => r,
                (1, 1) => b,
                _ => g,
            })
            .collect();
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            data[y * w + x] = u16::MAX;
        }
        data
    }

    #[test]
    fn a_bayer_raw_becomes_half_size_linear_colour_planes() {
        let (w, h) = (16, 12);
        let mut spec = DngSpec::cfa(w, h, mosaic(w, h, 20_000, 10_000, 5_000));
        spec.black = vec![1000];
        let lp = linear_planes(&spec.build()).unwrap();
        assert_eq!((lp.width, lp.height, lp.planes.len()), (w / 2, h / 2, 3));
        let at = |c: usize| lp.planes[c][lp.width + 3];
        // Linear: twice the light above black reads twice as high, with no curve or white balance.
        assert!((at(0) / at(1) - 19.0 / 9.0).abs() < 1e-3, "{} {}", at(0), at(1));
        assert!(at(1) > at(2));
        assert!(lp.clipped > 0.0 && lp.clipped < 0.1, "{}", lp.clipped);
    }

    #[test]
    fn garbage_is_an_error_not_a_panic() {
        assert!(linear_planes(b"II*\0garbage").is_err());
        assert!(linear_planes(&[]).is_err());
    }
}
