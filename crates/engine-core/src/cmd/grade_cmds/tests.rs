use std::path::Path;

use serde_json::{Value, json};

use super::*;

const SIZE: usize = 160;

fn hash(x: usize, y: usize, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77) ^ seed.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFFFF) as f32 / 65535.0 - 0.5
}

/// How a test frame was taken.
#[derive(Clone, Copy)]
struct Sky {
    /// Star size along x and y (Gaussian sigma, pixels): unequal for trailing.
    sigma: (f32, f32),
    /// Starlight that gets through (clouds dim it).
    transparency: f32,
    sky: f32,
    /// No stars at all (a dark frame).
    dark: bool,
}

const CLEAR: Sky = Sky { sigma: (1.3, 1.3), transparency: 1.0, sky: 0.1, dark: false };

/// A frame of a fixed field of 120 stars.
fn frame(s: Sky, seed: u32) -> Vec<f32> {
    let stars: Vec<(f32, f32, f32)> =
        (0..120usize).map(|i| (12.0 + (hash(i, 1, 7) + 0.5) * 136.0, 12.0 + (hash(i, 2, 7) + 0.5) * 136.0, 0.1 + (hash(i, 3, 7) + 0.5) * 0.5)).collect();
    let mut data = vec![0.0f32; SIZE * SIZE];
    for y in 0..SIZE {
        for x in 0..SIZE {
            let mut v = s.sky + 0.01 * (hash(x, y, seed) + hash(y, x, seed ^ 0x55));
            if !s.dark {
                for &(sx, sy, a) in &stars {
                    let (ex, ey) = ((x as f32 - sx) / s.sigma.0, (y as f32 - sy) / s.sigma.1);
                    v += s.transparency * a * (-(ex * ex + ey * ey) / 2.0).exp();
                }
            }
            data[y * SIZE + x] = v.min(1.0);
        }
    }
    data
}

fn write_fits(path: &Path, data: &[f32], date: &str) {
    let mut header = [
        "SIMPLE  =                    T".to_owned(),
        "BITPIX  =                  -32".to_owned(),
        "NAXIS   =                    2".to_owned(),
        format!("NAXIS1  = {SIZE:>20}"),
        format!("NAXIS2  = {SIZE:>20}"),
        format!("DATE-OBS= '{date}'"),
        "EXPTIME =                  120".to_owned(),
        "END".to_owned(),
    ];
    header.iter_mut().for_each(|c| *c = format!("{c:<80}"));
    let mut bytes: Vec<u8> = header.concat().into_bytes();
    bytes.resize(bytes.len().div_ceil(2880) * 2880, b' ');
    bytes.extend(data.iter().flat_map(|v| v.to_be_bytes()));
    bytes.resize(bytes.len().div_ceil(2880) * 2880, 0);
    std::fs::write(path, bytes).unwrap();
}

fn frame_report<'a>(report: &'a Value, name: &str) -> &'a Value {
    report["frames"].as_array().unwrap().iter().find(|f| f["path"].as_str().unwrap().ends_with(name)).unwrap_or_else(|| panic!("no {name}"))
}

#[test]
fn bad_frames_are_rejected_for_their_own_reason_and_darks_are_told_apart() {
    let dir = tempfile::tempdir().unwrap();
    let mut takes: Vec<(String, Sky)> = (0..8).map(|i| (format!("good{i}.fits"), CLEAR)).collect();
    takes.push(("trailed.fits".into(), Sky { sigma: (3.5, 1.3), ..CLEAR }));
    takes.push(("cloudy.fits".into(), Sky { transparency: 0.12, sky: 0.3, ..CLEAR }));
    takes.push(("soft.fits".into(), Sky { sigma: (2.6, 2.6), ..CLEAR }));
    takes.push(("dark.fits".into(), Sky { sky: 0.01, dark: true, ..CLEAR }));
    for (k, (name, sky)) in takes.iter().enumerate() {
        write_fits(&dir.path().join(name), &frame(*sky, 10 + k as u32), &format!("2024-03-0{}T22:{:02}:00", 1, k));
    }
    let mut s = crate::session();
    let report = s.execute(GRADE, json!({"folder": dir.path().to_string_lossy()})).unwrap();
    for i in 0..8 {
        let f = frame_report(&report, &format!("good{i}.fits"));
        assert_eq!(f["keep"], json!(true), "{f}");
    }
    let has = |name: &str, word: &str| frame_report(&report, name)["reasons"].as_array().unwrap().iter().any(|r| r.as_str().unwrap().contains(word));
    assert!(has("trailed.fits", "trailed"), "{}", frame_report(&report, "trailed.fits"));
    assert!(has("cloudy.fits", "stars") || has("cloudy.fits", "sky"), "{}", frame_report(&report, "cloudy.fits"));
    assert!(has("soft.fits", "soft"), "{}", frame_report(&report, "soft.fits"));
    let round = frame_report(&report, "good0.fits")["elongation"].as_f64().unwrap();
    assert!(frame_report(&report, "trailed.fits")["elongation"].as_f64().unwrap() > round, "trailing measures as elongation");
    assert_eq!(frame_report(&report, "dark.fits")["kind"], json!("darkOrBias"));
    let groups = report["groups"].as_array().unwrap();
    assert_eq!(groups.len(), 1, "one folder, exposure and night: {groups:?}");
    assert_eq!(groups[0]["kept"], json!(8));
    assert_eq!(groups[0]["verdict"], json!("usable"), "8 good frames, fewer than 10");
}

#[test]
fn a_camera_raw_is_measured_on_its_linear_sensor_data() {
    use photocraft_raw::testgen::DngSpec;
    // The test field as an RGGB mosaic: every sensor cell sees the frame's value.
    let grey = frame(CLEAR, 3);
    let (w, h) = (2 * SIZE, 2 * SIZE);
    let data: Vec<u16> = (0..w * h).map(|i| (grey[(i / w / 2) * SIZE + (i % w) / 2] * 60_000.0) as u16).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("frame.dng");
    std::fs::write(&path, DngSpec::cfa(w, h, data).build()).unwrap();
    std::fs::write(dir.path().join("broken.dng"), b"II*\0not a raw").unwrap();
    let mut s = crate::session();
    let report = s.execute(GRADE, json!({"folder": dir.path().to_string_lossy()})).unwrap();
    let f = frame_report(&report, "frame.dng");
    assert_eq!((f["width"].clone(), f["height"].clone()), (json!(SIZE), json!(SIZE)), "one pixel per 2×2 cell");
    assert!(f["stars"].as_u64().unwrap() > 60, "{f}");
    let fwhm = f["fwhm"].as_f64().unwrap();
    assert!((2.0..4.5).contains(&fwhm), "the field's 1.3 px sigma, not a developed blur: {fwhm}");
    assert_eq!(report["failed"].as_array().unwrap().len(), 1, "the broken file is reported: {report}");
}

#[test]
fn nothing_to_grade_is_an_error() {
    let mut s = crate::session();
    assert!(matches!(s.execute(GRADE, json!({})), Err(EngineError::BadParams { .. })));
}
