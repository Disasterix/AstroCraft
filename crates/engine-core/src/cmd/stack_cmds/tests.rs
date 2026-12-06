use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::*;

const SIZE: usize = 160;

/// A uniform value in -0.5..0.5 from a pixel and a seed.
fn hash(x: usize, y: usize, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77) ^ seed.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFFFF) as f32 / 65535.0 - 0.5
}

/// The fixed star field, in sky coordinates.
fn stars() -> Vec<(f32, f32, f32)> {
    (0..45u32).map(|i| (12.0 + (hash(i as usize, 1, 7) + 0.5) * 136.0, 12.0 + (hash(i as usize, 2, 7) + 0.5) * 136.0, 0.2 + (hash(i as usize, 3, 7) + 0.5) * 0.6)).collect()
}

/// A frame of the star field seen shifted by `(dx, dy)`, with noise seeded by `seed`, and an
/// optional bright trail along row `trail`.
fn frame(dx: f32, dy: f32, seed: u32, trail: Option<usize>) -> Vec<f32> {
    let field = stars();
    let mut data = vec![0.0f32; SIZE * SIZE];
    for y in 0..SIZE {
        for x in 0..SIZE {
            let mut v = 0.1 + 0.04 * (hash(x, y, seed) + hash(y, x, seed ^ 0x55));
            for &(sx, sy, a) in &field {
                let (ex, ey) = (x as f32 - (sx + dx), y as f32 - (sy + dy));
                v += a * (-(ex * ex + ey * ey) / (2.0 * 1.3 * 1.3)).exp();
            }
            if trail == Some(y) {
                v += 0.6;
            }
            data[y * SIZE + x] = v.min(1.0);
        }
    }
    data
}

/// A grey 32-bit FITS file of `data` with the given header cards.
fn write_fits(path: &Path, data: &[f32], cards: &[(&str, &str)]) {
    let mut header = vec![
        "SIMPLE  =                    T".to_owned(),
        "BITPIX  =                  -32".to_owned(),
        "NAXIS   =                    2".to_owned(),
        format!("NAXIS1  = {SIZE:>20}"),
        format!("NAXIS2  = {SIZE:>20}"),
        "ROWORDER= 'TOP-DOWN'".to_owned(),
    ];
    header.extend(cards.iter().map(|(k, v)| format!("{k:<8}= '{v}'")));
    header.push("END".to_owned());
    let mut bytes: Vec<u8> = header.iter().flat_map(|c| format!("{c:<80}").into_bytes()).collect();
    bytes.resize(bytes.len().div_ceil(2880) * 2880, b' ');
    bytes.extend(data.iter().flat_map(|v| v.to_be_bytes()));
    bytes.resize(bytes.len().div_ceil(2880) * 2880, 0);
    std::fs::write(path, bytes).unwrap();
}

struct Set {
    _dir: tempfile::TempDir,
    paths: Vec<PathBuf>,
}

/// Frames written to a temporary folder: `(dx, dy, filter, date, trail)`.
fn write_set(frames: &[(f32, f32, &str, &str, Option<usize>)]) -> Set {
    let dir = tempfile::tempdir().unwrap();
    let paths = frames
        .iter()
        .enumerate()
        .map(|(i, &(dx, dy, filter, date, trail))| {
            let path = dir.path().join(format!("frame{i:02}.fits"));
            write_fits(&path, &frame(dx, dy, 100 + i as u32, trail), &[("FILTER", filter), ("DATE-OBS", date)]);
            path
        })
        .collect();
    Set { _dir: dir, paths }
}

fn files(set: &Set) -> Value {
    json!(set.paths.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>())
}

/// The grey values of the named layer of the result.
fn layer_values(s: &Session, report: &Value, name: &str) -> Vec<f32> {
    let doc = &s.docs[report["document"].as_u64().unwrap() as usize].doc;
    let layer = doc.layers.iter().find(|l| l.name == name).unwrap_or_else(|| panic!("no layer {name}"));
    let surface = layer.surface().unwrap();
    let data = surface.read_region(Rect::new(0, 0, doc.size.width as i32, doc.size.height as i32));
    data.chunks_exact(surface.channels()).map(|px| px[0]).collect()
}

/// The spread of the background (pixels far from every star) around its mean.
fn background_spread(values: &[f32], w: usize) -> f32 {
    let field = stars();
    let sky: Vec<f32> = values
        .iter()
        .enumerate()
        .filter(|&(i, _)| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            (8.0..w as f32 - 8.0).contains(&x) && (8.0..w as f32 - 8.0).contains(&y) && field.iter().all(|&(sx, sy, _)| (x - sx).hypot(y - sy) > 7.0)
        })
        .map(|(_, &v)| v)
        .collect();
    let mean = sky.iter().sum::<f32>() / sky.len() as f32;
    (sky.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / sky.len() as f32).sqrt()
}

const NIGHT: &str = "2026-03-01T22:00:00";

#[test]
fn shifted_frames_stack_onto_the_reference_with_less_noise() {
    let set = write_set(&[
        (0.0, 0.0, "L", "2026-03-01T22:00:00", None),
        (3.5, -2.25, "L", "2026-03-01T22:10:00", None),
        (-4.0, 5.0, "L", "2026-03-01T22:20:00", Some(80)),
        (2.0, 3.0, "L", "2026-03-01T22:30:00", None),
        (-1.5, -3.5, "L", "2026-03-01T22:40:00", None),
        (1.25, 1.75, "L", "2026-03-01T22:50:00", None),
        (-2.5, -0.5, "L", "2026-03-01T23:00:00", None),
        (0.5, 4.0, "L", "2026-03-01T23:10:00", None),
    ]);
    let mut s = crate::session();
    let first = set.paths[0].to_string_lossy().into_owned();
    let report = s.execute(STACK, json!({"files": files(&set), "reference": first})).unwrap();
    assert_eq!(report["groups"].as_array().unwrap().len(), 1, "{report}");
    assert!(report["frames"].as_array().unwrap().iter().all(|f| f["used"] == true), "{report}");
    assert_eq!(report["width"], SIZE);

    let stacked = layer_values(&s, &report, "L (8 frames)");
    let single = frame(0.0, 0.0, 100, None);
    // The stack lines up with the reference: the stars are where the reference has them.
    let field = stars();
    let at = |v: &[f32], x: f32, y: f32| v[y.round() as usize * SIZE + x.round() as usize];
    for &(sx, sy, _) in field.iter().filter(|s| (20.0..140.0).contains(&s.0) && (20.0..140.0).contains(&s.1)) {
        assert!(at(&stacked, sx, sy) > at(&stacked, sx + 6.0, sy) + 0.05, "a star at ({sx}, {sy}) stayed sharp");
    }
    assert!(background_spread(&stacked, SIZE) < 0.75 * background_spread(&single, SIZE), "stacking lowered the noise");
    // The trail in one frame is rejected, not averaged in.
    let row = |v: &[f32], y: usize| v[y * SIZE + 20..y * SIZE + 140].iter().sum::<f32>() / 120.0;
    let trail_row = 80 - 5; // frame 2 sees the sky 5 rows lower
    // Averaged in, it would brighten the row by 0.6 / 8.
    let (with_trail, without) = (row(&stacked, trail_row), row(&single, trail_row));
    assert!((with_trail - without).abs() < 0.025, "the trail was rejected: {with_trail} vs {without}");
}

#[test]
fn filters_make_separate_layers_and_halves_split_by_time() {
    let set = write_set(&[
        (0.0, 0.0, "Ha", "2026-03-01T22:00:00", None),
        (2.0, 1.0, "Ha", "2026-03-01T22:10:00", None),
        (-2.0, 1.5, "Ha", "2026-03-01T22:20:00", None),
        (1.0, -2.0, "Ha", "2026-03-01T22:30:00", None),
        (3.0, 2.0, "OIII", "2026-03-02T01:00:00", None),
        (-1.0, -1.0, "OIII", "2026-03-02T01:10:00", None),
    ]);
    let mut s = crate::session();
    let report = s.execute(STACK, json!({"files": files(&set), "coverageMap": true})).unwrap();
    let doc = &s.docs[report["document"].as_u64().unwrap() as usize].doc;
    let names: Vec<&str> = doc.layers.iter().map(|l| l.name.as_str()).collect();
    assert!(names.contains(&"Ha (4 frames)") && names.contains(&"OIII (2 frames)"), "{names:?}");
    assert!(doc.layers.iter().filter(|l| l.name.ends_with("frame coverage")).all(|l| !l.visible), "maps are hidden");
    // Both Ha frames groups line up with each other: one reference for all.
    assert_eq!(report["frames"].as_array().unwrap().iter().filter(|f| f["reference"] == true).count(), 1);

    let odd = s.execute(STACK, json!({"files": files(&set), "subset": "odd"})).unwrap();
    let even = s.execute(STACK, json!({"files": files(&set), "subset": "even"})).unwrap();
    let used = |r: &Value| r["frames"].as_array().unwrap().iter().filter(|f| f["used"] == true).map(|f| f["path"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
    let (odd, even) = (used(&odd), used(&even));
    assert_eq!(odd.len() + even.len(), set.paths.len(), "every frame is in one half");
    assert!(odd.iter().all(|p| !even.contains(p)), "the halves share no frame");
}

#[test]
fn sessions_separate_by_night_and_keep_percent_drops_the_worst() {
    let set = write_set(&[
        (0.0, 0.0, "L", NIGHT, None),
        (2.0, 1.0, "L", "2026-03-02T02:00:00", None), // after midnight: the same night
        (-2.0, 1.5, "L", "2026-03-05T21:00:00", None),
        (1.0, -2.0, "L", "2026-03-05T23:30:00", None),
    ]);
    let mut s = crate::session();
    let report = s.execute(STACK, json!({"files": files(&set), "sessions": "separate"})).unwrap();
    let groups: Vec<u64> = report["groups"].as_array().unwrap().iter().map(|g| g["frames"].as_u64().unwrap()).collect();
    assert_eq!(groups, [2, 2], "{report}");

    let report = s.execute(STACK, json!({"files": files(&set), "keepPercent": 50})).unwrap();
    let used = report["frames"].as_array().unwrap().iter().filter(|f| f["used"] == true).count();
    assert_eq!(used, 2, "{report}");
}

#[test]
fn started_in_the_background_the_stack_opens_when_the_job_ends() {
    use crate::jobs::{JobOutcome, Started};
    let set = write_set(&[(0.0, 0.0, "L", NIGHT, None), (2.0, 1.0, "L", NIGHT, None), (-1.0, 2.0, "L", NIGHT, None)]);
    let mut s = crate::session();
    let Started::Job(id) = s.start(STACK, json!({"files": files(&set)})).unwrap() else { panic!("stacking runs as a job") };
    assert_eq!(s.docs.len(), 0, "nothing opens before the job ends");
    let started = std::time::Instant::now();
    let event = loop {
        if let Some(e) = s.poll_jobs().into_iter().find(|e| e.id == id) {
            break e;
        }
        assert!(started.elapsed().as_secs() < 60, "the job ended");
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    let JobOutcome::Done(report) = event.outcome else { panic!("the job succeeded: {:?}", event.outcome) };
    assert_eq!(s.docs.len(), 1, "the stack opened");
    assert_eq!(report["document"], 0, "{report}");
    assert_eq!(report["groups"][0]["frames"], 3);
}

#[test]
fn too_few_frames_and_unreadable_files_are_reported() {
    let mut s = crate::session();
    assert!(s.execute(STACK, json!({"files": []})).is_err());
    let set = write_set(&[(0.0, 0.0, "L", NIGHT, None), (1.0, 1.0, "L", NIGHT, None)]);
    let mut list = files(&set).as_array().unwrap().clone();
    let missing = set.paths[0].with_file_name("missing.fits");
    list.push(json!(missing.to_string_lossy()));
    let report = s.execute(STACK, json!({"files": list})).unwrap();
    assert_eq!(report["failed"].as_array().unwrap().len(), 1, "{report}");
    assert_eq!(report["groups"][0]["frames"], 2);
}
