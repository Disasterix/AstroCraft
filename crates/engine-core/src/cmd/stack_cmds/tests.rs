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
fn a_reference_outside_the_frames_sets_the_grid_but_is_not_stacked() {
    let set = write_set(&[(0.0, 0.0, "L", NIGHT, None), (3.0, -2.0, "L", NIGHT, Some(60))]);
    let (reference, other) = (set.paths[0].to_string_lossy().into_owned(), set.paths[1].to_string_lossy().into_owned());
    let mut s = crate::session();
    let report = s.execute(STACK, json!({"files": [other], "reference": reference})).unwrap();
    let frames = report["frames"].as_array().unwrap();
    let entry = |p: &str| frames.iter().find(|f| f["path"] == p).unwrap();
    assert_eq!((entry(&reference)["used"].clone(), entry(&other)["used"].clone()), (json!(false), json!(true)), "{report}");
    let stacked = layer_values(&s, &report, "L (1 frames)");
    // The one frame, moved onto the reference's grid: its trail (row 60 in its own frame) is
    // where the reference sees that sky, 2 rows lower, and the reference's own data is absent.
    let row = |y: usize| stacked[y * SIZE + 20..y * SIZE + 140].iter().sum::<f32>() / 120.0;
    assert!(row(62) > row(50) + 0.3, "the stacked frame's trail, moved onto the grid: {} vs {}", row(62), row(50));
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

/// Vignetting: full light in the middle, half in the corners.
fn vignette(x: usize, y: usize) -> f32 {
    let c = SIZE as f32 / 2.0;
    let r2 = ((x as f32 - c).powi(2) + (y as f32 - c).powi(2)) / (2.0 * c * c);
    1.0 - 0.5 * r2
}

/// The sensor's own signal in a dark exposure: a glow rising to the right, and hot pixels.
fn dark_signal(x: usize, y: usize) -> f32 {
    let hot = if (x * 7 + y * 13).is_multiple_of(211) { 0.4 } else { 0.0 };
    0.03 + 0.08 * x as f32 / SIZE as f32 + hot
}

/// The mean sky (away from stars) in the square of side 24 at `(x0, y0)`.
fn sky_mean(values: &[f32], x0: usize, y0: usize) -> f32 {
    let field = stars();
    let sky: Vec<f32> = (y0..y0 + 24)
        .flat_map(|y| (x0..x0 + 24).map(move |x| (x, y)))
        .filter(|&(x, y)| field.iter().all(|&(sx, sy, _)| (x as f32 - sx).hypot(y as f32 - sy) > 7.0))
        .map(|(x, y)| values[y * SIZE + x])
        .collect();
    sky.iter().sum::<f32>() / sky.len() as f32
}

#[test]
fn darks_and_flats_take_out_the_sensor_glow_and_the_vignetting() {
    let dir = tempfile::tempdir().unwrap();
    let sub = |name: &str| {
        let d = dir.path().join(name);
        std::fs::create_dir(&d).unwrap();
        d
    };
    let (lights, darks, flats) = (sub("lights"), sub("darks"), sub("flats"));
    let noise = |x: usize, y: usize, seed: u32| 0.004 * hash(x, y, seed);
    let shifts = [(0.0, 0.0), (2.0, 1.0), (-1.0, 2.0), (1.0, -2.0), (-2.0, -1.0)];
    for (k, &(dx, dy)) in shifts.iter().enumerate() {
        let sky = frame(dx, dy, 300 + k as u32, None);
        let data: Vec<f32> = (0..SIZE * SIZE).map(|i| sky[i] * vignette(i % SIZE, i / SIZE) + dark_signal(i % SIZE, i / SIZE)).collect();
        write_fits(&lights.join(format!("light{k}.fits")), &data, &[("FILTER", "L"), ("DATE-OBS", NIGHT)]);
    }
    for k in 0..5u32 {
        let data: Vec<f32> = (0..SIZE * SIZE).map(|i| dark_signal(i % SIZE, i / SIZE) + noise(i % SIZE, i / SIZE, 400 + k)).collect();
        write_fits(&darks.join(format!("dark{k}.fits")), &data, &[]);
    }
    for (k, level) in [0.4f32, 0.5, 0.6].into_iter().enumerate() {
        let data: Vec<f32> = (0..SIZE * SIZE).map(|i| level * vignette(i % SIZE, i / SIZE) + noise(i % SIZE, i / SIZE, 500 + k as u32)).collect();
        write_fits(&flats.join(format!("flat{k}.fits")), &data, &[]);
    }
    let path = |p: &Path| p.to_string_lossy().into_owned();
    let mut s = crate::session();
    let first = path(&lights.join("light0.fits"));
    let plain = s.execute(STACK, json!({"folder": path(&lights), "reference": first})).unwrap();
    let calibrated = s.execute(STACK, json!({"folder": path(&lights), "reference": first, "darks": path(&darks), "flats": path(&flats)})).unwrap();
    assert_eq!(calibrated["calibration"], json!({"bias": 0, "darks": 5, "flats": 3}), "{calibrated}");
    let (plain, calibrated) = (layer_values(&s, &plain, "L (5 frames)"), layer_values(&s, &calibrated, "L (5 frames)"));
    // Corners against the middle, and the left edge against the right.
    let (mid, corner, left, right) = ((68, 68), (6, 6), (6, 68), (130, 68));
    let ratio = |v: &[f32], a: (usize, usize), b: (usize, usize)| sky_mean(v, a.0, a.1) / sky_mean(v, b.0, b.1);
    let flat_glow = |v: &[f32]| ((ratio(v, corner, mid) - 1.0).abs(), (ratio(v, right, left) - 1.0).abs());
    let (plain_vignette, plain_glow) = flat_glow(&plain);
    let (vignette_left, glow_left) = flat_glow(&calibrated);
    assert!(vignette_left < 0.05 && vignette_left < plain_vignette / 4.0, "the vignetting is gone: {vignette_left} (was {plain_vignette})");
    assert!(glow_left < 0.05 && glow_left < plain_glow / 4.0, "the glow is gone: {glow_left} (was {plain_glow})");
}

#[test]
fn calibration_frames_of_another_size_are_refused() {
    use photocraft_raw::testgen::DngSpec;
    let set = write_set(&[(0.0, 0.0, "L", NIGHT, None), (1.0, 1.0, "L", NIGHT, None)]);
    let dir = tempfile::tempdir().unwrap();
    let flat = dir.path().join("flat.dng");
    std::fs::write(&flat, DngSpec::cfa(SIZE, SIZE, vec![30_000; SIZE * SIZE]).build()).unwrap();
    let mut s = crate::session();
    let err = s.execute(STACK, json!({"files": files(&set), "flats": flat.to_string_lossy()})).unwrap_err();
    assert!(err.to_string().contains("same camera"), "{err}");
}

#[test]
fn camera_raws_stack_as_linear_sensor_data() {
    use photocraft_raw::testgen::DngSpec;
    let dir = tempfile::tempdir().unwrap();
    let (w, h) = (2 * SIZE, 2 * SIZE);
    let mut paths = Vec::new();
    for (k, (dx, dy)) in [(0.0, 0.0), (2.0, 1.0), (-1.0, 2.0)].into_iter().enumerate() {
        // The field as an RGGB mosaic: every sensor cell sees the frame's value.
        let grey = frame(dx, dy, 600 + k as u32, None);
        let data: Vec<u16> = (0..w * h).map(|i| (grey[(i / w / 2) * SIZE + (i % w) / 2] * 60_000.0) as u16).collect();
        let path = dir.path().join(format!("frame{k}.dng"));
        std::fs::write(&path, DngSpec::cfa(w, h, data).build()).unwrap();
        paths.push(path.to_string_lossy().into_owned());
    }
    let mut s = crate::session();
    let report = s.execute(STACK, json!({"files": paths, "reference": paths[0]})).unwrap();
    assert_eq!((report["width"].clone(), report["height"].clone()), (json!(SIZE), json!(SIZE)), "one pixel per 2×2 cell: {report}");
    let doc = &s.docs[report["document"].as_u64().unwrap() as usize].doc;
    assert_eq!(doc.mode, ColorMode::Rgb);
    let stacked = layer_values(&s, &report, &doc.layers[0].name);
    // Linear: the sky stays near its 0.1 share of full scale; a developed raw's tone curve
    // would lift it several times.
    let sky = sky_mean(&stacked, 68, 68);
    assert!((0.05..0.15).contains(&sky), "linear sky level: {sky}");
}
