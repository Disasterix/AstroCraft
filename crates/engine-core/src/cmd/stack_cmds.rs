//! File › Astro › Stack: aligns and stacks (integrates) many frames of one target into a new
//! document (the algorithms are `photocraft_algo::astro::stack`).
//!
//! 1. Every frame is opened and measured: its stars, sky level, spread, noise and a quality
//!    score. FITS header cards say which filter it was taken through (`FILTER`) and when
//!    (`DATE-OBS`, which sets its session: the night it starts in).
//! 2. Frames are grouped (per filter, and per session if asked), optionally split into the odd or
//!    even half of each group (two independent stacks of the same sky, for comparison or
//!    training data), and the best `keepPercent` of each group kept.
//! 3. The reference is the best frame overall (or the one named), so every group's result lines
//!    up with the others. Each frame is aligned to it by star triangles; a frame that doesn't
//!    align is reported and left out.
//! 4. Each frame is opened again, resampled onto the result's grid and written to a temporary
//!    file, so only one frame is in memory at a time. The result is then combined strip by
//!    strip from those files, with normalization to the group's best frame, weights and outlier
//!    rejection.
//! 5. The result is a new 32-bit document with one layer per group (and, if asked, hidden layers
//!    showing where values were rejected and how many frames covered each pixel).
//!
//! The command reads files named in its parameters, so agents can't run it (automation refuses
//! `file.*` commands that read paths).

use photocraft_algo::astro::stack::combine::{Combine, FrameScale, Integration, Normalization, Rejection};
use photocraft_algo::astro::stack::resample::Interpolation;
use photocraft_algo::astro::stack::transform::{Transform, TransformKind};
use photocraft_algo::astro::stack::{FrameInfo, OutputFrame, Plane, analyze, combine_rows, output_area, quality, register, resample};
use photocraft_color::{ColorMode, SampleType};
use photocraft_doc::{Document, Layer};
use photocraft_geom::{Rect, Size};
use serde_json::{Value, json};

#[cfg(not(target_arch = "wasm32"))]
use calibrate::{Masters, Sources, open_calibrated};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

pub const STACK: &str = "file.astro.stack";

/// Largest side of a result (a union of badly aligned frames could otherwise be huge).
const MAX_SIDE: usize = 30_000;
/// Memory for one strip of every frame, in samples.
const STRIP_SAMPLES: usize = 128 * 1024 * 1024;

/// How frames are grouped into separate results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupBy {
    Filter,
    All,
}

/// Which frames of each group are used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Subset {
    All,
    Odd,
    Even,
}

/// How each frame's weight is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Weights {
    Equal,
    Noise,
    Quality,
}

#[derive(Clone, Debug)]
struct Settings {
    files: Vec<String>,
    reference: Option<String>,
    /// The reference is not among the frames: it is opened to align to, but not stacked.
    reference_only: bool,
    group_by: GroupBy,
    separate_sessions: bool,
    subset: Subset,
    keep_percent: f32,
    integration: Integration,
    weights: Weights,
    normalization: Normalization,
    transform: TransformKind,
    tolerance: f64,
    interpolation: Interpolation,
    clamp: bool,
    frame: OutputFrame,
    rejection_map: bool,
    coverage_map: bool,
}

fn num(p: &Value, k: &str, d: f64, lo: f64, hi: f64) -> f64 {
    p.get(k).and_then(Value::as_f64).filter(|v| v.is_finite()).map_or(d, |v| v.clamp(lo, hi))
}

fn word<'a>(p: &'a Value, k: &str) -> &'a str {
    p.get(k).and_then(Value::as_str).unwrap_or("")
}

fn flag(p: &Value, k: &str, d: bool) -> bool {
    p.get(k).and_then(Value::as_bool).unwrap_or(d)
}

/// The frames named by `files` and the images in `folder`.
pub(crate) fn collect_files(p: &Value) -> Result<Vec<String>> {
    let mut files: Vec<String> = p.get("files").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect()).unwrap_or_default();
    if let Some(dir) = p.get("folder").and_then(Value::as_str).filter(|d| !d.is_empty()) {
        files.extend(crate::file_cmds::list_images(dir)?);
    }
    files.sort();
    files.dedup();
    Ok(files)
}

fn settings(p: &Value) -> Result<Settings> {
    let rejection = match word(p, "rejection") {
        "none" => Rejection::None,
        "minMax" => Rejection::MinMax,
        "percentile" => Rejection::Percentile,
        "sigma" => Rejection::Sigma,
        "linearFit" => Rejection::LinearFit,
        _ => Rejection::Winsorized,
    };
    let (dl, dh) = match rejection {
        Rejection::Percentile => (0.2, 0.1),
        Rejection::MinMax => (1.0, 1.0),
        _ => (4.0, 3.0),
    };
    let mut files = collect_files(p)?;
    let reference = p.get("reference").and_then(Value::as_str).filter(|r| !r.is_empty()).map(str::to_owned);
    let reference_only = reference.as_ref().is_some_and(|r| !files.contains(r));
    if let Some(r) = reference.as_ref().filter(|_| reference_only) {
        files.push(r.clone());
    }
    Ok(Settings {
        files,
        reference,
        reference_only,
        group_by: if word(p, "groupBy") == "all" { GroupBy::All } else { GroupBy::Filter },
        separate_sessions: word(p, "sessions") == "separate",
        subset: match word(p, "subset") {
            "odd" => Subset::Odd,
            "even" => Subset::Even,
            _ => Subset::All,
        },
        keep_percent: num(p, "keepPercent", 100.0, 1.0, 100.0) as f32,
        integration: Integration {
            combine: if word(p, "combine") == "median" { Combine::Median } else { Combine::Average },
            rejection,
            low: num(p, "low", dl, 0.0, 20.0) as f32,
            high: num(p, "high", dh, 0.0, 20.0) as f32,
        },
        weights: match word(p, "weights") {
            "equal" => Weights::Equal,
            "quality" => Weights::Quality,
            _ => Weights::Noise,
        },
        normalization: match word(p, "normalization") {
            "none" => Normalization::None,
            "additive" => Normalization::Additive,
            "multiplicative" => Normalization::Multiplicative,
            _ => Normalization::Scaled,
        },
        transform: match word(p, "transform") {
            "similarity" => TransformKind::Similarity,
            "projective" => TransformKind::Projective,
            _ => TransformKind::Affine,
        },
        tolerance: num(p, "tolerance", 2.0, 0.5, 20.0),
        interpolation: match word(p, "interpolation") {
            "nearest" => Interpolation::Nearest,
            "bilinear" => Interpolation::Bilinear,
            "bicubic" => Interpolation::Bicubic,
            _ => Interpolation::Lanczos3,
        },
        clamp: flag(p, "clamp", true),
        frame: match word(p, "frame") {
            "union" => OutputFrame::Union,
            "overlap" => OutputFrame::Overlap,
            _ => OutputFrame::Reference,
        },
        rejection_map: flag(p, "rejectionMap", false),
        coverage_map: flag(p, "coverageMap", false),
    })
}

/// One opened frame: its colour planes (one for grey, three for RGB) and header cards.
pub(crate) struct Opened {
    pub(crate) planes: Vec<Plane>,
    pub(crate) mode: ColorMode,
    pub(crate) cards: Vec<(String, String)>,
}

/// Opens `path` as colour planes.
pub(crate) fn open(path: &str) -> Result<Opened> {
    open_bytes(path, &crate::file_cmds::read_file(path)?)
}

/// An EXIF date ("2021:01:14 21:03:55") as a FITS-style one ("2021-01-14T21:03:55").
pub(crate) fn exif_date(d: &str) -> String {
    match d.get(..19).filter(|s| s.is_ascii()).map(str::as_bytes) {
        Some(b) if b[4] == b':' && b[7] == b':' => format!("{}-{}-{}T{}", &d[0..4], &d[5..7], &d[8..10], &d[11..19]),
        _ => d.to_owned(),
    }
}

/// A camera raw as its linear sensor data: one RGB pixel per 2×2 Bayer cell, black level taken
/// off and scaled to the white level, with no white balance, colour matrix or tone curve, so
/// frames add up as light does. The camera's EXIF becomes FITS-style cards.
fn open_raw(path: &str, bytes: &[u8]) -> Result<Opened> {
    let lp = photocraft_io::raw::linear::linear_planes(bytes).map_err(|e| EngineError::Other(format!("{path}: {e}")))?;
    let exif = photocraft_algo::exif::read(bytes);
    let mut cards = Vec::new();
    if let Some(d) = exif.date_taken.as_deref() {
        cards.push(("DATE-OBS".to_owned(), exif_date(d)));
    }
    if let Some(t) = exif.exposure_time.filter(|v| v.is_finite() && *v > 0.0) {
        cards.push(("EXPTIME".to_owned(), t.to_string()));
    }
    if let Some(iso) = exif.iso.filter(|v| v.is_finite() && *v > 0.0) {
        cards.push(("ISOSPEED".to_owned(), iso.to_string()));
    }
    if let Some(model) = exif.model.or(lp.model) {
        cards.push(("INSTRUME".to_owned(), model));
    }
    let (w, h) = (lp.width, lp.height);
    let mode = if lp.planes.len() == 3 { ColorMode::Rgb } else { ColorMode::Grayscale };
    let planes = lp.planes.into_iter().map(|data| Plane { w, h, data }).collect();
    Ok(Opened { planes, mode, cards })
}

/// [`open`] for the file's bytes, already read. Camera raws are read as linear sensor data
/// ([`open_raw`]), not developed.
pub(crate) fn open_bytes(path: &str, bytes: &[u8]) -> Result<Opened> {
    if photocraft_io::raw::is_raw(bytes) {
        return open_raw(path, bytes);
    }
    let name = crate::file_cmds::file_name(path);
    let doc = photocraft_io::import(&name, bytes).map_err(|e| EngineError::Other(format!("{path}: {e}")))?.document;
    let bad = |why: &str| EngineError::Other(format!("{path}: {why}"));
    if !matches!(doc.mode, ColorMode::Grayscale | ColorMode::Rgb) {
        return Err(bad("only Grayscale and RGB frames can be stacked"));
    }
    let surface = doc.layers.iter().find_map(|l| l.surface()).ok_or_else(|| bad("no pixel layer"))?;
    let bounds = Rect::new(0, 0, doc.size.width as i32, doc.size.height as i32);
    let data = surface.read_region(bounds);
    let n = surface.channels();
    let colours = if doc.mode == ColorMode::Rgb { 3 } else { 1 };
    if n < colours {
        return Err(bad("unexpected channel layout"));
    }
    let (w, h) = (doc.size.width as usize, doc.size.height as usize);
    let planes = (0..colours).map(|c| Plane { w, h, data: data.chunks_exact(n).map(|px| if px[c].is_finite() { px[c] } else { 0.0 }).collect() }).collect();
    Ok(Opened { planes, mode: doc.mode, cards: doc.metadata.text.clone() })
}

/// The value of header card `key`, without quotes and padding.
pub(crate) fn card<'a>(cards: &'a [(String, String)], key: &str) -> Option<&'a str> {
    cards.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)).map(|(_, v)| v.trim().trim_matches('\'').trim())
}

/// The session (observing night) of a `DATE-OBS`: the date 12 hours earlier, so a night that
/// passes midnight stays one session.
pub(crate) fn session_of(date_obs: &str) -> Option<String> {
    let t = chrono::NaiveDateTime::parse_from_str(date_obs.get(..19)?, "%Y-%m-%dT%H:%M:%S").ok()?;
    Some((t - chrono::Duration::hours(12)).date().to_string())
}

/// The luminance plane used for measuring and aligning.
pub(crate) fn luminance(planes: &[Plane]) -> Plane {
    match planes {
        [r, g, b] => Plane { w: r.w, h: r.h, data: r.data.iter().zip(&g.data).zip(&b.data).map(|((r, g), b)| 0.2126 * r + 0.7152 * g + 0.0722 * b).collect() },
        [one, ..] => one.clone(),
        [] => Plane { w: 0, h: 0, data: Vec::new() },
    }
}

/// What is known about one frame as the command goes.
struct Frame {
    path: String,
    group: String,
    date: String,
    size: (usize, usize),
    info: FrameInfo,
    quality: f32,
    used: bool,
    alignment: Option<register::Alignment>,
    note: Option<String>,
}

/// A temporary file of one frame's resampled planes (channel after channel), deleted on drop.
#[cfg(not(target_arch = "wasm32"))]
struct Spool {
    file: std::fs::File,
}

#[cfg(not(target_arch = "wasm32"))]
impl Spool {
    fn write(planes: &[Plane]) -> Result<Spool> {
        use std::io::Write;
        let io = |e: std::io::Error| EngineError::Other(format!("temporary file: {e}"));
        let file = tempfile::tempfile().map_err(io)?;
        let mut out = std::io::BufWriter::with_capacity(1 << 20, file);
        for p in planes {
            for chunk in p.data.chunks(1 << 16) {
                let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
                out.write_all(&bytes).map_err(io)?;
            }
        }
        let file = out.into_inner().map_err(|e| io(e.into_error()))?;
        Ok(Spool { file })
    }

    /// Samples `[start, start + len)` of plane `channel`, each plane `plane_len` samples.
    fn read(&mut self, channel: usize, plane_len: usize, start: usize, len: usize) -> Result<Vec<f32>> {
        use std::io::{Read, Seek, SeekFrom};
        let io = |e: std::io::Error| EngineError::Other(format!("temporary file: {e}"));
        let offset = ((channel * plane_len + start) * 4) as u64;
        self.file.seek(SeekFrom::Start(offset)).map_err(io)?;
        let mut bytes = vec![0u8; len * 4];
        self.file.read_exact(&mut bytes).map_err(io)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }
}

fn run(s: &mut Session, p: &Value) -> Result<Value> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (s, p);
        Err(EngineError::Other("stacking reads files, which the web version cannot".into()))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        stack(s, p)
    }
}

/// Checks the parameters, then stacks as a background job when the command was started as one
/// (the desktop app: progress in the status bar, and Cancel), inline otherwise (CLI, scripts).
/// The result document is added on the calling thread.
#[cfg(not(target_arch = "wasm32"))]
fn stack(s: &mut Session, p: &Value) -> Result<Value> {
    let set = settings(p)?;
    let calibration = Sources::from_params(p)?;
    if set.files.len() < 2 {
        return Err(EngineError::BadParams { cmd: STACK.into(), msg: "give at least two frames in `files` or a `folder` holding them".into() });
    }
    crate::jobs::run(
        s,
        "Stack Frames",
        false,
        move |ctx| integrate(&set, &calibration, ctx),
        |s, (doc, mut report): (Document, Value)| {
            let index = s.add_document(doc, None);
            report["document"] = json!(index);
            Ok(report)
        },
    )
}

/// Step 1 of [`integrate`]: every frame opened, calibrated and measured, with the colour mode of
/// the first and the frames that could not be read.
#[cfg(not(target_arch = "wasm32"))]
fn measure_all(set: &Settings, masters: Option<&Masters>, ctx: &crate::jobs::JobCtx) -> Result<(Vec<Frame>, ColorMode, Vec<Value>)> {
    let total = set.files.len().max(1) as f32;
    let mut frames: Vec<Frame> = Vec::new();
    let mut mode = None;
    let mut failed: Vec<Value> = Vec::new();
    for (k, path) in set.files.iter().enumerate() {
        ctx.check()?;
        ctx.progress(0.3 * k as f32 / total, &format!("Measuring frame {} of {}", k + 1, set.files.len()));
        let mut opened = match open(path) {
            Ok(o) => o,
            Err(e) => {
                failed.push(json!({"path": path, "error": e.to_string()}));
                continue;
            }
        };
        // Masters that don't fit the lights stop the stack: every frame would fail the same way.
        if let Some(m) = masters {
            m.apply(&mut opened.planes, path)?;
        }
        if *mode.get_or_insert(opened.mode) != opened.mode {
            failed.push(json!({"path": path, "error": "a different colour mode from the first frame"}));
            continue;
        }
        let lum = luminance(&opened.planes);
        let info = analyze(&lum);
        let filter = card(&opened.cards, "FILTER").filter(|f| !f.is_empty()).unwrap_or("No filter").to_owned();
        let date = card(&opened.cards, "DATE-OBS").unwrap_or("").to_owned();
        let session = session_of(&date);
        let mut group = if set.group_by == GroupBy::Filter { filter } else { "All frames".to_owned() };
        if set.separate_sessions && let Some(night) = &session {
            group = format!("{group} {night}");
        }
        let quality = quality(&info);
        frames.push(Frame { path: path.clone(), group, date, size: (lum.w, lum.h), info, quality, used: true, alignment: None, note: None });
    }
    let mode = mode.ok_or_else(|| EngineError::Other("no frame could be opened".into()))?;
    Ok((frames, mode, failed))
}

/// The stacking itself: the result document and the report (without its `document` index).
#[cfg(not(target_arch = "wasm32"))]
fn integrate(set: &Settings, calibration: &Sources, ctx: &crate::jobs::JobCtx) -> Result<(Document, Value)> {
    // Progress: measuring takes the first 30 %, aligning the next 10 %, the groups the rest.
    // 0. Calibration masters, when bias, dark or flat frames are given.
    let masters = Masters::build(calibration, ctx)?;
    // 1. Open and measure every frame.
    let (mut frames, mode, failed) = measure_all(set, masters.as_ref(), ctx)?;

    // 2. Groups, halves and the best share of each.
    let mut groups: Vec<String> = frames.iter().map(|f| f.group.clone()).collect();
    groups.sort();
    groups.dedup();
    for g in &groups {
        let mut members: Vec<usize> = (0..frames.len()).filter(|&i| &frames[i].group == g).collect();
        members.sort_by(|&a, &b| frames[a].date.cmp(&frames[b].date).then_with(|| frames[a].path.cmp(&frames[b].path)));
        for (k, &i) in members.iter().enumerate() {
            let keep = match set.subset {
                Subset::All => true,
                Subset::Odd => k % 2 == 0,
                Subset::Even => k % 2 == 1,
            };
            if !keep {
                frames[i].used = false;
                frames[i].note = Some("in the other half".into());
            }
        }
        let mut ranked: Vec<usize> = members.into_iter().filter(|&i| frames[i].used).collect();
        ranked.sort_by(|&a, &b| frames[b].quality.total_cmp(&frames[a].quality));
        let keep = ((ranked.len() as f32 * set.keep_percent / 100.0).ceil() as usize).max(1);
        for &i in &ranked[keep.min(ranked.len())..] {
            frames[i].used = false;
            frames[i].note = Some("below the kept quality share".into());
        }
    }

    // 3. The reference, and every used frame aligned to it.
    let reference = match &set.reference {
        Some(r) => frames.iter().position(|f| &f.path == r).ok_or_else(|| EngineError::BadParams { cmd: STACK.into(), msg: format!("the reference `{r}` is not among the frames") })?,
        None => (0..frames.len()).filter(|&i| frames[i].used).max_by(|&a, &b| frames[a].quality.total_cmp(&frames[b].quality)).ok_or_else(|| EngineError::Other("no frame left to stack".into()))?,
    };
    if set.reference_only {
        frames[reference].used = false;
        frames[reference].note = Some("the reference only: aligned to, not stacked".into());
    }
    if frames[reference].info.field.stars.len() < 6 {
        return Err(EngineError::Other(format!("the reference frame {} has too few stars to align to", frames[reference].path)));
    }
    let ref_stars = frames[reference].info.field.stars.clone();
    let count = frames.len().max(1) as f32;
    for (i, f) in frames.iter_mut().enumerate() {
        ctx.check()?;
        ctx.progress(0.3 + 0.1 * i as f32 / count, "Aligning frames");
        if !f.used {
            continue;
        }
        if i == reference {
            f.alignment = Some(register::Alignment { transform: Transform::IDENTITY, matched: ref_stars.len(), rms: 0.0 });
            continue;
        }
        match register::align(&ref_stars, &f.info.field.stars, set.transform, set.tolerance) {
            Some(a) => f.alignment = Some(a),
            None => {
                f.used = false;
                f.note = Some("could not be aligned to the reference".into());
            }
        }
    }

    // 4. The result's grid, and each used frame resampled onto it.
    let (rw, rh) = frames[reference].size;
    if !frames.iter().any(|f| f.used) {
        return Err(EngineError::Other("no frame left to stack".into()));
    }
    let placed: Vec<(Transform, usize, usize)> = frames.iter().filter(|f| f.used).filter_map(|f| Some((f.alignment?.transform, f.size.0, f.size.1))).collect();
    let grid = output_area(rw, rh, &placed, set.frame, MAX_SIDE);
    let (w, h) = (grid.w, grid.h);
    let colours = if mode == ColorMode::Rgb { 3 } else { 1 };
    let plane_len = w * h;
    let mut doc = Document::new("Stack", Size { width: w as u32, height: h as u32 }, mode, SampleType::F32);
    let fmt = doc.pixel_format();
    let mut report_groups = Vec::new();
    let to_place = frames.iter().filter(|f| f.used).count().max(1) as f32;
    let mut placed_so_far = 0usize;
    for g in &groups {
        let members: Vec<usize> = (0..frames.len()).filter(|&i| &frames[i].group == g && frames[i].used).collect();
        if members.is_empty() {
            report_groups.push(json!({"name": g, "frames": 0}));
            continue;
        }
        // Normalize to the group's best frame.
        let best = *members.iter().max_by(|&&a, &&b| frames[a].quality.total_cmp(&frames[b].quality)).unwrap_or(&members[0]);
        let (ref_med, ref_mad) = (frames[best].info.median, frames[best].info.mad);
        let mut spools = Vec::new();
        let mut scales = Vec::new();
        for &i in &members {
            let Some(a) = frames[i].alignment else { continue };
            ctx.check()?;
            ctx.progress(0.4 + 0.5 * placed_so_far as f32 / to_place, &format!("{g}: resampling frame {} of {}", spools.len() + 1, members.len()));
            placed_so_far += 1;
            let opened = open_calibrated(&frames[i].path, masters.as_ref())?;
            let warped: Vec<Plane> = opened.planes.iter().map(|pl| resample::warp(pl, &a.transform, grid, set.interpolation, set.clamp)).collect();
            spools.push(Spool::write(&warped)?);
            let info = &frames[i].info;
            let weight = match set.weights {
                Weights::Equal => 1.0,
                Weights::Noise => {
                    let scaled_noise = info.noise * if info.mad > 1e-9 { ref_mad / info.mad } else { 1.0 };
                    if scaled_noise > 1e-9 { 1.0 / (scaled_noise * scaled_noise) } else { 1.0 }
                }
                Weights::Quality => frames[i].quality.max(1e-6),
            };
            scales.push(FrameScale::new(set.normalization, info.median, info.mad, ref_med, ref_mad, weight));
        }
        // Weights relative to the largest, for readable reports.
        let top = scales.iter().map(|s| s.weight).fold(0.0f32, f32::max).max(1e-12);
        scales.iter_mut().for_each(|s| s.weight /= top);

        // 5. Combine strip by strip.
        let rows = (STRIP_SAMPLES / (spools.len().max(1) * w.max(1))).clamp(1, h.max(1));
        let mut result = vec![0.0f32; plane_len * colours];
        let mut rejected = vec![0.0f32; plane_len];
        let mut coverage = vec![0.0f32; plane_len];
        let n_frames = spools.len() as f32;
        ctx.progress(0.4 + 0.5 * placed_so_far as f32 / to_place, &format!("{g}: combining {} frames", spools.len()));
        for c in 0..colours {
            let mut y = 0;
            while y < h {
                ctx.check()?;
                let len = rows.min(h - y) * w;
                let start = y * w;
                let strips: Vec<Vec<f32>> = spools.iter_mut().map(|sp| sp.read(c, plane_len, start, len)).collect::<Result<_>>()?;
                let slices: Vec<&[f32]> = strips.iter().map(Vec::as_slice).collect();
                let combined = combine_rows(&slices, &scales, &set.integration, len);
                for (k, px) in combined.iter().enumerate() {
                    result[c * plane_len + start + k] = px.value;
                    if c == 0 {
                        let seen = f32::from(px.kept + px.low + px.high);
                        rejected[start + k] = if seen > 0.0 { f32::from(px.low + px.high) / seen } else { 0.0 };
                        coverage[start + k] = f32::from(px.kept + px.low + px.high) / n_frames.max(1.0);
                    }
                }
                y += rows;
            }
        }
        drop(spools);

        // 6. The group's layer (and its maps).
        let name = format!("{g} ({} frames)", members.len());
        let layer = pixel_layer(&name, fmt, w, h, colours, |i, c| result[c * plane_len + i]);
        doc.layers.push(layer);
        if set.rejection_map {
            let mut l = pixel_layer(&format!("{g}: rejected share"), fmt, w, h, colours, |i, _| rejected[i]);
            l.visible = false;
            doc.layers.push(l);
        }
        if set.coverage_map {
            let mut l = pixel_layer(&format!("{g}: frame coverage"), fmt, w, h, colours, |i, _| coverage[i]);
            l.visible = false;
            doc.layers.push(l);
        }
        report_groups.push(json!({"name": g, "frames": members.len(), "layer": name}));
    }
    if doc.layers.is_empty() {
        return Err(EngineError::Other("no frame was stacked".into()));
    }
    let report: Vec<Value> = frames
        .iter()
        .enumerate()
        .map(|(i, f)| {
            json!({
                "path": f.path,
                "group": f.group,
                "used": f.used,
                "reference": i == reference,
                "stars": f.info.field.stars.len(),
                "fwhm": f.info.field.median_fwhm(),
                "noise": f.info.noise,
                "quality": f.quality,
                "matched": f.alignment.map(|a| a.matched),
                "alignmentRms": f.alignment.map(|a| a.rms),
                "note": f.note,
            })
        })
        .collect();
    let report = json!({
        "width": w,
        "height": h,
        "reference": frames[reference].path,
        "groups": report_groups,
        "frames": report,
        "failed": failed,
        "calibration": masters.as_ref().map(|m| m.report.clone()),
    });
    Ok((doc, report))
}

/// A pixel layer of `w` × `h` with colour channel `c` of pixel `i` from `value(i, c)`; pixels
/// without data (NaN) are transparent.
fn pixel_layer(name: &str, fmt: photocraft_color::PixelFormat, w: usize, h: usize, colours: usize, value: impl Fn(usize, usize) -> f32) -> Layer {
    let mut layer = Layer::raster(name, fmt);
    let n = colours + usize::from(fmt.alpha);
    let mut data = vec![0.0f32; w * h * n];
    for (i, px) in data.chunks_exact_mut(n).enumerate() {
        let mut covered = true;
        for (c, v) in px.iter_mut().take(colours).enumerate() {
            let x = value(i, c);
            covered &= x.is_finite();
            *v = if x.is_finite() { x } else { 0.0 };
        }
        if fmt.alpha {
            px[colours] = if covered { 1.0 } else { 0.0 };
        }
    }
    if let Some(surface) = layer.surface_mut() {
        surface.write_region(Rect::new(0, 0, w as i32, h as i32), &data);
    }
    layer
}

/// The command spec.
pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: STACK,
        label: "Stack Frames…",
        menu: &["File", "Astro"],
        shortcut: None,
        params: r##"{"files":[str]?,"folder":str?,"reference":str?,"groupBy":"filter|all"="filter","sessions":"together|separate"="together","subset":"all|odd|even"="all","keepPercent":1..100=100,"combine":"average|median"="average","weights":"noise|equal|quality"="noise","normalization":"scaled|additive|multiplicative|none"="scaled","rejection":"winsorized|sigma|linearFit|percentile|minMax|none"="winsorized","low":0..20?,"high":0..20?,"transform":"affine|similarity|projective"="affine","tolerance":0.5..20=2,"interpolation":"lanczos3|bicubic|bilinear|nearest"="lanczos3","clamp":bool=true,"frame":"reference|union|overlap"="reference","rejectionMap":bool=false,"coverageMap":bool=false,"bias":[str]|path?,"darks":[str]|path?,"flats":[str]|path?} → {document,width,height,reference,groups,frames,failed,calibration} (aligns the frames in files and folder to the best one, or to reference, by their stars (a reference that is not among them is only aligned to, not stacked, so stacks of different frames share one grid), and stacks them into a new 32-bit document with one layer per filter (FITS FILTER card; groupBy all for one). sessions separate stacks each night (DATE-OBS) apart. subset odd or even uses every other frame of each group, by time. keepPercent keeps the best frames by star sharpness, star count and noise. low/high are the rejection limits below and above: sigmas (winsorized, sigma, linearFit; default 4 and 3), a fraction of the median (percentile; 0.2 and 0.1) or a count (minMax; 1 and 1). weights noise favours cleaner frames. frame union covers every frame (a mosaic), overlap only where all frames overlap. clamp stops interpolation rings. The maps are hidden layers: the share of values rejected, and the share of frames covering each pixel. bias, darks and flats each name a folder or list of calibration frames, combined into a master, or one master file; lights are corrected as (light - dark, else bias) / flat, the master flat normalized to 1. Camera raws are read as linear sensor data, one pixel per 2x2 Bayer cell)"##,
        enabled: |_| Ok(()),
        run,
        journal: false,
    }]
}

#[cfg(not(target_arch = "wasm32"))]
mod calibrate;

#[cfg(test)]
mod tests;
