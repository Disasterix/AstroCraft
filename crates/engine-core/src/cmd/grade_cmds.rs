//! `file.astro.gradeFrames`: measures astronomical frames and says which are worth stacking,
//! without opening a document.
//!
//! Each frame is measured on linear data: camera raws from their sensor data (one pixel per
//! 2×2 Bayer cell, no developing), FITS and other images as stored. The measures are the star
//! count, their median FWHM (sharpness) and elongation (trailing), the sky level, the noise, the
//! clipped share and the stacker's quality score. Camera raws give their camera, exposure, ISO
//! and time from EXIF; FITS from their header cards.
//!
//! Frames are then grouped: same folder, camera, exposure, ISO, filter and night. Within each
//! group a frame is judged against the group's median, since what is sharp or dark depends on
//! the optics and the sky. Frames without stars are called calibration frames (flats when
//! bright, darks or bias when not). Each group gets a verdict on how useful it is as a whole.

use photocraft_algo::astro::stack::{Plane, analyze_with, quality, stars};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::stack_cmds::{card, collect_files, luminance, open_bytes, session_of};
use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

pub const GRADE: &str = "file.astro.gradeFrames";

/// Stars counted per frame at most.
const MAX_STARS: usize = 20_000;
/// Frames measured at once: each takes a few hundred MB for a large sensor.
const WORKERS: usize = 4;

/// A lost-star share, sharpness and trailing limit, relative to the group's median.
const FEW_STARS: f32 = 0.5;
const SOFT: f32 = 1.5;
const TRAILED_ABOVE_MEDIAN: f32 = 0.2;
/// Elongation that is trailing whatever the group does.
const TRAILED: f32 = 0.6;
/// Fewer stars than this is not a usable light frame.
const MIN_STARS: usize = 20;
/// Clipped share above which a frame is overexposed.
const OVEREXPOSED: f32 = 0.02;

#[derive(Clone, Debug, Default)]
struct Measure {
    path: String,
    error: Option<String>,
    camera: Option<String>,
    exposure: Option<f64>,
    iso: Option<f64>,
    filter: Option<String>,
    date: Option<String>,
    session: Option<String>,
    size: (usize, usize),
    stars: usize,
    fwhm: Option<f32>,
    elongation: Option<f32>,
    sky: f32,
    noise: f32,
    clipped: f32,
    quality: f32,
}

/// An EXIF date ("2021:01:14 21:03:55") as a FITS-style one ("2021-01-14T21:03:55").
fn exif_date(d: &str) -> String {
    match d.get(..19).filter(|s| s.is_ascii()).map(str::as_bytes) {
        Some(b) if b[4] == b':' && b[7] == b':' => format!("{}-{}-{}T{}", &d[0..4], &d[5..7], &d[8..10], &d[11..19]),
        _ => d.to_owned(),
    }
}

fn card_num(cards: &[(String, String)], keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|k| card(cards, k)?.parse::<f64>().ok()).filter(|v| v.is_finite())
}

fn measure(path: &str) -> Measure {
    let mut m = Measure { path: path.to_owned(), ..Measure::default() };
    let bytes = match crate::file_cmds::read_file(path) {
        Ok(b) => b,
        Err(e) => {
            m.error = Some(e.to_string());
            return m;
        }
    };
    let (planes, clipped) = if photocraft_io::raw::is_raw(&bytes) {
        let exif = photocraft_algo::exif::read(&bytes);
        m.exposure = exif.exposure_time.filter(|v| v.is_finite() && *v > 0.0);
        m.iso = exif.iso.filter(|v| v.is_finite() && *v > 0.0);
        m.date = exif.date_taken.as_deref().map(exif_date);
        m.camera = exif.model.clone();
        match photocraft_io::raw::linear::linear_planes(&bytes) {
            Ok(lp) => {
                m.camera = m.camera.or(lp.model);
                let (w, h) = (lp.width, lp.height);
                (lp.planes.into_iter().map(|data| Plane { w, h, data }).collect::<Vec<_>>(), lp.clipped)
            }
            Err(e) => {
                m.error = Some(format!("{path}: {e}"));
                return m;
            }
        }
    } else {
        match open_bytes(path, &bytes) {
            Ok(o) => {
                m.exposure = card_num(&o.cards, &["EXPTIME", "EXPOSURE"]);
                m.iso = card_num(&o.cards, &["GAIN", "ISOSPEED"]);
                m.filter = card(&o.cards, "FILTER").filter(|f| !f.is_empty()).map(str::to_owned);
                m.date = card(&o.cards, "DATE-OBS").filter(|d| !d.is_empty()).map(str::to_owned);
                m.camera = card(&o.cards, "INSTRUME").or_else(|| card(&o.cards, "TELESCOP")).filter(|c| !c.is_empty()).map(str::to_owned);
                let n = o.planes.iter().map(|p| p.data.len()).sum::<usize>().max(1);
                let clipped = o.planes.iter().flat_map(|p| &p.data).filter(|v| **v >= 0.98).count() as f32 / n as f32;
                (o.planes, clipped)
            }
            Err(e) => {
                m.error = Some(e.to_string());
                return m;
            }
        }
    };
    m.session = m.date.as_deref().and_then(session_of);
    let lum = luminance(&planes);
    drop(planes);
    let info = analyze_with(&lum, MAX_STARS);
    m.size = (lum.w, lum.h);
    m.stars = info.field.stars.len();
    m.fwhm = info.field.median_fwhm();
    m.elongation = stars::elongation(&lum, &info.field);
    m.sky = info.median;
    m.noise = info.noise;
    m.clipped = clipped;
    m.quality = quality(&info);
    m
}

fn median(mut v: Vec<f32>) -> Option<f32> {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return None;
    }
    v.sort_by(f32::total_cmp);
    Some(v[v.len() / 2])
}

/// The group a frame belongs to: folder, camera, exposure, ISO or gain, filter, night.
fn group_key(m: &Measure) -> String {
    let folder = std::path::Path::new(&m.path).parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    // Exposures within a factor of two of each other are one group: timed or bulb exposures
    // differ by a few seconds from frame to frame.
    let exposure = m.exposure.filter(|e| *e > 0.0).map_or("?".to_owned(), |e| format!("~{:.0}s", 2f64.powf(e.log2().round())));
    let iso = m.iso.map_or("?".to_owned(), |i| format!("{i:.0}"));
    format!(
        "{folder} | {} | {exposure} | {iso} | {} | {}",
        m.camera.as_deref().unwrap_or("?"),
        m.filter.as_deref().unwrap_or("-"),
        m.session.as_deref().unwrap_or("?")
    )
}

fn round(v: f32, digits: i32) -> f64 {
    let f = 10f64.powi(digits);
    (f64::from(v) * f).round() / f
}

/// The report: every frame with its measures and verdict, and every group with its verdict.
fn grade(frames: Vec<Measure>) -> Value {
    let mut groups: BTreeMap<String, Vec<Measure>> = BTreeMap::new();
    let mut failed = Vec::new();
    for m in frames {
        match &m.error {
            Some(e) => failed.push(json!({"path": m.path, "error": e})),
            None => groups.entry(group_key(&m)).or_default().push(m),
        }
    }
    let mut out_frames = Vec::new();
    let mut out_groups = Vec::new();
    for (key, members) in groups {
        let is_light = |m: &Measure| m.stars >= 5;
        let lights: Vec<&Measure> = members.iter().filter(|m| is_light(m)).collect();
        let med_stars = median(lights.iter().map(|m| m.stars as f32).collect()).unwrap_or(0.0);
        let med_fwhm = median(lights.iter().filter_map(|m| m.fwhm).collect());
        let med_elong = median(lights.iter().filter_map(|m| m.elongation).collect());
        let med_sky = median(lights.iter().map(|m| m.sky).collect()).unwrap_or(0.0);
        let sky_spread = 1.4826 * median(lights.iter().map(|m| (m.sky - med_sky).abs()).collect()).unwrap_or(0.0);
        let best = lights.iter().map(|m| m.quality).fold(0.0f32, f32::max).max(1e-12);
        let mut kept = 0usize;
        let mut flats = 0usize;
        let mut darks = 0usize;
        for m in &members {
            let mut reasons: Vec<&str> = Vec::new();
            let kind = if is_light(m) {
                if m.stars < MIN_STARS {
                    reasons.push("too few stars");
                } else if (m.stars as f32) < FEW_STARS * med_stars {
                    reasons.push("lost stars (clouds, haze or dew)");
                }
                if let (Some(f), Some(mf)) = (m.fwhm, med_fwhm)
                    && f > SOFT * mf
                {
                    reasons.push("soft stars (focus, seeing or shake)");
                }
                if let Some(e) = m.elongation
                    && (e > TRAILED || med_elong.is_some_and(|me| e > me + TRAILED_ABOVE_MEDIAN))
                {
                    reasons.push("trailed stars (tracking, wind or shake)");
                }
                if m.sky > med_sky + 5.0 * sky_spread && m.sky > 1.3 * med_sky {
                    reasons.push("bright sky (clouds, moon or twilight)");
                }
                if m.clipped > OVEREXPOSED {
                    reasons.push("overexposed");
                }
                if reasons.is_empty() {
                    kept += 1;
                }
                "light"
            } else if m.sky > 0.1 {
                flats += 1;
                "flat"
            } else {
                darks += 1;
                "darkOrBias"
            };
            out_frames.push(json!({
                "path": m.path,
                "group": key,
                "kind": kind,
                "keep": kind == "light" && reasons.is_empty(),
                "reasons": reasons,
                "score": if kind == "light" { round(100.0 * m.quality / best, 1) } else { 0.0 },
                "stars": m.stars,
                "fwhm": m.fwhm.map(|v| round(v, 2)),
                "elongation": m.elongation.map(|v| round(v, 3)),
                "sky": round(m.sky, 5),
                "noise": round(m.noise, 6),
                "clipped": round(m.clipped, 5),
                "camera": m.camera,
                "exposure": m.exposure,
                "iso": m.iso,
                "filter": m.filter,
                "date": m.date,
                "session": m.session,
                "width": m.size.0,
                "height": m.size.1,
            }));
        }
        let mut problems: Vec<&str> = Vec::new();
        if kept < 5 {
            problems.push("fewer than 5 good frames");
        }
        if med_elong.is_some_and(|e| e > 0.5) {
            problems.push("stars trailed or stretched throughout");
        }
        if !lights.is_empty() && med_stars < 50.0 {
            problems.push("few stars throughout");
        }
        let verdict = match (lights.is_empty(), problems.is_empty(), kept >= 10) {
            (true, _, _) => "calibration",
            (false, true, true) => "good",
            (false, true, false) => "usable",
            (false, false, _) => "poor",
        };
        out_groups.push(json!({
            "group": key,
            "frames": members.len(),
            "lights": lights.len(),
            "kept": kept,
            "flats": flats,
            "darksOrBias": darks,
            "medianStars": med_stars,
            "medianFwhm": med_fwhm.map(|v| round(v, 2)),
            "medianElongation": med_elong.map(|v| round(v, 3)),
            "medianSky": round(med_sky, 5),
            "verdict": verdict,
            "problems": problems,
        }));
    }
    json!({"frames": out_frames, "groups": out_groups, "failed": failed})
}

fn run(s: &mut Session, p: &Value) -> Result<Value> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (s, p);
        Err(EngineError::Other("grading reads files, which the web version cannot".into()))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let files = collect_files(p)?;
        if files.is_empty() {
            return Err(EngineError::BadParams { cmd: GRADE.into(), msg: "give frames in `files` or a `folder` holding them".into() });
        }
        crate::jobs::run(s, "Grade Frames", false, move |ctx| measure_all(&files, ctx), |_, report: Value| Ok(report))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn measure_all(files: &[String], ctx: &crate::jobs::JobCtx) -> Result<Value> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(WORKERS).build().map_err(|e| EngineError::Other(e.to_string()))?;
    let done = AtomicUsize::new(0);
    let total = files.len();
    let measured: Vec<Option<Measure>> = pool.install(|| {
        files
            .par_iter()
            .map(|path| {
                if ctx.cancelled() {
                    return None;
                }
                let m = measure(path);
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                ctx.progress(n as f32 / total as f32, &format!("Measured frame {n} of {total}"));
                Some(m)
            })
            .collect()
    });
    ctx.check()?;
    Ok(grade(measured.into_iter().flatten().collect()))
}

/// The command spec.
pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: GRADE,
        label: "Grade Frames",
        menu: &[],
        shortcut: None,
        params: r##"{"files":[str]?,"folder":str?} → {frames,groups,failed} (measures the frames in files and folder — camera raws on their linear sensor data, FITS and other images as stored — and grades them for stacking. Each frame: kind (light, flat, darkOrBias), keep, reasons (too few stars; lost stars: clouds, haze or dew; soft stars; trailed stars; bright sky; overexposed), score (0–100 against the best of its group), stars, fwhm and elongation (0 round, toward 1 trailed) of the stars, sky, noise and clipped share, and camera, exposure, iso, filter, date and session from EXIF or the FITS header. Frames are judged within their group: same folder, camera, exposure (within a factor of two), ISO, filter and night. Each group: counts, medians and a verdict: good (10 or more kept), usable, poor (with problems) or calibration)"##,
        enabled: |_| Ok(()),
        run,
        journal: false,
    }]
}

#[cfg(test)]
mod tests;
