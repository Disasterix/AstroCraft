//! Calibration for Stack Frames: master bias, dark and flat frames, and light frames corrected
//! with them before they are measured, aligned and stacked.
//!
//! Each of `bias`, `darks` and `flats` names a folder of frames (combined into a master here), a
//! list of frames, or one file that already is a master. Masters are combined like a stack
//! without alignment: an average with winsorized sigma clipping, strip by strip from temporary
//! files, so cosmic rays and satellite trails in the calibration frames drop out.
//!
//! A light frame is corrected as (light − dark) / flat. The master dark already holds the bias,
//! so the bias is subtracted only when there is no dark; flats have the bias taken off before
//! they are combined (scaled to each other's level, since flats vary in brightness), and the
//! master flat is divided by its own median per channel, so the correction keeps the light's
//! level. Camera raws arrive with the camera's black level already removed
//! ([`photocraft_io::raw::linear`]), so their bias is close to zero; darks still remove their
//! thermal glow and hot pixels.
//!
//! Masters are in the frames' own pixel grid (for camera raws: one pixel per 2×2 Bayer cell), so
//! they must come from the same camera, with the same size and orientation, as the lights.

use photocraft_algo::astro::stack::combine::{Combine, FrameScale, Integration, Normalization, Rejection};
use photocraft_algo::astro::stack::{Plane, combine_rows};
use serde_json::{Value, json};

use super::{Opened, STRIP_SAMPLES, Spool, open};
use crate::jobs::JobCtx;
use crate::{EngineError, Result};

/// Flat values below this share of the median are treated as this share: no division blows a
/// dust shadow's edge or a vignetted corner up into noise.
const FLAT_FLOOR: f32 = 0.05;

/// Where the calibration frames are.
#[derive(Clone, Debug, Default)]
pub(crate) struct Sources {
    bias: Vec<String>,
    darks: Vec<String>,
    flats: Vec<String>,
}

/// The frames a calibration parameter names: a folder's images, a list, or one file.
fn frames_of(p: &Value, key: &str) -> Result<Vec<String>> {
    match p.get(key) {
        Some(Value::String(path)) if !path.is_empty() => {
            if std::path::Path::new(path).is_dir() {
                crate::file_cmds::list_images(path)
            } else {
                Ok(vec![path.clone()])
            }
        }
        Some(Value::Array(list)) => Ok(list.iter().filter_map(Value::as_str).map(str::to_owned).collect()),
        _ => Ok(Vec::new()),
    }
}

impl Sources {
    pub(crate) fn from_params(p: &Value) -> Result<Sources> {
        Ok(Sources { bias: frames_of(p, "bias")?, darks: frames_of(p, "darks")?, flats: frames_of(p, "flats")? })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.bias.is_empty() && self.darks.is_empty() && self.flats.is_empty()
    }
}

/// The masters a stack corrects its lights with.
pub(crate) struct Masters {
    /// Subtracted from every light: the master dark, else the master bias.
    offset: Option<Vec<Plane>>,
    /// Divided into every light, normalized to a median of 1 per channel.
    flat: Option<Vec<Plane>>,
    /// What was built, for the command's report.
    pub(crate) report: Value,
}

fn size_error(path: &str, what: &str) -> EngineError {
    EngineError::Other(format!("{path}: its size or colours differ from the {what}; calibration frames must come from the same camera and orientation as the lights"))
}

fn same_shape(a: &[Plane], b: &[Plane]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.w == y.w && x.h == y.h)
}

/// Each plane of `planes` minus the matching plane of `minus`.
fn subtract(planes: &mut [Plane], minus: &[Plane]) {
    for (p, m) in planes.iter_mut().zip(minus) {
        p.data.iter_mut().zip(&m.data).for_each(|(v, d)| *v -= d);
    }
}

fn median(v: &[f32]) -> f32 {
    let mut s: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return 0.0;
    }
    let mid = s.len() / 2;
    *s.select_nth_unstable_by(mid, f32::total_cmp).1
}

/// The master of `paths`: one file is used as it is; more are combined. `minus` is taken off
/// each frame first; `scaled` matches the frames' levels to each other (for flats).
fn master(paths: &[String], minus: Option<&[Plane]>, scaled: bool, label: &str, ctx: &JobCtx) -> Result<Vec<Plane>> {
    let mut spools = Vec::new();
    let mut scales = Vec::new();
    let mut shape: Option<Vec<Plane>> = None;
    let mut levels = Vec::new();
    for (k, path) in paths.iter().enumerate() {
        ctx.check()?;
        ctx.progress(0.0, &format!("{label}: reading frame {} of {}", k + 1, paths.len()));
        let Opened { mut planes, .. } = open(path)?;
        if let Some(m) = minus {
            if !same_shape(&planes, m) {
                return Err(size_error(path, "bias"));
            }
            subtract(&mut planes, m);
        }
        if paths.len() == 1 {
            return Ok(planes);
        }
        match &shape {
            Some(first) if !same_shape(first, &planes) => return Err(size_error(path, &format!("first of the {label}"))),
            Some(_) => {}
            None => shape = Some(planes.iter().map(|p| Plane { w: p.w, h: p.h, data: Vec::new() }).collect()),
        }
        levels.push(median(&planes[0].data));
        spools.push(Spool::write(&planes)?);
    }
    let Some(shape) = shape else { return Err(EngineError::Other(format!("no {label}"))) };
    let reference = levels.iter().copied().fold(0.0f32, f32::max).max(1e-9);
    for level in &levels {
        let method = if scaled { Normalization::Multiplicative } else { Normalization::None };
        scales.push(FrameScale::new(method, *level, 1.0, reference, 1.0, 1.0));
    }
    let integration = Integration { combine: Combine::Average, rejection: Rejection::Winsorized, low: 3.0, high: 3.0 };
    let (w, h) = (shape[0].w, shape[0].h);
    let plane_len = w * h;
    let rows = (STRIP_SAMPLES / (spools.len().max(1) * w.max(1))).clamp(1, h.max(1));
    let mut out = Vec::with_capacity(shape.len());
    for c in 0..shape.len() {
        ctx.progress(0.0, &format!("{label}: combining {} frames", spools.len()));
        let mut data = vec![0.0f32; plane_len];
        let mut y = 0;
        while y < h {
            ctx.check()?;
            let (start, len) = (y * w, rows.min(h - y) * w);
            let strips: Vec<Vec<f32>> = spools.iter_mut().map(|sp| sp.read(c, plane_len, start, len)).collect::<Result<_>>()?;
            let slices: Vec<&[f32]> = strips.iter().map(Vec::as_slice).collect();
            for (k, px) in combine_rows(&slices, &scales, &integration, len).iter().enumerate() {
                data[start + k] = px.value;
            }
            y += rows;
        }
        out.push(Plane { w, h, data });
    }
    Ok(out)
}

impl Masters {
    /// The masters of `src`; `None` when it names no calibration frames.
    pub(crate) fn build(src: &Sources, ctx: &JobCtx) -> Result<Option<Masters>> {
        if src.is_empty() {
            return Ok(None);
        }
        let bias = (!src.bias.is_empty()).then(|| master(&src.bias, None, false, "bias frames", ctx)).transpose()?;
        let dark = (!src.darks.is_empty()).then(|| master(&src.darks, None, false, "dark frames", ctx)).transpose()?;
        let flat = match src.flats.is_empty() {
            true => None,
            false => {
                let mut flat = master(&src.flats, bias.as_deref(), true, "flat frames", ctx)?;
                for p in &mut flat {
                    let m = median(&p.data);
                    if m <= 0.0 {
                        return Err(EngineError::Other("the master flat is dark: are the flat frames flats?".into()));
                    }
                    p.data.iter_mut().for_each(|v| *v = (*v / m).max(FLAT_FLOOR));
                }
                Some(flat)
            }
        };
        if let (Some(b), Some(f)) = (&bias, &flat)
            && !same_shape(b, f)
        {
            return Err(size_error("the master flat", "master bias"));
        }
        let report = json!({
            "bias": src.bias.len(),
            "darks": src.darks.len(),
            "flats": src.flats.len(),
        });
        Ok(Some(Masters { offset: dark.or(bias), flat, report }))
    }

    /// Corrects the light frame `planes` (read from `path`).
    pub(crate) fn apply(&self, planes: &mut [Plane], path: &str) -> Result<()> {
        if let Some(offset) = &self.offset {
            if !same_shape(planes, offset) {
                return Err(size_error(path, "master dark or bias"));
            }
            subtract(planes, offset);
        }
        if let Some(flat) = &self.flat {
            if !same_shape(planes, flat) {
                return Err(size_error(path, "master flat"));
            }
            for (p, f) in planes.iter_mut().zip(flat) {
                p.data.iter_mut().zip(&f.data).for_each(|(v, d)| *v /= d);
            }
        }
        Ok(())
    }
}

/// [`open`], then the light corrected with `masters` when there are any.
pub(crate) fn open_calibrated(path: &str, masters: Option<&Masters>) -> Result<Opened> {
    let mut opened = open(path)?;
    if let Some(m) = masters {
        m.apply(&mut opened.planes, path)?;
    }
    Ok(opened)
}
