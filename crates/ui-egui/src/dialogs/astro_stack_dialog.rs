//! File › Astro › Stack Frames…: a hosted form over `file.astro.stack`. The frames (a list or a
//! folder) and the reference come first; the calibration frames (bias, darks and flats: each a
//! folder, a list or one master file), alignment and integration choices follow in three groups
//! that can be folded away. OK starts the stack as a background job: the status bar
//! shows its progress and it can be cancelled; the result opens as a new document.

use std::path::{Path, PathBuf};

use craft::ui::contract::Bind;
use craft::ui::dialog::DialogId;
use craft::ui::patterns::form_dialogs::{DialogFields, FieldValue, Param, ParamDialog, ParamKind, ParamResult};
use craft::ui::runtime::env::Label;
use craft::ui::value_drag::SliderScale;
use serde_json::{Map, Value, json};

use crate::PhotocraftApp;
use crate::dialogs::params;

/// The command id, which is also the dialog's key.
pub const COMMAND: &str = photocraft_engine::stack_cmds::STACK;

/// The reference choice that lets the command pick the best frame.
const AUTO: &str = "auto";

/// Whether `key` is this dialog's key.
pub(crate) fn owns(key: &str) -> bool {
    key == COMMAND
}

/// `(id, label)` options of a choice row.
fn options(items: &[(&str, &str)]) -> Vec<(String, Label)> {
    items.iter().map(|(id, label)| ((*id).to_owned(), Label::from((*label).to_owned()))).collect()
}

fn choice(key: &str, label: &str, items: &[(&str, &str)], default: &str) -> Param {
    Param::new(key, Label::from(label.to_owned()), ParamKind::choice(options(items), Some(default.to_owned())))
}

/// The low and high limits a rejection method starts with.
fn limits(method: &str) -> (f64, f64) {
    match method {
        "percentile" => (0.2, 0.1),
        "minMax" => (1.0, 1.0),
        _ => (4.0, 3.0),
    }
}

/// A new rejection method resets the limits to its own defaults, as the units differ.
fn rejection_changed(fields: &mut DialogFields) {
    let (low, high) = limits(fields.text("rejection").unwrap_or("winsorized"));
    fields.set("low", low);
    fields.set("high", high);
}

/// The low and high limit rows, labelled in the unit of the chosen rejection method.
fn limit_rows(method: &str) -> [Param; 2] {
    let (low, high) = match method {
        "percentile" => (tl!("Low limit (share of the median)"), tl!("High limit (share of the median)")),
        "minMax" => (tl!("Lowest values dropped"), tl!("Highest values dropped")),
        "none" => (tl!("Low limit"), tl!("High limit")),
        _ => (tl!("Low limit (noise sigmas)"), tl!("High limit (noise sigmas)")),
    };
    let (dl, dh) = limits(method);
    let not_none = ["winsorized", "sigma", "linearFit", "percentile", "minMax"].map(FieldValue::from);
    [
        Param::number("low", low, dl, 0.1, 2).bounds(Some(0.0), Some(20.0)).enabled_when_in("rejection", not_none.clone()),
        Param::number("high", high, dh, 0.1, 2).bounds(Some(0.0), Some(20.0)).enabled_when_in("rejection", not_none),
    ]
}

/// Every row except the reference and the limits, which depend on other values.
fn rows(open_files: Vec<PathBuf>) -> Vec<Param> {
    vec![
        Param::section(tl!("Frames")),
        Param::files("files", tl!("Light frames")).folder_mode(true).open_files(open_files),
        choice("groupBy", tl!("Stacks"), &[("filter", tl!("One per filter")), ("all", tl!("All frames in one"))], "filter"),
        choice("sessions", tl!("Nights"), &[("together", tl!("Combined")), ("separate", tl!("Each night apart"))], "together"),
        choice(
            "subset",
            tl!("Frames used"),
            &[("all", tl!("Every frame")), ("odd", tl!("1st, 3rd, 5th… frame by time")), ("even", tl!("2nd, 4th, 6th… frame by time"))],
            "all",
        ),
        Param::new("keepPercent", tl!("Keep the best (%)"), ParamKind::range(1.0, 100.0, 100.0, SliderScale::Linear)).decimals(0),
        Param::group(tl!("Calibration")),
        Param::files("bias", tl!("Bias frames")).folder_mode(true),
        Param::files("darks", tl!("Dark frames")).folder_mode(true),
        Param::files("flats", tl!("Flat frames")).folder_mode(true),
        Param::group(tl!("Alignment")),
        choice(
            "transform",
            tl!("Model"),
            &[("affine", tl!("Affine")), ("similarity", tl!("Shift, rotation and scale")), ("projective", tl!("Projective"))],
            "affine",
        ),
        Param::number("tolerance", tl!("Star match tolerance (px)"), 2.0, 0.5, 1).bounds(Some(0.5), Some(20.0)),
        choice(
            "interpolation",
            tl!("Resampling"),
            &[("lanczos3", tl!("Lanczos-3")), ("bicubic", tl!("Bicubic")), ("bilinear", tl!("Bilinear")), ("nearest", tl!("Nearest pixel"))],
            "lanczos3",
        ),
        Param::new("clamp", tl!("Prevent dark rings around stars"), ParamKind::bool(true)),
        choice(
            "frame",
            tl!("Result covers"),
            &[("reference", tl!("The reference frame")), ("union", tl!("Every frame (mosaic)")), ("overlap", tl!("Only where all frames overlap"))],
            "reference",
        ),
        Param::group(tl!("Integration")),
        choice("combine", tl!("Combine by"), &[("average", tl!("Average")), ("median", tl!("Median"))], "average"),
        choice(
            "weights",
            tl!("Frame weights"),
            &[("noise", tl!("Cleaner frames count more")), ("quality", tl!("Sharper frames count more")), ("equal", tl!("Equal"))],
            "noise",
        ),
        choice(
            "normalization",
            tl!("Match frames by"),
            &[
                ("scaled", tl!("Sky level and spread")),
                ("additive", tl!("Sky level (offset)")),
                ("multiplicative", tl!("Sky level (scale)")),
                ("none", tl!("Nothing")),
            ],
            "scaled",
        ),
        choice(
            "rejection",
            tl!("Outlier rejection"),
            &[
                ("winsorized", tl!("Winsorized sigma clipping")),
                ("sigma", tl!("Sigma clipping")),
                ("linearFit", tl!("Linear fit clipping")),
                ("percentile", tl!("Distance from the median")),
                ("minMax", tl!("Drop the lowest and highest")),
                ("none", tl!("None")),
            ],
            "winsorized",
        )
        .on_change(rejection_changed),
        Param::new("rejectionMap", tl!("Add a map of rejected values"), ParamKind::bool(false)),
        Param::new("coverageMap", tl!("Add a map of frame coverage"), ParamKind::bool(false)),
    ]
}

/// Opens Stack Frames… with the remembered settings.
pub fn open(app: &mut PhotocraftApp) -> DialogId {
    let rows = rows(open_files(app));
    params::open_param(app, COMMAND, DialogFields::new(), Value::Null, move |fields: &mut DialogFields| {
        let ready = frames(fields).is_some();
        let mut rows = rows.clone();
        // The reference row lists the frames, after the list itself.
        let at = rows.iter().position(|row| row.key == "files").map_or(rows.len(), |i| i + 1);
        rows.insert(at, reference_row(fields));
        // The limits follow the rejection method, labelled in its unit.
        let at = rows.iter().position(|row| row.key == "rejection").map_or(rows.len(), |i| i + 1);
        let method = fields.text("rejection").unwrap_or("winsorized").to_owned();
        for (k, row) in limit_rows(&method).into_iter().enumerate() {
            rows.insert(at + k, row);
        }
        let title = Label::from(tl!("Stack Frames").to_owned());
        ParamDialog::command(COMMAND, title, rows).values(Bind::bound(fields)).ok_enabled(ready)
    })
}

/// The reference choice: the best frame, or one of the listed frames by name.
fn reference_row(fields: &DialogFields) -> Param {
    let mut items = vec![(AUTO.to_owned(), Label::from(tl!("The best frame (automatic)").to_owned()))];
    for path in listed(fields) {
        let name = Path::new(&path).file_name().map_or_else(|| path.clone(), |n| n.to_string_lossy().into_owned());
        items.push((path, Label::from(name)));
    }
    Param::new("reference", tl!("Align to"), ParamKind::choice(items, Some(AUTO.to_owned()))).searchable()
}

/// The open documents that have a file (what Add Open Files adds).
fn open_files(app: &PhotocraftApp) -> Vec<PathBuf> {
    app.session.documents().iter().filter_map(|d| d.path.clone()).map(PathBuf::from).collect()
}

/// The light frames in the list (in Folder mode, the folder's images as the host listed them).
fn listed(fields: &DialogFields) -> Vec<String> {
    paths(fields, "files")
}

/// The paths in the list of files row `key`.
fn paths(fields: &DialogFields, key: &str) -> Vec<String> {
    fields
        .list(key)
        .unwrap_or_default()
        .iter()
        .filter_map(|v| match v {
            FieldValue::Text(path) => Some(path.clone()),
            _ => None,
        })
        .collect()
}

/// The frames OK stacks, as the command's `files` or `folder` parameter. `None` (and OK
/// disabled) until there is a folder or at least two files.
fn frames(fields: &DialogFields) -> Option<(&'static str, Value)> {
    if fields.bool("files.useFolder").unwrap_or(false) {
        let folder = fields.text("files.folder").filter(|f| !f.is_empty())?;
        return Some(("folder", json!(folder)));
    }
    let list = listed(fields);
    (list.len() >= 2).then(|| ("files", json!(list)))
}

/// A calibration row's frames, as the command takes them: the folder (in Folder mode) or the
/// listed files; `None` when it names none.
fn calibration(fields: &DialogFields, key: &str) -> Option<Value> {
    if fields.bool(&format!("{key}.useFolder")).unwrap_or(false) {
        return fields.text(&format!("{key}.folder")).filter(|f| !f.is_empty()).map(|f| json!(f));
    }
    let list = paths(fields, key);
    (!list.is_empty()).then(|| json!(list))
}

/// The command's parameters from the form.
pub(crate) fn command_params(fields: &DialogFields) -> Option<Value> {
    let (key, frames) = frames(fields)?;
    let mut p = Map::new();
    p.insert(key.to_owned(), frames);
    for key in ["groupBy", "sessions", "subset", "transform", "interpolation", "frame", "combine", "weights", "normalization", "rejection"] {
        if let Some(v) = fields.text(key) {
            p.insert(key.to_owned(), json!(v));
        }
    }
    for key in ["keepPercent", "tolerance", "low", "high"] {
        if let Some(v) = fields.number(key) {
            p.insert(key.to_owned(), json!(v));
        }
    }
    for key in ["clamp", "rejectionMap", "coverageMap"] {
        if let Some(v) = fields.bool(key) {
            p.insert(key.to_owned(), json!(v));
        }
    }
    for key in ["bias", "darks", "flats"] {
        if let Some(v) = calibration(fields, key) {
            p.insert(key.to_owned(), v);
        }
    }
    if let Some(reference) = fields.text("reference").filter(|r| *r != AUTO && !r.is_empty()) {
        p.insert("reference".to_owned(), json!(reference));
    }
    Some(Value::Object(p))
}

/// OK: starts the stack.
pub(crate) fn run(app: &mut PhotocraftApp, _ctx: &egui::Context, result: ParamResult) {
    let Some(params) = command_params(&result.fields) else {
        app.ui.status = tl!("Add at least two frames, or a folder of them").to_string();
        app.ui.status_error = true;
        return;
    };
    match app.run(COMMAND, params) {
        Ok(_) => app.sync_views(),
        Err(error) => {
            app.ui.status = error;
            app.ui.status_error = true;
        }
    }
}

/// The images of `folder`, for the frames row in Folder mode.
pub(crate) fn listing(_app: &PhotocraftApp, folder: &Path) -> Vec<PathBuf> {
    photocraft_engine::file_cmds::list_images(&folder.to_string_lossy()).unwrap_or_default().into_iter().map(PathBuf::from).collect()
}

#[cfg(test)]
mod tests;
