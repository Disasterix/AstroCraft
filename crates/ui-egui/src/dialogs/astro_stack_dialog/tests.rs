use std::sync::Arc;

use craft::host::ScriptedFiles;
use craft::ui::patterns::form_dialogs::HostedParamDialog;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use super::*;

fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let files: Arc<dyn craft::host::Files> = Arc::new(ScriptedFiles::answering(vec![]));
    Harness::builder().with_size(vec2(1440.0, 1000.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services { files: Some(files), ..Default::default() })
    })
}

fn fields<'a>(h: &'a Harness<'_, Box<PhotocraftApp>>, id: DialogId) -> &'a DialogFields {
    h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).expect("the dialog is open").fields()
}

fn set(h: &mut Harness<'_, Box<PhotocraftApp>>, id: DialogId, key: &str, value: serde_json::Value) {
    let ctx = h.ctx.clone();
    h.state_mut().framework.dialogs.set_json_field(&ctx, id, key, value).unwrap();
    h.run_steps(3);
}

#[test]
fn ok_waits_for_two_frames_or_a_folder() {
    let mut h = harness();
    let id = open(h.state_mut());
    h.run_steps(3);
    let disabled = |h: &Harness<'_, Box<PhotocraftApp>>| h.get_by_label("OK").accesskit_node().is_disabled();
    set(&mut h, id, "files", json!({"files": ["a.fits"], "folder": "", "useFolder": false}));
    assert!(disabled(&h), "one frame is not a stack");
    set(&mut h, id, "files", json!({"files": ["a.fits", "b.fits"], "folder": "", "useFolder": false}));
    assert!(!disabled(&h), "two frames are");
    set(&mut h, id, "files", json!({"files": [], "folder": "lights", "useFolder": true}));
    assert!(!disabled(&h), "a folder is");
    let p = command_params(fields(&h, id)).unwrap();
    assert_eq!(p["folder"], "lights");
    assert!(p.get("files").is_none(), "a folder replaces the list");
}

#[test]
fn the_form_maps_to_the_command_and_its_schema_accepts_it() {
    let mut h = harness();
    let id = open(h.state_mut());
    h.run_steps(3);
    set(&mut h, id, "files", json!({"files": ["n1/a.fits", "n1/b.fits", "n2/c.fits"], "folder": "", "useFolder": false}));
    // The automatic reference is left to the command; a listed frame is named.
    assert!(command_params(fields(&h, id)).unwrap().get("reference").is_none());
    set(&mut h, id, "reference", json!("n2/c.fits"));
    set(&mut h, id, "subset", json!("even"));
    set(&mut h, id, "keepPercent", json!(80));
    // Calibration: a folder of darks, a listed master flat, no bias.
    set(&mut h, id, "darks", json!({"files": [], "folder": "darks", "useFolder": true}));
    set(&mut h, id, "flats", json!({"files": ["masterflat.fits"], "folder": "", "useFolder": false}));
    let p = command_params(fields(&h, id)).unwrap();
    assert_eq!((&p["darks"], &p["flats"]), (&json!("darks"), &json!(["masterflat.fits"])));
    assert!(p.get("bias").is_none(), "no bias frames named, none sent");
    assert_eq!(p["reference"], "n2/c.fits");
    assert_eq!(p["subset"], "even");
    assert_eq!(p["files"].as_array().map(Vec::len), Some(3));
    // Every key the form sends is one the command declares.
    let spec = photocraft_engine::commands::find(COMMAND).unwrap();
    for key in p.as_object().unwrap().keys() {
        assert!(spec.params.contains(&format!("\"{key}\"")), "{key} is a parameter of {COMMAND}");
    }
}

#[test]
fn a_new_rejection_method_starts_from_its_own_limits() {
    let mut h = harness();
    let id = open(h.state_mut());
    h.run_steps(3);
    set(&mut h, id, "rejection", json!("sigma"));
    set(&mut h, id, "high", json!(2.5));
    let sigma_high = fields(&h, id).number("high");
    set(&mut h, id, "rejection", json!("minMax"));
    let f = fields(&h, id);
    assert!(f.number("high") != sigma_high, "the limit changed with the method");
    assert!(f.number("high").is_some_and(|v| v >= 1.0), "min/max drops whole values");
    assert!(h.query_by_label("Highest values dropped").is_some(), "the limit is labelled in the method's unit");
    set(&mut h, id, "rejection", json!("none"));
    assert!(h.get_by_label("High limit").accesskit_node().is_disabled(), "no limits without rejection");
}
