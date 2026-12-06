use super::*;
use photocraft_geom::Rect;
use serde_json::json;

const W: i32 = 48;
const H: i32 = 32;

/// A document with a pixel layer holding a dim, green-tinted sky with a left-to-right gradient.
fn session(depth: u32, mode: &str) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": W, "height": H, "depth": depth, "mode": mode})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.edit("sky", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        for x in 0..W {
            let v = 0.08 + 0.2 * x as f32 / W as f32;
            surf.fill_rect(Rect::new(x, 0, x + 1, H), &photocraft_raster::from_rgba(&surf.format(), [v, v * 1.6, v, 1.0]));
        }
        Ok(())
    })
    .unwrap();
    s
}

fn rgba(s: &Session, x: i32, y: i32) -> [f32; 4] {
    let d = s.active().unwrap();
    d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)
}

fn pixels(s: &Session) -> Vec<f32> {
    let d = s.active().unwrap();
    d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap().read_region(Rect::new(0, 0, W, H))
}

#[test]
fn every_astro_filter_changes_pixels_in_one_undoable_step_at_every_depth() {
    let params = [
        json!({}),
        json!({"palette": "shoLike"}),
        json!({"expression": "v * 0.5"}),
        json!({"gridSize": 6}),
        json!({}),
        // The test sky is a smooth ramp with no stars: sharpen it everywhere with a manual PSF.
        json!({"psf": "manual", "fwhm": 4, "protectBackground": false, "deringing": 0}),
        json!({}),
    ];
    assert_eq!(params.len(), IDS.len());
    for depth in [8, 16, 32] {
        for (id, p) in IDS.iter().zip(&params) {
            let mut s = session(depth, "rgb");
            if *id == NOISE_REDUCTION {
                // The test sky is noiseless; give Noise Reduction something to remove.
                s.execute(PIXEL_EXPRESSION, json!({"expression": "v + 0.04 * sin(x * 12.9898 + y * 78.233 + v * 43.1)"})).unwrap();
            }
            let before = pixels(&s);
            let steps = s.active().unwrap().history.past_len();
            s.execute(id, p.clone()).unwrap_or_else(|e| panic!("{id} at {depth}: {e}"));
            assert_ne!(pixels(&s), before, "{id} at {depth} changed nothing");
            assert_eq!(s.active().unwrap().history.past_len(), steps + 1, "{id}: one history step");
            s.execute("edit.undo", json!({})).unwrap();
            assert_eq!(pixels(&s), before, "{id} at {depth}: undo");
        }
    }
}

#[test]
fn remove_green_cast_lowers_green_and_records_its_name() {
    let mut s = session(16, "rgb");
    s.execute(REMOVE_COLOR_CAST, json!({})).unwrap();
    let p = rgba(&s, 20, 5);
    assert!(p[1] <= (p[0] + p[2]) / 2.0 + 1e-3, "{p:?}");
    assert_eq!(s.active().unwrap().history.undo_label(), Some("Remove Green Cast"));
}

#[test]
fn background_gradient_removal_flattens_the_sky() {
    let mut s = session(32, "rgb");
    let spread = |s: &Session| rgba(s, W - 2, 10)[0] - rgba(s, 1, 10)[0];
    let before = spread(&s);
    s.execute(BACKGROUND_EXTRACTION, json!({"gridSize": 8, "degree": 1})).unwrap();
    assert!(spread(&s).abs() < before * 0.2, "{} vs {before}", spread(&s));
}

/// [`session`] with a bright glow (a nebula) over columns 36..44.
fn session_with_glow() -> Session {
    let mut s = session(32, "rgb");
    s.execute("select.rect", json!({"x": 36, "y": 0, "width": 8, "height": H})).unwrap();
    s.execute(PIXEL_EXPRESSION, json!({"expression": "v + 0.3"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s
}

#[test]
fn avoiding_the_selected_glow_keeps_it_and_corrects_the_whole_layer() {
    let mut s = session_with_glow();
    let spread = |s: &Session| rgba(s, 30, 10)[0] - rgba(s, 1, 10)[0];
    let before = spread(&s);
    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    s.execute("select.rect", json!({"x": 34, "y": 0, "width": W - 34, "height": H})).unwrap();
    s.execute(BACKGROUND_EXTRACTION, json!({"gridSize": 8, "degree": 1, "sampleAreas": "avoid"})).unwrap();
    assert!(spread(&s).abs() < before * 0.2, "the sky outside the selection was flattened: {} vs {before}", spread(&s));
    let glow = rgba(&s, 40, 10)[0] - rgba(&s, 20, 10)[0];
    assert!(glow > 0.25, "the avoided glow stays: {glow}");
    let d = s.active().unwrap();
    let photocraft_doc::LayerContent::Smart(sm) = &d.doc.layer(d.active_layer.unwrap()).unwrap().content else { panic!("not a smart object") };
    assert!(sm.smart_filters[0].params["areaMask"].is_object(), "the smart filter keeps the areas, not the selection: {}", sm.smart_filters[0].params);
}

#[test]
fn sample_areas_need_a_selection_or_listed_areas() {
    let mut s = session_with_glow();
    let before = pixels(&s);
    for mode in ["avoid", "only"] {
        let err = s.execute(BACKGROUND_EXTRACTION, json!({"sampleAreas": mode})).unwrap_err();
        assert!(matches!(err, EngineError::BadParams { .. }), "{mode}: {err}");
    }
    assert_eq!(pixels(&s), before);
    // Areas given as fractions of the canvas need no selection.
    s.execute(BACKGROUND_EXTRACTION, json!({"gridSize": 8, "degree": 1, "sampleAreas": "only", "areas": [[0, 0, 0.6, 1]]})).unwrap();
    assert!(rgba(&s, 40, 10)[0] - rgba(&s, 20, 10)[0] > 0.25, "sampling only the left keeps the glow");
}

#[test]
fn grayscale_documents_take_the_grey_filters_and_refuse_the_colour_ones() {
    let mut s = session(16, "gray");
    for id in [PIXEL_EXPRESSION, BACKGROUND_EXTRACTION, STRETCH, DECONVOLUTION, NOISE_REDUCTION] {
        assert!(s.is_enabled(id), "{id}");
    }
    for id in [REMOVE_COLOR_CAST, SYNTHETIC_GREEN] {
        assert!(!s.is_enabled(id), "{id}");
        let before = pixels(&s);
        assert!(s.execute(id, json!({})).is_err(), "{id}");
        assert_eq!(pixels(&s), before, "{id}");
    }
    s.execute(STRETCH, json!({})).unwrap();
}

#[test]
fn cmyk_and_lab_documents_are_refused() {
    for mode in ["cmyk", "lab"] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 8, "height": 8, "mode": mode})).unwrap();
        s.execute("layer.new.layer", json!({})).unwrap();
        for id in IDS {
            assert!(!s.is_enabled(id), "{id} in {mode}");
        }
    }
}

#[test]
fn bad_expressions_and_params_are_rejected_without_changes() {
    let mut s = session(8, "rgb");
    let before = pixels(&s);
    for (id, p) in [
        (PIXEL_EXPRESSION, json!({"expression": "v +"})),
        (PIXEL_EXPRESSION, json!({"expression": "nope(v)"})),
        (PIXEL_EXPRESSION, json!({"expression": ""})),
        (PIXEL_EXPRESSION, json!({"red": "r * ("})),
        (PIXEL_EXPRESSION, json!({"expression": 5})),
        (PIXEL_EXPRESSION, json!(7)),
        (REMOVE_COLOR_CAST, json!({"amount": 2})),
        (REMOVE_COLOR_CAST, json!({"method": "everything"})),
        (BACKGROUND_EXTRACTION, json!({"gridSize": 500})),
        (STRETCH, json!({"method": "magic"})),
        (SYNTHETIC_GREEN, json!({"haWeight": -1})),
    ] {
        assert!(matches!(s.execute(id, p.clone()), Err(EngineError::BadParams { .. })), "{id} {p}");
    }
    assert_eq!(pixels(&s), before);
}

#[test]
fn the_selection_limits_the_filter() {
    let mut s = session(8, "rgb");
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": W / 2, "height": H})).unwrap();
    let outside = rgba(&s, W - 1, 0);
    s.execute(PIXEL_EXPRESSION, json!({"expression": "1"})).unwrap();
    assert_eq!(rgba(&s, 0, 0), [1.0, 1.0, 1.0, 1.0]);
    assert_eq!(rgba(&s, W - 1, 0), outside);
}

#[test]
fn smart_objects_get_a_smart_filter_and_last_filter_repeats() {
    let mut s = session(8, "rgb");
    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    s.execute(STRETCH, json!({"method": "arcsinh", "stretch": 50})).unwrap();
    let d = s.active().unwrap();
    let photocraft_doc::LayerContent::Smart(sm) = &d.doc.layer(d.active_layer.unwrap()).unwrap().content else { panic!("not a smart object") };
    assert_eq!(sm.smart_filters.len(), 1);
    assert_eq!(sm.smart_filters[0].command, STRETCH);

    let mut t = session(8, "rgb");
    t.execute(PIXEL_EXPRESSION, json!({"expression": "v * 0.8"})).unwrap();
    let once = pixels(&t);
    t.execute("filter.lastFilter", json!({})).unwrap();
    assert_ne!(pixels(&t), once, "Last Filter ran the expression again");
}

#[test]
fn lenient_mapping_clamps_recorded_params() {
    let FilterParams::BackgroundExtraction(b) = background_extraction(&json!({"gridSize": 1000, "degree": -3, "model": "smooth"})) else { panic!() };
    assert_eq!((b.grid_size, b.degree, b.model), (64, 1.0, BackgroundModel::Smooth));
    let FilterParams::PixelExpression(e) = pixel_expression(&Value::Null) else { panic!() };
    assert_eq!(e.expression, "v");
}
