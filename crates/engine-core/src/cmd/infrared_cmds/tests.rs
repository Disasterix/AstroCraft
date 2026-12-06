use super::*;
use photocraft_geom::Rect;
use serde_json::json;

const W: i32 = 48;
const H: i32 = 32;

/// A document whose pixel layer looks like an infrared capture: a warm sky over brighter, warm
/// foliage.
fn session(depth: u32, mode: &str) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": W, "height": H, "depth": depth, "mode": mode})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.edit("scene", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let fmt = surf.format();
        surf.fill_rect(Rect::new(0, 0, W, H / 2), &photocraft_raster::from_rgba(&fmt, [0.45, 0.3, 0.2, 1.0]));
        surf.fill_rect(Rect::new(0, H / 2, W, H), &photocraft_raster::from_rgba(&fmt, [0.85, 0.75, 0.7, 1.0]));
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
fn every_infrared_filter_changes_pixels_in_one_undoable_step_at_every_depth() {
    for depth in [8, 16, 32] {
        for id in IDS {
            let mut s = session(depth, "rgb");
            let before = pixels(&s);
            let steps = s.active().unwrap().history.past_len();
            s.execute(id, json!({})).unwrap_or_else(|e| panic!("{id} at {depth}: {e}"));
            assert_ne!(pixels(&s), before, "{id} at {depth} changed nothing");
            assert_eq!(s.active().unwrap().history.past_len(), steps + 1, "{id}: one history step");
            s.execute("edit.undo", json!({})).unwrap();
            assert_eq!(pixels(&s), before, "{id} at {depth}: undo");
        }
    }
}

#[test]
fn white_balance_then_swap_gives_a_blue_sky() {
    let mut s = session(16, "rgb");
    s.execute(WHITE_BALANCE, json!({})).unwrap();
    s.execute(SWAP_CHANNELS, json!({})).unwrap();
    let sky = rgba(&s, 5, 2);
    assert!(sky[2] > sky[0], "{sky:?}");
    assert_eq!(s.active().unwrap().history.undo_label(), Some("Swap Channels"));
}

#[test]
fn only_rgb_documents_are_accepted() {
    for mode in ["gray", "cmyk", "lab"] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 8, "height": 8, "mode": mode})).unwrap();
        s.execute("layer.new.layer", json!({})).unwrap();
        for id in IDS {
            assert!(!s.is_enabled(id), "{id} in {mode}");
            assert!(s.execute(id, json!({})).is_err(), "{id} in {mode}");
        }
    }
}

#[test]
fn bad_params_are_rejected_without_changes() {
    let mut s = session(8, "rgb");
    let before = pixels(&s);
    for (id, p) in [
        (SWAP_CHANNELS, json!({"red": "infrared"})),
        (SWAP_CHANNELS, json!({"amount": 3})),
        (WHITE_BALANCE, json!({"method": "magic"})),
        (WHITE_BALANCE, json!({"x": 2})),
        (FALSE_COLOR, json!({"irSubtract": 5})),
    ] {
        assert!(matches!(s.execute(id, p.clone()), Err(EngineError::BadParams { .. })), "{id} {p}");
    }
    assert_eq!(pixels(&s), before);
}

#[test]
fn lenient_mapping_clamps_recorded_params() {
    let FilterParams::InfraredWhiteBalance(w) = white_balance(&json!({"percent": 900, "method": "point", "radius": -4})) else { panic!() };
    assert_eq!((w.percent, w.method, w.radius), (50.0, WhiteBalanceMethod::Point, 0));
    let FilterParams::SwapChannels(c) = swap_channels(&json!({"red": "nope"})) else { panic!() };
    assert_eq!(c.red, Channel::Blue);
}
