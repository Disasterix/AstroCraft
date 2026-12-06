//! Filter › Infrared: infrared photography filters (the algorithms are
//! `photocraft_algo::infrared`).
//!
//! * `filter.infrared.swapChannels`: Swap Channels, any source channel to each output channel
//!   (red↔blue by default).
//! * `filter.infrared.whiteBalance`: Infrared White Balance, gains measured from the brightest
//!   areas, the whole image or a point.
//! * `filter.infrared.falseColor`: Infrared False Colour, for full-spectrum captures behind a
//!   blue-blocking filter.
//!
//! The ids are our own and the menu is Filter › Infrared. They run through
//! [`crate::filters::run_filter`] like every other filter (selection, smart filters, Last Filter,
//! one history step, background job).

use photocraft_algo::FilterParams;
use photocraft_algo::infrared::{Channel, FalseColor, InfraredWhiteBalance, SwapChannels, WhiteBalanceMethod};
use photocraft_color::ColorMode;
use serde_json::Value;

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

pub const SWAP_CHANNELS: &str = "filter.infrared.swapChannels";
pub const WHITE_BALANCE: &str = "filter.infrared.whiteBalance";
pub const FALSE_COLOR: &str = "filter.infrared.falseColor";

/// Every Filter › Infrared command id.
pub const IDS: [&str; 3] = [SWAP_CHANNELS, WHITE_BALANCE, FALSE_COLOR];

fn num(p: &Value, k: &str, d: f32, lo: f32, hi: f32) -> f32 {
    p.get(k).and_then(Value::as_f64).map(|v| v as f32).filter(|v| v.is_finite()).map_or(d, |v| v.clamp(lo, hi))
}

fn channel(p: &Value, k: &str, d: Channel) -> Channel {
    match p.get(k).and_then(Value::as_str) {
        Some("red") => Channel::Red,
        Some("green") => Channel::Green,
        Some("blue") => Channel::Blue,
        _ => d,
    }
}

/// Swap Channels parameters (lenient: out-of-range values clamp, unknown words take the default;
/// new invocations are validated against the schema first).
pub(crate) fn swap_channels(p: &Value) -> FilterParams {
    let d = SwapChannels::default();
    FilterParams::SwapChannels(SwapChannels {
        red: channel(p, "red", d.red),
        green: channel(p, "green", d.green),
        blue: channel(p, "blue", d.blue),
        amount: num(p, "amount", 1.0, 0.0, 1.0),
        preserve_luminance: p.get("preserveLuminance").and_then(Value::as_bool).unwrap_or(false),
    })
}

/// Infrared White Balance parameters (lenient).
pub(crate) fn white_balance(p: &Value) -> FilterParams {
    FilterParams::InfraredWhiteBalance(InfraredWhiteBalance {
        method: match p.get("method").and_then(Value::as_str) {
            Some("average") => WhiteBalanceMethod::Average,
            Some("point") => WhiteBalanceMethod::Point,
            _ => WhiteBalanceMethod::Brightest,
        },
        percent: num(p, "percent", 5.0, 0.1, 50.0),
        x: num(p, "x", 0.5, 0.0, 1.0),
        y: num(p, "y", 0.5, 0.0, 1.0),
        radius: num(p, "radius", 5.0, 0.0, 200.0) as u32,
        amount: num(p, "amount", 1.0, 0.0, 1.0),
    })
}

/// Infrared False Colour parameters (lenient).
pub(crate) fn false_color(p: &Value) -> FilterParams {
    FilterParams::InfraredFalseColor(FalseColor {
        infrared: channel(p, "infrared", Channel::Blue),
        ir_subtract: num(p, "irSubtract", 1.0, 0.0, 1.5),
        amount: num(p, "amount", 1.0, 0.0, 1.0),
    })
}

/// Menu state: a filterable pixel layer in an RGB document, not an alpha channel or Quick Mask.
fn enabled(s: &Session) -> std::result::Result<(), String> {
    if crate::channel_cmds::edits_channel(s) {
        return Err("this filter works on the colour channels, not on an alpha channel or Quick Mask".into());
    }
    crate::filters::has_filterable_layer(s)?;
    let d = s.active().ok_or("no document open")?;
    if d.doc.mode != ColorMode::Rgb {
        return Err(format!("this filter needs an RGB document (this one is {:?})", d.doc.mode));
    }
    Ok(())
}

fn run(s: &mut Session, id: &str, p: &Value) -> Result<Value> {
    if let Err(why) = enabled(s) {
        return Err(EngineError::Other(why));
    }
    crate::filters::run_filter(s, id, p)
}

/// The command specs.
pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: SWAP_CHANNELS,
            label: "Swap Channels…",
            menu: &["Filter", "Infrared"],
            shortcut: None,
            params: r##"{"red":"red|green|blue"="blue","green":"red|green|blue"="green","blue":"red|green|blue"="red","amount":0..1=1,"preserveLuminance":bool=false} (each output channel takes the named source channel; the default swaps red and blue, which turns the warm sky of an infrared capture blue. preserveLuminance keeps each pixel's brightness so only the colours move)"##,
            enabled,
            run: |s, p| run(s, SWAP_CHANNELS, p),
            journal: true,
        },
        CommandSpec {
            id: WHITE_BALANCE,
            label: "Infrared White Balance…",
            menu: &["Filter", "Infrared"],
            shortcut: None,
            params: r##"{"method":"brightest|average|point"="brightest","percent":0.1..50=5,"x":0..1=0.5,"y":0..1=0.5,"radius":0..200=5,"amount":0..1=1} (makes the measured colour neutral. brightest: the brightest percent of the image, usually foliage; average: the whole image; point: the square of radius pixels around x, y given as fractions of the canvas. Clipped pixels are not measured. Run it before Swap Channels)"##,
            enabled,
            run: |s, p| run(s, WHITE_BALANCE, p),
            journal: true,
        },
        CommandSpec {
            id: FALSE_COLOR,
            label: "Infrared False Colour…",
            menu: &["Filter", "Infrared"],
            shortcut: None,
            params: r##"{"infrared":"red|green|blue"="blue","irSubtract":0..1.5=1,"amount":0..1=1} (for a full-spectrum camera behind a blue-blocking filter, where the infrared channel holds almost only infrared: infrared becomes red, and the other two channels, minus irSubtract times the infrared, become green and blue, so foliage turns red)"##,
            enabled,
            run: |s, p| run(s, FALSE_COLOR, p),
            journal: true,
        },
    ]
}

#[cfg(test)]
mod tests;
