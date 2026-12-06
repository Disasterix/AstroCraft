//! Filter › Astro: astrophotography filters (the algorithms are `photocraft_algo::astro`).
//!
//! * `filter.astro.removeColorCast`: Remove Green Cast (or magenta), capping green at a level
//!   built from red and blue.
//! * `filter.astro.syntheticGreen`: Synthetic Green, which rebuilds green from Hα and OIII for
//!   two-line (HOO) narrowband images, optionally toward a three-line (SHO-like) look.
//! * `filter.astro.pixelExpression`: Pixel Expression, which computes channels from a formula.
//! * `filter.astro.backgroundExtraction`: Remove Background Gradient (light pollution,
//!   vignetting).
//! * `filter.astro.stretch`: Stretch, for linear data (automatic, midtones or arcsinh).
//!
//! Photoshop has no such filters, so the ids are our own and the menu is Filter › Astro. They run
//! through [`crate::filters::run_filter`] like every other filter (selection, smart filters, Last
//! Filter, one history step, background job).

use photocraft_algo::FilterParams;
use photocraft_algo::astro::{
    Background, BackgroundModel, BackgroundOutput, CastColor, CastMethod, Correction, Expression, GreenMethod, OiiiSource, Palette, RemoveCast, Stretch,
    StretchMethod, SyntheticGreen,
};
use photocraft_color::ColorMode;
use serde_json::Value;

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

pub const REMOVE_COLOR_CAST: &str = "filter.astro.removeColorCast";
pub const SYNTHETIC_GREEN: &str = "filter.astro.syntheticGreen";
pub const PIXEL_EXPRESSION: &str = "filter.astro.pixelExpression";
pub const BACKGROUND_EXTRACTION: &str = "filter.astro.backgroundExtraction";
pub const STRETCH: &str = "filter.astro.stretch";

/// Every Filter › Astro command id.
pub const IDS: [&str; 5] = [REMOVE_COLOR_CAST, SYNTHETIC_GREEN, PIXEL_EXPRESSION, BACKGROUND_EXTRACTION, STRETCH];

fn num(p: &Value, k: &str, d: f32, lo: f32, hi: f32) -> f32 {
    p.get(k).and_then(Value::as_f64).map(|v| v as f32).filter(|v| v.is_finite()).map_or(d, |v| v.clamp(lo, hi))
}

fn flag(p: &Value, k: &str, d: bool) -> bool {
    p.get(k).and_then(Value::as_bool).unwrap_or(d)
}

fn word<'a>(p: &'a Value, k: &str) -> &'a str {
    p.get(k).and_then(Value::as_str).unwrap_or("")
}

fn text(p: &Value, k: &str) -> Option<String> {
    p.get(k).and_then(Value::as_str).map(str::to_owned)
}

/// Remove Green Cast parameters (lenient: out-of-range values clamp, unknown words take the
/// default; new invocations are validated against the schema first).
pub(crate) fn remove_color_cast(p: &Value) -> FilterParams {
    FilterParams::RemoveColorCast(RemoveCast {
        color: if word(p, "color") == "magenta" { CastColor::Magenta } else { CastColor::Green },
        method: match word(p, "method") {
            "maximum" => CastMethod::Maximum,
            "minimum" => CastMethod::Minimum,
            "additiveMask" => CastMethod::AdditiveMask,
            "maximumMask" => CastMethod::MaximumMask,
            _ => CastMethod::Average,
        },
        amount: num(p, "amount", 1.0, 0.0, 1.0),
        preserve_lightness: flag(p, "preserveLightness", false),
    })
}

/// Synthetic Green parameters (lenient).
pub(crate) fn synthetic_green(p: &Value) -> FilterParams {
    FilterParams::SyntheticGreen(SyntheticGreen {
        oiii: match word(p, "oiii") {
            "green" => OiiiSource::Green,
            "blue" => OiiiSource::Blue,
            _ => OiiiSource::Average,
        },
        method: match word(p, "method") {
            "geometric" => GreenMethod::Geometric,
            "adaptive" => GreenMethod::Adaptive,
            "haModulated" => GreenMethod::HaModulated,
            _ => GreenMethod::Linear,
        },
        ha_weight: num(p, "haWeight", 0.5, 0.0, 1.0),
        palette: if word(p, "palette") == "shoLike" { Palette::ShoLike } else { Palette::Hoo },
        remove_green: num(p, "removeGreen", 0.7, 0.0, 1.0),
        pivot: num(p, "pivot", 0.5, 0.0, 1.0),
        cross_mix: num(p, "crossMix", 1.0, 0.0, 1.0),
        red_floor: num(p, "redFloor", 0.15, 0.0, 1.0),
        blue_floor: num(p, "blueFloor", 0.1, 0.0, 1.0),
    })
}

/// Pixel Expression parameters (lenient: a missing expression is the identity `v`).
pub(crate) fn pixel_expression(p: &Value) -> FilterParams {
    FilterParams::PixelExpression(Expression {
        expression: text(p, "expression").filter(|s| !s.trim().is_empty()).unwrap_or_else(|| "v".into()),
        red: text(p, "red"),
        green: text(p, "green"),
        blue: text(p, "blue"),
    })
}

/// Remove Background Gradient parameters (lenient).
pub(crate) fn background_extraction(p: &Value) -> FilterParams {
    FilterParams::BackgroundExtraction(Background {
        grid_size: num(p, "gridSize", 16.0, 2.0, 64.0).round() as u32,
        tolerance: num(p, "tolerance", 2.0, 0.5, 10.0),
        model: if word(p, "model") == "smooth" { BackgroundModel::Smooth } else { BackgroundModel::Polynomial },
        degree: num(p, "degree", 2.0, 1.0, 4.0),
        smoothing: num(p, "smoothing", 0.5, 0.0, 1.0),
        correction: if word(p, "correction") == "divide" { Correction::Divide } else { Correction::Subtract },
        neutralize: flag(p, "neutralize", false),
        output: if word(p, "output") == "background" { BackgroundOutput::Background } else { BackgroundOutput::Corrected },
    })
}

/// Stretch parameters (lenient).
pub(crate) fn stretch(p: &Value) -> FilterParams {
    FilterParams::AstroStretch(Stretch {
        method: match word(p, "method") {
            "midtones" => StretchMethod::Midtones,
            "arcsinh" => StretchMethod::Arcsinh,
            _ => StretchMethod::Auto,
        },
        target_background: num(p, "targetBackground", 0.25, 0.01, 0.5),
        shadows_clipping: num(p, "shadowsClipping", -2.8, -10.0, 0.0),
        linked: flag(p, "linked", true),
        black_point: num(p, "blackPoint", 0.0, 0.0, 1.0),
        white_point: num(p, "whitePoint", 1.0, 0.0, 1.0),
        midtones: num(p, "midtones", 0.5, 0.001, 0.999),
        stretch: num(p, "stretch", 100.0, 1.0, 10_000.0),
    })
}

/// The colour models a command works in, as words for its refusal.
fn modes(id: &str) -> (&'static [ColorMode], &'static str) {
    match id {
        REMOVE_COLOR_CAST | SYNTHETIC_GREEN => (&[ColorMode::Rgb], "an RGB"),
        _ => (&[ColorMode::Rgb, ColorMode::Grayscale], "an RGB or Grayscale"),
    }
}

/// Menu state: a filterable pixel layer in a document of a supported colour model. RGB-only
/// filters are refused on an alpha channel or Quick Mask, which hold one grey channel.
fn enabled_for(s: &Session, id: &str) -> std::result::Result<(), String> {
    let (ok, words) = modes(id);
    if words == "an RGB" && crate::channel_cmds::edits_channel(s) {
        return Err("this filter works on the colour channels, not on an alpha channel or Quick Mask".into());
    }
    crate::filters::has_filterable_layer(s)?;
    let d = s.active().ok_or("no document open")?;
    if !ok.contains(&d.doc.mode) {
        return Err(format!("this filter needs {words} document (this one is {:?})", d.doc.mode));
    }
    Ok(())
}

/// Checks what the schema can't: that the expressions compile.
fn validate(id: &str, p: &Value) -> Result<()> {
    if id != PIXEL_EXPRESSION {
        return Ok(());
    }
    let bad = |msg: String| EngineError::BadParams { cmd: id.into(), msg };
    if !p.is_object() && !p.is_null() {
        return Err(bad("params must be a JSON object".into()));
    }
    let FilterParams::PixelExpression(e) = pixel_expression(p) else { return Ok(()) };
    if p.get("expression").and_then(Value::as_str).is_some_and(|s| s.trim().is_empty()) {
        return Err(bad("`expression` must not be empty".into()));
    }
    e.compile(3).map(|_| ()).map_err(|msg| bad(format!("{msg} (see `filter.astro.pixelExpression` in the command list for the language)")))
}

fn run(s: &mut Session, id: &str, p: &Value) -> Result<Value> {
    validate(id, p)?;
    if let Err(why) = enabled_for(s, id) {
        return Err(EngineError::Other(why));
    }
    crate::filters::run_filter(s, id, p)
}

/// The language summary agents read from the command list.
const EXPRESSION_PARAMS: &str = r##"{"expression":str="v","red":str?,"green":str?,"blue":str?} (each colour channel is computed by its own expression, else by `expression`. Values: v (this channel), r g b, a (alpha), l (luminance), x y (pixel position), w h (canvas size), pi, e. Operators: ?: || && < <= > >= == != + - * / % ^ and unary - !. Functions: abs sqrt exp ln log log2 sin cos tan asin acos atan sinh cosh tanh asinh floor ceil round sign; pow atan2 step mtf(m,x); clamp mix iif smoothstep; min max (1-16 args). Image statistics of a channel (r g b a l v): mean median mad sdev minimum maximum, e.g. "v - median(v) + 0.1")"##;

/// The command specs.
pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: REMOVE_COLOR_CAST,
            label: "Remove Green Cast…",
            menu: &["Filter", "Astro"],
            shortcut: None,
            params: r##"{"color":"green|magenta"="green","method":"average|maximum|minimum|additiveMask|maximumMask"="average","amount":0..1=1,"preserveLightness":bool=false}"##,
            enabled: |s| enabled_for(s, REMOVE_COLOR_CAST),
            run: |s, p| run(s, REMOVE_COLOR_CAST, p),
            journal: true,
        },
        CommandSpec {
            id: SYNTHETIC_GREEN,
            label: "Synthetic Green…",
            menu: &["Filter", "Astro"],
            shortcut: None,
            params: r##"{"oiii":"average|green|blue"="average","method":"linear|geometric|adaptive|haModulated"="linear","haWeight":0..1=0.5,"palette":"hoo|shoLike"="hoo","removeGreen":0..1=0.7,"pivot":0..1=0.5,"crossMix":0..1=1,"redFloor":0..1=0.15,"blueFloor":0..1=0.1} (red holds Hα; oiii says which channels hold OIII. palette shoLike also pulls green toward neutral by removeGreen, for a three-line look. method haModulated is for stretched data: Hα darkens green below pivot and lightens it above, and faint red and blue borrow crossMix of the other line up to redFloor and blueFloor; haWeight is unused there)"##,
            enabled: |s| enabled_for(s, SYNTHETIC_GREEN),
            run: |s, p| run(s, SYNTHETIC_GREEN, p),
            journal: true,
        },
        CommandSpec {
            id: PIXEL_EXPRESSION,
            label: "Pixel Expression…",
            menu: &["Filter", "Astro"],
            shortcut: None,
            params: EXPRESSION_PARAMS,
            enabled: |s| enabled_for(s, PIXEL_EXPRESSION),
            run: |s, p| run(s, PIXEL_EXPRESSION, p),
            journal: true,
        },
        CommandSpec {
            id: BACKGROUND_EXTRACTION,
            label: "Remove Background Gradient…",
            menu: &["Filter", "Astro"],
            shortcut: None,
            params: r##"{"gridSize":2..64=16,"tolerance":0.5..10=2,"model":"polynomial|smooth"="polynomial","degree":1..4=2,"smoothing":0..1=0.5,"correction":"subtract|divide"="subtract","neutralize":bool=false,"output":"corrected|background"="corrected"} (gridSize: sample cells across the long side; tolerance: object rejection in robust sigmas, lower rejects more; degree for polynomial, smoothing for smooth; divide for vignetting; neutralize also removes a background colour cast)"##,
            enabled: |s| enabled_for(s, BACKGROUND_EXTRACTION),
            run: |s, p| run(s, BACKGROUND_EXTRACTION, p),
            journal: true,
        },
        CommandSpec {
            id: STRETCH,
            label: "Stretch…",
            menu: &["Filter", "Astro"],
            shortcut: None,
            params: r##"{"method":"auto|midtones|arcsinh"="auto","targetBackground":0.01..0.5=0.25,"shadowsClipping":-10..0=-2.8,"linked":bool=true,"blackPoint":0..1=0,"whitePoint":0..1=1,"midtones":0.001..0.999=0.5,"stretch":1..10000=100} (auto: from the image's median and spread, targetBackground/shadowsClipping/linked; midtones: blackPoint/whitePoint/midtones; arcsinh: blackPoint/stretch, keeps star colour)"##,
            enabled: |s| enabled_for(s, STRETCH),
            run: |s, p| run(s, STRETCH, p),
            journal: true,
        },
    ]
}

#[cfg(test)]
mod tests;
