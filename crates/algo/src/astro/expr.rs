//! Pixel Expression: computes each colour channel from a formula of the pixel's own values, its
//! position and statistics of the whole image.
//!
//! The language (case-insensitive):
//!
//! * **values**: `v` (the channel being computed), `r g b` (red, green, blue; all three are the
//!   grey value in a Grayscale image), `a` (alpha, 1 without), `l` (Rec. 709 luminance), `x y`
//!   (pixel position from the canvas's top left), `w h` (canvas size), `pi`, `e`, numbers;
//! * **operators**, lowest precedence first: `c ? a : b`, `||`, `&&`,
//!   `< <= > >= == !=` (1 or 0), `+ -`, `* / %`, unary `- + !`, `^` (power, right-associative);
//! * **functions**: `abs sqrt exp ln log log2 sin cos tan asin acos atan sinh cosh tanh asinh floor
//!   ceil round sign` (one argument); `pow atan2 step(edge, x) mtf(m, x)` (two); `clamp(x, lo, hi)
//!   mix(a, b, t) iif(c, a, b) smoothstep(e0, e1, x)` (three); `min max` (one to sixteen);
//! * **image statistics** of a channel `r g b a l v` over the whole canvas: `mean median mad sdev
//!   minimum maximum`, e.g. `v - median(v)`.
//!
//! `mtf(m, x)` is the midtones transfer function: 0 → 0, 1 → 1, and `m` → 0.5.
//!
//! An expression compiles once to stack code, checked for its stack use, so evaluating it per
//! pixel cannot fail. Results that are not finite (0/0) become 0.

use photocraft_geom::Rect;
use serde::{Deserialize, Serialize};

use super::colour_channels;
use super::stats::{self, Source, luminance};
use crate::Ctx;
use crate::image::Image;

/// Longest accepted expression, in bytes.
pub const MAX_LEN: usize = 4096;
/// Deepest accepted nesting of parentheses, calls and operators.
const MAX_DEPTH: usize = 64;
/// Deepest evaluation stack a compiled expression may need.
const MAX_STACK: usize = 64;

/// Pixel Expression parameters: `expression` computes every colour channel unless the channel
/// has its own (`red`, `green`, `blue`; RGB only).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Expression {
    pub expression: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub red: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub green: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blue: Option<String>,
}

impl Default for Expression {
    fn default() -> Self {
        Expression { expression: "v".into(), red: None, green: None, blue: None }
    }
}

/// A channel statistics are taken of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chan {
    R,
    G,
    B,
    A,
    L,
}

/// A per-pixel value (the index into the evaluation's value array).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Var {
    R,
    G,
    B,
    A,
    L,
    X,
    Y,
    W,
    H,
    V,
}

const VARS: usize = 10;

/// An image statistic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatKind {
    Mean,
    Median,
    Mad,
    Sdev,
    Minimum,
    Maximum,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum F1 {
    Abs,
    Sqrt,
    Exp,
    Ln,
    Log10,
    Log2,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Floor,
    Ceil,
    Round,
    Sign,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum F2 {
    Pow,
    Atan2,
    Step,
    Mtf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum F3 {
    Clamp,
    Mix,
    Iif,
    Smoothstep,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Const(f32),
    Var(Var),
    Stat(StatKind, Chan),
    Neg,
    Not,
    Bin(BinOp),
    F1(F1),
    F2(F2),
    F3(F3),
    Min(u8),
    Max(u8),
}

#[inline]
fn truth(b: bool) -> f32 {
    if b { 1.0 } else { 0.0 }
}

/// The midtones transfer function: maps 0 → 0, 1 → 1 and `m` → 0.5.
#[inline]
pub fn mtf(m: f32, x: f32) -> f32 {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else if (m - 0.5).abs() < 1e-7 {
        x
    } else {
        let d = (2.0 * m - 1.0) * x - m;
        if d.abs() < 1e-12 { 0.5 } else { (m - 1.0) * x / d }
    }
}

impl BinOp {
    #[inline]
    fn apply(self, a: f32, b: f32) -> f32 {
        match self {
            BinOp::Add => a + b,
            BinOp::Sub => a - b,
            BinOp::Mul => a * b,
            BinOp::Div => a / b,
            BinOp::Mod => a % b,
            BinOp::Pow => a.powf(b),
            BinOp::Lt => truth(a < b),
            BinOp::Le => truth(a <= b),
            BinOp::Gt => truth(a > b),
            BinOp::Ge => truth(a >= b),
            BinOp::Eq => truth(a == b),
            BinOp::Ne => truth(a != b),
            BinOp::And => truth(a != 0.0 && b != 0.0),
            BinOp::Or => truth(a != 0.0 || b != 0.0),
        }
    }
}

impl F1 {
    #[inline]
    fn apply(self, x: f32) -> f32 {
        match self {
            F1::Abs => x.abs(),
            F1::Sqrt => x.sqrt(),
            F1::Exp => x.exp(),
            F1::Ln => x.ln(),
            F1::Log10 => x.log10(),
            F1::Log2 => x.log2(),
            F1::Sin => x.sin(),
            F1::Cos => x.cos(),
            F1::Tan => x.tan(),
            F1::Asin => x.asin(),
            F1::Acos => x.acos(),
            F1::Atan => x.atan(),
            F1::Sinh => x.sinh(),
            F1::Cosh => x.cosh(),
            F1::Tanh => x.tanh(),
            F1::Asinh => x.asinh(),
            F1::Floor => x.floor(),
            F1::Ceil => x.ceil(),
            F1::Round => x.round(),
            F1::Sign => {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
        }
    }
}

impl F2 {
    #[inline]
    fn apply(self, a: f32, b: f32) -> f32 {
        match self {
            F2::Pow => a.powf(b),
            F2::Atan2 => a.atan2(b),
            F2::Step => truth(b >= a),
            F2::Mtf => mtf(a, b),
        }
    }
}

impl F3 {
    #[inline]
    fn apply(self, a: f32, b: f32, c: f32) -> f32 {
        match self {
            F3::Clamp => a.max(b).min(c),
            F3::Mix => a + (b - a) * c,
            F3::Iif => {
                if a != 0.0 {
                    b
                } else {
                    c
                }
            }
            F3::Smoothstep => {
                let t = if b == a { truth(c >= b) } else { ((c - a) / (b - a)).clamp(0.0, 1.0) };
                t * t * (3.0 - 2.0 * t)
            }
        }
    }
}

/// What a function name calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Func {
    F1(F1),
    F2(F2),
    F3(F3),
    Min,
    Max,
    Stat(StatKind),
}

fn func(name: &str) -> Option<Func> {
    let f1 = |f| Some(Func::F1(f));
    match name {
        "abs" => f1(F1::Abs),
        "sqrt" => f1(F1::Sqrt),
        "exp" => f1(F1::Exp),
        "ln" => f1(F1::Ln),
        "log" | "log10" => f1(F1::Log10),
        "log2" => f1(F1::Log2),
        "sin" => f1(F1::Sin),
        "cos" => f1(F1::Cos),
        "tan" => f1(F1::Tan),
        "asin" => f1(F1::Asin),
        "acos" => f1(F1::Acos),
        "atan" => f1(F1::Atan),
        "sinh" => f1(F1::Sinh),
        "cosh" => f1(F1::Cosh),
        "tanh" => f1(F1::Tanh),
        "asinh" => f1(F1::Asinh),
        "floor" => f1(F1::Floor),
        "ceil" => f1(F1::Ceil),
        "round" => f1(F1::Round),
        "sign" => f1(F1::Sign),
        _ => func2(name),
    }
}

fn func2(name: &str) -> Option<Func> {
    Some(match name {
        "pow" => Func::F2(F2::Pow),
        "atan2" => Func::F2(F2::Atan2),
        "step" => Func::F2(F2::Step),
        "mtf" => Func::F2(F2::Mtf),
        "clamp" => Func::F3(F3::Clamp),
        "mix" => Func::F3(F3::Mix),
        "iif" => Func::F3(F3::Iif),
        "smoothstep" => Func::F3(F3::Smoothstep),
        "min" => Func::Min,
        "max" => Func::Max,
        "mean" => Func::Stat(StatKind::Mean),
        "median" => Func::Stat(StatKind::Median),
        "mad" => Func::Stat(StatKind::Mad),
        "sdev" => Func::Stat(StatKind::Sdev),
        "minimum" => Func::Stat(StatKind::Minimum),
        "maximum" => Func::Stat(StatKind::Maximum),
        _ => return None,
    })
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f32),
    Ident(String),
    Op(&'static str),
    LParen,
    RParen,
    Comma,
    Question,
    Colon,
}

const OPS: [&str; 15] = ["<=", ">=", "==", "!=", "&&", "||", "+", "-", "*", "/", "%", "^", "<", ">", "!"];

/// Length in bytes of the number starting `s` (digits, a point, an exponent).
fn number_len(s: &[u8]) -> usize {
    let mut i = 0;
    while i < s.len() && (s[i].is_ascii_digit() || s[i] == b'.') {
        i += 1;
    }
    if i < s.len() && (s[i] == b'e' || s[i] == b'E') {
        let mut j = i + 1;
        if j < s.len() && (s[j] == b'+' || s[j] == b'-') {
            j += 1;
        }
        if j < s.len() && s[j].is_ascii_digit() {
            while j < s.len() && s[j].is_ascii_digit() {
                j += 1;
            }
            i = j;
        }
    }
    i
}

/// The tokens of `src`, each with its byte offset.
fn lex(src: &str) -> Result<Vec<(Tok, usize)>, String> {
    let s = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let c = s[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let (tok, len) = if c.is_ascii_digit() || c == b'.' {
            let len = number_len(&s[i..]);
            let text = &src[i..i + len];
            (Tok::Num(text.parse::<f32>().map_err(|_| format!("at {i}: bad number `{text}`"))?), len)
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let len = s[i..].iter().take_while(|b| b.is_ascii_alphanumeric() || **b == b'_').count();
            (Tok::Ident(src[i..i + len].to_ascii_lowercase()), len)
        } else {
            match c {
                b'(' => (Tok::LParen, 1),
                b')' => (Tok::RParen, 1),
                b',' => (Tok::Comma, 1),
                b'?' => (Tok::Question, 1),
                b':' => (Tok::Colon, 1),
                _ => {
                    let op = OPS
                        .iter()
                        .find(|op| s[i..].starts_with(op.as_bytes()))
                        .ok_or_else(|| format!("at {i}: unexpected `{}`", src[i..].chars().next().unwrap_or(' ')))?;
                    (Tok::Op(op), op.len())
                }
            }
        };
        out.push((tok, i));
        i += len;
    }
    Ok(out)
}

/// A compiled expression for one output channel.
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    ops: Vec<Op>,
}

struct Parser<'a> {
    toks: &'a [(Tok, usize)],
    pos: usize,
    depth: usize,
    end: usize,
    ops: Vec<Op>,
    /// The channel `v` stands for.
    channel: Chan,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos).map(|(t, _)| t)
    }

    fn at(&self) -> usize {
        self.toks.get(self.pos).map_or(self.end, |(_, at)| *at)
    }

    fn err<T>(&self, msg: &str) -> Result<T, String> {
        Err(format!("at {}: {msg}", self.at()))
    }

    fn eat(&mut self, t: &Tok) -> bool {
        if self.peek() == Some(t) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, t: &Tok, what: &str) -> Result<(), String> {
        if self.eat(t) { Ok(()) } else { self.err(&format!("expected {what}")) }
    }

    fn eat_op(&mut self, ops: &[&'static str]) -> Option<&'static str> {
        match self.peek() {
            Some(Tok::Op(op)) if ops.contains(op) => {
                let op = *op;
                self.pos += 1;
                Some(op)
            }
            _ => None,
        }
    }

    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH { self.err("expression is nested too deeply") } else { Ok(()) }
    }

    fn ternary(&mut self) -> Result<(), String> {
        self.enter()?;
        self.or()?;
        if self.eat(&Tok::Question) {
            self.ternary()?;
            self.expect(&Tok::Colon, "`:`")?;
            self.ternary()?;
            self.ops.push(Op::F3(F3::Iif));
        }
        self.depth -= 1;
        Ok(())
    }

    /// A left-associative level: `next (op next)*`.
    fn level(&mut self, ops: &[&'static str], next: fn(&mut Self) -> Result<(), String>) -> Result<(), String> {
        next(self)?;
        while let Some(op) = self.eat_op(ops) {
            next(self)?;
            self.ops.push(Op::Bin(bin_op(op)));
        }
        Ok(())
    }

    fn or(&mut self) -> Result<(), String> {
        self.level(&["||"], Self::and)
    }

    fn and(&mut self) -> Result<(), String> {
        self.level(&["&&"], Self::cmp)
    }

    fn cmp(&mut self) -> Result<(), String> {
        self.level(&["<=", ">=", "==", "!=", "<", ">"], Self::add)
    }

    fn add(&mut self) -> Result<(), String> {
        self.level(&["+", "-"], Self::mul)
    }

    fn mul(&mut self) -> Result<(), String> {
        self.level(&["*", "/", "%"], Self::unary)
    }

    fn unary(&mut self) -> Result<(), String> {
        self.enter()?;
        match self.eat_op(&["-", "+", "!"]) {
            Some("-") => {
                self.unary()?;
                self.ops.push(Op::Neg);
            }
            Some("!") => {
                self.unary()?;
                self.ops.push(Op::Not);
            }
            Some(_) => self.unary()?,
            None => self.power()?,
        }
        self.depth -= 1;
        Ok(())
    }

    fn power(&mut self) -> Result<(), String> {
        self.primary()?;
        if self.eat_op(&["^"]).is_some() {
            self.unary()?;
            self.ops.push(Op::Bin(BinOp::Pow));
        }
        Ok(())
    }

    fn primary(&mut self) -> Result<(), String> {
        match self.toks.get(self.pos).map(|(t, _)| t.clone()) {
            Some(Tok::Num(n)) => {
                self.pos += 1;
                self.ops.push(Op::Const(n));
                Ok(())
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                self.ternary()?;
                self.expect(&Tok::RParen, "`)`")
            }
            Some(Tok::Ident(name)) => {
                self.pos += 1;
                if self.peek() == Some(&Tok::LParen) { self.call(&name) } else { self.name(&name) }
            }
            Some(_) => self.err("expected a value"),
            None => self.err("unexpected end of expression"),
        }
    }

    fn name(&mut self, name: &str) -> Result<(), String> {
        let op = match name {
            "pi" => Op::Const(std::f32::consts::PI),
            "e" => Op::Const(std::f32::consts::E),
            _ => match var(name) {
                Some(v) => Op::Var(v),
                None if func(name).is_some() => return self.err(&format!("`{name}` is a function: call it with `(`")),
                None => {
                    self.pos -= 1;
                    return self.err(&format!("unknown name `{name}`"));
                }
            },
        };
        self.ops.push(op);
        Ok(())
    }

    fn chan_arg(&mut self) -> Result<Chan, String> {
        let chan = match self.peek() {
            Some(Tok::Ident(n)) => match n.as_str() {
                "r" => Some(Chan::R),
                "g" => Some(Chan::G),
                "b" => Some(Chan::B),
                "a" => Some(Chan::A),
                "l" => Some(Chan::L),
                "v" => Some(self.channel),
                _ => None,
            },
            _ => None,
        };
        match chan {
            Some(c) => {
                self.pos += 1;
                Ok(c)
            }
            None => self.err("statistics take a channel: r, g, b, a, l or v"),
        }
    }

    fn call(&mut self, name: &str) -> Result<(), String> {
        let Some(f) = func(name) else {
            self.pos -= 1;
            return self.err(&format!("unknown function `{name}`"));
        };
        self.expect(&Tok::LParen, "`(`")?;
        if let Func::Stat(kind) = f {
            let chan = self.chan_arg()?;
            self.expect(&Tok::RParen, "`)`")?;
            self.ops.push(Op::Stat(kind, chan));
            return Ok(());
        }
        let mut n = 0usize;
        if !self.eat(&Tok::RParen) {
            loop {
                self.ternary()?;
                n += 1;
                if self.eat(&Tok::RParen) {
                    break;
                }
                self.expect(&Tok::Comma, "`,` or `)`")?;
            }
        }
        self.push_call(name, f, n)
    }

    fn push_call(&mut self, name: &str, f: Func, n: usize) -> Result<(), String> {
        let (op, want) = match f {
            Func::F1(f) => (Op::F1(f), 1),
            Func::F2(f) => (Op::F2(f), 2),
            Func::F3(f) => (Op::F3(f), 3),
            Func::Min | Func::Max if (1..=16).contains(&n) => (if f == Func::Min { Op::Min(n as u8) } else { Op::Max(n as u8) }, n),
            Func::Min | Func::Max => return self.err(&format!("`{name}` takes 1 to 16 arguments")),
            Func::Stat(_) => return self.err("statistics take a channel"),
        };
        if n != want {
            return self.err(&format!("`{name}` takes {want} argument{}, not {n}", if want == 1 { "" } else { "s" }));
        }
        self.ops.push(op);
        Ok(())
    }
}

fn var(name: &str) -> Option<Var> {
    Some(match name {
        "r" => Var::R,
        "g" => Var::G,
        "b" => Var::B,
        "a" => Var::A,
        "l" => Var::L,
        "x" => Var::X,
        "y" => Var::Y,
        "w" => Var::W,
        "h" => Var::H,
        "v" => Var::V,
        _ => return None,
    })
}

fn bin_op(op: &str) -> BinOp {
    match op {
        "||" => BinOp::Or,
        "&&" => BinOp::And,
        "<=" => BinOp::Le,
        ">=" => BinOp::Ge,
        "==" => BinOp::Eq,
        "!=" => BinOp::Ne,
        "<" => BinOp::Lt,
        ">" => BinOp::Gt,
        "+" => BinOp::Add,
        "-" => BinOp::Sub,
        "*" => BinOp::Mul,
        "/" => BinOp::Div,
        "%" => BinOp::Mod,
        _ => BinOp::Pow,
    }
}

/// The deepest stack `ops` needs, or `None` when they don't leave exactly one value.
fn stack_need(ops: &[Op]) -> Option<usize> {
    let (mut sp, mut most) = (0isize, 0isize);
    for op in ops {
        sp += match op {
            Op::Const(_) | Op::Var(_) | Op::Stat(..) => 1,
            Op::Neg | Op::Not | Op::F1(_) => 0,
            Op::Bin(_) | Op::F2(_) => -1,
            Op::F3(_) => -2,
            Op::Min(n) | Op::Max(n) => 1 - isize::from(*n),
        };
        if sp < 1 {
            return None;
        }
        most = most.max(sp);
    }
    (sp == 1).then_some(most as usize)
}

impl Program {
    /// Compiles `src`, with `v` standing for `channel`.
    pub fn compile(src: &str, channel: Chan) -> Result<Program, String> {
        if src.len() > MAX_LEN {
            return Err(format!("expression is longer than {MAX_LEN} characters"));
        }
        let toks = lex(src)?;
        if toks.is_empty() {
            return Err("expression is empty".into());
        }
        let mut p = Parser { toks: &toks, pos: 0, depth: 0, end: src.len(), ops: Vec::new(), channel };
        p.ternary()?;
        if p.pos < toks.len() {
            return p.err("unexpected text after the expression");
        }
        match stack_need(&p.ops) {
            Some(n) if n <= MAX_STACK => Ok(Program { ops: p.ops }),
            Some(_) => Err("expression is too complex".into()),
            None => Err("expression is malformed".into()),
        }
    }

    /// Whether the program reads image statistics.
    pub fn uses_stats(&self) -> bool {
        self.ops.iter().any(|op| matches!(op, Op::Stat(..)))
    }

    /// Replaces every statistic with its value.
    fn bind(&mut self, value: &mut impl FnMut(StatKind, Chan) -> f32) {
        for op in &mut self.ops {
            if let Op::Stat(kind, chan) = *op {
                *op = Op::Const(value(kind, chan));
            }
        }
    }

    /// Evaluates the program for one pixel's values. Unbound statistics read 0; a result that
    /// is not finite is 0.
    pub(crate) fn eval(&self, vars: &[f32; VARS]) -> f32 {
        let mut st = [0.0f32; MAX_STACK + 1];
        let mut sp = 0usize;
        for op in &self.ops {
            match *op {
                Op::Const(c) => {
                    st[sp] = c;
                    sp += 1;
                }
                Op::Var(v) => {
                    st[sp] = vars[v as usize];
                    sp += 1;
                }
                Op::Stat(..) => {
                    st[sp] = 0.0;
                    sp += 1;
                }
                Op::Neg => st[sp - 1] = -st[sp - 1],
                Op::Not => st[sp - 1] = truth(st[sp - 1] == 0.0),
                Op::F1(f) => st[sp - 1] = f.apply(st[sp - 1]),
                Op::Bin(b) => {
                    sp -= 1;
                    st[sp - 1] = b.apply(st[sp - 1], st[sp]);
                }
                Op::F2(f) => {
                    sp -= 1;
                    st[sp - 1] = f.apply(st[sp - 1], st[sp]);
                }
                Op::F3(f) => {
                    sp -= 2;
                    st[sp - 1] = f.apply(st[sp - 1], st[sp], st[sp + 1]);
                }
                Op::Min(n) | Op::Max(n) => {
                    let n = usize::from(n);
                    let args = &st[sp - n..sp];
                    let v = if matches!(op, Op::Min(_)) {
                        args.iter().copied().fold(f32::INFINITY, f32::min)
                    } else {
                        args.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                    };
                    sp -= n - 1;
                    st[sp - 1] = v;
                }
            }
        }
        let v = st[0];
        if v.is_finite() { v } else { 0.0 }
    }
}

const CHANNELS: [(Chan, &str); 3] = [(Chan::R, "red"), (Chan::G, "green"), (Chan::B, "blue")];

impl Expression {
    /// The source of colour channel `c` of `cc` (1 for Grayscale, 3 for RGB).
    pub fn source_for(&self, c: usize, cc: usize) -> &str {
        let own = if cc >= 3 { [&self.red, &self.green, &self.blue].get(c).and_then(|s| s.as_deref()) } else { None };
        own.filter(|s| !s.trim().is_empty()).unwrap_or(&self.expression)
    }

    /// The programs of the `cc` colour channels. Errors name the channel when it has its own.
    pub fn compile(&self, cc: usize) -> Result<Vec<Program>, String> {
        (0..cc.min(3))
            .map(|c| {
                let src = self.source_for(c, cc);
                let (chan, name) = CHANNELS[c];
                let own = !std::ptr::eq(src, self.expression.as_str());
                Program::compile(src, chan).map_err(|e| if own { format!("{name}: {e}") } else { e })
            })
            .collect()
    }

    /// Whether any channel's expression reads image statistics (it then reads the whole canvas).
    /// An expression that does not compile reads none.
    pub fn uses_stats(&self) -> bool {
        self.compile(3).is_ok_and(|ps| ps.iter().any(Program::uses_stats))
    }
}

/// An expression compiled for an image, its statistics bound.
#[derive(Clone, Debug)]
pub(crate) struct Bound {
    programs: Vec<Program>,
}

/// The statistic `kind` of `s`.
fn stat_value(s: &stats::Stats, kind: StatKind) -> f32 {
    match kind {
        StatKind::Mean => s.mean,
        StatKind::Median => s.median,
        StatKind::Mad => s.mad,
        StatKind::Sdev => s.sdev,
        StatKind::Minimum => s.min,
        StatKind::Maximum => s.max,
    }
}

/// Compiles `p` for the image and binds its statistics over the canvas part of `src`.
pub(crate) fn prepare(p: &Expression, src: &Image, ctx: &Ctx) -> Option<Bound> {
    let cc = colour_channels(src, ctx)?;
    let mut programs = p.compile(cc).ok()?;
    if programs.iter().any(Program::uses_stats) {
        let region = ctx.bounds.intersect(&src.rect);
        let mut cache: Vec<((Chan, StatKind), f32)> = Vec::new();
        let mut lookup = |kind: StatKind, chan: Chan| {
            if let Some((_, v)) = cache.iter().find(|(k, _)| *k == (chan, kind)) {
                return *v;
            }
            let source = match (chan, cc) {
                (Chan::A, _) if !ctx.alpha => None,
                (Chan::A, _) => Some(Source::Channel(src.ch - 1)),
                (Chan::L, _) | (_, 1) => Some(Source::Luminance),
                (Chan::R, _) => Some(Source::Channel(0)),
                (Chan::G, _) => Some(Source::Channel(1)),
                (Chan::B, _) => Some(Source::Channel(2)),
            };
            // Without alpha every pixel is opaque: alpha is 1 throughout.
            let s = source.map_or(stats::Stats { count: 1, mean: 1.0, median: 1.0, mad: 0.0, sdev: 0.0, min: 1.0, max: 1.0 }, |source| {
                stats::of(src, region, ctx.alpha, cc, source)
            });
            let v = stat_value(&s, kind);
            cache.push(((chan, kind), v));
            v
        };
        programs.iter_mut().for_each(|p| p.bind(&mut lookup));
    }
    Some(Bound { programs })
}

/// Runs a bound expression over `out`.
pub(crate) fn run(bound: &Bound, src: &Image, out: Rect, ctx: &Ctx) -> Vec<f32> {
    let mut res = src.crop(out);
    let Some(cc) = colour_channels(src, ctx) else { return res };
    let n = src.ch;
    let (bw, bh) = (ctx.bounds.width() as f32, ctx.bounds.height() as f32);
    let mut vars = [0.0f32; VARS];
    vars[Var::W as usize] = bw;
    vars[Var::H as usize] = bh;
    let mut i = 0;
    for y in out.y0..out.y1 {
        vars[Var::Y as usize] = (y - ctx.bounds.y0) as f32;
        for x in out.x0..out.x1 {
            let px = &mut res[i..i + n];
            i += n;
            vars[Var::X as usize] = (x - ctx.bounds.x0) as f32;
            let (r, g, b) = if cc >= 3 { (px[0], px[1], px[2]) } else { (px[0], px[0], px[0]) };
            vars[Var::R as usize] = r;
            vars[Var::G as usize] = g;
            vars[Var::B as usize] = b;
            vars[Var::A as usize] = if ctx.alpha { px[n - 1] } else { 1.0 };
            vars[Var::L as usize] = luminance(px, cc);
            let mut new = [0.0f32; 3];
            for (c, prog) in bound.programs.iter().enumerate().take(cc) {
                vars[Var::V as usize] = px[c];
                new[c] = prog.eval(&vars);
            }
            px[..cc].copy_from_slice(&new[..cc]);
        }
    }
    res
}

/// The kernel without shared preparation: compiles and binds for this call.
pub(crate) fn kernel(src: &Image, out: Rect, ctx: &Ctx, p: &Expression) -> Vec<f32> {
    match prepare(p, src, ctx) {
        Some(bound) => run(&bound, src, out, ctx),
        None => src.crop(out),
    }
}
