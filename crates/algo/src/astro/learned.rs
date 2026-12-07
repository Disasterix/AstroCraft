//! Learned noise reduction and deconvolution: a small trained network (a U-Net) that removes
//! noise from linear astro data, or sharpens blurred and misshapen stars, run on the CPU without
//! any machine-learning library. Both kinds ([`ModelKind`]) are the same network with different
//! weights, prepared and tiled the same way; each kind has its own loaded model ([`load`]).
//!
//! The network sees one colour channel at a time, in units of that channel's own noise: the sky
//! level (median) is subtracted, the result divided by the noise sigma (measured from the median
//! absolute difference of horizontally neighbouring pixels, which stars barely move) and
//! compressed with asinh(v / 4), so bright stars don't dominate. It predicts the clean value in
//! the same units as a correction added to its input; the units are then undone. Training
//! prepares its data the same way (`E:/AstroCraft/tools/train_denoise.py`).
//!
//! The image is processed in overlapping tiles (in parallel), each a multiple of 16 pixels (the
//! network halves the size four times); only each tile's middle is kept, so the seams don't show.
//! Outside the image, tiles read the image mirrored at its edge.
//!
//! The network itself runs here on the CPU ([`Denoiser::denoise`]) or on anything that implements
//! [`TileNetwork`] ([`Denoiser::denoise_on`]), such as the GPU kernels in `photocraft-gpu`: the
//! preparation, tiling and assembly stay here either way, so both give the same result.
//!
//! Weights are read from a safetensors file: an 8-byte little-endian header length, a JSON header
//! naming each tensor's dtype, shape and byte range, then the raw little-endian data. Tensor names
//! follow the training script's module names (`enc.0.0.weight`, `up.0.bias`, `out.weight`, …).

use std::sync::{Arc, Mutex, RwLock};

use serde_json::Value;

use super::par;
use super::plane::{Plane, median_of};

/// asinh scale of the network's units, in noise sigmas.
const SOFT: f32 = 4.0;
/// Network levels: the size is halved this many times, so tiles are multiples of 2^LEVELS.
const LEVELS: usize = 4;
/// The kept middle of a tile, and the margin read around it.
const CORE: usize = 448;
const MARGIN: usize = 32;
/// The side of the tiles the network runs on: the kept middle and the margin on both sides.
pub const TILE: usize = CORE + 2 * MARGIN;
/// The most settings ([`Denoiser::conditions`]) a model may take.
const MAX_CONDITIONS: usize = 4;

/// Runs the network on prepared tiles somewhere other than this module's CPU code (a GPU).
pub trait TileNetwork: Sync {
    /// The most tiles one [`TileNetwork::run`] takes (at least 1).
    fn batch(&self) -> usize;
    /// The network's output for each tile of [`TILE`] × [`TILE`] prepared values, row by row, in
    /// order. An error stops the denoise; its text says why.
    fn run(&self, tiles: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, String>;
}

/// One convolution's weights, read-only: `weight` is `[cout][cin][k][k]`, or `[cin][cout][2][2]`
/// for the up-sampling (transposed) ones.
#[derive(Clone, Copy, Debug)]
pub struct ConvWeights<'a> {
    pub cin: usize,
    pub cout: usize,
    pub k: usize,
    pub weight: &'a [f32],
    pub bias: &'a [f32],
}

/// The whole network's weights, read-only: the encoder's blocks (two 3×3 convolutions each, the
/// first at full size, each next one after a 2×2 max-pool), the up-sampling convolutions, the
/// decoder's blocks (each reading the up-sampled maps, then the encoder's maps of that size), and
/// the 1×1 output convolution, whose result is added to the input.
#[derive(Clone, Debug)]
pub struct Layers<'a> {
    pub enc: Vec<[ConvWeights<'a>; 2]>,
    pub up: Vec<ConvWeights<'a>>,
    pub dec: Vec<[ConvWeights<'a>; 2]>,
    pub out: ConvWeights<'a>,
}

/// Why a model file could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelError(pub String);

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelError {}

fn err(msg: impl Into<String>) -> ModelError {
    ModelError(msg.into())
}

/// A convolution: `w` is `[cout][cin][k][k]` (for a transposed one, `[cin][cout][k][k]`).
#[derive(Clone, Debug)]
struct Conv {
    cin: usize,
    cout: usize,
    k: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

/// Two 3×3 convolutions, each followed by a leaky ReLU.
#[derive(Clone, Debug)]
struct Block(Conv, Conv);

/// A trained denoising network.
#[derive(Clone, Debug)]
pub struct Denoiser {
    enc: Vec<Block>,
    up: Vec<Conv>,
    dec: Vec<Block>,
    out: Conv,
}

/// Feature maps: `c` channels of `h` × `w`.
struct Maps {
    c: usize,
    h: usize,
    w: usize,
    data: Vec<f32>,
}

impl Maps {
    fn new(c: usize, h: usize, w: usize) -> Maps {
        Maps { c, h, w, data: vec![0.0; c * h * w] }
    }

    fn channel(&self, c: usize) -> &[f32] {
        &self.data[c * self.h * self.w..(c + 1) * self.h * self.w]
    }
}

const LEAK: f32 = 0.1;

/// Output channels computed together, so each input sample read feeds this many of them.
const GROUP: usize = 4;

/// 3×3 convolution with zero padding (or 1×1), then leaky ReLU when `act`.
///
/// Row by row, `GROUP` output channels at a time: the few input rows one output row needs stay in
/// cache while every output channel is made from them.
fn conv(x: &Maps, l: &Conv, act: bool) -> Maps {
    let (h, w) = (x.h, x.w);
    let mut out = Maps::new(l.cout, h, w);
    let r = l.k as isize / 2;
    let mut acc = vec![0.0f32; GROUP * w];
    for y in 0..h {
        for co0 in (0..l.cout).step_by(GROUP) {
            let n = GROUP.min(l.cout - co0);
            for g in 0..GROUP {
                acc[g * w..(g + 1) * w].fill(if g < n { l.b[co0 + g] } else { 0.0 });
            }
            for ci in 0..l.cin {
                let src = x.channel(ci);
                for ky in 0..l.k {
                    let sy = y as isize + ky as isize - r;
                    if sy < 0 || sy >= h as isize {
                        continue;
                    }
                    let srow = &src[sy as usize * w..(sy as usize + 1) * w];
                    for kx in 0..l.k {
                        let dx = kx as isize - r;
                        // Output x range whose input x + dx is inside the row.
                        let (x0, x1) = ((-dx).max(0) as usize, (w as isize - dx.max(0)) as usize);
                        let shifted = &srow[(x0 as isize + dx) as usize..(x1 as isize + dx) as usize];
                        let weight = |g: usize| if g < n { l.w[(((co0 + g) * l.cin + ci) * l.k + ky) * l.k + kx] } else { 0.0 };
                        let (w0, w1, w2, w3) = (weight(0), weight(1), weight(2), weight(3));
                        let (a0, rest) = acc.split_at_mut(w);
                        let (a1, rest) = rest.split_at_mut(w);
                        let (a2, a3) = rest.split_at_mut(w);
                        let rows = a0[x0..x1].iter_mut().zip(&mut a1[x0..x1]).zip(&mut a2[x0..x1]).zip(&mut a3[x0..x1]);
                        for ((((p0, p1), p2), p3), s) in rows.zip(shifted) {
                            *p0 += w0 * s;
                            *p1 += w1 * s;
                            *p2 += w2 * s;
                            *p3 += w3 * s;
                        }
                    }
                }
            }
            for g in 0..n {
                let row = &mut out.data[((co0 + g) * h + y) * w..((co0 + g) * h + y + 1) * w];
                row.copy_from_slice(&acc[g * w..(g + 1) * w]);
                if act {
                    row.iter_mut().for_each(|v| {
                        if *v < 0.0 {
                            *v *= LEAK;
                        }
                    });
                }
            }
        }
    }
    out
}

fn block(x: &Maps, b: &Block) -> Maps {
    conv(&conv(x, &b.0, true), &b.1, true)
}

fn max_pool(x: &Maps) -> Maps {
    let (h, w) = (x.h / 2, x.w / 2);
    let mut out = Maps::new(x.c, h, w);
    for c in 0..x.c {
        let src = x.channel(c);
        for y in 0..h {
            for xx in 0..w {
                let i = 2 * y * x.w + 2 * xx;
                out.data[(c * h + y) * w + xx] = src[i].max(src[i + 1]).max(src[i + x.w]).max(src[i + x.w + 1]);
            }
        }
    }
    out
}

/// 2×2 transposed convolution with stride 2: doubles the size.
fn up(x: &Maps, l: &Conv) -> Maps {
    let (h, w) = (x.h * 2, x.w * 2);
    let mut out = Maps::new(l.cout, h, w);
    for co in 0..l.cout {
        let o = &mut out.data[co * h * w..(co + 1) * h * w];
        o.fill(l.b[co]);
        for ci in 0..l.cin {
            let src = x.channel(ci);
            let k = &l.w[(ci * l.cout + co) * 4..(ci * l.cout + co) * 4 + 4];
            for y in 0..x.h {
                for xx in 0..x.w {
                    let v = src[y * x.w + xx];
                    let (r0, r1) = ((2 * y) * w + 2 * xx, (2 * y + 1) * w + 2 * xx);
                    o[r0] += v * k[0];
                    o[r0 + 1] += v * k[1];
                    o[r1] += v * k[2];
                    o[r1 + 1] += v * k[3];
                }
            }
        }
    }
    out
}

fn concat(a: Maps, b: &Maps) -> Maps {
    let mut data = a.data;
    data.extend_from_slice(&b.data);
    Maps { c: a.c + b.c, h: a.h, w: a.w, data }
}

impl Denoiser {
    /// The network in a safetensors file's bytes.
    pub fn from_safetensors(bytes: &[u8]) -> Result<Denoiser, ModelError> {
        let len = bytes.get(..8).map(|b| u64::from_le_bytes(b.try_into().unwrap_or_default())).ok_or_else(|| err("not a model file: too short"))?;
        let len = usize::try_from(len).map_err(|_| err("not a model file"))?;
        let header = bytes.get(8..8usize.saturating_add(len)).ok_or_else(|| err("not a model file: truncated header"))?;
        let header: Value = serde_json::from_slice(header).map_err(|e| err(format!("not a model file: {e}")))?;
        let data = &bytes[8 + len..];
        let tensor = |name: &str| -> Result<(Vec<usize>, Vec<f32>), ModelError> {
            let t = header.get(name).ok_or_else(|| err(format!("the model has no tensor {name}")))?;
            if t["dtype"] != "F32" {
                return Err(err(format!("{name}: only F32 tensors are supported")));
            }
            let shape: Vec<usize> = t["shape"].as_array().map(|a| a.iter().filter_map(Value::as_u64).map(|v| v as usize).collect()).unwrap_or_default();
            let range = t["data_offsets"].as_array().ok_or_else(|| err(format!("{name}: no data offsets")))?;
            let (a, b) = (range[0].as_u64().unwrap_or(0) as usize, range.get(1).and_then(Value::as_u64).unwrap_or(0) as usize);
            let raw = data.get(a..b).ok_or_else(|| err(format!("{name}: data out of range")))?;
            if raw.len() != shape.iter().product::<usize>() * 4 {
                return Err(err(format!("{name}: its size does not match its shape")));
            }
            Ok((shape, raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()))
        };
        let conv_layer = |prefix: &str, transposed: bool| -> Result<Conv, ModelError> {
            let (shape, w) = tensor(&format!("{prefix}.weight"))?;
            let (_, b) = tensor(&format!("{prefix}.bias"))?;
            let [a, c, k, k2] = shape[..] else { return Err(err(format!("{prefix}: a convolution needs a 4-D weight"))) };
            let (cin, cout) = if transposed { (a, c) } else { (c, a) };
            if k != k2 || b.len() != cout || (transposed && k != 2) {
                return Err(err(format!("{prefix}: unexpected shape {shape:?}")));
            }
            Ok(Conv { cin, cout, k, w, b })
        };
        let block_at =
            |prefix: &str| -> Result<Block, ModelError> { Ok(Block(conv_layer(&format!("{prefix}.0"), false)?, conv_layer(&format!("{prefix}.2"), false)?)) };
        let enc = (0..=LEVELS).map(|i| block_at(&format!("enc.{i}"))).collect::<Result<Vec<_>, _>>()?;
        let up = (0..LEVELS).map(|i| conv_layer(&format!("up.{i}"), true)).collect::<Result<Vec<_>, _>>()?;
        let dec = (0..LEVELS).map(|i| block_at(&format!("dec.{i}"))).collect::<Result<Vec<_>, _>>()?;
        let out = conv_layer("out", false)?;
        if !(1..=1 + MAX_CONDITIONS).contains(&enc[0].0.cin) || out.cout != 1 {
            return Err(err("the model must take one channel (and at most a few settings) and give one"));
        }
        Ok(Denoiser { enc, up, dec, out })
    }

    /// How many settings the model takes besides the image: its first layer's extra input
    /// channels, each a constant plane (0 for noise reduction and the first deconvolution model; 1,
    /// Strength, for later deconvolution models).
    pub fn conditions(&self) -> usize {
        self.enc[0].0.cin - 1
    }

    /// The model with `values` for its settings, as a one-input model. A constant input plane adds
    /// the same amount to every output of the first 3×3 convolution, except in the tile's outermost
    /// ring of pixels (where the zero padding cuts the kernel), which lies in the margin a tile's
    /// result is cut from; so each setting is folded into that layer's bias. Missing values count
    /// as 0; extra ones are ignored.
    pub fn conditioned(&self, values: &[f32]) -> Denoiser {
        let mut model = self.clone();
        let first = &self.enc[0].0;
        if first.cin == 1 {
            return model;
        }
        let kk = first.k * first.k;
        let mut w = Vec::with_capacity(first.cout * kk);
        let mut b = first.b.clone();
        for (co, bias) in b.iter_mut().enumerate() {
            let at = |ci: usize| &first.w[(co * first.cin + ci) * kk..(co * first.cin + ci + 1) * kk];
            w.extend_from_slice(at(0));
            for ci in 1..first.cin {
                *bias += values.get(ci - 1).copied().unwrap_or(0.0) * at(ci).iter().sum::<f32>();
            }
        }
        model.enc[0].0 = Conv { cin: 1, cout: first.cout, k: first.k, w, b };
        model
    }

    /// The network's weights, to run it elsewhere ([`TileNetwork`]).
    pub fn layers(&self) -> Layers<'_> {
        fn view(c: &Conv) -> ConvWeights<'_> {
            ConvWeights { cin: c.cin, cout: c.cout, k: c.k, weight: &c.w, bias: &c.b }
        }
        Layers {
            enc: self.enc.iter().map(|b| [view(&b.0), view(&b.1)]).collect(),
            up: self.up.iter().map(view).collect(),
            dec: self.dec.iter().map(|b| [view(&b.0), view(&b.1)]).collect(),
            out: view(&self.out),
        }
    }

    /// The network on one tile of prepared values (`h` and `w` multiples of 16).
    fn forward(&self, x: &Maps) -> Vec<f32> {
        let mut skips = Vec::new();
        let mut h = block(x, &self.enc[0]);
        for e in &self.enc[1..] {
            let pooled = max_pool(&h);
            skips.push(h);
            h = block(&pooled, e);
        }
        for (u, d) in self.up.iter().zip(&self.dec) {
            let skip = skips.pop().unwrap_or_else(|| Maps::new(0, 0, 0));
            h = block(&concat(up(&h, u), &skip), d);
        }
        let correction = conv(&h, &self.out, false);
        x.data.iter().zip(&correction.data).map(|(a, b)| a + b).collect()
    }

    /// `p` (linear data) with its noise removed, on the CPU; `amount` 0–1 blends from the input to
    /// the result. `keep_going` is asked between tiles with the share done; `false` cancels (`None`).
    pub fn denoise(&self, p: &Plane, amount: f32, keep_going: &(dyn Fn(f32) -> bool + Sync)) -> Option<Plane> {
        let Some(job) = Job::new(p, amount) else { return Some(p.clone()) };
        let done = std::sync::atomic::AtomicUsize::new(0);
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let results = par::map(&job.tiles, |&at| {
            if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                return Vec::new();
            }
            let y = self.forward(&Maps { c: 1, h: TILE, w: TILE, data: job.tile(at) });
            let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if !keep_going(n as f32 / job.tiles.len() as f32) {
                cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            y
        });
        if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        Some(job.assemble(p, &results))
    }

    /// As [`Denoiser::denoise`], with the network run by `net` ([`TileNetwork::batch`] tiles at a
    /// time; `keep_going` is asked between batches). `Err` when `net` fails.
    pub fn denoise_on(&self, net: &dyn TileNetwork, p: &Plane, amount: f32, keep_going: &(dyn Fn(f32) -> bool + Sync)) -> Result<Option<Plane>, String> {
        let Some(job) = Job::new(p, amount) else { return Ok(Some(p.clone())) };
        let mut results = Vec::with_capacity(job.tiles.len());
        for group in job.tiles.chunks(net.batch().max(1)) {
            let tiles: Vec<Vec<f32>> = par::map(group, |&at| job.tile(at));
            let out = net.run(&tiles)?;
            if out.len() != tiles.len() || out.iter().any(|t| t.len() != TILE * TILE) {
                return Err("the network gave back the wrong number or size of tiles".into());
            }
            results.extend(out);
            if !keep_going(results.len() as f32 / job.tiles.len() as f32) {
                return Ok(None);
            }
        }
        Ok(Some(job.assemble(p, &results)))
    }
}

/// One plane's denoise: its prepared values and the tiles they are cut into.
struct Job {
    w: usize,
    h: usize,
    level: f32,
    scale: f32,
    amount: f32,
    prepared: Vec<f32>,
    /// Each tile's kept middle's top-left corner.
    tiles: Vec<(usize, usize)>,
}

impl Job {
    /// `None` when there is nothing to do (an empty plane, or `amount` 0).
    fn new(p: &Plane, amount: f32) -> Option<Job> {
        let (w, h) = (p.w, p.h);
        if w == 0 || h == 0 || amount <= 0.0 {
            return None;
        }
        let level = median_of(p.data.iter().copied());
        let scale = noise_scale(p) * SOFT;
        let prepared = p.data.iter().map(|v| if v.is_finite() { ((v - level) / scale).asinh() } else { 0.0 }).collect();
        let tiles = (0..h.div_ceil(CORE)).flat_map(|ty| (0..w.div_ceil(CORE)).map(move |tx| (tx * CORE, ty * CORE))).collect();
        Some(Job { w, h, level, scale, amount: amount.min(1.0), prepared, tiles })
    }

    /// The prepared values of the tile whose middle starts at `(x0, y0)`, mirrored at the edges.
    fn tile(&self, (x0, y0): (usize, usize)) -> Vec<f32> {
        let mut t = vec![0.0; TILE * TILE];
        for ty in 0..TILE {
            let sy = mirror(y0 as isize + ty as isize - MARGIN as isize, self.h);
            for tx in 0..TILE {
                t[ty * TILE + tx] = self.prepared[sy * self.w + mirror(x0 as isize + tx as isize - MARGIN as isize, self.w)];
            }
        }
        t
    }

    /// `p` with each tile's middle replaced by the network's result (blended by `amount`).
    fn assemble(&self, p: &Plane, results: &[Vec<f32>]) -> Plane {
        let (w, h) = (self.w, self.h);
        let mut out = p.data.clone();
        for (&(x0, y0), y) in self.tiles.iter().zip(results) {
            for ty in 0..CORE.min(h - y0) {
                for tx in 0..CORE.min(w - x0) {
                    let i = (y0 + ty) * w + x0 + tx;
                    if out[i].is_finite() {
                        let clean = self.level + self.scale * y[(ty + MARGIN) * TILE + tx + MARGIN].sinh();
                        out[i] += self.amount * (clean - out[i]);
                    }
                }
            }
        }
        Plane { w, h, data: out }
    }
}

/// Makes the [`TileNetwork`] a model runs on (a GPU), with a name for where it runs; set once by
/// the app at start-up ([`set_network_factory`]).
pub type NetworkFactory = dyn Fn(&Denoiser) -> Result<(Box<dyn TileNetwork + Send>, String), String> + Send + Sync;

static FACTORY: RwLock<Option<Arc<NetworkFactory>>> = RwLock::new(None);
static LOADED: RwLock<[Option<Arc<Loaded>>; 2]> = RwLock::new([None, None]);

/// What a model was trained to do; each kind has its own model loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelKind {
    /// Noise Reduction's learned method: removes noise.
    NoiseReduction,
    /// Deconvolution's learned method: sharpens soft, elongated or misshapen stars and detail.
    Deconvolution,
}

impl ModelKind {
    fn slot(self) -> usize {
        match self {
            ModelKind::NoiseReduction => 0,
            ModelKind::Deconvolution => 1,
        }
    }
}

/// A model a learned method runs ([`load`]), and what it runs on.
pub struct Loaded {
    model: Denoiser,
    network: Option<Box<dyn TileNetwork + Send>>,
    /// Where it runs: the GPU's name, or "CPU" and why.
    runs_on: Mutex<String>,
    /// For a model with settings: the one-input model for the settings last asked for, and those.
    variant: Mutex<Option<(Vec<f32>, Arc<Loaded>)>>,
}

impl Loaded {
    /// How many settings the model takes ([`Denoiser::conditions`]).
    pub fn conditions(&self) -> usize {
        self.model.conditions()
    }

    /// The network on `p` with `values` for its settings ([`Denoiser::conditioned`]); a model
    /// without settings ignores them. The one-input model (and its GPU network) is kept for the
    /// next run with the same values.
    pub fn run_with(&self, p: &Plane, amount: f32, values: &[f32]) -> Plane {
        if self.model.conditions() == 0 {
            return self.run(p, amount);
        }
        let variant = {
            let mut slot = self.variant.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            match &*slot {
                Some((v, m)) if v.as_slice() == values => m.clone(),
                _ => {
                    let m = Arc::new(make(self.model.conditioned(values)));
                    *slot = Some((values.to_vec(), m.clone()));
                    m
                }
            }
        };
        variant.run(p, amount)
    }

    /// The network on `p` (see [`Denoiser::denoise`]) on the network's device, or on the CPU when
    /// there is none or it fails (then for good: [`Loaded::runs_on`] says why). A model with
    /// settings runs with them all 0.
    pub fn run(&self, p: &Plane, amount: f32) -> Plane {
        if self.model.conditions() > 0 {
            return self.run_with(p, amount, &[]);
        }
        if let Some(net) = &self.network
            && !self.runs_on().starts_with("CPU")
        {
            match self.model.denoise_on(net.as_ref(), p, amount, &|_| true) {
                Ok(Some(out)) => return out,
                Ok(None) => {}
                Err(e) => *self.runs_on.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = format!("CPU (the GPU failed: {e})"),
            }
        }
        self.model.denoise(p, amount, &|_| true).unwrap_or_else(|| p.clone())
    }

    /// Where the model runs: the GPU's name, or "CPU" and why.
    pub fn runs_on(&self) -> String {
        if let Some((_, variant)) = &*self.variant.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
            return variant.runs_on();
        }
        self.runs_on.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }
}

/// `model` on the network factory's device when it makes one, else on the CPU.
fn make(model: Denoiser) -> Loaded {
    let factory = FACTORY.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    let (network, runs_on) = match factory.map(|f| f(&model)) {
        Some(Ok((net, name))) => (Some(net), name),
        Some(Err(why)) => (None, format!("CPU ({why})")),
        None => (None, "CPU".into()),
    };
    Loaded { model, network, runs_on: Mutex::new(runs_on), variant: Mutex::new(None) }
}

/// Lets models run on another device: `factory` is asked for a network each time a model is
/// loaded. `None` runs them on the CPU.
pub fn set_network_factory(factory: Option<Arc<NetworkFactory>>) {
    *FACTORY.write().unwrap_or_else(std::sync::PoisonError::into_inner) = factory;
}

/// Makes `model` the one the learned method of `kind` runs, on the network factory's device when
/// it makes one. A model with settings runs as one-input models made for the settings asked for
/// ([`Loaded::run_with`]); the one for all-zero settings is made now, so where it runs is known.
pub fn load(kind: ModelKind, model: Denoiser) -> Arc<Loaded> {
    let loaded = if model.conditions() == 0 {
        Arc::new(make(model))
    } else {
        let zeros = vec![0.0; model.conditions()];
        let variant = Arc::new(make(model.conditioned(&zeros)));
        let runs_on = Mutex::new(variant.runs_on());
        Arc::new(Loaded { model, network: None, runs_on, variant: Mutex::new(Some((zeros, variant))) })
    };
    LOADED.write().unwrap_or_else(std::sync::PoisonError::into_inner)[kind.slot()] = Some(loaded.clone());
    loaded
}

/// The model of `kind` that [`load`] made current, if any.
pub fn loaded(kind: ModelKind) -> Option<Arc<Loaded>> {
    LOADED.read().unwrap_or_else(std::sync::PoisonError::into_inner)[kind.slot()].clone()
}

/// Index `i` reflected into `0..n` (… 2 1 0 1 2 … n−2 n−1 n−2 …).
fn mirror(i: isize, n: usize) -> usize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let m = i.rem_euclid(period);
    (if m < n { m } else { period - m }) as usize
}

/// The noise sigma the network's units are made of: [`noise_sigma`], or, where most neighbours
/// are equal (quantised or already smoothed data, where that is 0), the mean absolute difference
/// of neighbours, scaled as for Gaussian noise; never 0.
fn noise_scale(p: &Plane) -> f32 {
    let sigma = noise_sigma(p);
    if sigma > 0.0 {
        return sigma;
    }
    let (sum, n) = (0..p.h).step_by(2).fold((0.0f64, 0usize), |(s, n), y| {
        let row = &p.data[y * p.w..(y + 1) * p.w];
        let d = row.windows(2).map(|d| f64::from((d[1] - d[0]).abs())).filter(|d| d.is_finite());
        d.fold((s, n), |(s, n), d| (s + d, n + 1))
    });
    // E|a - b| = 2σ/√π for Gaussian noise of sigma σ in each.
    let mean = if n > 0 { sum / n as f64 } else { 0.0 };
    ((mean * std::f64::consts::PI.sqrt() / 2.0) as f32).max(1e-12)
}

/// The Gaussian noise sigma of `p`: the median absolute difference of horizontal neighbours on
/// every second row, over 0.6745 √2 (as the training script measures it).
pub fn noise_sigma(p: &Plane) -> f32 {
    let diffs = (0..p.h).step_by(2).flat_map(|y| {
        let row = &p.data[y * p.w..(y + 1) * p.w];
        row.windows(2).map(|d| (d[1] - d[0]).abs())
    });
    let d: Vec<f32> = diffs.collect();
    median_of(d.into_iter()) / (0.6745 * std::f32::consts::SQRT_2)
}

#[cfg(test)]
mod tests;
