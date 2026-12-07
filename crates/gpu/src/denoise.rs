//! Learned noise reduction's network on the GPU: [`GpuDenoiser`] runs
//! [`photocraft_algo::astro::learned::Denoiser`]'s layers as compute kernels (`denoise.wgsl`) on
//! a batch of tiles at a time, for [`Denoiser::denoise_on`], which still prepares, cuts and
//! reassembles the image on the CPU. Same maths in f32 as the CPU forward pass, summed in another
//! order, so the two agree to rounding.
//!
//! Every buffer and bind group is made once, in [`GpuDenoiser::new`], for a batch size the
//! device's buffer limits and the caller's memory budget allow; a run writes the tiles, records
//! every layer in one compute pass and reads the result back.

use std::sync::{Arc, Mutex};

use photocraft_algo::astro::learned::{ConvWeights, Denoiser, Layers, TILE, TileNetwork};

use crate::Unsupported;
use crate::paging::first_error;

/// The kernels' WGSL source.
pub const DENOISE_SHADER: &str = include_str!("denoise.wgsl");

/// Output channels one thread makes (the shader's packing).
const GROUP: usize = 8;
/// Workgroup side of every kernel.
const WG: u32 = 16;
/// The most tiles one run takes, however much memory there is.
const MAX_BATCH: usize = 8;
/// How long a run may take before it is given up on.
const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

#[derive(Clone, Copy)]
enum Kernel {
    Conv3,
    Pool,
    Up,
    Head,
}

/// One dispatch: its kernel, bindings and size.
struct Step {
    kernel: Kernel,
    bind: wgpu::BindGroup,
    groups: [u32; 3],
}

/// A feature-map buffer: `c` channels of `side`² for each tile of the batch.
struct Maps {
    buf: wgpu::Buffer,
    c: usize,
    side: usize,
}

/// The network's layers on one device, for a fixed batch of tiles.
pub struct GpuDenoiser {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: [wgpu::ComputePipeline; 4],
    steps: Vec<Step>,
    batch: usize,
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    staging: wgpu::Buffer,
    /// One run at a time: they share the buffers.
    busy: Mutex<()>,
}

fn bad(msg: impl Into<String>) -> Unsupported {
    Unsupported(msg.into())
}

/// `c`'s weights in the shader's order: [group of 8 outputs][input][position][8].
fn pack(c: &ConvWeights<'_>, transposed: bool) -> Vec<f32> {
    let kk = c.k * c.k;
    let groups = c.cout.div_ceil(GROUP);
    let mut out = vec![0.0; groups * c.cin * kk * GROUP];
    for co in 0..c.cout {
        for ci in 0..c.cin {
            for q in 0..kk {
                let w = if transposed { c.weight[(ci * c.cout + co) * kk + q] } else { c.weight[(co * c.cin + ci) * kk + q] };
                out[(((co / GROUP) * c.cin + ci) * kk + q) * GROUP + co % GROUP] = w;
            }
        }
    }
    out
}

/// Layer sizes that don't chain (a model this module can't run) are refused here, not on the GPU.
fn check(l: &Layers<'_>) -> Result<(), Unsupported> {
    let levels = l.up.len();
    if levels == 0 || l.enc.len() != levels + 1 || l.dec.len() != levels {
        return Err(bad("the model's levels don't match"));
    }
    if !TILE.is_multiple_of(1 << levels) || l.enc[0][0].cin != 1 || l.out.cout != 1 || l.out.k != 1 {
        return Err(bad("the model's input or output doesn't match"));
    }
    let threes = l.enc.iter().chain(&l.dec).flatten();
    if threes.clone().any(|c| c.k != 3) || l.up.iter().any(|c| c.k != 2) {
        return Err(bad("the model has kernels of another size"));
    }
    for (i, e) in l.enc.iter().enumerate() {
        let before = if i == 0 { 1 } else { l.enc[i - 1][1].cout };
        if e[0].cin != before || e[1].cin != e[0].cout {
            return Err(bad(format!("encoder level {i} doesn't chain")));
        }
    }
    let mut below = l.enc[levels][1].cout;
    for (i, (u, d)) in l.up.iter().zip(&l.dec).enumerate() {
        let level = levels - 1 - i;
        if u.cin != below || d[0].cin != u.cout + l.enc[level][1].cout || d[1].cin != d[0].cout {
            return Err(bad(format!("decoder level {level} doesn't chain")));
        }
        below = d[1].cout;
    }
    if l.out.cin != below {
        return Err(bad("the output layer doesn't match the decoder"));
    }
    Ok(())
}

/// Bytes of every feature map one tile needs, and of the largest one.
fn footprint(l: &Layers<'_>) -> (u64, u64) {
    let levels = l.up.len();
    let mut maps: Vec<(usize, usize)> = vec![(1, 0), (1, 0)]; // input, output
    for (lv, e) in l.enc.iter().enumerate() {
        let scratch = if lv < levels { e[0].cout.max(l.dec[levels - 1 - lv][0].cout) } else { e[0].cout };
        maps.push((scratch, lv));
        if lv > 0 {
            maps.push((l.enc[lv - 1][1].cout, lv));
        }
        if lv < levels {
            maps.push((l.up[levels - 1 - lv].cout + e[1].cout, lv));
            maps.push((l.dec[levels - 1 - lv][1].cout, lv));
        } else {
            maps.push((e[1].cout, lv));
        }
    }
    let bytes = |&(c, lv): &(usize, usize)| (c * (TILE >> lv) * (TILE >> lv) * 4) as u64;
    (maps.iter().map(bytes).sum(), maps.iter().map(bytes).max().unwrap_or(0))
}

impl GpuDenoiser {
    /// The tiles a run would take on a device with `limits`, within `budget` bytes of GPU memory
    /// for the feature maps (0 when not even one tile fits).
    pub fn batch_for(model: &Denoiser, limits: &wgpu::Limits, budget: u64) -> usize {
        let l = model.layers();
        let (total, largest) = footprint(&l);
        let binding = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let n = (binding / largest.max(1)).min(budget / total.max(1));
        usize::try_from(n).unwrap_or(MAX_BATCH).min(MAX_BATCH)
    }

    /// The kernels and buffers for `model` on `device`, taking as many tiles a run as `budget`
    /// bytes of feature maps allow. `Err` when the model or the device can't run them.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, model: &Denoiser, budget: u64) -> Result<GpuDenoiser, Unsupported> {
        let l = model.layers();
        check(&l)?;
        let batch = Self::batch_for(model, &device.limits(), budget);
        if batch == 0 {
            return Err(bad("not enough GPU memory for one tile of the network"));
        }
        let (built, error) = first_error(device, || Self::build(device, queue, &l, batch));
        match error {
            Some(e) => Err(bad(format!("the network didn't fit on the GPU: {e}"))),
            None => Ok(built),
        }
    }

    fn build(device: &wgpu::Device, queue: &wgpu::Queue, l: &Layers<'_>, batch: usize) -> GpuDenoiser {
        let module =
            device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("pc_denoise"), source: wgpu::ShaderSource::Wgsl(DENOISE_SHADER.into()) });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines = [pipeline("conv3"), pipeline("pool"), pipeline("up"), pipeline("head")];
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let maps = |label: &str, c: usize, level: usize| {
            let side = TILE >> level;
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (c * batch * side * side * 4) as u64,
                usage: storage,
                mapped_at_creation: false,
            });
            Maps { buf, c, side }
        };
        let data = |label: &str, values: &[f32]| {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (values.len().max(4) * 4) as u64,
                usage: storage,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buf, 0, bytemuck::cast_slice(values));
            buf
        };
        let levels = l.up.len();
        let input = maps("pc_denoise_in", 1, 0);
        let output = maps("pc_denoise_out", 1, 0);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pc_denoise_read"),
            size: output.buf.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut steps = Vec::new();
        let mut step = |kernel: Kernel, layer: Option<(&ConvWeights<'_>, bool)>, act: bool, from: (&Maps, usize, usize), to: (&Maps, usize), cout: usize| {
            let (src, in_off, cin) = from;
            let (dst, out_off) = to;
            let side = dst.side as u32;
            let params = [cin, cout, dst.side, dst.side, batch, usize::from(act), in_off, out_off].map(|v| v as u32);
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pc_denoise_params"),
                size: 32,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&params));
            let weights = layer.map(|(c, transposed)| (data("pc_denoise_w", &pack(c, transposed)), data("pc_denoise_b", c.bias)));
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dst.buf.as_entire_binding() },
            ];
            if let Some((w, b)) = &weights {
                entries.push(wgpu::BindGroupEntry { binding: 2, resource: w.as_entire_binding() });
                entries.push(wgpu::BindGroupEntry { binding: 3, resource: b.as_entire_binding() });
            }
            if matches!(kernel, Kernel::Head) {
                entries.push(wgpu::BindGroupEntry { binding: 5, resource: input.buf.as_entire_binding() });
            }
            let layout = pipelines[kernel as usize].get_bind_group_layout(0);
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("pc_denoise_bind"), layout: &layout, entries: &entries });
            let z = match kernel {
                Kernel::Conv3 | Kernel::Up => batch * cout.div_ceil(GROUP),
                Kernel::Pool => batch * cin,
                Kernel::Head => batch,
            };
            // `conv3` makes two outputs side by side per thread.
            let across = if matches!(kernel, Kernel::Conv3) { 2 * WG } else { WG };
            steps.push(Step { kernel, bind, groups: [side.div_ceil(across), side.div_ceil(WG), z as u32] });
        };
        let conv = |c: &ConvWeights<'_>| (c.cin, c.cout);
        // Encoder: each level's result goes into the tail of the decoder's input at that level
        // (or, at the bottom, a buffer of its own).
        let mut scratch = Vec::new();
        let mut cats = Vec::new();
        let mut prev: Option<(usize, usize)> = None; // (channel offset, channels) of the level above's result
        for (lv, e) in l.enc.iter().enumerate() {
            let (_, c0) = conv(&e[0]);
            let tmp = maps("pc_denoise_tmp", if lv < levels { c0.max(l.dec[levels - 1 - lv][0].cout) } else { c0 }, lv);
            let upc = if lv < levels { l.up[levels - 1 - lv].cout } else { 0 };
            let cat = maps("pc_denoise_cat", upc + e[1].cout, lv);
            match prev {
                None => step(Kernel::Conv3, Some((&e[0], false)), true, (&input, 0, 1), (&tmp, 0), c0),
                Some((off, c)) => {
                    let pooled = maps("pc_denoise_pool", c, lv);
                    let above: &Maps = &cats[lv - 1];
                    step(Kernel::Pool, None, false, (above, off, c), (&pooled, 0), c);
                    step(Kernel::Conv3, Some((&e[0], false)), true, (&pooled, 0, c), (&tmp, 0), c0);
                }
            }
            step(Kernel::Conv3, Some((&e[1], false)), true, (&tmp, 0, c0), (&cat, upc), e[1].cout);
            prev = Some((upc, e[1].cout));
            scratch.push(tmp);
            cats.push(cat);
        }
        // Decoder, from the bottom up.
        let mut below = levels; // the level whose result feeds the next up-sampling
        let mut results: Vec<Option<Maps>> = (0..levels).map(|_| None).collect();
        for (i, (u, d)) in l.up.iter().zip(&l.dec).enumerate() {
            let lv = levels - 1 - i;
            let (from, off, c) = match results.get(below).and_then(Option::as_ref) {
                Some(m) => (m, 0, m.c),
                None => (&cats[levels], 0, cats[levels].c),
            };
            step(Kernel::Up, Some((u, true)), false, (from, off, c), (&cats[lv], 0), u.cout);
            step(Kernel::Conv3, Some((&d[0], false)), true, (&cats[lv], 0, d[0].cin), (&scratch[lv], 0), d[0].cout);
            let out = maps("pc_denoise_dec", d[1].cout, lv);
            step(Kernel::Conv3, Some((&d[1], false)), true, (&scratch[lv], 0, d[0].cout), (&out, 0), d[1].cout);
            results[lv] = Some(out);
            below = lv;
        }
        if let Some(Some(last)) = results.first() {
            step(Kernel::Head, Some((&l.out, false)), false, (last, 0, last.c), (&output, 0), 1);
        }
        GpuDenoiser {
            device: device.clone(),
            queue: queue.clone(),
            pipelines,
            steps,
            batch,
            input: input.buf,
            output: output.buf,
            staging,
            busy: Mutex::new(()),
        }
    }

    fn run_batch(&self, tiles: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, String> {
        let _busy = self.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let n = TILE * TILE;
        let mut flat = vec![0.0f32; self.batch * n];
        for (i, t) in tiles.iter().enumerate() {
            flat[i * n..(i + 1) * n].copy_from_slice(t);
        }
        let ((), error) = first_error(&self.device, || {
            self.queue.write_buffer(&self.input, 0, bytemuck::cast_slice(&flat));
            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pc_denoise") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pc_denoise"), timestamp_writes: None });
                for s in &self.steps {
                    pass.set_pipeline(&self.pipelines[s.kernel as usize]);
                    pass.set_bind_group(0, &s.bind, &[]);
                    pass.dispatch_workgroups(s.groups[0], s.groups[1], s.groups[2]);
                }
            }
            enc.copy_buffer_to_buffer(&self.output, 0, &self.staging, 0, self.output.size());
            self.queue.submit([enc.finish()]);
        });
        if let Some(e) = error {
            return Err(format!("the GPU refused the network: {e}"));
        }
        let mapped: Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>> = Arc::default();
        let slot = mapped.clone();
        self.staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            *slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(r);
        });
        match self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(TIMEOUT) }) {
            Ok(_) => {}
            Err(e) => return Err(format!("the GPU didn't finish: {e}")),
        }
        match mapped.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take() {
            Some(Ok(())) => {}
            Some(Err(e)) => return Err(format!("reading the GPU's result failed: {e}")),
            None => return Err("the GPU's result never arrived".into()),
        }
        let out = {
            let view = self.staging.slice(..).get_mapped_range().map_err(|e| format!("reading the GPU's result failed: {e:?}"))?;
            let values: &[f32] = bytemuck::cast_slice(&view);
            (0..tiles.len()).map(|i| values[i * n..(i + 1) * n].to_vec()).collect()
        };
        self.staging.unmap();
        Ok(out)
    }
}

impl TileNetwork for GpuDenoiser {
    fn batch(&self) -> usize {
        self.batch
    }

    fn run(&self, tiles: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, String> {
        tiles.chunks(self.batch).try_fold(Vec::with_capacity(tiles.len()), |mut out, group| {
            out.extend(self.run_batch(group)?);
            Ok(out)
        })
    }
}

/// GPU memory the feature maps of a model loaded through [`use_gpu_for_learned_denoise`] may
/// take: room for one or two tiles, which keeps a GPU of a few gigabytes busy (more tiles a run
/// were measured no faster).
const APP_BUDGET: u64 = 512 << 20;

/// Lets the learned Noise Reduction and Deconvolution run on this machine's GPU (each loaded
/// model gets a device budget of its own): each model loaded from now on
/// ([`photocraft_algo::astro::learned::load`]) gets a [`GpuDenoiser`] on a headless device made the
/// first time one is needed. A software adapter is refused (the CPU code is faster), and any
/// failure leaves the model on the CPU, with the reason in its `runs_on`.
pub fn use_gpu_for_learned_denoise() {
    use photocraft_algo::astro::learned::{self, NetworkFactory};
    static CONTEXT: std::sync::OnceLock<Result<crate::context::NativeContext, String>> = std::sync::OnceLock::new();
    let factory: Arc<NetworkFactory> = Arc::new(|model: &Denoiser| {
        let ctx = CONTEXT.get_or_init(|| crate::context::NativeContext::new().map_err(|e| e.to_string())).as_ref().map_err(Clone::clone)?;
        if ctx.is_software() {
            return Err(format!("{} is a software adapter", ctx.adapter_name()));
        }
        let net = GpuDenoiser::new(ctx.device(), ctx.queue(), model, APP_BUDGET).map_err(|e| e.0)?;
        Ok((Box::new(net) as Box<dyn TileNetwork + Send>, format!("GPU ({})", ctx.adapter_name())))
    });
    learned::set_network_factory(Some(factory));
}
