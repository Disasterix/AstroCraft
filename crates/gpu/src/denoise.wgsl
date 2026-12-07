// The learned noise reduction network (`photocraft_algo::astro::learned`) as compute kernels.
//
// Feature maps are f32 arrays laid out [channel][tile][row][column] for a batch of `p.batch`
// tiles, so the channels of one map are contiguous and a decoder's input (the up-sampled maps,
// then the encoder's maps of that size) is one buffer that both write into, at channel offsets
// `out_off`. Weights are packed by the host as [group of 8 output channels][input channel]
// [kernel position][8] (zeros past the last output channel), two vec4s per position, so each
// thread makes 8 output channels from every input sample it reads.

struct Params {
    cin: u32,
    cout: u32,
    // The output's size (for `up`, twice the input's; for `pool`, half).
    h: u32,
    w: u32,
    batch: u32,
    // 1: leaky ReLU on the output.
    act: u32,
    // Channel offsets into the source and destination buffers.
    in_off: u32,
    out_off: u32,
}

const LEAK: f32 = 0.1;
// Threads along each side of a workgroup.
const WG: u32 = 16u;
// `conv3`'s input patch per channel (its 32 x 16 outputs and the 3x3 border), and the input
// channels read into workgroup memory between two barriers.
const TW: u32 = 34u;
const PATCH: u32 = 612u;
const CI: u32 = 4u;

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> wts: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;
@group(0) @binding(5) var<storage, read> res: array<f32>;

var<workgroup> tile: array<f32, 2448>; // CI * PATCH

fn at(c: u32, b: u32, y: u32, x: u32, h: u32, w: u32) -> u32 {
    return ((c * p.batch + b) * h + y) * w + x;
}

fn store(cg: u32, a0: vec4<f32>, a1: vec4<f32>, b: u32, y: u32, x: u32) {
    for (var j = 0u; j < 8u; j++) {
        let co = cg * 8u + j;
        if (co >= p.cout) {
            break;
        }
        var v = bias[co];
        if (j < 4u) {
            v += a0[j];
        } else {
            v += a1[j - 4u];
        }
        if (p.act == 1u && v < 0.0) {
            v *= LEAK;
        }
        dst[at(p.out_off + co, b, y, x, p.h, p.w)] = v;
    }
}

// 3x3 convolution with zero padding: workgroup (x, y) covers 32 x 16 outputs, two side by side
// per thread; z is the tile times the groups of 8 output channels. The 34 x 18 patches of `CI`
// input channels at a time are read into workgroup memory once and used by all 256 threads.
@compute @workgroup_size(16, 16, 1)
fn conv3(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let groups = (p.cout + 7u) / 8u;
    let b = wg.z / groups;
    let cg = wg.z % groups;
    let x = wg.x * 2u * WG + l.x * 2u;
    let y = wg.y * WG + l.y;
    let li = l.y * WG + l.x;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    for (var cb = 0u; cb < p.cin; cb += CI) {
        for (var i = li; i < CI * PATCH; i += WG * WG) {
            let c = cb + i / PATCH;
            let r = i % PATCH;
            let sy = i32(wg.y * WG + r / TW) - 1;
            let sx = i32(wg.x * 2u * WG + r % TW) - 1;
            var v = 0.0;
            if (c < p.cin && sy >= 0 && sy < i32(p.h) && sx >= 0 && sx < i32(p.w)) {
                v = src[at(p.in_off + c, b, u32(sy), u32(sx), p.h, p.w)];
            }
            tile[i] = v;
        }
        workgroupBarrier();
        let n = min(CI, p.cin - cb);
        for (var c = 0u; c < n; c++) {
            let wb = (cg * p.cin + cb + c) * 18u;
            let tb = c * PATCH + l.y * TW + l.x * 2u;
            for (var ky = 0u; ky < 3u; ky++) {
                for (var kx = 0u; kx < 3u; kx++) {
                    let t = tb + ky * TW + kx;
                    let v0 = tile[t];
                    let v1 = tile[t + 1u];
                    let k = wb + (ky * 3u + kx) * 2u;
                    let w0 = wts[k];
                    let w1 = wts[k + 1u];
                    a0 += v0 * w0;
                    a1 += v0 * w1;
                    c0 += v1 * w0;
                    c1 += v1 * w1;
                }
            }
        }
        workgroupBarrier();
    }
    if (y < p.h) {
        if (x < p.w) {
            store(cg, a0, a1, b, y, x);
        }
        if (x + 1u < p.w) {
            store(cg, c0, c1, b, y, x + 1u);
        }
    }
}

// 2x2 max-pool: z is channel times tile (over `cin` channels from `in_off`).
@compute @workgroup_size(16, 16, 1)
fn pool(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) {
        return;
    }
    let iw = p.w * 2u;
    let s = ((p.in_off * p.batch + g.z) * p.h * 2u + g.y * 2u) * iw + g.x * 2u;
    let v = max(max(src[s], src[s + 1u]), max(src[s + iw], src[s + iw + 1u]));
    dst[((p.out_off * p.batch + g.z) * p.h + g.y) * p.w + g.x] = v;
}

// 2x2 transposed convolution with stride 2: each output reads the one input sample under it,
// with the weights of its position in the 2 x 2 cell. z as in `conv3`.
@compute @workgroup_size(16, 16, 1)
fn up(@builtin(global_invocation_id) g: vec3<u32>) {
    let groups = (p.cout + 7u) / 8u;
    let b = g.z / groups;
    let cg = g.z % groups;
    if (g.x >= p.w || g.y >= p.h) {
        return;
    }
    let q = (g.y % 2u) * 2u + g.x % 2u;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    for (var ci = 0u; ci < p.cin; ci++) {
        let v = src[at(p.in_off + ci, b, g.y / 2u, g.x / 2u, p.h / 2u, p.w / 2u)];
        let k = ((cg * p.cin + ci) * 4u + q) * 2u;
        a0 += v * wts[k];
        a1 += v * wts[k + 1u];
    }
    store(cg, a0, a1, b, g.y, g.x);
}

// The 1x1 output convolution (one output channel), added to the network's input `res`.
@compute @workgroup_size(16, 16, 1)
fn head(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) {
        return;
    }
    var v = bias[0];
    for (var ci = 0u; ci < p.cin; ci++) {
        v += src[at(p.in_off + ci, g.z, g.y, g.x, p.h, p.w)] * wts[ci * 2u].x;
    }
    let i = at(0u, g.z, g.y, g.x, p.h, p.w);
    dst[i] = res[i] + v;
}
