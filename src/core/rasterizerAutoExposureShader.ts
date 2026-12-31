export const AUTO_EXPOSURE_SHADER_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> accumBuf: array<u32>;
@group(0) @binding(1) var<storage, read_write> blurBuf: array<f32>;
@group(0) @binding(2) var<storage, read_write> stateBuf: array<atomic<u32>>;

var<workgroup> wgSum: array<f32, 256>;
var<workgroup> sharedFloorB: f32;

fn ldU(i: u32) -> u32 { return atomicLoad(&stateBuf[i]); }
fn ldF(i: u32) -> f32 { return bitcast<f32>(ldU(i)); }
fn stF(i: u32, v: f32) { atomicStore(&stateBuf[i], bitcast<u32>(v)); }

fn read_pixel_luma(px: u32, py: u32, w: u32, maxPx: u32, invScale: f32) -> f32 {
    let idx = py * w + px;
    if (idx >= maxPx) { return 0.0; }
    let b4 = idx * 4u;
    if (accumBuf[b4 + 3u] > 0u) { return 0.35 * f32(accumBuf[b4 + 3u]) * invScale; }
    return (0.30 * f32(accumBuf[b4]) + 0.59 * f32(accumBuf[b4 + 1u]) + 0.11 * f32(accumBuf[b4 + 2u])) * invScale;
}

@compute @workgroup_size(16, 16, 1)
fn ae_box4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bw = ldU(8u);
    let bh = ldU(9u);
    if (gid.x >= bw || gid.y >= bh) { return; }
    let screenW = ldU(20u);
    let screenH = ldU(21u);
    let maxPx = ldU(22u);
    let invScale = ldF(17u);
    let x0 = gid.x * 4u;
    let y0 = gid.y * 4u;
    let x1 = min(screenW, x0 + 4u);
    let y1 = min(screenH, y0 + 4u);
    var sumL = 0.0;
    var cnt = 0.0;
    for (var py = y0; py < y1; py = py + 1u) {
        for (var px = x0; px < x1; px = px + 1u) {
            sumL = sumL + read_pixel_luma(px, py, screenW, maxPx, invScale);
            cnt = cnt + 1.0;
        }
    }
    blurBuf[gid.y * bw + gid.x] = sumL / max(1.0, cnt);
}

@compute @workgroup_size(16, 16, 1)
fn ae_blur7(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let bw = ldU(8u);
    let bh = ldU(9u);
    let bCells = bw * bh;
    var kw = array<f32, 4>(0.272478, 0.231671, 0.106997, 0.025093);
    var bVal = 0.0;
    if (gid.x < bw && gid.y < bh) {
        let maxBx = i32(bw) - 1;
        let maxBy = i32(bh) - 1;
        for (var dy = -3; dy <= 3; dy = dy + 1) {
            let rowOff = u32(clamp(i32(gid.y) + dy, 0, maxBy)) * bw;
            let wy = kw[u32(abs(dy))];
            for (var dx = -3; dx <= 3; dx = dx + 1) {
                bVal = bVal + blurBuf[rowOff + u32(clamp(i32(gid.x) + dx, 0, maxBx))] * (wy * kw[u32(abs(dx))]);
            }
        }
        blurBuf[bCells + gid.y * bw + gid.x] = bVal;
    }
    let flatLid = lid.y * 16u + lid.x;
    wgSum[flatLid] = bVal;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (flatLid < stride) { wgSum[flatLid] = wgSum[flatLid] + wgSum[flatLid + stride]; }
        workgroupBarrier();
    }
    if (flatLid == 0u) {
        blurBuf[2u * bCells + wid.y * ((bw + 15u) / 16u) + wid.x] = wgSum[0];
    }
}

fn luma_to_hist_bin(val: f32) -> u32 {
    return u32(clamp(floor((log2(max(val, 9.3132257e-10)) + 30.0) * (1024.0 / 48.0)), 0.0, 1023.0));
}

@compute @workgroup_size(256)
fn ae_hist(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let bCells = ldU(8u) * ldU(9u);
    let nWgTotal = ldU(10u);
    var partSum = 0.0;
    for (var k = lid.x; k < nWgTotal; k = k + 256u) {
        partSum = partSum + blurBuf[2u * bCells + k];
    }
    wgSum[lid.x] = partSum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (lid.x < stride) { wgSum[lid.x] = wgSum[lid.x] + wgSum[lid.x + stride]; }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        sharedFloorB = 0.02 * max(wgSum[0] / max(1.0, f32(bCells)), 1e-12);
    }
    workgroupBarrier();
    let floorB = sharedFloorB;
    if (gid.x < bCells) {
        let bVal = blurBuf[bCells + gid.x];
        if (bVal > floorB) {
            atomicAdd(&stateBuf[32u + luma_to_hist_bin(bVal)], 1u);
            atomicAdd(&stateBuf[2080u], 1u);
        }
    }
    let screenW = ldU(20u);
    let screenH = ldU(21u);
    let qw = (screenW + 2u) / 3u;
    if (gid.x < qw * ((screenH + 2u) / 3u)) {
        let qy = gid.x / qw;
        let qVal = read_pixel_luma((gid.x - qy * qw) * 3u, qy * 3u, screenW, ldU(22u), ldF(17u));
        if (qVal > max(1e-8, floorB * 0.12)) {
            atomicAdd(&stateBuf[1056u + luma_to_hist_bin(qVal)], 1u);
            atomicAdd(&stateBuf[2081u], 1u);
        }
    }
}

fn solve_hist_percentile(baseWord: u32, total: u32, pct: f32) -> f32 {
    if (total == 0u) { return 1e-5; }
    let goal = clamp(pct * f32(total), 0.5, max(0.5, f32(total) - 0.5));
    var cum = 0u;
    var lastVal = 1e-5;
    for (var b = 0u; b < 1024u; b = b + 1u) {
        let c = ldU(baseWord + b);
        if (c > 0u) {
            lastVal = exp2(-30.0 + (f32(b + 1u) * (48.0 / 1024.0)));
            if (f32(cum + c) >= goal) {
                return exp2(-30.0 + ((f32(b) + clamp((goal - f32(cum)) / f32(c), 0.0, 1.0)) * (48.0 / 1024.0)));
            }
            cum = cum + c;
        }
    }
    return lastVal;
}

@compute @workgroup_size(1)
fn ae_solve() {
    let countB = ldU(2080u);
    let countQ = ldU(2081u);
    var rawLo = 1e-6;
    var rawMd = 1e-5;
    var rawHi = 1e-4;
    if (countB > 0u) {
        rawLo = solve_hist_percentile(32u, countB, 0.04);
        rawMd = solve_hist_percentile(32u, countB, 0.50);
        rawHi = solve_hist_percentile(32u, countB, 0.997);
    }
    let pk = select(rawHi, solve_hist_percentile(1056u, countQ, 0.997), countQ > 0u);
    var lo = rawLo * ldF(12u);
    if (ldU(23u) != 0u) {
        lo = min(lo, 0.15 * rawMd);
    }
    let md = max(rawMd - lo, 1e-9);
    var w = max(rawHi - lo, max(ldF(13u) * md, ldF(14u) * pk));
    var k = min(ldF(15u) / md, ldF(16u) / max(w, 1e-9));
    if (ldU(11u) != 0u && countB > 0u) {
        let pLo = ldF(0u);
        let pK = ldF(1u);
        let pW = ldF(2u);
        if (pK > 0.0 && pW > 0.0) {
            let dMax = max(abs(lo - pLo) / max(pLo, 1e-7), max(abs(k - pK) / pK, abs(w - pW) / pW));
            if (dMax < 0.05) {
                lo = pLo;
                k = pK;
                w = pW;
            }
        }
    }
    let wk = w * k;
    stF(0u, lo);
    stF(1u, k);
    stF(2u, w);
    stF(3u, 1.0 / max(log(wk + sqrt(wk * wk + 1.0)), 1e-9));
}
`;
