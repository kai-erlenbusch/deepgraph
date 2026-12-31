import {
    buildGlobalFilterUniformsAndLassoWGSL,
    buildSharedFilterWGSL,
    SHARED_PCG_RTC_WGSL,
} from './FilterGpuResources.ts';
import { RAMP5_STOPS, TURBO_POLY, type Rgb3 } from './TileGpuStore.ts';

const SHARED_SLOT_UNIFORM_STRUCT_WGSL = /* wgsl */ `
struct SlotUniforms {
    camLeft: f32,
    camRight: f32,
    camBottom: f32,
    camTop: f32,
    screenWidth: u32,
    screenHeight: u32,
    numPoints: u32,
    mode: u32,

    tileOffsetX: f32,
    tileOffsetY: f32,
    tileScale: f32,
    spawnTime: f32,

    globalTime: f32,
    zoomT: f32,
    bCutoff: f32,
    dpr: f32,

    xDomMin: f32,
    xDomMax: f32,
    xRangeMin: f32,
    xRangeMax: f32,

    yDomMin: f32,
    yDomMax: f32,
    yRangeMin: f32,
    yRangeMax: f32,

    colorMin: f32,
    colorMax: f32,
    sizeMin: f32,
    sizeMax: f32,

    sizeRangeMin: f32,
    sizeRangeMax: f32,
    flags: u32,
    dictLen: u32,

    overviewContrastT: f32,
    deepHighlightT: f32,
    kernelRadius: f32,
    extraFlags: u32,

    rtcBaseX: f32,
    rtcStepX: f32,
    rtcBaseY: f32,
    rtcStepY: f32,

    invCamSpanX: f32,
    invCamSpanY: f32,
    transitionT: f32,
    maxAccumPixels: u32,

    prevXDomMin: f32,
    prevXDomMax: f32,
    prevXRangeMin: f32,
    prevXRangeMax: f32,

    prevYDomMin: f32,
    prevYDomMax: f32,
    prevYRangeMin: f32,
    prevYRangeMax: f32,

    prevRtcBaseX: f32,
    prevRtcStepX: f32,
    prevRtcBaseY: f32,
    prevRtcStepY: f32,

    logZoom: f32,
    pointSizeScale: f32,
    zoomBalance: f32,
    maxPointDiameterPx: f32,

    resolvedPointOpacity: f32,
    resolvedExposure: f32,
    mode1RefCount: f32,
    rowBaseOffset: u32,
};
`;

// Mode 2 (Per-Pixel Unbiased Mean Field):
// Separated valSum in word0 and wSum in word1 (3-bit sub-unit fixed point: 1 kernel unit = 8u),
// 12-bit quantized value tU in [0..4095] across the archive's unclamped [mode2EncMin, mode2EncMin + mode2EncSpan],
// interval-gated at 1,048,576u (1,048,576 * 4,095 = 4,293,918,720 < 2^32, preserving 18,724 points/px capacity with zero carry)
const SHARED_SPLATTING_MEAN_WGSL = /* wgsl */ `
const MODE2_MAX_WSUM: u32 = 1048576u;
const MODE2_W_UNIT: u32 = 8u;
const MODE2_MAX_TU: u32 = 4095u;

fn splat_mean_pixel(px: i32, py: i32, tNorm: f32, rawWeight: u32) {
    if (px < 0 || py < 0 || px >= i32(u.screenWidth) || py >= i32(u.screenHeight) || rawWeight == 0u) {
        return;
    }
    let idx = u32(py) * u.screenWidth + u32(px);
    if (idx >= u.maxAccumPixels) {
        return;
    }
    let weight = min(rawWeight, MODE2_MAX_WSUM);
    let base2 = idx * 2u;
    let prevW = atomicAdd(&accumBuf[base2 + 1u], 0u);
    if (prevW >= MODE2_MAX_WSUM) {
        return;
    }
    let claimedPrevW = atomicAdd(&accumBuf[base2 + 1u], weight);
    if (claimedPrevW >= MODE2_MAX_WSUM) {
        // Roll back excess weight if saturated simultaneously
        atomicSub(&accumBuf[base2 + 1u], weight);
        return;
    }
    let w = min(weight, MODE2_MAX_WSUM - claimedPrevW);
    if (w < weight) {
        atomicSub(&accumBuf[base2 + 1u], weight - w);
    }
    let tU = min(u32(clamp(tNorm, 0.0, 1.0) * f32(MODE2_MAX_TU) + 0.5), MODE2_MAX_TU);
    atomicAdd(&accumBuf[base2], tU * w);
}
`;

// Mode 0 True-Light Linear-Flux (4 x atomic<u32>, 16 B/px: [R, G, B, W]):
// Order-independent commutative fixed-point RGBA/weight accumulation gated at 0xE0000000u (< 2^32)
// so concurrent warps never wrap u32 and stationary frames exhibit 0.0000% shimmer.
const SHARED_SPLATTING_LINEAR_FLUX_WGSL = /* wgsl */ `
const LINEAR_FLUX_MAX_ACCUM: u32 = 3758096384u;
const LINEAR_FLUX_MAX_STEP: u32 = 402653184u;

fn splat_linear_flux_ch(wordIdx: u32, addU: u32) {
    if (addU == 0u) {
        return;
    }
    if (addU > 131072u && atomicLoad(&accumBuf[wordIdx]) >= LINEAR_FLUX_MAX_ACCUM) {
        return;
    }
    let prev = atomicAdd(&accumBuf[wordIdx], addU);
    if (prev >= LINEAR_FLUX_MAX_ACCUM) {
        atomicSub(&accumBuf[wordIdx], addU);
        return;
    }
    if (prev + addU > LINEAR_FLUX_MAX_ACCUM) {
        atomicSub(&accumBuf[wordIdx], (prev + addU) - LINEAR_FLUX_MAX_ACCUM);
    }
}

fn splat_linear_flux_pixel(px: i32, py: i32, scaledRgba: vec4<f32>) {
    if (px < 0 || py < 0 || px >= i32(u.screenWidth) || py >= i32(u.screenHeight)) {
        return;
    }
    let idx = u32(py) * u.screenWidth + u32(px);
    if (idx >= u.maxAccumPixels) {
        return;
    }
    var posRgba = max(vec4<f32>(0.0), scaledRgba);
    let maxComp = max(max(posRgba.r, posRgba.g), max(posRgba.b, posRgba.w));
    if (maxComp > f32(LINEAR_FLUX_MAX_STEP)) {
        posRgba = posRgba * (f32(LINEAR_FLUX_MAX_STEP) / maxComp);
    }
    let rU = min(u32(posRgba.r + 0.5), LINEAR_FLUX_MAX_STEP);
    let gU = min(u32(posRgba.g + 0.5), LINEAR_FLUX_MAX_STEP);
    let bU = min(u32(posRgba.b + 0.5), LINEAR_FLUX_MAX_STEP);
    let wU = min(u32(posRgba.w + 0.5), LINEAR_FLUX_MAX_STEP);
    if ((rU | gU | bU | wU) == 0u) {
        return;
    }
    let base4 = idx * 4u;
    if (wU > 0u) {
        if (wU > 131072u && atomicLoad(&accumBuf[base4 + 3u]) >= LINEAR_FLUX_MAX_ACCUM) {
            return;
        }
        let prevW = atomicAdd(&accumBuf[base4 + 3u], wU);
        if (prevW >= LINEAR_FLUX_MAX_ACCUM) {
            atomicSub(&accumBuf[base4 + 3u], wU);
            return;
        }
        let effW = min(wU, LINEAR_FLUX_MAX_ACCUM - prevW);
        var effR = rU;
        var effG = gU;
        var effB = bU;
        if (effW < wU) {
            atomicSub(&accumBuf[base4 + 3u], wU - effW);
            let wRatio = f32(effW) / f32(wU);
            effR = u32(round(f32(rU) * wRatio));
            effG = u32(round(f32(gU) * wRatio));
            effB = u32(round(f32(bU) * wRatio));
        }
        splat_linear_flux_ch(base4, effR);
        splat_linear_flux_ch(base4 + 1u, effG);
        splat_linear_flux_ch(base4 + 2u, effB);
        return;
    }
    splat_linear_flux_ch(base4, rU);
    splat_linear_flux_ch(base4 + 1u, gU);
    splat_linear_flux_ch(base4 + 2u, bU);
}
`;

export function buildRasterizerShaderWGSL(): {
    computeShaderCode: string;
    resolveShaderCode: string;
} {
        const sharedUniformStructWGSL = SHARED_SLOT_UNIFORM_STRUCT_WGSL;

        const sharedPaletteStructWGSL = /* wgsl */ `
struct PaletteUniforms {
    colors: array<vec4<u32>, 16>,
    customStops: array<vec4<u32>, 4>,
    customMeta: vec4<u32>,
    optSizeContrast: vec4<f32>,
    optOpacityContrast: vec4<f32>,
    optFeatherAndDeep: vec4<f32>,
    bgColor: vec4<f32>,
    optFluxParams0: vec4<f32>,
    optFluxParams1: vec4<f32>,
    optStretch0: vec4<f32>,
    optStretch1: vec4<f32>,
};
`;

        const fmtRamp5 = (stops: readonly [Rgb3, Rgb3, Rgb3, Rgb3, Rgb3]) =>
            stops.map((c) => `vec3f(${c.map((x) => x.toFixed(3)).join(',')})`).join(',');
        const rampBranchesWgsl = (['plasma', 'magma', 'inferno', 'rdbu', 'coolwarm', 'jet'] as const)
            .map((k, i) => `if(scaleId==${i + 1}u){return ramp5(t,${fmtRamp5(RAMP5_STOPS[k])});}`)
            .join('');
        const turboWgsl = TURBO_POLY.map(
            ([c0, c1, c2, c3, c4, c5]) =>
                `dot(v4,vec4f(${c0},${c1},${c2},${c3}))+dot(v2,vec2f(${c4},${c5}))`
        ).join(',');

        const sharedColormapWGSL = /* wgsl */ `
fn unpack_rgb24(hex: u32) -> vec3<f32> {
    return vec3<f32>(
        f32((hex >> 16u) & 255u) / 255.0,
        f32((hex >> 8u) & 255u) / 255.0,
        f32(hex & 255u) / 255.0
    );
}

fn ramp5(t: f32, c1: vec3<f32>, c2: vec3<f32>, c3: vec3<f32>, c4: vec3<f32>, c5: vec3<f32>) -> vec3<f32> {
    var c = mix(c1, c2, smoothstep(0.0, 0.25, t));
    c = mix(c, c3, smoothstep(0.25, 0.50, t));
    c = mix(c, c4, smoothstep(0.50, 0.75, t));
    return mix(c, c5, smoothstep(0.75, 1.0, t));
}

fn eval_ramp(t: f32, scaleId: u32) -> vec3<f32> {
    ${rampBranchesWgsl}
    if (scaleId == 7u) {
        let x = clamp(t, 0.0, 1.0);
        let v4 = vec4<f32>(1.0, x, x * x, x * x * x);
        let v2 = v4.zw * v4.z;
        return clamp(vec3<f32>(${turboWgsl}), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (scaleId == 8u && palette.customMeta.x >= 2u) {
        let nStops = min(palette.customMeta.x, 16u);
        let scaled = clamp(t, 0.0, 1.0) * f32(nStops - 1u);
        let idx0 = min(u32(floor(scaled)), nStops - 2u);
        let idx1 = idx0 + 1u;
        let localT = smoothstep(0.0, 1.0, clamp(scaled - f32(idx0), 0.0, 1.0));
        let c0 = unpack_rgb24(palette.customStops[idx0 >> 2u][idx0 & 3u]);
        let c1 = unpack_rgb24(palette.customStops[idx1 >> 2u][idx1 & 3u]);
        return mix(c0, c1, localT);
    }
    return ramp5(t, ${fmtRamp5(RAMP5_STOPS.viridis)});
}

fn eval_neutral_rgb(isLightBg: bool) -> vec3<f32> {
    return select(vec3<f32>(0.82, 0.84, 0.86), vec3<f32>(0.22, 0.24, 0.26), isLightBg);
}
`;

        const computeShaderCode = /* wgsl */ `
${sharedUniformStructWGSL}
${sharedPaletteStructWGSL}

@group(0) @binding(0) var<uniform> u: SlotUniforms;
@group(0) @binding(1) var<storage, read> xyBuf: array<u32>;
@group(0) @binding(2) var<storage, read> colorBuf: array<f32>;
@group(0) @binding(3) var<storage, read> sizeBuf: array<f32>;
@group(0) @binding(4) var<storage, read> xBuf: array<f32>;
@group(0) @binding(5) var<storage, read> yBuf: array<f32>;
@group(0) @binding(6) var<uniform> palette: PaletteUniforms;
@group(0) @binding(7) var<storage, read_write> accumBuf: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> prevXBuf: array<f32>;
@group(0) @binding(9) var<storage, read> prevYBuf: array<f32>;
${buildSharedFilterWGSL(10, 11, 12)}
${SHARED_PCG_RTC_WGSL}

${sharedColormapWGSL}

fn eval_color(rawVal: f32, globalX: f32, globalY: f32) -> vec3<f32> {
    if ((u.extraFlags & 256u) != 0u) {
        return eval_neutral_rgb((u.extraFlags & 1u) != 0u);
    }
    let isCat = (u.flags & 4u) != 0u;
    let colorSrc = (u.flags >> 14u) & 3u;
    var val = rawVal;
    if (colorSrc == 1u) {
        val = globalX;
    } else if (colorSrc == 2u) {
        val = globalY;
    }
    if (isCat && u.dictLen > 0u) {
        if (!(val == val) || val < 0.0) {
            return vec3<f32>(0.42, 0.42, 0.46);
        }
        let code = u32(clamp(val, 0.0, f32(u.dictLen - 1u)));
        if (code < 64u) {
            return unpack_rgb24(palette.colors[code >> 2u][code & 3u]);
        }
        let h6 = fract(f32(code) * 0.61803398875) * 6.0;
        let hi = u32(floor(h6)) % 6u;
        let f = h6 - floor(h6);
        let v = 0.88;
        let s = 0.65;
        let p = v * (1.0 - s);
        let q = v * (1.0 - f * s);
        let t = v * (1.0 - (1.0 - f) * s);
        if (hi == 0u) { return vec3<f32>(v, t, p); }
        if (hi == 1u) { return vec3<f32>(q, v, p); }
        if (hi == 2u) { return vec3<f32>(p, v, t); }
        if (hi == 3u) { return vec3<f32>(p, q, v); }
        if (hi == 4u) { return vec3<f32>(t, p, v); }
        return vec3<f32>(v, p, q);
    }

    if (!(val == val)) {
        val = 0.0;
    }

    let rawCSpan = u.colorMax - u.colorMin;
    let cSpan = select(rawCSpan, 1e-30, abs(rawCSpan) < 1e-30);
    var t = clamp((val - u.colorMin) / cSpan, 0.0, 1.0);
    if ((u.extraFlags & 2u) != 0u) {
        t = 1.0 - t;
    }
    let scaleId = (u.flags >> 8u) & 15u;
    return eval_ramp(t, scaleId);
}

fn eval_numeric_t(rawVal: f32, globalX: f32, globalY: f32) -> f32 {
    let colorSrc = (u.flags >> 14u) & 3u;
    var val = rawVal;
    if (colorSrc == 1u) {
        val = globalX;
    } else if (colorSrc == 2u) {
        val = globalY;
    }
    if (!(val == val)) {
        val = 0.0;
    }
    let rawCSpan = u.colorMax - u.colorMin;
    let cSpan = select(rawCSpan, 1e-30, abs(rawCSpan) < 1e-30);
    var t = clamp((val - u.colorMin) / cSpan, 0.0, 1.0);
    if ((u.extraFlags & 2u) != 0u) {
        t = 1.0 - t;
    }
    return t;
}

fn three_aces_filmic(color: vec3<f32>, exposure: f32) -> vec3<f32> {
    let c = (color * exposure) / 0.6;
    let aIn = vec3<f32>(
        0.59719 * c.r + 0.35458 * c.g + 0.04823 * c.b,
        0.07600 * c.r + 0.90834 * c.g + 0.01566 * c.b,
        0.02840 * c.r + 0.13383 * c.g + 0.83777 * c.b
    );
    let num = aIn * (aIn + 0.0245786) - 0.000090537;
    let den = aIn * (0.983729 * aIn + 0.4329510) + 0.238081;
    let odt = num / den;
    let aOut = vec3<f32>(
         1.60475 * odt.r - 0.53108 * odt.g - 0.07367 * odt.b,
        -0.10208 * odt.r + 1.10813 * odt.g - 0.00605 * odt.b,
        -0.00327 * odt.r - 0.07276 * odt.g + 1.07602 * odt.b
    );
    return clamp(aOut, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb_ch(v: f32) -> f32 {
    if (v <= 0.0031308) {
        return max(0.0, v * 12.92);
    }
    let s1 = sqrt(v);
    let s2 = sqrt(s1);
    let s3 = sqrt(s2);
    return clamp(0.662002687 * s1 + 0.684122060 * s2 - 0.323583601 * s3 - 0.022541147 * v, 0.0, 1.0);
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_ch(c.r),
        linear_to_srgb_ch(c.g),
        linear_to_srgb_ch(c.b)
    );
}

// Mode 0 (Additive Optical RGB Splatting — D10):
// 16-bit channels in 2 x u32 (word0 = R16 | G16<<16, word1 = B16 | fluxTickets16<<16), scale 1.0 = 1024.0.
// Reserves ticket = ceil(max(rU, gU, bU) / 16) (1..32) gated at <= 3840u (3840 * 16 = 61,440 < 65,535),
// allowing up to 3,840 points/pixel (40x higher than 96-hit cap) with zero R16->G16/B16 carry and 0.0000% shimmer
// even on 80+ SM discrete GPUs where hundreds of warps hit dense-core pixels concurrently.
fn splat_optical_pixel(px: i32, py: i32, baseColor: vec3<f32>, safeAlpha: f32, exposure: f32) {
    if (px < 0 || py < 0 || px >= i32(u.screenWidth) || py >= i32(u.screenHeight)) {
        return;
    }
    let idx = u32(py) * u.screenWidth + u32(px);
    if (idx >= u.maxAccumPixels) {
        return;
    }
    let base2 = idx * 2u;
    let preW1 = atomicLoad(&accumBuf[base2 + 1u]);
    if ((preW1 >> 16u) >= 3840u) {
        return;
    }

    let srgb = linear_to_srgb(three_aces_filmic(baseColor * safeAlpha, exposure));
    let scale = 1024.0;
    let rU = min(u32(max(0.0, srgb.r * scale + 0.5)), 512u);
    let gU = min(u32(max(0.0, srgb.g * scale + 0.5)), 512u);
    let bU = min(u32(max(0.0, srgb.b * scale + 0.5)), 512u);
    let cMax = max(rU, max(gU, bU));
    if (cMax == 0u) {
        return;
    }

    let ticket = (cMax + 15u) >> 4u;
    let prevW1 = atomicAdd(&accumBuf[base2 + 1u], ticket << 16u);
    let prevTickets = prevW1 >> 16u;
    if (prevTickets + ticket > 3840u) {
        atomicSub(&accumBuf[base2 + 1u], ticket << 16u);
        return;
    }

    let rgPack = rU | (gU << 16u);
    if (rgPack > 0u) {
        atomicAdd(&accumBuf[base2], rgPack);
    }
    if (bU > 0u) {
        atomicAdd(&accumBuf[base2 + 1u], bU);
    }
}

// Mode 1 (BOTH Categorical & Generic Numeric Log-Density — D10 + v0.1.1 Pushback #11):
// - Categorical (isCat=true):
//   - word0 = rSum_u16 | (wRgbSum_u16 << 16), word1 = gSum_u16 | (bSum_u16 << 16)
//   - Q = 12.0 (64/64 unique palette colors), wRgb = max(1u, (w + 1u) >> 1u), interval-gated at
//     wRgbSum < 5120u (5120 * 12 = 61,440 < 65,535 -> 2,560 center hits, zero carry, 0.0000% shimmer)
// - Numeric (isCat=false):
//   - word0 = exact 32-bit weighted hit count, word1 = sum(tU * wVal) gated at prevW < 1048576u
fn splat_log_density_pixel(px: i32, py: i32, baseColor: vec3<f32>, tNorm: f32, w: u32, isCat: bool, isDiscShape: bool) {
    if (px < 0 || py < 0 || px >= i32(u.screenWidth) || py >= i32(u.screenHeight) || w == 0u) {
        return;
    }
    let idx = u32(py) * u.screenWidth + u32(px);
    if (idx >= u.maxAccumPixels) {
        return;
    }
    let base2 = idx * 2u;
    if (isCat) {
        let wRgb = select(max(1u, (w + 1u) >> 1u), w, isDiscShape);
        let preW0 = atomicLoad(&accumBuf[base2]);
        if ((preW0 >> 16u) >= 5120u) {
            return;
        }
        let prevW0 = atomicAdd(&accumBuf[base2], wRgb << 16u);
        let prevWRgb = prevW0 >> 16u;
        if (prevWRgb >= 5120u) {
            atomicSub(&accumBuf[base2], wRgb << 16u);
            return;
        }
        let effWRgb = min(wRgb, 5120u - prevWRgb);
        if (effWRgb < wRgb) {
            atomicSub(&accumBuf[base2], (wRgb - effWRgb) << 16u);
        }
        let rQ = u32(clamp(round(baseColor.r * 12.0), 0.0, 12.0)) * effWRgb;
        let gQ = u32(clamp(round(baseColor.g * 12.0), 0.0, 12.0)) * effWRgb;
        let bQ = u32(clamp(round(baseColor.b * 12.0), 0.0, 12.0)) * effWRgb;
        if (rQ > 0u) {
            atomicAdd(&accumBuf[base2], rQ);
        }
        let gbPack = gQ | (bQ << 16u);
        if (gbPack > 0u) {
            atomicAdd(&accumBuf[base2 + 1u], gbPack);
        }
    } else {
        let prevW = atomicAdd(&accumBuf[base2], w);
        if (prevW < 1048576u) {
            let wVal = min(w, 1048576u - prevW);
            let tU = min(u32(clamp(tNorm, 0.0, 1.0) * 1023.0 + 0.5), 1023u);
            atomicAdd(&accumBuf[base2 + 1u], tU * wVal);
        }
    }
}

${SHARED_SPLATTING_MEAN_WGSL}
${SHARED_SPLATTING_LINEAR_FLUX_WGSL}

fn norm_cdf_approx(z: f32) -> f32 {
    let x = abs(z) * 0.70710678;
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erfcVal = poly * exp(-x * x);
    return select(1.0 - 0.5 * erfcVal, 0.5 * erfcVal, z < 0.0);
}

fn splat_linear_flux_point(fx: f32, fy: f32, sig: f32, scaledAmpRgba: vec4<f32>) {
    if (sig <= 0.45) {
        let px = fx - 0.5;
        let py = fy - 0.5;
        let ix = i32(floor(px));
        let iy = i32(floor(py));
        let tx = px - f32(ix);
        let ty = py - f32(iy);
        splat_linear_flux_pixel(ix, iy, scaledAmpRgba * ((1.0 - tx) * (1.0 - ty)));
        splat_linear_flux_pixel(ix + 1, iy, scaledAmpRgba * (tx * (1.0 - ty)));
        splat_linear_flux_pixel(ix, iy + 1, scaledAmpRgba * ((1.0 - tx) * ty));
        splat_linear_flux_pixel(ix + 1, iy + 1, scaledAmpRgba * (tx * ty));
        return;
    }

    let rad = min(12.0, 2.2 * sig);
    let rawMinX = i32(floor(fx - rad));
    let rawMaxX = i32(floor(fx + rad));
    let rawMinY = i32(floor(fy - rad));
    let rawMaxY = i32(floor(fy + rad));
    let minPx = max(0, rawMinX);
    let maxPx = min(i32(u.screenWidth) - 1, rawMaxX);
    let minPy = max(0, rawMinY);
    let maxPy = min(i32(u.screenHeight) - 1, rawMaxY);
    if (minPx > maxPx || minPy > maxPy) {
        return;
    }

    let invSig = 1.0 / sig;
    let spanX = max(1e-6, norm_cdf_approx((f32(rawMaxX + 1) - fx) * invSig) - norm_cdf_approx((f32(rawMinX) - fx) * invSig));
    let spanY = max(1e-6, norm_cdf_approx((f32(rawMaxY + 1) - fy) * invSig) - norm_cdf_approx((f32(rawMinY) - fy) * invSig));
    let normAmp = scaledAmpRgba / (spanX * spanY);

    var wxArr: array<f32, 26>;
    let countX = min(25, maxPx - minPx + 1);
    var prevCdfX = norm_cdf_approx((f32(minPx) - fx) * invSig);
    for (var kx = 0; kx < countX; kx = kx + 1) {
        let nextCdfX = norm_cdf_approx((f32(minPx + kx + 1) - fx) * invSig);
        wxArr[kx] = max(0.0, nextCdfX - prevCdfX);
        prevCdfX = nextCdfX;
    }

    var prevCdfY = norm_cdf_approx((f32(minPy) - fy) * invSig);
    for (var py = minPy; py <= maxPy; py = py + 1) {
        let nextCdfY = norm_cdf_approx((f32(py + 1) - fy) * invSig);
        let wy = max(0.0, nextCdfY - prevCdfY);
        prevCdfY = nextCdfY;
        if (wy > 0.0) {
            for (var kx = 0; kx < countX; kx = kx + 1) {
                let wxy = wy * wxArr[kx];
                if (wxy > 0.0) {
                    splat_linear_flux_pixel(minPx + kx, py, normAmp * wxy);
                }
            }
        }
    }
}

fn splat_point_impl(gid: vec3<u32>, passKind: u32) {
    if (gid.x >= u.numPoints) {
        return;
    }
    // 2048-element bijective Hilbert warp de-correlation (chunk-local for 262,144-row slices)
    let blockEnd = (gid.x & ~2047u) + 2048u;
    let scrambled = gid.x ^ ((gid.x & 31u) << 6u);
    let localI = select(gid.x, scrambled, blockEnd <= u.numPoints);
    let i = u.rowBaseOffset + localI;

    let isXSpatial = (u.flags & 1u) != 0u;
    let isYSpatial = (u.flags & 2u) != 0u;
    let xIsY16 = (u.flags & 4096u) != 0u;
    let yIsX16 = (u.flags & 8192u) != 0u;
    let isTransitioning = (u.extraFlags & 65536u) != 0u;
    let isXLiteral = (u.extraFlags & (1u << 21u)) != 0u;
    let isYLiteral = (u.extraFlags & (1u << 22u)) != 0u;
    let prevIsXLiteral = (u.extraFlags & (1u << 23u)) != 0u;
    let prevIsYLiteral = (u.extraFlags & (1u << 24u)) != 0u;
    let hasColorBuf = (u.extraFlags & (1u << 25u)) != 0u;
    let hasSizeBuf = (u.extraFlags & (1u << 26u)) != 0u;
    let hasXBuf = (u.extraFlags & (1u << 27u)) != 0u;
    let hasYBuf = (u.extraFlags & (1u << 28u)) != 0u;
    let hasPrevXBuf = (u.extraFlags & (1u << 29u)) != 0u;
    let hasPrevYBuf = (u.extraFlags & (1u << 30u)) != 0u;

    let xyPacked = xyBuf[i];
    let rawX = f32(xyPacked & 0xFFFFu) / 65535.0;
    let rawY = f32((xyPacked >> 16u) & 0xFFFFu) / 65535.0;

    let camSpanX = max(1e-12, u.camRight - u.camLeft);
    let camSpanY = max(1e-12, u.camTop - u.camBottom);

    // 1. RTC-accurate coarse frustum culling (skipped during 2s axis transition)
    if (isXSpatial && isYSpatial && !isTransitioning) {
        let coarseRelX = u.rtcBaseX + select(rawX, rawY, xIsY16) * u.rtcStepX;
        let coarseFromTopY = u.rtcBaseY + select(rawY, rawX, yIsX16) * u.rtcStepY;
        let padX = max(abs(u.rtcStepX) * 0.002, camSpanX * 0.02);
        let padY = max(abs(u.rtcStepY) * 0.002, camSpanY * 0.02);
        if (coarseRelX < -padX || coarseRelX > camSpanX + padX ||
            coarseFromTopY < -padY || coarseFromTopY > camSpanY + padY) {
            return;
        }
    }

    // 2. Sub-texel anti-aliasing jitter + normalized size / opt-in zoomReveal check
    let jitterX = (pcg_hash(i) - 0.5) / 65535.0;
    let jitterY = (pcg_hash(i + 12345u) - 0.5) / 65535.0;
    let subX = rawX + jitterX;
    let subY = rawY + jitterY;
    let globalX = u.tileOffsetX + subX * u.tileScale;
    let globalY = u.tileOffsetY + subY * u.tileScale;

    let sizeSrc = (u.flags >> 16u) & 3u;
    let hasSizeChannel = hasSizeBuf || (sizeSrc != 0u);
    var rawSize = 0.0;
    if (sizeSrc == 1u) {
        rawSize = globalX;
    } else if (sizeSrc == 2u) {
        rawSize = globalY;
    } else if (hasSizeBuf) {
        rawSize = sizeBuf[i];
    }
    var normIntensity = 0.5;
    if (u.mode == 0u) {
        if (hasSizeChannel) {
            if (!(rawSize == rawSize)) {
                return;
            }
            let rawSSpan0 = u.sizeMax - u.sizeMin;
            let sSpan0 = select(rawSSpan0, 1e-6, abs(rawSSpan0) < 1e-6);
            normIntensity = (rawSize - u.sizeMin) / sSpan0;
        }
        let hasZoomReveal = (u.extraFlags & 4u) != 0u;
        if (hasZoomReveal && normIntensity < u.bCutoff) {
            return;
        }
    }

    var relWorldX = 0.0;
    var fromTopY = 0.0;
    if (
        !project_axis_val(isXSpatial, select(subX, subY, xIsY16), hasXBuf, xBuf[select(0u, i, hasXBuf)], u.xDomMin, u.xDomMax, u.rtcBaseX, u.rtcStepX, isXLiteral, &relWorldX) ||
        !project_axis_val(isYSpatial, select(subY, subX, yIsX16), hasYBuf, yBuf[select(0u, i, hasYBuf)], u.yDomMin, u.yDomMax, u.rtcBaseY, u.rtcStepY, isYLiteral, &fromTopY)
    ) {
        return;
    }

    // 3b. Zero-SQL GPU Cross-Filter & 2D Brush/Lasso/Bitmask evaluation (in target axis space BEFORE 2s mix)
    if (filterU.header.x != 0u) {
        var filtCVal = 0.0;
        if (hasColorBuf) { filtCVal = colorBuf[i]; }
        var filtSVal = 0.0;
        if (hasSizeBuf) { filtSVal = sizeBuf[i]; }
        var filtXVal = 0.0;
        if (hasXBuf) { filtXVal = xBuf[i]; }
        var filtYVal = 0.0;
        if (hasYBuf) { filtYVal = yBuf[i]; }
        let userSelected = eval_user_filter_selected(
            localI,
            relWorldX,
            fromTopY,
            globalX,
            globalY,
            filtCVal, hasColorBuf,
            filtSVal, hasSizeBuf,
            filtXVal, hasXBuf,
            filtYVal, hasYBuf
        );
        let isSelected = userSelected && eval_ego_slot_mask_selected(localI);
        if (passKind == 1u) {
            if (isSelected) {
                return;
            }
            if (!userSelected && filterU.styleParams.y <= 0.001) {
                return;
            }
        } else {
            if (!isSelected) {
                return;
            }
        }
    } else if (passKind == 1u) {
        return;
    }

    // Smooth 2-second WGSL axis transition (D9)
    if (isTransitioning) {
        let prevIsXSpatial = (u.extraFlags & 131072u) != 0u;
        let prevIsYSpatial = (u.extraFlags & 262144u) != 0u;
        let prevXIsY16 = (u.extraFlags & 524288u) != 0u;
        let prevYIsX16 = (u.extraFlags & 1048576u) != 0u;

        var prevRelX = 0.0;
        var prevFromTopY = 0.0;
        if (
            !project_axis_val(prevIsXSpatial, select(subX, subY, prevXIsY16), hasPrevXBuf, prevXBuf[select(0u, i, hasPrevXBuf)], u.prevXDomMin, u.prevXDomMax, u.prevRtcBaseX, u.prevRtcStepX, prevIsXLiteral, &prevRelX) ||
            !project_axis_val(prevIsYSpatial, select(subY, subX, prevYIsX16), hasPrevYBuf, prevYBuf[select(0u, i, hasPrevYBuf)], u.prevYDomMin, u.prevYDomMax, u.prevRtcBaseY, u.prevRtcStepY, prevIsYLiteral, &prevFromTopY)
        ) {
            return;
        }

        relWorldX = mix(prevRelX, relWorldX, u.transitionT);
        fromTopY = mix(prevFromTopY, fromTopY, u.transitionT);
    }

    let ndcX = relWorldX * u.invCamSpanX;
    let ndcY = fromTopY * u.invCamSpanY;
    let isLinearFlux0 = (u.mode == 0u) && ((u.extraFlags & 32u) != 0u);
    let fx = ndcX * f32(u.screenWidth);
    let fy = ndcY * f32(u.screenHeight);
    if (isLinearFlux0) {
        if (fx <= -12.0 || fx >= f32(u.screenWidth) + 12.0 || fy <= -12.0 || fy >= f32(u.screenHeight) + 12.0) {
            return;
        }
    } else {
        let inScreen = (ndcX >= 0.0 && ndcX < 1.0 && ndcY >= 0.0 && ndcY < 1.0);
        if (!inScreen) {
            return;
        }
    }
    let cpx = clamp(i32(fx), 0, i32(u.screenWidth) - 1);
    let cpy = clamp(i32(fy), 0, i32(u.screenHeight) - 1);

    // =========================================================================
    // MODE 2: Per-Pixel Statistical Mean Field (Unclamped 12-bit Archive Range)
    // =========================================================================
    if (u.mode == 2u) {
        let colorSrc2 = (u.flags >> 14u) & 3u;
        var val = 0.0;
        if (colorSrc2 == 1u) {
            val = globalX;
        } else if (colorSrc2 == 2u) {
            val = globalY;
        } else {
            if (!hasColorBuf) {
                return;
            }
            let rawC = colorBuf[i];
            if (!(rawC == rawC)) {
                return;
            }
            val = rawC;
        }

        // u.overviewContrastT / u.deepHighlightT carry [mode2EncMin, mode2EncSpan] when u.mode != 0u
        let tEnc = clamp((val - u.overviewContrastT) / max(1e-30, u.deepHighlightT), 0.0, 1.0);

        splat_mean_pixel(cpx, cpy, tEnc, 3u * MODE2_W_UNIT);
        if (u.kernelRadius >= 0.5) {
            splat_mean_pixel(cpx - 1, cpy, tEnc, MODE2_W_UNIT);
            splat_mean_pixel(cpx + 1, cpy, tEnc, MODE2_W_UNIT);
            splat_mean_pixel(cpx, cpy - 1, tEnc, MODE2_W_UNIT);
            splat_mean_pixel(cpx, cpy + 1, tEnc, MODE2_W_UNIT);
        }
        if (u.kernelRadius >= 1.5) {
            splat_mean_pixel(cpx - 1, cpy - 1, tEnc, MODE2_W_UNIT);
            splat_mean_pixel(cpx + 1, cpy - 1, tEnc, MODE2_W_UNIT);
            splat_mean_pixel(cpx - 1, cpy + 1, tEnc, MODE2_W_UNIT);
            splat_mean_pixel(cpx + 1, cpy + 1, tEnc, MODE2_W_UNIT);
        }
        if (u.kernelRadius >= 2.5) {
            splat_mean_pixel(cpx - 2, cpy, tEnc, MODE2_W_UNIT);
            splat_mean_pixel(cpx + 2, cpy, tEnc, MODE2_W_UNIT);
            splat_mean_pixel(cpx, cpy - 2, tEnc, MODE2_W_UNIT);
            splat_mean_pixel(cpx, cpy + 2, tEnc, MODE2_W_UNIT);
        }
        return;
    }

    // =========================================================================
    // MODES 0 & 1: Additive Optical (0) & Log-Density Points (1)
    // =========================================================================
    var colorVal = 0.0;
    if (hasColorBuf) {
        colorVal = colorBuf[i];
    }
    let colorSrc = (u.flags >> 14u) & 3u;
    let isCatMode = (u.mode == 1u) && ((u.flags & 4u) != 0u);
    let useNeutralColor = (u.extraFlags & 256u) != 0u;
    if (u.mode == 1u && !isCatMode && !useNeutralColor && colorSrc == 0u && hasColorBuf && !(colorVal == colorVal)) {
        return;
    }

    if (!(rawSize == rawSize)) {
        rawSize = 0.0;
    }

    let clampedZoomT = clamp(u.zoomT, 0.0, 1.0);
    let targetPixels = mix(1.0, 2.0, clampedZoomT);
    let opacityRamp = sqrt(clampedZoomT);
    let age = u.globalTime - u.spawnTime;
    let fadeAlpha = smoothstep(0.0, 0.3, age);
    let zoomGrowth = pow(2.0, u.logZoom * u.zoomBalance);
    let deepZoom = smoothstep(5.20, 5.58, u.logZoom);
    let deepReveal = smoothstep(5.20, 8.60, u.logZoom);
    let extraZoomGrowth =
        pow(2.0, max(0.0, u.logZoom - 6.0) * u.zoomBalance) *
        pow(2.0, min(u.logZoom, 6.0) * (u.zoomBalance - 0.22));

    if (isLinearFlux0) {
        if (fadeAlpha <= 0.001) {
            return;
        }
        let pow10 = palette.optFluxParams0.x;
        let deltaCap = rawSize - palette.optFluxParams0.y;
        let log10F = clamp(pow10 * deltaCap, -20.0, 20.0);
        var fDisp = exp2(log10F * 3.32192809);
        if (pow10 == 0.0) {
            fDisp = rawSize * palette.optFeatherAndDeep.w + palette.optFluxParams0.y;
            if (fDisp <= 0.0) {
                return;
            }
        }
        let ex = palette.optFluxParams0.z;
        if (fDisp > 1.0 && ex != 1.0) {
            fDisp = pow(fDisp, ex);
        }
        let brightExcess = select(
            select(max(0.0, deltaCap), max(0.0, -deltaCap), pow10 < 0.0),
            0.0,
            pow10 == 0.0
        );
        let s0 = max(0.2, palette.optFluxParams1.x);
        let rawSig = min(
            s0 + palette.optFluxParams1.y + palette.optFluxParams1.z * brightExcess,
            palette.optFluxParams1.w
        );
        let sig = clamp(rawSig * u.pointSizeScale, 0.2, 12.0);
        let ampFactor = fDisp * ((rawSig / s0) * (rawSig / s0));
        let opMul = select(1.0, clamp(u.resolvedPointOpacity, 0.01, 1.0), u.resolvedPointOpacity >= 0.0) * fadeAlpha;
        let useLinPal = (u.extraFlags & 64u) != 0u;
        let isCatFlux = (u.flags & 4u) != 0u;
        var payloadRgba: vec4<f32>;
        if (useLinPal && useNeutralColor) {
            payloadRgba = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        } else if (useLinPal && !isCatFlux) {
            let hasColorField = (u.extraFlags & 128u) != 0u;
            var valNum = colorVal;
            if (colorSrc == 1u) {
                valNum = globalX;
            } else if (colorSrc == 2u) {
                valNum = globalY;
            }
            let hasValidNumColor = !hasColorField || (colorSrc != 0u) || (hasColorBuf && (valNum == valNum));
            if (hasValidNumColor) {
                let tNorm = eval_numeric_t(colorVal, globalX, globalY);
                payloadRgba = vec4<f32>(tNorm, 1.0, 0.0, 1.0);
            } else {
                payloadRgba = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            }
        } else {
            var cValFlux = colorVal;
            if (!(cValFlux == cValFlux) && !isCatFlux) {
                cValFlux = 0.5 * (u.colorMin + u.colorMax);
            }
            var fluxCol = eval_color(cValFlux, globalX, globalY);
            if (useLinPal) {
                let fc = max(fluxCol, vec3<f32>(0.0));
                fluxCol = select(
                    pow((fc + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)),
                    fc / 12.92,
                    fc <= vec3<f32>(0.04045)
                );
            }
            payloadRgba = vec4<f32>(fluxCol, select(0.0, 1.0, useLinPal));
        }
        splat_linear_flux_point(
            fx,
            fy,
            sig,
            payloadRgba * (ampFactor * opMul * palette.optFluxParams0.w)
        );
        return;
    }

    var diameterPx = 1.0;
    var dynamicOpacity = 0.1;

    if (u.mode == 0u) {
        let opticalPxScale = max(
            u.dpr,
            clamp(min(f32(u.screenWidth), f32(u.screenHeight)) / 720.0, 1.0, 8.0)
        );
        let hasZoomReveal = (u.extraFlags & 4u) != 0u;
        let overviewT = u.overviewContrastT;
        let sc = palette.optSizeContrast;
        let ovSizeCurve = clamp(
            sc.z + (sc.w - sc.z) * smoothstep(sc.x, sc.y, normIntensity),
            min(sc.z, sc.w),
            max(sc.z, sc.w)
        );
        let computedSize = max(
            0.05,
            2.1 * max(normIntensity, 0.0) * mix(1.0, ovSizeCurve, overviewT)
        );
        let instanceSize = mix(1.2, 3.0, clampedZoomT) * computedSize;
        diameterPx = u.pointSizeScale * targetPixels * instanceSize * extraZoomGrowth * opticalPxScale;

        let baseOpacity = mix(0.03, 0.055, opacityRamp);
        let oc = palette.optOpacityContrast;
        let ovFadeT = smoothstep(oc.x, oc.y, normIntensity);
        let ovMagOp = mix(oc.z, oc.w, ovFadeT * ovFadeT);
        let fd = palette.optFeatherAndDeep;
        let cutoffFade = select(
            1.0,
            clamp((normIntensity - u.bCutoff) * fd.x, 0.0, 1.0),
            hasZoomReveal
        );
        let revealFade = cutoffFade * mix(1.0, ovMagOp, overviewT);
        let autoBaseOp = clamp(baseOpacity * revealFade, 1.0 / 255.0, 1.0);
        let manualBaseOp = clamp(u.resolvedPointOpacity * revealFade, 1.0 / 255.0, 1.0);
        let deepBrightBoost = 1.0 + u.deepHighlightT * max(0.0, normIntensity - fd.y) * fd.z;
        dynamicOpacity = clamp(
            select(autoBaseOp, manualBaseOp, u.resolvedPointOpacity >= 0.0) * deepBrightBoost,
            1.0 / 255.0,
            1.0
        );
    } else {
        let rawSSpan = u.sizeMax - u.sizeMin;
        let sSpan = select(rawSSpan, 1e-6, abs(rawSSpan) < 1e-6);
        let sT = clamp((rawSize - u.sizeMin) / sSpan, 0.0, 1.0);
        let mappedSize = mix(u.sizeRangeMin, u.sizeRangeMax, sT);
        diameterPx = u.pointSizeScale * zoomGrowth * mappedSize * u.dpr;
    }

    let baseColor = select(
        eval_color(colorVal, globalX, globalY),
        vec3<f32>(0.0),
        u.mode == 1u && !isCatMode
    );
    let threshold = 1.0 / 255.0;
    let exposure = u.resolvedExposure;

    // MODE 1 (Both Categorical AND Generic Numeric Points — D10 Resolve-Pass Log-Density & Priority 2 Crisp SDF Discs):
    if (u.mode == 1u) {
        if (fadeAlpha <= 0.02) {
            return;
        }
        let isDiscShape = (u.extraFlags & 8u) != 0u;
        let numT = select(eval_numeric_t(colorVal, globalX, globalY), 0.0, isCatMode);
        let subPivot1 = 1.35 * u.dpr;
        if (diameterPx <= subPivot1) {
            let subW = clamp((diameterPx / subPivot1) * (diameterPx / subPivot1), 0.25, 1.0) * fadeAlpha;
            let w = clamp(u32(round(subW * 4.0)), 1u, 4u);
            splat_log_density_pixel(cpx, cpy, baseColor, numT, w, isCatMode, isDiscShape);
            return;
        }
        let effDiamC = min(diameterPx, u.maxPointDiameterPx);
        if (isDiscShape) {
            let radPx = max(0.55, 0.5 * effDiamC);
            let rPad = radPx + 0.5;
            let minPxC = i32(floor(fx - rPad));
            let maxPxC = i32(floor(fx + rPad));
            let minPyC = i32(floor(fy - rPad));
            let maxPyC = i32(floor(fy + rPad));
            let invRadPx = 1.0 / max(1.0, radPx);
            for (var pyC = minPyC; pyC <= maxPyC; pyC = pyC + 1) {
                let dyC = (f32(pyC) + 0.5) - fy;
                for (var pxC = minPxC; pxC <= maxPxC; pxC = pxC + 1) {
                    let dxC = (f32(pxC) + 0.5) - fx;
                    let distPx = sqrt(dxC * dxC + dyC * dyC);
                    if (distPx < rPad) {
                        let sdfCov = clamp(rPad - distPx, 0.0, 1.0);
                        var rawW = sdfCov * 4.0;
                        if (sdfCov >= 0.999) {
                            rawW = 4.0 + 4.0 * (1.0 - clamp(distPx * invRadPx, 0.0, 1.0));
                        }
                        let wC = u32(round(rawW * fadeAlpha));
                        if (wC > 0u) {
                            splat_log_density_pixel(pxC, pyC, baseColor, numT, wC, isCatMode, true);
                        }
                    }
                }
            }
            return;
        }
        let rC = 0.5 * effDiamC;
        let minPxC = i32(floor(fx - rC));
        let maxPxC = i32(floor(fx + rC));
        let minPyC = i32(floor(fy - rC));
        let maxPyC = i32(floor(fy + rC));
        let invDiamC = 1.0 / effDiamC;
        for (var pyC = minPyC; pyC <= maxPyC; pyC = pyC + 1) {
            let dyC = (f32(pyC) + 0.5) - fy;
            for (var pxC = minPxC; pxC <= maxPxC; pxC = pxC + 1) {
                let dxC = (f32(pxC) + 0.5) - fx;
                let distC = sqrt(dxC * dxC + dyC * dyC) * invDiamC;
                if (distC <= 0.5) {
                    let edgeW = (1.0 - smoothstep(0.0, 0.5, distC)) * fadeAlpha;
                    let wC = u32(round(edgeW * 4.0));
                    if (wC > 0u) {
                        splat_log_density_pixel(pxC, pyC, baseColor, numT, wC, isCatMode, false);
                    }
                }
            }
        }
        return;
    }

    // MODE 0: Additive Optical RGB Splatting (16-bit R16/G16/B16 commutative accumulation)
    let subPivot0 = 1.35;
    if (diameterPx <= subPivot0) {
        let rawSubW = clamp((diameterPx / subPivot0) * (diameterPx / subPivot0), 0.02, 1.0);
        let deepSubFloor = mix(0.056, 0.036, smoothstep(6.00, 8.50, u.logZoom));
        let subPixelWeight = mix(rawSubW, max(rawSubW, deepSubFloor), deepZoom);
        let finalAlpha = dynamicOpacity * subPixelWeight;
        let rand255 = pcg_hash(i + 54321u) * 255.0;
        if (finalAlpha >= threshold || rand255 <= finalAlpha * 255.0) {
            let safeSubAlpha = select(max(finalAlpha, threshold), finalAlpha, deepZoom > 0.0);
            splat_optical_pixel(cpx, cpy, baseColor, safeSubAlpha * fadeAlpha, exposure);
        }
        return;
    }

    let effDiam = min(diameterPx, u.maxPointDiameterPx);
    let r = 0.5 * effDiam;
    let minPx = i32(floor(fx - r));
    let maxPx = i32(floor(fx + r));
    let minPy = i32(floor(fy - r));
    let maxPy = i32(floor(fy + r));
    let invDiam = 1.0 / effDiam;
    let rand255 = pcg_hash(i + 54321u) * 255.0;

    for (var py = minPy; py <= maxPy; py = py + 1) {
        let dy = (f32(py) + 0.5) - fy;
        for (var px = minPx; px <= maxPx; px = px + 1) {
            let dx = (f32(px) + 0.5) - fx;
            let distToCenter = sqrt(dx * dx + dy * dy) * invDiam;
            if (distToCenter <= 0.5) {
                let alphaEdge = 1.0 - smoothstep(0.0, 0.5, distToCenter);
                let finalAlpha = alphaEdge * dynamicOpacity;
                if (deepZoom > 0.0 || finalAlpha >= threshold || rand255 <= finalAlpha * 255.0) {
                    let safeAlpha = max(finalAlpha, threshold) * fadeAlpha;
                    splat_optical_pixel(px, py, baseColor, safeAlpha, exposure);
                }
            }
        }
    }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    splat_point_impl(gid, 0u);
}

@compute @workgroup_size(256)
fn main_unselected(@builtin(global_invocation_id) gid: vec3<u32>) {
    splat_point_impl(gid, 1u);
}

@compute @workgroup_size(256)
fn main_selected(@builtin(global_invocation_id) gid: vec3<u32>) {
    splat_point_impl(gid, 2u);
}
`;

        const resolveShaderCode = /* wgsl */ `
${sharedUniformStructWGSL}
${sharedPaletteStructWGSL}

struct ResolveFilterUniforms {
    header: vec4<u32>,
    rectRelBounds: vec4<f32>,
    lassoRelAabb: vec4<f32>,
    styleParams: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SlotUniforms;
@group(0) @binding(1) var<storage, read> accumBuf: array<u32>;
@group(0) @binding(2) var<uniform> filterStyle: ResolveFilterUniforms;
@group(0) @binding(3) var<uniform> palette: PaletteUniforms;
@group(0) @binding(4) var<storage, read> autoExpOut: array<f32>;

${sharedColormapWGSL}

fn linear_to_srgb_res(c: vec3<f32>) -> vec3<f32> {
    let p = max(c, vec3<f32>(0.0));
    return clamp(select(1.055 * pow(p, vec3<f32>(1.0 / 2.4)) - 0.055, p * 12.92, p <= vec3<f32>(0.0031308)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn eval_arcsinh_stretch(L: f32) -> f32 {
    if (L <= 0.0) {
        return 0.0;
    }
    let lo = autoExpOut[0];
    let k = max(1e-9, autoExpOut[1]);
    let invAsinh = max(1e-9, autoExpOut[3]);
    let expGain = max(0.02, palette.optStretch1.y);
    let x = max(L - lo, 0.0) * expGain * k;
    return log(x + sqrt(x * x + 1.0)) * invAsinh;
}

fn resolve_lupton_linear_rgb(idx: u32) -> vec3<f32> {
    let base4 = idx * 4u;
    let rU = accumBuf[base4];
    let gU = accumBuf[base4 + 1u];
    let bU = accumBuf[base4 + 2u];
    if ((rU | gU | bU) == 0u) {
        return vec3<f32>(0.0);
    }
    let invScale = palette.optStretch1.x;
    let tRgb = vec3<f32>(f32(rU), f32(gU), f32(bU)) * invScale;
    let wv = vec3<f32>(0.30, 0.59, 0.11);
    let L = dot(tRgb, wv);
    let T = eval_arcsinh_stretch(L);
    if (T <= 0.0) {
        return vec3<f32>(0.0);
    }
    let gamma = palette.optStretch0.x;
    let sat = palette.optStretch0.y;
    let topScale = palette.optStretch0.z;
    let knee = clamp(palette.optStretch0.w, 0.5, 0.98);
    var ch = pow(max(tRgb, vec3<f32>(0.0)) / max(L, 1e-15), vec3<f32>(sat));
    ch = ch / max(dot(ch, wv), 1e-9);
    var rgb = topScale * pow(T, gamma) * ch;
    let mx = max(rgb.r, max(rgb.g, rgb.b));
    if (mx > knee) {
        let sh = max(1.0 - knee, 1e-4);
        rgb = (rgb / max(mx, 1e-9)) * (1.0 - sh * exp(-(mx - knee) / sh));
    }
    return max(rgb, vec3<f32>(0.0));
}

struct VSOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
    var out: VSOut;
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

fn mute_rgb(c: vec3<f32>) -> vec3<f32> {
    return mix(vec3<f32>(dot(c, vec3<f32>(0.299, 0.587, 0.114))), c, 0.35);
}

fn blend_cov_pass(bg: vec3<f32>, col: vec3<f32>, cov: f32, passKind: u32) -> vec4<f32> {
    return select(vec4<f32>(mix(bg, col, cov), 1.0), vec4<f32>(col * cov, cov), passKind == 2u);
}

fn eval_mode1_lit_and_cov(w0: u32, w1: u32, isLightBg: bool, isDiscShape: bool, mute: bool, opMul: f32) -> vec4<f32> {
    let isCat = (u.flags & 4u) != 0u;
    var meanRgb = vec3<f32>(0.0);
    var count = 0.0;
    if (isCat) {
        let wRgbSum = w0 >> 16u;
        if (wRgbSum == 0u) {
            return vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
        meanRgb = clamp(
            vec3<f32>(f32(w0 & 0xFFFFu), f32(w1 & 0xFFFFu), f32(w1 >> 16u)) / max(1.0, f32(wRgbSum) * 12.0),
            vec3<f32>(0.0),
            vec3<f32>(1.0)
        );
        count = f32(wRgbSum) * select(0.5, 0.25, isDiscShape);
    } else {
        if (w0 == 0u) {
            return vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
        let valW = min(w0, 1048576u);
        let meanT = clamp(f32(w1) / max(1.0, f32(valW) * 1023.0), 0.0, 1.0);
        meanRgb = eval_ramp(meanT, (u.flags >> 8u) & 15u);
        count = f32(w0) * 0.25;
    }
    if ((u.extraFlags & 256u) != 0u) {
        meanRgb = eval_neutral_rgb(isLightBg);
    }
    if (mute) {
        meanRgb = mute_rgb(meanRgb);
    }
    let expScale = max(0.05, u.resolvedExposure);
    if (isDiscShape) {
        let rawDiscAlpha = clamp(count, 0.0, 1.0) * select(1.0, clamp(u.resolvedPointOpacity, 0.02, 1.0), u.resolvedPointOpacity >= 0.0);
        let discAlpha = select(rawDiscAlpha, rawDiscAlpha * opMul, mute);
        let discGain = select(1.0, 0.92, isLightBg) * expScale;
        return vec4<f32>(clamp(meanRgb * discGain, vec3<f32>(0.0), vec3<f32>(1.0)), discAlpha);
    }
    let refCount = max(1.05, u.mode1RefCount);
    let logT = clamp(log2(1.0 + count) / log2(1.0 + refCount), 0.0, 1.0);
    let opScale = select(1.0, clamp(u.resolvedPointOpacity * 2.5, 0.05, 2.5), u.resolvedPointOpacity >= 0.0);
    if (isLightBg) {
        let rawCovL = clamp(count * 1.15 * opScale, 0.0, 1.0) * mix(0.45, 0.96, logT);
        return vec4<f32>(clamp(meanRgb * mix(0.95, 0.72, logT) * expScale, vec3<f32>(0.0), vec3<f32>(1.0)), select(rawCovL, rawCovL * opMul, mute));
    }
    let rawCov = clamp(count * 1.25 * opScale, 0.0, 1.0);
    return vec4<f32>(clamp(meanRgb * mix(0.44, 1.06, logT) * expScale, vec3<f32>(0.0), vec3<f32>(1.0)), select(rawCov, rawCov * opMul, mute));
}

fn resolve_pixel_impl(fragCoord: vec4<f32>, passKind: u32) -> vec4<f32> {
    let px = min(u32(fragCoord.x), u.screenWidth - 1u);
    let py = min(u32(fragCoord.y), u.screenHeight - 1u);
    let idx = py * u.screenWidth + px;
    let isLightBg = (u.extraFlags & 1u) != 0u;
    let isDiscShape = (u.extraFlags & 8u) != 0u;
    let isLinearFlux0 = (u.mode == 0u) && ((u.extraFlags & 32u) != 0u);
    let useNeutralColor = (u.extraFlags & 256u) != 0u;
    let bg = palette.bgColor.rgb;
    let dimOp = clamp(filterStyle.styleParams.x, 0.0, 1.0);
    let emptyCol = select(vec4<f32>(bg, 1.0), vec4<f32>(0.0), passKind == 2u);
    if (idx >= u.maxAccumPixels || (passKind == 1u && dimOp <= 0.0)) {
        return emptyCol;
    }

    if (isLinearFlux0) {
        let base4 = idx * 4u;
        let wU = accumBuf[base4 + 3u];
        if ((u.extraFlags & 64u) != 0u) {
            if (wU == 0u) {
                return emptyCol;
            }
            let L = 0.35 * f32(wU) * palette.optStretch1.x;
            let T = eval_arcsinh_stretch(L);
            if (T <= 0.0) {
                return emptyCol;
            }
            let rU = accumBuf[base4];
            let gU = accumBuf[base4 + 1u];
            let bU = accumBuf[base4 + 2u];
            let isCat = (u.flags & 4u) != 0u;
            var col: vec3<f32>;
            if (useNeutralColor) {
                col = eval_neutral_rgb(isLightBg);
            } else if (isCat) {
                let meanLin = clamp(
                    vec3<f32>(f32(rU), f32(gU), f32(bU)) / f32(wU),
                    vec3<f32>(0.0),
                    vec3<f32>(1.0)
                );
                col = linear_to_srgb_res(meanLin);
            } else if (gU > 0u) {
                let meanT = clamp(f32(rU) / f32(gU), 0.0, 1.0);
                col = eval_ramp(meanT, (u.flags >> 8u) & 15u);
            } else {
                col = vec3<f32>(0.42, 0.42, 0.46);
            }
            let sat = palette.optStretch0.y;
            if (abs(sat - 1.0) > 1e-3) {
                let colLuma = dot(col, vec3<f32>(0.299, 0.587, 0.114));
                col = clamp(mix(vec3<f32>(colLuma), col, sat), vec3<f32>(0.0), vec3<f32>(1.0));
            }
            let gExp = clamp((palette.optStretch0.x / 2.1) * 0.55, 0.25, 2.5);
            let cScale = palette.optStretch0.z / 0.68;
            let c = clamp(cScale * pow(T, gExp), 0.0, 1.0);
            if (passKind == 1u) {
                return vec4<f32>(mix(bg, mute_rgb(col), c * dimOp), 1.0);
            }
            return blend_cov_pass(bg, col, c, passKind);
        }
        let linRgb = resolve_lupton_linear_rgb(idx);
        let bgLin = vec3<f32>(palette.optStretch1.z, palette.optStretch1.w, palette.bgColor.w);
        let srgbWithBg = linear_to_srgb_res(clamp(linRgb + bgLin, vec3<f32>(0.0), vec3<f32>(1.0)));
        if (passKind == 0u && !isLightBg) {
            return vec4<f32>(srgbWithBg, 1.0);
        }
        if (max(linRgb.r, max(linRgb.g, linRgb.b)) <= 0.0) {
            return emptyCol;
        }
        if (isLightBg) {
            let srgbFg = linear_to_srgb_res(clamp(linRgb, vec3<f32>(0.0), vec3<f32>(1.0)));
            let lum0 = clamp(max(srgbFg.r, max(srgbFg.g, srgbFg.b)), 0.0, 1.0);
            if (lum0 <= 0.0) {
                return emptyCol;
            }
            let hueCol = select(
                clamp(srgbFg / lum0, vec3<f32>(0.0), vec3<f32>(1.0)),
                eval_neutral_rgb(true),
                useNeutralColor
            );
            let cov = pow(lum0, 0.68);
            if (passKind == 1u) {
                return vec4<f32>(mix(bg, mute_rgb(hueCol), cov * dimOp), 1.0);
            }
            return blend_cov_pass(bg, hueCol, cov, passKind);
        }
        let srgbDelta = max(srgbWithBg - bg, vec3<f32>(0.0));
        if (passKind == 1u) {
            return vec4<f32>(clamp(bg + mute_rgb(srgbDelta) * dimOp, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
        }
        return vec4<f32>(srgbDelta, 0.0);
    }

    let base2 = idx * 2u;
    let w0 = accumBuf[base2];
    let w1 = accumBuf[base2 + 1u];
    if (w0 == 0u && w1 == 0u) {
        return emptyCol;
    }

    if (u.mode == 1u) {
        let m1 = eval_mode1_lit_and_cov(w0, w1, isLightBg, isDiscShape, passKind == 1u, select(1.0, dimOp, passKind == 1u));
        if (m1.w < 0.0) {
            return emptyCol;
        }
        return blend_cov_pass(bg, m1.rgb, m1.w, passKind);
    }

    if (u.mode == 2u && passKind != 1u) {
        if (w1 == 0u) {
            return emptyCol;
        }
        let meanEnc = f32(w0) / (f32(w1) * 4095.0);
        let meanVal = u.overviewContrastT + meanEnc * u.deepHighlightT;
        let rawCSpan = u.colorMax - u.colorMin;
        let cSpan = select(rawCSpan, 1e-30, abs(rawCSpan) < 1e-30);
        var meanT = clamp((meanVal - u.colorMin) / cSpan, 0.0, 1.0);
        if ((u.extraFlags & 2u) != 0u) {
            meanT = 1.0 - meanT;
        }
        let col = select(
            eval_ramp(meanT, (u.flags >> 8u) & 15u),
            eval_neutral_rgb(isLightBg),
            useNeutralColor
        );
        let coverage = smoothstep(0.0, 2.5, f32(w1) * 0.125);
        return blend_cov_pass(bg, col, coverage, passKind);
    }

    let rgb = vec3<f32>(f32(min(w0 & 0xFFFFu, 1024u)), f32(min(w0 >> 16u, 1024u)), f32(min(w1 & 0xFFFFu, 1024u))) / 1024.0;
    let clampedRgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let lum = clamp(max(rgb.r, max(rgb.g, rgb.b)), 0.0, 1.0);
    if (passKind == 2u) {
        return select(vec4<f32>(clampedRgb, 0.0), vec4<f32>(clampedRgb * lum, lum), isLightBg);
    }
    if (passKind == 1u) {
        let mutedOpt = mute_rgb(rgb);
        if (isLightBg) {
            return vec4<f32>(mix(bg, clamp(mutedOpt, vec3<f32>(0.0), vec3<f32>(1.0)), lum * dimOp), 1.0);
        }
        return vec4<f32>(clamp(bg + mutedOpt * dimOp, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    if (isLightBg) {
        return vec4<f32>(mix(bg, clampedRgb, lum), 1.0);
    }
    return vec4<f32>(clamp(bg + rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@fragment
fn fs_main(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
    return resolve_pixel_impl(fragCoord, 0u);
}

@fragment
fn fs_dim_bg(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
    return resolve_pixel_impl(fragCoord, 1u);
}

@fragment
fn fs_fg_overlay(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
    return resolve_pixel_impl(fragCoord, 2u);
}
`;
        return { computeShaderCode, resolveShaderCode };
}

export function buildAreaSplatShaderWGSL(): string {
        const areaShaderCode = /* wgsl */ `
${SHARED_SLOT_UNIFORM_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> u: SlotUniforms;
@group(0) @binding(1) var<storage, read> areaDispatch: array<u32>;
@group(0) @binding(2) var<storage, read> areaCells: array<f32>;
@group(0) @binding(3) var<storage, read_write> accumBuf: array<atomic<u32>>;
${buildGlobalFilterUniformsAndLassoWGSL(4)}

${SHARED_SPLATTING_MEAN_WGSL}
${SHARED_SPLATTING_LINEAR_FLUX_WGSL}

fn area_impl(wid: vec3<u32>, lid: vec3<u32>, passKind: u32) {
    let rIdx = wid.z;
    if (rIdx >= areaDispatch[0]) {
        return;
    }
    let C = areaDispatch[1];
    let swapped = areaDispatch[2] != 0u;
    let rBase = 4u + rIdx * 12u;
    let px = areaDispatch[rBase] + wid.x * 16u + lid.x;
    let py = areaDispatch[rBase + 2u] + wid.y * 16u + lid.y;
    if (px >= areaDispatch[rBase + 1u] || py >= areaDispatch[rBase + 3u]) {
        return;
    }

    let camSpanX = max(1e-12, u.camRight - u.camLeft);
    let camSpanY = max(1e-12, u.camTop - u.camBottom);
    let relWorldX = ((f32(px) + 0.5) / f32(u.screenWidth)) * camSpanX;
    let fromTopY = ((f32(py) + 0.5) / f32(u.screenHeight)) * camSpanY;

    let axisX = (relWorldX - bitcast<f32>(areaDispatch[rBase + 5u])) * bitcast<f32>(areaDispatch[rBase + 6u]);
    let axisY = (fromTopY - bitcast<f32>(areaDispatch[rBase + 7u])) * bitcast<f32>(areaDispatch[rBase + 8u]);
    let subX = select(axisX, axisY, swapped);
    let subY = select(axisY, axisX, swapped);

    // Intra-tile / intra-subquadrant [minCell + 0.5, maxCell - 0.5] clamped bilinear interpolation
    // over (remCount, remShiftedSum) so empty cells (remCount == 0) never bias neighbors toward zero.
    let cF = f32(C);
    let bx = areaDispatch[rBase + 10u];
    let by = areaDispatch[rBase + 11u];
    let minCx = f32(bx & 0xFFFFu) + 0.5;
    let maxCx = select(cF, f32(bx >> 16u), (bx >> 16u) > (bx & 0xFFFFu)) - 0.5;
    let minCy = f32(by & 0xFFFFu) + 0.5;
    let maxCy = select(cF, f32(by >> 16u), (by >> 16u) > (by & 0xFFFFu)) - 0.5;
    let gx = clamp(subX * cF, minCx, maxCx) - 0.5;
    let gy = clamp(subY * cF, minCy, maxCy) - 0.5;
    let x0 = min(u32(floor(gx)), C - 1u);
    let y0 = min(u32(floor(gy)), C - 1u);
    let x1 = min(x0 + 1u, C - 1u);
    let y1 = min(y0 + 1u, C - 1u);
    let tx = gx - f32(x0);
    let ty = gy - f32(y0);

    let cellBase = areaDispatch[rBase + 4u];
    let i00 = cellBase + y0 * C + x0;
    let i10 = cellBase + y0 * C + x1;
    let i01 = cellBase + y1 * C + x0;
    let i11 = cellBase + y1 * C + x1;

    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;

    if (areaDispatch[3] == 1u && areaCells[i00 * 4u + 3u] < 0.0) {
        // Multiplicative sampleGain: accumBuf already contains only the current pass's
        // point-filtered splats (including slot bitmasks / ego focus in passKind 1), so scale
        // all 4 non-zero channels without clipping at pixel-center inGeo.
        let idx = py * u.screenWidth + px;
        if (idx < u.maxAccumPixels) {
            let gain = w00 * areaCells[i00 * 4u] + w10 * areaCells[i10 * 4u] + w01 * areaCells[i01 * 4u] + w11 * areaCells[i11 * 4u];
            let w4 = idx * 4u;
            let c0 = atomicLoad(&accumBuf[w4]);
            let c1 = atomicLoad(&accumBuf[w4 + 1u]);
            let c2 = atomicLoad(&accumBuf[w4 + 2u]);
            let c3 = atomicLoad(&accumBuf[w4 + 3u]);
            let maxCur = max(max(c0, c1), max(c2, c3));
            if (maxCur > 0u) {
                let effGain = min(max(0.0, gain), 3758096384.0 / f32(maxCur));
                if (c0 > 0u) {
                    atomicStore(&accumBuf[w4], u32(min(round(f32(c0) * effGain), 3758096384.0)));
                }
                if (c1 > 0u) {
                    atomicStore(&accumBuf[w4 + 1u], u32(min(round(f32(c1) * effGain), 3758096384.0)));
                }
                if (c2 > 0u) {
                    atomicStore(&accumBuf[w4 + 2u], u32(min(round(f32(c2) * effGain), 3758096384.0)));
                }
                if (c3 > 0u) {
                    atomicStore(&accumBuf[w4 + 3u], u32(min(round(f32(c3) * effGain), 3758096384.0)));
                }
            }
        }
        return;
    }

    let activeFilterFlags = filterU.header.x;
    if ((activeFilterFlags & 1u) == 0u && passKind == 1u) {
        return;
    }

    if ((activeFilterFlags & 1u) != 0u) {
        var inGeo = true;
        if ((activeFilterFlags & 4u) != 0u) {
            inGeo = relWorldX >= filterU.rectRelBounds.x && relWorldX <= filterU.rectRelBounds.y &&
                    fromTopY >= filterU.rectRelBounds.z && fromTopY <= filterU.rectRelBounds.w;
        }
        if (inGeo && (activeFilterFlags & 8u) != 0u) {
            if (relWorldX < filterU.lassoRelAabb.x || relWorldX > filterU.lassoRelAabb.y ||
                fromTopY < filterU.lassoRelAabb.z || fromTopY > filterU.lassoRelAabb.w) {
                inGeo = false;
            } else {
                inGeo = eval_lasso_contains(relWorldX, fromTopY, filterU.header.y);
            }
        }
        if (select(!inGeo, inGeo, passKind == 1u)) {
            return;
        }
    }

    if (areaDispatch[3] == 1u) {
        let b00 = i00 * 4u;
        let b10 = i10 * 4u;
        let b01 = i01 * 4u;
        let b11 = i11 * 4u;
        let c0Lin = w00 * areaCells[b00] + w10 * areaCells[b10] + w01 * areaCells[b01] + w11 * areaCells[b11];
        let c1Lin = w00 * areaCells[b00 + 1u] + w10 * areaCells[b10 + 1u] + w01 * areaCells[b01 + 1u] + w11 * areaCells[b11 + 1u];
        let c2Lin = w00 * areaCells[b00 + 2u] + w10 * areaCells[b10 + 2u] + w01 * areaCells[b01 + 2u] + w11 * areaCells[b11 + 2u];
        let wLin = w00 * areaCells[b00 + 3u] + w10 * areaCells[b10 + 3u] + w01 * areaCells[b01 + 3u] + w11 * areaCells[b11 + 3u];
        let scaleOverArea = bitcast<f32>(areaDispatch[rBase + 9u]);
        splat_linear_flux_pixel(
            i32(px),
            i32(py),
            vec4<f32>(c0Lin, c1Lin, c2Lin, select(0.0, wLin, (u.extraFlags & 64u) != 0u)) * scaleOverArea
        );
        return;
    }

    let c00 = vec2<f32>(areaCells[i00 * 2u], areaCells[i00 * 2u + 1u]);
    let c10 = vec2<f32>(areaCells[i10 * 2u], areaCells[i10 * 2u + 1u]);
    let c01 = vec2<f32>(areaCells[i01 * 2u], areaCells[i01 * 2u + 1u]);
    let c11 = vec2<f32>(areaCells[i11 * 2u], areaCells[i11 * 2u + 1u]);

    let bilerpCount = w00 * c00.x + w10 * c10.x + w01 * c01.x + w11 * c11.x;
    if (bilerpCount <= 0.0) {
        return;
    }
    let weight = u32(clamp(bilerpCount * bitcast<f32>(areaDispatch[rBase + 9u]) + 0.5, 0.0, f32(MODE2_MAX_WSUM)));
    if (weight == 0u) {
        return;
    }

    let val = (w00 * c00.y + w10 * c10.y + w01 * c01.y + w11 * c11.y) / bilerpCount;
    let tEnc = clamp((val - u.overviewContrastT) / max(1e-30, u.deepHighlightT), 0.0, 1.0);

    splat_mean_pixel(i32(px), i32(py), tEnc, weight);
}

@compute @workgroup_size(16, 16, 1)
fn area_main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    area_impl(wid, lid, 0u);
}

@compute @workgroup_size(16, 16, 1)
fn area_unselected(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    area_impl(wid, lid, 1u);
}

@compute @workgroup_size(16, 16, 1)
fn area_selected(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    area_impl(wid, lid, 2u);
}
`;
        return areaShaderCode;
}
