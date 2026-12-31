import type { ResolvedMode2AreaData } from '../PMTilesClient.ts';
import { evaluateAreaDensityPlan, matchActiveAreaData } from './areaDensityPlan.ts';
import {
    bgEntry,
    buildGlobalFilterUniformsAndLassoWGSL,
    buildSharedFilterWGSL,
    compBglEntry,
    FilterGpuResources,
    GLOBAL_FILTER_UNIFORM_BYTES,
    hasNonGeoFilterClauses,
    SHARED_PCG_RTC_WGSL,
    SLOT_MASK_ROWS_PER_SLICE,
    SLOT_MASK_SLICE_BYTES,
    type AxisProjectionContext,
} from './FilterGpuResources.ts';
import type { Camera2D, Renderer } from './Renderer.ts';
import {
    computeRtcAxis,
    packSlotDomainRangeUniforms,
    RAMP5_STOPS,
    resolveBackgroundRgb,
    resolveEncodingFlags,
    smoothstep01 as smoothstepCpu,
    TURBO_POLY,
    type AnyColorScaleName,
    type InternalAxisConfig,
    type Rgb3,
    type TileGpuStore,
} from './TileGpuStore.ts';

const SCALE_NAMES = ['viridis', 'plasma', 'magma', 'inferno', 'rdbu', 'coolwarm', 'jet', 'turbo'];

function getScaleId(name: AnyColorScaleName | undefined, customStopCount: number): number {
    if (Array.isArray(name)) return customStopCount >= 2 ? 8 : 0;
    const idx = typeof name === 'string' ? SCALE_NAMES.indexOf(name) : -1;
    return idx >= 0 ? idx : 0;
}

type SplatEntry = 'main' | 'main_unselected' | 'main_selected';

const SLOT_UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment is 256 bytes
const UNIFORM_BINDING_SIZE = 256; // 64 x 4-byte scalars (16-byte aligned, exact 256-byte slot stride)
const PALETTE_UNIFORM_BYTES = 116 * 4; // 64 cat + 16 custom + vec4 meta + 3xvec4 v0.1 tone + vec4 bg + 4xvec4 linear-flux/arcsinh = 464 B
const AUTO_EXP_STATE_BYTES = 3072 * 4; // 12 KiB (solved lo/k/w/invAsinh + params + 2 x 1024-bin log2 histograms)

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

interface CachedSlotBindGroup {
    bindGroup: GPUBindGroup;
    uniformBuf: GPUBuffer;
    xyBuf: GPUBuffer;
    colorBuf: GPUBuffer;
    sizeBuf: GPUBuffer;
    xBuf: GPUBuffer;
    yBuf: GPUBuffer;
    prevXBuf: GPUBuffer;
    prevYBuf: GPUBuffer;
    globalFilterBuf: GPUBuffer;
    maskBuf: GPUBuffer;
    egoMaskBuf: GPUBuffer;
}

/**
 * Native WebGPU Compute Shader Atomic Point Rasterizer (`D9` Compute-Only + `D10` Split-by-Mode).
 *
 * - Unified `2 x u32` (`8 B/px` = `112.5 MiB` at 5K Retina) atomic accumulation buffer across all modes:
 *   - Mode 0 (Additive Optical): `16-bit` fixed-point RGB channels (`word0 = R16 | G16<<16`, `word1 = B16 | tickets16<<16`)
 *     with per-point ACES + sRGB (`D10`).
 *   - Mode 1 (Categorical & Generic Numeric Log-Density): `word0` + `word1` commutative interval-gated
 *     accumulation resolved via `log2(1 + count)` brightness (`D10`).
 *   - Mode 2 (Mean Field): `word0 = valSum_u32`, `word1 = weightSum_u32` (zero carry).
 * - CPU `Float64` Relative-to-Center (`RTC`) deep-zoom projection (`F-07`) preserving full 24-bit sub-pixel
 *   precision past `z = 20`.
 * - Smooth 2-second WGSL axis transitions (`mix(prevRelPos, currRelPos, transitionT)`).
 */
export class ComputeRasterizer {
    private rendererWrapper: Renderer;
    private maxSlots: number;
    private device!: GPUDevice;
    private context!: GPUCanvasContext;
    private canvasFormat!: GPUTextureFormat;

    private splatModule!: GPUShaderModule;
    private splatLayout!: GPUPipelineLayout;
    private splatPipelines = new Map<string, GPUComputePipeline>();
    private computeBindGroupLayout!: GPUBindGroupLayout;
    private resolvePipeline!: GPURenderPipeline;
    private resolveDimBgPipeline!: GPURenderPipeline;
    private resolveFgOverlayPipeline!: GPURenderPipeline;
    private resolveBindGroupLayout!: GPUBindGroupLayout;

    private filterResources: FilterGpuResources | null = null;
    private ownsFilterResources = false;
    private allocatedUniformSlots: number;

    private uniformBuffer: GPUBuffer | null = null;
    private uniformArrayBuffer: ArrayBuffer;
    private uniformF32: Float32Array;
    private uniformU32: Uint32Array;

    private dummyStorageBuffer: GPUBuffer | null = null;
    private paletteBuffer: GPUBuffer | null = null;
    private accumBuffer: GPUBuffer | null = null;
    private resolveBindGroup: GPUBindGroup | null = null;
    private slotBindGroups: (CachedSlotBindGroup | null)[];

    private areaBindGroupLayout: GPUBindGroupLayout | null = null;
    private areaPipelines: GPUComputePipeline[] | null = null;
    private areaCellsBuffer: GPUBuffer | null = null;
    private areaDispatchBuffer: GPUBuffer | null = null;
    private areaBindGroup: GPUBindGroup | null = null;
    private areaBindGroupFilterBuf: GPUBuffer | null = null;
    private activeAreaData: ResolvedMode2AreaData | null = null;
    private areaDispatchScratch = new ArrayBuffer(16384);
    private areaDispatchU32 = new Uint32Array(this.areaDispatchScratch);
    private areaDispatchF32 = new Float32Array(this.areaDispatchScratch);

    private accumWordsPerPixel: 2 | 4 = 2;
    private autoExpBindGroupLayout: GPUBindGroupLayout | null = null;
    private autoExpPipelines: GPUComputePipeline[] | null = null;
    private autoExpBlurBuffer: GPUBuffer | null = null;
    private autoExpStateBuffer: GPUBuffer | null = null;
    private autoExpBindGroup: GPUBindGroup | null = null;
    private autoExpParamsBuf = new ArrayBuffer(64);
    private autoExpParamsU32 = new Uint32Array(this.autoExpParamsBuf);
    private autoExpParamsF32 = new Float32Array(this.autoExpParamsBuf);
    private autoExpSolved = false;
    private autoExpCamKey = '';

    private width = 0;
    private height = 0;
    private maxAccumPixels = 0;
    private lastUploadedBgKey = '';
    private lastUploadedFluxKey = '';
    private initialized = false;
    private disposed = false;

    constructor(
        rendererWrapper: Renderer,
        maxSlots = 264,
        filterResources?: FilterGpuResources
    ) {
        this.rendererWrapper = rendererWrapper;
        this.maxSlots = Math.max(64, maxSlots);
        this.allocatedUniformSlots = this.maxSlots;
        this.filterResources = filterResources ?? null;
        this.uniformArrayBuffer = new ArrayBuffer(this.allocatedUniformSlots * SLOT_UNIFORM_STRIDE);
        this.uniformF32 = new Float32Array(this.uniformArrayBuffer);
        this.uniformU32 = new Uint32Array(this.uniformArrayBuffer);
        this.slotBindGroups = new Array(this.maxSlots).fill(null);
    }

    public invalidateSlot(slot: number): void {
        if (slot >= 0 && slot < this.slotBindGroups.length) {
            this.slotBindGroups[slot] = null;
        }
    }

    private maxAccumBytes(): number {
        const limits = this.rendererWrapper.device?.limits;
        return Math.min(
            Number(limits?.maxStorageBufferBindingSize ?? 134_217_728),
            Number(limits?.maxBufferSize ?? 268_435_456)
        );
    }

    public init(): boolean {
        if (this.disposed) return false;
        if (this.initialized) return true;

        const device = this.rendererWrapper.device;
        const context = this.rendererWrapper.context;
        if (!device || !context) {
            return false;
        }

        this.device = device;
        this.context = context;
        this.canvasFormat = this.rendererWrapper.canvasFormat;

        if (!this.filterResources) {
            this.filterResources = new FilterGpuResources(device, this.maxSlots);
            this.ownsFilterResources = true;
        }
        this.filterResources.init();

        this.uniformBuffer = this.device.createBuffer({
            label: 'ComputeRasterizer_SlotUniforms',
            size: this.allocatedUniformSlots * SLOT_UNIFORM_STRIDE,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        this.dummyStorageBuffer = this.device.createBuffer({
            label: 'ComputeRasterizer_DummyStorage',
            size: 64,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });

        // 100 x u32 = 400-byte uniform palette, optical-tone & clear-color buffer so storage buffers stay <= 8
        this.paletteBuffer = this.device.createBuffer({
            label: 'ComputeRasterizer_PaletteUniform',
            size: PALETTE_UNIFORM_BYTES,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.lastUploadedBgKey = '';

        this.createPipelines();
        this.ensureScreenBuffers();
        this.initialized = true;
        return true;
    }

    private ensureScreenBuffers(wordsPerPixel: 2 | 4 = 2): void {
        if (
            !this.device ||
            !this.uniformBuffer ||
            !this.paletteBuffer ||
            !this.dummyStorageBuffer ||
            !this.filterResources ||
            !this.filterResources.globalFilterBuffer
        ) {
            return;
        }
        const canvas = this.rendererWrapper.canvas;
        const w = Math.max(1, canvas.width);
        const h = Math.max(1, canvas.height);

        const bytesPerPx = wordsPerPixel * 4;
        const maxBind = this.maxAccumBytes();
        const requestedBytes = w * h * bytesPerPx;
        const needAutoExp = wordsPerPixel === 4;
        if (
            w === this.width &&
            h === this.height &&
            wordsPerPixel === this.accumWordsPerPixel &&
            this.accumBuffer &&
            this.resolveBindGroup &&
            (!needAutoExp || (this.autoExpBlurBuffer && this.autoExpStateBuffer))
        ) {
            return;
        }

        this.width = w;
        this.height = h;
        this.accumWordsPerPixel = wordsPerPixel;

        if (this.accumBuffer) {
            this.accumBuffer.destroy();
            this.accumBuffer = null;
        }
        this.autoExpSolved = false;
        this.autoExpCamKey = '';
        if (this.autoExpBlurBuffer) {
            this.autoExpBlurBuffer.destroy();
            this.autoExpBlurBuffer = null;
        }
        if (!needAutoExp && this.autoExpStateBuffer) {
            this.autoExpStateBuffer.destroy();
            this.autoExpStateBuffer = null;
        }
        this.autoExpBindGroup = null;

        const alignedMaxBind = Math.floor(Number(maxBind) / bytesPerPx) * bytesPerPx;
        const safeBytes = Math.max(32, Math.min(alignedMaxBind, requestedBytes));
        this.maxAccumPixels = Math.floor(safeBytes / bytesPerPx);

        this.accumBuffer = this.device.createBuffer({
            label: 'ComputeRasterizer_AccumBuffer',
            size: safeBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });

        if (needAutoExp) {
            const bw = Math.max(1, Math.ceil(w / 4));
            const bh = Math.max(1, Math.ceil(h / 4));
            const bCells = bw * bh;
            const nWgTotal = Math.ceil(bw / 16) * Math.ceil(bh / 16);
            const blurBytes = Math.max(256, (2 * bCells + nWgTotal + 16) * 4);
            this.autoExpBlurBuffer = this.device.createBuffer({
                label: 'ComputeRasterizer_AutoExpBlur_F32',
                size: blurBytes,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            if (!this.autoExpStateBuffer) {
                this.autoExpStateBuffer = this.device.createBuffer({
                    label: 'ComputeRasterizer_AutoExpState_U32',
                    size: AUTO_EXP_STATE_BYTES,
                    usage:
                        GPUBufferUsage.STORAGE |
                        GPUBufferUsage.COPY_DST |
                        GPUBufferUsage.COPY_SRC,
                });
            }
        }

        for (let i = 0; i < this.maxSlots; i++) {
            this.slotBindGroups[i] = null;
        }
        this.areaBindGroup = null;
        this.rebuildResolveBindGroup();
    }

    private rebuildResolveBindGroup(): void {
        if (
            !this.device ||
            !this.uniformBuffer ||
            !this.accumBuffer ||
            !this.paletteBuffer ||
            !this.dummyStorageBuffer ||
            !this.filterResources?.globalFilterBuffer
        ) {
            return;
        }
        this.resolveBindGroup = this.device.createBindGroup({
            layout: this.resolveBindGroupLayout,
            entries: [
                bgEntry(0, this.uniformBuffer, UNIFORM_BINDING_SIZE),
                bgEntry(1, this.accumBuffer),
                bgEntry(2, this.filterResources.globalFilterBuffer),
                bgEntry(3, this.paletteBuffer),
                bgEntry(4, this.autoExpStateBuffer ?? this.dummyStorageBuffer),
            ],
        });
    }

    private ensureUniformSlotCapacity(requiredSlots: number): void {
        if (!this.device || requiredSlots <= this.allocatedUniformSlots) return;
        const nextSlots = Math.max(requiredSlots, Math.ceil(this.allocatedUniformSlots * 1.5));
        this.allocatedUniformSlots = nextSlots;
        this.uniformArrayBuffer = new ArrayBuffer(nextSlots * SLOT_UNIFORM_STRIDE);
        this.uniformF32 = new Float32Array(this.uniformArrayBuffer);
        this.uniformU32 = new Uint32Array(this.uniformArrayBuffer);
        if (this.uniformBuffer) {
            this.uniformBuffer.destroy();
        }
        this.uniformBuffer = this.device.createBuffer({
            label: 'ComputeRasterizer_SlotUniforms',
            size: nextSlots * SLOT_UNIFORM_STRIDE,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        for (let i = 0; i < this.slotBindGroups.length; i++) {
            this.slotBindGroups[i] = null;
        }
        this.areaBindGroup = null;
        this.rebuildResolveBindGroup();
    }

    private createPipelines(): void {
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
    let cSpan = select(rawCSpan, 1e-6, abs(rawCSpan) < 1e-6);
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
    let cSpan = select(rawCSpan, 1e-6, abs(rawCSpan) < 1e-6);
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
        let tEnc = clamp((val - u.overviewContrastT) / max(1e-6, u.deepHighlightT), 0.0, 1.0);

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
                col = eval_neutral_rgb(isLightBg);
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
        let cSpan = select(rawCSpan, 1e-6, abs(rawCSpan) < 1e-6);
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

        const fragEntry = (
            binding: number,
            type: GPUBufferBindingType,
            minBindingSize?: number
        ): GPUBindGroupLayoutEntry => ({
            binding,
            visibility: GPUShaderStage.FRAGMENT,
            buffer: { type, ...(minBindingSize ? { minBindingSize } : {}) },
        });

        // 5 uniform buffers (0, 6, 10, 11, 12; 3 dynamic <= 8) and 8 storage buffers (1..5, 7..9 <= 8) <= universal WebGPU baseline!
        this.computeBindGroupLayout = this.device.createBindGroupLayout({
            label: 'ComputeRasterizer_ComputeBGL',
            entries: [
                compBglEntry(0, 'uniform', UNIFORM_BINDING_SIZE, true),
                compBglEntry(1),
                compBglEntry(2),
                compBglEntry(3),
                compBglEntry(4),
                compBglEntry(5),
                compBglEntry(6, 'uniform', PALETTE_UNIFORM_BYTES),
                compBglEntry(7, 'storage'),
                compBglEntry(8),
                compBglEntry(9),
                compBglEntry(10, 'uniform', GLOBAL_FILTER_UNIFORM_BYTES),
                compBglEntry(11, 'uniform', SLOT_MASK_SLICE_BYTES, true),
                compBglEntry(12, 'uniform', SLOT_MASK_SLICE_BYTES, true),
            ],
        });

        const computeModule = this.device.createShaderModule({
            label: 'ComputeRasterizer_ComputeShader',
            code: computeShaderCode,
        });

        const computeLayout = this.device.createPipelineLayout({
            bindGroupLayouts: [this.computeBindGroupLayout],
        });

        this.splatModule = computeModule;
        this.splatLayout = computeLayout;

        this.resolveBindGroupLayout = this.device.createBindGroupLayout({
            label: 'ComputeRasterizer_ResolveBGL',
            entries: [
                fragEntry(0, 'uniform', UNIFORM_BINDING_SIZE),
                fragEntry(1, 'read-only-storage'),
                fragEntry(2, 'uniform', GLOBAL_FILTER_UNIFORM_BYTES),
                fragEntry(3, 'uniform', PALETTE_UNIFORM_BYTES),
                fragEntry(4, 'read-only-storage'),
            ],
        });

        const resolveModule = this.device.createShaderModule({
            label: 'ComputeRasterizer_ResolveShader',
            code: resolveShaderCode,
        });

        const resolveLayout = this.device.createPipelineLayout({
            bindGroupLayouts: [this.resolveBindGroupLayout],
        });

        const mkResPipe = (entryPoint: string, blend?: GPUBlendState) =>
            this.device.createRenderPipeline({
                layout: resolveLayout,
                vertex: { module: resolveModule, entryPoint: 'vs_main' },
                fragment: {
                    module: resolveModule,
                    entryPoint,
                    targets: [{ format: this.canvasFormat, ...(blend ? { blend } : {}) }],
                },
                primitive: { topology: 'triangle-list' },
            });
        const pmBlend: GPUBlendComponent = {
            srcFactor: 'one',
            dstFactor: 'one-minus-src-alpha',
            operation: 'add',
        };
        this.resolvePipeline = mkResPipe('fs_main');
        this.resolveDimBgPipeline = mkResPipe('fs_dim_bg');
        this.resolveFgOverlayPipeline = mkResPipe('fs_fg_overlay', {
            color: pmBlend,
            alpha: pmBlend,
        });
    }

    private splatDescriptor(entryPoint: SplatEntry): GPUComputePipelineDescriptor {
        return {
            label: `ComputeRasterizer_${entryPoint}`,
            layout: this.splatLayout,
            compute: {
                module: this.splatModule,
                entryPoint,
            },
        };
    }

    /**
     * These shaders take about a second each to compile on slow drivers. Only the one needed now
     * is compiled at once; the other two (used by filters) follow in the background.
     */
    private getSplatPipeline(entryPoint: SplatEntry): GPUComputePipeline {
        let pipeline = this.splatPipelines.get(entryPoint);
        if (!pipeline) {
            pipeline = this.device.createComputePipeline(this.splatDescriptor(entryPoint));
            this.splatPipelines.set(entryPoint, pipeline);
            if (entryPoint === 'main') void this.prepareFilterPipelines();
        }
        return pipeline;
    }

    private async prepareFilterPipelines(): Promise<void> {
        for (const entryPoint of ['main_unselected', 'main_selected'] as const) {
            if (this.disposed || this.splatPipelines.has(entryPoint)) continue;
            try {
                const pipeline = await this.device.createComputePipelineAsync(
                    this.splatDescriptor(entryPoint)
                );
                if (!this.splatPipelines.has(entryPoint)) {
                    this.splatPipelines.set(entryPoint, pipeline);
                }
            } catch {
                return; // Compiled on first use instead, where an error is reported
            }
        }
    }

    public getActiveAreaData(): ResolvedMode2AreaData | null {
        return this.activeAreaData;
    }

    public hasAreaCellsBuffer(): boolean {
        return this.areaCellsBuffer !== null;
    }

    public setAreaGridData(data: ResolvedMode2AreaData | null): void {
        if (this.disposed) return;
        if (!data) {
            this.clearAreaGridData();
            return;
        }
        if (data.regions.length === 0 || data.cellsBuffer.byteLength === 0) {
            this.areaBindGroup = null;
            this.areaBindGroupFilterBuf = null;
            if (this.areaCellsBuffer) {
                this.areaCellsBuffer.destroy();
                this.areaCellsBuffer = null;
            }
            if (this.areaDispatchBuffer) {
                this.areaDispatchBuffer.destroy();
                this.areaDispatchBuffer = null;
            }
            this.activeAreaData = data;
            return;
        }
        if (!this.init()) return;
        const byteLen = data.cellsBuffer.byteLength;
        const alignedBytes = Math.max(16, (byteLen + 7) & ~7);
        if (!this.areaCellsBuffer || this.areaCellsBuffer.size !== alignedBytes) {
            if (this.areaCellsBuffer) {
                this.areaCellsBuffer.destroy();
            }
            this.areaCellsBuffer = this.device.createBuffer({
                label: 'ComputeRasterizer_AreaCells_Vec2F32',
                size: alignedBytes,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            this.areaBindGroup = null;
        }
        this.device.queue.writeBuffer(
            this.areaCellsBuffer,
            0,
            data.cellsBuffer.buffer,
            data.cellsBuffer.byteOffset,
            byteLen
        );
        this.activeAreaData = data;
    }

    public clearAreaGridData(): void {
        this.activeAreaData = null;
        this.areaBindGroup = null;
        this.areaBindGroupFilterBuf = null;
        if (this.areaCellsBuffer) {
            this.areaCellsBuffer.destroy();
            this.areaCellsBuffer = null;
        }
        if (this.areaDispatchBuffer) {
            this.areaDispatchBuffer.destroy();
            this.areaDispatchBuffer = null;
        }
    }

    private getOrCreateSlotBindGroup(
        slot: number,
        xyBuf: GPUBuffer,
        colorBuf: GPUBuffer,
        sizeBuf: GPUBuffer,
        xBuf: GPUBuffer,
        yBuf: GPUBuffer,
        prevXBuf: GPUBuffer,
        prevYBuf: GPUBuffer,
        globalFilterBuf: GPUBuffer,
        maskBuf: GPUBuffer,
        egoMaskBuf: GPUBuffer
    ): GPUBindGroup {
        const uniformBuf = this.uniformBuffer!;
        const cached = this.slotBindGroups[slot];
        if (
            cached &&
            cached.uniformBuf === uniformBuf &&
            cached.xyBuf === xyBuf &&
            cached.colorBuf === colorBuf &&
            cached.sizeBuf === sizeBuf &&
            cached.xBuf === xBuf &&
            cached.yBuf === yBuf &&
            cached.prevXBuf === prevXBuf &&
            cached.prevYBuf === prevYBuf &&
            cached.globalFilterBuf === globalFilterBuf &&
            cached.maskBuf === maskBuf &&
            cached.egoMaskBuf === egoMaskBuf
        ) {
            return cached.bindGroup;
        }

        const bindGroup = this.device.createBindGroup({
            layout: this.computeBindGroupLayout,
            entries: [
                bgEntry(0, uniformBuf, UNIFORM_BINDING_SIZE),
                bgEntry(1, xyBuf),
                bgEntry(2, colorBuf),
                bgEntry(3, sizeBuf),
                bgEntry(4, xBuf),
                bgEntry(5, yBuf),
                bgEntry(6, this.paletteBuffer!),
                bgEntry(7, this.accumBuffer!),
                bgEntry(8, prevXBuf),
                bgEntry(9, prevYBuf),
                bgEntry(10, globalFilterBuf, GLOBAL_FILTER_UNIFORM_BYTES),
                bgEntry(11, maskBuf, SLOT_MASK_SLICE_BYTES),
                bgEntry(12, egoMaskBuf, SLOT_MASK_SLICE_BYTES),
            ],
        });

        this.slotBindGroups[slot] = {
            bindGroup,
            uniformBuf,
            xyBuf,
            colorBuf,
            sizeBuf,
            xBuf,
            yBuf,
            prevXBuf,
            prevYBuf,
            globalFilterBuf,
            maskBuf,
            egoMaskBuf,
        };
        return bindGroup;
    }

    public render(
        camera: Camera2D,
        tileStore: TileGpuStore,
        afterResolvePass?: (encoder: GPUCommandEncoder, targetView: GPUTextureView) => void,
        projCtx?: AxisProjectionContext,
        beforeForegroundPass?: (encoder: GPUCommandEncoder, targetView: GPUTextureView) => void
    ): boolean {
        if (!this.init()) return false;
        const rw = this.rendererWrapper;
        const fr = this.filterResources;
        const isLinearFluxMode0 = tileStore.isLinearFluxMode0;
        const relZoom = camera.zoom / Math.max(1e-30, rw.baseZoom);
        const fluxParams = isLinearFluxMode0
            ? tileStore.evaluateLinearFluxZoomParams(relZoom)
            : null;
        this.ensureScreenBuffers(fluxParams ? 4 : 2);
        if (
            !this.accumBuffer ||
            !this.resolveBindGroup ||
            !this.uniformBuffer ||
            !this.dummyStorageBuffer ||
            !fr
        ) {
            return false;
        }

        const [bgR, bgG, bgB] = resolveBackgroundRgb(
            tileStore.lightBackground,
            tileStore.backgroundColorHex
        );
        const sizeFieldForOrigin = tileStore.currentConfig.size.field;
        const sizeOrigin = sizeFieldForOrigin ? (tileStore.colOrigins[sizeFieldForOrigin] ?? 0) : 0;
        const manualExpGain =
            fluxParams && tileStore.exposure !== 'auto'
                ? Math.max(0.02, Number(tileStore.exposure))
                : 1.0;
        const bgKey = `${bgR},${bgG},${bgB}`;
        const fluxKey = fluxParams
            ? `${sizeFieldForOrigin ?? ''},${fluxParams.pow10},${fluxParams.cap.toFixed(5)},${sizeOrigin},${fluxParams.ex.toFixed(5)},${fluxParams.fluxToU32Scale},${fluxParams.g.toFixed(5)},${manualExpGain},${fluxParams.linearPalette ? 1 : 0}`
            : 'v01';
        if (
            (tileStore.paletteDirty ||
                bgKey !== this.lastUploadedBgKey ||
                fluxKey !== this.lastUploadedFluxKey) &&
            this.paletteBuffer
        ) {
            const pal = tileStore.categoricalPalette;
            const stops = tileStore.customColorStops;
            const palBuf = new ArrayBuffer(PALETTE_UNIFORM_BYTES);
            const palU32 = new Uint32Array(palBuf);
            const palF32 = new Float32Array(palBuf);
            for (let i = 0; i < Math.min(pal.length, 64); i++) palU32[i] = pal[i] >>> 0;
            const stopLen = Math.min(stops.length, 16);
            for (let i = 0; i < stopLen; i++) palU32[64 + i] = stops[i] >>> 0;
            palU32[80] = stopLen >= 2 ? stopLen : 0;

            const ot = tileStore.opticalTone;
            const ov = ot?.overviewContrast;
            palF32[84] = ov ? ov.sizeRamp[0] : 0.0;
            palF32[85] = ov ? ov.sizeRamp[1] : 1.0;
            palF32[86] = ov ? ov.sizeGain[0] : 1.0;
            palF32[87] = ov ? ov.sizeGain[1] : 1.0;

            palF32[88] = ov ? ov.opacityRamp[0] : 0.0;
            palF32[89] = ov ? ov.opacityRamp[1] : 1.0;
            palF32[90] = ov ? ov.opacityGain[0] : 1.0;
            palF32[91] = ov ? ov.opacityGain[1] : 1.0;

            palF32[92] = tileStore.opticalInvFeather;
            const dh = ot?.deepHighlightBoost;
            palF32[93] = dh ? dh.minT : 0.0;
            palF32[94] = dh ? dh.slope : 0.0;
            palF32[95] = 0.0;

            const s2l = (v: number) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
            palF32[96] = bgR;
            palF32[97] = bgG;
            palF32[98] = bgB;
            palF32[99] = s2l(bgB);

            if (fluxParams) {
                const st = ot?.arcsinhStretch;
                palF32[100] = fluxParams.pow10;
                palF32[101] = fluxParams.cap - sizeOrigin;
                if (fluxParams.pow10 === 0) {
                    palF32[95] = sizeFieldForOrigin ? 1.0 / fluxParams.cap : 0.0;
                    palF32[101] = (sizeFieldForOrigin ? sizeOrigin : 1.0) / fluxParams.cap;
                }
                palF32[102] = fluxParams.ex;
                palF32[103] = fluxParams.fluxToU32Scale;

                palF32[104] = fluxParams.baseSigma;
                palF32[105] = fluxParams.deepSigmaAdd * fluxParams.g;
                palF32[106] = fluxParams.brightGrow * fluxParams.g;
                palF32[107] = fluxParams.maxSigma;

                palF32[108] = st?.gamma ?? 2.1;
                palF32[109] = st?.saturation ?? 1.0;
                palF32[110] = st?.topScale ?? 0.68;
                palF32[111] = st?.highlightKnee ?? 0.8;

                palF32[112] = 1.0 / fluxParams.fluxToU32Scale;
                palF32[113] = manualExpGain;
                palF32[114] = s2l(bgR);
                palF32[115] = s2l(bgG);
            }

            this.device.queue.writeBuffer(this.paletteBuffer, 0, palBuf);
            this.lastUploadedBgKey = bgKey;
            this.lastUploadedFluxKey = fluxKey;
            tileStore.paletteDirty = false;
        }

        // Exact Float64 frustum edges
        const camLeft = camera.position.x + camera.left / camera.zoom;
        const camRight = camera.position.x + camera.right / camera.zoom;
        const camBottom = camera.position.y + camera.bottom / camera.zoom;
        const camTop = camera.position.y + camera.top / camera.zoom;
        const invCamSpanX = 1.0 / Math.max(1e-12, camRight - camLeft);
        const invCamSpanY = 1.0 / Math.max(1e-12, camTop - camBottom);

        const scaleId = getScaleId(
            tileStore.currentConfig.color.range,
            tileStore.customColorStops.length
        );
        const [
            computeMode,
            isOptical,
            cfg,
            prevCfg,
            xAxis,
            yAxis,
            colorField,
            sizeField,
            isXSpatial,
            isYSpatial,
            isTransitioning,
            prevIsXSpatial,
            prevIsYSpatial,
            dictLen,
            isCategorical,
            colorSrc,
            sizeSrc,
            isDiscShape,
            flags,
            baseExtraFlags,
        ] = resolveEncodingFlags(tileStore, scaleId);
        const extraFlags =
            (baseExtraFlags |
                (tileStore.lightBackground ? 1 : 0) |
                (tileStore.invertColorScale ? 2 : 0) |
                (fluxParams ? 32 : 0) |
                (fluxParams?.linearPalette ? 64 : 0) |
                (colorField ? 128 : 0)) >>>
            0;

        const globalTime = tileStore.globalTimeSec;
        const zoomT = Math.max(0.0, Math.min(1.0, rw.zoomT));
        const logZoom = Math.max(0.0, rw.logZoom);
        const bCutoff = tileStore.opticalIntensityCutoff;
        const dpr = rw.dpr;

        const rawPointSizeScale = Math.max(0.1, tileStore.pointSize);
        const zoomBalance = Math.max(0.0, Math.min(1.0, tileStore.zoomBalance));
        const opticalPxScale = Math.max(
            dpr,
            Math.min(8.0, Math.min(this.width, this.height) / 720.0)
        );
        const opticalTone = tileStore.opticalTone;
        const overviewContrastT =
            isOptical && opticalTone?.overviewContrast
                ? 1.0 -
                  smoothstepCpu(
                      opticalTone.overviewContrast.logZoomFade[0],
                      opticalTone.overviewContrast.logZoomFade[1],
                      logZoom
                  )
                : 0.0;
        const deepHighlightT =
            isOptical && opticalTone?.deepHighlightBoost
                ? smoothstepCpu(
                      opticalTone.deepHighlightBoost.logZoomRange[0],
                      opticalTone.deepHighlightBoost.logZoomRange[1],
                      logZoom
                  )
                : 0.0;
        const overviewDiamLift = 0.35 * overviewContrastT;
        const baseMaxDiamCss =
            (isOptical
                ? 2.5 + overviewDiamLift + (6.0 - 2.5) * smoothstepCpu(5.20, 9.0, logZoom)
                : 2.25 + (6.5 - 2.25) * smoothstepCpu(2.5, 8.5, logZoom)) *
            Math.max(1.0, rawPointSizeScale);
        const discRequestedMaxCss = isDiscShape
            ? rawPointSizeScale *
              Math.pow(2.0, logZoom * zoomBalance) *
              Math.max(cfg.size.range[0], cfg.size.range[1])
            : 0.0;
        const unscaledMaxDiamCss = isDiscShape
            ? Math.min(20.0, Math.max(baseMaxDiamCss, discRequestedMaxCss))
            : baseMaxDiamCss;
        const mode1RefCount =
            1.15 + 94.85 * Math.pow(0.5, Math.pow(logZoom / 1.45, 1.45));

        const limitSlots = Math.min(this.maxSlots, tileStore.maxSlots);

        const resolvedPointOpacity =
            tileStore.pointOpacity === 'auto' ? -1.0 : tileStore.pointOpacity;

        // Default 'auto' exposure is unit 1.0 across both pipelines; presets with multi-decade
        // dynamic range can supply a declarative `opticalTone.autoExposure` curve.
        let autoOpticalExposure = 1.0;
        if (opticalTone?.autoExposure) {
            const ae = opticalTone.autoExposure;
            if (ae.midZoomDip) {
                const [z0, z1] = ae.midZoomDip.logZoomRange;
                const dipT = Math.max(0.0, Math.min(1.0, (logZoom - z0) / Math.max(1e-6, z1 - z0)));
                autoOpticalExposure = 1.0 + (ae.midZoomDip.minExposure - 1.0) * dipT;
            }
            if (ae.deepLifts) {
                for (const lift of ae.deepLifts) {
                    const s = smoothstepCpu(lift.logZoomRange[0], lift.logZoomRange[1], logZoom);
                    const p = lift.power !== undefined ? Math.pow(s, lift.power) : s;
                    autoOpticalExposure += lift.gain * p;
                }
            }
        }
        const resolvedExposure = isOptical
            ? tileStore.exposure === 'auto'
                ? autoOpticalExposure
                : tileStore.exposure
            : tileStore.exposure === 'auto'
              ? 1.0
              : tileStore.exposure;

        const xOrExtra1FieldGlobal = isXSpatial ? tileStore.filterExtraField1 : xAxis.field;
        const yOrExtra2FieldGlobal = isYSpatial ? tileStore.filterExtraField2 : yAxis.field;

        const resolvedProjCtx: AxisProjectionContext = projCtx ?? {
            xAxis,
            yAxis,
            rootBounds: tileStore.rootBounds,
            effectiveFlipY: false,
            colOrigins: tileStore.colOrigins,
        };

        const { useTwoPassDim } = fr.updateFrameUniforms(
            camera,
            tileStore,
            resolvedProjCtx,
            [
                colorSrc === 0 ? colorField : '',
                sizeSrc === 0 ? sizeField : '',
                xOrExtra1FieldGlobal,
                yOrExtra2FieldGlobal,
            ]
        );
        const discScale = tileStore.resolveDiscScaleFactor({
            camera,
            screenWidth: this.width,
            screenHeight: this.height,
            dpr,
            logZoom,
            filterResources: fr,
            projCtx: resolvedProjCtx,
        });
        const pointSizeScale = isDiscShape ? rawPointSizeScale * discScale : rawPointSizeScale;
        const maxDiamCss = isDiscShape ? unscaledMaxDiamCss * discScale : unscaledMaxDiamCss;
        const maxPointDiameterPx = maxDiamCss * (isOptical ? opticalPxScale : dpr);

        const globalFilterBuf = fr.globalFilterBuffer!;
        const activeUserMaskBuf = fr.getActiveUserMaskBuffer()!;
        const activeEgoMaskBuf = fr.getActiveEgoMaskBuffer()!;
        const chunkOversizeLeaves = fr.hasSlotBitmask;

        if (chunkOversizeLeaves) {
            let extraChunks = 0;
            for (let s = 0; s < limitSlots; s++) {
                const slotObj = tileStore.slots[s];
                if (slotObj && slotObj.visible && slotObj.activeRows > SLOT_MASK_ROWS_PER_SLICE) {
                    extraChunks += Math.ceil(slotObj.activeRows / SLOT_MASK_ROWS_PER_SLICE) - 1;
                }
            }
            if (extraChunks > 0) {
                this.ensureUniformSlotCapacity(this.maxSlots + extraChunks);
            }
        }

        const uF32 = this.uniformF32;
        const uU32 = this.uniformU32;
        // Populate Slot 0 header uniforms so Resolve Pass always reads active global uniforms at offset 0
        uF32[0] = camLeft;
        uF32[1] = camRight;
        uF32[2] = camBottom;
        uF32[3] = camTop;
        uU32[4] = this.width;
        uU32[5] = this.height;
        uU32[6] = 0;
        uU32[7] = computeMode;
        uF32[12] = globalTime;
        uF32[13] = zoomT;
        uF32[14] = bCutoff;
        uF32[15] = dpr;
        packSlotDomainRangeUniforms(uF32, 0, cfg, prevCfg);
        uU32[30] = flags;
        uU32[31] = dictLen;
        uF32[32] = isOptical ? overviewContrastT : tileStore.mode2EncMin;
        uF32[33] = isOptical ? deepHighlightT : tileStore.mode2EncSpan;
        uF32[34] = tileStore.kernelRadius;
        uU32[35] = extraFlags;
        uF32[40] = invCamSpanX;
        uF32[41] = invCamSpanY;
        uF32[42] = tileStore.transitionT;
        uU32[43] = this.maxAccumPixels;
        uF32[56] = logZoom;
        uF32[57] = pointSizeScale;
        uF32[58] = zoomBalance;
        uF32[59] = maxPointDiameterPx;
        uF32[60] = resolvedPointOpacity;
        uF32[61] = resolvedExposure;
        uF32[62] = mode1RefCount;
        uU32[63] = 0;

        const activeSlots: {
            uniformSlot: number;
            userMaskByteOffset: number;
            egoMaskByteOffset: number;
            bindGroup: GPUBindGroup;
            workgroups: number;
        }[] = [];
        let maxSlotWritten = 0;
        let nextExtraUniformSlot = this.maxSlots;
        const dummy = this.dummyStorageBuffer;

        for (let slotIdx = 0; slotIdx < limitSlots; slotIdx++) {
            const slotObj = tileStore.slots[slotIdx];
            if (!slotObj || !slotObj.visible || slotObj.activeRows <= 0) continue;

            const xyBuf = slotObj.buffers.get('xy_u16');
            if (!xyBuf) continue;

            const colorBuf = (colorSrc === 0 ? slotObj.buffers.get(colorField) : undefined) || dummy;
            const sizeBuf = (sizeSrc === 0 ? slotObj.buffers.get(sizeField) : undefined) || dummy;
            const xBuf =
                (xOrExtra1FieldGlobal ? slotObj.buffers.get(xOrExtra1FieldGlobal) : undefined) || dummy;
            const yBuf =
                (yOrExtra2FieldGlobal ? slotObj.buffers.get(yOrExtra2FieldGlobal) : undefined) || dummy;

            const prevXField = isTransitioning && !prevIsXSpatial ? prevCfg.x.field : '';
            const prevYField = isTransitioning && !prevIsYSpatial ? prevCfg.y.field : '';
            const prevXBuf =
                (prevXField ? slotObj.buffers.get(prevXField) : undefined) || dummy;
            const prevYBuf = (prevYField ? slotObj.buffers.get(prevYField) : undefined) || dummy;

            const rtcX = computeRtcAxis(
                xAxis,
                slotObj.tileOffsetX,
                slotObj.tileOffsetY,
                slotObj.tileScale,
                false,
                camLeft
            );
            const rtcY = computeRtcAxis(
                yAxis,
                slotObj.tileOffsetX,
                slotObj.tileOffsetY,
                slotObj.tileScale,
                true,
                camTop
            );
            const prevRtcX = isTransitioning
                ? computeRtcAxis(
                      prevCfg.x,
                      slotObj.tileOffsetX,
                      slotObj.tileOffsetY,
                      slotObj.tileScale,
                      false,
                      camLeft
                  )
                : null;
            const prevRtcY = isTransitioning
                ? computeRtcAxis(
                      prevCfg.y,
                      slotObj.tileOffsetX,
                      slotObj.tileOffsetY,
                      slotObj.tileScale,
                      true,
                      camTop
                  )
                : null;

            const slotBufFlags =
                (colorBuf !== dummy ? 1 << 25 : 0) |
                (sizeBuf !== dummy ? 1 << 26 : 0) |
                (xBuf !== dummy ? 1 << 27 : 0) |
                (yBuf !== dummy ? 1 << 28 : 0) |
                (prevXBuf !== dummy ? 1 << 29 : 0) |
                (prevYBuf !== dummy ? 1 << 30 : 0);

            const bindGroup = this.getOrCreateSlotBindGroup(
                slotIdx,
                xyBuf,
                colorBuf,
                sizeBuf,
                xBuf,
                yBuf,
                prevXBuf,
                prevYBuf,
                globalFilterBuf,
                activeUserMaskBuf,
                activeEgoMaskBuf
            );

            const numChunks =
                chunkOversizeLeaves && slotObj.activeRows > SLOT_MASK_ROWS_PER_SLICE
                    ? Math.ceil(slotObj.activeRows / SLOT_MASK_ROWS_PER_SLICE)
                    : 1;

            for (let chunkIdx = 0; chunkIdx < numChunks; chunkIdx++) {
                const uniformSlot = chunkIdx === 0 ? slotIdx : nextExtraUniformSlot++;
                const rowBaseOffset = chunkIdx * SLOT_MASK_ROWS_PER_SLICE;
                const chunkCount =
                    numChunks === 1
                        ? slotObj.activeRows
                        : Math.min(SLOT_MASK_ROWS_PER_SLICE, slotObj.activeRows - rowBaseOffset);
                if (chunkCount <= 0) continue;

                const base = uniformSlot * (SLOT_UNIFORM_STRIDE / 4);
                if (base > 0) uU32.copyWithin(base, 0, 64);
                uU32[base + 35] = (extraFlags | slotBufFlags) >>> 0;
                uU32[base + 6] = chunkCount;
                uU32[base + 63] = rowBaseOffset;

                uF32[base + 8] = slotObj.tileOffsetX;
                uF32[base + 9] = slotObj.tileOffsetY;
                uF32[base + 10] = slotObj.tileScale;
                uF32[base + 11] = slotObj.spawnTime;

                uF32[base + 36] = rtcX.base;
                uF32[base + 37] = rtcX.step;
                uF32[base + 38] = rtcY.base;
                uF32[base + 39] = rtcY.step;

                if (prevRtcX && prevRtcY) {
                    uF32[base + 52] = prevRtcX.base;
                    uF32[base + 53] = prevRtcX.step;
                    uF32[base + 54] = prevRtcY.base;
                    uF32[base + 55] = prevRtcY.step;
                }

                activeSlots.push({
                    uniformSlot,
                    userMaskByteOffset: fr.getUserMaskDynamicOffset(
                        slotIdx,
                        chunkIdx
                    ),
                    egoMaskByteOffset: fr.getEgoMaskDynamicOffset(
                        slotIdx,
                        chunkIdx
                    ),
                    bindGroup,
                    workgroups: Math.ceil(chunkCount / 256),
                });
                if (uniformSlot > maxSlotWritten) {
                    maxSlotWritten = uniformSlot;
                }
            }
        }

        const uploadBytes = (maxSlotWritten + 1) * SLOT_UNIFORM_STRIDE;
        this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformArrayBuffer, 0, uploadBytes);

        const encoder = this.device.createCommandEncoder({
            label: 'ComputeRasterizer_CommandEncoder',
        });

        const currentTextureView = this.context.getCurrentTexture().createView();
        const clearVal = { r: bgR, g: bgG, b: bgB, a: 1.0 };

        const hasRowFilter =
            hasNonGeoFilterClauses(fr.currentFilter) || fr.hasSlotBitmask;
        const cOrigForPlan = colorField ? (tileStore.colOrigins[colorField] ?? 0) : 0;
        const cStatForPlan = colorField ? tileStore.numericStats[colorField] : undefined;
        const areaPlan = evaluateAreaDensityPlan({
            hasDataset: true,
            xField: xAxis.field,
            yField: yAxis.field,
            colorField,
            colorScale: cfg.color.range,
            colorDomain: [
                cfg.color.domain[0] + cOrigForPlan,
                cfg.color.domain[1] + cOrigForPlan,
            ],
            colorStatBounds: tileStore.hasLoadedStats
                ? cStatForPlan
                    ? [cStatForPlan.min, cStatForPlan.max]
                    : null
                : undefined,
            sizeField: sizeField ?? '',
            isCategorical,
            categoryCount: dictLen,
            computeMode,
            isOpticalPipeline: isOptical,
            hasFluxModelConfig: Boolean(tileStore.opticalTone?.fluxModel),
            fluxParams,
            isTransitioning,
            hasQueuedAxes: Boolean(tileStore.queuedAxes),
            hasPendingLanesState: tileStore.hasPendingLanesState,
            hasRowFilter,
            catalog: null,
        });

        if (!areaPlan.areaKind) {
            if (this.areaCellsBuffer || this.areaDispatchBuffer || this.activeAreaData) {
                this.clearAreaGridData();
            }
        }

        const opMul =
            resolvedPointOpacity >= 0.0
                ? Math.max(0.01, Math.min(1.0, resolvedPointOpacity))
                : 1.0;
        const matchedAreaData = matchActiveAreaData(areaPlan, this.activeAreaData, false);
        const areaGrid3D =
            matchedAreaData && this.areaCellsBuffer
                ? this.prepareAreaDispatch(
                      xAxis,
                      yAxis,
                      camLeft,
                      camTop,
                      invCamSpanX,
                      invCamSpanY,
                      tileStore.kernelRadius,
                      (fluxParams?.fluxToU32Scale ?? 0) * opMul
                  )
                : null;

        const runSplat = (ep: SplatEntry) => {
            if (activeSlots.length === 0) return;
            const p = encoder.beginComputePass({ label: 'Splat' });
            p.setPipeline(this.getSplatPipeline(ep));
            for (const item of activeSlots) {
                p.setBindGroup(0, item.bindGroup, [
                    item.uniformSlot * SLOT_UNIFORM_STRIDE,
                    item.userMaskByteOffset,
                    item.egoMaskByteOffset,
                ]);
                p.dispatchWorkgroups(item.workgroups);
            }
            p.end();
        };
        const runArea = (passIdx: 0 | 1 | 2): boolean => {
            if (!areaGrid3D) return false;
            const pipes = this.ensureAreaPipelines();
            const areaPass = encoder.beginComputePass();
            areaPass.setPipeline(pipes[passIdx]);
            areaPass.setBindGroup(0, this.getOrCreateAreaBindGroup(globalFilterBuf));
            areaPass.dispatchWorkgroups(areaGrid3D[0], areaGrid3D[1], areaGrid3D[2]);
            areaPass.end();
            return true;
        };
        const runResolve = (pipe: GPURenderPipeline | null, clear: boolean) => {
            const p = encoder.beginRenderPass({
                colorAttachments: [
                    clear
                        ? {
                              view: currentTextureView,
                              clearValue: clearVal,
                              loadOp: 'clear',
                              storeOp: 'store',
                          }
                        : { view: currentTextureView, loadOp: 'load', storeOp: 'store' },
                ],
            });
            if (pipe) {
                p.setPipeline(pipe);
                p.setBindGroup(0, this.resolveBindGroup!);
                p.draw(3, 1, 0, 0);
            }
            p.end();
        };

        const stAe = tileStore.opticalTone?.arcsinhStretch;
        const stretchAeSig = `${stAe?.blackPoint ?? 0.8},${stAe?.whiteRange ?? 4.0},${stAe?.peakWeight ?? 0.6},${stAe?.stretchK ?? 0.4},${stAe?.maxK ?? 60.0}`;
        const filterAeSig = `${fr.lastActiveFlags},${fr.lastUnselectedOpacity},${fr.nonGeoFilterRevision},${fr.maskContentGeneration},${fr.currentFilter ? JSON.stringify(fr.currentFilter) : ''}`;
        const aeCamKey = fluxParams
            ? `${camera.position.x.toFixed(6)},${camera.position.y.toFixed(6)},${camera.zoom.toFixed(6)},${fluxParams.fluxToU32Scale},${fluxParams.cap.toFixed(6)},${opMul},${pointSizeScale.toFixed(4)},${colorField},${sizeField},${fluxParams.sampleGain},${fluxParams.linearPalette ? 1 : 0},${areaGrid3D ? 1 : 0}|${stretchAeSig}|${filterAeSig}`
            : '';

        if (useTwoPassDim) {
            if (fluxParams) {
                encoder.clearBuffer(this.accumBuffer);
                runSplat('main_unselected');
                const aU = fluxParams.sampleGain ? false : runArea(1);
                runSplat('main_selected');
                const aS = runArea(2);
                this.encodeAutoExposurePass(
                    encoder,
                    aeCamKey,
                    tileStore,
                    fluxParams.fluxToU32Scale,
                    Boolean(fluxParams.linearPalette),
                    activeSlots.length > 0 || aU || aS
                );
            }
            encoder.clearBuffer(this.accumBuffer);
            runSplat('main_unselected');
            runArea(1);
            runResolve(this.resolveDimBgPipeline, true);
            if (beforeForegroundPass) {
                beforeForegroundPass(encoder, currentTextureView);
            }
            encoder.clearBuffer(this.accumBuffer);
            runSplat('main_selected');
            runArea(2);
            runResolve(this.resolveFgOverlayPipeline, false);
        } else {
            encoder.clearBuffer(this.accumBuffer);
            runSplat('main');
            const dispatchedArea = runArea(0);

            if (fluxParams) {
                this.encodeAutoExposurePass(
                    encoder,
                    aeCamKey,
                    tileStore,
                    fluxParams.fluxToU32Scale,
                    Boolean(fluxParams.linearPalette),
                    activeSlots.length > 0 || dispatchedArea
                );
            }

            if (beforeForegroundPass) {
                runResolve(null, true);
                beforeForegroundPass(encoder, currentTextureView);
                runResolve(this.resolveFgOverlayPipeline, false);
            } else {
                runResolve(this.resolvePipeline, true);
            }
        }

        if (afterResolvePass) {
            afterResolvePass(encoder, currentTextureView);
        }

        this.device.queue.submit([encoder.finish()]);
        return true;
    }

    public resetAutoExposure(): void {
        this.autoExpSolved = false;
        this.autoExpCamKey = '';
    }

    public getLiveGpuBytes(): number {
        return (
            (this.accumBuffer?.size ?? 0) +
            (this.uniformBuffer?.size ?? 0) +
            (this.paletteBuffer?.size ?? 0) +
            (this.dummyStorageBuffer?.size ?? 0) +
            (this.areaCellsBuffer?.size ?? 0) +
            (this.areaDispatchBuffer?.size ?? 0) +
            (this.autoExpBlurBuffer?.size ?? 0) +
            (this.autoExpStateBuffer?.size ?? 0) +
            (this.ownsFilterResources ? (this.filterResources?.getLiveGpuBytes() ?? 0) : 0)
        );
    }

    public dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.clearAreaGridData();
        this.areaPipelines = null;
        this.areaBindGroupLayout = null;
        this.autoExpBindGroup = null;
        this.autoExpPipelines = null;
        this.autoExpBindGroupLayout = null;
        this.autoExpSolved = false;
        this.autoExpCamKey = '';
        for (const k of [
            'autoExpBlurBuffer',
            'autoExpStateBuffer',
            'accumBuffer',
            'uniformBuffer',
            'dummyStorageBuffer',
            'paletteBuffer',
        ] as const) {
            this[k]?.destroy();
            this[k] = null;
        }
        if (this.ownsFilterResources && this.filterResources) {
            this.filterResources.dispose();
        }
        this.filterResources = null;
        this.resolveBindGroup = null;
        for (let i = 0; i < this.slotBindGroups.length; i++) {
            this.slotBindGroups[i] = null;
        }
        this.areaBindGroup = null;
        this.initialized = false;
    }

    private ensureAreaPipelines(): GPUComputePipeline[] {
        if (this.areaPipelines) return this.areaPipelines;

        // 2 uniform buffers (0, 4) and 3 storage buffers (1, 2, 3 <= 8 universal WebGPU limit)
        this.areaBindGroupLayout = this.device.createBindGroupLayout({
            label: 'ComputeRasterizer_AreaBGL',
            entries: [
                compBglEntry(0, 'uniform', UNIFORM_BINDING_SIZE),
                compBglEntry(1),
                compBglEntry(2),
                compBglEntry(3, 'storage'),
                compBglEntry(4, 'uniform', GLOBAL_FILTER_UNIFORM_BYTES),
            ],
        });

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
    let tEnc = clamp((val - u.overviewContrastT) / max(1e-6, u.deepHighlightT), 0.0, 1.0);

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

        const areaModule = this.device.createShaderModule({
            label: 'ComputeRasterizer_AreaShader',
            code: areaShaderCode,
        });
        const areaLayout = this.device.createPipelineLayout({
            bindGroupLayouts: [this.areaBindGroupLayout],
        });
        this.areaPipelines = (['area_main', 'area_unselected', 'area_selected'] as const).map(
            (ep) =>
                this.device.createComputePipeline({
                    layout: areaLayout,
                    compute: { module: areaModule, entryPoint: ep },
                })
        );
        return this.areaPipelines;
    }

    private prepareAreaDispatch(
        xAxis: InternalAxisConfig,
        yAxis: InternalAxisConfig,
        camLeft: number,
        camTop: number,
        invCamSpanX: number,
        invCamSpanY: number,
        kernelRadius: number,
        fluxToU32Scale = 0
    ): [number, number, number] | null {
        const data = this.activeAreaData;
        if (!data || !this.areaCellsBuffer || data.regions.length === 0) return null;
        const isSplitMode0 = data.areaKind === 'mode0_split' || data.cellsStride === 4;

        const swapped = xAxis.field === 'y_u16';
        const xDomSpan =
            Math.abs(xAxis.domain[1] - xAxis.domain[0]) < 1e-12
                ? 1.0
                : xAxis.domain[1] - xAxis.domain[0];
        const xWorldScale = (xAxis.range[1] - xAxis.range[0]) / xDomSpan;
        const yDomSpan =
            Math.abs(yAxis.domain[1] - yAxis.domain[0]) < 1e-12
                ? 1.0
                : yAxis.domain[1] - yAxis.domain[0];
        const yWorldScale = (yAxis.range[1] - yAxis.range[0]) / yDomSpan;
        const edgePx = (s: number, lim: number) => Math.max(0, Math.min(lim, Math.ceil(s - 0.5)));

        const wKernel =
            (kernelRadius >= 2.5
                ? 15.0
                : kernelRadius >= 1.5
                  ? 11.0
                  : kernelRadius >= 0.5
                    ? 7.0
                    : 3.0) * 8.0;
        const cells = data.cells;
        const reqWords = 4 + data.regions.length * 12;
        if (reqWords > this.areaDispatchU32.length) {
            this.areaDispatchScratch = new ArrayBuffer(
                Math.max(reqWords * 4, this.areaDispatchScratch.byteLength * 2)
            );
            this.areaDispatchU32 = new Uint32Array(this.areaDispatchScratch);
            this.areaDispatchF32 = new Float32Array(this.areaDispatchScratch);
        }
        const u32 = this.areaDispatchU32;
        const f32 = this.areaDispatchF32;
        const W: number = this.width;
        const H: number = this.height;
        let visCount = 0;
        let maxNx = 0;
        let maxNy = 0;

        for (let i = 0; i < data.regions.length; i++) {
            const reg = data.regions[i];
            const xn0 = swapped ? reg.normY0 : reg.normX0;
            const xn1 = swapped ? reg.normY1 : reg.normX1;
            const yn0 = swapped ? reg.normX0 : reg.normY0;
            const yn1 = swapped ? reg.normX1 : reg.normY1;

            const sxA =
                (xAxis.range[0] + (xn0 - xAxis.domain[0]) * xWorldScale - camLeft) *
                invCamSpanX *
                W;
            const sxB =
                (xAxis.range[0] + (xn1 - xAxis.domain[0]) * xWorldScale - camLeft) *
                invCamSpanX *
                W;
            const syA =
                (camTop - (yAxis.range[0] + (yn0 - yAxis.domain[0]) * yWorldScale)) *
                invCamSpanY *
                H;
            const syB =
                (camTop - (yAxis.range[0] + (yn1 - yAxis.domain[0]) * yWorldScale)) *
                invCamSpanY *
                H;

            const pxStart = edgePx(Math.min(sxA, sxB), W);
            const pxEnd = edgePx(Math.max(sxA, sxB), W);
            const pyStart = edgePx(Math.min(syA, syB), H);
            const pyEnd = edgePx(Math.max(syA, syB), H);
            if (pxStart >= pxEnd || pyStart >= pyEnd) continue;

            const tileScale = 0.5 ** reg.z;
            const rtcX = computeRtcAxis(
                xAxis,
                reg.tx * tileScale,
                reg.ty * tileScale,
                tileScale,
                false,
                camLeft
            );
            const rtcY = computeRtcAxis(
                yAxis,
                reg.tx * tileScale,
                reg.ty * tileScale,
                tileScale,
                true,
                camTop
            );
            if (Math.abs(rtcX.step) < 1e-30 || Math.abs(rtcY.step) < 1e-30) continue;

            const cellWpx = Math.abs(rtcX.step * invCamSpanX * W) / cells;
            const cellHpx = Math.abs(rtcY.step * invCamSpanY * H) / cells;
            const rBase = 4 + visCount * 12;
            u32[rBase] = pxStart >>> 0;
            u32[rBase + 1] = pxEnd >>> 0;
            u32[rBase + 2] = pyStart >>> 0;
            u32[rBase + 3] = pyEnd >>> 0;
            u32[rBase + 4] = reg.cellBaseIndex >>> 0;
            f32[rBase + 5] = rtcX.base;
            f32[rBase + 6] = 1.0 / rtcX.step;
            f32[rBase + 7] = rtcY.base;
            f32[rBase + 8] = 1.0 / rtcY.step;
            f32[rBase + 9] = isSplitMode0
                ? fluxToU32Scale / Math.max(1e-6, cellWpx * cellHpx)
                : wKernel / Math.max(1.0, cellWpx * cellHpx);
            const minCellX = Math.max(0, Math.min(cells - 1, Math.round(reg.qx0 * cells)));
            const maxCellX = Math.max(minCellX + 1, Math.min(cells, Math.round(reg.qx1 * cells)));
            const minCellY = Math.max(0, Math.min(cells - 1, Math.round(reg.qy0 * cells)));
            const maxCellY = Math.max(minCellY + 1, Math.min(cells, Math.round(reg.qy1 * cells)));
            u32[rBase + 10] = ((minCellX & 0xffff) | ((maxCellX & 0xffff) << 16)) >>> 0;
            u32[rBase + 11] = ((minCellY & 0xffff) | ((maxCellY & 0xffff) << 16)) >>> 0;

            const nx = Math.ceil((pxEnd - pxStart) / 16);
            const ny = Math.ceil((pyEnd - pyStart) / 16);
            if (nx > maxNx) maxNx = nx;
            if (ny > maxNy) maxNy = ny;
            visCount++;
        }

        if (visCount === 0 || maxNx === 0 || maxNy === 0) return null;

        u32[0] = visCount >>> 0;
        u32[1] = cells >>> 0;
        u32[2] = swapped ? 1 : 0;
        u32[3] = isSplitMode0 ? 1 : 0;

        const byteLen = (4 + visCount * 12) * 4;
        const alignedBytes = Math.max(64, (byteLen + 15) & ~15);
        if (!this.areaDispatchBuffer || this.areaDispatchBuffer.size < alignedBytes) {
            const growBytes = this.areaDispatchBuffer
                ? Math.max(alignedBytes, Math.ceil((this.areaDispatchBuffer.size * 1.5) / 16) * 16)
                : alignedBytes;
            this.areaDispatchBuffer?.destroy();
            this.areaDispatchBuffer = this.device.createBuffer({
                label: 'ComputeRasterizer_AreaDispatch_U32',
                size: growBytes,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            this.areaBindGroup = null;
        }
        this.device.queue.writeBuffer(
            this.areaDispatchBuffer,
            0,
            this.areaDispatchScratch,
            0,
            byteLen
        );
        return [maxNx, maxNy, visCount];
    }

    private getOrCreateAreaBindGroup(globalFilterBuf: GPUBuffer): GPUBindGroup {
        this.ensureAreaPipelines();
        if (this.areaBindGroup && this.areaBindGroupFilterBuf === globalFilterBuf) {
            return this.areaBindGroup;
        }
        this.areaBindGroup = this.device.createBindGroup({
            layout: this.areaBindGroupLayout!,
            entries: [
                bgEntry(0, this.uniformBuffer!, UNIFORM_BINDING_SIZE),
                bgEntry(1, this.areaDispatchBuffer!),
                bgEntry(2, this.areaCellsBuffer!),
                bgEntry(3, this.accumBuffer!),
                bgEntry(4, globalFilterBuf, GLOBAL_FILTER_UNIFORM_BYTES),
            ],
        });
        this.areaBindGroupFilterBuf = globalFilterBuf;
        return this.areaBindGroup;
    }

    private encodeAutoExposurePass(
        encoder: GPUCommandEncoder,
        camKey: string,
        tileStore: TileGpuStore,
        fluxToU32Scale: number,
        linearPalette: boolean,
        hasContent: boolean
    ): void {
        const dev = this.device;
        const accum = this.accumBuffer;
        const blur = this.autoExpBlurBuffer;
        const state = this.autoExpStateBuffer;
        if (!dev || !accum || !blur || !state) return;

        if (!this.autoExpPipelines) {
            this.autoExpBindGroupLayout = dev.createBindGroupLayout({
                entries: [compBglEntry(0), compBglEntry(1, 'storage'), compBglEntry(2, 'storage')],
            });
            const mod = dev.createShaderModule({
                code: /* wgsl */ `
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
`,
            });
            const layout = dev.createPipelineLayout({
                bindGroupLayouts: [this.autoExpBindGroupLayout],
            });
            this.autoExpPipelines = (
                ['ae_box4', 'ae_blur7', 'ae_hist', 'ae_solve'] as const
            ).map((ep) =>
                dev.createComputePipeline({ layout, compute: { module: mod, entryPoint: ep } })
            );
        }
        if (!this.autoExpBindGroup) {
            this.autoExpBindGroup = dev.createBindGroup({
                layout: this.autoExpBindGroupLayout!,
                entries: [bgEntry(0, accum), bgEntry(1, blur), bgEntry(2, state)],
            });
        }

        const screenW = this.width;
        const screenH = this.height;
        const maxPx = this.maxAccumPixels;
        const bw = Math.max(1, Math.ceil(screenW / 4));
        const bh = Math.max(1, Math.ceil(screenH / 4));
        const nWgX = Math.ceil(bw / 16);
        const nWgY = Math.ceil(bh / 16);
        const st = tileStore.opticalTone?.arcsinhStretch;
        const stationary =
            this.autoExpSolved && hasContent && camKey === this.autoExpCamKey ? 1 : 0;
        if (hasContent) this.autoExpCamKey = camKey;

        const u32 = this.autoExpParamsU32;
        const f32 = this.autoExpParamsF32;
        u32[0] = bw >>> 0;
        u32[1] = bh >>> 0;
        u32[2] = (nWgX * nWgY) >>> 0;
        u32[3] = stationary;
        f32[4] = st?.blackPoint ?? 0.8;
        f32[5] = st?.whiteRange ?? 4.0;
        f32[6] = st?.peakWeight ?? 0.6;
        f32[7] = st?.stretchK ?? 0.4;
        f32[8] = st?.maxK ?? 60.0;
        f32[9] = 1.0 / Math.max(1.0, fluxToU32Scale);
        u32[12] = screenW >>> 0;
        u32[13] = screenH >>> 0;
        u32[14] = maxPx >>> 0;
        u32[15] = linearPalette ? 1 : 0;

        dev.queue.writeBuffer(state, 8 * 4, this.autoExpParamsBuf, 0, 16 * 4);
        encoder.clearBuffer(state, 32 * 4, (1024 + 1024 + 4) * 4);

        const histWorkgroups = Math.max(
            1,
            Math.ceil(Math.max(bw * bh, Math.ceil(screenW / 3) * Math.ceil(screenH / 3)) / 256)
        );
        const pipes = this.autoExpPipelines;

        const pass = encoder.beginComputePass();
        pass.setBindGroup(0, this.autoExpBindGroup);
        pass.setPipeline(pipes[0]);
        pass.dispatchWorkgroups(nWgX, nWgY, 1);
        pass.setPipeline(pipes[1]);
        pass.dispatchWorkgroups(nWgX, nWgY, 1);
        pass.setPipeline(pipes[2]);
        pass.dispatchWorkgroups(histWorkgroups, 1, 1);
        pass.setPipeline(pipes[3]);
        pass.dispatchWorkgroups(1, 1, 1);
        pass.end();
        if (hasContent) this.autoExpSolved = true;
    }
}
