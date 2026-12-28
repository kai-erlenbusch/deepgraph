import type { ResolvedMode2AreaData } from '../PMTilesClient.ts';
import {
    buildGlobalFilterUniformsAndLassoWGSL,
    buildSharedFilterWGSL,
    FilterGpuResources,
    GLOBAL_FILTER_UNIFORM_BYTES,
    hasNonGeoFilterClauses,
    SLOT_MASK_ROWS_PER_SLICE,
    SLOT_MASK_SLICE_BYTES,
    type AxisProjectionContext,
} from './FilterGpuResources.ts';
import type { Camera2D, Renderer } from './Renderer.ts';
import {
    computeRtcAxis,
    resolveBackgroundRgb,
    smoothstep01 as smoothstepCpu,
    type AnyColorScaleName,
    type InternalAxisConfig,
    type TileGpuStore,
} from './TileGpuStore.ts';

type SplatEntry = 'main' | 'main_unselected' | 'main_selected';

const SLOT_UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment is 256 bytes
const UNIFORM_BINDING_SIZE = 256; // 64 x 4-byte scalars (16-byte aligned, exact 256-byte slot stride)
const PALETTE_UNIFORM_BYTES = 100 * 4; // 64 categorical + 16 custom stops + vec4 stopCount + 3xvec4 optical tone + vec4 bgColor = 400 B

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
// interval-gated at 1,048,576u (1,048,576 * 4,095 = 4,293,918,720 < 2^32, preserving 18,724 stars/px capacity with zero carry)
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
    private areaPipeline: GPUComputePipeline | null = null;
    private areaCellsBuffer: GPUBuffer | null = null;
    private areaDispatchBuffer: GPUBuffer | null = null;
    private areaBindGroup: GPUBindGroup | null = null;
    private areaBindGroupFilterBuf: GPUBuffer | null = null;
    private activeAreaData: ResolvedMode2AreaData | null = null;
    private areaDispatchScratch = new ArrayBuffer(16384);
    private areaDispatchU32 = new Uint32Array(this.areaDispatchScratch);
    private areaDispatchF32 = new Float32Array(this.areaDispatchScratch);

    private width = 0;
    private height = 0;
    private maxAccumPixels = 0;
    private lastUploadedBgKey = '';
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

    private ensureScreenBuffers(): void {
        if (
            !this.uniformBuffer ||
            !this.paletteBuffer ||
            !this.filterResources ||
            !this.filterResources.globalFilterBuffer
        ) {
            return;
        }
        const canvas = this.rendererWrapper.canvas;
        const w = Math.max(1, canvas.width);
        const h = Math.max(1, canvas.height);

        const maxBind = this.maxAccumBytes();
        const requestedBytes = w * h * 8;
        if (w === this.width && h === this.height && this.accumBuffer && this.resolveBindGroup) {
            return;
        }

        this.width = w;
        this.height = h;

        if (this.accumBuffer) {
            this.accumBuffer.destroy();
            this.accumBuffer = null;
        }

        const alignedMaxBind = Math.floor(Number(maxBind) / 8) * 8;
        const safeBytes = Math.max(16, Math.min(alignedMaxBind, requestedBytes));
        this.maxAccumPixels = Math.floor(safeBytes / 8);

        this.accumBuffer = this.device.createBuffer({
            label: 'ComputeRasterizer_AccumBuffer_2xU32',
            size: safeBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });

        for (let i = 0; i < this.maxSlots; i++) {
            this.slotBindGroups[i] = null;
        }
        this.areaBindGroup = null;

        this.resolveBindGroup = this.device.createBindGroup({
            layout: this.resolveBindGroupLayout,
            entries: [
                {
                    binding: 0,
                    resource: {
                        buffer: this.uniformBuffer,
                        offset: 0,
                        size: UNIFORM_BINDING_SIZE,
                    },
                },
                {
                    binding: 1,
                    resource: {
                        buffer: this.accumBuffer,
                    },
                },
                {
                    binding: 2,
                    resource: {
                        buffer: this.filterResources.globalFilterBuffer,
                    },
                },
                {
                    binding: 3,
                    resource: {
                        buffer: this.paletteBuffer,
                    },
                },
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
        if (this.accumBuffer && this.paletteBuffer && this.filterResources?.globalFilterBuffer) {
            this.resolveBindGroup = this.device.createBindGroup({
                layout: this.resolveBindGroupLayout,
                entries: [
                    {
                        binding: 0,
                        resource: {
                            buffer: this.uniformBuffer,
                            offset: 0,
                            size: UNIFORM_BINDING_SIZE,
                        },
                    },
                    { binding: 1, resource: { buffer: this.accumBuffer } },
                    { binding: 2, resource: { buffer: this.filterResources.globalFilterBuffer } },
                    { binding: 3, resource: { buffer: this.paletteBuffer } },
                ],
            });
        }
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
};
`;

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
    if (scaleId == 1u) {
        return ramp5(t,
            vec3<f32>(0.050, 0.030, 0.528),
            vec3<f32>(0.494, 0.012, 0.658),
            vec3<f32>(0.798, 0.280, 0.470),
            vec3<f32>(0.973, 0.580, 0.254),
            vec3<f32>(0.940, 0.975, 0.131));
    }
    if (scaleId == 2u) {
        return ramp5(t,
            vec3<f32>(0.001, 0.000, 0.014),
            vec3<f32>(0.316, 0.071, 0.485),
            vec3<f32>(0.716, 0.215, 0.475),
            vec3<f32>(0.987, 0.535, 0.382),
            vec3<f32>(0.987, 0.991, 0.750));
    }
    if (scaleId == 3u) {
        return ramp5(t,
            vec3<f32>(0.001, 0.000, 0.014),
            vec3<f32>(0.341, 0.062, 0.429),
            vec3<f32>(0.735, 0.216, 0.330),
            vec3<f32>(0.978, 0.557, 0.035),
            vec3<f32>(0.988, 0.998, 0.645));
    }
    if (scaleId == 4u) {
        return ramp5(t,
            vec3<f32>(0.035, 0.188, 0.420),
            vec3<f32>(0.259, 0.573, 0.776),
            vec3<f32>(0.965, 0.965, 0.965),
            vec3<f32>(0.937, 0.396, 0.282),
            vec3<f32>(0.502, 0.000, 0.149));
    }
    if (scaleId == 5u) {
        return ramp5(t,
            vec3<f32>(0.230, 0.299, 0.754),
            vec3<f32>(0.553, 0.690, 0.996),
            vec3<f32>(0.865, 0.865, 0.865),
            vec3<f32>(0.957, 0.604, 0.482),
            vec3<f32>(0.706, 0.016, 0.150));
    }
    if (scaleId == 6u) {
        return ramp5(t,
            vec3<f32>(0.050, 0.050, 0.650),
            vec3<f32>(0.000, 0.650, 0.950),
            vec3<f32>(0.350, 0.900, 0.350),
            vec3<f32>(0.980, 0.750, 0.050),
            vec3<f32>(0.800, 0.050, 0.050));
    }
    if (scaleId == 7u) {
        // Canonical Turbo polynomial (Anton Mikhailov, Apache-2.0)
        let x = clamp(t, 0.0, 1.0);
        let v4 = vec4<f32>(1.0, x, x * x, x * x * x);
        let v2 = v4.zw * v4.z;
        return clamp(vec3<f32>(
            dot(v4, vec4<f32>(0.13572138, 4.61539260, -42.66032258, 132.13108234)) + dot(v2, vec2<f32>(-152.94239396, 59.28637943)),
            dot(v4, vec4<f32>(0.09140261, 2.19418839, 4.84296658, -14.18503333)) + dot(v2, vec2<f32>(4.27729857, 2.82956604)),
            dot(v4, vec4<f32>(0.10667330, 12.64194608, -60.58204836, 110.36276771)) + dot(v2, vec2<f32>(-89.90310912, 27.34824973))
        ), vec3<f32>(0.0), vec3<f32>(1.0));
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
    return ramp5(t,
        vec3<f32>(0.267, 0.005, 0.329),
        vec3<f32>(0.230, 0.322, 0.546),
        vec3<f32>(0.128, 0.567, 0.551),
        vec3<f32>(0.369, 0.789, 0.383),
        vec3<f32>(0.993, 0.906, 0.144));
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

fn pcg_hash(v_in: u32) -> f32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    let res = (word >> 22u) ^ word;
    return f32(res) / 4294967295.0;
}

fn project_non_spatial_rtc(
    val: f32,
    domMin: f32,
    domMax: f32,
    rtcAnchor: f32,
    rtcScale: f32,
    isLiteral: bool
) -> f32 {
    let effVal = select(
        clamp(val, min(domMin, domMax), max(domMin, domMax)),
        val,
        isLiteral
    );
    if (rtcScale == 0.0) {
        return rtcAnchor;
    }
    return (effVal - rtcAnchor) * rtcScale;
}

${sharedColormapWGSL}

fn eval_color(rawVal: f32, globalX: f32, globalY: f32) -> vec3<f32> {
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
    if (isXSpatial) {
        relWorldX = u.rtcBaseX + select(subX, subY, xIsY16) * u.rtcStepX;
    } else {
        if (!hasXBuf) {
            return;
        }
        let xv = xBuf[i];
        if (!(xv == xv)) {
            return;
        }
        relWorldX = project_non_spatial_rtc(
            xv,
            u.xDomMin,
            u.xDomMax,
            u.rtcBaseX,
            u.rtcStepX,
            isXLiteral
        );
    }

    var fromTopY = 0.0;
    if (isYSpatial) {
        fromTopY = u.rtcBaseY + select(subY, subX, yIsX16) * u.rtcStepY;
    } else {
        if (!hasYBuf) {
            return;
        }
        let yv = yBuf[i];
        if (!(yv == yv)) {
            return;
        }
        fromTopY = project_non_spatial_rtc(
            yv,
            u.yDomMin,
            u.yDomMax,
            u.rtcBaseY,
            u.rtcStepY,
            isYLiteral
        );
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
        if (prevIsXSpatial) {
            prevRelX = u.prevRtcBaseX + select(subX, subY, prevXIsY16) * u.prevRtcStepX;
        } else {
            if (!hasPrevXBuf) {
                return;
            }
            let pxv = prevXBuf[i];
            if (!(pxv == pxv)) {
                return;
            }
            prevRelX = project_non_spatial_rtc(
                pxv,
                u.prevXDomMin,
                u.prevXDomMax,
                u.prevRtcBaseX,
                u.prevRtcStepX,
                prevIsXLiteral
            );
        }

        var prevFromTopY = 0.0;
        if (prevIsYSpatial) {
            prevFromTopY = u.prevRtcBaseY + select(subY, subX, prevYIsX16) * u.prevRtcStepY;
        } else {
            if (!hasPrevYBuf) {
                return;
            }
            let pyv = prevYBuf[i];
            if (!(pyv == pyv)) {
                return;
            }
            prevFromTopY = project_non_spatial_rtc(
                pyv,
                u.prevYDomMin,
                u.prevYDomMax,
                u.prevRtcBaseY,
                u.prevRtcStepY,
                prevIsYLiteral
            );
        }

        relWorldX = mix(prevRelX, relWorldX, u.transitionT);
        fromTopY = mix(prevFromTopY, fromTopY, u.transitionT);
    }

    let ndcX = relWorldX * u.invCamSpanX;
    let ndcY = fromTopY * u.invCamSpanY;
    let inScreen = (ndcX >= 0.0 && ndcX < 1.0 && ndcY >= 0.0 && ndcY < 1.0);
    if (!inScreen) {
        return;
    }

    let fx = ndcX * f32(u.screenWidth);
    let fy = ndcY * f32(u.screenHeight);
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
    if (u.mode == 1u && !isCatMode && colorSrc == 0u && hasColorBuf && !(colorVal == colorVal)) {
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

${sharedColormapWGSL}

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
    if (mute) {
        let luma = dot(meanRgb, vec3<f32>(0.299, 0.587, 0.114));
        meanRgb = mix(vec3<f32>(luma), meanRgb, 0.35);
    }
    let expScale = max(0.05, u.resolvedExposure);
    if (isDiscShape) {
        let rawDiscAlpha = clamp(count, 0.0, 1.0) * select(1.0, clamp(u.resolvedPointOpacity, 0.02, 1.0), u.resolvedPointOpacity >= 0.0);
        let discAlpha = select(rawDiscAlpha, rawDiscAlpha * opMul, mute);
        let discGain = select(1.0, 0.92, isLightBg) * expScale;
        let discCol = clamp(meanRgb * discGain, vec3<f32>(0.0), vec3<f32>(1.0));
        return vec4<f32>(discCol, discAlpha);
    }
    let refCount = max(1.05, u.mode1RefCount);
    let logT = clamp(log2(1.0 + count) / log2(1.0 + refCount), 0.0, 1.0);
    let opScale = select(1.0, clamp(u.resolvedPointOpacity * 2.5, 0.05, 2.5), u.resolvedPointOpacity >= 0.0);
    if (isLightBg) {
        let rawCovL = clamp(count * 1.15 * opScale, 0.0, 1.0) * mix(0.45, 0.96, logT);
        let covL = select(rawCovL, rawCovL * opMul, mute);
        let inkCol = clamp(meanRgb * mix(0.95, 0.72, logT) * expScale, vec3<f32>(0.0), vec3<f32>(1.0));
        return vec4<f32>(inkCol, covL);
    }
    let rawCov = clamp(count * 1.25 * opScale, 0.0, 1.0);
    let cov = select(rawCov, rawCov * opMul, mute);
    let brightness = mix(0.44, 1.06, logT) * expScale;
    let litCol = clamp(meanRgb * brightness, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(litCol, cov);
}

@fragment
fn fs_main(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
    let px = min(u32(fragCoord.x), u.screenWidth - 1u);
    let py = min(u32(fragCoord.y), u.screenHeight - 1u);
    let idx = py * u.screenWidth + px;

    let isLightBg = (u.extraFlags & 1u) != 0u;
    let isDiscShape = (u.extraFlags & 8u) != 0u;
    let bg = palette.bgColor.rgb;
    if (idx >= u.maxAccumPixels) {
        return vec4<f32>(bg, 1.0);
    }

    let base2 = idx * 2u;
    let w0 = accumBuf[base2];
    let w1 = accumBuf[base2 + 1u];

    // Mode 1 Resolve (Categorical & Generic Numeric Log-Density — D10 + v0.1.1 Pushback #11 + Priority 2 Crisp Discs):
    if (u.mode == 1u) {
        let m1 = eval_mode1_lit_and_cov(w0, w1, isLightBg, isDiscShape, false, 1.0);
        if (m1.w < 0.0) {
            return vec4<f32>(bg, 1.0);
        }
        return vec4<f32>(mix(bg, m1.rgb, m1.w), 1.0);
    }

    if (w0 == 0u && w1 == 0u) {
        return vec4<f32>(bg, 1.0);
    }

    // Mode 2: Per-Pixel Unbiased Mean Field Resolve (12-bit unclamped archive range -> active color domain)
    if (u.mode == 2u) {
        if (w1 == 0u) {
            return vec4<f32>(bg, 1.0);
        }
        let meanEnc = f32(w0) / (f32(w1) * 4095.0);
        let meanVal = u.overviewContrastT + meanEnc * u.deepHighlightT;
        let rawCSpan = u.colorMax - u.colorMin;
        let cSpan = select(rawCSpan, 1e-6, abs(rawCSpan) < 1e-6);
        var meanT = clamp((meanVal - u.colorMin) / cSpan, 0.0, 1.0);
        if ((u.extraFlags & 2u) != 0u) {
            meanT = 1.0 - meanT;
        }
        let scaleId = (u.flags >> 8u) & 15u;
        let col = eval_ramp(meanT, scaleId);
        let coverage = smoothstep(0.0, 2.5, f32(w1) * 0.125);
        return vec4<f32>(mix(bg, col, coverage), 1.0);
    }

    // Mode 0: 16-bit Optical RGB Resolve (scale 1024.0 — additive RGB bloom)
    let r = f32(min(w0 & 0xFFFFu, 1024u)) / 1024.0;
    let g = f32(min(w0 >> 16u, 1024u)) / 1024.0;
    let b = f32(min(w1 & 0xFFFFu, 1024u)) / 1024.0;
    let rgb = vec3<f32>(r, g, b);

    if (isLightBg) {
        let lum = clamp(max(r, max(g, b)), 0.0, 1.0);
        return vec4<f32>(mix(bg, clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), lum), 1.0);
    }

    return vec4<f32>(clamp(bg + rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// Pass 1 of 2-pass context dim (unselectedOpacity > 0 in Mode 0 / Mode 1):
// Resolves unselected background points desaturated at unselectedOpacity over opaque bg.
@fragment
fn fs_dim_bg(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
    let px = min(u32(fragCoord.x), u.screenWidth - 1u);
    let py = min(u32(fragCoord.y), u.screenHeight - 1u);
    let idx = py * u.screenWidth + px;
    let isLightBg = (u.extraFlags & 1u) != 0u;
    let isDiscShape = (u.extraFlags & 8u) != 0u;
    let bg = palette.bgColor.rgb;
    let dimOp = clamp(filterStyle.styleParams.x, 0.0, 1.0);

    if (idx >= u.maxAccumPixels || dimOp <= 0.0) {
        return vec4<f32>(bg, 1.0);
    }
    let base2 = idx * 2u;
    let w0 = accumBuf[base2];
    let w1 = accumBuf[base2 + 1u];
    if (w0 == 0u && w1 == 0u) {
        return vec4<f32>(bg, 1.0);
    }

    if (u.mode == 1u) {
        let m1 = eval_mode1_lit_and_cov(w0, w1, isLightBg, isDiscShape, true, dimOp);
        if (m1.w < 0.0) {
            return vec4<f32>(bg, 1.0);
        }
        return vec4<f32>(mix(bg, m1.rgb, m1.w), 1.0);
    }

    let r = f32(min(w0 & 0xFFFFu, 1024u)) / 1024.0;
    let g = f32(min(w0 >> 16u, 1024u)) / 1024.0;
    let b = f32(min(w1 & 0xFFFFu, 1024u)) / 1024.0;
    let rgb = vec3<f32>(r, g, b);
    let luma = dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
    let mutedOpt = mix(vec3<f32>(luma), rgb, 0.35);
    if (isLightBg) {
        let lum = clamp(max(r, max(g, b)), 0.0, 1.0) * dimOp;
        return vec4<f32>(mix(bg, clamp(mutedOpt, vec3<f32>(0.0), vec3<f32>(1.0)), lum), 1.0);
    }
    return vec4<f32>(clamp(bg + mutedOpt * dimOp, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// Pass 2 of 2-pass context dim: Premultiplied-alpha foreground resolve (one / one-minus-src-alpha).
// Outputs vec4(0.0) on empty pixels so Pass 1's dimmed context cloud is preserved with zero halos.
@fragment
fn fs_fg_overlay(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
    let px = min(u32(fragCoord.x), u.screenWidth - 1u);
    let py = min(u32(fragCoord.y), u.screenHeight - 1u);
    let idx = py * u.screenWidth + px;
    if (idx >= u.maxAccumPixels) {
        return vec4<f32>(0.0);
    }
    let base2 = idx * 2u;
    let w0 = accumBuf[base2];
    let w1 = accumBuf[base2 + 1u];
    if (w0 == 0u && w1 == 0u) {
        return vec4<f32>(0.0);
    }
    let isLightBg = (u.extraFlags & 1u) != 0u;
    let isDiscShape = (u.extraFlags & 8u) != 0u;

    if (u.mode == 1u) {
        let m1 = eval_mode1_lit_and_cov(w0, w1, isLightBg, isDiscShape, false, 1.0);
        if (m1.w < 0.0) {
            return vec4<f32>(0.0);
        }
        return vec4<f32>(m1.rgb * m1.w, m1.w);
    }

    if (u.mode == 2u) {
        if (w1 == 0u) {
            return vec4<f32>(0.0);
        }
        let meanEnc = f32(w0) / (f32(w1) * 4095.0);
        let meanVal = u.overviewContrastT + meanEnc * u.deepHighlightT;
        let rawCSpan = u.colorMax - u.colorMin;
        let cSpan = select(rawCSpan, 1e-6, abs(rawCSpan) < 1e-6);
        var meanT = clamp((meanVal - u.colorMin) / cSpan, 0.0, 1.0);
        if ((u.extraFlags & 2u) != 0u) {
            meanT = 1.0 - meanT;
        }
        let col = eval_ramp(meanT, (u.flags >> 8u) & 15u);
        let coverage = smoothstep(0.0, 2.5, f32(w1) * 0.125);
        return vec4<f32>(col * coverage, coverage);
    }

    let r = f32(min(w0 & 0xFFFFu, 1024u)) / 1024.0;
    let g = f32(min(w0 >> 16u, 1024u)) / 1024.0;
    let b = f32(min(w1 & 0xFFFFu, 1024u)) / 1024.0;
    let clampedRgb = clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
    if (isLightBg) {
        let lum = clamp(max(r, max(g, b)), 0.0, 1.0);
        return vec4<f32>(clampedRgb * lum, lum);
    }
    return vec4<f32>(clampedRgb, 0.0);
}
`;

        // 5 uniform buffers (0, 6, 10, 11, 12; 3 dynamic <= 8) and 8 storage buffers (1..5, 7..9 <= 8) <= universal WebGPU baseline!
        this.computeBindGroupLayout = this.device.createBindGroupLayout({
            label: 'ComputeRasterizer_ComputeBGL',
            entries: [
                {
                    binding: 0,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: UNIFORM_BINDING_SIZE },
                },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: PALETTE_UNIFORM_BYTES } },
                { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                {
                    binding: 10,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: 'uniform', minBindingSize: GLOBAL_FILTER_UNIFORM_BYTES },
                },
                {
                    binding: 11,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: SLOT_MASK_SLICE_BYTES },
                },
                {
                    binding: 12,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: SLOT_MASK_SLICE_BYTES },
                },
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
                {
                    binding: 0,
                    visibility: GPUShaderStage.FRAGMENT,
                    buffer: { type: 'uniform', minBindingSize: UNIFORM_BINDING_SIZE },
                },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
                {
                    binding: 2,
                    visibility: GPUShaderStage.FRAGMENT,
                    buffer: { type: 'uniform', minBindingSize: GLOBAL_FILTER_UNIFORM_BYTES },
                },
                {
                    binding: 3,
                    visibility: GPUShaderStage.FRAGMENT,
                    buffer: { type: 'uniform', minBindingSize: PALETTE_UNIFORM_BYTES },
                },
            ],
        });

        const resolveModule = this.device.createShaderModule({
            label: 'ComputeRasterizer_ResolveShader',
            code: resolveShaderCode,
        });

        const resolveLayout = this.device.createPipelineLayout({
            bindGroupLayouts: [this.resolveBindGroupLayout],
        });

        this.resolvePipeline = this.device.createRenderPipeline({
            label: 'ComputeRasterizer_ResolvePipeline',
            layout: resolveLayout,
            vertex: { module: resolveModule, entryPoint: 'vs_main' },
            fragment: {
                module: resolveModule,
                entryPoint: 'fs_main',
                targets: [{ format: this.canvasFormat }],
            },
            primitive: { topology: 'triangle-list' },
        });

        this.resolveDimBgPipeline = this.device.createRenderPipeline({
            label: 'ComputeRasterizer_ResolveDimBgPipeline',
            layout: resolveLayout,
            vertex: { module: resolveModule, entryPoint: 'vs_main' },
            fragment: {
                module: resolveModule,
                entryPoint: 'fs_dim_bg',
                targets: [{ format: this.canvasFormat }],
            },
            primitive: { topology: 'triangle-list' },
        });

        this.resolveFgOverlayPipeline = this.device.createRenderPipeline({
            label: 'ComputeRasterizer_ResolveFgOverlayPipeline',
            layout: resolveLayout,
            vertex: { module: resolveModule, entryPoint: 'vs_main' },
            fragment: {
                module: resolveModule,
                entryPoint: 'fs_fg_overlay',
                targets: [
                    {
                        format: this.canvasFormat,
                        blend: {
                            color: {
                                srcFactor: 'one',
                                dstFactor: 'one-minus-src-alpha',
                                operation: 'add',
                            },
                            alpha: {
                                srcFactor: 'one',
                                dstFactor: 'one-minus-src-alpha',
                                operation: 'add',
                            },
                        },
                    },
                ],
            },
            primitive: { topology: 'triangle-list' },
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

    public setAreaGridData(data: ResolvedMode2AreaData | null): void {
        if (this.disposed) return;
        if (!data || data.regions.length === 0 || data.cellsBuffer.byteLength === 0) {
            this.clearAreaGridData();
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

    private ensureAreaPipeline(): GPUComputePipeline {
        if (this.areaPipeline) return this.areaPipeline;

        // 2 uniform buffers (0, 4) and 3 storage buffers (1, 2, 3 <= 8 universal WebGPU limit)
        this.areaBindGroupLayout = this.device.createBindGroupLayout({
            label: 'ComputeRasterizer_AreaBGL',
            entries: [
                {
                    binding: 0,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: 'uniform', minBindingSize: UNIFORM_BINDING_SIZE },
                },
                {
                    binding: 1,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: 'read-only-storage' },
                },
                {
                    binding: 2,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: 'read-only-storage' },
                },
                {
                    binding: 3,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: 'storage' },
                },
                {
                    binding: 4,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: 'uniform', minBindingSize: GLOBAL_FILTER_UNIFORM_BYTES },
                },
            ],
        });

        const areaShaderCode = /* wgsl */ `
${SHARED_SLOT_UNIFORM_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> u: SlotUniforms;
@group(0) @binding(1) var<storage, read> areaDispatch: array<u32>;
@group(0) @binding(2) var<storage, read> areaCells: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> accumBuf: array<atomic<u32>>;
${buildGlobalFilterUniformsAndLassoWGSL(4)}

${SHARED_SPLATTING_MEAN_WGSL}

@compute @workgroup_size(16, 16, 1)
fn area_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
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

    let activeFilterFlags = filterU.header.x;
    if ((activeFilterFlags & 1u) != 0u) {
        if ((activeFilterFlags & 4u) != 0u) {
            if (relWorldX < filterU.rectRelBounds.x || relWorldX > filterU.rectRelBounds.y ||
                fromTopY < filterU.rectRelBounds.z || fromTopY > filterU.rectRelBounds.w) {
                return;
            }
        }
        if ((activeFilterFlags & 8u) != 0u) {
            if (relWorldX < filterU.lassoRelAabb.x || relWorldX > filterU.lassoRelAabb.y ||
                fromTopY < filterU.lassoRelAabb.z || fromTopY > filterU.lassoRelAabb.w) {
                return;
            }
            if (!eval_lasso_contains(relWorldX, fromTopY, filterU.header.y)) {
                return;
            }
        }
    }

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
    let c00 = areaCells[cellBase + y0 * C + x0];
    let c10 = areaCells[cellBase + y0 * C + x1];
    let c01 = areaCells[cellBase + y1 * C + x0];
    let c11 = areaCells[cellBase + y1 * C + x1];

    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;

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
`;

        const areaModule = this.device.createShaderModule({
            label: 'ComputeRasterizer_AreaShader',
            code: areaShaderCode,
        });
        const areaLayout = this.device.createPipelineLayout({
            bindGroupLayouts: [this.areaBindGroupLayout],
        });
        this.areaPipeline = this.device.createComputePipeline({
            label: 'ComputeRasterizer_AreaPipeline',
            layout: areaLayout,
            compute: {
                module: areaModule,
                entryPoint: 'area_main',
            },
        });
        return this.areaPipeline;
    }

    private ensureAreaDispatchScratchWords(requiredWords: number): void {
        if (requiredWords <= this.areaDispatchU32.length) return;
        const nextBytes = Math.max(requiredWords * 4, this.areaDispatchScratch.byteLength * 2);
        this.areaDispatchScratch = new ArrayBuffer(nextBytes);
        this.areaDispatchU32 = new Uint32Array(this.areaDispatchScratch);
        this.areaDispatchF32 = new Float32Array(this.areaDispatchScratch);
    }

    private prepareMode2AreaDispatch(
        xAxis: InternalAxisConfig,
        yAxis: InternalAxisConfig,
        camLeft: number,
        camTop: number,
        invCamSpanX: number,
        invCamSpanY: number,
        kernelRadius: number
    ): [number, number, number] | null {
        const data = this.activeAreaData;
        if (!data || !this.areaCellsBuffer || data.regions.length === 0) return null;

        const swapped = xAxis.field === 'y_u16';
        const xDomSpan = Math.abs(xAxis.domain[1] - xAxis.domain[0]) < 1e-12 ? 1.0 : xAxis.domain[1] - xAxis.domain[0];
        const xWorldScale = (xAxis.range[1] - xAxis.range[0]) / xDomSpan;
        const yDomSpan = Math.abs(yAxis.domain[1] - yAxis.domain[0]) < 1e-12 ? 1.0 : yAxis.domain[1] - yAxis.domain[0];
        const yWorldScale = (yAxis.range[1] - yAxis.range[0]) / yDomSpan;
        const edgePx = (s: number, lim: number) => Math.max(0, Math.min(lim, Math.ceil(s - 0.5)));

        const wKernel =
            (kernelRadius >= 2.5 ? 15.0 : kernelRadius >= 1.5 ? 11.0 : kernelRadius >= 0.5 ? 7.0 : 3.0) *
            8.0;
        const cells = data.cells;

        this.ensureAreaDispatchScratchWords(4 + data.regions.length * 12);
        const u32 = this.areaDispatchU32;
        const f32 = this.areaDispatchF32;
        let visCount = 0;
        let maxNx = 0;
        let maxNy = 0;

        for (let i = 0; i < data.regions.length; i++) {
            const reg = data.regions[i];
            const xn0 = swapped ? reg.normY0 : reg.normX0;
            const xn1 = swapped ? reg.normY1 : reg.normX1;
            const yn0 = swapped ? reg.normX0 : reg.normY0;
            const yn1 = swapped ? reg.normX1 : reg.normY1;

            const sxA = (xAxis.range[0] + (xn0 - xAxis.domain[0]) * xWorldScale - camLeft) * invCamSpanX * this.width;
            const sxB = (xAxis.range[0] + (xn1 - xAxis.domain[0]) * xWorldScale - camLeft) * invCamSpanX * this.width;
            const syA = (camTop - (yAxis.range[0] + (yn0 - yAxis.domain[0]) * yWorldScale)) * invCamSpanY * this.height;
            const syB = (camTop - (yAxis.range[0] + (yn1 - yAxis.domain[0]) * yWorldScale)) * invCamSpanY * this.height;

            const pxStart = edgePx(Math.min(sxA, sxB), this.width);
            const pxEnd = edgePx(Math.max(sxA, sxB), this.width);
            const pyStart = edgePx(Math.min(syA, syB), this.height);
            const pyEnd = edgePx(Math.max(syA, syB), this.height);
            if (pxStart >= pxEnd || pyStart >= pyEnd) continue;

            const tileScale = 0.5 ** reg.z;
            const rtcX = computeRtcAxis(xAxis, reg.tx * tileScale, reg.ty * tileScale, tileScale, false, camLeft);
            const rtcY = computeRtcAxis(yAxis, reg.tx * tileScale, reg.ty * tileScale, tileScale, true, camTop);
            if (Math.abs(rtcX.step) < 1e-30 || Math.abs(rtcY.step) < 1e-30) continue;

            const cellWpx = Math.abs(rtcX.step * invCamSpanX * this.width) / cells;
            const cellHpx = Math.abs(rtcY.step * invCamSpanY * this.height) / cells;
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
            f32[rBase + 9] = wKernel / Math.max(1.0, cellWpx * cellHpx);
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
        u32[3] = 0;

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
        this.device.queue.writeBuffer(this.areaDispatchBuffer, 0, this.areaDispatchScratch, 0, byteLen);
        return [maxNx, maxNy, visCount];
    }

    private getOrCreateAreaBindGroup(globalFilterBuf: GPUBuffer): GPUBindGroup {
        this.ensureAreaPipeline();
        if (this.areaBindGroup && this.areaBindGroupFilterBuf === globalFilterBuf) {
            return this.areaBindGroup;
        }
        this.areaBindGroup = this.device.createBindGroup({
            layout: this.areaBindGroupLayout!,
            entries: [
                {
                    binding: 0,
                    resource: {
                        buffer: this.uniformBuffer!,
                        offset: 0,
                        size: UNIFORM_BINDING_SIZE,
                    },
                },
                { binding: 1, resource: { buffer: this.areaDispatchBuffer! } },
                { binding: 2, resource: { buffer: this.areaCellsBuffer! } },
                { binding: 3, resource: { buffer: this.accumBuffer! } },
                {
                    binding: 4,
                    resource: {
                        buffer: globalFilterBuf,
                        offset: 0,
                        size: GLOBAL_FILTER_UNIFORM_BYTES,
                    },
                },
            ],
        });
        this.areaBindGroupFilterBuf = globalFilterBuf;
        return this.areaBindGroup;
    }

    private getScaleId(name: AnyColorScaleName | undefined, customStopCount: number): number {
        if (Array.isArray(name)) {
            return customStopCount >= 2 ? 8 : 0;
        }
        switch (name) {
            case 'plasma': return 1;
            case 'magma': return 2;
            case 'inferno': return 3;
            case 'rdbu': return 4;
            case 'coolwarm': return 5;
            case 'jet': return 6;
            case 'turbo': return 7;
            default: return 0; // viridis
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
                {
                    binding: 0,
                    resource: {
                        buffer: uniformBuf,
                        offset: 0,
                        size: UNIFORM_BINDING_SIZE,
                    },
                },
                { binding: 1, resource: { buffer: xyBuf } },
                { binding: 2, resource: { buffer: colorBuf } },
                { binding: 3, resource: { buffer: sizeBuf } },
                { binding: 4, resource: { buffer: xBuf } },
                { binding: 5, resource: { buffer: yBuf } },
                { binding: 6, resource: { buffer: this.paletteBuffer! } },
                { binding: 7, resource: { buffer: this.accumBuffer! } },
                { binding: 8, resource: { buffer: prevXBuf } },
                { binding: 9, resource: { buffer: prevYBuf } },
                {
                    binding: 10,
                    resource: {
                        buffer: globalFilterBuf,
                        offset: 0,
                        size: GLOBAL_FILTER_UNIFORM_BYTES,
                    },
                },
                {
                    binding: 11,
                    resource: {
                        buffer: maskBuf,
                        offset: 0,
                        size: SLOT_MASK_SLICE_BYTES,
                    },
                },
                {
                    binding: 12,
                    resource: {
                        buffer: egoMaskBuf,
                        offset: 0,
                        size: SLOT_MASK_SLICE_BYTES,
                    },
                },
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
        this.ensureScreenBuffers();
        if (
            !this.accumBuffer ||
            !this.resolveBindGroup ||
            !this.uniformBuffer ||
            !this.dummyStorageBuffer ||
            !this.filterResources
        ) {
            return false;
        }

        const [bgR, bgG, bgB] = resolveBackgroundRgb(
            tileStore.lightBackground,
            tileStore.backgroundColorHex
        );
        const bgKey = `${bgR},${bgG},${bgB}`;
        if ((tileStore.paletteDirty || bgKey !== this.lastUploadedBgKey) && this.paletteBuffer) {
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

            palF32[96] = bgR;
            palF32[97] = bgG;
            palF32[98] = bgB;
            palF32[99] = 1.0;

            this.device.queue.writeBuffer(this.paletteBuffer, 0, palBuf);
            this.lastUploadedBgKey = bgKey;
            tileStore.paletteDirty = false;
        }

        // Exact Float64 frustum edges
        const camLeft = camera.position.x + camera.left / camera.zoom;
        const camRight = camera.position.x + camera.right / camera.zoom;
        const camBottom = camera.position.y + camera.bottom / camera.zoom;
        const camTop = camera.position.y + camera.top / camera.zoom;
        const invCamSpanX = 1.0 / Math.max(1e-12, camRight - camLeft);
        const invCamSpanY = 1.0 / Math.max(1e-12, camTop - camBottom);

        const computeMode = tileStore.computeMode;
        const isOptical = computeMode === 0;
        const cfg = tileStore.currentConfig;
        const prevCfg = tileStore.previousConfig;

        const xAxis: InternalAxisConfig = cfg.x;
        const yAxis: InternalAxisConfig = cfg.y;
        const colorField = cfg.color.field;
        const sizeField = cfg.size.field;

        const isXSpatial = xAxis.field === 'x_u16' || xAxis.field === 'y_u16';
        const isYSpatial = yAxis.field === 'y_u16' || yAxis.field === 'x_u16';
        const isXLiteral = !isXSpatial && xAxis.transform === 'literal';
        const isYLiteral = !isYSpatial && yAxis.transform === 'literal';
        const xIsY16 = xAxis.field === 'y_u16';
        const yIsX16 = yAxis.field === 'x_u16';

        const isTransitioning = tileStore.isTransitioning;
        const prevIsXSpatial = prevCfg.x.field === 'x_u16' || prevCfg.x.field === 'y_u16';
        const prevIsYSpatial = prevCfg.y.field === 'y_u16' || prevCfg.y.field === 'x_u16';
        const prevIsXLiteral = !prevIsXSpatial && prevCfg.x.transform === 'literal';
        const prevIsYLiteral = !prevIsYSpatial && prevCfg.y.transform === 'literal';
        const prevXIsY16 = prevCfg.x.field === 'y_u16';
        const prevYIsX16 = prevCfg.y.field === 'x_u16';

        const dict = colorField ? tileStore.categoricalDictionaries[colorField] : undefined;
        const isCategorical = Boolean(dict && dict.length > 0);
        const dictLen = dict ? dict.length : 0;

        const colorSrc = colorField === 'x_u16' ? 1 : colorField === 'y_u16' ? 2 : 0;
        const sizeSrc = sizeField === 'x_u16' ? 1 : sizeField === 'y_u16' ? 2 : 0;
        const scaleId = this.getScaleId(cfg.color.range, tileStore.customColorStops.length);

        const flags =
            (isXSpatial ? 1 : 0) |
            (isYSpatial ? 2 : 0) |
            (isCategorical ? 4 : 0) |
            (scaleId << 8) |
            (xIsY16 ? 4096 : 0) |
            (yIsX16 ? 8192 : 0) |
            (colorSrc << 14) |
            (sizeSrc << 16);

        const isDiscShape = !isOptical && computeMode === 1 && tileStore.pointShape === 'disc';
        const extraFlags =
            ((tileStore.lightBackground ? 1 : 0) |
                (tileStore.invertColorScale ? 2 : 0) |
                (tileStore.hasZoomReveal ? 4 : 0) |
                (isDiscShape ? 8 : 0) |
                (isTransitioning ? 65536 : 0) |
                (prevIsXSpatial ? 131072 : 0) |
                (prevIsYSpatial ? 262144 : 0) |
                (prevXIsY16 ? 524288 : 0) |
                (prevYIsX16 ? 1048576 : 0) |
                (isXLiteral ? 1 << 21 : 0) |
                (isYLiteral ? 1 << 22 : 0) |
                (prevIsXLiteral ? 1 << 23 : 0) |
                (prevIsYLiteral ? 1 << 24 : 0)) >>>
            0;

        const globalTime = tileStore.globalTimeSec;
        const zoomT = Math.max(0.0, Math.min(1.0, this.rendererWrapper.zoomT));
        const logZoom = Math.max(0.0, this.rendererWrapper.logZoom);
        const bCutoff = tileStore.opticalIntensityCutoff;
        const dpr = this.rendererWrapper.dpr;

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

        const { useTwoPassDim } = this.filterResources.updateFrameUniforms(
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
            filterResources: this.filterResources,
            projCtx: resolvedProjCtx,
        });
        const pointSizeScale = isDiscShape ? rawPointSizeScale * discScale : rawPointSizeScale;
        const maxDiamCss = isDiscShape ? unscaledMaxDiamCss * discScale : unscaledMaxDiamCss;
        const maxPointDiameterPx = maxDiamCss * (isOptical ? opticalPxScale : dpr);

        // Populate Slot 0 header uniforms so Resolve Pass always reads active global uniforms at offset 0
        const writeCommonUniforms = (base: number) => {
            this.uniformF32[base + 0] = camLeft;
            this.uniformF32[base + 1] = camRight;
            this.uniformF32[base + 2] = camBottom;
            this.uniformF32[base + 3] = camTop;
            this.uniformU32[base + 4] = this.width;
            this.uniformU32[base + 5] = this.height;
            this.uniformU32[base + 6] = 0;
            this.uniformU32[base + 7] = computeMode;

            this.uniformF32[base + 12] = globalTime;
            this.uniformF32[base + 13] = zoomT;
            this.uniformF32[base + 14] = bCutoff;
            this.uniformF32[base + 15] = dpr;

            this.uniformF32[base + 16] = xAxis.domain[0];
            this.uniformF32[base + 17] = xAxis.domain[1];
            this.uniformF32[base + 18] = xAxis.range[0];
            this.uniformF32[base + 19] = xAxis.range[1];

            this.uniformF32[base + 20] = yAxis.domain[0];
            this.uniformF32[base + 21] = yAxis.domain[1];
            this.uniformF32[base + 22] = yAxis.range[0];
            this.uniformF32[base + 23] = yAxis.range[1];

            this.uniformF32[base + 24] = cfg.color.domain[0];
            this.uniformF32[base + 25] = cfg.color.domain[1];
            this.uniformF32[base + 26] = cfg.size.domain[0];
            this.uniformF32[base + 27] = cfg.size.domain[1];

            this.uniformF32[base + 28] = cfg.size.range[0];
            this.uniformF32[base + 29] = cfg.size.range[1];
            this.uniformU32[base + 30] = flags;
            this.uniformU32[base + 31] = dictLen;

            this.uniformF32[base + 32] = isOptical ? overviewContrastT : tileStore.mode2EncMin;
            this.uniformF32[base + 33] = isOptical ? deepHighlightT : tileStore.mode2EncSpan;
            this.uniformF32[base + 34] = tileStore.kernelRadius;
            this.uniformU32[base + 35] = extraFlags;

            this.uniformF32[base + 40] = invCamSpanX;
            this.uniformF32[base + 41] = invCamSpanY;
            this.uniformF32[base + 42] = tileStore.transitionT;
            this.uniformU32[base + 43] = this.maxAccumPixels;

            this.uniformF32[base + 44] = prevCfg.x.domain[0];
            this.uniformF32[base + 45] = prevCfg.x.domain[1];
            this.uniformF32[base + 46] = prevCfg.x.range[0];
            this.uniformF32[base + 47] = prevCfg.x.range[1];

            this.uniformF32[base + 48] = prevCfg.y.domain[0];
            this.uniformF32[base + 49] = prevCfg.y.domain[1];
            this.uniformF32[base + 50] = prevCfg.y.range[0];
            this.uniformF32[base + 51] = prevCfg.y.range[1];

            this.uniformF32[base + 56] = logZoom;
            this.uniformF32[base + 57] = pointSizeScale;
            this.uniformF32[base + 58] = zoomBalance;
            this.uniformF32[base + 59] = maxPointDiameterPx;

            this.uniformF32[base + 60] = resolvedPointOpacity;
            this.uniformF32[base + 61] = resolvedExposure;
            this.uniformF32[base + 62] = mode1RefCount;
            this.uniformU32[base + 63] = 0;
        };
        const globalFilterBuf = this.filterResources.globalFilterBuffer!;
        const activeUserMaskBuf = this.filterResources.getActiveUserMaskBuffer()!;
        const activeEgoMaskBuf = this.filterResources.getActiveEgoMaskBuffer()!;
        const chunkOversizeLeaves = this.filterResources.hasSlotBitmask;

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

        writeCommonUniforms(0);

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
                writeCommonUniforms(base);
                this.uniformU32[base + 35] = (extraFlags | slotBufFlags) >>> 0;
                this.uniformU32[base + 6] = chunkCount;
                this.uniformU32[base + 63] = rowBaseOffset;

                this.uniformF32[base + 8] = slotObj.tileOffsetX;
                this.uniformF32[base + 9] = slotObj.tileOffsetY;
                this.uniformF32[base + 10] = slotObj.tileScale;
                this.uniformF32[base + 11] = slotObj.spawnTime;

                this.uniformF32[base + 36] = rtcX.base;
                this.uniformF32[base + 37] = rtcX.step;
                this.uniformF32[base + 38] = rtcY.base;
                this.uniformF32[base + 39] = rtcY.step;

                if (prevRtcX && prevRtcY) {
                    this.uniformF32[base + 52] = prevRtcX.base;
                    this.uniformF32[base + 53] = prevRtcX.step;
                    this.uniformF32[base + 54] = prevRtcY.base;
                    this.uniformF32[base + 55] = prevRtcY.step;
                }

                activeSlots.push({
                    uniformSlot,
                    userMaskByteOffset: this.filterResources.getUserMaskDynamicOffset(
                        slotIdx,
                        chunkIdx
                    ),
                    egoMaskByteOffset: this.filterResources.getEgoMaskDynamicOffset(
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

        const isOrthoSpatialAxes =
            (xAxis.field === 'x_u16' && yAxis.field === 'y_u16') ||
            (xAxis.field === 'y_u16' && yAxis.field === 'x_u16');
        const isAreaMode2Eligible =
            computeMode === 2 &&
            !isOptical &&
            !isCategorical &&
            !useTwoPassDim &&
            isOrthoSpatialAxes &&
            !isTransitioning &&
            !tileStore.queuedAxes &&
            !tileStore.hasPendingLanesState &&
            !this.filterResources.hasSlotBitmask &&
            !hasNonGeoFilterClauses(this.filterResources.currentFilter);

        if (!isAreaMode2Eligible) {
            if (this.areaCellsBuffer || this.areaDispatchBuffer || this.activeAreaData) {
                this.clearAreaGridData();
            }
        }

        if (useTwoPassDim) {
            // Subpass 1: Splat !selected -> Resolve desaturated context cloud at `unselectedOpacity`
            encoder.clearBuffer(this.accumBuffer);
            if (activeSlots.length > 0) {
                const bgCompute = encoder.beginComputePass({
                    label: 'ComputeRasterizer_UnselectedPass',
                });
                bgCompute.setPipeline(this.getSplatPipeline('main_unselected'));
                for (let i = 0; i < activeSlots.length; i++) {
                    const item = activeSlots[i];
                    bgCompute.setBindGroup(0, item.bindGroup, [
                        item.uniformSlot * SLOT_UNIFORM_STRIDE,
                        item.userMaskByteOffset,
                        item.egoMaskByteOffset,
                    ]);
                    bgCompute.dispatchWorkgroups(item.workgroups);
                }
                bgCompute.end();
            }

            const bgResolve = encoder.beginRenderPass({
                label: 'ComputeRasterizer_ResolveDimBgPass',
                colorAttachments: [
                    {
                        view: currentTextureView,
                        clearValue: clearVal,
                        loadOp: 'clear',
                        storeOp: 'store',
                    },
                ],
            });
            bgResolve.setPipeline(this.resolveDimBgPipeline);
            bgResolve.setBindGroup(0, this.resolveBindGroup);
            bgResolve.draw(3, 1, 0, 0);
            bgResolve.end();

            if (beforeForegroundPass) {
                beforeForegroundPass(encoder, currentTextureView);
            }

            // Subpass 2: Clear accumBuffer -> Splat selected (full ticket budget!) -> Premultiplied overlay resolve
            encoder.clearBuffer(this.accumBuffer);
            if (activeSlots.length > 0) {
                const fgCompute = encoder.beginComputePass({
                    label: 'ComputeRasterizer_SelectedPass',
                });
                fgCompute.setPipeline(this.getSplatPipeline('main_selected'));
                for (let i = 0; i < activeSlots.length; i++) {
                    const item = activeSlots[i];
                    fgCompute.setBindGroup(0, item.bindGroup, [
                        item.uniformSlot * SLOT_UNIFORM_STRIDE,
                        item.userMaskByteOffset,
                        item.egoMaskByteOffset,
                    ]);
                    fgCompute.dispatchWorkgroups(item.workgroups);
                }
                fgCompute.end();
            }

            const fgResolve = encoder.beginRenderPass({
                label: 'ComputeRasterizer_ResolveFgOverlayPass',
                colorAttachments: [
                    {
                        view: currentTextureView,
                        loadOp: 'load',
                        storeOp: 'store',
                    },
                ],
            });
            fgResolve.setPipeline(this.resolveFgOverlayPipeline);
            fgResolve.setBindGroup(0, this.resolveBindGroup);
            fgResolve.draw(3, 1, 0, 0);
            fgResolve.end();
        } else {
            encoder.clearBuffer(this.accumBuffer);

            if (activeSlots.length > 0) {
                const computePass = encoder.beginComputePass({
                    label: 'ComputeRasterizer_SplatPass',
                });
                computePass.setPipeline(this.getSplatPipeline('main'));
                for (let i = 0; i < activeSlots.length; i++) {
                    const item = activeSlots[i];
                    computePass.setBindGroup(0, item.bindGroup, [
                        item.uniformSlot * SLOT_UNIFORM_STRIDE,
                        item.userMaskByteOffset,
                        item.egoMaskByteOffset,
                    ]);
                    computePass.dispatchWorkgroups(item.workgroups);
                }
                computePass.end();
            }

            if (
                isAreaMode2Eligible &&
                this.activeAreaData &&
                this.activeAreaData.column === colorField &&
                this.areaCellsBuffer
            ) {
                const grid3D = this.prepareMode2AreaDispatch(
                    xAxis,
                    yAxis,
                    camLeft,
                    camTop,
                    invCamSpanX,
                    invCamSpanY,
                    tileStore.kernelRadius
                );
                if (grid3D) {
                    const areaPass = encoder.beginComputePass({
                        label: 'ComputeRasterizer_AreaMeanPass',
                    });
                    areaPass.setPipeline(this.ensureAreaPipeline());
                    areaPass.setBindGroup(0, this.getOrCreateAreaBindGroup(globalFilterBuf));
                    areaPass.dispatchWorkgroups(grid3D[0], grid3D[1], grid3D[2]);
                    areaPass.end();
                }
            }

            if (beforeForegroundPass) {
                const preClearPass = encoder.beginRenderPass({
                    label: 'ComputeRasterizer_PreClearPass',
                    colorAttachments: [
                        {
                            view: currentTextureView,
                            clearValue: clearVal,
                            loadOp: 'clear',
                            storeOp: 'store',
                        },
                    ],
                });
                preClearPass.end();
                beforeForegroundPass(encoder, currentTextureView);

                const fgOverlayPass = encoder.beginRenderPass({
                    label: 'ComputeRasterizer_ResolveOverBelowEdgesPass',
                    colorAttachments: [
                        {
                            view: currentTextureView,
                            loadOp: 'load',
                            storeOp: 'store',
                        },
                    ],
                });
                fgOverlayPass.setPipeline(this.resolveFgOverlayPipeline);
                fgOverlayPass.setBindGroup(0, this.resolveBindGroup);
                fgOverlayPass.draw(3, 1, 0, 0);
                fgOverlayPass.end();
            } else {
                const renderPass = encoder.beginRenderPass({
                    label: 'ComputeRasterizer_ResolvePass',
                    colorAttachments: [
                        {
                            view: currentTextureView,
                            clearValue: clearVal,
                            loadOp: 'clear',
                            storeOp: 'store',
                        },
                    ],
                });
                renderPass.setPipeline(this.resolvePipeline);
                renderPass.setBindGroup(0, this.resolveBindGroup);
                renderPass.draw(3, 1, 0, 0);
                renderPass.end();
            }
        }

        if (afterResolvePass) {
            afterResolvePass(encoder, currentTextureView);
        }

        this.device.queue.submit([encoder.finish()]);
        return true;
    }

    public getLiveGpuBytes(): number {
        return (
            (this.accumBuffer?.size ?? 0) +
            (this.uniformBuffer?.size ?? 0) +
            (this.paletteBuffer?.size ?? 0) +
            (this.dummyStorageBuffer?.size ?? 0) +
            (this.areaCellsBuffer?.size ?? 0) +
            (this.areaDispatchBuffer?.size ?? 0) +
            (this.ownsFilterResources ? (this.filterResources?.getLiveGpuBytes() ?? 0) : 0)
        );
    }

    public dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.clearAreaGridData();
        this.areaPipeline = null;
        this.areaBindGroupLayout = null;
        if (this.accumBuffer) {
            this.accumBuffer.destroy();
            this.accumBuffer = null;
        }
        if (this.uniformBuffer) {
            this.uniformBuffer.destroy();
            this.uniformBuffer = null;
        }
        if (this.dummyStorageBuffer) {
            this.dummyStorageBuffer.destroy();
            this.dummyStorageBuffer = null;
        }
        if (this.paletteBuffer) {
            this.paletteBuffer.destroy();
            this.paletteBuffer = null;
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
}
