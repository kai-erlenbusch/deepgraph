import type { ResolvedMode2AreaData } from '../PMTilesClient.ts';
import { evaluateAreaDensityPlan, matchActiveAreaData } from './areaDensityPlan.ts';
import { AUTO_EXPOSURE_SHADER_WGSL } from './rasterizerAutoExposureShader.ts';
import { buildAreaSplatShaderWGSL, buildRasterizerShaderWGSL } from './rasterizerShaders.ts';
import {
    bgEntry,
    compBglEntry,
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
    packSlotDomainRangeUniforms,
    resolveBackgroundRgb,
    resolveEncodingFlags,
    smoothstep01 as smoothstepCpu,
    type AnyColorScaleName,
    type InternalAxisConfig,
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
        const { computeShaderCode, resolveShaderCode } = buildRasterizerShaderWGSL();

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
            invertColorScale: Boolean(tileStore.invertColorScale),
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

        const areaShaderCode = buildAreaSplatShaderWGSL();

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
                code: AUTO_EXPOSURE_SHADER_WGSL,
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
