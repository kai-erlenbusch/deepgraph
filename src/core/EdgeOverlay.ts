import type {
    ColumnarEdgeBatch,
    EdgeColorMode,
    EdgeFilterMode,
    EdgeLayerPlacement,
    EdgeSpec,
    EdgeStyleOptions,
    PointHitEvent,
} from '../lib/types.ts';
import {
    buildGlobalFilterUniformsAndLassoWGSL,
    evaluateNonGeoFilterColumnarCpu,
    evaluateNonGeoFilterCpu,
    FilterGpuResources,
    GLOBAL_FILTER_UNIFORM_BYTES,
    parseOptionalRowId64,
    projectDataToWorld64,
    type AxisProjectionContext,
} from './FilterGpuResources.ts';
import type { Camera2D, Renderer } from './Renderer.ts';
import { evaluateColorRampHex24, type TileGpuStore } from './TileGpuStore.ts';

export const MAX_EDGES_PER_LAYER = 100_000;
export type EdgeLayerSlotName = 'static' | 'pinnedEgo' | 'hoverEgo';

const BEZIER_SEGMENTS = 16;
const VERTS_PER_INSTANCE = (BEZIER_SEGMENTS + 1) * 2; // 34 vertices per curved triangle-strip ribbon (0 B index buffer)
// 12 x 4B = 48 B/instance:
// [0..3]: srcRelX, srcRelY, dstRelX, dstRelY (target axis world - anchor64)
// [4..7]: prevSrcRelX, prevSrcRelY, prevDstRelX, prevDstRelY (prev axis world - prevAnchor64)
// [8..11]: normWeight_f32, curvature_f32, rgbaPacked_u32, edgeFlags_u32
export const BYTES_PER_EDGE_INSTANCE = 48;
const EDGE_UNIFORM_BINDING_SIZE = 128;
const EDGE_UNIFORM_SLOT_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment
const EDGE_UNIFORM_SLOT_COUNT = 3; // slot 0 = static, slot 1 = pinnedEgo, slot 2 = hoverEgo (768 B total)

const EP_BATCH_HAS_SRC_ID = 1;
const EP_BATCH_HAS_DST_ID = 2;
const EP_BATCH_HAS_DIR_OVERRIDE = 4;
const EP_BATCH_DIR_VALUE = 8;
const EP_BATCH_HAS_COLOR_OVERRIDE = 16;

// Packed per-instance `u32[base + 11]` (`in.colorAndFlags.y` in WGSL):
// bit 0: isDirected
// bits 1..2: filterModeCode (0 = 'ignore', 1 = 'auto', 2 = 'both', 3 = 'either')
// bit 3: srcNonGeoOk
// bit 4: dstNonGeoOk
// bit 5: hasSrcRowId
// bit 6: hasDstRowId
// bit 7: hasDstColorGradient (bits 8..31 = 24-bit dstRgb in BGR order matching packColorRgbaU32)
const INSTANCE_FLAG_DIRECTED = 1;
const INSTANCE_FLAG_SRC_NON_GEO_OK = 8;
const INSTANCE_FLAG_DST_NON_GEO_OK = 16;
const INSTANCE_FLAG_HAS_SRC_ROW_ID = 32;
const INSTANCE_FLAG_HAS_DST_ROW_ID = 64;
const INSTANCE_FLAG_HAS_DST_COLOR = 128;

export interface PackedEdgeLayer {
    specs: EdgeSpec[];
    batch: ColumnarEdgeBatch | null;
    rawCount: number;
    truncated: boolean;
    dataGen: number;
    gpuBuffer: GPUBuffer | null;
    cpuPackedBuf: ArrayBuffer | null;
    packedEdgeIndices: Uint32Array | null;
    rowIdEndpointMask: Uint8Array | null;
    rowIdMaskSeq: number;
    instanceCount: number;
    anchorWorldX: number;
    anchorWorldY: number;
    prevAnchorWorldX: number;
    prevAnchorWorldY: number;
    packedAxisKey: string;
    isPackedForAxisKey: boolean;
    packedNonGeoRev: number;
}

function createEmptyEdgeLayer(): PackedEdgeLayer {
    return {
        specs: [],
        batch: null,
        rawCount: 0,
        truncated: false,
        dataGen: 0,
        gpuBuffer: null,
        cpuPackedBuf: null,
        packedEdgeIndices: null,
        rowIdEndpointMask: null,
        rowIdMaskSeq: -1,
        instanceCount: 0,
        anchorWorldX: 0,
        anchorWorldY: 0,
        prevAnchorWorldX: 0,
        prevAnchorWorldY: 0,
        packedAxisKey: '',
        isPackedForAxisKey: false,
        packedNonGeoRev: -1,
    };
}

function isColumnarEdgeBatch(
    edges: ReadonlyArray<EdgeSpec> | ColumnarEdgeBatch
): edges is ColumnarEdgeBatch {
    return (
        typeof edges === 'object' &&
        edges !== null &&
        !Array.isArray(edges) &&
        typeof (edges as ColumnarEdgeBatch).count === 'number'
    );
}

function encodeFilterModeCode(mode: EdgeFilterMode): number {
    switch (mode) {
        case 'ignore':
            return 0;
        case 'auto':
            return 1;
        case 'both':
            return 2;
        case 'either':
            return 3;
    }
}

function packColorRgbaU32(hex: number, alpha01: number): number {
    const r = (hex >>> 16) & 0xff;
    const g = (hex >>> 8) & 0xff;
    const b = hex & 0xff;
    const a = Math.max(0, Math.min(255, Math.round(alpha01 * 255)));
    return (r | (g << 8) | (b << 16) | (a << 24)) >>> 0;
}

function packRgb24BgrShift8(hex: number): number {
    const r = (hex >>> 16) & 0xff;
    const g = (hex >>> 8) & 0xff;
    const b = hex & 0xff;
    return ((r | (g << 8) | (b << 16)) << 8) >>> 0;
}

function estimateColumnarBatchCpuBytes(batch: ColumnarEdgeBatch | null): number {
    if (!batch) return 0;
    const seen = new Set<ArrayBufferLike>();
    let total = 0;
    const addView = (v: unknown) => {
        if (ArrayBuffer.isView(v)) {
            if (!seen.has(v.buffer)) {
                seen.add(v.buffer);
                total += v.buffer.byteLength;
            }
        }
    };
    addView(batch.sourceXY);
    addView(batch.targetXY);
    addView(batch.sourceRowIds);
    addView(batch.targetRowIds);
    addView(batch.endpointFlags);
    addView(batch.weights);
    addView(batch.curvatures);
    addView(batch.colorHexes);
    if (batch.sourceAttributes) {
        for (const v of Object.values(batch.sourceAttributes)) addView(v);
    }
    if (batch.targetAttributes) {
        for (const v of Object.values(batch.targetAttributes)) addView(v);
    }
    return total;
}

/**
 * Instanced Plain-WebGPU 3-Slot Quadratic Bézier Graph & Ego-Network Arc Pass (`v0.1.3`).
 *
 * - Renders up to `100,000` curved arcs per layer across 3 independent dynamic-uniform slots
 *   (`staticLayer` @ `0`, `pinnedEgoLayer` @ `256`, `hoverEgoLayer` @ `512` -> `768 B` total)
 *   using 34-vertex `triangle-strip` ribbons (`0` storage buffers, `0 B` index buffer).
 * - Binds `FilterGpuResources.globalFilterBuffer` at `@binding(1)` so 2D brush and 64-vertex
 *   freehand lasso cross-filters execute at `180 FPS` directly in WGSL in target world space
 *   prior to 2-second axis transition `mix(...)`.
 */
export class EdgeOverlay {
    private rendererWrapper: Renderer;
    private filterResources: FilterGpuResources;
    private device!: GPUDevice;
    private pipeline!: GPURenderPipeline;
    private bindGroupLayout!: GPUBindGroupLayout;
    private uniformBuffer: GPUBuffer | null = null;
    private bindGroup: GPUBindGroup | null = null;
    private boundFilterBuffer: GPUBuffer | null = null;
    private uniformStaging = new ArrayBuffer(EDGE_UNIFORM_SLOT_STRIDE * EDGE_UNIFORM_SLOT_COUNT);
    private uniformF32 = new Float32Array(this.uniformStaging);

    public staticLayer: PackedEdgeLayer = createEmptyEdgeLayer();
    public pinnedEgoLayer: PackedEdgeLayer = createEmptyEdgeLayer();
    public hoverEgoLayer: PackedEdgeLayer = createEmptyEdgeLayer();

    /** @internal Backwards-compatible alias for `pinnedEgoLayer`. */
    public get egoLayer(): PackedEdgeLayer {
        return this.pinnedEgoLayer;
    }

    private staticStyle: Required<EdgeStyleOptions> = {
        width: 1.35,
        weightDomain: [0.0, 1.0],
        curvature: 0.18,
        opacity: 0.68,
        colorHex: 0x7dd3fc,
        directed: true,
        animatePulse: false,
        filterMode: 'auto',
        layer: 'auto',
        colorMode: 'uniform',
    };

    private pinnedStyle: Required<EdgeStyleOptions> = {
        width: [1.15, 2.6],
        weightDomain: [0.0, 1.0],
        curvature: 0.18,
        opacity: 0.86,
        colorHex: 0xfbbf24,
        directed: true,
        animatePulse: false,
        filterMode: 'auto',
        layer: 'auto',
        colorMode: 'uniform',
    };

    private hoverStyle: Required<EdgeStyleOptions> = {
        width: 1.35,
        weightDomain: [0.0, 1.0],
        curvature: 0.18,
        opacity: 0.80,
        colorHex: 0x7dd3fc,
        directed: true,
        animatePulse: false,
        filterMode: 'auto',
        layer: 'auto',
        colorMode: 'uniform',
    };

    private pinnedExplicitKeys = new Set<keyof EdgeStyleOptions>();
    private hoverExplicitKeys = new Set<keyof EdgeStyleOptions>();
    private activeRowIdFilterSeq = 0;
    /** $O(1)$ uniform opacity multiplier applied to selected `staticLayer` edges during `'isolate'` ego focus (`1.0` idle). */
    public egoFocusStaticOpacityMul = 1.0;

    private initialized = false;
    private disposed = false;

    constructor(
        rendererWrapper: Renderer,
        filterResources: FilterGpuResources,
        initialStyle?: EdgeStyleOptions,
        initialPinnedStyle?: EdgeStyleOptions,
        initialHoverStyle?: EdgeStyleOptions
    ) {
        this.rendererWrapper = rendererWrapper;
        this.filterResources = filterResources;
        if (initialStyle) {
            this.setStyle(initialStyle);
        }
        if (initialPinnedStyle) {
            this.setPinnedStyle(initialPinnedStyle);
        }
        if (initialHoverStyle) {
            this.setHoverStyle(initialHoverStyle);
        }
    }

    public get isPulseAnimated(): boolean {
        return (
            (this.staticStyle.animatePulse && this.staticLayer.rawCount > 0) ||
            (this.hoverStyle.animatePulse && this.hoverEgoLayer.rawCount > 0) ||
            (this.pinnedStyle.animatePulse && this.pinnedEgoLayer.rawCount > 0)
        );
    }

    public get activeStaticEdges(): number {
        return this.staticLayer.instanceCount;
    }

    public get activeEgoEdges(): number {
        return this.pinnedEgoLayer.instanceCount + this.hoverEgoLayer.instanceCount;
    }

    public get edgesTruncated(): boolean {
        return (
            this.staticLayer.truncated ||
            this.pinnedEgoLayer.truncated ||
            this.hoverEgoLayer.truncated
        );
    }

    private invalidateLayerPacking(layer: PackedEdgeLayer): void {
        layer.packedAxisKey = '';
        layer.isPackedForAxisKey = false;
        layer.packedNonGeoRev = -1;
    }

    private releaseLayerBuffers(layer: PackedEdgeLayer, clearInput: boolean): void {
        if (layer.gpuBuffer) {
            layer.gpuBuffer.destroy();
            layer.gpuBuffer = null;
        }
        layer.cpuPackedBuf = null;
        layer.packedEdgeIndices = null;
        layer.instanceCount = 0;
        if (clearInput) {
            layer.specs = [];
            layer.batch = null;
            layer.rawCount = 0;
            layer.truncated = false;
            layer.rowIdEndpointMask = null;
            layer.rowIdMaskSeq = -1;
            this.invalidateLayerPacking(layer);
        }
    }

    private applyStylePatch(
        target: Required<EdgeStyleOptions>,
        patch: EdgeStyleOptions
    ): boolean {
        let needsInstanceRepack = false;
        if (patch.width !== undefined) {
            if (Array.isArray(patch.width)) {
                const w0 = patch.width[0];
                const w1 = patch.width[1];
                if (Number.isFinite(w0) && Number.isFinite(w1)) {
                    target.width = [
                        Math.max(0.1, Math.min(64.0, w0)),
                        Math.max(0.1, Math.min(64.0, w1)),
                    ];
                }
            } else if (Number.isFinite(patch.width)) {
                target.width = Math.max(0.1, Math.min(64.0, patch.width));
            }
        }
        if (patch.weightDomain !== undefined) {
            const d0 = patch.weightDomain[0];
            const d1 = patch.weightDomain[1];
            if (
                Number.isFinite(d0) &&
                Number.isFinite(d1) &&
                (target.weightDomain[0] !== d0 || target.weightDomain[1] !== d1)
            ) {
                target.weightDomain = [d0, d1];
                needsInstanceRepack = true;
            }
        }
        if (patch.curvature !== undefined && Number.isFinite(patch.curvature)) {
            const clamped = Math.max(-1.5, Math.min(1.5, patch.curvature));
            if (target.curvature !== clamped) {
                target.curvature = clamped;
                needsInstanceRepack = true;
            }
        }
        if (patch.opacity !== undefined && Number.isFinite(patch.opacity)) {
            target.opacity = Math.max(0.0, Math.min(1.0, patch.opacity));
        }
        if (patch.colorHex !== undefined && Number.isFinite(patch.colorHex)) {
            const c = patch.colorHex >>> 0;
            if (target.colorHex !== c) {
                target.colorHex = c;
                needsInstanceRepack = true;
            }
        }
        if (patch.directed !== undefined) {
            const dir = Boolean(patch.directed);
            if (target.directed !== dir) {
                target.directed = dir;
                needsInstanceRepack = true;
            }
        }
        if (patch.animatePulse !== undefined) {
            target.animatePulse = Boolean(patch.animatePulse);
        }
        if (patch.filterMode !== undefined && target.filterMode !== patch.filterMode) {
            target.filterMode = patch.filterMode;
            needsInstanceRepack = true;
        }
        if (
            patch.layer === 'auto' ||
            patch.layer === 'below' ||
            patch.layer === 'above'
        ) {
            target.layer = patch.layer as EdgeLayerPlacement;
        }
        if (
            (patch.colorMode === 'uniform' ||
                patch.colorMode === 'source' ||
                patch.colorMode === 'target' ||
                patch.colorMode === 'gradient') &&
            target.colorMode !== patch.colorMode
        ) {
            target.colorMode = patch.colorMode as EdgeColorMode;
            needsInstanceRepack = true;
        }
        return needsInstanceRepack;
    }

    public setStyle(patch: EdgeStyleOptions): void {
        const repackStatic = this.applyStylePatch(this.staticStyle, patch);
        if (repackStatic) {
            this.invalidateLayerPacking(this.staticLayer);
        }

        // Propagate shared geometry/filter/colorMode defaults to `hoverStyle` unless explicitly customized via `setHoverStyle`
        const inheritedForHover: EdgeStyleOptions = {};
        if (patch.width !== undefined && !this.hoverExplicitKeys.has('width')) {
            inheritedForHover.width = patch.width;
        }
        if (patch.weightDomain !== undefined && !this.hoverExplicitKeys.has('weightDomain')) {
            inheritedForHover.weightDomain = patch.weightDomain;
        }
        if (patch.curvature !== undefined && !this.hoverExplicitKeys.has('curvature')) {
            inheritedForHover.curvature = patch.curvature;
        }
        if (patch.directed !== undefined && !this.hoverExplicitKeys.has('directed')) {
            inheritedForHover.directed = patch.directed;
        }
        if (patch.animatePulse !== undefined && !this.hoverExplicitKeys.has('animatePulse')) {
            inheritedForHover.animatePulse = patch.animatePulse;
        }
        if (patch.filterMode !== undefined && !this.hoverExplicitKeys.has('filterMode')) {
            inheritedForHover.filterMode = patch.filterMode;
        }
        if (patch.layer !== undefined && !this.hoverExplicitKeys.has('layer')) {
            inheritedForHover.layer = patch.layer;
        }
        if (patch.colorMode !== undefined && !this.hoverExplicitKeys.has('colorMode')) {
            inheritedForHover.colorMode = patch.colorMode;
        }
        if (this.applyStylePatch(this.hoverStyle, inheritedForHover)) {
            this.invalidateLayerPacking(this.hoverEgoLayer);
        }

        // Propagate shared geometry/filter defaults to `pinnedStyle` unless explicitly customized via `setPinnedStyle`
        const inheritedForPinned: EdgeStyleOptions = {};
        if (patch.width !== undefined && !this.pinnedExplicitKeys.has('width')) {
            inheritedForPinned.width = patch.width;
        }
        if (patch.weightDomain !== undefined && !this.pinnedExplicitKeys.has('weightDomain')) {
            inheritedForPinned.weightDomain = patch.weightDomain;
        }
        if (patch.curvature !== undefined && !this.pinnedExplicitKeys.has('curvature')) {
            inheritedForPinned.curvature = patch.curvature;
        }
        if (patch.directed !== undefined && !this.pinnedExplicitKeys.has('directed')) {
            inheritedForPinned.directed = patch.directed;
        }
        if (patch.animatePulse !== undefined && !this.pinnedExplicitKeys.has('animatePulse')) {
            inheritedForPinned.animatePulse = patch.animatePulse;
        }
        if (patch.filterMode !== undefined && !this.pinnedExplicitKeys.has('filterMode')) {
            inheritedForPinned.filterMode = patch.filterMode;
        }
        if (patch.layer !== undefined && !this.pinnedExplicitKeys.has('layer')) {
            inheritedForPinned.layer = patch.layer;
        }
        if (patch.colorMode !== undefined && !this.pinnedExplicitKeys.has('colorMode')) {
            inheritedForPinned.colorMode = patch.colorMode;
        }
        if (this.applyStylePatch(this.pinnedStyle, inheritedForPinned)) {
            this.invalidateLayerPacking(this.pinnedEgoLayer);
        }
    }

    public setHoverStyle(patch: EdgeStyleOptions): void {
        for (const k of Object.keys(patch) as (keyof EdgeStyleOptions)[]) {
            if (patch[k] !== undefined) {
                this.hoverExplicitKeys.add(k);
            }
        }
        if (this.applyStylePatch(this.hoverStyle, patch)) {
            this.invalidateLayerPacking(this.hoverEgoLayer);
        }
    }

    public setPinnedStyle(patch: EdgeStyleOptions): void {
        for (const k of Object.keys(patch) as (keyof EdgeStyleOptions)[]) {
            if (patch[k] !== undefined) {
                this.pinnedExplicitKeys.add(k);
            }
        }
        if (this.applyStylePatch(this.pinnedStyle, patch)) {
            this.invalidateLayerPacking(this.pinnedEgoLayer);
        }
    }

    private assignLayerInput(
        layer: PackedEdgeLayer,
        edges: ReadonlyArray<EdgeSpec> | ColumnarEdgeBatch
    ): void {
        layer.dataGen++;
        layer.rowIdEndpointMask = null;
        layer.rowIdMaskSeq = -1;
        this.invalidateLayerPacking(layer);

        if (isColumnarEdgeBatch(edges)) {
            const inCount = Number.isFinite(edges.count) ? Math.max(0, Math.trunc(edges.count)) : 0;
            const capped = Math.min(inCount, MAX_EDGES_PER_LAYER);
            if (capped === 0) {
                this.releaseLayerBuffers(layer, true);
                return;
            }
            layer.specs = [];
            layer.batch = capped === inCount ? edges : { ...edges, count: capped, truncated: true };
            layer.rawCount = capped;
            layer.truncated = Boolean(edges.truncated) || inCount > MAX_EDGES_PER_LAYER;
            return;
        }

        const inCount = edges.length;
        if (inCount === 0) {
            this.releaseLayerBuffers(layer, true);
            return;
        }
        layer.batch = null;
        layer.specs = inCount > MAX_EDGES_PER_LAYER ? edges.slice(0, MAX_EDGES_PER_LAYER) : Array.from(edges);
        layer.rawCount = layer.specs.length;
        layer.truncated = inCount > MAX_EDGES_PER_LAYER;
    }

    public setStaticEdges(
        edges: ReadonlyArray<EdgeSpec> | ColumnarEdgeBatch,
        style?: EdgeStyleOptions
    ): void {
        if (this.disposed) return;
        if (style) {
            this.applyStylePatch(this.staticStyle, style);
        }
        this.assignLayerInput(this.staticLayer, edges);
    }

    public setPinnedEgoEdges(
        edges: ReadonlyArray<EdgeSpec> | ColumnarEdgeBatch,
        style?: EdgeStyleOptions
    ): void {
        if (this.disposed) return;
        if (style) this.setPinnedStyle(style);
        this.assignLayerInput(this.pinnedEgoLayer, edges);
    }

    public setHoverEgoEdges(edges: ReadonlyArray<EdgeSpec> | ColumnarEdgeBatch): void {
        if (this.disposed) return;
        this.assignLayerInput(this.hoverEgoLayer, edges);
    }

    /** Backwards-compatible alias setting pinned ego edges. */
    public setEgoEdges(edges: ReadonlyArray<EdgeSpec> | ColumnarEdgeBatch): void {
        this.setPinnedEgoEdges(edges);
    }

    public clearPinnedEgoEdges(): void {
        if (this.disposed) return;
        this.pinnedEgoLayer.dataGen++;
        this.releaseLayerBuffers(this.pinnedEgoLayer, true);
    }

    public clearHoverEgoEdges(): void {
        if (this.disposed) return;
        this.hoverEgoLayer.dataGen++;
        this.releaseLayerBuffers(this.hoverEgoLayer, true);
    }

    public clearEgoEdges(): void {
        this.clearPinnedEgoEdges();
        this.clearHoverEgoEdges();
    }

    public clearAll(): void {
        if (this.disposed) return;
        this.staticLayer.dataGen++;
        this.releaseLayerBuffers(this.staticLayer, true);
        this.clearEgoEdges();
    }

    private getLayerBySlot(slot: EdgeLayerSlotName): PackedEdgeLayer {
        if (slot === 'static') return this.staticLayer;
        if (slot === 'pinnedEgo') return this.pinnedEgoLayer;
        return this.hoverEgoLayer;
    }

    public setActiveRowIdFilterSeq(seq: number): void {
        this.activeRowIdFilterSeq = seq;
        this.staticLayer.packedNonGeoRev = -1;
        this.pinnedEgoLayer.packedNonGeoRev = -1;
        this.hoverEgoLayer.packedNonGeoRev = -1;
    }

    public clearRowIdMasks(seq: number): void {
        this.activeRowIdFilterSeq = seq;
        for (const layer of [this.staticLayer, this.pinnedEgoLayer, this.hoverEgoLayer]) {
            layer.rowIdEndpointMask = null;
            layer.rowIdMaskSeq = seq;
            layer.packedNonGeoRev = -1;
        }
    }

    public invalidateAllLayerPacking(): void {
        for (const layer of [this.staticLayer, this.pinnedEgoLayer, this.hoverEgoLayer]) {
            layer.isPackedForAxisKey = false;
            layer.packedAxisKey = '';
            layer.packedNonGeoRev = -1;
        }
    }

    /**
     * Collects unboxed 64-bit `row_id`s for all endpoints in `slot` so `ViewerLayer` can
     * probe them off-main-thread on `pmtiles.worker.ts` without any `Map<bigint, boolean>`.
     */
    public collectLayerProbeRowIds(slot: EdgeLayerSlotName): {
        dataGen: number;
        rawCount: number;
        epPresence: Uint8Array;
        probeIds: BigUint64Array;
    } | null {
        const layer = this.getLayerBySlot(slot);
        const N = layer.rawCount;
        if (N === 0) return null;

        const epPresence = new Uint8Array(N);
        let idCount = 0;

        if (layer.batch) {
            const b = layer.batch;
            const epFlags = b.endpointFlags;
            for (let i = 0; i < N; i++) {
                const hasSrc = epFlags
                    ? (epFlags[i] & EP_BATCH_HAS_SRC_ID) !== 0 && Boolean(b.sourceRowIds)
                    : Boolean(b.sourceRowIds && i < b.sourceRowIds.length);
                const hasDst = epFlags
                    ? (epFlags[i] & EP_BATCH_HAS_DST_ID) !== 0 && Boolean(b.targetRowIds)
                    : Boolean(b.targetRowIds && i < b.targetRowIds.length);
                let mask = 0;
                if (hasSrc) {
                    mask |= 1;
                    idCount++;
                }
                if (hasDst) {
                    mask |= 2;
                    idCount++;
                }
                epPresence[i] = mask;
            }
            const probeIds = new BigUint64Array(idCount);
            let cursor = 0;
            for (let i = 0; i < N; i++) {
                const m = epPresence[i];
                if ((m & 1) !== 0 && b.sourceRowIds) {
                    const v = b.sourceRowIds[i];
                    probeIds[cursor++] =
                        typeof v === 'bigint' ? BigInt.asUintN(64, v) : BigInt(v >>> 0);
                }
                if ((m & 2) !== 0 && b.targetRowIds) {
                    const v = b.targetRowIds[i];
                    probeIds[cursor++] =
                        typeof v === 'bigint' ? BigInt.asUintN(64, v) : BigInt(v >>> 0);
                }
            }
            return { dataGen: layer.dataGen, rawCount: N, epPresence, probeIds };
        }

        const tempIds = new BigUint64Array(N * 2);
        for (let i = 0; i < N; i++) {
            const e = layer.specs[i];
            const sId = parseOptionalRowId64(e.sourceRowId);
            const tId = parseOptionalRowId64(e.targetRowId);
            let mask = 0;
            if (sId !== null) {
                mask |= 1;
                tempIds[idCount++] = sId;
            }
            if (tId !== null) {
                mask |= 2;
                tempIds[idCount++] = tId;
            }
            epPresence[i] = mask;
        }
        return {
            dataGen: layer.dataGen,
            rawCount: N,
            epPresence,
            probeIds: idCount === tempIds.length ? tempIds : tempIds.slice(0, idCount),
        };
    }

    public applyLayerProbedMask(
        slot: EdgeLayerSlotName,
        expectedDataGen: number,
        filterSeq: number,
        epPresence: Uint8Array,
        probedMatches: Uint8Array,
        matchStartOffset = 0
    ): number {
        const layer = this.getLayerBySlot(slot);
        let cursor = matchStartOffset;
        const N = epPresence.length;
        const mask = new Uint8Array(N);
        for (let i = 0; i < N; i++) {
            const pres = epPresence[i];
            let allowed = 3;
            if ((pres & 1) !== 0) {
                if (!probedMatches[cursor++]) allowed &= ~1;
            }
            if ((pres & 2) !== 0) {
                if (!probedMatches[cursor++]) allowed &= ~2;
            }
            mask[i] = allowed;
        }
        if (layer.dataGen === expectedDataGen) {
            layer.rowIdEndpointMask = mask;
            layer.rowIdMaskSeq = filterSeq;
            layer.packedNonGeoRev = -1;
        }
        return cursor;
    }

    public init(): boolean {
        if (this.disposed) return false;
        if (this.initialized) {
            if (
                this.filterResources.globalFilterBuffer &&
                this.boundFilterBuffer !== this.filterResources.globalFilterBuffer &&
                this.uniformBuffer
            ) {
                this.boundFilterBuffer = this.filterResources.globalFilterBuffer;
                this.bindGroup = this.device.createBindGroup({
                    layout: this.bindGroupLayout,
                    entries: [
                        {
                            binding: 0,
                            resource: {
                                buffer: this.uniformBuffer,
                                offset: 0,
                                size: EDGE_UNIFORM_BINDING_SIZE,
                            },
                        },
                        {
                            binding: 1,
                            resource: {
                                buffer: this.boundFilterBuffer,
                                offset: 0,
                                size: GLOBAL_FILTER_UNIFORM_BYTES,
                            },
                        },
                    ],
                });
            }
            return true;
        }

        const device = this.rendererWrapper.device;
        if (!device) return false;
        if (!this.filterResources.init() || !this.filterResources.globalFilterBuffer) {
            return false;
        }
        this.device = device;

        this.uniformBuffer = this.device.createBuffer({
            label: 'EdgeOverlay_GlobalUniforms_768B',
            size: EDGE_UNIFORM_SLOT_STRIDE * EDGE_UNIFORM_SLOT_COUNT,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        const shaderCode = /* wgsl */ `
struct EdgeUniforms {
    // x = rtcOffsetX (anchorWorldX - camLeft), y = rtcOffsetY (camTop - anchorWorldY),
    // z = prevRtcOffsetX, w = prevRtcOffsetY
    rtcOffsets: vec4<f32>,
    // x = invCamSpanX, y = invCamSpanY, z = screenW, w = screenH
    projAndScreen: vec4<f32>,
    // x = dpr, y = minWidthCssPx, z = maxWidthCssPx, w = transitionT
    widthAndTrans: vec4<f32>,
    // x = baseOpacity, y = globalTime, z = flags (bit0=isTrans, bit1=animatePulse, bit2=isLightBg, bit3=allowUnselectedDim), w = selectedOpacityMul
    styleAndFlags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: EdgeUniforms;
${buildGlobalFilterUniformsAndLassoWGSL(1)}

struct VSIn {
    @builtin(vertex_index) vid: u32,
    @location(0) curEndpoints: vec4<f32>,  // srcRelX, srcRelY, dstRelX, dstRelY
    @location(1) prevEndpoints: vec4<f32>, // prevSrcRelX, prevSrcRelY, prevDstRelX, prevDstRelY
    @location(2) weightCurv: vec2<f32>,    // normWeight, curvature
    @location(3) colorAndFlags: vec2<u32>, // rgbaPacked, edgeFlags
};

struct VSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) vCrossPx: f32,
    @location(1) vHalfStrokePx: f32,
    @location(2) vT: f32,
    @location(3) vColor: vec4<f32>,
    @location(4) @interpolate(flat) vDirected: u32,
};

fn cull_vertex() -> VSOut {
    var out: VSOut;
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.vCrossPx = 0.0;
    out.vHalfStrokePx = 0.0;
    out.vT = 0.0;
    out.vColor = vec4<f32>(0.0);
    out.vDirected = 0u;
    return out;
}

fn eval_endpoint_geo_ok(
    pt: vec2<f32>,
    checkGeo: bool,
    hasRect: bool,
    hasLasso: bool,
    nVerts: u32
) -> bool {
    if (!checkGeo) {
        return true;
    }
    if (hasRect) {
        if (pt.x < filterU.rectRelBounds.x || pt.x > filterU.rectRelBounds.y ||
            pt.y < filterU.rectRelBounds.z || pt.y > filterU.rectRelBounds.w) {
            return false;
        }
    }
    if (hasLasso) {
        if (pt.x < filterU.lassoRelAabb.x || pt.x > filterU.lassoRelAabb.y ||
            pt.y < filterU.lassoRelAabb.z || pt.y > filterU.lassoRelAabb.w) {
            return false;
        }
        if (!eval_lasso_contains(pt.x, pt.y, nVerts)) {
            return false;
        }
    }
    return true;
}

fn eval_qbezier(p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>, t: f32) -> vec2<f32> {
    let omt = 1.0 - t;
    return (omt * omt) * p0 + (2.0 * omt * t) * p1 + (t * t) * p2;
}

fn eval_qbezier_tan(p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>, t: f32) -> vec2<f32> {
    let v = 2.0 * (1.0 - t) * (p1 - p0) + 2.0 * t * (p2 - p1);
    let len = length(v);
    if (len < 1e-4) {
        let chord = p2 - p0;
        let cLen = max(1e-4, length(chord));
        return chord / cLen;
    }
    return v / len;
}

@vertex
fn vs_main(in: VSIn) -> VSOut {
    let flags = u32(u.styleAndFlags.z);
    let isTrans = (flags & 1u) != 0u;
    let allowUnselectedDim = (flags & 8u) != 0u;

    let targetSrcRelCam = vec2<f32>(
        u.rtcOffsets.x + in.curEndpoints.x,
        u.rtcOffsets.y - in.curEndpoints.y
    );
    let targetDstRelCam = vec2<f32>(
        u.rtcOffsets.x + in.curEndpoints.z,
        u.rtcOffsets.y - in.curEndpoints.w
    );

    // Evaluate 2D brush/lasso in target space BEFORE transition mix() (ComputeRasterizer parity)
    let eFlags = in.colorAndFlags.y;
    let modeCode = (eFlags >> 1u) & 3u;
    var filterAlphaMul = u.styleAndFlags.w;

    if (modeCode != 0u) {
        let activeFlags = filterU.header.x;
        let hasRect = (activeFlags & 4u) != 0u;
        let hasLasso = (activeFlags & 8u) != 0u;
        let nVerts = filterU.header.y;

        let srcNonGeoOk = (eFlags & 8u) != 0u;
        let dstNonGeoOk = (eFlags & 16u) != 0u;
        let checkSrcGeo = select(true, (eFlags & 32u) != 0u, modeCode == 1u);
        let checkDstGeo = select(true, (eFlags & 64u) != 0u, modeCode == 1u);

        let srcOk = srcNonGeoOk && eval_endpoint_geo_ok(targetSrcRelCam, checkSrcGeo, hasRect, hasLasso, nVerts);
        let dstOk = dstNonGeoOk && eval_endpoint_geo_ok(targetDstRelCam, checkDstGeo, hasRect, hasLasso, nVerts);
        let edgeSelected = select(srcOk && dstOk, srcOk || dstOk, modeCode == 3u);

        if (!edgeSelected) {
            let unselAlpha = select(0.0, filterU.styleParams.y, allowUnselectedDim);
            if (unselAlpha <= 0.001) {
                return cull_vertex();
            }
            filterAlphaMul = unselAlpha;
        }
    }

    var srcRelCam = targetSrcRelCam;
    var dstRelCam = targetDstRelCam;

    if (isTrans) {
        let prevSrcCam = vec2<f32>(
            u.rtcOffsets.z + in.prevEndpoints.x,
            u.rtcOffsets.w - in.prevEndpoints.y
        );
        let prevDstCam = vec2<f32>(
            u.rtcOffsets.z + in.prevEndpoints.z,
            u.rtcOffsets.w - in.prevEndpoints.w
        );
        srcRelCam = mix(prevSrcCam, srcRelCam, u.widthAndTrans.w);
        dstRelCam = mix(prevDstCam, dstRelCam, u.widthAndTrans.w);
    }

    let screenW = u.projAndScreen.z;
    let screenH = u.projAndScreen.w;
    let p0 = vec2<f32>(
        srcRelCam.x * u.projAndScreen.x * screenW,
        srcRelCam.y * u.projAndScreen.y * screenH
    );
    let p2 = vec2<f32>(
        dstRelCam.x * u.projAndScreen.x * screenW,
        dstRelCam.y * u.projAndScreen.y * screenH
    );

    let chord = p2 - p0;
    let chordLen = length(chord);
    if (!(chordLen >= 0.35 && chordLen < 1e15)) {
        return cull_vertex();
    }

    let dir = chord / chordLen;
    let perp = vec2<f32>(-dir.y, dir.x);
    let p1 = 0.5 * (p0 + p2) + perp * (in.weightCurv.y * chordLen);

    let dpr = max(1.0, u.widthAndTrans.x);
    let widthCss = mix(u.widthAndTrans.y, u.widthAndTrans.z, clamp(in.weightCurv.x, 0.0, 1.0));
    let halfStrokePx = max(0.45 * dpr, 0.5 * widthCss * dpr);
    let halfQuadPx = halfStrokePx + 1.25 * dpr;

    // Screen-space AABB cull across (p0, p1, p2)
    let minBox = min(min(p0, p1), p2) - vec2<f32>(halfQuadPx + 2.0);
    let maxBox = max(max(p0, p1), p2) + vec2<f32>(halfQuadPx + 2.0);
    if (maxBox.x < 0.0 || minBox.x > screenW || maxBox.y < 0.0 || minBox.y > screenH) {
        return cull_vertex();
    }

    // 34-vertex triangle-strip ribbon (vid 0..33 -> segIdx 0..16, side -1/+1)
    let segIdx = in.vid >> 1u;
    let side = select(-1.0, 1.0, (in.vid & 1u) != 0u);
    let t = f32(segIdx) / ${BEZIER_SEGMENTS}.0;

    let centerPx = eval_qbezier(p0, p1, p2, t);
    let tanDir = eval_qbezier_tan(p0, p1, p2, t);
    let normDir = vec2<f32>(-tanDir.y, tanDir.x);
    let vertPx = centerPx + normDir * (side * halfQuadPx);

    let ndcX = (vertPx.x / screenW) * 2.0 - 1.0;
    let ndcY = 1.0 - (vertPx.y / screenH) * 2.0;

    let packedC = in.colorAndFlags.x;
    let srcRgb = vec3<f32>(
        f32(packedC & 0xFFu) / 255.0,
        f32((packedC >> 8u) & 0xFFu) / 255.0,
        f32((packedC >> 16u) & 0xFFu) / 255.0
    );
    var edgeRgb = srcRgb;
    if ((eFlags & 128u) != 0u) {
        let dstRgb = vec3<f32>(
            f32((eFlags >> 8u) & 0xFFu) / 255.0,
            f32((eFlags >> 16u) & 0xFFu) / 255.0,
            f32((eFlags >> 24u) & 0xFFu) / 255.0
        );
        edgeRgb = mix(srcRgb, dstRgb, t);
    }
    let a = (f32((packedC >> 24u) & 0xFFu) / 255.0) * filterAlphaMul;

    var out: VSOut;
    out.pos = vec4<f32>(ndcX, ndcY, 0.0, 1.0);
    out.vCrossPx = side * halfQuadPx;
    out.vHalfStrokePx = halfStrokePx;
    out.vT = t;
    out.vColor = vec4<f32>(edgeRgb, a);
    out.vDirected = eFlags & 1u;
    return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let dpr = max(1.0, u.widthAndTrans.x);
    let flags = u32(u.styleAndFlags.z);
    let animatePulse = (flags & 2u) != 0u;
    let isLightBg = (flags & 4u) != 0u;

    let aa = 1.0 - smoothstep(
        max(0.20, in.vHalfStrokePx - 0.65 * dpr),
        in.vHalfStrokePx + 0.65 * dpr,
        abs(in.vCrossPx)
    );
    if (aa <= 0.005) {
        discard;
    }

    var dirAlpha = 1.0;
    var rgb = in.vColor.rgb;
    if (isLightBg) {
        rgb = rgb * 0.72;
    }

    if (in.vDirected != 0u) {
        dirAlpha = mix(0.36, 1.0, in.vT);
        rgb = mix(rgb * 0.78, min(vec3<f32>(1.0), rgb * 1.14), in.vT);
        if (animatePulse) {
            let wave = fract(in.vT - u.styleAndFlags.y * 0.55);
            let pulse = exp(-((wave - 0.5) * (wave - 0.5)) * 36.0);
            rgb = min(vec3<f32>(1.0), rgb + vec3<f32>(0.22) * pulse);
            dirAlpha = min(1.0, dirAlpha + 0.25 * pulse);
        }
    }

    let finalAlpha = clamp(aa * in.vColor.a * u.styleAndFlags.x * dirAlpha, 0.0, 1.0);
    if (finalAlpha <= 0.004) {
        discard;
    }
    return vec4<f32>(rgb * finalAlpha, finalAlpha);
}
`;

        this.bindGroupLayout = this.device.createBindGroupLayout({
            label: 'EdgeOverlay_BGL',
            entries: [
                {
                    binding: 0,
                    visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
                    buffer: {
                        type: 'uniform',
                        hasDynamicOffset: true,
                        minBindingSize: EDGE_UNIFORM_BINDING_SIZE,
                    },
                },
                {
                    binding: 1,
                    visibility: GPUShaderStage.VERTEX,
                    buffer: {
                        type: 'uniform',
                        hasDynamicOffset: false,
                        minBindingSize: GLOBAL_FILTER_UNIFORM_BYTES,
                    },
                },
            ],
        });

        const module = this.device.createShaderModule({
            label: 'EdgeOverlay_Shader',
            code: shaderCode,
        });

        this.pipeline = this.device.createRenderPipeline({
            label: 'EdgeOverlay_Pipeline',
            layout: this.device.createPipelineLayout({
                bindGroupLayouts: [this.bindGroupLayout],
            }),
            vertex: {
                module,
                entryPoint: 'vs_main',
                buffers: [
                    {
                        arrayStride: BYTES_PER_EDGE_INSTANCE,
                        stepMode: 'instance',
                        attributes: [
                            { shaderLocation: 0, offset: 0, format: 'float32x4' },
                            { shaderLocation: 1, offset: 16, format: 'float32x4' },
                            { shaderLocation: 2, offset: 32, format: 'float32x2' },
                            { shaderLocation: 3, offset: 40, format: 'uint32x2' },
                        ],
                    },
                ],
            },
            fragment: {
                module,
                entryPoint: 'fs_main',
                targets: [
                    {
                        format: this.rendererWrapper.canvasFormat,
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
            primitive: { topology: 'triangle-strip' },
        });

        this.boundFilterBuffer = this.filterResources.globalFilterBuffer;
        this.bindGroup = this.device.createBindGroup({
            layout: this.bindGroupLayout,
            entries: [
                {
                    binding: 0,
                    resource: {
                        buffer: this.uniformBuffer,
                        offset: 0,
                        size: EDGE_UNIFORM_BINDING_SIZE,
                    },
                },
                {
                    binding: 1,
                    resource: {
                        buffer: this.boundFilterBuffer,
                        offset: 0,
                        size: GLOBAL_FILTER_UNIFORM_BYTES,
                    },
                },
            ],
        });

        this.initialized = true;
        return true;
    }

    private coerceAttrScalar(
        raw: unknown,
        axisField: string,
        categories: Record<string, string[]>
    ): number | null {
        if (raw === null || raw === undefined) return null;
        if (typeof raw === 'number') {
            return Number.isFinite(raw) ? raw : null;
        }
        if (typeof raw === 'string') {
            const dict = categories[axisField];
            const idx = dict ? dict.indexOf(raw) : -1;
            if (idx >= 0) return idx;
            const trimmed = raw.trim();
            if (!trimmed) return null;
            const parsed = Number(trimmed);
            return Number.isFinite(parsed) ? parsed : null;
        }
        return null;
    }

    private resolveSpecEndpointCoord(
        axisField: string,
        pt: { x: number; y: number } | undefined,
        attrs: Record<string, unknown> | undefined,
        _isYAxis: boolean,
        categories: Record<string, string[]>
    ): number | null {
        if (axisField === 'x_u16' || axisField === 'y_u16') {
            if (!pt) return null;
            const v = axisField === 'y_u16' ? pt.y : pt.x;
            return Number.isFinite(v) ? v : null;
        }
        if (attrs === undefined) return null;
        return this.coerceAttrScalar(attrs[axisField], axisField, categories);
    }

    private resolveColumnarEndpointCoord(
        axisField: string,
        xy: Float32Array | Float64Array,
        colAttrs: ColumnarEdgeBatch['sourceAttributes'],
        edgeIdx: number,
        _isYAxis: boolean,
        categories: Record<string, string[]>
    ): number | null {
        if (axisField === 'x_u16' || axisField === 'y_u16') {
            const v = axisField === 'y_u16' ? xy[edgeIdx * 2 + 1] : xy[edgeIdx * 2];
            return Number.isFinite(v) ? v : null;
        }
        if (colAttrs === undefined) return null;
        const col = colAttrs[axisField];
        if (!col || edgeIdx >= col.length) return null;
        return this.coerceAttrScalar(col[edgeIdx], axisField, categories);
    }

    private computeEdgeFlagsWord(
        layer: PackedEdgeLayer,
        rawIdx: number,
        style: Required<EdgeStyleOptions>,
        categories: Record<string, string[]>
    ): number {
        const modeCode = encodeFilterModeCode(style.filterMode);
        const filter = this.filterResources.currentFilter;
        const hasBitmask = this.filterResources.hasUserSlotBitmask;
        const rowMaskReady =
            !hasBitmask ||
            (layer.rowIdEndpointMask !== null &&
                layer.rowIdMaskSeq === this.activeRowIdFilterSeq);

        let isDir = style.directed;
        let hasSrcId = false;
        let hasDstId = false;
        let srcNonGeoOk = true;
        let dstNonGeoOk = true;

        if (layer.batch) {
            const b = layer.batch;
            const ep = b.endpointFlags ? b.endpointFlags[rawIdx] : 0;
            if (b.endpointFlags) {
                hasSrcId = (ep & EP_BATCH_HAS_SRC_ID) !== 0 && Boolean(b.sourceRowIds);
                hasDstId = (ep & EP_BATCH_HAS_DST_ID) !== 0 && Boolean(b.targetRowIds);
                if ((ep & EP_BATCH_HAS_DIR_OVERRIDE) !== 0) {
                    isDir = (ep & EP_BATCH_DIR_VALUE) !== 0;
                }
            } else {
                hasSrcId = Boolean(b.sourceRowIds && rawIdx < b.sourceRowIds.length);
                hasDstId = Boolean(b.targetRowIds && rawIdx < b.targetRowIds.length);
            }
            if (modeCode !== 0) {
                const sSpatialX = b.sourceXY[2 * rawIdx];
                const sSpatialY = b.sourceXY[2 * rawIdx + 1];
                const tSpatialX = b.targetXY[2 * rawIdx];
                const tSpatialY = b.targetXY[2 * rawIdx + 1];
                srcNonGeoOk = evaluateNonGeoFilterColumnarCpu(
                    rawIdx,
                    b.sourceAttributes,
                    filter,
                    categories,
                    sSpatialX,
                    sSpatialY
                );
                dstNonGeoOk = evaluateNonGeoFilterColumnarCpu(
                    rawIdx,
                    b.targetAttributes,
                    filter,
                    categories,
                    tSpatialX,
                    tSpatialY
                );
            }
        } else {
            const e = layer.specs[rawIdx];
            if (e.directed !== undefined) isDir = Boolean(e.directed);
            hasSrcId = parseOptionalRowId64(e.sourceRowId) !== null;
            hasDstId = parseOptionalRowId64(e.targetRowId) !== null;
            if (modeCode !== 0) {
                srcNonGeoOk = evaluateNonGeoFilterCpu(
                    e.sourceAttributes,
                    filter,
                    categories,
                    e.source?.x,
                    e.source?.y
                );
                dstNonGeoOk = evaluateNonGeoFilterCpu(
                    e.targetAttributes,
                    filter,
                    categories,
                    e.target?.x,
                    e.target?.y
                );
            }
        }

        if (modeCode !== 0 && hasBitmask) {
            if (hasSrcId) {
                if (!rowMaskReady || (layer.rowIdEndpointMask![rawIdx] & 1) === 0) {
                    srcNonGeoOk = false;
                }
            }
            if (hasDstId) {
                if (!rowMaskReady || (layer.rowIdEndpointMask![rawIdx] & 2) === 0) {
                    dstNonGeoOk = false;
                }
            }
        }

        return (
            ((isDir ? INSTANCE_FLAG_DIRECTED : 0) |
                ((modeCode & 3) << 1) |
                (srcNonGeoOk ? INSTANCE_FLAG_SRC_NON_GEO_OK : 0) |
                (dstNonGeoOk ? INSTANCE_FLAG_DST_NON_GEO_OK : 0) |
                (hasSrcId ? INSTANCE_FLAG_HAS_SRC_ROW_ID : 0) |
                (hasDstId ? INSTANCE_FLAG_HAS_DST_ROW_ID : 0)) >>>
            0
        );
    }

    private patchLayerNonGeoFlags(
        layer: PackedEdgeLayer,
        style: Required<EdgeStyleOptions>,
        tileStore: TileGpuStore
    ): void {
        layer.packedNonGeoRev = this.filterResources.nonGeoFilterRevision;
        if (
            layer.instanceCount <= 0 ||
            !layer.cpuPackedBuf ||
            !layer.packedEdgeIndices ||
            !layer.gpuBuffer
        ) {
            return;
        }
        const u32 = new Uint32Array(layer.cpuPackedBuf);
        const cats = tileStore.categoricalDictionaries;
        const n = layer.instanceCount;
        for (let validIdx = 0; validIdx < n; validIdx++) {
            const rawIdx = layer.packedEdgeIndices[validIdx];
            const idx11 = validIdx * 12 + 11;
            u32[idx11] = (
                (u32[idx11] & 0xffffff80) |
                (this.computeEdgeFlagsWord(layer, rawIdx, style, cats) & 0x7f)
            ) >>> 0;
        }
        this.device.queue.writeBuffer(
            layer.gpuBuffer,
            0,
            layer.cpuPackedBuf,
            0,
            n * BYTES_PER_EDGE_INSTANCE
        );
    }

    private evaluateEndpointColorHex(
        rawAttrVal: unknown,
        spatialX: number | undefined,
        spatialY: number | undefined,
        tileStore: TileGpuStore,
        projCtx: AxisProjectionContext,
        catLookup: Map<string, number> | null
    ): number | null {
        const colorCfg = tileStore.currentConfig.color;
        const colorField = colorCfg.field;
        if (!colorField) return null;

        const dict = tileStore.categoricalDictionaries[colorField];
        if (dict && dict.length > 0) {
            if (typeof rawAttrVal === 'string') {
                const idx = catLookup ? (catLookup.get(rawAttrVal) ?? -1) : dict.indexOf(rawAttrVal);
                if (idx >= 0) return tileStore.getCategoryColorHex(idx);
                const trimmed = rawAttrVal.trim();
                if (!trimmed) return null;
                const parsed = Number(trimmed);
                if (Number.isFinite(parsed) && parsed >= 0) {
                    return tileStore.getCategoryColorHex(
                        Math.min(dict.length - 1, Math.trunc(parsed))
                    );
                }
                return null;
            }
            if (typeof rawAttrVal === 'number' && Number.isFinite(rawAttrVal) && rawAttrVal >= 0) {
                return tileStore.getCategoryColorHex(
                    Math.min(dict.length - 1, Math.trunc(rawAttrVal))
                );
            }
            return null;
        }

        let shiftedVal: number;
        if (colorField === 'x_u16' || colorField === 'y_u16') {
            if (
                spatialX === undefined ||
                spatialY === undefined ||
                !Number.isFinite(spatialX) ||
                !Number.isFinite(spatialY)
            ) {
                return null;
            }
            const db = projCtx.dataBounds;
            const rb = projCtx.rootBounds;
            if (colorField === 'x_u16') {
                const minX = db ? db.min_x : rb.minX;
                const spanX = (db ? db.max_x : rb.maxX) - minX;
                shiftedVal = Math.abs(spanX) < 1e-12 ? 0.5 : (spatialX - minX) / spanX;
            } else {
                const minY = db ? db.min_y : rb.minY;
                const maxY = db ? db.max_y : rb.maxY;
                const spanY = maxY - minY;
                shiftedVal =
                    Math.abs(spanY) < 1e-12
                        ? 0.5
                        : db
                          ? (maxY - spatialY) / spanY
                          : projCtx.effectiveFlipY
                            ? (spatialY - minY) / spanY
                            : (maxY - spatialY) / spanY;
            }
        } else {
            if (rawAttrVal === null || rawAttrVal === undefined || typeof rawAttrVal === 'boolean') {
                return null;
            }
            let num: number;
            if (typeof rawAttrVal === 'number') {
                num = rawAttrVal;
            } else if (typeof rawAttrVal === 'string') {
                const trimmed = rawAttrVal.trim();
                if (!trimmed) return null;
                num = Number(trimmed);
            } else {
                return null;
            }
            if (!Number.isFinite(num)) return null;
            shiftedVal = num - (tileStore.colOrigins[colorField] ?? 0);
        }

        const dom0 = colorCfg.domain[0];
        const rawSpan = colorCfg.domain[1] - dom0;
        const safeSpan = Math.abs(rawSpan) < 1e-6 ? 1e-6 : rawSpan;
        let t = Math.max(0.0, Math.min(1.0, (shiftedVal - dom0) / safeSpan));
        if (tileStore.invertColorScale) t = 1.0 - t;
        return evaluateColorRampHex24(t, colorCfg.range, tileStore.customColorStops);
    }

    private ensureLayerPacked(
        layer: PackedEdgeLayer,
        style: Required<EdgeStyleOptions>,
        projCtx: AxisProjectionContext,
        prevProjCtx: AxisProjectionContext | null,
        tileStore: TileGpuStore,
        axisKey: string
    ): void {
        if (layer.rawCount === 0) {
            this.releaseLayerBuffers(layer, false);
            return;
        }
        if (layer.isPackedForAxisKey && layer.packedAxisKey === axisKey) {
            if (layer.packedNonGeoRev !== this.filterResources.nonGeoFilterRevision) {
                this.patchLayerNonGeoFlags(layer, style, tileStore);
            }
            return;
        }

        const nMax = layer.rawCount;
        const scratchBuf = new ArrayBuffer(nMax * BYTES_PER_EDGE_INSTANCE);
        const f32 = new Float32Array(scratchBuf);
        const u32 = new Uint32Array(scratchBuf);
        const scratchIndices = new Uint32Array(nMax);

        let anchorX = 0;
        let anchorY = 0;
        let prevAnchorX = 0;
        let prevAnchorY = 0;
        let anchorSet = false;

        const wDom0 = style.weightDomain[0];
        const wSpan = Math.max(1e-9, style.weightDomain[1] - wDom0);
        const cats = tileStore.categoricalDictionaries;
        const batch = layer.batch;
        const colorMode = style.colorMode;
        const activeColorField = tileStore.currentConfig.color.field;
        const activeColorDict =
            colorMode !== 'uniform' && activeColorField
                ? cats[activeColorField]
                : undefined;
        let catColorMap: Map<string, number> | null = null;
        if (activeColorDict && activeColorDict.length > 0) {
            catColorMap = new Map<string, number>();
            for (let ci = 0; ci < activeColorDict.length; ci++) {
                catColorMap.set(activeColorDict[ci], ci);
            }
        }

        let validCount = 0;
        for (let i = 0; i < nMax; i++) {
            let sx: number | null;
            let sy: number | null;
            let tx: number | null;
            let ty: number | null;

            if (batch) {
                sx = this.resolveColumnarEndpointCoord(
                    projCtx.xAxis.field,
                    batch.sourceXY,
                    batch.sourceAttributes,
                    i,
                    false,
                    cats
                );
                sy = this.resolveColumnarEndpointCoord(
                    projCtx.yAxis.field,
                    batch.sourceXY,
                    batch.sourceAttributes,
                    i,
                    true,
                    cats
                );
                tx = this.resolveColumnarEndpointCoord(
                    projCtx.xAxis.field,
                    batch.targetXY,
                    batch.targetAttributes,
                    i,
                    false,
                    cats
                );
                ty = this.resolveColumnarEndpointCoord(
                    projCtx.yAxis.field,
                    batch.targetXY,
                    batch.targetAttributes,
                    i,
                    true,
                    cats
                );
            } else {
                const e = layer.specs[i];
                sx = this.resolveSpecEndpointCoord(
                    projCtx.xAxis.field,
                    e.source,
                    e.sourceAttributes,
                    false,
                    cats
                );
                sy = this.resolveSpecEndpointCoord(
                    projCtx.yAxis.field,
                    e.source,
                    e.sourceAttributes,
                    true,
                    cats
                );
                tx = this.resolveSpecEndpointCoord(
                    projCtx.xAxis.field,
                    e.target,
                    e.targetAttributes,
                    false,
                    cats
                );
                ty = this.resolveSpecEndpointCoord(
                    projCtx.yAxis.field,
                    e.target,
                    e.targetAttributes,
                    true,
                    cats
                );
            }
            if (sx === null || sy === null || tx === null || ty === null) continue;

            const curS = projectDataToWorld64(sx, sy, projCtx, true);
            const curT = projectDataToWorld64(tx, ty, projCtx, true);

            let prevS = curS;
            let prevT = curT;
            if (prevProjCtx) {
                let psx: number | null;
                let psy: number | null;
                let ptx: number | null;
                let pty: number | null;
                if (batch) {
                    psx = this.resolveColumnarEndpointCoord(
                        prevProjCtx.xAxis.field,
                        batch.sourceXY,
                        batch.sourceAttributes,
                        i,
                        false,
                        cats
                    );
                    psy = this.resolveColumnarEndpointCoord(
                        prevProjCtx.yAxis.field,
                        batch.sourceXY,
                        batch.sourceAttributes,
                        i,
                        true,
                        cats
                    );
                    ptx = this.resolveColumnarEndpointCoord(
                        prevProjCtx.xAxis.field,
                        batch.targetXY,
                        batch.targetAttributes,
                        i,
                        false,
                        cats
                    );
                    pty = this.resolveColumnarEndpointCoord(
                        prevProjCtx.yAxis.field,
                        batch.targetXY,
                        batch.targetAttributes,
                        i,
                        true,
                        cats
                    );
                } else {
                    const e = layer.specs[i];
                    psx = this.resolveSpecEndpointCoord(
                        prevProjCtx.xAxis.field,
                        e.source,
                        e.sourceAttributes,
                        false,
                        cats
                    );
                    psy = this.resolveSpecEndpointCoord(
                        prevProjCtx.yAxis.field,
                        e.source,
                        e.sourceAttributes,
                        true,
                        cats
                    );
                    ptx = this.resolveSpecEndpointCoord(
                        prevProjCtx.xAxis.field,
                        e.target,
                        e.targetAttributes,
                        false,
                        cats
                    );
                    pty = this.resolveSpecEndpointCoord(
                        prevProjCtx.yAxis.field,
                        e.target,
                        e.targetAttributes,
                        true,
                        cats
                    );
                }
                if (psx === null || psy === null || ptx === null || pty === null) {
                    continue;
                }
                prevS = projectDataToWorld64(psx, psy, prevProjCtx, true);
                prevT = projectDataToWorld64(ptx, pty, prevProjCtx, true);
            }

            if (!anchorSet) {
                anchorX = curS.worldX;
                anchorY = curS.worldY;
                prevAnchorX = prevS.worldX;
                prevAnchorY = prevS.worldY;
                anchorSet = true;
            }

            const base = validCount * (BYTES_PER_EDGE_INSTANCE / 4);
            f32[base + 0] = curS.worldX - anchorX;
            f32[base + 1] = curS.worldY - anchorY;
            f32[base + 2] = curT.worldX - anchorX;
            f32[base + 3] = curT.worldY - anchorY;

            f32[base + 4] = prevS.worldX - prevAnchorX;
            f32[base + 5] = prevS.worldY - prevAnchorY;
            f32[base + 6] = prevT.worldX - prevAnchorX;
            f32[base + 7] = prevT.worldY - prevAnchorY;

            let rawW: number | undefined;
            let rawCurv: number | undefined;
            let rawColor: number | undefined;
            if (batch) {
                if (batch.weights && i < batch.weights.length) rawW = batch.weights[i];
                if (batch.curvatures && i < batch.curvatures.length) rawCurv = batch.curvatures[i];
                if (batch.colorHexes && i < batch.colorHexes.length) {
                    const useOverride = batch.endpointFlags
                        ? (batch.endpointFlags[i] & EP_BATCH_HAS_COLOR_OVERRIDE) !== 0
                        : true;
                    if (useOverride) rawColor = batch.colorHexes[i];
                }
            } else {
                const e = layer.specs[i];
                rawW = e.weight;
                rawCurv = e.curvature;
                rawColor = e.colorHex;
            }

            const hasWeight = rawW !== undefined && Number.isFinite(rawW);
            const normW = hasWeight
                ? Math.max(0.0, Math.min(1.0, (rawW! - wDom0) / wSpan))
                : 0.5;
            const weightAlpha = hasWeight ? 0.45 + 0.55 * normW : 1.0;

            const fallbackHex = rawColor !== undefined ? rawColor : style.colorHex;
            let srcHex = fallbackHex;
            let dstHex = fallbackHex;
            if (colorMode !== 'uniform') {
                let rawSrcColorVal: unknown;
                let rawDstColorVal: unknown;
                let sSpatialX: number | undefined;
                let sSpatialY: number | undefined;
                let tSpatialX: number | undefined;
                let tSpatialY: number | undefined;
                if (batch) {
                    sSpatialX = batch.sourceXY[2 * i];
                    sSpatialY = batch.sourceXY[2 * i + 1];
                    tSpatialX = batch.targetXY[2 * i];
                    tSpatialY = batch.targetXY[2 * i + 1];
                    const sCol = activeColorField ? batch.sourceAttributes?.[activeColorField] : undefined;
                    const tCol = activeColorField ? batch.targetAttributes?.[activeColorField] : undefined;
                    if (sCol && i < sCol.length) rawSrcColorVal = sCol[i];
                    if (tCol && i < tCol.length) rawDstColorVal = tCol[i];
                } else {
                    const e = layer.specs[i];
                    sSpatialX = e.source?.x;
                    sSpatialY = e.source?.y;
                    tSpatialX = e.target?.x;
                    tSpatialY = e.target?.y;
                    rawSrcColorVal = activeColorField ? e.sourceAttributes?.[activeColorField] : undefined;
                    rawDstColorVal = activeColorField ? e.targetAttributes?.[activeColorField] : undefined;
                }

                if (colorMode === 'source' || colorMode === 'gradient') {
                    const evalS = this.evaluateEndpointColorHex(
                        rawSrcColorVal,
                        sSpatialX,
                        sSpatialY,
                        tileStore,
                        projCtx,
                        catColorMap
                    );
                    if (evalS !== null) srcHex = evalS;
                }
                if (colorMode === 'target') {
                    const evalT = this.evaluateEndpointColorHex(
                        rawDstColorVal,
                        tSpatialX,
                        tSpatialY,
                        tileStore,
                        projCtx,
                        catColorMap
                    );
                    srcHex = evalT !== null ? evalT : fallbackHex;
                    dstHex = srcHex;
                } else if (colorMode === 'gradient') {
                    const evalT = this.evaluateEndpointColorHex(
                        rawDstColorVal,
                        tSpatialX,
                        tSpatialY,
                        tileStore,
                        projCtx,
                        catColorMap
                    );
                    dstHex = evalT !== null ? evalT : srcHex;
                } else {
                    dstHex = srcHex;
                }
            }

            const lowFlags = this.computeEdgeFlagsWord(layer, i, style, cats) & 0x7f;
            f32[base + 8] = normW;
            f32[base + 9] =
                rawCurv !== undefined && Number.isFinite(rawCurv)
                    ? Math.max(-1.5, Math.min(1.5, rawCurv))
                    : style.curvature;
            u32[base + 10] = packColorRgbaU32(srcHex, weightAlpha);
            u32[base + 11] =
                dstHex !== srcHex
                    ? ((lowFlags | INSTANCE_FLAG_HAS_DST_COLOR | packRgb24BgrShift8(dstHex)) >>> 0)
                    : (lowFlags >>> 0);
            scratchIndices[validCount] = i;
            validCount++;
        }

        layer.anchorWorldX = anchorX;
        layer.anchorWorldY = anchorY;
        layer.prevAnchorWorldX = prevAnchorX;
        layer.prevAnchorWorldY = prevAnchorY;
        layer.instanceCount = validCount;
        layer.packedAxisKey = axisKey;
        layer.isPackedForAxisKey = true;
        layer.packedNonGeoRev = this.filterResources.nonGeoFilterRevision;

        if (validCount === 0) {
            this.releaseLayerBuffers(layer, false);
            return;
        }

        const requiredBytes = validCount * BYTES_PER_EDGE_INSTANCE;
        layer.cpuPackedBuf =
            validCount === nMax ? scratchBuf : scratchBuf.slice(0, requiredBytes);
        layer.packedEdgeIndices =
            validCount === nMax ? scratchIndices : scratchIndices.slice(0, validCount);

        if (layer.gpuBuffer && layer.gpuBuffer.size !== requiredBytes) {
            layer.gpuBuffer.destroy();
            layer.gpuBuffer = null;
        }
        if (!layer.gpuBuffer) {
            layer.gpuBuffer = this.device.createBuffer({
                label: 'EdgeOverlay_InstanceVertices',
                size: requiredBytes,
                usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
            });
        }
        this.device.queue.writeBuffer(layer.gpuBuffer, 0, layer.cpuPackedBuf, 0, requiredBytes);
    }

    private drawLayer(
        encoder: GPUCommandEncoder,
        targetView: GPUTextureView,
        layer: PackedEdgeLayer,
        style: Required<EdgeStyleOptions>,
        slotIndex: 0 | 1 | 2,
        camLeft: number,
        camTop: number,
        invSpanX: number,
        invSpanY: number,
        screenW: number,
        screenH: number,
        dpr: number,
        isTransitioning: boolean,
        transitionT: number,
        lightBackground: boolean,
        allowUnselectedDim: boolean,
        globalTime: number
    ): void {
        if (!layer.gpuBuffer || layer.instanceCount <= 0 || !this.uniformBuffer || !this.bindGroup) {
            return;
        }

        const minW = Array.isArray(style.width) ? style.width[0] : style.width;
        const maxW = Array.isArray(style.width) ? style.width[1] : style.width;
        const flags =
            (isTransitioning ? 1 : 0) |
            (style.animatePulse ? 2 : 0) |
            (lightBackground ? 4 : 0) |
            (allowUnselectedDim ? 8 : 0);

        const base = slotIndex * (EDGE_UNIFORM_SLOT_STRIDE / 4);
        this.uniformF32[base + 0] = layer.anchorWorldX - camLeft;
        this.uniformF32[base + 1] = camTop - layer.anchorWorldY;
        this.uniformF32[base + 2] = layer.prevAnchorWorldX - camLeft;
        this.uniformF32[base + 3] = camTop - layer.prevAnchorWorldY;

        this.uniformF32[base + 4] = invSpanX;
        this.uniformF32[base + 5] = invSpanY;
        this.uniformF32[base + 6] = screenW;
        this.uniformF32[base + 7] = screenH;

        this.uniformF32[base + 8] = dpr;
        this.uniformF32[base + 9] = minW;
        this.uniformF32[base + 10] = maxW;
        this.uniformF32[base + 11] = transitionT;

        this.uniformF32[base + 12] = style.opacity;
        this.uniformF32[base + 13] = globalTime;
        this.uniformF32[base + 14] = flags;
        this.uniformF32[base + 15] = slotIndex === 0 ? this.egoFocusStaticOpacityMul : 1.0;

        const byteOff = slotIndex * EDGE_UNIFORM_SLOT_STRIDE;
        this.device.queue.writeBuffer(
            this.uniformBuffer,
            byteOff,
            this.uniformStaging,
            byteOff,
            EDGE_UNIFORM_BINDING_SIZE
        );

        const passLabel =
            slotIndex === 0
                ? 'EdgeOverlay_StaticPass'
                : slotIndex === 1
                  ? 'EdgeOverlay_PinnedEgoPass'
                  : 'EdgeOverlay_HoverEgoPass';
        const pass = encoder.beginRenderPass({
            label: passLabel,
            colorAttachments: [
                {
                    view: targetView,
                    loadOp: 'load',
                    storeOp: 'store',
                },
            ],
        });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, this.bindGroup, [byteOff]);
        pass.setVertexBuffer(0, layer.gpuBuffer);
        pass.draw(VERTS_PER_INSTANCE, layer.instanceCount, 0, 0);
        pass.end();
    }

    private resolveEffectivePlacement(
        style: Required<EdgeStyleOptions>,
        tileStore: TileGpuStore
    ): 'below' | 'above' {
        if (style.layer === 'below') return 'below';
        if (style.layer === 'above') return 'above';
        return tileStore.computeMode === 1 && tileStore.pointShape === 'disc'
            ? 'below'
            : 'above';
    }

    public hasLayersForPlacement(
        placement: 'below' | 'above',
        tileStore: TileGpuStore
    ): boolean {
        if (this.disposed) return false;
        const staticMatches =
            this.staticLayer.rawCount > 0 &&
            this.resolveEffectivePlacement(this.staticStyle, tileStore) === placement;
        const pinnedMatches =
            this.pinnedEgoLayer.rawCount > 0 &&
            this.resolveEffectivePlacement(this.pinnedStyle, tileStore) === placement;
        const hoverMatches =
            this.hoverEgoLayer.rawCount > 0 &&
            this.resolveEffectivePlacement(this.hoverStyle, tileStore) === placement;
        return staticMatches || pinnedMatches || hoverMatches;
    }

    public encodePass(
        encoder: GPUCommandEncoder,
        targetView: GPUTextureView,
        camera: Camera2D,
        tileStore: TileGpuStore,
        projCtx: AxisProjectionContext,
        prevProjCtx: AxisProjectionContext | null,
        placement: 'all' | 'below' | 'above' = 'all'
    ): void {
        if (this.disposed) return;
        const wantStatic =
            this.staticLayer.rawCount > 0 &&
            (placement === 'all' ||
                this.resolveEffectivePlacement(this.staticStyle, tileStore) === placement);
        const wantPinned =
            this.pinnedEgoLayer.rawCount > 0 &&
            (placement === 'all' ||
                this.resolveEffectivePlacement(this.pinnedStyle, tileStore) === placement);
        const wantHover =
            this.hoverEgoLayer.rawCount > 0 &&
            (placement === 'all' ||
                this.resolveEffectivePlacement(this.hoverStyle, tileStore) === placement);
        if (!wantStatic && !wantPinned && !wantHover) return;
        if (!this.init() || !this.uniformBuffer || !this.bindGroup) return;

        const computeMode = tileStore.computeMode;
        const allowUnselectedDim = computeMode === 0 || computeMode === 1;
        const isTransitioning = Boolean(prevProjCtx) && tileStore.isTransitioning;
        const effPrevCtx = isTransitioning ? prevProjCtx : null;

        const db = projCtx.dataBounds;
        const rb = projCtx.rootBounds;
        const xOrig = projCtx.colOrigins?.[projCtx.xAxis.field] ?? 0;
        const yOrig = projCtx.colOrigins?.[projCtx.yAxis.field] ?? 0;
        const baseAxisKey = [
            projCtx.xAxis.field,
            projCtx.xAxis.transform,
            projCtx.xAxis.domain[0],
            projCtx.xAxis.domain[1],
            projCtx.xAxis.range[0],
            projCtx.xAxis.range[1],
            xOrig,
            projCtx.yAxis.field,
            projCtx.yAxis.transform,
            projCtx.yAxis.domain[0],
            projCtx.yAxis.domain[1],
            projCtx.yAxis.range[0],
            projCtx.yAxis.range[1],
            yOrig,
            projCtx.effectiveFlipY ? 1 : 0,
            db ? `${db.min_x},${db.max_x},${db.min_y},${db.max_y}` : 'nodb',
            `${rb.minX},${rb.maxX},${rb.minY},${rb.maxY}`,
            effPrevCtx
                ? `${effPrevCtx.xAxis.field}:${effPrevCtx.xAxis.transform}:${effPrevCtx.xAxis.domain[0]}:${effPrevCtx.xAxis.domain[1]}:${effPrevCtx.xAxis.range[0]}:${effPrevCtx.xAxis.range[1]}:${effPrevCtx.yAxis.field}:${effPrevCtx.yAxis.transform}:${effPrevCtx.yAxis.domain[0]}:${effPrevCtx.yAxis.domain[1]}:${effPrevCtx.yAxis.range[0]}:${effPrevCtx.yAxis.range[1]}:${effPrevCtx.effectiveFlipY ? 1 : 0}`
                : 'static',
        ].join('|');

        const colorCfg = tileStore.currentConfig.color;
        const colorOrigin = tileStore.colOrigins[colorCfg.field] ?? 0;
        const colorRangeKey = Array.isArray(colorCfg.range)
            ? colorCfg.range.join(',')
            : colorCfg.range;
        const colorDictLen = tileStore.categoricalDictionaries[colorCfg.field]?.length ?? 0;
        const buildLayerKey = (st: Required<EdgeStyleOptions>): string =>
            st.colorMode === 'uniform'
                ? baseAxisKey
                : `${baseAxisKey}|cm:${st.colorMode}:${colorCfg.field}:${colorCfg.domain[0]}:${colorCfg.domain[1]}:${colorOrigin}:${colorRangeKey}:${tileStore.invertColorScale ? 1 : 0}:${colorDictLen}:${tileStore.customColorStops.join(',')}`;

        if (wantStatic) {
            this.ensureLayerPacked(
                this.staticLayer,
                this.staticStyle,
                projCtx,
                effPrevCtx,
                tileStore,
                buildLayerKey(this.staticStyle)
            );
        }
        if (wantPinned) {
            this.ensureLayerPacked(
                this.pinnedEgoLayer,
                this.pinnedStyle,
                projCtx,
                effPrevCtx,
                tileStore,
                buildLayerKey(this.pinnedStyle)
            );
        }
        if (wantHover) {
            this.ensureLayerPacked(
                this.hoverEgoLayer,
                this.hoverStyle,
                projCtx,
                effPrevCtx,
                tileStore,
                buildLayerKey(this.hoverStyle)
            );
        }

        const canvas = this.rendererWrapper.canvas;
        const screenW = Math.max(1, canvas.width);
        const screenH = Math.max(1, canvas.height);
        const dpr = Math.max(1, this.rendererWrapper.dpr);

        const camLeft = camera.position.x + camera.left / camera.zoom;
        const camRight = camera.position.x + camera.right / camera.zoom;
        const camBottom = camera.position.y + camera.bottom / camera.zoom;
        const camTop = camera.position.y + camera.top / camera.zoom;
        const invSpanX = 1.0 / Math.max(1e-12, camRight - camLeft);
        const invSpanY = 1.0 / Math.max(1e-12, camTop - camBottom);

        if (wantStatic && this.staticLayer.instanceCount > 0) {
            this.drawLayer(
                encoder,
                targetView,
                this.staticLayer,
                this.staticStyle,
                0,
                camLeft,
                camTop,
                invSpanX,
                invSpanY,
                screenW,
                screenH,
                dpr,
                isTransitioning,
                tileStore.transitionT,
                tileStore.lightBackground,
                allowUnselectedDim,
                tileStore.globalTimeSec
            );
        }
        if (wantPinned && this.pinnedEgoLayer.instanceCount > 0) {
            this.drawLayer(
                encoder,
                targetView,
                this.pinnedEgoLayer,
                this.pinnedStyle,
                1,
                camLeft,
                camTop,
                invSpanX,
                invSpanY,
                screenW,
                screenH,
                dpr,
                isTransitioning,
                tileStore.transitionT,
                tileStore.lightBackground,
                allowUnselectedDim,
                tileStore.globalTimeSec
            );
        }
        if (wantHover && this.hoverEgoLayer.instanceCount > 0) {
            this.drawLayer(
                encoder,
                targetView,
                this.hoverEgoLayer,
                this.hoverStyle,
                2,
                camLeft,
                camTop,
                invSpanX,
                invSpanY,
                screenW,
                screenH,
                dpr,
                isTransitioning,
                tileStore.transitionT,
                tileStore.lightBackground,
                allowUnselectedDim,
                tileStore.globalTimeSec
            );
        }
    }

    /**
     * Extracts 1-hop incident `EdgeSpec`s for `hubHit` directly from `staticLayer` when
     * `egoFocusMode === 'isolate'` is used on a standalone static-edge plot without `resolveEdges`.
     */
    public extractStaticIncidentEdges(
        hubHit: PointHitEvent,
        maxEdges = 2048
    ): EdgeSpec[] {
        const hubId64 = parseOptionalRowId64(hubHit.rowIdBigInt ?? hubHit.rowId);
        if (hubId64 === null || this.staticLayer.rawCount <= 0) return [];
        const out: EdgeSpec[] = [];
        const layer = this.staticLayer;

        if (layer.batch) {
            const b = layer.batch;
            const ep = b.endpointFlags;
            if (!b.sourceRowIds && !b.targetRowIds) return [];
            for (let i = 0; i < layer.rawCount && out.length < maxEdges; i++) {
                const hasSrc = ep
                    ? (ep[i] & EP_BATCH_HAS_SRC_ID) !== 0 && Boolean(b.sourceRowIds)
                    : Boolean(b.sourceRowIds && i < b.sourceRowIds.length);
                const hasDst = ep
                    ? (ep[i] & EP_BATCH_HAS_DST_ID) !== 0 && Boolean(b.targetRowIds)
                    : Boolean(b.targetRowIds && i < b.targetRowIds.length);
                const sRaw = hasSrc && b.sourceRowIds ? b.sourceRowIds[i] : undefined;
                const tRaw = hasDst && b.targetRowIds ? b.targetRowIds[i] : undefined;
                const sId =
                    sRaw !== undefined
                        ? typeof sRaw === 'bigint'
                            ? BigInt.asUintN(64, sRaw)
                            : BigInt(sRaw >>> 0)
                        : null;
                const tId =
                    tRaw !== undefined
                        ? typeof tRaw === 'bigint'
                            ? BigInt.asUintN(64, tRaw)
                            : BigInt(tRaw >>> 0)
                        : null;
                if (sId !== hubId64 && tId !== hubId64) continue;

                const sAttrs: Record<string, unknown> = {};
                const tAttrs: Record<string, unknown> = {};
                if (b.sourceAttributes) {
                    for (const [col, arr] of Object.entries(b.sourceAttributes)) {
                        if (arr && i < arr.length) sAttrs[col] = arr[i];
                    }
                }
                if (b.targetAttributes) {
                    for (const [col, arr] of Object.entries(b.targetAttributes)) {
                        if (arr && i < arr.length) tAttrs[col] = arr[i];
                    }
                }
                let colorHex: number | undefined;
                if (b.colorHexes && i < b.colorHexes.length) {
                    const useOverride = ep ? (ep[i] & EP_BATCH_HAS_COLOR_OVERRIDE) !== 0 : true;
                    if (useOverride) colorHex = b.colorHexes[i];
                }
                let directed: boolean | undefined;
                if (ep && (ep[i] & EP_BATCH_HAS_DIR_OVERRIDE) !== 0) {
                    directed = (ep[i] & EP_BATCH_DIR_VALUE) !== 0;
                }
                out.push({
                    ...(sRaw !== undefined ? { sourceRowId: sRaw } : {}),
                    ...(tRaw !== undefined ? { targetRowId: tRaw } : {}),
                    source: { x: b.sourceXY[2 * i], y: b.sourceXY[2 * i + 1] },
                    target: { x: b.targetXY[2 * i], y: b.targetXY[2 * i + 1] },
                    ...(Object.keys(sAttrs).length > 0 ? { sourceAttributes: sAttrs } : {}),
                    ...(Object.keys(tAttrs).length > 0 ? { targetAttributes: tAttrs } : {}),
                    ...(b.weights && i < b.weights.length && Number.isFinite(b.weights[i])
                        ? { weight: b.weights[i] }
                        : {}),
                    ...(b.curvatures && i < b.curvatures.length && Number.isFinite(b.curvatures[i])
                        ? { curvature: b.curvatures[i] }
                        : {}),
                    ...(colorHex !== undefined ? { colorHex } : {}),
                    ...(directed !== undefined ? { directed } : {}),
                });
            }
            return out;
        }

        for (let i = 0; i < layer.rawCount && out.length < maxEdges; i++) {
            const e = layer.specs[i];
            const sId = parseOptionalRowId64(e.sourceRowId);
            const tId = parseOptionalRowId64(e.targetRowId);
            if (sId === hubId64 || tId === hubId64) {
                out.push(e);
            }
        }
        return out;
    }

    public getLiveGpuBytes(): number {
        return (
            (this.uniformBuffer?.size ?? 0) +
            (this.staticLayer.gpuBuffer?.size ?? 0) +
            (this.pinnedEgoLayer.gpuBuffer?.size ?? 0) +
            (this.hoverEgoLayer.gpuBuffer?.size ?? 0)
        );
    }

    public getRetainedCpuBytes(): number {
        let total = 0;
        for (const layer of [this.staticLayer, this.pinnedEgoLayer, this.hoverEgoLayer]) {
            total += layer.cpuPackedBuf?.byteLength ?? 0;
            total += layer.packedEdgeIndices?.byteLength ?? 0;
            total += layer.rowIdEndpointMask?.byteLength ?? 0;
            total += estimateColumnarBatchCpuBytes(layer.batch);
        }
        return total;
    }

    public dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        if (this.uniformBuffer) {
            this.uniformBuffer.destroy();
            this.uniformBuffer = null;
        }
        this.releaseLayerBuffers(this.staticLayer, true);
        this.releaseLayerBuffers(this.pinnedEgoLayer, true);
        this.releaseLayerBuffers(this.hoverEgoLayer, true);
        this.bindGroup = null;
        this.boundFilterBuffer = null;
        this.initialized = false;
    }
}
