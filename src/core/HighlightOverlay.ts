import { parseOptionalRowId64, type AxisProjectionContext } from './FilterGpuResources.ts';
import type { Camera2D, Renderer } from './Renderer.ts';
import type { InternalAxisConfig, TileGpuStore } from './TileGpuStore.ts';

export const MAX_OVERLAY_MARKERS = 64;
export const MAX_NEIGHBOR_HIT_MARKERS = 2048;
const FLOATS_PER_MARKER = 8; // posAndScreen.xyzw, ringParams.xyzw

export interface HighlightMarkerSpec {
    kind: 'hover' | 'selected' | 'neighbor';
    rowId: number;
    rowIdBigInt?: bigint;
    rawRowIdx: number;
    tileZ: number;
    tileX: number;
    tileY: number;
    xU16: number;
    yU16: number;
    /** Data-space spatial coordinates for unloaded neighbor markers (`rawRowIdx < 0`). */
    spatialX?: number;
    spatialY?: number;
    /** `true` ONLY on transient undecoded GPU hover markers before `decodeTileRow` resolves. */
    pendingDecode?: boolean;
    attributes: Record<string, unknown>;
}

function pcgHashJS(vIn: number): number {
    const state = (Math.imul(vIn >>> 0, 747796405) + 2891336453) >>> 0;
    const shift = ((state >>> 28) + 4) >>> 0;
    const word = Math.imul((state >>> shift) ^ state, 277803737) >>> 0;
    const res = ((word >>> 22) ^ word) >>> 0;
    return res / 4294967295.0;
}

export function isSameHighlightMarker(a: HighlightMarkerSpec, b: HighlightMarkerSpec): boolean {
    if (a.pendingDecode || b.pendingDecode) {
        return (
            a.rawRowIdx >= 0 &&
            b.rawRowIdx >= 0 &&
            a.tileZ === b.tileZ &&
            a.tileX === b.tileX &&
            a.tileY === b.tileY &&
            a.rawRowIdx === b.rawRowIdx
        );
    }
    if (
        a.rawRowIdx >= 0 &&
        b.rawRowIdx >= 0 &&
        a.tileZ === b.tileZ &&
        a.tileX === b.tileX &&
        a.tileY === b.tileY &&
        a.rawRowIdx === b.rawRowIdx
    ) {
        return true;
    }
    const idA = parseOptionalRowId64(a.rowIdBigInt ?? a.rowId);
    const idB = parseOptionalRowId64(b.rowIdBigInt ?? b.rowId);
    return idA !== null && idB !== null && idA === idB;
}

/**
 * Plain-WebGPU Hover, Selection & 1-Hop Neighbor Ring Overlay (`D9` + `v0.1.3`).
 *
 * Renders crisp anti-aliased dual-contrast rings over picked, hovered, and 1-hop ego-neighbor
 * points (`0` = cyan hover, `1` = gold selected, `2` = emerald-teal neighbor) using
 * `loadOp: 'load'` in the same `GPUCommandEncoder` as `ComputeRasterizer`, tracking
 * pan, deep-zoom (`Float64` RTC), unloaded deep-tile neighbor coordinates, and 2-second
 * smoothstep axis transitions with `0 B` per-frame overhead when no markers are active.
 */
export class HighlightOverlay {
    private rendererWrapper: Renderer;
    private device!: GPUDevice;
    private pipeline!: GPURenderPipeline;
    private bindGroupLayout!: GPUBindGroupLayout;
    private markerBuffer: GPUBuffer | null = null;
    private bindGroup: GPUBindGroup | null = null;
    private stagingF32 = new Float32Array(MAX_OVERLAY_MARKERS * FLOATS_PER_MARKER);

    public hoverMarker: HighlightMarkerSpec | null = null;
    public selectedMarkers: HighlightMarkerSpec[] = [];
    public neighborMarkers: HighlightMarkerSpec[] = [];
    /** Suppresses GPU teal neighbor rings in `'isolate'` focus mode while retaining CPU click-to-hop targets. */
    public showNeighborRings = true;

    private initialized = false;
    private disposed = false;

    constructor(rendererWrapper: Renderer) {
        this.rendererWrapper = rendererWrapper;
    }

    public init(): boolean {
        if (this.disposed) return false;
        if (this.initialized) return true;

        const device = this.rendererWrapper.device;
        if (!device) return false;
        this.device = device;

        this.markerBuffer = this.device.createBuffer({
            label: 'HighlightOverlay_MarkerUniforms',
            size: this.stagingF32.byteLength,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        const shaderCode = /* wgsl */ `
struct Marker {
    // x = centerBackingX, y = centerBackingY, z = screenWidth, w = screenHeight
    posAndScreen: vec4<f32>,
    // x = outerRadiusBackingPx, y = ringRadiusBackingPx, z = strokeBackingPx, w = styleKind (0 = hover, 1 = selected, 2 = neighbor)
    ringParams: vec4<f32>,
};

struct MarkerBank {
    markers: array<Marker, 64>,
};

@group(0) @binding(0) var<uniform> bank: MarkerBank;

struct VSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) localPx: vec2<f32>,
    @location(1) @interpolate(flat) instIdx: u32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> VSOut {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0)
    );
    let m = bank.markers[iid];
    let c = corners[vid];
    let localPx = c * m.ringParams.x;
    let screenPx = m.posAndScreen.xy + localPx;
    let ndcX = (screenPx.x / m.posAndScreen.z) * 2.0 - 1.0;
    let ndcY = 1.0 - (screenPx.y / m.posAndScreen.w) * 2.0;

    var out: VSOut;
    out.pos = vec4<f32>(ndcX, ndcY, 0.0, 1.0);
    out.localPx = localPx;
    out.instIdx = iid;
    return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let m = bank.markers[in.instIdx];
    let d = length(in.localPx);
    let rRing = m.ringParams.y;
    let halfStroke = m.ringParams.z;
    let kind = m.ringParams.w;

    // Two-band white-gap contrast halo ring for crisp 'disc' / 'isolate' hub focus (3.0 = dark BG, 4.0 = light BG)
    if (kind >= 2.5) {
        let isLightBg = kind >= 3.5;
        let ringDist = abs(d - rRing);
        let coreAlpha = 1.0 - smoothstep(max(0.35, halfStroke - 0.55), halfStroke + 0.65, ringDist);
        let innerGapStart = max(0.0, rRing - halfStroke - 2.35);
        let outerHaloEnd = rRing + halfStroke + 1.45;
        let collarMask =
            smoothstep(max(0.0, innerGapStart - 0.8), innerGapStart + 0.4, d) *
            (1.0 - smoothstep(outerHaloEnd - 0.5, outerHaloEnd + 0.9, d));
        let collarAlpha = collarMask * select(0.92, 0.95, isLightBg);
        let outAlpha = max(coreAlpha, collarAlpha);
        if (outAlpha <= 0.01) {
            discard;
        }
        let collarRgb = select(vec3<f32>(0.043, 0.055, 0.090), vec3<f32>(1.0, 1.0, 1.0), isLightBg);
        let haloRgb = select(vec3<f32>(0.973, 0.980, 0.988), vec3<f32>(0.059, 0.090, 0.165), isLightBg);
        let fgMix = clamp(coreAlpha / max(0.001, outAlpha), 0.0, 1.0);
        return vec4<f32>(mix(collarRgb, haloRgb, fgMix), outAlpha);
    }

    let isSelected = kind >= 0.5 && kind < 1.5;
    let isNeighbor = kind >= 1.5;

    // Outer dark contrast halo so the ring is crisp over both bright cores and light backgrounds
    let haloDist = abs(d - rRing);
    let haloWeight = select(0.72, 0.60, isNeighbor);
    let haloAlpha = (1.0 - smoothstep(halfStroke + 0.8, halfStroke + 2.4, haloDist)) * haloWeight;
    let coreAlpha = 1.0 - smoothstep(max(0.4, halfStroke - 0.6), halfStroke + 0.7, haloDist);

    // Center crosshair dot on selected hub points
    let centerDot = select(0.0, 1.0 - smoothstep(1.2, 2.4, d), isSelected);

    var ringRgb = vec3<f32>(0.45, 0.90, 1.00);
    if (isSelected) {
        ringRgb = vec3<f32>(1.00, 0.82, 0.22);
    } else if (isNeighbor) {
        ringRgb = vec3<f32>(0.20, 0.92, 0.72);
    }

    let outAlpha = max(haloAlpha, max(coreAlpha, centerDot * 0.9));
    if (outAlpha <= 0.01) {
        discard;
    }
    let fgMix = clamp(max(coreAlpha, centerDot) / max(0.001, outAlpha), 0.0, 1.0);
    let rgb = mix(vec3<f32>(0.04, 0.05, 0.07), ringRgb, fgMix);
    return vec4<f32>(rgb, outAlpha);
}
`;

        this.bindGroupLayout = this.device.createBindGroupLayout({
            label: 'HighlightOverlay_BGL',
            entries: [
                {
                    binding: 0,
                    visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
                    buffer: { type: 'uniform', minBindingSize: this.stagingF32.byteLength },
                },
            ],
        });

        const module = this.device.createShaderModule({
            label: 'HighlightOverlay_Shader',
            code: shaderCode,
        });

        this.pipeline = this.device.createRenderPipeline({
            label: 'HighlightOverlay_Pipeline',
            layout: this.device.createPipelineLayout({
                bindGroupLayouts: [this.bindGroupLayout],
            }),
            vertex: {
                module,
                entryPoint: 'vs_main',
            },
            fragment: {
                module,
                entryPoint: 'fs_main',
                targets: [
                    {
                        format: this.rendererWrapper.canvasFormat,
                        blend: {
                            color: {
                                srcFactor: 'src-alpha',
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
            primitive: {
                topology: 'triangle-list',
            },
        });

        this.bindGroup = this.device.createBindGroup({
            layout: this.bindGroupLayout,
            entries: [{ binding: 0, resource: { buffer: this.markerBuffer } }],
        });

        this.initialized = true;
        return true;
    }

    private projectAxisRelWorld(
        axis: InternalAxisConfig,
        marker: HighlightMarkerSpec,
        subX: number,
        subY: number,
        isYAxis: boolean,
        camLeftOrTop: number,
        tileStore: TileGpuStore,
        projCtx?: AxisProjectionContext
    ): number | null {
        const isSpatial = axis.field === 'x_u16' || axis.field === 'y_u16';
        if (isSpatial) {
            if (marker.rawRowIdx < 0) {
                // Unloaded neighbor marker: project exact data-space `spatialX` / `spatialY`
                const dataVal = axis.field === 'y_u16' ? marker.spatialY : marker.spatialX;
                if (dataVal === undefined || !Number.isFinite(dataVal)) return null;
                const rb = projCtx?.rootBounds ?? tileStore.rootBounds;
                const db = projCtx?.dataBounds;
                const effFlip = projCtx?.effectiveFlipY ?? false;
                let norm: number;
                if (axis.field === 'y_u16') {
                    if (db) {
                        norm = (db.max_y - dataVal) / Math.max(1e-12, db.max_y - db.min_y);
                    } else {
                        const span = Math.max(1e-12, rb.maxY - rb.minY);
                        norm = effFlip ? (dataVal - rb.minY) / span : (rb.maxY - dataVal) / span;
                    }
                } else if (db) {
                    norm = (dataVal - db.min_x) / Math.max(1e-12, db.max_x - db.min_x);
                } else {
                    norm = (dataVal - rb.minX) / Math.max(1e-12, rb.maxX - rb.minX);
                }
                const domSpan = axis.domain[1] - axis.domain[0];
                const safeDom = Math.abs(domSpan) < 1e-12 ? 1.0 : domSpan;
                const worldPos =
                    axis.range[0] +
                    ((norm - axis.domain[0]) / safeDom) * (axis.range[1] - axis.range[0]);
                return isYAxis ? camLeftOrTop - worldPos : worldPos - camLeftOrTop;
            }

            const isY16 = axis.field === 'y_u16';
            const scale = Math.pow(2.0, -marker.tileZ);
            const tileOff = (isY16 ? marker.tileY : marker.tileX) * scale;
            const subCoord = isYAxis ? (axis.field === 'x_u16' ? subX : subY) : isY16 ? subY : subX;
            const domSpan = axis.domain[1] - axis.domain[0];
            const safeDomSpan = Math.abs(domSpan) < 1e-12 ? 1.0 : domSpan;
            const worldScale = (axis.range[1] - axis.range[0]) / safeDomSpan;
            const worldTile0 = axis.range[0] + (tileOff - axis.domain[0]) * worldScale;
            if (isYAxis) {
                return camLeftOrTop - worldTile0 - subCoord * scale * worldScale;
            }
            return worldTile0 - camLeftOrTop + subCoord * scale * worldScale;
        }

        const rawVal = marker.attributes[axis.field];
        if (rawVal === null || rawVal === undefined) return null;
        let numVal: number;
        if (typeof rawVal === 'number') {
            numVal = rawVal;
        } else if (typeof rawVal === 'string') {
            const dict = tileStore.categoricalDictionaries[axis.field];
            const dictIdx = dict && dict.length > 0 ? dict.indexOf(rawVal) : -1;
            if (dictIdx >= 0) {
                numVal = dictIdx;
            } else {
                const trimmed = rawVal.trim();
                numVal = trimmed ? Number(trimmed) : Number.NaN;
            }
        } else {
            numVal = Number.NaN;
        }
        if (!Number.isFinite(numVal)) return null;

        const shiftedVal = numVal - (tileStore.colOrigins[axis.field] ?? 0);
        const effVal =
            axis.transform === 'literal'
                ? shiftedVal
                : Math.max(
                      Math.min(axis.domain[0], axis.domain[1]),
                      Math.min(Math.max(axis.domain[0], axis.domain[1]), shiftedVal)
                  );
        const domSpan = axis.domain[1] - axis.domain[0];
        const safeDomSpan = Math.abs(domSpan) < 1e-12 ? 1.0 : domSpan;
        const worldSpan = axis.range[1] - axis.range[0];
        if (Math.abs(worldSpan) < 1e-12) {
            return isYAxis ? camLeftOrTop - axis.range[0] : axis.range[0] - camLeftOrTop;
        }
        const worldScale = worldSpan / safeDomSpan;
        const camAnchorData = axis.domain[0] + (camLeftOrTop - axis.range[0]) / worldScale;
        return (effVal - camAnchorData) * (isYAxis ? -worldScale : worldScale);
    }

    private projectMarkerBackingPx(
        m: HighlightMarkerSpec,
        xAxis: InternalAxisConfig,
        yAxis: InternalAxisConfig,
        prevCfg: { x: InternalAxisConfig; y: InternalAxisConfig },
        isTransitioning: boolean,
        camLeft: number,
        camTop: number,
        invSpanX: number,
        invSpanY: number,
        screenW: number,
        screenH: number,
        tileStore: TileGpuStore,
        projCtx?: AxisProjectionContext,
        prevProjCtx?: AxisProjectionContext | null
    ): { bx: number; by: number } | null {
        const subX =
            m.rawRowIdx >= 0
                ? m.xU16 / 65535.0 + (pcgHashJS(m.rawRowIdx) - 0.5) / 65535.0
                : 0.0;
        const subY =
            m.rawRowIdx >= 0
                ? m.yU16 / 65535.0 + (pcgHashJS(m.rawRowIdx + 12345) - 0.5) / 65535.0
                : 0.0;

        let relX = this.projectAxisRelWorld(
            xAxis,
            m,
            subX,
            subY,
            false,
            camLeft,
            tileStore,
            projCtx
        );
        let fromTopY = this.projectAxisRelWorld(
            yAxis,
            m,
            subX,
            subY,
            true,
            camTop,
            tileStore,
            projCtx
        );
        if (relX === null || fromTopY === null) return null;

        if (isTransitioning) {
            const prevRelX = this.projectAxisRelWorld(
                prevCfg.x,
                m,
                subX,
                subY,
                false,
                camLeft,
                tileStore,
                prevProjCtx ?? projCtx
            );
            const prevFromTopY = this.projectAxisRelWorld(
                prevCfg.y,
                m,
                subX,
                subY,
                true,
                camTop,
                tileStore,
                prevProjCtx ?? projCtx
            );
            if (prevRelX !== null && prevFromTopY !== null) {
                const t = tileStore.transitionT;
                relX = prevRelX + (relX - prevRelX) * t;
                fromTopY = prevFromTopY + (fromTopY - prevFromTopY) * t;
            }
        }

        return {
            bx: relX * invSpanX * screenW,
            by: fromTopY * invSpanY * screenH,
        };
    }

    private getBudgetedMarkers(): {
        selected: HighlightMarkerSpec[];
        hover: HighlightMarkerSpec | null;
        neighbors: HighlightMarkerSpec[];
    } {
        const selected: HighlightMarkerSpec[] = [];
        for (const sel of this.selectedMarkers) {
            if (selected.length >= MAX_OVERLAY_MARKERS) break;
            selected.push(sel);
        }
        let hover: HighlightMarkerSpec | null = null;
        if (
            this.hoverMarker &&
            selected.length < MAX_OVERLAY_MARKERS &&
            !selected.some((s) => isSameHighlightMarker(s, this.hoverMarker!))
        ) {
            hover = this.hoverMarker;
        }
        const remainingSlots = MAX_OVERLAY_MARKERS - selected.length - (hover ? 1 : 0);
        const neighbors: HighlightMarkerSpec[] = [];
        if (remainingSlots > 0 && this.neighborMarkers.length > 0) {
            for (const nb of this.neighborMarkers) {
                if (neighbors.length >= remainingSlots) break;
                if (selected.some((s) => isSameHighlightMarker(s, nb))) continue;
                if (hover && isSameHighlightMarker(hover, nb)) continue;
                if (neighbors.some((n) => isSameHighlightMarker(n, nb))) continue;
                neighbors.push(nb);
            }
        }
        return { selected, hover, neighbors };
    }

    /**
     * Finds the closest visible 1-hop `neighborMarkers` entry within `maxRadiusCssPx` of `(cssX, cssY)`
     * in **CSS pixel space** (`bx / dpr`, `by / dpr`), enabling click-to-hop onto unloaded deep-tile neighbors.
     */
    private computeMarkerNodeRadiusCss(
        m: HighlightMarkerSpec,
        tileStore: TileGpuStore,
        projCtx?: AxisProjectionContext
    ): number {
        if (tileStore.computeMode !== 1) return 3.0;
        const cfg = tileStore.currentConfig;
        const sizeField = cfg.size.field;
        const logZoom = Math.max(0.0, this.rendererWrapper.logZoom);
        const pointSizeScale = Math.max(0.1, tileStore.pointSize);
        const zoomBalance = Math.max(0.0, Math.min(1.0, tileStore.zoomBalance));
        const sizeScaleCss = pointSizeScale * Math.pow(2.0, logZoom * zoomBalance);
        const smoothT = Math.max(0.0, Math.min(1.0, (logZoom - 2.5) / 6.0));
        const smoothReveal = smoothT * smoothT * (3.0 - 2.0 * smoothT);
        const baseMaxDiamCss =
            (2.25 + (6.5 - 2.25) * smoothReveal) * Math.max(1.0, pointSizeScale);
        const isDisc = tileStore.pointShape === 'disc';
        const maxDiamCss = isDisc
            ? Math.min(
                  20.0,
                  Math.max(
                      baseMaxDiamCss,
                      sizeScaleCss * Math.max(cfg.size.range[0], cfg.size.range[1])
                  )
              )
            : baseMaxDiamCss;

        let shiftedVal = 0.0;
        if (sizeField === 'x_u16' || sizeField === 'y_u16') {
            if (m.rawRowIdx >= 0) {
                const scale = Math.pow(2.0, -m.tileZ);
                shiftedVal =
                    sizeField === 'y_u16'
                        ? (m.tileY + m.yU16 / 65535.0) * scale
                        : (m.tileX + m.xU16 / 65535.0) * scale;
            } else {
                const dataVal = sizeField === 'y_u16' ? m.spatialY : m.spatialX;
                const db = projCtx?.dataBounds;
                const rb = projCtx?.rootBounds ?? tileStore.rootBounds;
                if (dataVal !== undefined && Number.isFinite(dataVal)) {
                    if (sizeField === 'x_u16') {
                        const minX = db ? db.min_x : rb.minX;
                        const spanX = Math.max(1e-12, (db ? db.max_x : rb.maxX) - minX);
                        shiftedVal = (dataVal - minX) / spanX;
                    } else {
                        const minY = db ? db.min_y : rb.minY;
                        const maxY = db ? db.max_y : rb.maxY;
                        const spanY = Math.max(1e-12, maxY - minY);
                        shiftedVal = db
                            ? (maxY - dataVal) / spanY
                            : projCtx?.effectiveFlipY
                              ? (dataVal - minY) / spanY
                              : (maxY - dataVal) / spanY;
                    }
                }
            }
        } else if (sizeField) {
            const raw = m.attributes[sizeField];
            const num =
                typeof raw === 'number'
                    ? raw
                    : typeof raw === 'string' && raw.trim()
                      ? Number(raw.trim())
                      : Number.NaN;
            if (Number.isFinite(num)) {
                shiftedVal = num - (tileStore.colOrigins[sizeField] ?? 0);
            }
        }

        const domSpan = cfg.size.domain[1] - cfg.size.domain[0];
        const safeSpan = Math.abs(domSpan) < 1e-6 ? 1e-6 : domSpan;
        const sT = Math.max(0.0, Math.min(1.0, (shiftedVal - cfg.size.domain[0]) / safeSpan));
        const mappedSize = cfg.size.range[0] + (cfg.size.range[1] - cfg.size.range[0]) * sT;
        return 0.5 * Math.min(sizeScaleCss * mappedSize, maxDiamCss);
    }

    public findNearestNeighborMarkerCss(
        cssX: number,
        cssY: number,
        camera: Camera2D,
        tileStore: TileGpuStore,
        projCtx?: AxisProjectionContext,
        prevProjCtx?: AxisProjectionContext | null,
        isMarkerVisible?: (marker: HighlightMarkerSpec) => boolean,
        maxRadiusCssPx = 7.0
    ): { marker: HighlightMarkerSpec; distCssPx: number } | null {
        if (this.disposed || this.neighborMarkers.length === 0) return null;

        const canvas = this.rendererWrapper.canvas;
        const dpr = Math.max(1, this.rendererWrapper.dpr);
        const screenW = Math.max(1, canvas.width);
        const screenH = Math.max(1, canvas.height);

        const camLeft = camera.position.x + camera.left / camera.zoom;
        const camRight = camera.position.x + camera.right / camera.zoom;
        const camBottom = camera.position.y + camera.bottom / camera.zoom;
        const camTop = camera.position.y + camera.top / camera.zoom;
        const invSpanX = 1.0 / Math.max(1e-12, camRight - camLeft);
        const invSpanY = 1.0 / Math.max(1e-12, camTop - camBottom);

        const cfg = tileStore.currentConfig;
        const prevCfg = tileStore.previousConfig;
        const xAxis = cfg.x;
        const yAxis = cfg.y;
        const isTransitioning = tileStore.isTransitioning;

        let bestMarker: HighlightMarkerSpec | null = null;
        let bestDist = Infinity;

        for (let i = 0; i < this.neighborMarkers.length; i++) {
            const m = this.neighborMarkers[i];
            if (this.selectedMarkers.some((s) => isSameHighlightMarker(s, m))) continue;
            if (isMarkerVisible && !isMarkerVisible(m)) continue;
            const proj = this.projectMarkerBackingPx(
                m,
                xAxis,
                yAxis,
                prevCfg,
                isTransitioning,
                camLeft,
                camTop,
                invSpanX,
                invSpanY,
                screenW,
                screenH,
                tileStore,
                projCtx,
                prevProjCtx
            );
            if (!proj) continue;
            const mCssX = proj.bx / dpr;
            const mCssY = proj.by / dpr;
            const dx = mCssX - cssX;
            const dy = mCssY - cssY;
            const hitRad = Math.max(
                maxRadiusCssPx,
                this.computeMarkerNodeRadiusCss(m, tileStore, projCtx) + 1.5
            );
            if (Math.abs(dx) > hitRad || Math.abs(dy) > hitRad) continue;
            const dist = Math.hypot(dx, dy);
            if (dist <= hitRad && dist < bestDist) {
                bestDist = dist;
                bestMarker = m;
            }
        }

        return bestMarker ? { marker: bestMarker, distCssPx: bestDist } : null;
    }

    public encodePass(
        encoder: GPUCommandEncoder,
        targetView: GPUTextureView,
        camera: Camera2D,
        tileStore: TileGpuStore,
        isMarkerVisible?: (marker: HighlightMarkerSpec) => boolean,
        projCtx?: AxisProjectionContext,
        prevProjCtx?: AxisProjectionContext | null
    ): void {
        if (this.disposed) return;
        const hasHover = Boolean(this.hoverMarker);
        const hasSelected = this.selectedMarkers.length > 0;
        const hasNeighbors = this.showNeighborRings && this.neighborMarkers.length > 0;
        if (!hasHover && !hasSelected && !hasNeighbors) return;
        if (!this.init() || !this.markerBuffer || !this.bindGroup) return;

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

        const cfg = tileStore.currentConfig;
        const prevCfg = tileStore.previousConfig;
        const xAxis = cfg.x;
        const yAxis = cfg.y;
        const isTransitioning = tileStore.isTransitioning;

        // Budget up to 64 slots: `selected` -> `hover` -> `neighbors`
        const {
            selected: budgetedSelected,
            hover: budgetedHover,
            neighbors: budgetedNeighbors,
        } = this.getBudgetedMarkers();

        // Painter's draw order: `neighbors` underneath -> `selected` -> `hover` on top
        const drawList: HighlightMarkerSpec[] = [
            ...(this.showNeighborRings ? budgetedNeighbors : []),
            ...budgetedSelected,
            ...(budgetedHover ? [budgetedHover] : []),
        ];

        const useDiscHalo =
            tileStore.computeMode === 1 &&
            (tileStore.pointShape === 'disc' || !this.showNeighborRings);

        let count = 0;
        for (const m of drawList) {
            if (isMarkerVisible && !isMarkerVisible(m)) continue;
            const proj = this.projectMarkerBackingPx(
                m,
                xAxis,
                yAxis,
                prevCfg,
                isTransitioning,
                camLeft,
                camTop,
                invSpanX,
                invSpanY,
                screenW,
                screenH,
                tileStore,
                projCtx,
                prevProjCtx
            );
            if (!proj) continue;
            const { bx, by } = proj;
            const margin = 32 * dpr;
            if (bx < -margin || bx > screenW + margin || by < -margin || by > screenH + margin) {
                continue;
            }

            const isSelected = m.kind === 'selected';
            const isNeighbor = m.kind === 'neighbor';
            const nodeRadCss =
                useDiscHalo && (isSelected || !isNeighbor)
                    ? this.computeMarkerNodeRadiusCss(m, tileStore, projCtx)
                    : 3.0;
            const ringRadiusCss = isSelected
                ? useDiscHalo
                    ? Math.max(5.5, nodeRadCss + 2.75)
                    : 8.5
                : isNeighbor
                  ? 5.2
                  : useDiscHalo
                    ? Math.max(5.5, nodeRadCss + 2.25)
                    : 6.5;
            const ringRadiusPx = ringRadiusCss * dpr;
            const halfStrokePx =
                (isSelected ? (useDiscHalo ? 1.15 : 1.35) : isNeighbor ? 0.95 : 1.05) * dpr;
            const outerQuadPx = ringRadiusPx + halfStrokePx + 4.5 * dpr;
            const styleKind = isSelected
                ? useDiscHalo
                    ? tileStore.lightBackground
                        ? 4.0
                        : 3.0
                    : 1.0
                : isNeighbor
                  ? 2.0
                  : 0.0;

            const base = count * FLOATS_PER_MARKER;
            this.stagingF32[base + 0] = bx;
            this.stagingF32[base + 1] = by;
            this.stagingF32[base + 2] = screenW;
            this.stagingF32[base + 3] = screenH;
            this.stagingF32[base + 4] = outerQuadPx;
            this.stagingF32[base + 5] = ringRadiusPx;
            this.stagingF32[base + 6] = halfStrokePx;
            this.stagingF32[base + 7] = styleKind;
            count++;
        }

        if (count === 0) return;

        this.device.queue.writeBuffer(
            this.markerBuffer,
            0,
            this.stagingF32.buffer,
            0,
            count * FLOATS_PER_MARKER * 4
        );

        const pass = encoder.beginRenderPass({
            label: 'HighlightOverlay_RenderPass',
            colorAttachments: [
                {
                    view: targetView,
                    loadOp: 'load',
                    storeOp: 'store',
                },
            ],
        });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, this.bindGroup);
        pass.draw(6, count, 0, 0);
        pass.end();
    }

    public clear(): void {
        this.hoverMarker = null;
        this.selectedMarkers = [];
        this.neighborMarkers = [];
    }

    public getLiveGpuBytes(): number {
        return this.markerBuffer?.size ?? 0;
    }

    public dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.clear();
        if (this.markerBuffer) {
            this.markerBuffer.destroy();
            this.markerBuffer = null;
        }
        this.bindGroup = null;
        this.initialized = false;
    }
}
