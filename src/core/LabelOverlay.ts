import type {
    DeepgraphFilter,
    EdgeSpec,
    LabelSpec,
    LabelStyleOptions,
    PointHitEvent,
} from '../lib/types.ts';
import {
    evaluatePointMatchesFilterCpu,
    parseOptionalRowId64,
    projectDataToWorld64,
    type AxisProjectionContext,
} from './FilterGpuResources.ts';
import type { Camera2D, Renderer } from './Renderer.ts';
import {
    evaluateColorRampHex24,
    type TileGpuStore,
} from './TileGpuStore.ts';

const DEFAULT_FIT_ZOOM = 1.61;
const DEFAULT_MAX_VISIBLE = 28;
const HARD_MAX_VISIBLE = 128;
const DEFAULT_COLLISION_PADDING_PX = 6;
const DEFAULT_FONT_SIZE_PX = 11.5;
const DEFAULT_MAX_FOCUS_NEIGHBORS = 18;
const VIEWPORT_MARGIN_PX = 6;
const MAX_PILL_WIDTH_PX = 220;
const MAX_TEXT_WIDTH_CACHE = 2048;

export interface LabelCandidateInput {
    spec: LabelSpec;
    /** `2` = focused clicked hub, `1` = focused 1-hop neighbor, `0` = overview/user label. */
    tier: 0 | 1 | 2;
    orderIndex: number;
    dimmed?: boolean;
}

export interface CulledLabelPill {
    key: string;
    text: string;
    left: number;
    top: number;
    width: number;
    height: number;
    anchorCssX: number;
    anchorCssY: number;
    tier: 0 | 1 | 2;
    kind: 'cluster' | 'node';
    colorHex: number | null;
    dimmed: boolean;
}

export interface LabelFilterContext {
    filter: DeepgraphFilter | null;
    hasUserRowIdFilter: boolean;
    userUnselectedOpacity: number;
    isRowIdAllowed?: (rowId64: bigint | null, spec: LabelSpec) => boolean;
}

export interface ScreenSpaceLabelCullParams {
    candidates: ReadonlyArray<LabelCandidateInput>;
    cssWidth: number;
    cssHeight: number;
    camera: Pick<Camera2D, 'position' | 'left' | 'right' | 'top' | 'bottom' | 'zoom'>;
    baseZoom: number;
    projCtx: AxisProjectionContext;
    prevProjCtx?: AxisProjectionContext | null;
    isTransitioning?: boolean;
    transitionT?: number;
    categoricalDictionaries?: Record<string, string[]>;
    maxVisible?: number;
    collisionPaddingPx?: number;
    fontSizePx?: number;
    measureTextWidth?: (text: string, fontSizePx: number, isCluster: boolean) => number;
}

/** Deterministic DOM-free per-codepoint width estimator used in headless Node.js tests & fallback paths. */
export function estimateLabelTextWidthPx(
    text: string,
    fontSizePx: number,
    isCluster: boolean
): number {
    let units = 0;
    for (let i = 0; i < text.length; i++) {
        const ch = text.charCodeAt(i);
        if (ch === 32) {
            units += 0.32;
        } else if (
            ch === 46 ||
            ch === 44 ||
            ch === 58 ||
            ch === 59 ||
            ch === 39 ||
            ch === 105 ||
            ch === 108 ||
            ch === 124
        ) {
            units += 0.30;
        } else if (ch === 73 || ch === 106 || ch === 116 || ch === 102 || ch === 114) {
            units += 0.42;
        } else if (ch === 77 || ch === 87 || ch === 109 || ch === 119) {
            units += 0.84;
        } else if (ch >= 65 && ch <= 90) {
            units += 0.68;
        } else if (ch > 0x2e80) {
            units += 1.02;
        } else {
            units += 0.57;
        }
    }
    const weightScale = isCluster ? 1.04 : 1.0;
    return units * fontSizePx * weightScale;
}

function resolveLabelAxisCoord(
    spec: LabelSpec,
    field: string,
    categoricalDictionaries?: Record<string, string[]>
): number | null {
    if (field === 'x_u16') {
        return Number.isFinite(spec.x) ? spec.x : null;
    }
    if (field === 'y_u16') {
        return Number.isFinite(spec.y) ? spec.y : null;
    }
    const raw = spec.attributes?.[field];
    if (raw === null || raw === undefined || typeof raw === 'boolean') {
        return null;
    }
    if (typeof raw === 'number') {
        return Number.isFinite(raw) ? raw : null;
    }
    if (typeof raw === 'string') {
        const dict = categoricalDictionaries?.[field];
        if (dict) {
            const idx = dict.indexOf(raw);
            if (idx >= 0) return idx;
        }
        const trimmed = raw.trim();
        if (!trimmed) return null;
        const parsed = Number(trimmed);
        return Number.isFinite(parsed) ? parsed : null;
    }
    return null;
}

function projectLabelWorld(
    spec: LabelSpec,
    ctx: AxisProjectionContext,
    categoricalDictionaries?: Record<string, string[]>
): { worldX: number; worldY: number } | null {
    const dataX = resolveLabelAxisCoord(spec, ctx.xAxis.field, categoricalDictionaries);
    const dataY = resolveLabelAxisCoord(spec, ctx.yAxis.field, categoricalDictionaries);
    if (dataX === null || dataY === null) return null;
    return projectDataToWorld64(dataX, dataY, ctx, false);
}

function sanitizeColorHex24(raw: number | undefined): number | null {
    if (typeof raw !== 'number' || !Number.isFinite(raw)) return null;
    return (Math.max(0, Math.min(0xffffff, Math.trunc(raw))) >>> 0) & 0xffffff;
}

function resolveAutoPillColorHex(
    spec: LabelSpec,
    tileStore: TileGpuStore
): number | null {
    const explicit = sanitizeColorHex24(spec.colorHex);
    if (explicit !== null) return explicit;
    const attrs = spec.attributes;
    const colorCfg = tileStore.currentConfig.color;
    const field = colorCfg.field;
    if (!attrs || !field || field === 'x_u16' || field === 'y_u16') return null;
    const raw = attrs[field];
    if (raw === null || raw === undefined || typeof raw === 'boolean') return null;
    const dict = tileStore.categoricalDictionaries[field];
    if (dict && dict.length > 0) {
        if (typeof raw === 'string') {
            const idx = dict.indexOf(raw);
            return idx >= 0 ? tileStore.getCategoryColorHex(idx) : null;
        }
        if (typeof raw === 'number' && Number.isInteger(raw) && raw >= 0) {
            return tileStore.getCategoryColorHex(raw);
        }
        return null;
    }
    const num =
        typeof raw === 'number'
            ? raw
            : typeof raw === 'string' && raw.trim()
              ? Number(raw.trim())
              : Number.NaN;
    if (!Number.isFinite(num)) return null;
    const shifted = num - (tileStore.colOrigins[field] ?? 0);
    const span = colorCfg.domain[1] - colorCfg.domain[0];
    let t =
        Math.abs(span) < 1e-12
            ? 0.5
            : Math.max(0.0, Math.min(1.0, (shifted - colorCfg.domain[0]) / span));
    if (tileStore.invertColorScale) {
        t = 1.0 - t;
    }
    return evaluateColorRampHex24(t, colorCfg.range, tileStore.customColorStops);
}

/**
 * Pure, DOM-free screen-space label projector and pre-clamped greedy AABB collision culler.
 *
 * Guarantees:
 * 1. Culls any `LabelSpec` missing finite `attributes[axis.field]` when a non-spatial chart axis
 *    (or `prevProjCtx` during a 2-second transition) is active.
 * 2. Frustum-culls off-screen projected anchors (`< 0` or `> cssWidth/cssHeight`) rather than
 *    pinning off-screen labels onto screen borders.
 * 3. Clamps on-screen edge-near pills to `[margin, cssSize - margin - pillSize]` and rounds to
 *    integer CSS pixels **before** AABB intersection testing so accepted pills have `0` pairwise overlaps.
 */
export function cullScreenSpaceLabels(params: ScreenSpaceLabelCullParams): CulledLabelPill[] {
    const cssW = Math.floor(params.cssWidth);
    const cssH = Math.floor(params.cssHeight);
    const maxVisible = Math.max(
        0,
        Math.min(HARD_MAX_VISIBLE, Math.trunc(params.maxVisible ?? DEFAULT_MAX_VISIBLE))
    );
    if (
        maxVisible === 0 ||
        params.candidates.length === 0 ||
        !Number.isFinite(cssW) ||
        !Number.isFinite(cssH) ||
        cssW < 40 ||
        cssH < 28
    ) {
        return [];
    }

    const pad = Math.max(
        0,
        Number.isFinite(params.collisionPaddingPx)
            ? Number(params.collisionPaddingPx)
            : DEFAULT_COLLISION_PADDING_PX
    );
    const fontSizePx = Math.max(
        9,
        Math.min(
            22,
            Number.isFinite(params.fontSizePx) ? Number(params.fontSizePx) : DEFAULT_FONT_SIZE_PX
        )
    );
    const measureFn = params.measureTextWidth ?? estimateLabelTextWidthPx;

    const cam = params.camera;
    const safeZoom = Math.max(1e-12, cam.zoom);
    const camLeft = cam.position.x + cam.left / safeZoom;
    const camRight = cam.position.x + cam.right / safeZoom;
    const camBottom = cam.position.y + cam.bottom / safeZoom;
    const camTop = cam.position.y + cam.top / safeZoom;
    const invSpanX = 1.0 / Math.max(1e-12, camRight - camLeft);
    const invSpanY = 1.0 / Math.max(1e-12, camTop - camBottom);

    const relMag = safeZoom / Math.max(1e-30, params.baseZoom * DEFAULT_FIT_ZOOM);
    const isTransitioning = Boolean(params.isTransitioning && params.prevProjCtx);
    const transT = Math.max(0, Math.min(1, params.transitionT ?? 1));

    const sorted = [...params.candidates].sort((a, b) => {
        const da = a.dimmed ? 1 : 0;
        const db = b.dimmed ? 1 : 0;
        if (da !== db) return da - db;
        if (b.tier !== a.tier) return b.tier - a.tier;
        const pa = Number.isFinite(a.spec.priority) ? Number(a.spec.priority) : 0;
        const pb = Number.isFinite(b.spec.priority) ? Number(b.spec.priority) : 0;
        if (pb !== pa) return pb - pa;
        return a.orderIndex - b.orderIndex;
    });

    const availW = cssW - 2 * VIEWPORT_MARGIN_PX;
    const availH = cssH - 2 * VIEWPORT_MARGIN_PX;
    const pillCapW = Math.min(MAX_PILL_WIDTH_PX, availW);
    const pillH = Math.min(availH, Math.max(20, Math.ceil(fontSizePx * 1.92 + 2)));
    if (pillCapW < 24 || pillH < 16) return [];

    const accepted: CulledLabelPill[] = [];

    for (let i = 0; i < sorted.length && accepted.length < maxVisible; i++) {
        const cand = sorted[i];
        const spec = cand.spec;
        const rawText = typeof spec.text === 'string' ? spec.text.trim() : '';
        if (!rawText) continue;

        if (spec.zoomRange) {
            const [minMag, maxMag] = spec.zoomRange;
            if (
                (Number.isFinite(minMag) && relMag < minMag) ||
                (Number.isFinite(maxMag) && relMag > maxMag)
            ) {
                continue;
            }
        }

        const curWorld = projectLabelWorld(
            spec,
            params.projCtx,
            params.categoricalDictionaries
        );
        if (!curWorld) continue;

        let worldX = curWorld.worldX;
        let worldY = curWorld.worldY;
        if (isTransitioning && params.prevProjCtx) {
            const prevWorld = projectLabelWorld(
                spec,
                params.prevProjCtx,
                params.categoricalDictionaries
            );
            if (!prevWorld) continue;
            worldX = prevWorld.worldX + (worldX - prevWorld.worldX) * transT;
            worldY = prevWorld.worldY + (worldY - prevWorld.worldY) * transT;
        }

        const anchorCssX = (worldX - camLeft) * invSpanX * cssW;
        const anchorCssY = (camTop - worldY) * invSpanY * cssH;
        if (
            !Number.isFinite(anchorCssX) ||
            !Number.isFinite(anchorCssY) ||
            anchorCssX < 0 ||
            anchorCssX > cssW ||
            anchorCssY < 0 ||
            anchorCssY > cssH
        ) {
            continue;
        }

        const kind: 'cluster' | 'node' =
            spec.kind === 'node' || cand.tier > 0 ? 'node' : 'cluster';
        const colorHex = sanitizeColorHex24(spec.colorHex);
        const displayStr = rawText.length > 42 ? `${rawText.slice(0, 41)}…` : rawText;

        const isBold = kind === 'cluster' || cand.tier === 2;
        const textW = Math.max(12, measureFn(displayStr, fontSizePx, isBold));
        const swatchExtraPx = colorHex !== null ? 12 : 0;
        const horizPadPx = kind === 'cluster' ? 18 : cand.tier === 2 ? 16 : 15;
        const pillW = Math.max(
            24,
            Math.min(pillCapW, Math.ceil(textW + horizPadPx + swatchExtraPx + 2))
        );

        let rawLeft = anchorCssX - 0.5 * pillW;
        let rawTop: number;
        if (kind === 'node') {
            const offsetPx = cand.tier === 2 ? 11 : 8;
            rawTop = anchorCssY - pillH - offsetPx;
            if (rawTop < VIEWPORT_MARGIN_PX) {
                rawTop = anchorCssY + offsetPx;
            }
        } else {
            rawTop = anchorCssY - 0.5 * pillH;
        }

        const maxLeft = Math.max(VIEWPORT_MARGIN_PX, cssW - VIEWPORT_MARGIN_PX - pillW);
        const maxTop = Math.max(VIEWPORT_MARGIN_PX, cssH - VIEWPORT_MARGIN_PX - pillH);
        const left = Math.round(Math.max(VIEWPORT_MARGIN_PX, Math.min(maxLeft, rawLeft)));
        const top = Math.round(Math.max(VIEWPORT_MARGIN_PX, Math.min(maxTop, rawTop)));
        const right = left + pillW;
        const bottom = top + pillH;

        let overlaps = false;
        for (let j = 0; j < accepted.length; j++) {
            const b = accepted[j];
            const bRight = b.left + b.width;
            const bBottom = b.top + b.height;
            if (
                left < bRight + pad &&
                right + pad > b.left &&
                top < bBottom + pad &&
                bottom + pad > b.top
            ) {
                overlaps = true;
                break;
            }
        }
        if (overlaps) continue;

        const idPart =
            spec.id !== undefined
                ? spec.kind === 'cluster'
                    ? `cluster:${String(spec.id)}`
                    : String(spec.id)
                : `${cand.tier}:${cand.orderIndex}:${displayStr}`;
        accepted.push({
            key: idPart,
            text: displayStr,
            left,
            top,
            width: pillW,
            height: pillH,
            anchorCssX,
            anchorCssY,
            tier: cand.tier,
            kind,
            colorHex,
            dimmed: Boolean(cand.dimmed),
        });
    }

    return accepted;
}

function formatHexRgbCss(hex24: number): string {
    return '#' + (hex24 & 0xffffff).toString(16).padStart(6, '0');
}

function formatRgbaCss(hex24: number, alpha: number): string {
    const r = (hex24 >>> 16) & 0xff;
    const g = (hex24 >>> 8) & 0xff;
    const b = hex24 & 0xff;
    return `rgba(${r},${g},${b},${alpha})`;
}

/**
 * Zero-mutation, `0x0`-anchored screen-space pill overlay mounted strictly inside `container`.
 *
 * - Never mutates the host element's inline styles (`position` stays untouched, supporting
 *   `position: static`, `relative`, `absolute`, `flex`, and `grid` host elements identically).
 * - Updates strictly inside `RenderLoop`'s dirty-gated draw tick (`0` idle redraws or layout reads).
 * - Removes its single `.dg-label-anchor` node on `dispose()` (`container.childNodes.length === 0`).
 */
export class LabelOverlay {
    private rendererWrapper: Renderer;
    private userSpecs: LabelSpec[] = [];
    private userSpecsById64 = new Map<bigint, LabelSpec>();
    private focusHubSpec: LabelSpec | null = null;
    private focusNeighborSpecs: LabelSpec[] = [];
    private focusNeighborEdgeColors = new Map<LabelSpec, number>();
    private focusIdSet = new Set<bigint>();
    private lastFocusedHit: PointHitEvent | null = null;
    private lastFocusedEdges: EdgeSpec[] = [];

    private maxVisible = DEFAULT_MAX_VISIBLE;
    private collisionPaddingPx = DEFAULT_COLLISION_PADDING_PX;
    private fontSizePx = DEFAULT_FONT_SIZE_PX;
    private autoFocusLabels = true;
    private explicitAutoFocus: boolean | null = null;
    private labelField: string | null = null;
    private maxFocusNeighbors = DEFAULT_MAX_FOCUS_NEIGHBORS;

    private anchorEl: HTMLDivElement | null = null;
    private viewportEl: HTMLDivElement | null = null;
    private pillPool: {
        root: HTMLDivElement;
        swatch: HTMLSpanElement;
        label: HTMLSpanElement;
    }[] = [];
    private activeDomCount = 0;
    private lastViewportGeomKey = '';

    private measureCtx: CanvasRenderingContext2D | null | undefined = undefined;
    private textWidthCache = new Map<string, number>();
    private disposed = false;

    constructor(
        rendererWrapper: Renderer,
        initialLabels?: ReadonlyArray<LabelSpec>,
        initialStyle?: LabelStyleOptions
    ) {
        this.rendererWrapper = rendererWrapper;
        if (initialStyle) {
            this.applyStylePatch(initialStyle);
        }
        if (initialLabels && initialLabels.length > 0) {
            this.assignUserSpecs(initialLabels);
        }
    }

    public get hasAnyLabels(): boolean {
        return (
            this.userSpecs.length > 0 ||
            this.focusHubSpec !== null ||
            this.focusNeighborSpecs.length > 0
        );
    }

    public get currentLabelField(): string | null {
        return this.labelField;
    }

    public collectProbedRowIds(): bigint[] {
        const out: bigint[] = [];
        const seen = new Set<bigint>();
        const pushSpec = (spec: LabelSpec | null | undefined) => {
            if (!spec || spec.kind === 'cluster' || spec.id === undefined) return;
            const id64 = parseOptionalRowId64(spec.id);
            if (id64 !== null && !seen.has(id64)) {
                seen.add(id64);
                out.push(id64);
            }
        };
        if (this.focusHubSpec) pushSpec(this.focusHubSpec);
        for (let i = 0; i < this.focusNeighborSpecs.length; i++) {
            pushSpec(this.focusNeighborSpecs[i]);
        }
        for (let i = 0; i < this.userSpecs.length; i++) {
            pushSpec(this.userSpecs[i]);
        }
        return out;
    }

    public setLabels(
        labels: ReadonlyArray<LabelSpec> | null,
        style?: LabelStyleOptions
    ): void {
        if (this.disposed) return;
        if (style) {
            this.applyStylePatch(style);
        }
        this.assignUserSpecs(labels ?? []);
        if (this.lastFocusedHit) {
            this.rebuildFocusSpecs(this.lastFocusedHit, this.lastFocusedEdges);
        }
        if (!this.hasAnyLabels) {
            this.hideAllDomPills();
        }
    }

    public setStyle(style: LabelStyleOptions): void {
        if (this.disposed) return;
        this.applyStylePatch(style);
        if (this.lastFocusedHit) {
            this.rebuildFocusSpecs(this.lastFocusedHit, this.lastFocusedEdges);
        }
    }

    public setFocusedNeighborhood(
        hubHit: PointHitEvent | null,
        edges: ReadonlyArray<EdgeSpec>
    ): void {
        if (this.disposed) return;
        if (!hubHit) {
            this.clearFocusedNeighborhood();
            return;
        }
        this.lastFocusedHit = hubHit;
        this.lastFocusedEdges = [...edges];
        this.rebuildFocusSpecs(hubHit, this.lastFocusedEdges);
    }

    public clearFocusedNeighborhood(): void {
        this.lastFocusedHit = null;
        this.lastFocusedEdges = [];
        this.focusHubSpec = null;
        this.focusNeighborSpecs = [];
        this.focusNeighborEdgeColors.clear();
        this.focusIdSet.clear();
        if (!this.hasAnyLabels) {
            this.hideAllDomPills();
        }
    }

    public clearAll(): void {
        this.userSpecs = [];
        this.userSpecsById64.clear();
        this.clearFocusedNeighborhood();
        this.hideAllDomPills();
    }

    private applyStylePatch(style: LabelStyleOptions): void {
        if (style.maxVisible !== undefined && Number.isFinite(style.maxVisible)) {
            this.maxVisible = Math.max(0, Math.min(HARD_MAX_VISIBLE, Math.trunc(style.maxVisible)));
        }
        if (
            style.collisionPaddingPx !== undefined &&
            Number.isFinite(style.collisionPaddingPx)
        ) {
            this.collisionPaddingPx = Math.max(0, Number(style.collisionPaddingPx));
        }
        if (style.fontSizePx !== undefined && Number.isFinite(style.fontSizePx)) {
            this.fontSizePx = Math.max(9, Math.min(22, Number(style.fontSizePx)));
        }
        if (style.labelField !== undefined) {
            this.labelField =
                typeof style.labelField === 'string' && style.labelField.trim()
                    ? style.labelField.trim()
                    : null;
        }
        if (style.autoFocusLabels !== undefined) {
            this.explicitAutoFocus = Boolean(style.autoFocusLabels);
        }
        this.autoFocusLabels =
            this.explicitAutoFocus !== null
                ? this.explicitAutoFocus
                : this.labelField !== null;
        if (
            style.maxFocusNeighbors !== undefined &&
            Number.isFinite(style.maxFocusNeighbors)
        ) {
            this.maxFocusNeighbors = Math.max(
                0,
                Math.min(HARD_MAX_VISIBLE, Math.trunc(style.maxFocusNeighbors))
            );
        }
    }

    private assignUserSpecs(labels: ReadonlyArray<LabelSpec>): void {
        const cleaned: LabelSpec[] = [];
        const byId = new Map<bigint, LabelSpec>();
        for (let i = 0; i < labels.length; i++) {
            const item = labels[i];
            if (!item || typeof item.text !== 'string') continue;
            const trimmed = item.text.trim();
            if (!trimmed || !Number.isFinite(item.x) || !Number.isFinite(item.y)) continue;
            const copy: LabelSpec = {
                ...(item.id !== undefined ? { id: item.id } : {}),
                text: trimmed,
                x: Number(item.x),
                y: Number(item.y),
                ...(item.attributes ? { attributes: { ...item.attributes } } : {}),
                ...(item.priority !== undefined && Number.isFinite(item.priority)
                    ? { priority: Number(item.priority) }
                    : {}),
                ...(item.colorHex !== undefined && Number.isFinite(item.colorHex)
                    ? { colorHex: sanitizeColorHex24(item.colorHex) ?? undefined }
                    : {}),
                ...(item.kind === 'node' || item.kind === 'cluster' ? { kind: item.kind } : {}),
                ...(Array.isArray(item.zoomRange) && item.zoomRange.length >= 2
                    ? { zoomRange: [Number(item.zoomRange[0]), Number(item.zoomRange[1])] }
                    : {}),
            };
            cleaned.push(copy);
            if (copy.kind !== 'cluster' && copy.id !== undefined) {
                const id64 = parseOptionalRowId64(copy.id);
                if (id64 !== null && !byId.has(id64)) {
                    byId.set(id64, copy);
                }
            }
        }
        this.userSpecs = cleaned;
        this.userSpecsById64 = byId;
    }

    private extractFocusText(
        attrs: Record<string, unknown> | undefined,
        id64: bigint | null
    ): string | null {
        if (this.labelField && attrs) {
            const raw = attrs[this.labelField];
            if (typeof raw === 'string' && raw.trim()) {
                return raw.trim();
            }
            if (typeof raw === 'number' && Number.isFinite(raw)) {
                return String(raw);
            }
        }
        if (id64 !== null) {
            const existing = this.userSpecsById64.get(id64);
            if (existing?.text) return existing.text;
        }
        return null;
    }

    private rebuildFocusSpecs(
        hubHit: PointHitEvent,
        edges: ReadonlyArray<EdgeSpec>
    ): void {
        this.focusHubSpec = null;
        this.focusNeighborSpecs = [];
        this.focusNeighborEdgeColors.clear();
        this.focusIdSet.clear();

        const hubId64 = parseOptionalRowId64(hubHit.rowIdBigInt ?? hubHit.rowId);
        if (hubId64 !== null) {
            this.focusIdSet.add(hubId64);
        }
        for (let i = 0; i < edges.length; i++) {
            const e = edges[i];
            const sId = parseOptionalRowId64(e.sourceRowId);
            const tId = parseOptionalRowId64(e.targetRowId);
            if (sId !== null) this.focusIdSet.add(sId);
            if (tId !== null) this.focusIdSet.add(tId);
        }

        const canEmitAutoFocus =
            this.autoFocusLabels && (this.labelField !== null || this.userSpecsById64.size > 0);
        if (!canEmitAutoFocus) return;

        const hubText = this.extractFocusText(hubHit.attributes, hubId64);
        const existingHub = hubId64 !== null ? this.userSpecsById64.get(hubId64) : undefined;
        if (hubText) {
            this.focusHubSpec = {
                id: hubHit.rowIdBigInt ?? hubHit.rowId,
                text: hubText,
                x: hubHit.spatialX,
                y: hubHit.spatialY,
                attributes: { ...hubHit.attributes },
                priority: 1_000_000,
                colorHex: existingHub?.colorHex,
                kind: 'node',
            };
        }

        if (this.maxFocusNeighbors <= 0 || edges.length === 0) return;

        const seenNeighbors = new Set<bigint>();
        if (hubId64 !== null) seenNeighbors.add(hubId64);
        const neighborEntries: { weight: number; spec: LabelSpec }[] = [];

        const tryNeighbor = (
            rawId: number | bigint | string | undefined,
            pt: { x: number; y: number } | undefined,
            attrs: Record<string, unknown> | undefined,
            weight: number,
            edgeColorHex: number | undefined
        ) => {
            if (!pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.y)) return;
            const id64 = parseOptionalRowId64(rawId);
            if (id64 !== null) {
                if (seenNeighbors.has(id64)) return;
                seenNeighbors.add(id64);
            }
            const text = this.extractFocusText(attrs, id64);
            if (!text) return;
            const existing = id64 !== null ? this.userSpecsById64.get(id64) : undefined;
            const spec: LabelSpec = {
                ...(rawId !== undefined ? { id: rawId } : {}),
                text,
                x: pt.x,
                y: pt.y,
                ...(attrs
                    ? { attributes: { ...attrs } }
                    : existing?.attributes
                      ? { attributes: { ...existing.attributes } }
                      : {}),
                priority: weight,
                ...(existing?.colorHex !== undefined ? { colorHex: existing.colorHex } : {}),
                kind: 'node',
            };
            const cleanEdgeHex = sanitizeColorHex24(edgeColorHex);
            if (cleanEdgeHex !== null) {
                this.focusNeighborEdgeColors.set(spec, cleanEdgeHex);
            }
            neighborEntries.push({ weight, spec });
        };

        for (let i = 0; i < edges.length; i++) {
            const e = edges[i];
            const w = typeof e.weight === 'number' && Number.isFinite(e.weight) ? e.weight : 0;
            const sId = parseOptionalRowId64(e.sourceRowId);
            const tId = parseOptionalRowId64(e.targetRowId);
            if (hubId64 !== null && sId === hubId64) {
                tryNeighbor(e.targetRowId, e.target, e.targetAttributes, w, e.colorHex);
            } else if (hubId64 !== null && tId === hubId64) {
                tryNeighbor(e.sourceRowId, e.source, e.sourceAttributes, w, e.colorHex);
            } else {
                tryNeighbor(e.targetRowId, e.target, e.targetAttributes, w, e.colorHex);
                tryNeighbor(e.sourceRowId, e.source, e.sourceAttributes, w, e.colorHex);
            }
        }

        neighborEntries.sort((a, b) => b.weight - a.weight);
        this.focusNeighborSpecs = neighborEntries
            .slice(0, this.maxFocusNeighbors)
            .map((entry) => entry.spec);
    }

    private measureTextWidthDom(
        text: string,
        fontSizePx: number,
        isCluster: boolean
    ): number {
        const fontWeight = isCluster ? 600 : 500;
        const cacheKey = `${fontWeight}:${fontSizePx}:${text}`;
        const cached = this.textWidthCache.get(cacheKey);
        if (cached !== undefined) return cached;

        let width: number;
        if (this.measureCtx === undefined) {
            if (typeof document !== 'undefined') {
                const c = document.createElement('canvas');
                this.measureCtx = c.getContext('2d');
            } else {
                this.measureCtx = null;
            }
        }
        if (this.measureCtx) {
            this.measureCtx.font = `${fontWeight} ${fontSizePx}px Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif`;
            width = this.measureCtx.measureText(text).width;
        } else {
            width = estimateLabelTextWidthPx(text, fontSizePx, isCluster);
        }

        if (this.textWidthCache.size >= MAX_TEXT_WIDTH_CACHE) {
            this.textWidthCache.clear();
        }
        this.textWidthCache.set(cacheKey, width);
        return width;
    }

    private ensureMounted(): boolean {
        if (this.disposed || typeof document === 'undefined') return false;
        if (this.anchorEl && this.viewportEl) return true;

        const canvas = this.rendererWrapper.canvas;
        const parent = canvas.parentElement;
        if (!parent) return false;

        const anchor = document.createElement('div');
        anchor.className = 'dg-label-anchor';
        anchor.style.cssText =
            'position:relative;width:0;height:0;margin:0;padding:0;border:0;' +
            'overflow:visible;pointer-events:none;z-index:2;flex:0 0 0px;';

        const viewport = document.createElement('div');
        viewport.className = 'dg-label-layer';
        viewport.style.cssText =
            'position:absolute;left:0;top:0;width:0;height:0;' +
            'overflow:hidden;pointer-events:none;user-select:none;';

        anchor.appendChild(viewport);
        if (canvas.nextSibling) {
            parent.insertBefore(anchor, canvas.nextSibling);
        } else {
            parent.appendChild(anchor);
        }

        this.anchorEl = anchor;
        this.viewportEl = viewport;
        this.lastViewportGeomKey = '';
        return true;
    }

    private syncViewportGeometry(cssW: number, cssH: number): void {
        if (!this.anchorEl || !this.viewportEl) return;
        const canvas = this.rendererWrapper.canvas;
        const cRect = canvas.getBoundingClientRect();
        const aRect = this.anchorEl.getBoundingClientRect();
        const dx = Math.round((cRect.left - aRect.left) * 100) / 100;
        const dy = Math.round((cRect.top - aRect.top) * 100) / 100;
        const geomKey = `${dx},${dy},${cssW},${cssH}`;
        if (geomKey !== this.lastViewportGeomKey) {
            this.lastViewportGeomKey = geomKey;
            this.viewportEl.style.left = `${dx}px`;
            this.viewportEl.style.top = `${dy}px`;
            this.viewportEl.style.width = `${cssW}px`;
            this.viewportEl.style.height = `${cssH}px`;
        }
    }

    private ensurePoolSlot(index: number): {
        root: HTMLDivElement;
        swatch: HTMLSpanElement;
        label: HTMLSpanElement;
    } {
        while (this.pillPool.length <= index) {
            const root = document.createElement('div');
            root.className = 'dg-label-pill';
            root.style.cssText =
                'position:absolute;box-sizing:border-box;display:none;align-items:center;gap:5px;' +
                'border-radius:999px;pointer-events:none;white-space:nowrap;overflow:hidden;' +
                'font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;' +
                'letter-spacing:0.01em;line-height:1.28;';

            const swatch = document.createElement('span');
            swatch.style.cssText =
                'display:none;width:6px;height:6px;border-radius:999px;flex:0 0 6px;';

            const label = document.createElement('span');
            label.style.cssText =
                'display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;' +
                'min-width:0;line-height:1.28;padding-bottom:1px;';

            root.appendChild(swatch);
            root.appendChild(label);
            this.viewportEl?.appendChild(root);
            this.pillPool.push({ root, swatch, label });
        }
        return this.pillPool[index];
    }

    private hideAllDomPills(): void {
        for (let i = 0; i < this.activeDomCount; i++) {
            const slot = this.pillPool[i];
            if (slot) slot.root.style.display = 'none';
        }
        this.activeDomCount = 0;
    }

    public updateFrame(
        camera: Camera2D,
        baseZoom: number,
        tileStore: TileGpuStore,
        projCtx: AxisProjectionContext,
        prevProjCtx: AxisProjectionContext | null,
        egoIsolationActive: boolean,
        filterCtx?: LabelFilterContext
    ): void {
        if (this.disposed) return;
        if (!this.hasAnyLabels) {
            if (this.activeDomCount > 0) this.hideAllDomPills();
            return;
        }
        if (!this.ensureMounted() || !this.viewportEl) return;

        const { width: cssW, height: cssH } = this.rendererWrapper.getContainerSize();
        this.syncViewportGeometry(cssW, cssH);

        const activeFilter = filterCtx?.filter ?? null;
        const hasUserRowIdFilter = Boolean(filterCtx?.hasUserRowIdFilter);
        const hasActiveUserFilter = activeFilter !== null || hasUserRowIdFilter;
        const hideUserRejected =
            hasActiveUserFilter && (filterCtx?.userUnselectedOpacity ?? 0.0) <= 0.001;
        const dicts = tileStore.categoricalDictionaries;

        const pruneClusterFilter = (
            filter: DeepgraphFilter,
            attrs: Record<string, unknown> | undefined
        ): DeepgraphFilter => {
            const hasAttr = (col: string): boolean =>
                col === 'x_u16' ||
                col === 'y_u16' ||
                (attrs !== undefined &&
                    Object.prototype.hasOwnProperty.call(attrs, col) &&
                    attrs[col] !== undefined &&
                    attrs[col] !== null);

            let nextRanges = filter.ranges;
            if (filter.ranges) {
                let keptRanges: Record<string, readonly [number, number]> | undefined;
                let omittedAny = false;
                for (const [col, bounds] of Object.entries(filter.ranges)) {
                    if (hasAttr(col)) {
                        if (!keptRanges) keptRanges = {};
                        keptRanges[col] = bounds;
                    } else {
                        omittedAny = true;
                    }
                }
                if (omittedAny) {
                    nextRanges = keptRanges;
                }
            }

            let nextCategories = filter.categories;
            if (filter.categories) {
                let keptCats: Record<string, ReadonlyArray<string | number>> | undefined;
                let omittedAny = false;
                for (const [col, allowed] of Object.entries(filter.categories)) {
                    if (hasAttr(col)) {
                        if (!keptCats) keptCats = {};
                        keptCats[col] = allowed;
                    } else {
                        omittedAny = true;
                    }
                }
                if (omittedAny) {
                    nextCategories = keptCats;
                }
            }

            if (nextRanges === filter.ranges && nextCategories === filter.categories) {
                return filter;
            }
            return {
                ...filter,
                ranges: nextRanges,
                categories: nextCategories,
            };
        };

        const matchesUserFilter = (spec: LabelSpec, id64: bigint | null): boolean => {
            if (!hasActiveUserFilter) return true;
            if (activeFilter !== null) {
                const dataX = resolveLabelAxisCoord(spec, projCtx.xAxis.field, dicts);
                const dataY = resolveLabelAxisCoord(spec, projCtx.yAxis.field, dicts);
                if (dataX === null || dataY === null) return false;
                const effFilter =
                    spec.kind === 'cluster'
                        ? pruneClusterFilter(activeFilter, spec.attributes)
                        : activeFilter;
                if (
                    !evaluatePointMatchesFilterCpu(
                        dataX,
                        dataY,
                        spec.attributes ?? {},
                        effFilter,
                        dicts,
                        null,
                        undefined,
                        spec.x,
                        spec.y
                    )
                ) {
                    return false;
                }
            }
            if (hasUserRowIdFilter && filterCtx?.isRowIdAllowed) {
                if (!filterCtx.isRowIdAllowed(id64, spec)) {
                    return false;
                }
            }
            return true;
        };

        const candidates: LabelCandidateInput[] = [];
        const emittedFocusIds = new Set<bigint>();
        let orderIdx = 0;

        if (this.focusHubSpec) {
            const hId = parseOptionalRowId64(this.focusHubSpec.id);
            if (hId !== null) emittedFocusIds.add(hId);
            const userOk = matchesUserFilter(this.focusHubSpec, hId);
            if (userOk || !hideUserRejected) {
                const autoHex = resolveAutoPillColorHex(this.focusHubSpec, tileStore);
                candidates.push({
                    spec:
                        autoHex !== null && this.focusHubSpec.colorHex === undefined
                            ? { ...this.focusHubSpec, colorHex: autoHex }
                            : this.focusHubSpec,
                    tier: 2,
                    orderIndex: orderIdx++,
                    ...(!userOk ? { dimmed: true } : {}),
                });
            }
        }
        for (let i = 0; i < this.focusNeighborSpecs.length; i++) {
            const nb = this.focusNeighborSpecs[i];
            const nId = parseOptionalRowId64(nb.id);
            if (nId !== null) emittedFocusIds.add(nId);
            const userOk = matchesUserFilter(nb, nId);
            if (!userOk && hideUserRejected) {
                continue;
            }
            const autoHex =
                resolveAutoPillColorHex(nb, tileStore) ??
                this.focusNeighborEdgeColors.get(nb) ??
                null;
            candidates.push({
                spec: autoHex !== null && nb.colorHex === undefined ? { ...nb, colorHex: autoHex } : nb,
                tier: 1,
                orderIndex: orderIdx++,
                ...(!userOk ? { dimmed: true } : {}),
            });
        }

        for (let i = 0; i < this.userSpecs.length; i++) {
            const rawU = this.userSpecs[i];
            const uId = rawU.kind !== 'cluster' ? parseOptionalRowId64(rawU.id) : null;
            if (uId !== null && emittedFocusIds.has(uId)) {
                continue;
            }
            const userOk = matchesUserFilter(rawU, uId);
            if (!userOk && hideUserRejected) {
                continue;
            }
            const autoHex = resolveAutoPillColorHex(rawU, tileStore);
            const u =
                autoHex !== null && rawU.colorHex === undefined
                    ? { ...rawU, colorHex: autoHex }
                    : rawU;
            if (egoIsolationActive && this.focusIdSet.size > 0) {
                if (u.kind === 'node') {
                    if (uId === null || !this.focusIdSet.has(uId)) {
                        continue;
                    }
                    candidates.push({
                        spec: u,
                        tier: 1,
                        orderIndex: orderIdx++,
                        ...(!userOk ? { dimmed: true } : {}),
                    });
                    continue;
                }
                candidates.push({
                    spec: u,
                    tier: 0,
                    orderIndex: orderIdx++,
                    dimmed: true,
                });
            } else {
                candidates.push({
                    spec: u,
                    tier: 0,
                    orderIndex: orderIdx++,
                    ...(!userOk ? { dimmed: true } : {}),
                });
            }
        }

        const culled = cullScreenSpaceLabels({
            candidates,
            cssWidth: cssW,
            cssHeight: cssH,
            camera,
            baseZoom,
            projCtx,
            prevProjCtx,
            isTransitioning: tileStore.isTransitioning,
            transitionT: tileStore.transitionT,
            categoricalDictionaries: tileStore.categoricalDictionaries,
            maxVisible: this.maxVisible,
            collisionPaddingPx: this.collisionPaddingPx,
            fontSizePx: this.fontSizePx,
            measureTextWidth: (txt, sz, isCluster) =>
                this.measureTextWidthDom(txt, sz, isCluster),
        });

        const isLightBg = tileStore.lightBackground;
        for (let i = 0; i < culled.length; i++) {
            const pill = culled[i];
            const slot = this.ensurePoolSlot(i);
            const root = slot.root;
            const isHub = pill.tier === 2;
            const isCluster = pill.kind === 'cluster';

            root.style.display = 'flex';
            root.style.left = `${pill.left}px`;
            root.style.top = `${pill.top}px`;
            root.style.width = `${pill.width}px`;
            root.style.height = `${pill.height}px`;
            root.style.padding = isCluster ? '0 8px' : '0 7px';
            root.style.fontSize = `${this.fontSizePx}px`;
            root.style.fontWeight = isHub || isCluster ? '600' : '500';
            root.style.opacity = pill.dimmed ? '0.32' : '1';
            root.style.zIndex = isHub ? '3' : pill.tier === 1 ? '2' : '1';

            if (isLightBg) {
                if (isHub) {
                    root.style.background = 'rgba(15,23,42,0.94)';
                    root.style.color = '#ffffff';
                    root.style.border = `1.5px solid ${
                        pill.colorHex !== null ? formatHexRgbCss(pill.colorHex) : '#0f172a'
                    }`;
                    root.style.boxShadow = '0 3px 10px rgba(15,23,42,0.20)';
                } else {
                    root.style.background = 'rgba(255,255,255,0.92)';
                    root.style.color = '#0f172a';
                    root.style.border = `1px solid ${
                        pill.colorHex !== null
                            ? formatRgbaCss(pill.colorHex, 0.48)
                            : 'rgba(15,23,42,0.18)'
                    }`;
                    root.style.boxShadow = '0 2px 6px rgba(15,23,42,0.10)';
                }
            } else if (isHub) {
                root.style.background = 'rgba(15,23,42,0.95)';
                root.style.color = '#f8fafc';
                root.style.border = `1.5px solid ${
                    pill.colorHex !== null
                        ? formatHexRgbCss(pill.colorHex)
                        : 'rgba(248,250,252,0.88)'
                }`;
                root.style.boxShadow = '0 3px 10px rgba(0,0,0,0.55)';
            } else {
                root.style.background = isCluster
                    ? 'rgba(15,19,30,0.86)'
                    : 'rgba(17,23,36,0.90)';
                root.style.color = isCluster ? '#f1f5f9' : '#e2e8f0';
                root.style.border = `1px solid ${
                    pill.colorHex !== null
                        ? formatRgbaCss(pill.colorHex, 0.52)
                        : 'rgba(148,163,184,0.30)'
                }`;
                root.style.boxShadow = '0 2px 7px rgba(0,0,0,0.42)';
            }

            if (pill.colorHex !== null) {
                slot.swatch.style.display = 'inline-block';
                slot.swatch.style.background = formatHexRgbCss(pill.colorHex);
            } else {
                slot.swatch.style.display = 'none';
            }

            if (slot.label.textContent !== pill.text) {
                slot.label.textContent = pill.text;
            }
        }

        for (let i = culled.length; i < this.activeDomCount; i++) {
            const slot = this.pillPool[i];
            if (slot) slot.root.style.display = 'none';
        }
        this.activeDomCount = culled.length;
    }

    public dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.clearAll();
        this.pillPool = [];
        this.textWidthCache.clear();
        this.measureCtx = null;
        if (this.anchorEl) {
            this.anchorEl.remove();
            this.anchorEl = null;
        }
        this.viewportEl = null;
    }
}
