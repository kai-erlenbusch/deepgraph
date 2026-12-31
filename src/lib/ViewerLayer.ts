import {
    buildDensityInfo,
    buildSessionAreaCatalogProbe,
    evaluateAreaDensityPlan,
    isOrthoSpatialFieldPair,
    matchActiveAreaData,
} from '../core/areaDensityPlan.ts';
import { ComputeRasterizer } from '../core/ComputeRasterizer.ts';
import { EdgeOverlay, type EdgeLayerSlotName } from '../core/EdgeOverlay.ts';
import {
    evaluatePointMatchesFilterCpu,
    FilterGpuResources,
    hasNonGeoFilterClauses,
    MAX_LASSO_GPU_VERTICES,
    parseExactRowIdBigInt,
    parseOptionalRowId64,
    planGpuFilterExecution,
    simplifyRdpPolygon,
    unprojectCssToData64,
    type AxisProjectionContext,
} from '../core/FilterGpuResources.ts';
import {
    HighlightOverlay,
    MAX_NEIGHBOR_HIT_MARKERS,
    type HighlightMarkerSpec,
} from '../core/HighlightOverlay.ts';
import { LabelOverlay } from '../core/LabelOverlay.ts';
import { PickingLayer, type GpuPickWinner } from '../core/PickingLayer.ts';
import { Renderer } from '../core/Renderer.ts';
import { SelectionOverlay } from '../core/SelectionOverlay.ts';
import { TileGpuStore } from '../core/TileGpuStore.ts';
import { DatasetSession } from './DatasetSession.ts';
import {
    INTERNAL_DIAGNOSTICS,
    type InternalDiagnosticsHandle,
} from './diagnostics.ts';
import { RenderLoop } from './RenderLoop.ts';
import type {
    CategoryCountsSummary,
    ColumnarEdgeBatch,
    DatasetMetadataSummary,
    DeepgraphEncoding,
    DeepgraphEventMap,
    DeepgraphFilter,
    DeepgraphOptions,
    DeepgraphPlot,
    DeepgraphStatic,
    DensityAccuracy,
    DensityInfo,
    DensityReason,
    EdgeSpec,
    EdgeStyleOptions,
    EgoEdgeResolver,
    EgoFocusMode,
    HoverFieldsOption,
    InteractionMode,
    LabelSpec,
    LabelStyleOptions,
    LoadDatasetOptions,
    PointHitEvent,
    RectBrushClause,
    RowAttributeResolver,
    SelectionGeometryClause,
    TileSource,
    ViewOptionsPatch,
    ViewportState,
    ViewStateSnapshot,
} from './types.ts';
import { ViewState } from './ViewState.ts';

type ListenerSet<T> = Set<(payload: T) => void>;

const DEFAULT_FIT_ZOOM = 1.61;
const HOVER_THROTTLE_MS = 45;
const BRUSH_EMIT_THROTTLE_MS = 16;

function remapSpan(v: number, src: [number, number], dst: [number, number]): number {
    const s = src[1] - src[0];
    const t = Math.abs(s) < 1e-12 ? 0.5 : (v - src[0]) / s;
    return dst[0] + t * (dst[1] - dst[0]);
}

function cloneFilter(filter: DeepgraphFilter | null | undefined): DeepgraphFilter | null {
    if (!filter) return null;
    const out: DeepgraphFilter = {};
    if (filter.rect !== undefined) {
        out.rect = filter.rect ? { ...filter.rect } : null;
    }
    if (filter.lasso !== undefined) {
        out.lasso = filter.lasso
            ? { points: filter.lasso.points.map((p) => [p[0], p[1]] as const) }
            : null;
    }
    if (filter.ranges) {
        const ranges: Record<string, readonly [number, number]> = {};
        for (const [k, v] of Object.entries(filter.ranges)) {
            if (v && v.length >= 2) {
                ranges[k] = [v[0], v[1]];
            }
        }
        out.ranges = ranges;
    }
    if (filter.categories) {
        const cats: Record<string, ReadonlyArray<string | number>> = {};
        for (const [k, v] of Object.entries(filter.categories)) {
            if (Array.isArray(v)) {
                cats[k] = [...v];
            }
        }
        out.categories = cats;
    }
    if (filter.unselectedOpacity !== undefined) {
        out.unselectedOpacity = filter.unselectedOpacity;
    }
    return out;
}

function hasAnyFilterClause(filter: DeepgraphFilter | null | undefined): boolean {
    if (!filter) return false;
    if (filter.rect) return true;
    if (filter.lasso && filter.lasso.points.length >= 3) return true;
    if (filter.ranges && Object.keys(filter.ranges).length > 0) return true;
    if (filter.categories && Object.keys(filter.categories).length > 0) return true;
    return false;
}

function normalizeHoverFields(
    raw: HoverFieldsOption | undefined
): ReadonlyArray<string> | 'all' | null {
    if (raw === 'all') return 'all';
    if (Array.isArray(raw)) return [...raw];
    return null;
}

function collectExplicitEncodingFields(encoding: DeepgraphEncoding): string[] {
    const out: string[] = [];
    const pushChan = (ch: unknown) => {
        if (typeof ch === 'string' && ch.length > 0) {
            out.push(ch);
        } else if (
            ch &&
            typeof ch === 'object' &&
            typeof (ch as { field?: unknown }).field === 'string' &&
            ((ch as { field: string }).field.length > 0)
        ) {
            out.push((ch as { field: string }).field);
        }
    };
    pushChan(encoding.x);
    pushChan(encoding.y);
    pushChan(encoding.color);
    pushChan(encoding.size);
    return out;
}

function collectFilterColumns(filter: DeepgraphFilter | null | undefined): Set<string> {
    const out = new Set<string>();
    if (!filter) return out;
    if (filter.ranges) {
        for (const [col, pair] of Object.entries(filter.ranges)) {
            if (pair && pair.length >= 2 && Number.isFinite(pair[0]) && Number.isFinite(pair[1])) {
                out.add(col);
            }
        }
    }
    if (filter.categories) {
        for (const [col, vals] of Object.entries(filter.categories)) {
            if (Array.isArray(vals)) out.add(col);
        }
    }
    return out;
}

function storeHoldsPendingAxisChange(store: TileGpuStore): boolean {
    if (!store.hasPendingLanesState) return false;
    const p = store.pendingTargetConfig;
    if (!p) return false;
    const c = store.currentConfig;
    return (
        p.x.field !== c.x.field ||
        p.y.field !== c.y.field ||
        p.x.transform !== c.x.transform ||
        p.y.transform !== c.y.transform ||
        p.x.range[0] !== c.x.range[0] ||
        p.x.range[1] !== c.x.range[1] ||
        p.y.range[0] !== c.y.range[0] ||
        p.y.range[1] !== c.y.range[1]
    );
}

export class ViewerLayer implements DeepgraphPlot {
    rendererWrapper: Renderer;
    tileStore: TileGpuStore;
    filterResources: FilterGpuResources;
    computeRasterizer: ComputeRasterizer;
    pickingLayer: PickingLayer;
    edgeOverlay: EdgeOverlay;
    selectionOverlay: SelectionOverlay;
    highlightOverlay: HighlightOverlay;
    labelOverlay: LabelOverlay;
    viewState: ViewState;
    renderLoop: RenderLoop;
    session: DatasetSession | null = null;
    private maxTileCache: number;
    private maxTileCacheBytes?: number | null;
    private defaultKeepColumns?: ReadonlyArray<string>;
    private defaultPreset?: DeepgraphOptions['preset'];
    private configuredHoverFields: HoverFieldsOption | undefined;
    activeHoverFields: ReadonlyArray<string> | 'all' | null = null;
    private prePendingEncoding: DeepgraphEncoding | null = null;
    resolveRowAttributes?: RowAttributeResolver;
    private resolveRowAttributesOnHover: boolean;
    resolveEdges?: EgoEdgeResolver;
    resolveEdgesOnHover: boolean;
    egoFocusMode: EgoFocusMode = 'arcs';
    private focusUnselectedOpacity = 0.12;
    hasActiveEgoIsolation = false;
    private egoFocusSeq = 0;
    enableRowIdIndex: boolean;
    maxSelectedRowIds?: number;
    probedMarkerRowIdAllowed = new Map<bigint, boolean>();
    probedLabelRowIdAllowed = new Map<bigint, boolean>();
    userRowIdFilterHasAnyIds = false;
    rowIdFilterSeq = 0;
    activeRowIdFilterSeq = 0;
    isRowIdFilterInFlight = false;

    loadGeneration = 0;
    activeLoadController: AbortController | null = null;
    private hoverSeq = 0;
    private lastHoverDispatchMs = 0;
    private lastHoverWasNull = true;
    private activeHoverWinnerKey: string | null = null;
    hoverAbortController: AbortController | null = null;
    egoHoverAbortController: AbortController | null = null;
    egoClickAbortController: AbortController | null = null;
    clickAbortController: AbortController | null = null;
    private activePickAbortControllers = new Set<AbortController>();
    private deferredViewOp: (() => void) | null = null;
    destroyed = false;
    private device: GPUDevice | null = null;
    private boundUncapturedError: ((event: any) => void) | null = null;

    // Interactive 2D brush / spotlight-lens / lasso state
    dragSubMode: 'draw-rect' | 'translate-rect' | 'draw-lasso' | null = null;
    dragPreFilterSnapshot: DeepgraphFilter | null = null;
    dragTranslateBaseRect: RectBrushClause | null = null;
    dragTranslateAnchorData: { dataX: number; dataY: number } | null = null;
    dragLassoCssPath: [number, number][] = [];
    lastBrushEmitMs = 0;

    private lastDensityKind: DensityAccuracy = 'loaded_only';
    private lastDensityReason: DensityReason = 'no_dataset';

    private listeners: {
        [K in keyof DeepgraphEventMap]: ListenerSet<DeepgraphEventMap[K]>;
    } = {
        click: new Set(),
        hover: new Set(),
        select: new Set(),
        brush: new Set(),
        telemetry: new Set(),
        density: new Set(),
        load: new Set(),
        error: new Set(),
    };

    private constructor(
        rendererWrapper: Renderer,
        tileStore: TileGpuStore,
        filterResources: FilterGpuResources,
        computeRasterizer: ComputeRasterizer,
        pickingLayer: PickingLayer,
        edgeOverlay: EdgeOverlay,
        selectionOverlay: SelectionOverlay,
        highlightOverlay: HighlightOverlay,
        labelOverlay: LabelOverlay,
        device: GPUDevice | null,
        options: DeepgraphOptions = {}
    ) {
        this.rendererWrapper = rendererWrapper;
        this.tileStore = tileStore;
        this.filterResources = filterResources;
        this.computeRasterizer = computeRasterizer;
        this.pickingLayer = pickingLayer;
        this.edgeOverlay = edgeOverlay;
        this.selectionOverlay = selectionOverlay;
        this.highlightOverlay = highlightOverlay;
        this.labelOverlay = labelOverlay;
        this.device = device;
        this.maxTileCache = options.maxTileCache ?? 250;
        this.maxTileCacheBytes = options.maxTileCacheBytes;
        this.defaultKeepColumns = options.keepColumns;
        this.defaultPreset = options.preset;
        this.configuredHoverFields =
            options.hoverFields !== undefined
                ? normalizeHoverFields(options.hoverFields)
                : undefined;
        this.activeHoverFields = normalizeHoverFields(options.hoverFields);
        this.resolveRowAttributes = options.resolveRowAttributes;
        this.resolveRowAttributesOnHover = Boolean(options.resolveRowAttributesOnHover);
        this.resolveEdges = options.resolveEdges;
        this.resolveEdgesOnHover = options.resolveEdgesOnHover ?? true;
        this.egoFocusMode = options.egoFocusMode === 'isolate' ? 'isolate' : 'arcs';
        if (
            options.focusUnselectedOpacity !== undefined &&
            Number.isFinite(options.focusUnselectedOpacity)
        ) {
            this.focusUnselectedOpacity = Math.max(
                0.0,
                Math.min(1.0, options.focusUnselectedOpacity)
            );
        }
        highlightOverlay.showNeighborRings = this.egoFocusMode !== 'isolate';
        this.enableRowIdIndex =
            Boolean(options.enableRowIdIndex) || this.egoFocusMode === 'isolate';
        this.maxSelectedRowIds = options.maxSelectedRowIds;
        this.viewState = new ViewState(options.detailOffset ?? 2);

        rendererWrapper.interactionMode = options.interactionMode ?? 'pan';
        rendererWrapper.shiftDragMode = options.shiftDragMode ?? 'brush';
        this.syncCanvasCursor();

        if (options.filter) {
            const cloned = cloneFilter(options.filter);
            if (
                cloned?.unselectedOpacity !== undefined &&
                Number.isFinite(cloned.unselectedOpacity)
            ) {
                filterResources.baseUnselectedOpacity = Math.max(
                    0,
                    Math.min(1, cloned.unselectedOpacity)
                );
            }
            filterResources.currentFilter = hasAnyFilterClause(cloned) ? cloned : null;
            filterResources.bumpNonGeoFilterRevision();
        }
        if (options.hoverEdgeStyle) {
            edgeOverlay.setHoverStyle(options.hoverEdgeStyle);
        }
        if (options.pinnedEdgeStyle) {
            edgeOverlay.setPinnedStyle(options.pinnedEdgeStyle);
        }
        const hasInitEdges = options.edges
            ? Array.isArray(options.edges)
                ? options.edges.length > 0
                : (options.edges as ColumnarEdgeBatch).count > 0
            : false;
        if (options.edges && hasInitEdges) {
            edgeOverlay.setStaticEdges(options.edges, options.edgeStyle);
        } else if (options.edgeStyle) {
            edgeOverlay.setStyle(options.edgeStyle);
        }

        tileStore.onSlotBindingsInvalidated = (slot) => {
            computeRasterizer.invalidateSlot(slot);
            pickingLayer.invalidateSlot(slot);
        };

        tileStore.onSlotDisposed = (slot) => {
            computeRasterizer.invalidateSlot(slot);
            pickingLayer.invalidateSlot(slot);
            filterResources.clearSingleSlotMask(slot);
        };

        tileStore.onSlotMaskUploaded = (slot, userSlices, egoSlices, userCatBitsets) => {
            if (userSlices !== undefined) {
                filterResources.writeUserSlotMaskSlices(slot, userSlices, userCatBitsets);
            }
            if (egoSlices !== undefined) {
                filterResources.writeEgoSlotMaskSlices(slot, egoSlices);
            }
        };

        rendererWrapper.onCanvasClick = (cssX, cssY) => {
            void this.handleCanvasClick(cssX, cssY);
        };

        rendererWrapper.onCanvasHover = (cssX, cssY) => {
            this.updateHoverCursorForBrush(cssX, cssY);
            this.handleCanvasHover(cssX, cssY);
        };

        rendererWrapper.onCanvasPointerLeave = () => {
            this.clearHoverState(true);
            this.syncCanvasCursor();
        };

        rendererWrapper.onSelectionDragStart = (mode, cssX, cssY) =>
            handleSelectionDragStart(this, mode, cssX, cssY);
        rendererWrapper.onSelectionDragMove = (mode, sX, sY, cssX, cssY) =>
            handleSelectionDragMove(this, mode, sX, sY, cssX, cssY);
        rendererWrapper.onSelectionDragEnd = (
            mode,
            sX,
            sY,
            cssX,
            cssY,
            travel,
            committed
        ) => handleSelectionDragEnd(this, mode, sX, sY, cssX, cssY, travel, committed);

        const rl = new RenderLoop({
            rendererWrapper,
            tileStore,
            computeRasterizer,
            edgeOverlay,
            selectionOverlay,
            highlightOverlay,
            labelOverlay,
            getHasActiveEgoIsolation: () => this.hasActiveEgoIsolation,
            getHasActiveSlotBitmask: () => filterResources.hasSlotBitmask,
            getLabelFilterContext: () => ({
                filter: filterResources.currentFilter,
                hasUserRowIdFilter: filterResources.hasUserSlotBitmask,
                userUnselectedOpacity: filterResources.getEffectiveUserUnselectedOpacity(),
                isRowIdAllowed: (rowId64, spec) => {
                    if (!filterResources.hasUserSlotBitmask) return true;
                    if (rowId64 !== null) {
                        if (this.isRowIdFilterInFlight) {
                            return this.probedLabelRowIdAllowed.get(rowId64) === true;
                        }
                        if (!this.userRowIdFilterHasAnyIds) return false;
                        return this.probedLabelRowIdAllowed.get(rowId64) === true;
                    }
                    if (!this.userRowIdFilterHasAnyIds) return false;
                    const attrs = spec.attributes;
                    if (attrs) {
                        const dicts = tileStore.categoricalDictionaries;
                        for (const colName of Object.keys(dicts)) {
                            if (
                                Object.prototype.hasOwnProperty.call(attrs, colName) &&
                                attrs[colName] !== undefined &&
                                attrs[colName] !== null
                            ) {
                                const present = filterResources.isUserMaskCategoryPresent(
                                    colName,
                                    attrs[colName],
                                    dicts
                                );
                                if (present === false) return false;
                            }
                        }
                    }
                    return true;
                },
            }),
            getActiveFilter: () => filterResources.currentFilter,
            isMarkerVisible: (marker) => this.isHighlightMarkerVisible(marker),
            getProjectionContexts: (sess) => this.buildProjectionContexts(sess),
            getExtraGpuBytes: () => this.extraGpuBytes(),
            getExtraCpuBytes: () => filterResources.getRetainedCpuBytes(),
            viewState: this.viewState,
            getSession: () => this.session,
            onTelemetry: (snap) => this.emit('telemetry', snap),
            onDensitySync: () => this.emitDensityIfChanged(),
            onError: (err) => this.emit('error', err),
        });
        this.renderLoop = rl;
        tileStore.onQueuedAxesApplied = () => {
            if (!this.session) return;
            this.syncFilterExtraColumns();
            this.session.cacheChanged = true;
            this.emitDensityIfChanged();
            rl.markDirty();
        };
        tileStore.onColumnEvictedFromSlot = (tileKey, colName) => {
            this.session?.dropEvictedTileColumn(tileKey, colName);
        };
        tileStore.onRequestedColumnsChanged = (cols) => {
            this.session?.setRequestedColumns(cols);
        };
        tileStore.onPendingLanesPromoted = () => {
            if (!this.session) return;
            this.prePendingEncoding = null;
            this.syncCameraBaseZoom();
            const op = this.deferredViewOp;
            this.deferredViewOp = null;
            op?.();
            this.syncFilterExtraColumns();
            this.session.cacheChanged = true;
            this.emitDensityIfChanged();
            rl.markDirty();
        };
        tileStore.onPendingLanesFailed = (failedColumns) => {
            if (!this.session || this.destroyed) return;
            this.deferredViewOp = null;
            if (this.prePendingEncoding) {
                const restore = this.prePendingEncoding;
                this.prePendingEncoding = null;
                this.viewState.applyEncoding(
                    restore,
                    this.session.summary.stats,
                    tileStore.categoricalDictionaries
                );
            }
            this.syncFilterExtraColumns();
            const err = this.session.getLastColumnLoadError(failedColumns);
            this.syncCameraBaseZoom();
            this.session.cacheChanged = true;
            this.emitDensityIfChanged();
            rl.markDirty();
            this.emit('error', err);
        };

        if (device) {
            this.boundUncapturedError = (event: any) => {
                const msg =
                    event?.error?.message ?? String(event?.error ?? 'Unknown WebGPU error');
                const err = new Error(`WebGPU VRAM Crash: ${msg}`);
                console.error('WebGPU uncapturederror:', msg);
                this.emit('error', err);
            };
            device.addEventListener('uncapturederror', this.boundUncapturedError);
            if (device.lost && typeof device.lost.then === 'function') {
                void device.lost.then((info: any) => {
                    if (!this.destroyed && info?.reason !== 'destroyed') {
                        rl.stop();
                        this.emit(
                            'error',
                            new Error(
                                `WebGPU device lost (${info?.reason ?? 'unknown'}): ${
                                    info?.message ?? ''
                                }`
                            )
                        );
                    }
                });
            }
        }

        rl.start();
    }

    public static isSupported(): boolean {
        return typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean(navigator.gpu);
    }

    private static clearWebGpuFallback(container: HTMLElement | null | undefined): void {
        if (!container?.children) return;
        for (const child of Array.from(container.children)) {
            if (child.classList?.contains('dg-webgpu-fallback')) {
                child.remove();
            }
        }
    }

    private static renderWebGpuFallback(
        container: HTMLElement,
        fallbackImage: DeepgraphOptions['fallbackImage']
    ): void {
        if (!fallbackImage || typeof document === 'undefined' || !container) return;
        const rawSrc =
            typeof fallbackImage === 'string'
                ? fallbackImage
                : typeof fallbackImage === 'object'
                  ? fallbackImage.src
                  : '';
        if (typeof rawSrc !== 'string') return;
        const src = rawSrc.trim();
        if (!src) return;

        // Strip ASCII control characters & whitespace before scheme inspection to block obfuscated `javascript:` / `vbscript:` URLs
        const normalizedSchemeCheck = src.replace(/[\u0000-\u0020]+/g, '').toLowerCase();
        const colonIdx = normalizedSchemeCheck.indexOf(':');
        const slashIdx = normalizedSchemeCheck.search(/[/?#]/);
        if (colonIdx >= 0 && (slashIdx < 0 || colonIdx < slashIdx)) {
            const scheme = normalizedSchemeCheck.slice(0, colonIdx);
            const isAllowedDataImage =
                scheme === 'data' && /^data:image\/[a-z0-9.+-]+[,;]/i.test(normalizedSchemeCheck);
            const isAllowedHttpOrBlob =
                scheme === 'https' || scheme === 'http' || scheme === 'blob';
            if (!isAllowedHttpOrBlob && !isAllowedDataImage) {
                return;
            }
        }

        ViewerLayer.clearWebGpuFallback(container);

        const altText =
            typeof fallbackImage === 'object' && typeof fallbackImage.alt === 'string'
                ? fallbackImage.alt
                : 'Static plot preview';
        const msgText =
            typeof fallbackImage === 'object' && typeof fallbackImage.message === 'string'
                ? fallbackImage.message
                : 'WebGPU is not available in this browser. Showing a static preview.';

        const wrapper = document.createElement('div');
        wrapper.className = 'dg-webgpu-fallback';
        wrapper.style.width = '100%';
        wrapper.style.height = '100%';
        wrapper.style.display = 'flex';
        wrapper.style.flexDirection = 'column';
        wrapper.style.alignItems = 'center';
        wrapper.style.justifyContent = 'center';
        wrapper.style.boxSizing = 'border-box';
        wrapper.style.padding = '16px';
        wrapper.style.gap = '10px';
        wrapper.style.background = '#0f131a';
        wrapper.style.color = '#dbe2ef';
        wrapper.style.fontFamily = 'system-ui, -apple-system, sans-serif';
        wrapper.style.textAlign = 'center';
        wrapper.style.overflow = 'hidden';

        const img = document.createElement('img');
        img.className = 'dg-webgpu-fallback-image';
        img.src = src;
        img.alt = altText;
        img.style.maxWidth = '100%';
        img.style.maxHeight = msgText.length > 0 ? 'calc(100% - 36px)' : '100%';
        img.style.objectFit = 'contain';
        img.style.borderRadius = '4px';
        img.style.display = 'block';
        wrapper.appendChild(img);

        if (msgText.length > 0) {
            const p = document.createElement('p');
            p.className = 'dg-webgpu-fallback-message';
            p.textContent = msgText;
            p.style.margin = '0';
            p.style.fontSize = '13px';
            p.style.lineHeight = '1.4';
            p.style.opacity = '0.9';
            wrapper.appendChild(p);
        }

        container.appendChild(wrapper);
    }

    public static async create(
        container: HTMLElement,
        options: DeepgraphOptions = {}
    ): Promise<DeepgraphPlot> {
        if (!ViewerLayer.isSupported()) {
            ViewerLayer.renderWebGpuFallback(container, options.fallbackImage);
            throw new Error('WebGPU is not supported by your browser.');
        }
        ViewerLayer.clearWebGpuFallback(container);
        const rendererWrapper = new Renderer(
            container,
            options.powerPreference ?? 'high-performance'
        );
        try {
            await rendererWrapper.init();
        } catch (err) {
            rendererWrapper.dispose();
            ViewerLayer.renderWebGpuFallback(container, options.fallbackImage);
            throw err;
        }

        const device = rendererWrapper.device;
        if (!device) {
            rendererWrapper.dispose();
            ViewerLayer.renderWebGpuFallback(container, options.fallbackImage);
            throw new Error('Failed to initialize WebGPU device.');
        }

        const maxTileCache = options.maxTileCache ?? 250;
        const maxSlots = Math.max(264, maxTileCache + 16);
        const initialBounds = { minX: -1.0, maxX: 1.0, minY: -1.0, maxY: 1.0 };

        let viewerRef: ViewerLayer | null = null;
        const tileStore = new TileGpuStore(device, initialBounds, maxSlots, (tile) => {
            viewerRef?.session?.releaseTileCpuBuffers(tile);
        });
        const filterResources = new FilterGpuResources(device, maxSlots);
        filterResources.init();
        const computeRasterizer = new ComputeRasterizer(
            rendererWrapper,
            maxSlots,
            filterResources
        );
        const pickingLayer = new PickingLayer(
            rendererWrapper,
            maxSlots,
            filterResources
        );
        const edgeOverlay = new EdgeOverlay(
            rendererWrapper,
            filterResources,
            options.edgeStyle,
            options.pinnedEdgeStyle,
            options.hoverEdgeStyle
        );
        const selectionOverlay = new SelectionOverlay(rendererWrapper);
        const highlightOverlay = new HighlightOverlay(rendererWrapper);
        const labelOverlay = new LabelOverlay(
            rendererWrapper,
            options.labels,
            options.labelStyle
        );

        const viewer = new ViewerLayer(
            rendererWrapper,
            tileStore,
            filterResources,
            computeRasterizer,
            pickingLayer,
            edgeOverlay,
            selectionOverlay,
            highlightOverlay,
            labelOverlay,
            device,
            options
        );
        viewerRef = viewer;

        if (options.url) {
            try {
                await viewer.load(options.url, {
                    preset: options.preset,
                    encoding: options.encoding,
                    keepColumns: options.keepColumns,
                    ...(options.hoverFields !== undefined
                        ? { hoverFields: options.hoverFields }
                        : {}),
                });
            } catch (err) {
                viewer.destroy();
                throw err;
            }
        }
        return viewer;
    }

    getDrawnAxesState(): {
        xField: string | null;
        yField: string | null;
        isSpatialX: boolean;
        isSpatialY: boolean;
        effectiveFlipY: boolean;
    } {
        const cfg = this.tileStore.currentConfig;
        const xf = cfg.x.field;
        const yf = cfg.y.field;
        return {
            xField: xf === 'x_u16' ? null : xf,
            yField: yf === 'y_u16' ? null : yf,
            isSpatialX: xf === 'x_u16' || xf === 'y_u16',
            isSpatialY: yf === 'y_u16' || yf === 'x_u16',
            effectiveFlipY:
                (this.tileStore.queuedAxes || this.tileStore.hasPendingLanesState) &&
                yf === 'y_u16'
                    ? cfg.y.range[0] < cfg.y.range[1]
                    : this.viewState.effectiveFlipY,
        };
    }

    buildProjectionContexts(session: DatasetSession): {
        current: AxisProjectionContext;
        previous: AxisProjectionContext | null;
    } {
        const cfg = this.tileStore.currentConfig;
        const prevCfg = this.tileStore.previousConfig;
        const currentEffectiveFlipY = this.getDrawnAxesState().effectiveFlipY;

        const current: AxisProjectionContext = {
            xAxis: cfg.x,
            yAxis: cfg.y,
            rootBounds: session.summary.rootBounds,
            dataBounds: session.summary.dataBounds,
            effectiveFlipY: currentEffectiveFlipY,
            colOrigins: this.tileStore.colOrigins,
        };

        const isTransitioning = this.tileStore.isTransitioning;
        const prevEffectiveFlipY =
            prevCfg.y.field === 'y_u16'
                ? prevCfg.y.range[0] < prevCfg.y.range[1]
                : currentEffectiveFlipY;
        const previous: AxisProjectionContext | null = isTransitioning
            ? {
                  xAxis: prevCfg.x,
                  yAxis: prevCfg.y,
                  rootBounds: session.summary.rootBounds,
                  dataBounds: session.summary.dataBounds,
                  effectiveFlipY: prevEffectiveFlipY,
                  colOrigins: this.tileStore.colOrigins,
              }
            : null;

        return { current, previous };
    }

    private isHighlightMarkerVisible(marker: HighlightMarkerSpec): boolean {
        const filter = this.filterResources.currentFilter;
        const hasBitmask = this.filterResources.hasSlotBitmask;
        if (!hasBitmask && !hasAnyFilterClause(filter)) {
            return true;
        }
        // Transient GPU instant-hover ring (`pendingDecode === true` before `decodeTileRow` completes)
        // was already filter-tested directly inside `PickingLayer` compute shader!
        if (marker.pendingDecode) {
            return true;
        }

        const session = this.session;
        if (!session) return true;

        const rowId64 = parseOptionalRowId64(marker.rowIdBigInt ?? marker.rowId);
        if (this.filterResources.hasUserSlotBitmask) {
            if (marker.rawRowIdx >= 0) {
                const tileKey = `${marker.tileZ}/${marker.tileX}/${marker.tileY}`;
                const slotIdx = this.tileStore.tileKeyToSlot.get(tileKey);
                if (slotIdx !== undefined) {
                    if (!this.filterResources.isUserSlotRowSelected(slotIdx, marker.rawRowIdx)) {
                        return false;
                    }
                } else if (
                    rowId64 === null ||
                    this.probedMarkerRowIdAllowed.get(rowId64) !== true
                ) {
                    return false;
                }
            } else if (rowId64 === null || this.probedMarkerRowIdAllowed.get(rowId64) !== true) {
                return false;
            }
        }
        if (this.hasActiveEgoIsolation && this.filterResources.hasEgoSlotBitmask) {
            if (
                marker.kind === 'selected' ||
                (marker.kind === 'neighbor' && marker.rawRowIdx < 0)
            ) {
                // Selected hub & 1-hop neighbor targets are always part of the focused ego set
            } else if (marker.rawRowIdx >= 0) {
                const tileKey = `${marker.tileZ}/${marker.tileX}/${marker.tileY}`;
                const slotIdx = this.tileStore.tileKeyToSlot.get(tileKey);
                if (
                    slotIdx !== undefined &&
                    !this.filterResources.isEgoSlotRowSelected(slotIdx, marker.rawRowIdx)
                ) {
                    return false;
                }
            }
        }
        if (!filter) return true;

        const drawn = this.getDrawnAxesState();
        let spatialX: number;
        let spatialY: number;
        if (
            marker.rawRowIdx < 0 &&
            marker.spatialX !== undefined &&
            marker.spatialY !== undefined
        ) {
            spatialX = marker.spatialX;
            spatialY = marker.spatialY;
        } else {
            const sp = this.tileU16ToSpatial(
                marker.tileZ,
                marker.tileX,
                marker.tileY,
                marker.xU16,
                marker.yU16
            );
            spatialX = sp.spatialX;
            spatialY = sp.spatialY;
        }

        const resolveCoord = (field: string | null, fallbackSpatial: number): number | null => {
            if (!field) return fallbackSpatial;
            if (field === 'x_u16') return spatialX;
            if (field === 'y_u16') return spatialY;
            const raw = marker.attributes[field];
            if (raw === null || raw === undefined) return null;
            if (typeof raw === 'number') {
                return Number.isFinite(raw) ? raw : null;
            }
            if (typeof raw === 'string') {
                const dict = this.tileStore.categoricalDictionaries[field];
                const idx = dict ? dict.indexOf(raw) : -1;
                if (idx >= 0) return idx;
                const trimmed = raw.trim();
                if (!trimmed) return null;
                const parsed = Number(trimmed);
                return Number.isFinite(parsed) ? parsed : null;
            }
            return null;
        };

        const dataX = resolveCoord(drawn.xField, spatialX);
        const dataY = resolveCoord(drawn.yField, spatialY);
        if (dataX === null || dataY === null) return false;
        return evaluatePointMatchesFilterCpu(
            dataX,
            dataY,
            marker.attributes,
            filter,
            this.tileStore.categoricalDictionaries,
            null,
            rowId64 ?? undefined,
            spatialX,
            spatialY
        );
    }

    private getGpuFilterCapabilityContext(
        cfg: {
            x: { field: string };
            y: { field: string };
            color?: { field: string };
            size?: { field: string };
        } = this.tileStore.currentConfig
    ) {
        const fallbackCfg = this.tileStore.pendingTargetConfig ?? this.tileStore.currentConfig;
        const xField = cfg.x.field;
        const yField = cfg.y.field;
        const isXSpatial = xField === 'x_u16' || xField === 'y_u16';
        const isYSpatial = yField === 'y_u16' || yField === 'x_u16';

        return {
            isXSpatial,
            isYSpatial,
            xField,
            yField,
            colorField: cfg.color?.field ?? fallbackCfg.color.field,
            sizeField: cfg.size?.field ?? fallbackCfg.size.field,
            schemaFields: this.session?.summary.schemaFields ?? [],
            categories: this.tileStore.categoricalDictionaries,
        };
    }

    private syncFilterExtraColumns(
        resetExhaustedFailures: ReadonlyArray<string> | boolean = false
    ): void {
        if (!this.session) return;
        const targetCfg = this.tileStore.pendingTargetConfig ?? this.tileStore.currentConfig;
        const plan = planGpuFilterExecution(
            this.filterResources.currentFilter,
            this.getGpuFilterCapabilityContext(targetCfg)
        );
        const next1 = plan.supported ? plan.extraFilterField1 : '';
        const next2 = plan.supported ? plan.extraFilterField2 : '';
        const { changed, cols } = this.tileStore.setFilterExtraColumns(next1, next2);
        if (
            changed ||
            (Array.isArray(resetExhaustedFailures) && resetExhaustedFailures.length > 0) ||
            resetExhaustedFailures === true
        ) {
            this.session.setRequestedColumns(cols, resetExhaustedFailures);
        }
    }

    private syncCanvasCursor(): void {
        const mode = this.rendererWrapper.interactionMode;
        this.rendererWrapper.canvas.style.cursor =
            mode === 'brush' || mode === 'lasso' ? 'crosshair' : 'grab';
    }

    updateHoverCursorForBrush(cssX: number, cssY: number): void {
        if (!this.session) return;
        const mode = this.rendererWrapper.interactionMode;
        if (mode !== 'brush') return;
        const rect = this.filterResources.currentFilter?.rect;
        if (!rect) {
            this.rendererWrapper.canvas.style.cursor = 'crosshair';
            return;
        }
        const { current } = this.buildProjectionContexts(this.session);
        const inside = this.selectionOverlay.isCssInsideRect(
            cssX,
            cssY,
            rect,
            this.rendererWrapper.camera,
            current
        );
        this.rendererWrapper.canvas.style.cursor = inside ? 'move' : 'crosshair';
    }

    clearGeomFilter(snap = this.filterResources.currentFilter): boolean {
        if (!snap || (!snap.rect && !snap.lasso)) return false;
        const next: DeepgraphFilter = { ...snap };
        delete next.rect;
        delete next.lasso;
        this.filterResources.currentFilter = hasAnyFilterClause(next) ? next : null;
        return true;
    }

    private resolvePickedHit(
        picked: {
            winner: GpuPickWinner | null;
            nearNeighbor: { marker: HighlightMarkerSpec; distCssPx: number } | null;
            useNeighborHit: boolean;
        },
        cssX: number,
        cssY: number,
        gen: number,
        runResolver: boolean,
        signal: AbortSignal,
        pickMode: 'hover' | 'full' = 'full'
    ) {
        return picked.useNeighborHit
            ? this.resolveNeighborHit(
                  picked.nearNeighbor!.marker,
                  cssX,
                  cssY,
                  gen,
                  runResolver,
                  signal
              )
            : resolveWinnerHit(
                  this,
                  picked.winner!,
                  cssX,
                  cssY,
                  gen,
                  runResolver,
                  signal,
                  pickMode
              );
    }

    abortControllerSlot(
        key:
            | 'activeLoadController'
            | 'hoverAbortController'
            | 'egoHoverAbortController'
            | 'egoClickAbortController'
            | 'clickAbortController'
    ): void {
        const cur = this[key];
        if (cur) {
            cur.abort();
            this[key] = null;
        }
    }

    resetPinnedSelectionAndEgo(abortClick: boolean): void {
        if (abortClick) this.abortControllerSlot('clickAbortController');
        this.highlightOverlay.selectedMarkers = [];
        this.highlightOverlay.neighborMarkers = [];
        this.abortControllerSlot('egoClickAbortController');
        this.edgeOverlay.clearEgoEdges();
        this.labelOverlay.clearFocusedNeighborhood();
        void this.clearEgoFocusIsolation();
    }

    clearEgoFocusIsolation(): Promise<void> {
        if (!this.hasActiveEgoIsolation) return Promise.resolve();
        return this.applyEgoFocusIsolation(null);
    }

    applyPinnedEgoNeighborhood(
        hit: PointHitEvent,
        edges: ReadonlyArray<EdgeSpec>,
        updatePinnedLayer = true
    ): void {
        if (updatePinnedLayer) this.edgeOverlay.setPinnedEgoEdges(edges);
        this.highlightOverlay.neighborMarkers = this.extractNeighborMarkersFromEdges(hit, edges);
        this.labelOverlay.setFocusedNeighborhood(hit, edges);
        if (this.filterResources.hasUserSlotBitmask && !this.isRowIdFilterInFlight) {
            scheduleFilterProbe(this, ['pinnedEgo'], true);
        }
        if (this.egoFocusMode === 'isolate') {
            void this.applyEgoFocusIsolation(collectEgoFocusRowIds(hit, edges));
        }
    }

    public async load(
        source: TileSource,
        options: LoadDatasetOptions = {}
    ): Promise<DatasetMetadataSummary> {
        if (this.destroyed) {
            throw new Error('Deepgraph instance has been destroyed.');
        }

        const gen = ++this.loadGeneration;
        this.deferredViewOp = null;
        this.prePendingEncoding = null;
        this.abortControllerSlot('activeLoadController');
        const loadController = new AbortController();
        this.activeLoadController = loadController;

        this.clearHoverState(false);
        this.abortPicks();
        this.cancelClickAndEgo();
        const resetSeq = ++this.rowIdFilterSeq;
        this.egoFocusSeq++;
        this.activeRowIdFilterSeq = resetSeq;
        this.isRowIdFilterInFlight = false;
        this.hasActiveEgoIsolation = false;
        this.filterResources.hasUserSlotBitmask = false;
        this.filterResources.egoFocusUnselectedOpacity = null;
        this.edgeOverlay.egoFocusStaticOpacityMul = 1.0;
        const hadPreviousSession = this.session !== null;
        this.edgeOverlay.clearEgoEdges();
        this.edgeOverlay.clearRowIdMasks(resetSeq);
        this.edgeOverlay.invalidateAllLayerPacking();
        this.highlightOverlay.clear();
        if (hadPreviousSession) {
            this.labelOverlay.clearAll();
        } else {
            this.labelOverlay.clearFocusedNeighborhood();
        }
        this.filterResources.clearSlotBitmasks();
        this.computeRasterizer.clearAreaGridData();
        this.computeRasterizer.resetAutoExposure();
        this.probedMarkerRowIdAllowed.clear();
        this.probedLabelRowIdAllowed.clear();
        this.userRowIdFilterHasAnyIds = false;

        if (this.session) {
            this.session.destroy();
            this.session = null;
            this.tileStore.clearAllTiles();
        }
        this.tileStore.clearDictionaries();
        this.renderLoop.resetViewCache();

        const activePreset = options.preset ?? this.defaultPreset;
        let session: DatasetSession;
        try {
            session = await DatasetSession.open(source, {
                preset: activePreset,
                maxTileCache: this.maxTileCache,
                maxTileCacheBytes: this.maxTileCacheBytes,
                keepColumns: options.keepColumns ?? this.defaultKeepColumns,
                getLiveTileGpuBytes: () => this.tileStore.getLiveTileGpuBytes(),
                signal: loadController.signal,
                onDictionariesLoaded: (dicts) => {
                    if (this.destroyed || this.session !== session) return;
                    this.tileStore.setDictionaries(dicts);
                    this.edgeOverlay.invalidateAllLayerPacking();
                    this.filterResources.bumpNonGeoFilterRevision();
                    this.viewState.syncToTileStore(this.tileStore, session, false);
                    this.syncFilterExtraColumns();
                    this.renderLoop.markDirty();
                    this.emitDensityIfChanged();
                    this.emit('load', session.summary);
                },
                onTileUnloaded: (tileId) => {
                    if (this.destroyed || this.session !== session) return;
                    this.tileStore.unloadTile(tileId);
                    this.emitDensityIfChanged();
                    this.renderLoop.markDirty();
                },
                onError: (err) => {
                    if (this.destroyed || this.session !== session) return;
                    this.emit('error', err);
                },
            });
            if (this.destroyed || gen !== this.loadGeneration || loadController.signal.aborted) {
                session.destroy();
                if (this.destroyed) {
                    throw new Error('Deepgraph instance was destroyed during dataset load.');
                }
                throw new DOMException('Dataset load superseded', 'AbortError');
            }
            const probeViewState = new ViewState(this.viewState.currentDetailOffset);
            probeViewState.initFromSession(session, session.preset, options.encoding);
            if (probeViewState.needsTopTileColorQuantiles(session)) {
                try {
                    await session.ensureTopTileColumnQuantiles(
                        probeViewState.snapshot().colorField,
                        loadController.signal,
                        false
                    );
                } catch (qErr) {
                    session.destroy();
                    throw qErr;
                }
            }
        } catch (err) {
            if (this.destroyed) {
                throw new Error('Deepgraph instance was destroyed during dataset load.');
            }
            if (gen !== this.loadGeneration || loadController.signal.aborted) {
                throw new DOMException('Dataset load superseded', 'AbortError');
            }
            this.emitDensityIfChanged();
            throw err;
        } finally {
            if (this.activeLoadController === loadController) {
                this.activeLoadController = null;
            }
        }

        if (this.destroyed || gen !== this.loadGeneration) {
            session.destroy();
            if (this.destroyed) {
                throw new Error('Deepgraph instance was destroyed during dataset load.');
            }
            throw new DOMException('Dataset load superseded', 'AbortError');
        }

        this.session = session;
        session.onTopTileQuantilesUpdated = () => {
            if (this.destroyed || this.session !== session) return;
            if (this.viewState.syncAutoColorDomain()) {
                this.viewState.syncResolvedColorDomainToTileStore(this.tileStore, session);
                this.syncActiveAreaHandover(false);
                this.emitDensityIfChanged();
                this.renderLoop.markDirty();
            }
        };
        session.setAreaDataListener((areaData) => {
            if (this.destroyed || this.session !== session) return;
            this.computeRasterizer.setAreaGridData(areaData);
            this.syncActiveAreaHandover(false);
            this.emitDensityIfChanged();
            this.renderLoop.markDirty();
        });
        const rawHoverFields =
            options.hoverFields !== undefined
                ? options.hoverFields
                : this.configuredHoverFields !== undefined
                  ? this.configuredHoverFields
                  : session.preset?.hoverFields ?? null;
        this.activeHoverFields = normalizeHoverFields(rawHoverFields);
        if (this.enableRowIdIndex || this.egoFocusMode === 'isolate') {
            this.enableRowIdIndex = true;
            session.setRetainRowIds(true);
        }
        this.tileStore.resetTransition();
        this.tileStore.setArchiveMode(session.isLanesArchive, session.summary.schemaFields);
        this.tileStore.setKeepColumns(session.keepColumns);
        this.tileStore.setRootBounds(session.summary.rootBounds);
        this.tileStore.colOrigins = { ...session.colOrigins };
        if (Object.keys(session.summary.categories).length > 0) {
            this.tileStore.setDictionaries(session.summary.categories);
            this.filterResources.bumpNonGeoFilterRevision();
        }

        this.viewState.initFromSession(session, session.preset, options.encoding);
        this.syncCameraBaseZoom();
        if (this.viewState.hasCustomWorldScale) {
            this.fitView();
        }
        this.viewState.syncToTileStore(this.tileStore, session, false);
        this.syncFilterExtraColumns();

        this.emitDensityIfChanged();
        this.emit('load', session.summary);
        return session.summary;
    }

    private extraGpuBytes(): number {
        return (
            this.filterResources.getLiveGpuBytes() +
            this.pickingLayer.getLiveGpuBytes() +
            this.edgeOverlay.getLiveGpuBytes() +
            this.selectionOverlay.getLiveGpuBytes() +
            this.highlightOverlay.getLiveGpuBytes()
        );
    }

    private cancelClickAndEgo(): void {
        this.abortControllerSlot('clickAbortController');
        this.abortControllerSlot('egoClickAbortController');
    }

    getEdgeSlotLayer(slot: EdgeLayerSlotName) {
        return slot === 'static'
            ? this.edgeOverlay.staticLayer
            : slot === 'pinnedEgo'
              ? this.edgeOverlay.pinnedEgoLayer
              : this.edgeOverlay.hoverEgoLayer;
    }

    private async applyEgoFocusIsolation(egoIds: BigUint64Array | null): Promise<void> {
        if (this.destroyed) return;
        const egoSeq = ++this.egoFocusSeq;
        const active = egoIds !== null;
        const fr = this.filterResources;
        this.hasActiveEgoIsolation = active;
        fr.egoFocusUnselectedOpacity = active ? this.focusUnselectedOpacity : null;
        this.edgeOverlay.egoFocusStaticOpacityMul = active ? this.focusUnselectedOpacity : 1.0;

        if (!this.session) {
            if (!active) fr.clearEgoSlotBitmasks();
            this.renderLoop.markDirty();
            return;
        }
        if (active) this.enableRowIdIndex = true;
        else {
            fr.clearEgoSlotBitmasks();
            this.syncActiveAreaHandover(true);
            this.emitDensityIfChanged();
        }

        try {
            const { masks: maskMap, hasEffectiveMask } =
                await this.session.setEgoRowIdFilter(egoIds);
            if (this.destroyed || egoSeq !== this.egoFocusSeq) return;
            if (hasEffectiveMask) {
                fr.enableEgoSlotBitmasks();
                syncSlotBitmasks(this.tileStore, maskMap, (idx, s) => fr.writeEgoSlotMaskSlices(idx, s), (idx) => fr.clearSingleEgoSlotMask(idx));
            } else {
                fr.clearEgoSlotBitmasks();
            }
            this.syncActiveAreaHandover(true);
            this.emitDensityIfChanged();
            this.renderLoop.markDirty();
        } catch {
            // Ignore expected worker teardown race
        }
    }

    clearHoverState(emitNull: boolean): void {
        this.hoverSeq++;
        this.abortControllerSlot('hoverAbortController');
        this.abortControllerSlot('egoHoverAbortController');
        if (this.edgeOverlay.hoverEgoLayer.rawCount > 0) {
            this.edgeOverlay.clearHoverEgoEdges();
            this.renderLoop.markDirty();
        }
        if (this.highlightOverlay.hoverMarker) {
            this.highlightOverlay.hoverMarker = null;
            this.renderLoop.markDirty();
        }
        this.activeHoverWinnerKey = null;
        if (emitNull) {
            if (!this.lastHoverWasNull) {
                this.lastHoverWasNull = true;
                this.emit('hover', null);
            }
        } else {
            this.lastHoverWasNull = true;
        }
    }

    private abortPicks(): void {
        for (const c of this.activePickAbortControllers) {
            c.abort();
        }
        this.activePickAbortControllers.clear();
    }

    isExpectedPickAbort(
        err: unknown,
        expectedGen: number,
        signal?: AbortSignal
    ): boolean {
        if (this.destroyed || expectedGen !== this.loadGeneration || signal?.aborted) return true;
        if (!err || typeof err !== 'object') return false;
        const name = (err as any).name;
        const msg = String((err as any).message ?? '');
        return name === 'AbortError' || /PMTilesClient destroyed|instance.*destroyed/i.test(msg);
    }

    private async resolveNeighborHit(
        neighbor: HighlightMarkerSpec,
        cssX: number,
        cssY: number,
        expectedGen: number,
        runResolver: boolean,
        signal?: AbortSignal
    ): Promise<{ hit: PointHitEvent; marker: Omit<HighlightMarkerSpec, 'kind'> } | null> {
        if (!this.session || this.destroyed || expectedGen !== this.loadGeneration || signal?.aborted) {
            return null;
        }
        return finishResolvedHit(
            this,
            neighbor.rowId,
            neighbor.rowIdBigInt,
            neighbor.attributes,
            neighbor.rawRowIdx,
            neighbor.tileZ,
            neighbor.tileX,
            neighbor.tileY,
            neighbor.xU16,
            neighbor.yU16,
            neighbor.spatialX ?? 0,
            neighbor.spatialY ?? 0,
            cssX,
            cssY,
            expectedGen,
            runResolver,
            signal
        );
    }

    private async pickCanvasTarget(
        cssX: number,
        cssY: number,
        allowDimmedFocusHop = false
    ): Promise<{
        winner: GpuPickWinner | null;
        nearNeighbor: { marker: HighlightMarkerSpec; distCssPx: number } | null;
        useNeighborHit: boolean;
    } | null> {
        if (!this.session || this.destroyed) return null;
        const { current: projCtx, previous: prevProjCtx } = this.buildProjectionContexts(
            this.session
        );
        const winner = await this.pickingLayer.pick(
            cssX,
            cssY,
            this.rendererWrapper.camera,
            this.tileStore,
            4.5,
            projCtx,
            allowDimmedFocusHop
        );
        if (this.destroyed || !this.session) return null;
        const nearNeighbor = this.highlightOverlay.findNearestNeighborMarkerCss(
            cssX,
            cssY,
            this.rendererWrapper.camera,
            this.tileStore,
            projCtx,
            prevProjCtx,
            (m) => this.isHighlightMarkerVisible(m),
            7.0
        );
        const useNeighborHit =
            nearNeighbor !== null && (!winner || nearNeighbor.distCssPx + 0.75 < winner.distCssPx);
        return { winner, nearNeighbor, useNeighborHit };
    }

    tileU16ToSpatial(
        tileZ: number,
        tileX: number,
        tileY: number,
        xU16: number,
        yU16: number
    ): { spatialX: number; spatialY: number } {
        if (!this.session) return { spatialX: 0, spatialY: 0 };
        const scale = Math.pow(2.0, -tileZ);
        const xNorm = (tileX + xU16 / 65535.0) * scale;
        const yNorm = (tileY + yU16 / 65535.0) * scale;
        const db = this.session.summary.dataBounds;
        const rb = this.session.summary.rootBounds;
        const effFlip = this.getDrawnAxesState().effectiveFlipY;
        return {
            spatialX: db
                ? db.min_x + xNorm * (db.max_x - db.min_x)
                : rb.minX + xNorm * (rb.maxX - rb.minX),
            spatialY: db
                ? db.max_y - yNorm * (db.max_y - db.min_y)
                : effFlip
                  ? rb.minY + yNorm * (rb.maxY - rb.minY)
                  : rb.maxY - yNorm * (rb.maxY - rb.minY),
        };
    }

    composeHitEvent(
        rowId: number,
        rowIdBigInt: bigint | undefined,
        cssX: number,
        cssY: number,
        spatialX: number,
        spatialY: number,
        attrs: Record<string, unknown>
    ): PointHitEvent {
        const drawn = this.getDrawnAxesState();
        const resolveAxisHitCoord = (field: string | null, fallbackSpatial: number): number => {
            if (!field) return fallbackSpatial;
            if (field === 'x_u16') return spatialX;
            if (field === 'y_u16') return spatialY;
            const raw = attrs[field];
            if (typeof raw === 'number' && Number.isFinite(raw)) return raw;
            if (typeof raw === 'string') {
                const cats = this.tileStore.categoricalDictionaries[field];
                const idx = cats ? cats.indexOf(raw) : -1;
                if (idx >= 0) return idx;
            }
            return fallbackSpatial;
        };
        const isOpticalSpatial =
            this.tileStore.computeMode === 0 && drawn.isSpatialX && drawn.isSpatialY;
        return {
            rowId,
            ...(rowIdBigInt !== undefined ? { rowIdBigInt } : {}),
            screenX: cssX,
            screenY: cssY,
            dataX: isOpticalSpatial ? spatialX : resolveAxisHitCoord(drawn.xField, spatialX),
            dataY: isOpticalSpatial ? spatialY : resolveAxisHitCoord(drawn.yField, spatialY),
            spatialX,
            spatialY,
            attributes: attrs,
        };
    }

    public async pickAt(cssX: number, cssY: number): Promise<PointHitEvent | null> {
        if (!this.session || this.destroyed) return null;
        const gen = this.loadGeneration;
        const controller = new AbortController();
        this.activePickAbortControllers.add(controller);
        try {
            const picked = await this.pickCanvasTarget(cssX, cssY, false);
            if (!picked || this.destroyed || gen !== this.loadGeneration || controller.signal.aborted) {
                return null;
            }
            if (!picked.winner && !picked.useNeighborHit) return null;
            const resolved = await this.resolvePickedHit(
                picked,
                cssX,
                cssY,
                gen,
                true,
                controller.signal
            );
            return resolved ? resolved.hit : null;
        } catch (err) {
            if (this.isExpectedPickAbort(err, gen, controller.signal)) {
                return null;
            }
            const errorObj = err instanceof Error ? err : new Error(String(err));
            this.emit('error', errorObj);
            return null;
        } finally {
            this.activePickAbortControllers.delete(controller);
        }
    }

    private async handleCanvasClick(cssX: number, cssY: number): Promise<void> {
        if (!this.session || this.destroyed) return;
        this.abortControllerSlot('clickAbortController');
        // Abort any in-flight hover decode/ego-preview so it cannot race after the click!
        this.hoverSeq++;
        this.abortControllerSlot('hoverAbortController');
        this.abortControllerSlot('egoHoverAbortController');
        this.activeHoverWinnerKey = null;
        const hadHoverEdges = this.edgeOverlay.hoverEgoLayer.rawCount > 0;
        this.edgeOverlay.clearHoverEgoEdges();
        if (hadHoverEdges) {
            this.renderLoop.markDirty();
        }

        const gen = this.loadGeneration;
        const controller = new AbortController();
        this.clickAbortController = controller;
        try {
            const picked = await this.pickCanvasTarget(cssX, cssY, this.hasActiveEgoIsolation);
            if (!picked || this.destroyed || gen !== this.loadGeneration || controller.signal.aborted) {
                return;
            }
            const { winner, useNeighborHit } = picked;

            const drawn = this.getDrawnAxesState();
            if (!winner && !useNeighborHit) {
                const noneClause: SelectionGeometryClause = {
                    kind: 'none',
                    xField: drawn.xField,
                    yField: drawn.yField,
                };
                const clearedBrushOrLasso =
                    this.rendererWrapper.interactionMode === 'pan' && this.clearGeomFilter();
                this.resetPinnedSelectionAndEgo(false);
                this.renderLoop.markDirty();
                if (clearedBrushOrLasso) this.emit('brush', noneClause);
                this.emit('click', null);
                this.emit('select', {
                    points: [],
                    clause: noneClause,
                    ...(this.enableRowIdIndex ? { rowIds: [], rowIdsBigInt: [] } : {}),
                });
                return;
            }

            const resolved = await this.resolvePickedHit(
                picked,
                cssX,
                cssY,
                gen,
                true,
                controller.signal
            );
            if (!resolved || this.destroyed || gen !== this.loadGeneration || controller.signal.aborted) {
                return;
            }

            this.highlightOverlay.selectedMarkers = [
                {
                    ...resolved.marker,
                    kind: 'selected',
                },
            ];
            this.highlightOverlay.neighborMarkers = [];
            this.edgeOverlay.clearPinnedEgoEdges();
            this.labelOverlay.setFocusedNeighborhood(resolved.hit, []);
            if (this.filterResources.hasUserSlotBitmask && !this.isRowIdFilterInFlight) {
                const clickedId64 = parseOptionalRowId64(
                    resolved.hit.rowIdBigInt ?? resolved.hit.rowId
                );
                if (clickedId64 !== null) {
                    this.probedMarkerRowIdAllowed.set(clickedId64, true);
                    this.probedLabelRowIdAllowed.set(clickedId64, true);
                }
            }
            this.renderLoop.markDirty();
            triggerEgoEdgeResolution(this, resolved.hit, 'click');
            this.emit('click', resolved.hit);
            this.emit('select', {
                points: [resolved.hit],
                clause: { kind: 'point', xField: drawn.xField, yField: drawn.yField },
                rowIds: [resolved.hit.rowId],
                ...(resolved.hit.rowIdBigInt !== undefined
                    ? { rowIdsBigInt: [resolved.hit.rowIdBigInt] }
                    : {}),
            });
        } catch (err) {
            if (this.isExpectedPickAbort(err, gen, controller.signal)) {
                return;
            }
            const errorObj = err instanceof Error ? err : new Error(String(err));
            this.emit('error', errorObj);
        } finally {
            if (this.clickAbortController === controller) {
                this.clickAbortController = null;
            }
        }
    }

    private handleCanvasHover(cssX: number, cssY: number): void {
        if (!this.session || this.destroyed) return;
        const shouldResolveHoverEdges = Boolean(this.resolveEdges && this.resolveEdgesOnHover);
        const hasNeighborMarkers = this.highlightOverlay.neighborMarkers.length > 0;
        if (this.listeners.hover.size === 0 && !shouldResolveHoverEdges && !hasNeighborMarkers) {
            return;
        }

        const now = performance.now();
        if (now - this.lastHoverDispatchMs < HOVER_THROTTLE_MS || this.pickingLayer.isBusy) {
            return;
        }
        this.lastHoverDispatchMs = now;
        const seq = ++this.hoverSeq;
        const gen = this.loadGeneration;

        void (async () => {
            try {
                const picked = await this.pickCanvasTarget(cssX, cssY, false);
                if (!picked || this.destroyed || gen !== this.loadGeneration || seq !== this.hoverSeq) {
                    return;
                }
                const { winner, nearNeighbor, useNeighborHit } = picked;

                if (!winner && !useNeighborHit) {
                    this.clearHoverState(true);
                    return;
                }

                const winnerKey = useNeighborHit
                    ? `nb:${nearNeighbor!.marker.rowIdBigInt ?? nearNeighbor!.marker.rowId}`
                    : `${winner!.tileKey}:${winner!.rawRowIdx}`;
                if (winnerKey === this.activeHoverWinnerKey) {
                    return;
                }

                this.abortControllerSlot('hoverAbortController');
                this.abortControllerSlot('egoHoverAbortController');
                this.edgeOverlay.clearHoverEgoEdges();

                this.activeHoverWinnerKey = winnerKey;

                if (useNeighborHit) {
                    this.highlightOverlay.hoverMarker = {
                        ...nearNeighbor!.marker,
                        kind: 'hover',
                    };
                } else {
                    this.highlightOverlay.hoverMarker = {
                        kind: 'hover',
                        rowId: -1 - winner!.rawRowIdx,
                        pendingDecode: true,
                        rawRowIdx: winner!.rawRowIdx,
                        tileZ: winner!.z,
                        tileX: winner!.x,
                        tileY: winner!.y,
                        xU16: winner!.xU16,
                        yU16: winner!.yU16,
                        attributes: winner!.gpuAxisAttributes,
                    };
                }
                this.renderLoop.markDirty();

                const controller = new AbortController();
                this.hoverAbortController = controller;

                try {
                    const resolved = await this.resolvePickedHit(
                        picked,
                        cssX,
                        cssY,
                        gen,
                        this.resolveRowAttributesOnHover,
                        controller.signal,
                        'hover'
                    );
                    if (
                        controller.signal.aborted ||
                        this.destroyed ||
                        gen !== this.loadGeneration ||
                        this.activeHoverWinnerKey !== winnerKey
                    ) {
                        return;
                    }
                    if (!resolved) {
                        this.highlightOverlay.hoverMarker = null;
                        this.activeHoverWinnerKey = null;
                        this.renderLoop.markDirty();
                        return;
                    }
                    this.highlightOverlay.hoverMarker = {
                        ...resolved.marker,
                        kind: 'hover',
                    };
                    this.renderLoop.markDirty();
                    if (shouldResolveHoverEdges) {
                        triggerEgoEdgeResolution(this, resolved.hit, 'hover');
                    }
                    this.lastHoverWasNull = false;
                    this.emit('hover', resolved.hit);
                } catch (err) {
                    if (controller.signal.aborted || this.isExpectedPickAbort(err, gen)) {
                        return;
                    }
                    if (this.activeHoverWinnerKey === winnerKey) {
                        this.activeHoverWinnerKey = null;
                        this.highlightOverlay.hoverMarker = null;
                        this.renderLoop.markDirty();
                    }
                    const errorObj = err instanceof Error ? err : new Error(String(err));
                    this.emit('error', errorObj);
                } finally {
                    if (this.hoverAbortController === controller) {
                        this.hoverAbortController = null;
                    }
                }
            } catch {
                // Ignore transient GPU pick errors on teardown
            }
        })();
    }

    public setInteractionMode(mode: InteractionMode): void {
        if (this.destroyed) return;
        this.rendererWrapper.interactionMode = mode;
        this.syncCanvasCursor();
    }

    public getInteractionMode(): InteractionMode {
        return this.rendererWrapper.interactionMode;
    }

    public canApplyFilterOnGpu(filter: DeepgraphFilter | null): boolean {
        if (!filter) return true;
        const targetCfg = this.tileStore.pendingTargetConfig ?? this.tileStore.currentConfig;
        if (
            !planGpuFilterExecution(
                filter,
                this.getGpuFilterCapabilityContext(targetCfg)
            ).supported
        ) {
            return false;
        }
        if (
            !this.tileStore.pendingTargetConfig &&
            this.tileStore.queuedAxes &&
            !planGpuFilterExecution(
                filter,
                this.getGpuFilterCapabilityContext(this.tileStore.queuedAxes)
            ).supported
        ) {
            return false;
        }
        return true;
    }

    public setFilter(filter: DeepgraphFilter | null): void {
        if (this.destroyed) return;
        const fr = this.filterResources;
        const prevFilterCols = collectFilterColumns(fr.currentFilter);
        if (filter === null) {
            fr.baseUnselectedOpacity = 0;
            fr.currentFilter = null;
        } else {
            const cloned = cloneFilter(filter);
            const hasClauses = hasAnyFilterClause(cloned);
            if (
                cloned?.unselectedOpacity !== undefined &&
                Number.isFinite(cloned.unselectedOpacity)
            ) {
                fr.baseUnselectedOpacity = Math.max(
                    0,
                    Math.min(1, cloned.unselectedOpacity)
                );
            } else if (hasClauses) {
                fr.baseUnselectedOpacity = 0;
            }
            fr.currentFilter = hasClauses ? cloned : null;
        }
        const nextFilterCols = collectFilterColumns(fr.currentFilter);
        const newlyRequestedCols = Array.from(nextFilterCols).filter(
            (col) => !prevFilterCols.has(col)
        );
        fr.bumpNonGeoFilterRevision();
        this.syncFilterExtraColumns(newlyRequestedCols);
        this.syncActiveAreaHandover(true);
        this.emitDensityIfChanged();
        this.renderLoop.markDirty();
    }

    public getFilter(): DeepgraphFilter | null {
        return cloneFilter(this.filterResources.currentFilter);
    }

    public async setFilteredRowIds(
        ids: Iterable<number | bigint | string> | Uint32Array | BigUint64Array | null
    ): Promise<void> {
        if (this.destroyed) return;
        const seq = ++this.rowIdFilterSeq;

        if (ids === null || !this.session) {
            const fr = this.filterResources;
            const eo = this.edgeOverlay;
            this.isRowIdFilterInFlight = false;
            this.activeRowIdFilterSeq = seq;
            this.userRowIdFilterHasAnyIds = false;
            this.probedMarkerRowIdAllowed.clear();
            this.probedLabelRowIdAllowed.clear();
            if (ids === null) {
                fr.clearUserSlotBitmasks();
                eo.clearRowIdMasks(seq);
                if (this.session) {
                    this.syncActiveAreaHandover(true);
                    this.emitDensityIfChanged();
                    await this.session.setRowIdFilter(null);
                    if (this.destroyed || seq !== this.rowIdFilterSeq) return;
                    fr.clearUserSlotBitmasks();
                    this.syncActiveAreaHandover(true);
                }
            } else {
                eo.setActiveRowIdFilterSeq(seq);
                fr.enableUserSlotBitmasks();
            }
            this.emitDensityIfChanged();
            this.renderLoop.markDirty();
            return;
        }

        this.isRowIdFilterInFlight = true;
        this.enableRowIdIndex = true;
        this.emitDensityIfChanged();
        const probeReq = buildFilterProbeRequest(this, ['static', 'pinnedEgo', 'hoverEgo'], true);
        const probeArg = probeReq.combinedIds.length > 0 ? probeReq.combinedIds : null;

        try {
            const {
                masks: maskMap,
                catBitsets: catBitsetMap,
                probeMatches,
                inputRowCount,
            } = await this.session.setRowIdFilter(ids, probeArg);
            if (this.destroyed || seq !== this.rowIdFilterSeq) return;

            this.isRowIdFilterInFlight = false;
            this.activeRowIdFilterSeq = seq;
            this.userRowIdFilterHasAnyIds = inputRowCount > 0;
            this.edgeOverlay.setActiveRowIdFilterSeq(seq);
            applyFilterProbeResponse(this, seq, probeReq, probeMatches, true);

            const fr = this.filterResources;
            fr.enableUserSlotBitmasks();
            syncSlotBitmasks(
                this.tileStore,
                maskMap,
                (idx, s, key) => fr.writeUserSlotMaskSlices(idx, s, catBitsetMap.get(key)),
                (idx) => fr.clearSingleUserSlotMask(idx)
            );
            this.syncActiveAreaHandover(true);
            this.emitDensityIfChanged();

            const staleSlots = (['static', 'pinnedEgo', 'hoverEgo'] as const).filter((slot) => {
                const layer = this.getEdgeSlotLayer(slot);
                return layer.rawCount > 0 && layer.rowIdMaskSeq !== seq;
            });
            const post = buildFilterProbeRequest(this, [], true);
            const needMarkers =
                post.markerIds.some((id) => !this.probedMarkerRowIdAllowed.has(id)) ||
                (inputRowCount > 0 &&
                    post.labelIds.some((id) => !this.probedLabelRowIdAllowed.has(id)));
            if (staleSlots.length > 0 || needMarkers) {
                scheduleFilterProbe(this, staleSlots, needMarkers || staleSlots.length > 0);
            }

            this.renderLoop.markDirty();
        } catch (err) {
            if (seq === this.rowIdFilterSeq) {
                this.isRowIdFilterInFlight = false;
                this.emitDensityIfChanged();
            }
            if (!this.destroyed && seq === this.rowIdFilterSeq) {
                throw err;
            }
        }
    }

    public clearSelection(): void {
        if (this.destroyed) return;
        this.abortControllerSlot('egoHoverAbortController');
        if (
            this.activeHoverWinnerKey?.startsWith('nb:') ||
            (this.listeners.hover.size === 0 && !(this.resolveEdges && this.resolveEdgesOnHover))
        ) {
            this.clearHoverState(false);
        }
        this.resetPinnedSelectionAndEgo(true);
        this.clearGeomFilter();
        this.emitDensityIfChanged();
        this.renderLoop.markDirty();
    }

    public async getSelectedRowIds(maxCount?: number): Promise<{
        rowIds: number[];
        rowIdsBigInt: bigint[];
        totalMatched: number;
        truncated: boolean;
    }> {
        if (!this.session || this.destroyed) {
            return { rowIds: [], rowIdsBigInt: [], totalMatched: 0, truncated: false };
        }
        const effCap = maxCount !== undefined ? maxCount : this.maxSelectedRowIds;
        const f = this.filterResources.currentFilter;
        const drawn = this.getDrawnAxesState();
        if (f && (f.rect || f.lasso) && drawn.isSpatialX && drawn.isSpatialY) {
            this.enableRowIdIndex = true;
            return this.session.queryLoadedSpatialSelection(
                {
                    rect: f.rect ?? null,
                    lasso: f.lasso?.points ?? null,
                    effectiveFlipY: drawn.effectiveFlipY,
                },
                effCap
            );
        }
        const pts = this.highlightOverlay.selectedMarkers;
        const totalMatched = pts.length;
        const sliceLen =
            effCap !== undefined && Number.isFinite(effCap) && effCap >= 0
                ? Math.min(pts.length, Math.trunc(effCap))
                : pts.length;
        const sliced = pts.slice(0, sliceLen);
        const rowIds = sliced.map((m) => m.rowId);
        const rowIdsBigInt = sliced.map((m) =>
            m.rowIdBigInt !== undefined ? m.rowIdBigInt : BigInt(Math.trunc(m.rowId))
        );
        return {
            rowIds,
            rowIdsBigInt,
            totalMatched,
            truncated: totalMatched > sliceLen,
        };
    }

    public setEdges(
        edges: ReadonlyArray<EdgeSpec> | ColumnarEdgeBatch,
        style?: EdgeStyleOptions
    ): void {
        if (this.destroyed) return;
        this.edgeOverlay.setStaticEdges(edges, style);
        if (
            this.edgeOverlay.staticLayer.rawCount > 0 &&
            this.filterResources.hasUserSlotBitmask &&
            !this.isRowIdFilterInFlight
        ) {
            scheduleFilterProbe(this, ['static'], false);
        }
        this.renderLoop.markDirty();
    }

    public setEdgeStyle(style: EdgeStyleOptions): void {
        if (this.destroyed) return;
        this.edgeOverlay.setStyle(style);
        this.renderLoop.markDirty();
    }

    public setHoverEdgeStyle(style: EdgeStyleOptions): void {
        if (this.destroyed) return;
        this.edgeOverlay.setHoverStyle(style);
        this.renderLoop.markDirty();
    }

    public setPinnedEdgeStyle(style: EdgeStyleOptions): void {
        if (this.destroyed) return;
        this.edgeOverlay.setPinnedStyle(style);
        this.renderLoop.markDirty();
    }

    public setLabels(
        labels: ReadonlyArray<LabelSpec> | null,
        style?: LabelStyleOptions
    ): void {
        if (this.destroyed) return;
        this.labelOverlay.setLabels(labels, style);
        scheduleLabelProbe(this);
        this.renderLoop.markDirty();
    }

    public setLabelStyle(style: LabelStyleOptions): void {
        if (this.destroyed) return;
        this.labelOverlay.setStyle(style);
        scheduleLabelProbe(this);
        this.renderLoop.markDirty();
    }

    public setHoverFields(fields: HoverFieldsOption): void {
        if (this.destroyed) return;
        const normalized = normalizeHoverFields(fields);
        this.configuredHoverFields = normalized;
        this.activeHoverFields = normalized;
        this.activeHoverWinnerKey = null;
    }

    public getHoverFields(): ReadonlyArray<string> | 'all' | null {
        return Array.isArray(this.activeHoverFields)
            ? [...this.activeHoverFields]
            : this.activeHoverFields;
    }

    private buildHitFromSelectedMarker(m: HighlightMarkerSpec): PointHitEvent {
        const sp =
            m.spatialX !== undefined && m.spatialY !== undefined
                ? { spatialX: m.spatialX, spatialY: m.spatialY }
                : this.tileU16ToSpatial(m.tileZ, m.tileX, m.tileY, m.xU16, m.yU16);
        return this.composeHitEvent(
            m.rowId,
            m.rowIdBigInt,
            0,
            0,
            sp.spatialX,
            sp.spatialY,
            m.attributes
        );
    }

    public setEgoFocusMode(
        mode: EgoFocusMode,
        options?: { focusUnselectedOpacity?: number }
    ): void {
        if (this.destroyed) return;
        const prevMode = this.egoFocusMode;
        const nextMode: EgoFocusMode = mode === 'isolate' ? 'isolate' : 'arcs';
        if (
            options?.focusUnselectedOpacity !== undefined &&
            Number.isFinite(options.focusUnselectedOpacity)
        ) {
            this.focusUnselectedOpacity = Math.max(
                0.0,
                Math.min(1.0, options.focusUnselectedOpacity)
            );
            if (this.hasActiveEgoIsolation) {
                this.filterResources.egoFocusUnselectedOpacity = this.focusUnselectedOpacity;
                this.edgeOverlay.egoFocusStaticOpacityMul = this.focusUnselectedOpacity;
            }
        }
        this.egoFocusMode = nextMode;
        this.highlightOverlay.showNeighborRings = nextMode !== 'isolate';
        if (nextMode === 'isolate') {
            this.enableRowIdIndex = true;
            this.session?.setRetainRowIds(true);
        } else {
            void this.clearEgoFocusIsolation();
        }
        const sel = this.highlightOverlay.selectedMarkers[0];
        if (sel) {
            const needIsolate =
                nextMode === 'isolate' && (!this.hasActiveEgoIsolation || prevMode !== 'isolate');
            const leaveIsolate = nextMode !== 'isolate' && prevMode === 'isolate';
            if (needIsolate || leaveIsolate) {
                const hitLike = this.buildHitFromSelectedMarker(sel);
                if (this.resolveEdges) {
                    triggerEgoEdgeResolution(this, hitLike, 'click');
                } else if (needIsolate) {
                    const existingPinned = this.edgeOverlay.pinnedEgoLayer.specs;
                    const egoSpecs =
                        existingPinned.length > 0
                            ? existingPinned
                            : this.edgeOverlay.extractStaticIncidentEdges(hitLike);
                    this.applyPinnedEgoNeighborhood(hitLike, egoSpecs, existingPinned.length === 0);
                } else {
                    this.abortControllerSlot('egoClickAbortController');
                    this.edgeOverlay.clearPinnedEgoEdges();
                    this.highlightOverlay.neighborMarkers = [];
                    this.labelOverlay.setFocusedNeighborhood(
                        hitLike,
                        this.edgeOverlay.extractStaticIncidentEdges(hitLike)
                    );
                    scheduleLabelProbe(this);
                }
            }
        }
        this.renderLoop.markDirty();
    }

    private syncActiveAreaHandover(clearOnMismatch: boolean): void {
        const session = this.session;
        if (!session) return;
        const activeArea = this.computeRasterizer.getActiveAreaData();
        const cfg = this.tileStore.currentConfig;
        const cf = cfg.color.field;
        const dictLen = cf ? (this.tileStore.categoricalDictionaries[cf]?.length ?? 0) : 0;
        const isCat = dictLen > 0;
        const hasRowFilter =
            hasNonGeoFilterClauses(this.filterResources.currentFilter) ||
            this.filterResources.hasSlotBitmask;
        const relZoom =
            this.rendererWrapper.camera.zoom /
            Math.max(1e-30, this.rendererWrapper.baseZoom);
        const zp = this.tileStore.evaluateLinearFluxZoomParams(relZoom);
        const cOrig = this.tileStore.colOrigins[cf] ?? 0;
        const cStat = cf ? session.summary.stats[cf] : undefined;
        const colorStatBounds: [number, number] | null =
            cStat &&
            cStat.type !== 'categorical' &&
            Number.isFinite(cStat.min) &&
            Number.isFinite(cStat.max)
                ? [cStat.min, cStat.max]
                : null;
        const areaPlan = evaluateAreaDensityPlan({
            hasDataset: true,
            xField: cfg.x.field,
            yField: cfg.y.field,
            colorField: cf,
            colorScale: cfg.color.range,
            colorDomain: [cfg.color.domain[0] + cOrig, cfg.color.domain[1] + cOrig],
            colorStatBounds,
            mode2EncBounds: [
                this.tileStore.mode2EncMin + cOrig,
                this.tileStore.mode2EncMin + this.tileStore.mode2EncSpan + cOrig,
            ],
            sizeField: cfg.size.field ?? '',
            isCategorical: isCat,
            categoryCount: dictLen,
            computeMode: this.tileStore.computeMode,
            isOpticalPipeline: this.tileStore.isOpticalPipeline,
            hasFluxModelConfig: Boolean(this.tileStore.opticalTone?.fluxModel),
            fluxParams: zp,
            isTransitioning: this.tileStore.isTransitioning,
            hasQueuedAxes: Boolean(this.tileStore.queuedAxes),
            hasPendingLanesState: this.tileStore.hasPendingLanesState,
            hasRowFilter,
            catalog: buildSessionAreaCatalogProbe(session),
        });
        if (clearOnMismatch && !activeArea) {
            if (!areaPlan.areaKind) {
                session.clearMode2AreaActiveResult();
            }
            return;
        }
        const matched = matchActiveAreaData(areaPlan, activeArea, true);
        if (clearOnMismatch && !matched) {
            session.clearMode2AreaActiveResult();
            this.computeRasterizer.clearAreaGridData();
            this.tileStore.applyAreaHandoverVisibility(null, false);
        } else if (!clearOnMismatch) {
            if (activeArea && !matched) {
                this.computeRasterizer.clearAreaGridData();
            }
            this.tileStore.applyAreaHandoverVisibility(matched, Boolean(areaPlan.areaKind));
        }
    }

    private emitDensityIfChanged(): void {
        if (this.destroyed) return;
        const next = this.getDensityInfo();
        if (next.kind === this.lastDensityKind && next.reason === this.lastDensityReason) {
            return;
        }
        this.lastDensityKind = next.kind;
        this.lastDensityReason = next.reason;
        this.emit('density', next);
    }

    public getDensityInfo(): DensityInfo {
        const session = this.session;
        if (!session) {
            return buildDensityInfo(
                evaluateAreaDensityPlan({
                    hasDataset: false,
                    xField: '',
                    yField: '',
                    colorField: '',
                    sizeField: '',
                    isCategorical: false,
                    computeMode: 1,
                    isOpticalPipeline: false,
                    fluxParams: null,
                    isTransitioning: false,
                    hasQueuedAxes: false,
                    hasPendingLanesState: false,
                    hasRowFilter: false,
                }),
                0,
                null
            );
        }
        const eff = this.tileStore.getEffectiveDensityTargetState();
        const cf = eff.config.color.field;
        const isCat = Boolean(
            cf &&
                (this.tileStore.categoricalDictionaries[cf]?.length ||
                    session.summary.categories[cf]?.length)
        );
        const hasRowFilter =
            hasNonGeoFilterClauses(this.filterResources.currentFilter) ||
            this.filterResources.hasSlotBitmask;
        const totalRows = session.summary.totalRows ?? null;
        const cam = this.rendererWrapper.camera;
        const relZoom = cam.zoom / Math.max(1e-30, this.rendererWrapper.baseZoom);
        const currentZoom = Math.log2(Math.max(0.1, relZoom));
        const currentZ = Math.max(
            0,
            Math.min(
                session.archiveMaxZoom,
                Math.floor(currentZoom) + this.viewState.currentDetailOffset
            )
        );
        const targetSpatialX = eff.config.x.field === 'x_u16' || eff.config.x.field === 'y_u16';
        const targetSpatialY = eff.config.y.field === 'y_u16' || eff.config.y.field === 'x_u16';
        const targetMaxZ =
            !targetSpatialX && !targetSpatialY
                ? Math.min(currentZ, 2, session.archiveMaxZoom)
                : currentZ;
        const isTargetOrtho = isOrthoSpatialFieldPair(eff.config.x.field, eff.config.y.field);
        const allowOffscreenReadySlots =
            session.isViewportDepthComplete &&
            targetMaxZ >= session.archiveMaxZoom &&
            (isTargetOrtho || session.archiveMaxZoom <= 2);
        const allArchiveRowsDrawn = this.tileStore.areAllArchiveRowsDrawn(totalRows, {
            hasPendingRowIdFilter: this.isRowIdFilterInFlight,
            allowOffscreenReadySlots,
            maxTileZoom: targetMaxZ,
        });
        const cOrig = this.tileStore.colOrigins[cf] ?? 0;
        const cStat = cf ? session.summary.stats[cf] : undefined;
        const colorStatBounds: [number, number] | null =
            cStat &&
            cStat.type !== 'categorical' &&
            Number.isFinite(cStat.min) &&
            Number.isFinite(cStat.max)
                ? [cStat.min, cStat.max]
                : null;
        const plan = evaluateAreaDensityPlan({
            hasDataset: true,
            xField: eff.config.x.field,
            yField: eff.config.y.field,
            drawnXField: eff.drawnConfig.x.field,
            drawnYField: eff.drawnConfig.y.field,
            colorField: cf,
            colorScale: eff.config.color.range,
            colorDomain: [
                eff.config.color.domain[0] + cOrig,
                eff.config.color.domain[1] + cOrig,
            ],
            colorStatBounds,
            mode2EncBounds: [
                eff.mode2EncMin + cOrig,
                eff.mode2EncMin + eff.mode2EncSpan + cOrig,
            ],
            sizeField: eff.config.size.field ?? '',
            isCategorical: isCat,
            categoryCount: cf ? (this.tileStore.categoricalDictionaries[cf]?.length ?? 0) : 0,
            computeMode: eff.computeMode,
            isOpticalPipeline: eff.isOpticalPipeline,
            hasFluxModelConfig: eff.hasFluxModelConfig,
            fluxParams: eff.fluxParams,
            isTransitioning: this.tileStore.isTransitioning,
            hasQueuedAxes: Boolean(this.tileStore.queuedAxes),
            hasPendingLanesState: false,
            hasRowFilter,
            allArchiveRowsDrawn,
            catalog: buildSessionAreaCatalogProbe(session),
        });
        const expectedPairKey = session.resolveExpectedAreaPairKey({
            areaKind: plan.areaKind,
            sizeField: plan.effectiveSizeField,
            reqPow10: eff.fluxParams?.pow10 ?? 0,
            colorField: plan.neutralSingleColor && plan.areaKind === 'mode0_split' ? '' : cf,
            colorScale: eff.config.color.range,
            isCategoricalColor:
                plan.neutralSingleColor && plan.areaKind === 'mode0_split' ? false : isCat,
            sampleGain: eff.fluxParams?.sampleGain ?? false,
        });
        return buildDensityInfo(plan, this.tileStore.getActivePointsCount(), totalRows, {
            activeArea: this.computeRasterizer.getActiveAreaData(),
            hasGpuAreaBuffer: this.computeRasterizer.hasAreaCellsBuffer(),
            isAreaBoundsStale: session.isAreaResolvedBoundsStale,
            hasPendingLanesState: this.tileStore.hasPendingLanesState,
            hasPendingAreaWork:
                expectedPairKey !== '' &&
                (expectedPairKey !== session.activeAreaPairKey || session.hasPendingAreaWork),
            hasExhaustedAreaFailure:
                session.hasExhaustedAreaFailureForExpectedPair(expectedPairKey),
        });
    }

    private commitViewStateChange(
        prevSpatialX: boolean,
        prevSpatialY: boolean,
        prevFlip: boolean,
        forceCache = false,
        prevEncodingSnap?: DeepgraphEncoding | null,
        resetExhaustedCols: ReadonlyArray<string> = []
    ): void {
        if (!this.session) return;
        const hadPending = this.tileStore.hasPendingLanesState;
        this.viewState.syncToTileStore(this.tileStore, this.session, true, resetExhaustedCols);
        if (this.viewState.needsTopTileColorQuantiles(this.session)) {
            void this.session.ensureTopTileColumnQuantiles(
                this.viewState.snapshot().colorField,
                undefined,
                true
            );
        }
        if (!hadPending && this.tileStore.hasPendingLanesState && prevEncodingSnap) {
            this.prePendingEncoding = prevEncodingSnap;
        } else if (!this.tileStore.hasPendingLanesState) {
            this.prePendingEncoding = null;
        }
        if (!storeHoldsPendingAxisChange(this.tileStore)) {
            this.deferredViewOp = null;
        }
        this.syncActiveAreaHandover(true);
        this.syncCameraBaseZoom();
        if (
            forceCache ||
            this.viewState.isSpatialX !== prevSpatialX ||
            this.viewState.isSpatialY !== prevSpatialY ||
            this.viewState.effectiveFlipY !== prevFlip
        ) {
            this.session.cacheChanged = true;
        }
        this.syncFilterExtraColumns();
        this.emitDensityIfChanged();
        this.renderLoop.markDirty();
    }

    public setEncoding(encoding: DeepgraphEncoding): void {
        if (!this.session || this.destroyed) return;
        const prevEncodingSnap = !this.tileStore.hasPendingLanesState
            ? this.viewState.toEncoding()
            : null;
        const { isSpatialX, isSpatialY, effectiveFlipY } = this.viewState;
        const explicitCols = collectExplicitEncodingFields(encoding);
        this.viewState.applyEncoding(
            encoding,
            this.session.summary.stats,
            this.tileStore.categoricalDictionaries
        );
        this.commitViewStateChange(
            isSpatialX,
            isSpatialY,
            effectiveFlipY,
            false,
            prevEncodingSnap,
            explicitCols
        );
    }

    public getEncoding(): DeepgraphEncoding {
        return this.viewState.toEncoding();
    }

    public setViewOptions(patch: ViewOptionsPatch): void {
        if (this.destroyed) return;
        const prevEncodingSnap =
            this.session && !this.tileStore.hasPendingLanesState
                ? this.viewState.toEncoding()
                : null;
        const { isSpatialX, isSpatialY, effectiveFlipY } = this.viewState;
        const explicitCols = [
            patch.xField,
            patch.yField,
            patch.colorField,
            patch.sizeField,
        ].filter((f): f is string => typeof f === 'string' && f.length > 0);
        this.viewState.patch(patch);
        if (!this.session) return;
        if (patch.detailOffset !== undefined && Object.keys(patch).length === 1) {
            this.session.cacheChanged = true;
            this.emitDensityIfChanged();
            this.renderLoop.markDirty();
            return;
        }
        this.commitViewStateChange(
            isSpatialX,
            isSpatialY,
            effectiveFlipY,
            patch.detailOffset !== undefined,
            prevEncodingSnap,
            explicitCols
        );
    }

    public getViewState(): ViewStateSnapshot {
        return this.viewState.snapshot();
    }

    public getMetadata(): DatasetMetadataSummary | null {
        return this.session?.summary ?? null;
    }

    public getCategories(field: string): string[] | undefined {
        return this.tileStore.categoricalDictionaries?.[field];
    }

    public getCategoryCounts(field: string): Promise<CategoryCountsSummary | null> {
        if (!this.session || this.destroyed) return Promise.resolve(null);
        return this.session.getCategoryCounts(
            field,
            this.tileStore.categoricalDictionaries?.[field]
        );
    }

    public getCategoryColorHex(index: number): number {
        return this.tileStore.getCategoryColorHex(index);
    }

    /** @internal */
    public getRowAttributeResolver(): RowAttributeResolver | undefined {
        return this.resolveRowAttributes;
    }

    /** Converts world camera `(x, y)` to active **data coordinates**. */
    public getViewport(): ViewportState {
        const cam = this.rendererWrapper.camera;
        if (!this.session) {
            return { x: cam.position.x, y: cam.position.y, zoom: cam.zoom };
        }
        const m = this.viewState.resolveAxisMapping(this.session);
        return {
            x: remapSpan(cam.position.x, m.xRange, m.dataXSpan),
            y: remapSpan(cam.position.y, m.yRange, m.dataYSpan),
            zoom: cam.zoom,
        };
    }

    private computeFitZoom(): number {
        if (!this.session) return DEFAULT_FIT_ZOOM;
        let xRange: [number, number];
        let yRange: [number, number];
        if (this.tileStore.hasPendingLanesState) {
            const c = this.tileStore.currentConfig;
            const rb = this.session.summary.rootBounds;
            const spX = c.x.field === 'x_u16' || c.x.field === 'y_u16';
            const spY = c.y.field === 'y_u16' || c.y.field === 'x_u16';
            const customX =
                !spX &&
                (c.x.transform === 'literal' ||
                    c.x.range[0] !== rb.minX ||
                    c.x.range[1] !== rb.maxX);
            const customY =
                !spY &&
                (c.y.transform === 'literal' ||
                    Math.min(c.y.range[0], c.y.range[1]) !== rb.minY ||
                    Math.max(c.y.range[0], c.y.range[1]) !== rb.maxY);
            if (!customX && !customY) return DEFAULT_FIT_ZOOM;
            xRange = c.x.range;
            yRange = c.y.range;
        } else {
            if (!this.viewState.hasCustomWorldScale) return DEFAULT_FIT_ZOOM;
            const m = this.viewState.resolveAxisMapping(this.session);
            xRange = m.xRange;
            yRange = m.yRange;
        }
        const cam = this.rendererWrapper.camera;
        const frustumW = Math.max(1e-6, cam.right - cam.left);
        const frustumH = Math.max(1e-6, cam.top - cam.bottom);
        const spanX = Math.abs(xRange[1] - xRange[0]);
        const spanY = Math.abs(yRange[1] - yRange[0]);
        const effSpanX = spanX > 1e-9 ? spanX : spanY > 1e-9 ? spanY : frustumH;
        const effSpanY = spanY > 1e-9 ? spanY : spanX > 1e-9 ? spanX : frustumH;
        const fitZoom = Math.min(frustumW / effSpanX, frustumH / effSpanY) * 0.85;
        return Number.isFinite(fitZoom) && fitZoom > 0 ? fitZoom : DEFAULT_FIT_ZOOM;
    }

    private syncCameraBaseZoom(): number {
        const fitZoom = this.computeFitZoom();
        this.rendererWrapper.setBaseZoom(fitZoom / DEFAULT_FIT_ZOOM);
        return fitZoom;
    }

    /** Pans/zooms the viewport from **data coordinates** `(x, y)` and magnification `zoom`. */
    public setViewport(viewport: Partial<ViewportState>): void {
        if (this.session && storeHoldsPendingAxisChange(this.tileStore)) {
            const snap = { ...viewport };
            this.deferredViewOp = () => this.setViewport(snap);
            return;
        }
        this.deferredViewOp = null;
        const cam = this.rendererWrapper.camera;
        this.syncCameraBaseZoom();

        const m = this.session ? this.viewState.resolveAxisMapping(this.session) : null;
        if (viewport.x !== undefined && Number.isFinite(viewport.x)) {
            cam.position.x = m ? remapSpan(viewport.x, m.dataXSpan, m.xRange) : viewport.x;
        }
        if (viewport.y !== undefined && Number.isFinite(viewport.y)) {
            cam.position.y = m ? remapSpan(viewport.y, m.dataYSpan, m.yRange) : viewport.y;
        }

        if (viewport.zoom !== undefined && Number.isFinite(viewport.zoom) && viewport.zoom > 0) {
            cam.zoom = this.rendererWrapper.clampZoom(viewport.zoom);
        }
        cam.updateProjectionMatrix();
        cam.updateMatrixWorld();
        if (this.session) {
            this.session.cacheChanged = true;
        }
    }

    /** Resets the camera to frame the center of the active dataset bounds. */
    public fitView(): void {
        if (this.session && storeHoldsPendingAxisChange(this.tileStore)) {
            this.deferredViewOp = () => this.fitView();
            return;
        }
        this.deferredViewOp = null;
        const cam = this.rendererWrapper.camera;
        const fitZoom = this.syncCameraBaseZoom();
        let centerX = 0.0;
        let centerY = 0.0;
        if (this.session) {
            const m = this.viewState.resolveAxisMapping(this.session);
            centerX = 0.5 * (m.xRange[0] + m.xRange[1]);
            centerY = 0.5 * (m.yRange[0] + m.yRange[1]);
        }
        cam.position.set(centerX, centerY, cam.position.z);
        cam.zoom = fitZoom;
        cam.updateProjectionMatrix();
        cam.updateMatrixWorld();
        if (this.session) {
            this.session.cacheChanged = true;
        }
    }

    public on<K extends keyof DeepgraphEventMap>(
        event: K,
        handler: (payload: DeepgraphEventMap[K]) => void
    ): () => void {
        this.listeners[event].add(handler);
        return () => this.off(event, handler);
    }

    public off<K extends keyof DeepgraphEventMap>(
        event: K,
        handler: (payload: DeepgraphEventMap[K]) => void
    ): void {
        this.listeners[event].delete(handler);
        const shouldResolveHoverEdges = Boolean(this.resolveEdges && this.resolveEdgesOnHover);
        if (event === 'hover' && this.listeners.hover.size === 0 && !shouldResolveHoverEdges) {
            this.clearHoverState(false);
        }
    }

    emit<K extends keyof DeepgraphEventMap>(
        event: K,
        payload: DeepgraphEventMap[K]
    ): void {
        for (const fn of this.listeners[event]) {
            try {
                fn(payload);
            } catch (err) {
                console.error(`[Deepgraph] Error in '${event}' handler:`, err);
            }
        }
    }

    /** @internal */
    public [INTERNAL_DIAGNOSTICS](): InternalDiagnosticsHandle {
        return {
            camera: this.rendererWrapper.camera,
            tileStore: this.tileStore,
            pickingLayer: this.pickingLayer,
            highlightOverlay: this.highlightOverlay,
            selectionOverlay: this.selectionOverlay,
            edgeOverlay: this.edgeOverlay,
            labelOverlay: this.labelOverlay,
            filterResources: this.filterResources,
            getTileManager: () => this.session?.tileClient ?? null,
            getLibraryGpuBytes: () =>
                this.tileStore.getLiveTileGpuBytes() +
                this.computeRasterizer.getLiveGpuBytes() +
                this.extraGpuBytes(),
            getCpuMemoryStats: () => {
                const base = this.session?.getCpuMemoryStats();
                if (!base) return null;
                const edgeOverlayCpuBytes = this.edgeOverlay.getRetainedCpuBytes();
                const tileStoreCpuBytes = this.tileStore.getRetainedCpuBytes();
                const filterCpuBytes = this.filterResources.getRetainedCpuBytes();
                return {
                    ...base,
                    edgeOverlayCpuBytes,
                    tileStoreCpuBytes,
                    filterCpuBytes,
                    totalRetainedCpuBytes:
                        base.totalRetainedCpuBytes +
                        edgeOverlayCpuBytes +
                        tileStoreCpuBytes +
                        filterCpuBytes,
                };
            },
        };
    }

    private extractNeighborMarkersFromEdges(
        hubHit: PointHitEvent,
        edges: ReadonlyArray<EdgeSpec>
    ): HighlightMarkerSpec[] {
        const hubId64 = parseOptionalRowId64(hubHit.rowIdBigInt ?? hubHit.rowId);
        const seenIds = new Set<bigint>();
        if (hubId64 !== null) seenIds.add(hubId64);
        const out: HighlightMarkerSpec[] = [];

        const tryPushEndpoint = (
            rawId: number | bigint | string | undefined,
            pt: { x: number; y: number } | undefined,
            attrs: Record<string, unknown> | undefined
        ) => {
            if (out.length >= MAX_NEIGHBOR_HIT_MARKERS || rawId === undefined || !pt) return;
            if (!Number.isFinite(pt.x) || !Number.isFinite(pt.y)) return;
            const exactBig = parseExactRowIdBigInt(rawId);
            if (exactBig === null) return;
            const id64 = BigInt.asUintN(64, exactBig);
            if (seenIds.has(id64)) return;
            seenIds.add(id64);

            const numId = Number(exactBig);
            const needsBigInt = !Number.isSafeInteger(numId);
            out.push({
                kind: 'neighbor',
                rowId: numId,
                ...(needsBigInt ? { rowIdBigInt: exactBig } : {}),
                rawRowIdx: -1,
                tileZ: 0,
                tileX: 0,
                tileY: 0,
                xU16: 0,
                yU16: 0,
                spatialX: pt.x,
                spatialY: pt.y,
                attributes: attrs ? { ...attrs } : {},
            });
        };

        for (let i = 0; i < edges.length && out.length < MAX_NEIGHBOR_HIT_MARKERS; i++) {
            const e = edges[i];
            tryPushEndpoint(e.targetRowId, e.target, e.targetAttributes);
            tryPushEndpoint(e.sourceRowId, e.source, e.sourceAttributes);
        }
        return out;
    }

    public destroy(): void {
        if (this.destroyed) return;
        this.destroyed = true;
        this.loadGeneration++;
        this.rowIdFilterSeq++;
        this.isRowIdFilterInFlight = false;
        this.deferredViewOp = null;
        this.abortControllerSlot('activeLoadController');
        this.cancelClickAndEgo();
        this.clearHoverState(false);
        this.abortPicks();
        this.renderLoop.stop();
        if (this.device && this.boundUncapturedError) {
            this.device.removeEventListener('uncapturederror', this.boundUncapturedError);
            this.boundUncapturedError = null;
        }
        if (this.session) {
            this.session.destroy();
            this.session = null;
        }
        this.tileStore.dispose();
        this.computeRasterizer.dispose();
        this.pickingLayer.dispose();
        this.filterResources.dispose();
        this.edgeOverlay.dispose();
        this.selectionOverlay.dispose();
        this.highlightOverlay.dispose();
        this.labelOverlay.dispose();
        this.probedMarkerRowIdAllowed.clear();
        this.probedLabelRowIdAllowed.clear();
        this.userRowIdFilterHasAnyIds = false;
        for (const set of Object.values(this.listeners)) {
            set.clear();
        }
        this.rendererWrapper.dispose();
        this.device = null;
    }
}

/** Public namespace facade (`Deepgraph.create`, `Deepgraph.isSupported`). */
export const Deepgraph: DeepgraphStatic = {
    create: ViewerLayer.create,
    isSupported: ViewerLayer.isSupported,
};

function syncSlotBitmasks(
    ts: TileGpuStore,
    maskMap: Map<string, ArrayBuffer[]>,
    onHit: (slotIdx: number, slices: ArrayBuffer[], key: string) => void,
    onMiss: (slotIdx: number) => void
): void {
    for (let slotIdx = 0; slotIdx < ts.maxSlots; slotIdx++) {
        const slotObj = ts.slots[slotIdx];
        if (!slotObj) continue;
        const slices = maskMap.get(slotObj.key);
        if (slices) onHit(slotIdx, slices, slotObj.key);
        else onMiss(slotIdx);
    }
}

function handleSelectionDragStart(
    v: ViewerLayer,
    mode: 'brush' | 'lasso',
    cssX: number,
    cssY: number
): boolean {
    if (!v.session || v.destroyed) return false;
    v.abortControllerSlot('clickAbortController');
    v.clearHoverState(true);
    const fr = v.filterResources;
    const rw = v.rendererWrapper;
    const so = v.selectionOverlay;
    v.dragPreFilterSnapshot = cloneFilter(fr.currentFilter);
    v.dragTranslateBaseRect = null;
    v.dragTranslateAnchorData = null;
    v.dragLassoCssPath = [];
    so.liveLassoCssPoints = null;

    const { current: projCtx } = v.buildProjectionContexts(v.session);
    const { width: cssW, height: cssH } = rw.getContainerSize();

    if (mode === 'brush') {
        const existingRect = fr.currentFilter?.rect;
        if (existingRect && so.isCssInsideRect(cssX, cssY, existingRect, rw.camera, projCtx)) {
            v.dragSubMode = 'translate-rect';
            v.dragTranslateBaseRect = { ...existingRect };
            v.dragTranslateAnchorData = unprojectCssToData64(
                cssX,
                cssY,
                cssW,
                cssH,
                rw.camera,
                projCtx
            );
            rw.canvas.style.cursor = 'move';
            return true;
        }
        v.dragSubMode = 'draw-rect';
        return true;
    }

    v.dragSubMode = 'draw-lasso';
    v.dragLassoCssPath = [[cssX, cssY]];
    return true;
}

function handleSelectionDragMove(
    v: ViewerLayer,
    _mode: 'brush' | 'lasso',
    startCssX: number,
    startCssY: number,
    cssX: number,
    cssY: number
): void {
    if (!v.session || v.destroyed || !v.dragSubMode) return;
    const travel = Math.hypot(cssX - startCssX, cssY - startCssY);
    const { current: projCtx } = v.buildProjectionContexts(v.session);
    const rw = v.rendererWrapper;
    const fr = v.filterResources;
    const so = v.selectionOverlay;
    const rl = v.renderLoop;
    const { width: cssW, height: cssH } = rw.getContainerSize();
    const cam = rw.camera;

    if (v.dragSubMode === 'translate-rect') {
        if (!v.dragTranslateBaseRect || !v.dragTranslateAnchorData) return;
        const cur = unprojectCssToData64(cssX, cssY, cssW, cssH, cam, projCtx);
        const dx = cur.dataX - v.dragTranslateAnchorData.dataX;
        const dy = cur.dataY - v.dragTranslateAnchorData.dataY;
        const base = v.dragTranslateBaseRect;
        fr.currentFilter = {
            ...(fr.currentFilter ?? {}),
            rect: {
                minX: base.minX + dx,
                maxX: base.maxX + dx,
                minY: base.minY + dy,
                maxY: base.maxY + dy,
            },
            lasso: null,
        };
        rl.markDirty();
    } else if (v.dragSubMode === 'draw-rect') {
        if (travel < 3.0) return;
        const p0 = unprojectCssToData64(startCssX, startCssY, cssW, cssH, cam, projCtx);
        const p1 = unprojectCssToData64(cssX, cssY, cssW, cssH, cam, projCtx);
        fr.currentFilter = {
            ...(v.dragPreFilterSnapshot ?? {}),
            rect: {
                minX: Math.min(p0.dataX, p1.dataX),
                maxX: Math.max(p0.dataX, p1.dataX),
                minY: Math.min(p0.dataY, p1.dataY),
                maxY: Math.max(p0.dataY, p1.dataY),
            },
            lasso: null,
        };
        rl.markDirty();
    } else if (v.dragSubMode === 'draw-lasso') {
        const lastPt = v.dragLassoCssPath[v.dragLassoCssPath.length - 1];
        if (!lastPt || Math.hypot(cssX - lastPt[0], cssY - lastPt[1]) >= 2.5) {
            v.dragLassoCssPath.push([cssX, cssY]);
        }
        if (v.dragLassoCssPath.length < 3) {
            so.liveLassoCssPoints = [...v.dragLassoCssPath];
            rl.markDirty();
            return;
        }
        const hadLiveLasso = so.liveLassoCssPoints !== null;
        so.liveLassoCssPoints = null;
        const simpCss = simplifyRdpPolygon(v.dragLassoCssPath, MAX_LASSO_GPU_VERTICES);
        if (simpCss.length >= 3) {
            const dataPts = simpCss.map(([px, py]) => {
                const d = unprojectCssToData64(px, py, cssW, cssH, cam, projCtx);
                return [d.dataX, d.dataY] as const;
            });
            fr.currentFilter = {
                ...(v.dragPreFilterSnapshot ?? {}),
                lasso: { points: dataPts },
                rect: null,
            };
            rl.markDirty();
        } else if (hadLiveLasso) {
            rl.markDirty();
        }
    }

    const now = performance.now();
    if (now - v.lastBrushEmitMs >= BRUSH_EMIT_THROTTLE_MS) {
        v.lastBrushEmitMs = now;
        v.emit('brush', buildCurrentGeometryClause(v));
    }
}

function handleSelectionDragEnd(
    v: ViewerLayer,
    _mode: 'brush' | 'lasso',
    _startCssX: number,
    _startCssY: number,
    cssX: number,
    cssY: number,
    totalTravelCssPx: number,
    committed: boolean
): boolean {
    const subMode = v.dragSubMode;
    const preSnap = v.dragPreFilterSnapshot;
    const so = v.selectionOverlay;
    const rl = v.renderLoop;
    const fr = v.filterResources;
    const hadLiveLasso = so.liveLassoCssPoints !== null;
    v.dragSubMode = null;
    v.dragPreFilterSnapshot = null;
    v.dragTranslateBaseRect = null;
    v.dragTranslateAnchorData = null;
    v.dragLassoCssPath = [];
    so.liveLassoCssPoints = null;
    v.updateHoverCursorForBrush(cssX, cssY);

    if (!v.session || v.destroyed || !subMode) {
        if (hadLiveLasso) rl.markDirty();
        return false;
    }

    if (!committed) {
        fr.currentFilter = preSnap;
        rl.markDirty();
        return true;
    }

    if (totalTravelCssPx < 4.0) {
        if (v.clearGeomFilter(preSnap)) {
            rl.markDirty();
            const drawn = v.getDrawnAxesState();
            const noneClause: SelectionGeometryClause = {
                kind: 'none',
                xField: drawn.xField,
                yField: drawn.yField,
            };
            v.emit('brush', noneClause);
            v.emit('select', {
                points: [],
                clause: noneClause,
                ...(v.enableRowIdIndex ? { rowIds: [], rowIdsBigInt: [] } : {}),
            });
            return true;
        }
        if (hadLiveLasso) rl.markDirty();
        return false;
    }

    const clause = buildCurrentGeometryClause(v);
    if (clause.kind === 'none') {
        fr.currentFilter = preSnap;
        rl.markDirty();
        return true;
    }

    v.resetPinnedSelectionAndEgo(true);
    rl.markDirty();
    v.emit('brush', clause);

    const drawn = v.getDrawnAxesState();
    if (
        v.enableRowIdIndex &&
        v.maxSelectedRowIds !== 0 &&
        drawn.isSpatialX &&
        drawn.isSpatialY
    ) {
        const gen = v.loadGeneration;
        const sess = v.session;
        void sess
            .queryLoadedSpatialSelection(
                {
                    rect: clause.rect ?? null,
                    lasso: clause.lasso?.points ?? null,
                    effectiveFlipY: drawn.effectiveFlipY,
                },
                v.maxSelectedRowIds
            )
            .then((res: any) => {
                if (v.destroyed || gen !== v.loadGeneration) return;
                v.emit('select', {
                    points: [],
                    clause,
                    rowIds: res.rowIds,
                    rowIdsBigInt: res.rowIdsBigInt,
                    totalMatched: res.totalMatched,
                    rowIdsTruncated: res.truncated,
                });
            })
            .catch(() => {
                if (!v.destroyed && gen === v.loadGeneration) {
                    v.emit('select', { points: [], clause });
                }
            });
    } else {
        v.emit('select', {
            points: [],
            clause,
            ...(v.maxSelectedRowIds === 0 ? { rowIdsTruncated: true } : {}),
        });
    }
    return true;
}

function buildFilterProbeRequest(
    v: ViewerLayer,
    slots: ReadonlyArray<EdgeLayerSlotName>,
    includeMarkers: boolean
) {
    const markerIds: bigint[] = [];
    let labelIds: bigint[] = [];
    if (includeMarkers) {
        const seen = new Set<bigint>();
        const ho = v.highlightOverlay;
        for (const m of [...ho.selectedMarkers, ho.hoverMarker, ...ho.neighborMarkers]) {
            if (!m || m.pendingDecode) continue;
            const id64 = parseOptionalRowId64(m.rowIdBigInt ?? m.rowId);
            if (id64 !== null && !seen.has(id64)) {
                seen.add(id64);
                markerIds.push(id64);
            }
        }
        labelIds = [...v.labelOverlay.collectProbedRowIds()];
    }

    const slotPlans: {
        slot: EdgeLayerSlotName;
        dataGen: number;
        epPresence: Uint8Array;
        probeIds: BigUint64Array;
        count: number;
    }[] = [];
    let totalIds = markerIds.length + labelIds.length;
    for (const slot of slots) {
        const plan = v.edgeOverlay.collectLayerProbeRowIds(slot);
        if (plan) {
            const count = plan.probeIds.length;
            slotPlans.push({ ...plan, slot, count });
            totalIds += count;
        }
    }

    const combinedIds = new BigUint64Array(totalIds);
    let offset = 0;
    for (const id of markerIds) combinedIds[offset++] = id;
    for (const id of labelIds) combinedIds[offset++] = id;
    for (const sp of slotPlans) {
        combinedIds.set(sp.probeIds, offset);
        offset += sp.count;
    }
    return { markerIds, labelIds, slotPlans, combinedIds };
}

function applyFilterProbeResponse(
    v: ViewerLayer,
    filterSeq: number,
    req: {
        markerIds: bigint[];
        labelIds: bigint[];
        slotPlans: {
            slot: EdgeLayerSlotName;
            dataGen: number;
            epPresence: Uint8Array;
            count: number;
        }[];
    },
    probeMatches: Uint8Array | null,
    replaceMarkerMap: boolean
): void {
    if (replaceMarkerMap) {
        v.probedMarkerRowIdAllowed.clear();
        v.probedLabelRowIdAllowed.clear();
    }
    if (!probeMatches) return;

    let cursor = 0;
    for (let i = 0; i < req.markerIds.length; i++) {
        v.probedMarkerRowIdAllowed.set(req.markerIds[i], probeMatches[cursor++] !== 0);
    }
    for (let i = 0; i < req.labelIds.length; i++) {
        v.probedLabelRowIdAllowed.set(req.labelIds[i], probeMatches[cursor++] !== 0);
    }
    for (const sp of req.slotPlans) {
        cursor = v.edgeOverlay.applyLayerProbedMask(
            sp.slot,
            sp.dataGen,
            filterSeq,
            sp.epPresence,
            probeMatches,
            cursor
        );
    }
    v.filterResources.bumpNonGeoFilterRevision();
}

function scheduleLabelProbe(v: ViewerLayer): void {
    if (
        v.destroyed ||
        !v.session ||
        !v.filterResources.hasUserSlotBitmask ||
        v.isRowIdFilterInFlight ||
        !v.userRowIdFilterHasAnyIds
    ) {
        return;
    }
    for (const lid of v.labelOverlay.collectProbedRowIds()) {
        if (!v.probedLabelRowIdAllowed.has(lid)) {
            scheduleFilterProbe(v, [], true);
            return;
        }
    }
}

function scheduleFilterProbe(
    v: ViewerLayer,
    slots: ReadonlyArray<EdgeLayerSlotName>,
    includeMarkers: boolean
): void {
    if (
        v.destroyed ||
        !v.session ||
        !v.filterResources.hasUserSlotBitmask ||
        v.isRowIdFilterInFlight
    ) {
        return;
    }
    const capturedSeq = v.rowIdFilterSeq;
    if (capturedSeq !== v.activeRowIdFilterSeq) return;

    const req = buildFilterProbeRequest(v, slots, includeMarkers);
    if (req.combinedIds.length === 0) {
        for (const slot of slots) {
            const layer = v.getEdgeSlotLayer(slot);
            v.edgeOverlay.applyLayerProbedMask(
                slot,
                layer.dataGen,
                capturedSeq,
                new Uint8Array(layer.rawCount),
                new Uint8Array(0),
                0
            );
        }
        v.filterResources.bumpNonGeoFilterRevision();
        v.renderLoop.markDirty();
        return;
    }

    void v.session
        .probeRowIdsInFilter(req.combinedIds)
        .then((matches: Uint8Array | null) => {
            if (
                v.destroyed ||
                capturedSeq !== v.rowIdFilterSeq ||
                capturedSeq !== v.activeRowIdFilterSeq ||
                !matches
            ) {
                return;
            }
            applyFilterProbeResponse(v, capturedSeq, req, matches, false);
            v.renderLoop.markDirty();
        })
        .catch(() => {});
}

function collectEgoFocusRowIds(
    hubHit: PointHitEvent,
    edges: ReadonlyArray<EdgeSpec>
): BigUint64Array {
    const seen = new Set<bigint>();
    const hubId64 = parseOptionalRowId64(hubHit.rowIdBigInt ?? hubHit.rowId);
    if (hubId64 !== null) seen.add(hubId64);
    for (let i = 0; i < edges.length; i++) {
        const e = edges[i];
        const sId = parseOptionalRowId64(e.sourceRowId);
        const tId = parseOptionalRowId64(e.targetRowId);
        if (sId !== null) seen.add(sId);
        if (tId !== null) seen.add(tId);
    }
    const out = new BigUint64Array(seen.size);
    let idx = 0;
    for (const id of seen) out[idx++] = id;
    return out;
}

function triggerEgoEdgeResolution(v: ViewerLayer, hit: PointHitEvent, trigger: 'hover' | 'click'): void {
    if (v.destroyed) return;
    if (!v.resolveEdges) {
        if (trigger === 'click') {
            const staticIncident = v.edgeOverlay.extractStaticIncidentEdges(hit);
            if (v.egoFocusMode === 'isolate') {
                v.applyPinnedEgoNeighborhood(hit, staticIncident);
            } else {
                v.labelOverlay.setFocusedNeighborhood(hit, staticIncident);
                scheduleLabelProbe(v);
            }
            v.renderLoop.markDirty();
        }
        return;
    }

    const isClick = trigger === 'click';
    if (!isClick && !v.resolveEdgesOnHover) return;
    const prevCtrl = isClick ? v.egoClickAbortController : v.egoHoverAbortController;
    prevCtrl?.abort();
    const controller = new AbortController();
    if (isClick) v.egoClickAbortController = controller;
    else v.egoHoverAbortController = controller;
    const gen = v.loadGeneration;
    void Promise.resolve()
        .then(() => v.resolveEdges!(hit, trigger, controller.signal))
        .then((edges: EdgeSpec[]) => {
            if (v.destroyed || gen !== v.loadGeneration || controller.signal.aborted) return;
            const list = Array.isArray(edges) ? edges : [];
            if (isClick) {
                v.applyPinnedEgoNeighborhood(hit, list);
            } else {
                v.edgeOverlay.setHoverEgoEdges(list);
                if (v.filterResources.hasUserSlotBitmask && !v.isRowIdFilterInFlight) {
                    scheduleFilterProbe(v, ['hoverEgo'], false);
                }
            }
            v.renderLoop.markDirty();
        })
        .catch((err) => {
            if (controller.signal.aborted || v.isExpectedPickAbort(err, gen)) return;
            if (isClick) {
                if (v.hasActiveEgoIsolation) void v.clearEgoFocusIsolation();
                v.renderLoop.markDirty();
            }
            v.emit('error', err instanceof Error ? err : new Error(String(err)));
        })
        .finally(() => {
            if (isClick && v.egoClickAbortController === controller) {
                v.egoClickAbortController = null;
            } else if (!isClick && v.egoHoverAbortController === controller) {
                v.egoHoverAbortController = null;
            }
        });
}

async function finishResolvedHit(
    v: ViewerLayer,
    rowId: number,
    rowIdBigInt: bigint | undefined,
    baseAttrs: Record<string, unknown>,
    rawRowIdx: number,
    tileZ: number,
    tileX: number,
    tileY: number,
    xU16: number,
    yU16: number,
    spatialX: number,
    spatialY: number,
    cssX: number,
    cssY: number,
    expectedGen: number,
    runResolver: boolean,
    signal?: AbortSignal
): Promise<{ hit: PointHitEvent; marker: Omit<HighlightMarkerSpec, 'kind'> } | null> {
    const finalAttrs = await enrichHitAttributes(
        v,
        rowId,
        baseAttrs,
        rowIdBigInt,
        expectedGen,
        runResolver,
        signal
    );
    if (!finalAttrs) return null;
    return {
        hit: v.composeHitEvent(rowId, rowIdBigInt, cssX, cssY, spatialX, spatialY, finalAttrs),
        marker: {
            rowId,
            ...(rowIdBigInt !== undefined ? { rowIdBigInt } : {}),
            rawRowIdx,
            tileZ,
            tileX,
            tileY,
            xU16,
            yU16,
            spatialX,
            spatialY,
            attributes: finalAttrs,
        },
    };
}

async function resolveWinnerHit(
    v: ViewerLayer,
    winner: GpuPickWinner,
    cssX: number,
    cssY: number,
    expectedGen: number,
    runResolver: boolean,
    signal?: AbortSignal,
    pickMode: 'hover' | 'full' = 'full'
): Promise<{ hit: PointHitEvent; marker: Omit<HighlightMarkerSpec, 'kind'> } | null> {
    const session = v.session;
    if (!session || v.destroyed || expectedGen !== v.loadGeneration || signal?.aborted) {
        return null;
    }
    const decoded = await session.decodeTileRow(
        winner.z,
        winner.x,
        winner.y,
        winner.rawRowIdx,
        v.tileStore.categoricalDictionaries,
        signal,
        pickMode === 'hover'
            ? {
                  mode: 'hover',
                  columns: collectHoverDecodeColumns(v),
                  fallbackXY: { xU16: winner.xU16, yU16: winner.yU16 },
              }
            : { mode: 'full' }
    );
    if (!decoded || v.destroyed || expectedGen !== v.loadGeneration || signal?.aborted) {
        return null;
    }
    const { spatialX, spatialY } = v.tileU16ToSpatial(
        winner.z,
        winner.x,
        winner.y,
        decoded.xU16,
        decoded.yU16
    );
    return finishResolvedHit(
        v,
        decoded.rowId,
        decoded.rowIdBigInt,
        decoded.attributes,
        winner.rawRowIdx,
        winner.z,
        winner.x,
        winner.y,
        decoded.xU16,
        decoded.yU16,
        spatialX,
        spatialY,
        cssX,
        cssY,
        expectedGen,
        runResolver,
        signal
    );
}

function buildCurrentGeometryClause(v: ViewerLayer): SelectionGeometryClause {
    const drawn = v.getDrawnAxesState();
    const f = v.filterResources.currentFilter;
    if (f?.lasso && f.lasso.points.length >= 3) {
        return {
            kind: 'lasso',
            xField: drawn.xField,
            yField: drawn.yField,
            lasso: { points: f.lasso.points.map((p) => [p[0], p[1]] as const) },
        };
    }
    if (f?.rect) {
        return {
            kind: 'rect',
            xField: drawn.xField,
            yField: drawn.yField,
            rect: { ...f.rect },
        };
    }
    return { kind: 'none', xField: drawn.xField, yField: drawn.yField };
}

function collectHoverDecodeColumns(v: ViewerLayer): string[] | 'all' {
    if (v.activeHoverFields === 'all') return 'all';
    const cols = new Set<string>(v.tileStore.getActiveColumns());
    cols.delete('xy_u16');
    const validSet =
        v.session && v.session.summary.schemaFields.length > 0
            ? new Set(v.session.summary.schemaFields)
            : null;
    const add = (f: string | null | undefined) => {
        if (!f || f === 'x_u16' || f === 'y_u16' || f === 'xy_u16') return;
        if (validSet && !validSet.has(f)) return;
        cols.add(f);
    };
    const filt = v.filterResources.currentFilter;
    if (filt?.ranges) for (const k of Object.keys(filt.ranges)) add(k);
    if (filt?.categories) for (const k of Object.keys(filt.categories)) add(k);
    add(v.labelOverlay.currentLabelField);
    if (Array.isArray(v.activeHoverFields)) {
        for (const f of v.activeHoverFields) add(f);
    }
    return Array.from(cols);
}

async function enrichHitAttributes(
    v: ViewerLayer,
    rowId: number,
    baseAttrs: Record<string, unknown>,
    rowIdBigInt: bigint | undefined,
    expectedGen: number,
    runResolver: boolean,
    signal?: AbortSignal
): Promise<Record<string, unknown> | null> {
    let finalAttrs: Record<string, unknown> = { ...baseAttrs };
    if (runResolver && v.resolveRowAttributes) {
        const enriched = await v.resolveRowAttributes(rowId, { ...baseAttrs }, rowIdBigInt, signal);
        if (v.destroyed || expectedGen !== v.loadGeneration || signal?.aborted) return null;
        if (enriched && typeof enriched === 'object') {
            const nextAttrs: Record<string, unknown> = { ...enriched };
            for (const [k, val] of Object.entries(baseAttrs)) {
                if (!(k in nextAttrs)) nextAttrs[k] = val;
            }
            finalAttrs = nextAttrs;
        }
    }
    return finalAttrs;
}
