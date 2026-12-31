import {
    buildSessionAreaCatalogProbe,
    evaluateAreaDensityPlan,
    matchActiveAreaData,
} from '../core/areaDensityPlan.ts';
import type { ComputeRasterizer } from '../core/ComputeRasterizer.ts';
import type { EdgeOverlay } from '../core/EdgeOverlay.ts';
import { hasNonGeoFilterClauses, type AxisProjectionContext } from '../core/FilterGpuResources.ts';
import type { HighlightMarkerSpec, HighlightOverlay } from '../core/HighlightOverlay.ts';
import type { LabelFilterContext, LabelOverlay } from '../core/LabelOverlay.ts';
import type { Renderer } from '../core/Renderer.ts';
import type { SelectionOverlay } from '../core/SelectionOverlay.ts';
import type { TileGpuStore } from '../core/TileGpuStore.ts';
import type { BoundingBox, TileData } from '../PMTilesClient.ts';
import type { DatasetSession } from './DatasetSession.ts';
import type { DeepgraphFilter, TelemetrySnapshot } from './types.ts';
import type { ViewState } from './ViewState.ts';

/** Tiles fade in for 0.3 s; keep drawing until a frame past that has been drawn. */
const TILE_FADE_SETTLE_SEC = 0.4;
/** Frames the GPU may have queued. More only adds delay to clicks and hover. */
const MAX_FRAMES_IN_FLIGHT = 2;
/** Without an animation frame for this long, assume the window is hidden and use the timer. */
const RAF_STALLED_MS = 250;

/**
 * Draws a frame only when something visible changed: camera, canvas size, tiles, view options,
 * overlays (`markDirty()`), or a running animation. Any code that changes the picture
 * outside those paths must call `markDirty()`.
 */
export class RenderLoop {
    private rendererWrapper: Renderer;
    private tileStore: TileGpuStore;
    private computeRasterizer: ComputeRasterizer;
    private edgeOverlay: EdgeOverlay;
    private selectionOverlay: SelectionOverlay;
    private highlightOverlay: HighlightOverlay;
    private labelOverlay?: LabelOverlay;
    private getHasActiveEgoIsolation?: () => boolean;
    private getHasActiveSlotBitmask?: () => boolean;
    private getLabelFilterContext?: () => LabelFilterContext;
    private getActiveFilter: () => DeepgraphFilter | null;
    private isMarkerVisible: (marker: HighlightMarkerSpec) => boolean;
    private getProjectionContexts: (session: DatasetSession) => {
        current: AxisProjectionContext;
        previous: AxisProjectionContext | null;
    };
    private getExtraGpuBytes: () => number;
    private getExtraCpuBytes?: () => number;
    private viewState: ViewState;
    private getSession: () => DatasetSession | null;
    private onTelemetry: (snapshot: TelemetrySnapshot) => void;
    private onDensitySync?: () => void;
    private onError: (err: Error) => void;

    private activeVisibleTiles: TileData[] = [];
    private hasPendingUpdates = false;
    private overlayDirty = false;
    private lastCamHash = '';
    private currentZDisplay = 0;
    private lastViewKey = '';
    private lastDrawTime = 0;
    private lastRafTime = performance.now();
    private drewLastTick = false;
    private framesInFlight = 0;
    private occlusionTimer: ReturnType<typeof setInterval> | null = null;
    private hasDrawnCam = false;
    private lastDrawnX = 0;
    private lastDrawnY = 0;
    private lastDrawnZoom = 1;
    private areaJumpHoldFrames = 0;
    private perfAccum = {
        frames: 0,
        getVisibleTiles: 0,
        updateTiles: 0,
        updateCam: 0,
        render: 0,
        totalFrame: 0,
        activeMs: 0,
        lastReport: performance.now(),
    };
    /** Last measured timings, repeated in telemetry while nothing is being drawn. */
    private lastTimings = { fps: 0, cullMs: 0, uploadMs: 0, renderMs: 0, totalFrameMs: 0 };

    constructor(params: {
        rendererWrapper: Renderer;
        tileStore: TileGpuStore;
        computeRasterizer: ComputeRasterizer;
        edgeOverlay: EdgeOverlay;
        selectionOverlay: SelectionOverlay;
        highlightOverlay: HighlightOverlay;
        labelOverlay?: LabelOverlay;
        getHasActiveEgoIsolation?: () => boolean;
        getHasActiveSlotBitmask?: () => boolean;
        getLabelFilterContext?: () => LabelFilterContext;
        getActiveFilter: () => DeepgraphFilter | null;
        isMarkerVisible: (marker: HighlightMarkerSpec) => boolean;
        getProjectionContexts: (session: DatasetSession) => {
            current: AxisProjectionContext;
            previous: AxisProjectionContext | null;
        };
        getExtraGpuBytes: () => number;
        getExtraCpuBytes?: () => number;
        viewState: ViewState;
        getSession: () => DatasetSession | null;
        onTelemetry: (snapshot: TelemetrySnapshot) => void;
        onDensitySync?: () => void;
        onError: (err: Error) => void;
    }) {
        this.rendererWrapper = params.rendererWrapper;
        this.tileStore = params.tileStore;
        this.computeRasterizer = params.computeRasterizer;
        this.edgeOverlay = params.edgeOverlay;
        this.selectionOverlay = params.selectionOverlay;
        this.highlightOverlay = params.highlightOverlay;
        this.labelOverlay = params.labelOverlay;
        this.getHasActiveEgoIsolation = params.getHasActiveEgoIsolation;
        this.getHasActiveSlotBitmask = params.getHasActiveSlotBitmask;
        this.getLabelFilterContext = params.getLabelFilterContext;
        this.getActiveFilter = params.getActiveFilter;
        this.isMarkerVisible = params.isMarkerVisible;
        this.getProjectionContexts = params.getProjectionContexts;
        this.getExtraGpuBytes = params.getExtraGpuBytes;
        this.getExtraCpuBytes = params.getExtraCpuBytes;
        this.viewState = params.viewState;
        this.getSession = params.getSession;
        this.onTelemetry = params.onTelemetry;
        this.onDensitySync = params.onDensitySync;
        this.onError = params.onError;
    }

    public markDirty(): void {
        this.overlayDirty = true;
    }

    private syncMode2AreaState(
        session: DatasetSession,
        cam: { position: { x: number; y: number }; left: number; right: number; bottom: number; top: number; zoom: number },
        currentZ: number,
        currentZoom: number,
        activeFilter: DeepgraphFilter | null
    ): boolean {
        const store = this.tileStore;
        const cfg = store.currentConfig;
        const xf = cfg?.x?.field ?? '';
        const yf = cfg?.y?.field ?? '';
        const cf = cfg?.color?.field ?? '';
        const rawSf = cfg?.size?.field ?? '';
        const dictLen = cf ? (store.categoricalDictionaries?.[cf]?.length ?? 0) : 0;
        const isCategorical = dictLen > 0;
        const hasRowFilter =
            hasNonGeoFilterClauses(activeFilter) ||
            (this.getHasActiveSlotBitmask?.() ?? false);
        const relZoom = cam.zoom / Math.max(1e-30, this.rendererWrapper.baseZoom);
        const fluxParams = store.evaluateLinearFluxZoomParams
            ? store.evaluateLinearFluxZoomParams(relZoom)
            : null;
        const cOrigin = store.colOrigins?.[cf] ?? 0;
        const cStat = cf ? session.summary?.stats?.[cf] : undefined;
        const colorStatBounds: [number, number] | null =
            cStat &&
            cStat.type !== 'categorical' &&
            Number.isFinite(cStat.min) &&
            Number.isFinite(cStat.max)
                ? [cStat.min, cStat.max]
                : null;
        const colorDomain: [number, number] | undefined = cfg?.color?.domain
            ? [cfg.color.domain[0] + cOrigin, cfg.color.domain[1] + cOrigin]
            : undefined;
        const mode2EncBounds: [number, number] = [
            (store.mode2EncMin ?? 0) + cOrigin,
            (store.mode2EncMin ?? 0) + (store.mode2EncSpan ?? 1) + cOrigin,
        ];
        const areaPlan = evaluateAreaDensityPlan({
            hasDataset: true,
            xField: xf,
            yField: yf,
            colorField: cf,
            colorScale: cfg?.color?.range,
            colorDomain,
            colorStatBounds,
            mode2EncBounds,
            sizeField: rawSf,
            isCategorical,
            categoryCount: dictLen,
            computeMode: store.computeMode,
            isOpticalPipeline: store.isOpticalPipeline,
            hasFluxModelConfig: Boolean(store.opticalTone?.fluxModel),
            fluxParams,
            isTransitioning: store.isTransitioning,
            hasQueuedAxes: Boolean(store.queuedAxes),
            hasPendingLanesState: store.hasPendingLanesState,
            hasRowFilter,
            catalog: buildSessionAreaCatalogProbe(session),
        });

        if (!areaPlan.areaKind) {
            session.clearMode2AreaActiveResult?.();
            this.computeRasterizer.clearAreaGridData?.();
            store.applyAreaHandoverVisibility?.(null, false);
            this.onDensitySync?.();
            return false;
        }
        const sf = areaPlan.effectiveSizeField;

        const camLeft = cam.position.x + cam.left / cam.zoom;
        const camRight = cam.position.x + cam.right / cam.zoom;
        const camBottom = cam.position.y + cam.bottom / cam.zoom;
        const camTop = cam.position.y + cam.top / cam.zoom;
        const invAxis = (
            w0: number,
            w1: number,
            ax: { domain: [number, number]; range: [number, number] }
        ): [number, number] => {
            const rSpan = ax.range[1] - ax.range[0];
            if (Math.abs(rSpan) < 1e-12) return [0, 1];
            const dSpan = ax.domain[1] - ax.domain[0];
            const a0 = ax.domain[0] + ((w0 - ax.range[0]) / rSpan) * dSpan;
            const a1 = ax.domain[0] + ((w1 - ax.range[0]) / rSpan) * dSpan;
            return [Math.min(a0, a1), Math.max(a0, a1)];
        };
        const [xN0, xN1] = invAxis(camLeft, camRight, cfg.x);
        const [yN0, yN1] = invAxis(camBottom, camTop, cfg.y);
        const swapped = xf === 'y_u16';
        const normBounds = swapped
            ? { minU: yN0, maxU: yN1, minV: xN0, maxV: xN1 }
            : { minU: xN0, maxU: xN1, minV: yN0, maxV: yN1 };

        const readyInViewKeys = store.getReadyInViewTileKeys();
        const targetAreaZ = Math.max(currentZ + 1, Math.max(0, Math.floor(currentZoom)) + 1);
        const expKind = areaPlan.areaKind;

        const sharedSpec = {
            colorField: cf,
            targetAreaZ,
            normBounds,
            renderedPointKeys: readyInViewKeys,
        };
        session.syncMode2AreaGrids?.(
            expKind === 'mode0_split' && fluxParams
                ? {
                      ...fluxParams,
                      ...sharedSpec,
                      colorField: areaPlan.neutralSingleColor ? '' : cf,
                      areaKind: 'mode0_split',
                      sizeField: sf,
                      reqPow10: fluxParams.pow10,
                      isCategoricalColor: areaPlan.neutralSingleColor ? false : isCategorical,
                      colorMin: cfg.color.domain[0] + cOrigin,
                      colorMax: cfg.color.domain[1] + cOrigin,
                      invertColorScale: Boolean(store.invertColorScale),
                      colorScale: Array.isArray(cfg.color.range)
                          ? [...cfg.color.range]
                          : cfg.color.range,
                  }
                : {
                      ...sharedSpec,
                      areaKind: 'mode2',
                      colOrigin: cOrigin,
                  }
        );
        const activeArea = this.computeRasterizer.getActiveAreaData?.() ?? null;
        const matchedArea = matchActiveAreaData(areaPlan, activeArea, true);
        if (activeArea && !matchedArea) {
            this.computeRasterizer.clearAreaGridData?.();
        }
        store.applyAreaHandoverVisibility?.(matchedArea, true);
        this.onDensitySync?.();
        const hasOverlap = Boolean(
            matchedArea?.regions.some(
                (r) =>
                    r.normX1 > normBounds.minU &&
                    r.normX0 < normBounds.maxU &&
                    r.normY1 > normBounds.minV &&
                    r.normY0 < normBounds.maxV
            )
        );
        return !hasOverlap;
    }

    public resetViewCache(): void {
        this.lastCamHash = '';
        this.lastViewKey = '';
        this.activeVisibleTiles = [];
        this.hasPendingUpdates = false;
        this.overlayDirty = true;
        this.currentZDisplay = 0;
        this.hasDrawnCam = false;
        this.areaJumpHoldFrames = 0;
    }

    /** Everything about the camera and canvas that affects the picture. */
    private buildViewKey(): string {
        const { camera: cam, canvas, baseZoom } = this.rendererWrapper;
        const dpr = globalThis.devicePixelRatio || 1;
        return `${cam.position.x},${cam.position.y},${cam.zoom},${cam.left},${cam.right},${baseZoom},${canvas.width},${canvas.height},${dpr}`;
    }

    private needsFrame(session: DatasetSession): boolean {
        const store = this.tileStore;
        if (
            this.overlayDirty ||
            this.hasPendingUpdates ||
            session.cacheChanged ||
            store.isTransitioning ||
            Boolean(store.queuedAxes) ||
            (store.hasPendingLanesState && !session.hasPendingColumnAppends) ||
            store.isDiscScaleSettled === false ||
            this.edgeOverlay.isPulseAnimated ||
            this.lastViewKey !== this.buildViewKey()
        ) {
            return true;
        }
        const lastDrawSec = this.lastDrawTime * 0.001;
        for (let i = 0; i < store.maxSlots; i++) {
            const slot = store.slots[i];
            if (slot && slot.visible && lastDrawSec - slot.spawnTime < TILE_FADE_SETTLE_SEC) {
                return true;
            }
        }
        return false;
    }

    private trackSubmittedFrame(): void {
        const queue = this.rendererWrapper.device?.queue;
        if (!queue) return;
        this.framesInFlight++;
        const done = () => {
            this.framesInFlight--;
        };
        queue.onSubmittedWorkDone().then(done, done);
    }

    private reportTelemetry(session: DatasetSession, now: number): void {
        if (now - this.perfAccum.lastReport < 250) return;
        const p = this.perfAccum;
        if (p.frames > 0) {
            this.lastTimings = {
                fps: p.activeMs > 0 ? (p.frames * 1000) / p.activeMs : this.lastTimings.fps,
                cullMs: p.getVisibleTiles / p.frames,
                uploadMs: p.updateTiles / p.frames,
                renderMs: p.render / p.frames,
                totalFrameMs: p.totalFrame / p.frames,
            };
        }
        this.perfAccum = {
            frames: 0,
            getVisibleTiles: 0,
            updateTiles: 0,
            updateCam: 0,
            render: 0,
            totalFrame: 0,
            activeMs: 0,
            lastReport: now,
        };

        let loadedPoints = 0;
        for (const t of this.activeVisibleTiles) loadedPoints += t.numRows;
        const activePoints = this.tileStore.getActivePointsCount();
        const tileBytes = this.tileStore.getLiveTileGpuBytes();
        const ownTotalBytes =
            tileBytes +
            this.computeRasterizer.getLiveGpuBytes() +
            this.getExtraGpuBytes();
        const cpuStats = session.getCpuMemoryStats();
        const edgeGpuBytes = this.edgeOverlay.getLiveGpuBytes();
        const edgeCpuBytes = this.edgeOverlay.getRetainedCpuBytes();
        const estimatedVramMB = tileBytes / (1024 * 1024);
        const totalGpuMB = ownTotalBytes / (1024 * 1024);
        const edgeGpuMB = edgeGpuBytes / (1024 * 1024);
        const tileSampleCpuBytes = this.tileStore.getRetainedCpuBytes?.() ?? 0;
        const extraCpuBytes = this.getExtraCpuBytes?.() ?? 0;
        const cpuPoolMB =
            (cpuStats.totalRetainedCpuBytes + edgeCpuBytes + tileSampleCpuBytes + extraCpuBytes) /
            (1024 * 1024);

        let netLatencyMs = 0;
        let workerLatencyMs = 0;
        let coldBootMs = 0;
        let sloP95Ms = 0;
        let sloBudgetMs = 50;
        let isSloViolated = false;

        const ft = session.getFetchTelemetry();
        if (ft && ft.net.length > 0) {
            const sumNet = ft.net.reduce((a, b) => a + b, 0);
            const sumWorker = ft.worker.reduce((a, b) => a + b, 0);
            netLatencyMs = sumNet / ft.net.length;
            workerLatencyMs = sumWorker / Math.max(1, ft.worker.length);
            coldBootMs = ft.coldBootMs;
            sloP95Ms = ft.p95;
            sloBudgetMs = ft.sloBudgetMs;
            isSloViolated = ft.isSloViolated;
        }

        this.onTelemetry({
            ...this.lastTimings,
            cameraZoom: this.rendererWrapper.camera.zoom,
            currentZ: this.currentZDisplay ?? 0,
            pyramidSummary: session.summary.pyramidSummary,
            activeTiles: this.activeVisibleTiles.length,
            estimatedVramMB,
            totalGpuMB,
            cpuPoolMB,
            activePoints,
            loadedPoints,
            activeStaticEdges: this.edgeOverlay.activeStaticEdges,
            activeEgoEdges: this.edgeOverlay.activeEgoEdges,
            edgeGpuMB,
            edgesTruncated: this.edgeOverlay.edgesTruncated,
            netLatencyMs,
            workerLatencyMs,
            coldBootMs,
            sloP95Ms,
            sloBudgetMs,
            isSloViolated,
        });
    }

    public start(): void {
        this.stop();
        this.lastRafTime = performance.now();
        this.perfAccum.lastReport = this.lastRafTime;

        const tickFrame = () => {
            try {
                const session = this.getSession();
                if (!session) return;

                const t0 = performance.now();
                if (this.framesInFlight >= MAX_FRAMES_IN_FLIGHT) return;
                if (!this.needsFrame(session)) {
                    this.drewLastTick = false;
                    this.reportTelemetry(session, t0);
                    return;
                }
                // Idle gaps are excluded from active FPS calculation
                const sinceLastDrawMs = this.drewLastTick ? t0 - this.lastDrawTime : 0;
                this.lastDrawTime = t0;
                this.overlayDirty = false;
                this.tileStore.advanceTransitions?.(t0);
                this.rendererWrapper.updateCameraUniforms();
                this.lastViewKey = this.buildViewKey();

                const cam = this.rendererWrapper.camera;
                const relZoom = cam.zoom / Math.max(1e-30, this.rendererWrapper.baseZoom);
                const currentZoom = Math.log2(Math.max(0.1, relZoom));
                let t1 = performance.now();

                const currentZ = Math.max(
                    0,
                    Math.min(
                        session.archiveMaxZoom,
                        Math.floor(currentZoom) + this.viewState.currentDetailOffset
                    )
                );
                const storeCfg =
                    this.tileStore.queuedAxes || this.tileStore.hasPendingLanesState
                        ? this.tileStore.currentConfig
                        : null;
                const drawFlipY =
                    storeCfg && storeCfg.y.field === 'y_u16'
                        ? storeCfg.y.range[0] < storeCfg.y.range[1]
                        : this.viewState.effectiveFlipY;
                const drawSpatialX = storeCfg
                    ? storeCfg.x.field === 'x_u16' || storeCfg.x.field === 'y_u16'
                    : this.viewState.isSpatialX;
                const drawSpatialY = storeCfg
                    ? storeCfg.y.field === 'y_u16' || storeCfg.y.field === 'x_u16'
                    : this.viewState.isSpatialY;
                const camHash = `${cam.position.x},${cam.position.y},${cam.zoom},${cam.left},${cam.right},${currentZ},${drawFlipY},${drawSpatialX},${drawSpatialY}`;

                if (
                    this.lastCamHash !== camHash ||
                    session.cacheChanged ||
                    this.hasPendingUpdates ||
                    (this.tileStore.hasPendingLanesState && !session.hasPendingColumnAppends)
                ) {
                    session.cacheChanged = false;
                    const frustumBox: BoundingBox = {
                        minX: cam.position.x + cam.left / cam.zoom,
                        maxX: cam.position.x + cam.right / cam.zoom,
                        minY: cam.position.y + cam.bottom / cam.zoom,
                        maxY: cam.position.y + cam.top / cam.zoom,
                    };

                    this.activeVisibleTiles = session.getVisibleTiles(
                        frustumBox,
                        currentZ,
                        drawFlipY,
                        drawSpatialX,
                        drawSpatialY
                    );

                    t1 = performance.now();
                    this.hasPendingUpdates = this.tileStore.updateVisibleTiles(
                        this.activeVisibleTiles,
                        !session.hasPendingColumnAppends
                    );
                    session.enforceCacheLimits?.();
                    this.lastCamHash = camHash;
                    this.currentZDisplay = session.currentMaxZ;
                }

                const t2 = performance.now();
                this.tileStore.updateFrameState(
                    cam.zoom,
                    t0,
                    this.rendererWrapper.baseZoom
                );
                const projContexts = this.getProjectionContexts(session);
                const activeFilter = this.getActiveFilter();
                const needsAreaHold = this.syncMode2AreaState(
                    session,
                    cam,
                    currentZ,
                    currentZoom,
                    activeFilter
                );
                if (needsAreaHold && this.hasDrawnCam && session.isAreaBoundsPending) {
                    const spanX = Math.abs(cam.right - cam.left) / Math.max(1e-12, cam.zoom);
                    const spanY = Math.abs(cam.top - cam.bottom) / Math.max(1e-12, cam.zoom);
                    const zRatio = Math.max(
                        cam.zoom / Math.max(1e-30, this.lastDrawnZoom),
                        this.lastDrawnZoom / Math.max(1e-30, cam.zoom)
                    );
                    if (
                        (zRatio > 1.5 ||
                            Math.abs(cam.position.x - this.lastDrawnX) > 0.25 * spanX ||
                            Math.abs(cam.position.y - this.lastDrawnY) > 0.25 * spanY) &&
                        ++this.areaJumpHoldFrames <= 2
                    ) {
                        this.overlayDirty = true;
                        this.drewLastTick = false;
                        return;
                    }
                }
                this.areaJumpHoldFrames = 0;
                const t3 = performance.now();

                // Render order (`Priority 2`):
                // EdgeOverlay ('below') -> ComputeRasterizer Foreground Points -> EdgeOverlay ('above') -> SelectionOverlay -> HighlightOverlay
                const hasBelowEdges =
                    this.edgeOverlay.hasLayersForPlacement?.('below', this.tileStore) ?? false;
                const drawn = this.computeRasterizer.render(
                    cam,
                    this.tileStore,
                    (encoder, targetView) => {
                        this.edgeOverlay.encodePass(
                            encoder,
                            targetView,
                            cam,
                            this.tileStore,
                            projContexts.current,
                            projContexts.previous,
                            'above'
                        );
                        this.selectionOverlay.encodePass(
                            encoder,
                            targetView,
                            cam,
                            projContexts.current,
                            activeFilter?.rect,
                            activeFilter?.lasso,
                            this.tileStore.lightBackground
                        );
                        this.highlightOverlay.encodePass(
                            encoder,
                            targetView,
                            cam,
                            this.tileStore,
                            this.isMarkerVisible,
                            projContexts.current,
                            projContexts.previous
                        );
                    },
                    projContexts.current,
                    hasBelowEdges
                        ? (encoder, targetView) => {
                              this.edgeOverlay.encodePass(
                                  encoder,
                                  targetView,
                                  cam,
                                  this.tileStore,
                                  projContexts.current,
                                  projContexts.previous,
                                  'below'
                              );
                          }
                        : undefined
                );

                if (drawn) {
                    this.hasDrawnCam = true;
                    this.lastDrawnX = cam.position.x;
                    this.lastDrawnY = cam.position.y;
                    this.lastDrawnZoom = cam.zoom;
                    this.trackSubmittedFrame();
                    this.labelOverlay?.updateFrame?.(
                        cam,
                        this.rendererWrapper.baseZoom,
                        this.tileStore,
                        projContexts.current,
                        projContexts.previous,
                        this.getHasActiveEgoIsolation?.() ?? false,
                        this.getLabelFilterContext?.()
                    );
                } else {
                    this.overlayDirty = true;
                }

                const t4 = performance.now();

                this.perfAccum.frames++;
                // Idle gaps are left out so `fps` is the rate while drawing
                if (this.drewLastTick) this.perfAccum.activeMs += sinceLastDrawMs;
                this.drewLastTick = true;
                this.perfAccum.getVisibleTiles += t1 - t0;
                this.perfAccum.updateTiles += t2 - t1;
                this.perfAccum.updateCam += t3 - t2;
                this.perfAccum.render += t4 - t3;
                this.perfAccum.totalFrame += t4 - t0;

                this.reportTelemetry(session, t4);
            } catch (err) {
                const error = err instanceof Error ? err : new Error(String(err));
                console.error('Animation loop crash:', error);
                this.stop();
                this.onError(error);
            }
        };

        this.rendererWrapper.setAnimationLoop(() => {
            this.lastRafTime = performance.now();
            tickFrame();
        });

        // Browsers pause animation frames in hidden windows; keep loading and drawing there
        this.occlusionTimer = setInterval(() => {
            if (performance.now() - this.lastRafTime < RAF_STALLED_MS) return;
            tickFrame();
            let guard = 0;
            while (this.hasPendingUpdates && guard++ < 8) {
                this.hasPendingUpdates = this.tileStore.updateVisibleTiles(
                    this.activeVisibleTiles
                );
                this.getSession()?.enforceCacheLimits?.();
                this.overlayDirty = true;
            }
        }, 16);
    }

    public stop(): void {
        if (this.occlusionTimer !== null) {
            clearInterval(this.occlusionTimer);
            this.occlusionTimer = null;
        }
        this.rendererWrapper.setAnimationLoop(null);
    }
}
