import type { ComputeRasterizer } from '../core/ComputeRasterizer.ts';
import type { EdgeOverlay } from '../core/EdgeOverlay.ts';
import type { AxisProjectionContext } from '../core/FilterGpuResources.ts';
import type { HighlightMarkerSpec, HighlightOverlay } from '../core/HighlightOverlay.ts';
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
/** With light drawing, one level finer than usual is shown; slow GPUs drop it while moving. */
const SLOW_FRAME_MS = 25;
/** The view counts as still this long after the last camera change. */
const STILL_AFTER_MS = 200;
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
    private getActiveFilter: () => DeepgraphFilter | null;
    private isMarkerVisible: (marker: HighlightMarkerSpec) => boolean;
    private getProjectionContexts: (session: DatasetSession) => {
        current: AxisProjectionContext;
        previous: AxisProjectionContext | null;
    };
    private getExtraGpuBytes: () => number;
    private viewState: ViewState;
    private getSession: () => DatasetSession | null;
    private onTelemetry: (snapshot: TelemetrySnapshot) => void;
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
    private lastMoveTime = -Infinity;
    private drewFineLevel = false;
    /** Recent GPU time per frame at the finer level. */
    private fineFrameMs = 0;
    private lastGpuDoneTime = 0;
    private occlusionTimer: ReturnType<typeof setInterval> | null = null;
    private animatedEpochKyr = 400.0;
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
        getActiveFilter: () => DeepgraphFilter | null;
        isMarkerVisible: (marker: HighlightMarkerSpec) => boolean;
        getProjectionContexts: (session: DatasetSession) => {
            current: AxisProjectionContext;
            previous: AxisProjectionContext | null;
        };
        getExtraGpuBytes: () => number;
        viewState: ViewState;
        getSession: () => DatasetSession | null;
        onTelemetry: (snapshot: TelemetrySnapshot) => void;
        onError: (err: Error) => void;
    }) {
        this.rendererWrapper = params.rendererWrapper;
        this.tileStore = params.tileStore;
        this.computeRasterizer = params.computeRasterizer;
        this.edgeOverlay = params.edgeOverlay;
        this.selectionOverlay = params.selectionOverlay;
        this.highlightOverlay = params.highlightOverlay;
        this.getActiveFilter = params.getActiveFilter;
        this.isMarkerVisible = params.isMarkerVisible;
        this.getProjectionContexts = params.getProjectionContexts;
        this.getExtraGpuBytes = params.getExtraGpuBytes;
        this.viewState = params.viewState;
        this.getSession = params.getSession;
        this.onTelemetry = params.onTelemetry;
        this.onError = params.onError;
    }

    public markDirty(): void {
        this.overlayDirty = true;
    }

    public syncEpoch(epochKyr: number): void {
        this.animatedEpochKyr = epochKyr;
    }

    public resetViewCache(): void {
        this.lastCamHash = '';
        this.lastViewKey = '';
        this.activeVisibleTiles = [];
        this.hasPendingUpdates = false;
        this.overlayDirty = true;
        this.currentZDisplay = 0;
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
            this.edgeOverlay.isPulseAnimated ||
            (store.computeMode === 3 && this.viewState.isFlowAnimated) ||
            (store.computeMode === 4 && store.animateFlow) ||
            this.lastViewKey !== this.buildViewKey()
        ) {
            return true;
        }
        const light = this.computeRasterizer.getActiveLight(store);
        if (light) {
            if (light.isFading) return true;
            // Movement has ended: draw once more at the finer level
            if (!this.drewFineLevel) return performance.now() - this.lastMoveTime > STILL_AFTER_MS;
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
        const submitted = performance.now();
        const fine = this.drewFineLevel;
        const done = () => {
            this.framesInFlight--;
            const now = performance.now();
            const ms = now - Math.max(submitted, this.lastGpuDoneTime);
            this.lastGpuDoneTime = now;
            if (fine) this.fineFrameMs += (ms - this.fineFrameMs) * 0.3;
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
        const cpuPoolMB =
            (cpuStats.totalRetainedCpuBytes + edgeCpuBytes) / (1024 * 1024);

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
            trailTimeKyr: this.tileStore.trailTimeKyr,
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
                // After an idle spell, animations resume where they stopped instead of jumping
                const sinceLastDrawMs = this.drewLastTick ? t0 - this.lastDrawTime : 0;
                const dtSec = Math.min(0.1, Math.max(0.0, sinceLastDrawMs * 0.001));
                this.lastDrawTime = t0;
                this.overlayDirty = false;
                const viewKey = this.buildViewKey();
                if (viewKey !== this.lastViewKey) {
                    if (this.lastViewKey) this.lastMoveTime = t0;
                    this.lastViewKey = viewKey;
                }
                const light = this.computeRasterizer.getActiveLight(this.tileStore);
                this.tileStore.keepAllRows = light !== null;
                this.drewFineLevel =
                    light !== null &&
                    (this.fineFrameMs < SLOW_FRAME_MS || t0 - this.lastMoveTime > STILL_AFTER_MS);

                if (this.viewState.isFlowAnimated && this.tileStore.computeMode === 3) {
                    this.animatedEpochKyr = this.viewState.advanceFlowEpoch(
                        dtSec,
                        this.animatedEpochKyr
                    );
                    this.tileStore.trailTimeKyr =
                        this.viewState.snapshot().experimental.trailTimeKyr;
                }

                this.rendererWrapper.updateCameraUniforms();

                const cam = this.rendererWrapper.camera;
                const relZoom = cam.zoom / Math.max(1e-30, this.rendererWrapper.baseZoom);
                const currentZoom = Math.log2(Math.max(0.1, relZoom));
                let t1 = performance.now();

                const currentZ = Math.max(
                    0,
                    Math.min(
                        session.archiveMaxZoom,
                        Math.floor(currentZoom) +
                            this.viewState.currentDetailOffset +
                            (this.drewFineLevel ? 1 : 0)
                    )
                );
                const camHash = `${cam.position.x},${cam.position.y},${cam.zoom},${cam.left},${cam.right},${currentZ},${this.viewState.effectiveFlipY},${this.viewState.isSpatialX},${this.viewState.isSpatialY}`;

                if (
                    this.lastCamHash !== camHash ||
                    session.cacheChanged ||
                    this.hasPendingUpdates
                ) {
                    const frustumBox: BoundingBox = {
                        minX: cam.position.x + cam.left / cam.zoom,
                        maxX: cam.position.x + cam.right / cam.zoom,
                        minY: cam.position.y + cam.bottom / cam.zoom,
                        maxY: cam.position.y + cam.top / cam.zoom,
                    };

                    this.activeVisibleTiles = session.getVisibleTiles(
                        frustumBox,
                        currentZ,
                        this.viewState.effectiveFlipY,
                        this.viewState.isSpatialX,
                        this.viewState.isSpatialY
                    );

                    t1 = performance.now();
                    this.hasPendingUpdates = this.tileStore.updateVisibleTiles(
                        this.activeVisibleTiles
                    );
                    this.lastCamHash = camHash;
                    this.currentZDisplay = session.currentMaxZ;
                    session.cacheChanged = false;
                }

                const t2 = performance.now();
                this.tileStore.updateFrameState(
                    cam.zoom,
                    t2,
                    this.rendererWrapper.baseZoom
                );
                const projContexts = this.getProjectionContexts(session);
                const activeFilter = this.getActiveFilter();
                const t3 = performance.now();

                // Render order (`Step 3A`):
                // ComputeRasterizer -> EdgeOverlay -> SelectionOverlay -> HighlightOverlay (rings on top)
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
                            projContexts.previous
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
                    projContexts.current
                );

                if (drawn) this.trackSubmittedFrame();
                else this.overlayDirty = true;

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
