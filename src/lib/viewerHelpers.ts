import { type EdgeLayerSlotName } from '../core/EdgeOverlay.ts';
import {
    MAX_LASSO_GPU_VERTICES,
    parseOptionalRowId64,
    simplifyRdpPolygon,
    unprojectCssToData64,
} from '../core/FilterGpuResources.ts';
import { type HighlightMarkerSpec } from '../core/HighlightOverlay.ts';
import { type GpuPickWinner } from '../core/PickingLayer.ts';
import { TileGpuStore } from '../core/TileGpuStore.ts';
import type {
    DeepgraphEncoding,
    DeepgraphFilter,
    EdgeSpec,
    HoverFieldsOption,
    PointHitEvent,
    SelectionGeometryClause,
} from './types.ts';
import type { ViewerLayer } from './ViewerLayer.ts';

export const DEFAULT_FIT_ZOOM = 1.61;
export const HOVER_THROTTLE_MS = 45;
const BRUSH_EMIT_THROTTLE_MS = 16;

export function remapSpan(v: number, src: [number, number], dst: [number, number]): number {
    const s = src[1] - src[0];
    const t = Math.abs(s) < 1e-12 ? 0.5 : (v - src[0]) / s;
    return dst[0] + t * (dst[1] - dst[0]);
}

export function cloneFilter(filter: DeepgraphFilter | null | undefined): DeepgraphFilter | null {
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

export function hasAnyFilterClause(filter: DeepgraphFilter | null | undefined): boolean {
    if (!filter) return false;
    if (filter.rect) return true;
    if (filter.lasso && filter.lasso.points.length >= 3) return true;
    if (filter.ranges && Object.keys(filter.ranges).length > 0) return true;
    if (filter.categories && Object.keys(filter.categories).length > 0) return true;
    return false;
}

export function normalizeHoverFields(
    raw: HoverFieldsOption | undefined
): ReadonlyArray<string> | 'all' | null {
    if (raw === 'all') return 'all';
    if (Array.isArray(raw)) return [...raw];
    return null;
}

export function collectExplicitEncodingFields(encoding: DeepgraphEncoding): string[] {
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

export function collectFilterColumns(filter: DeepgraphFilter | null | undefined): Set<string> {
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

export function storeHoldsPendingAxisChange(store: TileGpuStore): boolean {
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

export function syncSlotBitmasks(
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

export function handleSelectionDragStart(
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

export function handleSelectionDragMove(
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

export function handleSelectionDragEnd(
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

export function buildFilterProbeRequest(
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

export function applyFilterProbeResponse(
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

export function scheduleLabelProbe(v: ViewerLayer): void {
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

export function scheduleFilterProbe(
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

export function collectEgoFocusRowIds(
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

export function triggerEgoEdgeResolution(v: ViewerLayer, hit: PointHitEvent, trigger: 'hover' | 'click'): void {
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

export async function finishResolvedHit(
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

export async function resolveWinnerHit(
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
