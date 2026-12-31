import { zxyToTileId } from 'pmtiles';
import type { CategoryCountsSummary } from '../lib/types.ts';
import type { DecodedTileRow, PMTilesClient } from '../PMTilesClient.ts';
import type { WorkerSpatialQuerySpec } from '../workerCodec.ts';
import { abortErr, parseKeyTileId, prepareSliceTransfers } from './rangeTransport.ts';

export async function queryCategoryCountsImpl(
    c: PMTilesClient,
    field: string,
    categories: ReadonlyArray<string>,
    totalCounts: number[] | null,
    totalNullCount: number | null
): Promise<CategoryCountsSummary> {
    const cats = [...categories];
    const mk = (ok: boolean, r?: any): CategoryCountsSummary => ({
        field,
        categories: cats,
        totalCounts,
        totalNullCount,
        hasGroupsLane: ok,
        loadedCounts: ok ? r.loadedCounts : null,
        loadedNullCount: ok ? r.loadedNullCount : null,
        loadedTiles: ok ? r.loadedTiles : null,
    });
    const gLane = c.v02Lanes ? c.groupsLanes.get(field) : undefined;
    if (c.destroyed || gLane === undefined || c.allWorkers.length === 0) {
        return mk(false);
    }

    const loadedTiles = Array.from(c.activeTiles.keys())
        .map((tileKey) => ({ tileKey, tileId: parseKeyTileId(tileKey).tileId }))
        .sort((a, b) => a.tileId - b.tileId);

    const warm = await c.sendWarmRpc(
        {
            action: 'query_group_counts',
            laneIndex: gLane,
            buffer: null,
            numCategories: cats.length,
            loadedTiles,
        },
        c.allWorkers[0]
    );
    if (!warm.missed && warm.hit) return mk(true, warm.hit);

    const rawBuf = await c.fetchSingleV02Piece(
        0,
        0,
        gLane,
        '__groups__',
        600,
        undefined,
        true,
        true
    );
    if (!rawBuf || c.destroyed) return mk(false);
    const copy = rawBuf.slice(0);
    const res = await c.sendRpc(
        {
            action: 'query_group_counts',
            laneIndex: gLane,
            buffer: copy,
            numCategories: cats.length,
            loadedTiles,
        },
        [copy],
        c.allWorkers[0]
    );
    return mk(true, res);
}

export async function computeTopTileColumnQuantilesImpl(
    c: PMTilesClient,
    columnName: string,
    signal?: AbortSignal
): Promise<Record<string, [number, number] | null>> {
    if (c.destroyed || c.allWorkers.length === 0) return {};
    const laneIdx = c.v02Lanes ? c.colToLane.get(columnName) : 0;
    if (laneIdx === undefined) return {};
    const rawBuf = await c.fetchSingleV02Piece(
        0,
        0,
        laneIdx,
        '0/0/0',
        1_000_000,
        signal,
        true,
        true
    );
    if (!rawBuf || c.destroyed) {
        return { [columnName]: null };
    }
    const copy = rawBuf.slice(0);
    try {
        const res = await c.sendRpc(
            {
                action: 'compute_top_tile_quantiles',
                buffers: [copy],
                ...(c.v02Lanes ? { laneIndices: [laneIdx] } : {}),
                colOrigins: c.colOrigins,
            },
            [copy],
            undefined,
            signal
        );
        return res?.quantiles && typeof res.quantiles === 'object' ? res.quantiles : {};
    } catch (err: any) {
        if (err?.name !== 'AbortError' && !signal?.aborted) {
            c.evictPickPiece('0/0/0', laneIdx);
        }
        throw err;
    }
}

function indexLanes(c: PMTilesClient, needCategories: boolean): number[] {
    const set = new Set<number>();
    if (c.placeLane >= 0) set.add(c.placeLane);
    if (c.rowIdLane >= 0) set.add(c.rowIdLane);
    if (needCategories) {
        c.colsToLanes(c.catCols, set);
    }
    return Array.from(set).sort((a, b) => a - b);
}

function isTileIndexed(c: PMTilesClient, key: string, needCategories: boolean): boolean {
    if (!c.indexedRowIdTileKeys.has(key)) return false;
    if (needCategories && c.catCols.length > 0 && !c.indexedCatTileKeys.has(key)) {
        return false;
    }
    return true;
}

function hasUnindexedActiveTiles(c: PMTilesClient, needCategories: boolean): boolean {
    for (const k of c.activeTiles.keys()) {
        if (!isTileIndexed(c, k, needCategories)) return true;
    }
    return false;
}

async function indexSingleTile(c: PMTilesClient, key: string, needCategories: boolean): Promise<void> {
    while (!c.destroyed && c.activeTiles.has(key)) {
        const wantCats = needCategories && c.catCols.length > 0;
        if (isTileIndexed(c, key, wantCats)) return;

        const existing = c.inflightTileIndex.get(key);
        if (existing) {
            await existing.promise;
            if (!wantCats || existing.withCats) {
                if (isTileIndexed(c, key, wantCats)) return;
            }
            continue;
        }

        const forceReindex = wantCats && c.indexedRowIdTileKeys.has(key);
        const jobPromise = (async () => {
            const { z, tileId } = parseKeyTileId(key);
            const laneIndices = c.v02Lanes ? indexLanes(c, wantCats) : undefined;
            const rawSlices = await c.requestPieces(
                z,
                tileId,
                key,
                laneIndices ?? [0],
                z <= 2 ? 400 : 200,
                undefined,
                true,
                true
            );
            if (
                !rawSlices ||
                rawSlices.every((s) => !s) ||
                c.destroyed ||
                !c.activeTiles.has(key)
            ) {
                return;
            }

            const { copies, transfers } = prepareSliceTransfers(rawSlices);
            const existingOwner = c.tileIndexWorker.get(key);
            const res = await c.sendRpc(
                {
                    action: 'index_tile_rowids',
                    key,
                    buffers: copies,
                    laneIndices,
                    forceReindex,
                    needCategories: wantCats,
                },
                transfers,
                existingOwner
            );
            if (c.destroyed) return;
            if (c.activeTiles.has(key)) {
                c.indexedRowIdTileKeys.add(key);
                if (!c.v02Lanes || wantCats || Boolean(res.rowIndexHasAllCats)) {
                    c.indexedCatTileKeys.add(key);
                }
                if (typeof res.rowIndexBytes === 'number' && res.rowIndexBytes > 0) {
                    c.tileRowIndexBytes.set(key, res.rowIndexBytes);
                }
                const tile = c.activeTiles.get(key);
                if (tile) {
                    if (
                        c.hasActiveRowIdFilter &&
                        Array.isArray(res.slices) &&
                        res.slices.length > 0
                    ) {
                        tile.rowMaskSlices = res.slices;
                        if (res.catBitsets) tile.rowMaskCatBitsets = res.catBitsets;
                    }
                    if (
                        c.hasActiveEgoFilter &&
                        Array.isArray(res.egoSlices) &&
                        res.egoSlices.length > 0
                    ) {
                        tile.egoRowMaskSlices = res.egoSlices;
                    }
                }
            } else {
                c.dropWorkerTileIndex(key);
            }
        })();

        const entry = { promise: jobPromise, withCats: wantCats };
        c.inflightTileIndex.set(key, entry);
        try {
            await jobPromise;
        } finally {
            if (c.inflightTileIndex.get(key) === entry) {
                c.inflightTileIndex.delete(key);
            }
        }
        return;
    }
}

async function ensureActiveTilesIndexed(c: PMTilesClient, needCategories: boolean): Promise<void> {
    if (c.destroyed) return;
    const wantCats = needCategories && c.catCols.length > 0;
    const targetKeys: string[] = [];
    for (const key of c.activeTiles.keys()) {
        if (!isTileIndexed(c, key, wantCats) || c.inflightTileIndex.has(key)) {
            targetKeys.push(key);
        }
    }
    if (targetKeys.length === 0) return;

    const concurrency = Math.max(1, Math.min(6, targetKeys.length));
    let cursor = 0;
    await Promise.all(
        Array.from({ length: concurrency }, async () => {
            while (cursor < targetKeys.length && !c.destroyed) {
                const key = targetKeys[cursor++];
                await indexSingleTile(c, key, wantCats);
            }
        })
    );
}

function enqueueFilterOp<T>(c: PMTilesClient, fn: () => Promise<T>): Promise<T> {
    const run = c.filterOpQueue.then(fn, fn);
    c.filterOpQueue = run.then(
        () => undefined,
        () => undefined
    );
    return run;
}

function clearMasks(c: PMTilesClient, ego: boolean): void {
    for (const tile of c.activeTiles.values()) {
        if (ego) delete tile.egoRowMaskSlices;
        else {
            delete tile.rowMaskSlices;
            delete tile.rowMaskCatBitsets;
        }
    }
}

export function setRowIdFilterImpl(
    c: PMTilesClient,
    ids: Iterable<number | bigint | string> | Uint32Array | BigUint64Array | null,
    probeRowIds?: BigUint64Array | null
): Promise<{
    masks: Map<string, ArrayBuffer[]>;
    catBitsets: Map<string, Record<string, Uint32Array>>;
    probeMatches: Uint8Array | null;
    hasEffectiveMask: boolean;
    inputRowCount: number;
}> {
    if (c.destroyed) {
        return Promise.resolve({
            masks: new Map(),
            catBitsets: new Map(),
            probeMatches: null,
            hasEffectiveMask: false,
            inputRowCount: 0,
        });
    }
    const myGen = ++c.userFilterGeneration;
    if (ids === null) {
        c.hasActiveRowIdFilter = false;
        clearMasks(c, false);
    }
    return enqueueFilterOp(c, () =>
        execRowIdFilter(c, false, ids, probeRowIds, myGen)
    );
}

async function clearWorkerFilter(
    c: PMTilesClient,
    action: 'set_rowid_filter' | 'set_ego_rowid_filter'
): Promise<boolean> {
    const responses = await Promise.all(
        c.allWorkers.map((w) => c.sendRpc({ action, hasFilter: false }, [], w))
    );
    return responses.some((r) => Boolean(r?.hasAnyActiveFilter));
}

async function execRowIdFilter(
    c: PMTilesClient,
    isEgo: boolean,
    ids: Iterable<number | bigint | string> | Uint32Array | BigUint64Array | null,
    probeRowIds: BigUint64Array | null | undefined,
    myGen: number
): Promise<{
    masks: Map<string, ArrayBuffer[]>;
    catBitsets: Map<string, Record<string, Uint32Array>>;
    probeMatches: Uint8Array | null;
    hasEffectiveMask: boolean;
    inputRowCount: number;
}> {
    const result = new Map<string, ArrayBuffer[]>();
    const catBitsets = new Map<string, Record<string, Uint32Array>>();
    const action = isEgo ? 'set_ego_rowid_filter' : 'set_rowid_filter';
    const isStale = () =>
        c.destroyed ||
        myGen !== (isEgo ? c.egoFilterGeneration : c.userFilterGeneration);
    const emptyRes = () => ({
        masks: result,
        catBitsets,
        probeMatches: null,
        hasEffectiveMask: false,
        inputRowCount: 0,
    });
    if (isStale()) return emptyRes();

    if (ids === null) {
        if (isEgo) c.hasActiveEgoFilter = false;
        else {
            c.hasActiveRowIdFilter = false;
            c.retainedFilterBytes = 0;
        }
        clearMasks(c, isEgo);
        const hasAny = await clearWorkerFilter(c, action);
        if (isStale()) return emptyRes();
        clearMasks(c, isEgo);
        if (
            !hasAny &&
            !c.retainRowIds &&
            !c.hasActiveRowIdFilter &&
            !c.hasActiveEgoFilter
        ) {
            c.clearRowIndexMaps();
        }
        return emptyRes();
    }

    const needCats = !isEgo && c.catCols.length > 0;
    const rawU32 = !isEgo && ids instanceof Uint32Array ? ids : null;
    const rawU64 = ids instanceof BigUint64Array ? ids : null;
    const rawItems = !rawU32 && !rawU64 ? Array.from(ids) : null;
    let inputRowCount = rawU32?.length ?? rawU64?.length ?? 0;
    c.setRetainRowIds(true);
    await ensureActiveTilesIndexed(c, needCats);
    if (isStale()) return emptyRes();
    if (isEgo) c.hasActiveEgoFilter = true;
    else {
        c.hasActiveRowIdFilter = true;
        c.retainedFilterBytes =
            (rawU32?.byteLength ?? rawU64?.byteLength ?? 0) * c.allWorkers.length;
    }

    let probeMatches: Uint8Array | null = null;
    const workerResponses = await Promise.all(
        c.allWorkers.map(async (worker, workerIdx) => {
            const u32Copy = rawU32 ? (rawU32.slice().buffer as ArrayBuffer) : null;
            const u64Copy = rawU64 ? (rawU64.slice().buffer as ArrayBuffer) : null;
            const probeCopy =
                !isEgo && workerIdx === 0 && probeRowIds && probeRowIds.length > 0
                    ? (probeRowIds.slice().buffer as ArrayBuffer)
                    : null;
            const transfers: ArrayBuffer[] = [];
            if (u32Copy) transfers.push(u32Copy);
            if (u64Copy) transfers.push(u64Copy);
            if (probeCopy) transfers.push(probeCopy);
            const res = await c.sendRpc(
                {
                    action,
                    hasFilter: true,
                    isSorted: false,
                    ...(u32Copy ? { u32Buffer: u32Copy } : {}),
                    ...(rawItems ? { rawItems } : {}),
                    u64Buffer: u64Copy,
                    ...(probeCopy ? { probeRowIdsBuffer: probeCopy } : {}),
                },
                transfers,
                worker
            );
            if (!isEgo && workerIdx === 0) {
                if (typeof res.parsedCount === 'number' && rawItems) {
                    inputRowCount = res.parsedCount;
                }
                if (typeof res.parsedBytes === 'number' && rawItems) {
                    c.retainedFilterBytes = res.parsedBytes * c.allWorkers.length;
                }
                if (res.probeMaskBuffer instanceof ArrayBuffer) {
                    probeMatches = new Uint8Array(res.probeMaskBuffer);
                }
            }
            return (res?.masks ?? []) as {
                key: string;
                slices: ArrayBuffer[];
                catBitsets?: Record<string, Uint32Array>;
            }[];
        })
    );
    if (isStale()) return emptyRes();

    for (const masks of workerResponses) {
        for (const m of masks) {
            result.set(m.key, m.slices);
            if (!isEgo && m.catBitsets) catBitsets.set(m.key, m.catBitsets);
            const tile = c.activeTiles.get(m.key);
            if (tile && !tile.uploadedToGpu) {
                if (isEgo) tile.egoRowMaskSlices = m.slices;
                else {
                    tile.rowMaskSlices = m.slices;
                    if (m.catBitsets) tile.rowMaskCatBitsets = m.catBitsets;
                    else delete tile.rowMaskCatBitsets;
                }
            }
        }
    }
    if (hasUnindexedActiveTiles(c, needCats)) {
        await ensureActiveTilesIndexed(c, needCats);
        if (isStale()) return emptyRes();
        for (const [k, tile] of c.activeTiles.entries()) {
            const slices = isEgo ? tile.egoRowMaskSlices : tile.rowMaskSlices;
            if (!result.has(k) && slices) {
                result.set(k, slices);
                if (!isEgo && tile.rowMaskCatBitsets) catBitsets.set(k, tile.rowMaskCatBitsets);
                if (tile.uploadedToGpu) {
                    if (isEgo) delete tile.egoRowMaskSlices;
                    else {
                        delete tile.rowMaskSlices;
                        delete tile.rowMaskCatBitsets;
                    }
                }
            }
        }
    }
    return { masks: result, catBitsets, probeMatches, hasEffectiveMask: true, inputRowCount };
}

export function setEgoRowIdFilterImpl(
    c: PMTilesClient,
    egoIds: BigUint64Array | null
): Promise<{ masks: Map<string, ArrayBuffer[]>; hasEffectiveMask: boolean }> {
    if (c.destroyed) {
        return Promise.resolve({ masks: new Map(), hasEffectiveMask: false });
    }
    const myGen = ++c.egoFilterGeneration;
    if (egoIds === null) {
        c.hasActiveEgoFilter = false;
        clearMasks(c, true);
    }
    return enqueueFilterOp(c, () => execRowIdFilter(c, true, egoIds, null, myGen));
}

/**
 * Probes arbitrary 64-bit `row_id`s against the active sorted `setFilteredRowIds` arrays
 * on worker 0 without detaching the caller's `probeRowIds` view. Returns `null` when no
 * `row_id` filter is active.
 */
export async function probeRowIdsInActiveFilterImpl(
    c: PMTilesClient,
    probeRowIds: BigUint64Array
): Promise<Uint8Array | null> {
    if (c.destroyed || !c.hasActiveRowIdFilter || c.allWorkers.length === 0) {
        return null;
    }
    if (probeRowIds.length === 0) {
        return new Uint8Array(0);
    }
    const probeCopy = probeRowIds.slice().buffer as ArrayBuffer;
    const res = await c.sendRpc(
        { action: 'probe_rowids', probeRowIdsBuffer: probeCopy },
        [probeCopy],
        c.allWorkers[0]
    );
    return res.probeMaskBuffer instanceof ArrayBuffer
        ? new Uint8Array(res.probeMaskBuffer)
        : null;
}

/** Queries loaded visible tiles in workers for `row_id`s matching a spatial `rect` or `lasso`. */
export async function queryLoadedSpatialSelectionImpl(
    c: PMTilesClient,
    spec: WorkerSpatialQuerySpec,
    maxCount?: number
): Promise<{
    rowIds: number[];
    rowIdsBigInt: bigint[];
    totalMatched: number;
    truncated: boolean;
}> {
    const emptySel = (truncated = false) => ({
        rowIds: [] as number[],
        rowIdsBigInt: [] as bigint[],
        totalMatched: 0,
        truncated,
    });
    if (c.destroyed) return emptySel();
    const cap =
        maxCount !== undefined && Number.isFinite(maxCount) && maxCount >= 0
            ? Math.trunc(maxCount)
            : Infinity;
    if (cap === 0) return emptySel(true);

    c.setRetainRowIds(true);
    await ensureActiveTilesIndexed(c, false);
    if (c.destroyed) return emptySel();

    const visibleKeys = Array.from(c.currentlyVisibleIds);
    const results = await Promise.all(
        c.allWorkers.map(async (worker) => {
            const res = await c.sendRpc(
                {
                    action: 'query_loaded_selection',
                    visibleKeys,
                    spec,
                    ...(Number.isFinite(cap) ? { maxIds: cap } : {}),
                },
                [],
                worker
            );
            return {
                idsBuffer: res.idsBuffer as ArrayBuffer,
                totalMatched: Number(res.totalMatched ?? 0),
            };
        })
    );
    if (c.destroyed || c.allWorkers.length === 0) return emptySel();
    const xfers = results.map((r) => r.idsBuffer).filter((b) => b.byteLength > 0);
    return c.sendRpc(
        { action: 'merge_selection_chunks', results, cap },
        xfers,
        c.allWorkers[0]
    );
}

export async function decodeTileRowImpl(
    c: PMTilesClient,
    z: number,
    x: number,
    y: number,
    rowIndex: number,
    categories: Record<string, string[]> = {},
    signal?: AbortSignal,
    options?: {
        mode?: 'hover' | 'full';
        columns?: ReadonlyArray<string> | 'all';
        fallbackXY?: { xU16: number; yU16: number };
    }
): Promise<DecodedTileRow | null> {
    if (c.destroyed || rowIndex < 0) return null;
    if (signal?.aborted) throw abortErr('Hover decode aborted');

    const tileKey = `${z}/${x}/${y}`;
    let laneIndices: number[] | undefined;
    let fullWorkerCacheKey: string | undefined;
    if (c.v02Lanes) {
        const isScopedHover = options?.mode === 'hover' && options.columns !== 'all';
        if (isScopedHover) {
            const set = new Set<number>();
            if (c.rowIdLane >= 0) set.add(c.rowIdLane);
            if (
                c.placeLane >= 0 &&
                (!options?.fallbackXY ||
                    c.pickCache.has(`${tileKey}:${c.placeLane}`))
            ) {
                set.add(c.placeLane);
            }
            laneIndices = c.colsToLanes(options?.columns ?? c.requestedColumns, set);
        } else {
            laneIndices = c.allColLanes;
        }
        fullWorkerCacheKey = `${c.clientSeq}:${tileKey}|L:${c.allColLanes.join(',')}`;
    }

    const workerCacheKey = laneIndices
        ? `${c.clientSeq}:${tileKey}|L:${laneIndices.join(',')}`
        : `${c.clientSeq}:${tileKey}`;

    const warmIdx = c.idleWorkers.findIndex((w) => {
        const wk = c.workerRowKey.get(w);
        return (
            wk === workerCacheKey ||
            (options?.mode === 'hover' && fullWorkerCacheKey !== undefined && wk === fullWorkerCacheKey)
        );
    });
    if (warmIdx >= 0) {
        const matchedKey = c.workerRowKey.get(c.idleWorkers[warmIdx])!;
        for (const lIdx of laneIndices ?? [0]) c.getPickPiece(tileKey, lIdx);
        const warmWorker = c.idleWorkers.splice(warmIdx, 1)[0];
        const warm = await c.sendWarmRpc(
            {
                action: 'decode_row',
                key: matchedKey,
                buffers: null,
                rowIndex,
                categories,
                fallbackXY: options?.fallbackXY,
            },
            warmWorker,
            signal
        );
        if (!warm.missed) return warm.hit;
    }

    const rawSlices = await c.requestPieces(
        z,
        zxyToTileId(z, x, y),
        tileKey,
        laneIndices ?? [0],
        z <= 2 ? 500 : 250,
        signal,
        true,
        true
    );
    if (!rawSlices || rawSlices.every((s) => !s) || c.destroyed) return null;
    const { copies, transfers } = prepareSliceTransfers(rawSlices);
    return c.sendRpc(
        {
            action: 'decode_row',
            key: workerCacheKey,
            buffers: copies,
            laneIndices,
            rowIndex,
            categories,
            fallbackXY: options?.fallbackXY,
        },
        transfers,
        undefined,
        signal
    ).catch((err) => {
        if (err?.name !== 'AbortError' && !signal?.aborted) {
            for (const lIdx of laneIndices ?? [0]) {
                c.evictPickPiece(tileKey, lIdx);
            }
        }
        throw err;
    });
}
