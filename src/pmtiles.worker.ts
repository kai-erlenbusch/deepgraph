import { init as initZstd, decompress as zstdDecompress } from '@bokuweb/zstd-wasm';
import {
    aggregateGroupsForLoadedTiles,
    compileSlotBitmaskSlices,
    compileTileCategoryBitsets,
    computeAreaResidualCells,
    computeMode0SplitAreaCells,
    decodeRowFromTables,
    extractTileColumnsFromTables,
    extractTileRowIndexFromTables,
    extractTopTileColumnQuantilesFromTables,
    inspectArchiveMetadata,
    isKnownV02LaneKind,
    mergeSpatialSelectionChunksInWorker,
    parseAreaGridAndSumTables,
    parseArrowSchemaFields,
    parseCount1AreaTables,
    parseGroupsLaneTable,
    parseLaneTablesFromPayloads,
    parseMode0SplitAreaTables,
    parseRowIdIterableInWorker,
    parseTileTablesFromPayloads,
    queryTileSpatialSelection,
    safeZstdDecompress,
    selectDisjointAreaRegions,
    testProbeRowIdsInFilter,
    type DecodedAreaGrid,
    type DecodedGroupsTable,
    type DecodedSplitAreaGrid,
    type ExtractedAreaColumnBuffer,
    type LanePackingMode,
    type V02LaneKind,
    type WorkerLaneConfig,
    type WorkerTileAreaRows,
    type WorkerTileRowIndex,
} from './workerCodec.ts';

const isWorkerScope =
    typeof self !== 'undefined' && typeof (self as any).postMessage === 'function';

let zstdReady = false;
let zstdInitPromise: Promise<void> | null = isWorkerScope
    ? initZstd()
          .then(() => {
              zstdReady = true;
          })
          .catch(() => {
              zstdInitPromise = null;
          })
    : null;

let globalSchemaBuffer: Uint8Array | null = null;
let isLegacyV00 = false;
let laneConfigs: WorkerLaneConfig[] = [];
let cachedDecodeRow: { key: string; tables: any[] } | null = null;
const cachedGroupsTables = new Map<number, DecodedGroupsTable>();

let retainRowIdsEnabled = false;
let workerCategoryDicts: Record<string, string[]> = {};
const cachedTileRowIndex = new Map<string, WorkerTileRowIndex>();
let hasActiveRowIdFilter = false;
let activeFilterU32: Uint32Array | null = null;
let activeFilterU64: BigUint64Array | null = null;
let hasActiveEgoFilter = false;
let egoFilterU64: BigUint64Array | null = null;

const MAX_CACHED_DECODED_AREA_GRIDS = 256;
const MAX_CACHED_DECODED_AREA_BYTES = 16 * 1024 * 1024; // 16 MiB hard byte cap across decoded area grids
let workerMode2AreaCols = new Set<string>();
let workerRetainAreaXY = false;
const cachedTileAreaRows = new Map<string, WorkerTileAreaRows>();
const cachedDecodedAreaGrids = new Map<string, DecodedAreaGrid | DecodedSplitAreaGrid>();
let decodedAreaGridBytes = 0;

function clearWorkerAreaCaches(clearTileRows = true): void {
    if (clearTileRows) {
        cachedTileAreaRows.clear();
    }
    cachedDecodedAreaGrids.clear();
    decodedAreaGridBytes = 0;
}

function cacheDecodedAreaGridLru(
    cacheKey: string,
    grid: DecodedAreaGrid | DecodedSplitAreaGrid
): void {
    const prev = cachedDecodedAreaGrids.get(cacheKey);
    if (prev) {
        cachedDecodedAreaGrids.delete(cacheKey);
        decodedAreaGridBytes = Math.max(0, decodedAreaGridBytes - prev.byteLength);
    }
    while (
        cachedDecodedAreaGrids.size >= MAX_CACHED_DECODED_AREA_GRIDS ||
        (cachedDecodedAreaGrids.size > 0 &&
            decodedAreaGridBytes + grid.byteLength > MAX_CACHED_DECODED_AREA_BYTES)
    ) {
        const oldestKey = cachedDecodedAreaGrids.keys().next().value;
        if (oldestKey === undefined) break;
        const evicted = cachedDecodedAreaGrids.get(oldestKey);
        cachedDecodedAreaGrids.delete(oldestKey);
        if (evicted) {
            decodedAreaGridBytes = Math.max(0, decodedAreaGridBytes - evicted.byteLength);
        }
    }
    cachedDecodedAreaGrids.set(cacheKey, grid);
    decodedAreaGridBytes += grid.byteLength;
}

function computeRetainedIndexBytes(): number {
    let total = 0;
    for (const entry of cachedTileRowIndex.values()) {
        total += entry.byteLength;
    }
    return total;
}

function indexHasAllCategoryDicts(idxEntry: WorkerTileRowIndex | null): boolean {
    if (!idxEntry) return false;
    const catNames = Object.keys(workerCategoryDicts);
    if (catNames.length === 0) return true;
    for (let i = 0; i < catNames.length; i++) {
        if (!idxEntry.catCodes?.[catNames[i]]) return false;
    }
    return true;
}

async function ensureZstdReady(): Promise<boolean> {
    const wasWarm = zstdReady;
    if (!zstdInitPromise) {
        zstdInitPromise = initZstd()
            .then(() => {
                zstdReady = true;
            })
            .catch((err: any) => {
                zstdInitPromise = null;
                throw err;
            });
    }
    await zstdInitPromise;
    return wasWarm;
}

const rawZstdDecompress = (input: Uint8Array): Uint8Array =>
    zstdDecompress(input, { defaultHeapSize: 1024 * 1024 * 64 });

const decompressWithZstd = (raw: Uint8Array): Uint8Array =>
    safeZstdDecompress(raw, rawZstdDecompress);

function parseWorkerTables(
    buffers: (ArrayBuffer | Uint8Array | null)[],
    laneIndices?: ReadonlyArray<number>
): any[] {
    if (Array.isArray(laneIndices) && laneConfigs.length > 0) {
        return parseLaneTablesFromPayloads(buffers, laneIndices, laneConfigs, rawZstdDecompress);
    }
    return parseTileTablesFromPayloads(buffers, globalSchemaBuffer, decompressWithZstd);
}

if (isWorkerScope) {
    self.onmessage = async (e) => {
        const data = e.data;
        if (!data) return;

        // Schema & cache messages never need Zstd WASM — handle immediately!
        if (data.action === 'init_schema') {
            globalSchemaBuffer = data.schemaBuffer ? new Uint8Array(data.schemaBuffer) : null;
            isLegacyV00 = Boolean(data.isLegacyV00);
            laneConfigs = [];
            workerMode2AreaCols = new Set<string>();
            workerRetainAreaXY = false;
            workerCategoryDicts = {};
            cachedDecodeRow = null;
            cachedGroupsTables.clear();
            cachedTileRowIndex.clear();
            clearWorkerAreaCaches(true);
            return;
        }

        if (data.action === 'init_lanes') {
            globalSchemaBuffer = null;
            isLegacyV00 = false;
            const rawLanes = Array.isArray(data.lanes) ? data.lanes : [];
            laneConfigs = rawLanes.map((l: any, idx: number) => {
                const kind: V02LaneKind = typeof l.kind === 'string' ? l.kind : '';
                const isKnown =
                    typeof l.isKnown === 'boolean' ? l.isKnown : isKnownV02LaneKind(kind);
                return {
                    index: idx,
                    name: String(l.name ?? `lane_${idx}`),
                    kind,
                    isKnown,
                    schemaBytes: l.schemaBuffer ? new Uint8Array(l.schemaBuffer) : new Uint8Array(0),
                    packing: (l.packing ?? 'none') as LanePackingMode,
                    requireChecksum: l.requireChecksum !== false,
                };
            });
            workerMode2AreaCols = new Set<string>(
                Array.isArray(data.mode2AreaColumns)
                    ? data.mode2AreaColumns.filter((c: unknown) => typeof c === 'string')
                    : []
            );
            workerRetainAreaXY = Boolean(data.hasAreaGrids) || workerMode2AreaCols.size > 0;
            workerCategoryDicts = {};
            cachedDecodeRow = null;
            cachedGroupsTables.clear();
            cachedTileRowIndex.clear();
            clearWorkerAreaCaches(true);
            return;
        }

        if (data.action === 'inspect_archive_metadata') {
            try {
                const inspected = inspectArchiveMetadata(
                    data.rawMeta,
                    data.parsedStatsRaw,
                    data.opts
                );
                const transfers = inspected.schemaBuffer ? [inspected.schemaBuffer] : [];
                self.postMessage(
                    { id: data.id, action: 'inspect_archive_metadata', inspected },
                    { transfer: transfers } as any
                );
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'inspect_archive_metadata',
                    error: error.message || String(error),
                });
            }
            return;
        }

        if (data.action === 'set_category_columns') {
            workerCategoryDicts =
                data.categoryDicts && typeof data.categoryDicts === 'object'
                    ? { ...data.categoryDicts }
                    : {};
            return;
        }

        if (data.action === 'clear_row_cache') {
            cachedDecodeRow = null;
            if (data.clearArea) {
                clearWorkerAreaCaches(Boolean(data.clearAreaRows));
            }
            if (data.clearRowIds) {
                cachedTileRowIndex.clear();
                hasActiveRowIdFilter = false;
                activeFilterU32 = null;
                activeFilterU64 = null;
                hasActiveEgoFilter = false;
                egoFilterU64 = null;
            }
            return;
        }

        if (data.action === 'set_retain_row_ids') {
            retainRowIdsEnabled = Boolean(data.enabled);
            if (!retainRowIdsEnabled && !hasActiveRowIdFilter && !hasActiveEgoFilter) {
                cachedTileRowIndex.clear();
            }
            return;
        }

        if (data.action === 'drop_row_index') {
            if (typeof data.key === 'string') {
                cachedTileRowIndex.delete(data.key);
            }
            return;
        }

        if (data.action === 'drop_tile') {
            if (typeof data.key === 'string') {
                cachedTileRowIndex.delete(data.key);
                cachedTileAreaRows.delete(data.key);
            }
            return;
        }

        if (data.action === 'drop_tile_column') {
            if (typeof data.key === 'string' && typeof data.colName === 'string') {
                cachedTileAreaRows.get(data.key)?.cols.delete(data.colName);
            }
            return;
        }

        if (data.action === 'store_area_tile_cols') {
            if (typeof data.key === 'string') {
                let entry = cachedTileAreaRows.get(data.key);
                if (!entry) {
                    const parts = data.key.split('/');
                    entry = {
                        z: parseInt(parts[0], 10) || 0,
                        tx: parseInt(parts[1], 10) || 0,
                        ty: parseInt(parts[2], 10) || 0,
                        numRows: typeof data.numRows === 'number' ? data.numRows : 0,
                        xyU32: null,
                        cols: new Map(),
                    };
                    cachedTileAreaRows.set(data.key, entry);
                }
                if (typeof data.numRows === 'number' && data.numRows > 0) {
                    entry.numRows = data.numRows;
                }
                if (data.xyBuffer instanceof ArrayBuffer) {
                    entry.xyU32 = new Uint32Array(data.xyBuffer);
                    if (entry.numRows <= 0) entry.numRows = entry.xyU32.length;
                }
                if (data.colBuffers && typeof data.colBuffers === 'object') {
                    for (const [colName, rawSpec] of Object.entries<ExtractedAreaColumnBuffer>(
                        data.colBuffers
                    )) {
                        if (rawSpec && rawSpec.buffer instanceof ArrayBuffer) {
                            entry.cols.set(
                                colName,
                                rawSpec.isFloat64
                                    ? new Float64Array(rawSpec.buffer)
                                    : new Float32Array(rawSpec.buffer)
                            );
                        }
                    }
                }
            }
            return;
        }

        if (data.action === 'set_rowid_filter') {
            try {
                hasActiveRowIdFilter = Boolean(data.hasFilter);
                let parsedCount = 0;
                let parsedBytes = 0;
                let u32Buf: ArrayBuffer | null =
                    data.u32Buffer instanceof ArrayBuffer ? data.u32Buffer : null;
                let u64Buf: ArrayBuffer | null =
                    data.u64Buffer instanceof ArrayBuffer ? data.u64Buffer : null;
                if (hasActiveRowIdFilter && Array.isArray(data.rawItems)) {
                    const parsed = parseRowIdIterableInWorker(data.rawItems);
                    if (parsed.rawU32) {
                        u32Buf = parsed.rawU32.buffer as ArrayBuffer;
                        parsedCount = parsed.rawU32.length;
                        parsedBytes = parsed.rawU32.byteLength;
                    } else if (parsed.rawU64) {
                        u64Buf = parsed.rawU64.buffer as ArrayBuffer;
                        parsedCount = parsed.rawU64.length;
                        parsedBytes = parsed.rawU64.byteLength;
                    }
                }
                if (hasActiveRowIdFilter && u32Buf) {
                    const arr32 = new Uint32Array(u32Buf);
                    if (!data.isSorted) arr32.sort();
                    activeFilterU32 = arr32;
                    parsedCount = arr32.length;
                    parsedBytes = arr32.byteLength;
                } else {
                    activeFilterU32 = null;
                }
                if (hasActiveRowIdFilter && u64Buf) {
                    const arr64 = new BigUint64Array(u64Buf);
                    if (!data.isSorted) arr64.sort();
                    activeFilterU64 = arr64;
                    parsedCount = arr64.length;
                    parsedBytes = arr64.byteLength;
                } else {
                    activeFilterU64 = null;
                }

                const masks: {
                    key: string;
                    slices: ArrayBuffer[];
                    catBitsets?: Record<string, Uint32Array>;
                }[] = [];
                const transfers: ArrayBuffer[] = [];
                let probeMaskBuffer: ArrayBuffer | null = null;

                if (hasActiveRowIdFilter && data.probeRowIdsBuffer instanceof ArrayBuffer) {
                    const probeIds = new BigUint64Array(data.probeRowIdsBuffer);
                    const probeRes = testProbeRowIdsInFilter(
                        probeIds,
                        activeFilterU32,
                        activeFilterU64
                    );
                    probeMaskBuffer = probeRes.buffer as ArrayBuffer;
                    transfers.push(probeMaskBuffer);
                }

                if (hasActiveRowIdFilter) {
                    for (const [tileKey, idxEntry] of cachedTileRowIndex.entries()) {
                        const slices = compileSlotBitmaskSlices(
                            idxEntry,
                            activeFilterU32,
                            activeFilterU64
                        );
                        const catBitsets = compileTileCategoryBitsets(idxEntry, slices);
                        masks.push({
                            key: tileKey,
                            slices,
                            ...(catBitsets ? { catBitsets } : {}),
                        });
                        for (const s of slices) transfers.push(s);
                    }
                } else if (!hasActiveEgoFilter && !retainRowIdsEnabled) {
                    cachedTileRowIndex.clear();
                }

                self.postMessage(
                    {
                        id: data.id,
                        action: 'set_rowid_filter',
                        masks,
                        probeMaskBuffer,
                        hasEffectiveMask: hasActiveRowIdFilter,
                        hasAnyActiveFilter: hasActiveRowIdFilter || hasActiveEgoFilter,
                        retainedIndexBytes: computeRetainedIndexBytes(),
                        parsedCount,
                        parsedBytes,
                    },
                    { transfer: transfers } as any
                );
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'set_rowid_filter',
                    error: error.stack || error.message || 'Unknown error',
                });
            }
            return;
        }

        if (data.action === 'set_ego_rowid_filter') {
            try {
                hasActiveEgoFilter = Boolean(data.hasFilter);
                if (hasActiveEgoFilter && data.u64Buffer instanceof ArrayBuffer) {
                    const arr64 = new BigUint64Array(data.u64Buffer);
                    if (!data.isSorted) arr64.sort();
                    egoFilterU64 = arr64;
                } else {
                    egoFilterU64 = null;
                }

                const masks: { key: string; slices: ArrayBuffer[] }[] = [];
                const transfers: ArrayBuffer[] = [];
                if (hasActiveEgoFilter) {
                    const egoArr = egoFilterU64 ?? new BigUint64Array(0);
                    for (const [tileKey, idxEntry] of cachedTileRowIndex.entries()) {
                        const slices = compileSlotBitmaskSlices(idxEntry, null, egoArr);
                        masks.push({ key: tileKey, slices });
                        for (const s of slices) transfers.push(s);
                    }
                } else if (!hasActiveRowIdFilter && !retainRowIdsEnabled) {
                    cachedTileRowIndex.clear();
                }

                self.postMessage(
                    {
                        id: data.id,
                        action: 'set_ego_rowid_filter',
                        masks,
                        hasEffectiveMask: hasActiveEgoFilter,
                        hasAnyActiveFilter: hasActiveRowIdFilter || hasActiveEgoFilter,
                        retainedIndexBytes: computeRetainedIndexBytes(),
                    },
                    { transfer: transfers } as any
                );
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'set_ego_rowid_filter',
                    error: error.stack || error.message || 'Unknown error',
                });
            }
            return;
        }

        if (data.action === 'probe_rowids') {
            try {
                if (!hasActiveRowIdFilter || !(data.probeRowIdsBuffer instanceof ArrayBuffer)) {
                    self.postMessage({
                        id: data.id,
                        action: 'probe_rowids',
                        probeMaskBuffer: null,
                    });
                    return;
                }
                const probeIds = new BigUint64Array(data.probeRowIdsBuffer);
                const probeRes = testProbeRowIdsInFilter(
                    probeIds,
                    activeFilterU32,
                    activeFilterU64
                );
                const outBuf = probeRes.buffer as ArrayBuffer;
                self.postMessage(
                    {
                        id: data.id,
                        action: 'probe_rowids',
                        probeMaskBuffer: outBuf,
                    },
                    { transfer: [outBuf] } as any
                );
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'probe_rowids',
                    error: error.stack || error.message || 'Unknown error',
                });
            }
            return;
        }

        if (data.action === 'query_loaded_selection') {
            try {
                const maxIds =
                    typeof data.maxIds === 'number' && Number.isFinite(data.maxIds) && data.maxIds >= 0
                        ? Math.trunc(data.maxIds)
                        : Infinity;
                const chunks: BigUint64Array[] = [];
                let totalMatched = 0;
                let bufferedLen = 0;
                for (const [tileKey, idxEntry] of cachedTileRowIndex.entries()) {
                    if (Array.isArray(data.visibleKeys) && !data.visibleKeys.includes(tileKey)) {
                        continue;
                    }
                    const matched = queryTileSpatialSelection(
                        tileKey,
                        idxEntry,
                        data.spec,
                        hasActiveRowIdFilter,
                        activeFilterU32,
                        activeFilterU64
                    );
                    if (matched.length > 0) {
                        totalMatched += matched.length;
                        if (bufferedLen < maxIds) {
                            const take = Math.min(matched.length, maxIds - bufferedLen);
                            chunks.push(take === matched.length ? matched : matched.subarray(0, take));
                            bufferedLen += take;
                        }
                    }
                }
                const combined = new BigUint64Array(bufferedLen);
                let dst = 0;
                for (const c of chunks) {
                    combined.set(c, dst);
                    dst += c.length;
                }
                const outBuf = combined.buffer as ArrayBuffer;
                self.postMessage(
                    {
                        id: data.id,
                        action: 'query_loaded_selection',
                        idsBuffer: outBuf,
                        totalMatched,
                    },
                    { transfer: [outBuf] } as any
                );
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'query_loaded_selection',
                    error: error.stack || error.message || 'Unknown error',
                });
            }
            return;
        }

        if (data.action === 'get_schema') {
            try {
                if (!data.schemaBuffer) {
                    throw new Error('No schema buffer provided');
                }
                const fields = parseArrowSchemaFields(new Uint8Array(data.schemaBuffer));
                self.postMessage({ id: data.id, action: 'get_schema', fields });
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'get_schema',
                    error: error.stack || error.message || 'Unknown error',
                });
            }
            return;
        }

        let wasWarm = zstdReady;
        try {
            wasWarm = await ensureZstdReady();
        } catch (err: any) {
            self.postMessage({
                action: data?.action,
                id: data?.id,
                error: `Failed to initialize Zstd WASM: ${err?.message ?? String(err)}`,
                reqId: data?.reqId,
                key: data?.key || data?.id,
            });
            return;
        }

        if (data.action === 'compute_top_tile_quantiles') {
            try {
                const bufs = Array.isArray(data.buffers)
                    ? data.buffers
                    : data.buffer
                      ? [data.buffer]
                      : [];
                const tables = parseWorkerTables(
                    bufs,
                    Array.isArray(data.laneIndices) ? data.laneIndices : undefined
                );
                const quantiles =
                    extractTopTileColumnQuantilesFromTables(
                        tables,
                        Array.isArray(data.columns) ? data.columns : undefined,
                        data.colOrigins
                    ) ?? {};
                self.postMessage({
                    id: data.id,
                    action: 'compute_top_tile_quantiles',
                    quantiles,
                });
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'compute_top_tile_quantiles',
                    error: error.message || String(error),
                });
            }
            return;
        }

        if (data.action === 'index_tile_rowids') {
            try {
                const { id, key, buffers, laneIndices, forceReindex, needCategories } = data;
                let idxEntry = cachedTileRowIndex.get(key) ?? null;
                const needsUpgrade =
                    Boolean(forceReindex) ||
                    (Boolean(needCategories) && !indexHasAllCategoryDicts(idxEntry));
                if ((!idxEntry || needsUpgrade) && Array.isArray(buffers)) {
                    const tables = parseWorkerTables(buffers, laneIndices);
                    idxEntry = extractTileRowIndexFromTables(
                        tables,
                        workerCategoryDicts,
                        isLegacyV00
                    );
                    if (idxEntry && (retainRowIdsEnabled || hasActiveRowIdFilter || hasActiveEgoFilter)) {
                        cachedTileRowIndex.set(key, idxEntry);
                    }
                }
                const slices =
                    idxEntry && hasActiveRowIdFilter
                        ? compileSlotBitmaskSlices(idxEntry, activeFilterU32, activeFilterU64)
                        : [];
                const catBitsets =
                    idxEntry && hasActiveRowIdFilter
                        ? compileTileCategoryBitsets(idxEntry, slices)
                        : undefined;
                const egoSlices =
                    idxEntry && hasActiveEgoFilter
                        ? compileSlotBitmaskSlices(
                              idxEntry,
                              null,
                              egoFilterU64 ?? new BigUint64Array(0)
                          )
                        : [];
                self.postMessage(
                    {
                        id,
                        action: 'index_tile_rowids',
                        key,
                        slices,
                        catBitsets,
                        egoSlices,
                        rowIndexBytes: idxEntry?.byteLength ?? 0,
                        rowIndexHasAllCats: indexHasAllCategoryDicts(idxEntry),
                    },
                    { transfer: [...slices, ...egoSlices] } as any
                );
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'index_tile_rowids',
                    error: error.stack || error.message || 'Unknown error',
                });
            }
            return;
        }

        if (data.action === 'decompress') {
            try {
                const decompressed = decompressWithZstd(new Uint8Array(data.buffer));
                const outBuf =
                    decompressed.byteOffset === 0 &&
                    decompressed.byteLength === decompressed.buffer.byteLength
                        ? (decompressed.buffer as ArrayBuffer)
                        : (decompressed.slice().buffer as ArrayBuffer);
                self.postMessage(
                    {
                        id: data.id,
                        action: 'decompress',
                        buffer: outBuf,
                    },
                    { transfer: [outBuf] } as any
                );
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'decompress',
                    error: error.stack || error.message || 'Unknown error',
                });
            }
            return;
        }

        if (data.action === 'decompress_gzip') {
            try {
                const ds = new DecompressionStream('gzip');
                const response = new Response(data.buffer);
                const decompressedStream = response.body!.pipeThrough(ds);
                const decompressedBuffer = await new Response(decompressedStream).arrayBuffer();
                self.postMessage(
                    {
                        id: data.id,
                        action: 'decompress_gzip',
                        buffer: decompressedBuffer,
                    },
                    { transfer: [decompressedBuffer] } as any
                );
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'decompress_gzip',
                    error: error.stack || error.message || 'Unknown error',
                });
            }
            return;
        }

        if (data.action === 'decode_row') {
            try {
                const { id, key, buffers, laneIndices, rowIndex, categories, fallbackXY } = data;
                if (typeof rowIndex !== 'number' || rowIndex < 0) {
                    throw new Error('Invalid decode_row request');
                }

                const cacheKey = typeof key === 'string' && key.length > 0 ? key : null;
                let tables: any[];
                if (cacheKey && cachedDecodeRow && cachedDecodeRow.key === cacheKey) {
                    tables = cachedDecodeRow.tables;
                } else {
                    if (!Array.isArray(buffers)) {
                        self.postMessage({ id, action: 'decode_row', cacheMiss: true });
                        return;
                    }
                    tables = parseWorkerTables(buffers, laneIndices);
                    if (cacheKey && tables.length > 0) {
                        cachedDecodeRow = { key: cacheKey, tables };
                    }
                }

                const result = decodeRowFromTables(tables, rowIndex, categories, fallbackXY);
                self.postMessage({
                    id,
                    action: 'decode_row',
                    cachedKey: cacheKey ?? undefined,
                    result,
                });
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'decode_row',
                    error: error.stack || error.message || 'Unknown error',
                });
            }
            return;
        }

        if (data.action === 'merge_selection_chunks') {
            try {
                const merged = mergeSpatialSelectionChunksInWorker(
                    Array.isArray(data.results) ? data.results : [],
                    data.cap
                );
                self.postMessage({
                    id: data.id,
                    action: 'merge_selection_chunks',
                    ...merged,
                });
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'merge_selection_chunks',
                    error: error.message || String(error),
                });
            }
            return;
        }

        if (data.action === 'query_group_counts') {
            try {
                const laneIndex = Number(data.laneIndex);
                let gTable = cachedGroupsTables.get(laneIndex);
                if (!gTable) {
                    if (!data.buffer) {
                        self.postMessage({
                            id: data.id,
                            action: 'query_group_counts',
                            cacheMiss: true,
                        });
                        return;
                    }
                    gTable = parseGroupsLaneTable(
                        data.buffer,
                        laneIndex,
                        laneConfigs,
                        rawZstdDecompress
                    );
                    cachedGroupsTables.set(laneIndex, gTable);
                }
                const summary = aggregateGroupsForLoadedTiles(
                    gTable,
                    Number(data.numCategories ?? 0),
                    Array.isArray(data.loadedTiles) ? data.loadedTiles : []
                );
                self.postMessage({
                    id: data.id,
                    action: 'query_group_counts',
                    ...summary,
                });
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'query_group_counts',
                    error: error.message || String(error),
                });
            }
            return;
        }

        if (data.action === 'resolve_area_grids') {
            try {
                const isSplitMode0 = data.areaKind === 'mode0_split';
                const cells = Number(data.cells ?? 32);
                const gridLane = Number(data.gridLane);
                const sumLane = Number(data.sumLane);
                const colorFluxSumLane = isSplitMode0 ? Number(data.colorFluxSumLane ?? -1) : -1;
                const colName = String(data.colName ?? '');
                const colOrigin = Number(data.colOrigin ?? 0);
                const pairPrefix = isSplitMode0
                    ? `s0:${gridLane}:${sumLane}:${colorFluxSumLane}:`
                    : `${gridLane}:${sumLane}:`;

                const corruptPieces: { key: string; error: string }[] = [];
                const acceptedPieceKeys: string[] = [];
                if (Array.isArray(data.newPieces)) {
                    for (const item of data.newPieces) {
                        if (!item || typeof item.key !== 'string') continue;
                        const bufs: ArrayBuffer[] | null = Array.isArray(item.buffers)
                            ? item.buffers
                            : item.gridBuffer instanceof ArrayBuffer &&
                                item.sumBuffer instanceof ArrayBuffer
                              ? [item.gridBuffer, item.sumBuffer]
                              : null;
                        const minBufs =
                            isSplitMode0 && sumLane < 0 && colorFluxSumLane < 0 ? 1 : 2;
                        if (!bufs || bufs.length < minBufs) continue;
                        try {
                            const decoded =
                                isSplitMode0 && sumLane < 0
                                    ? parseCount1AreaTables(
                                          bufs[0],
                                          colorFluxSumLane >= 0 && bufs.length >= 2
                                              ? bufs[1]
                                              : null,
                                          gridLane,
                                          colorFluxSumLane,
                                          cells,
                                          laneConfigs,
                                          rawZstdDecompress
                                      )
                                    : isSplitMode0
                                      ? parseMode0SplitAreaTables(
                                            bufs[0],
                                            bufs[1],
                                            bufs.length >= 3 ? bufs[2] : null,
                                            gridLane,
                                            sumLane,
                                            colorFluxSumLane,
                                            cells,
                                            laneConfigs,
                                            rawZstdDecompress
                                        )
                                      : parseAreaGridAndSumTables(
                                            bufs[0],
                                            bufs[1],
                                            gridLane,
                                            sumLane,
                                            cells,
                                            laneConfigs,
                                            rawZstdDecompress
                                        );
                            cacheDecodedAreaGridLru(`${pairPrefix}${item.key}`, decoded);
                            acceptedPieceKeys.push(item.key);
                        } catch (pieceErr: any) {
                            corruptPieces.push({
                                key: item.key,
                                error: pieceErr?.message || String(pieceErr),
                            });
                        }
                    }
                }

                const readySet = new Set<string>();
                for (const fullKey of cachedDecodedAreaGrids.keys()) {
                    if (fullKey.startsWith(pairPrefix)) {
                        readySet.add(fullKey.slice(pairPrefix.length));
                    }
                }

                const plan = selectDisjointAreaRegions({
                    normBounds: data.normBounds,
                    targetAreaZ: Number(data.targetAreaZ ?? 0),
                    archiveMaxZoom: Number(data.archiveMaxZoom ?? 0),
                    cells,
                    readyAreaKeys: readySet,
                    absentAreaKeys: new Set<string>(
                        Array.isArray(data.absentAreaKeys) ? data.absentAreaKeys : []
                    ),
                    failedAreaKeys: new Set<string>(
                        Array.isArray(data.failedAreaKeys) ? data.failedAreaKeys : []
                    ),
                    renderedPointKeys: new Set<string>(
                        Array.isArray(data.renderedPointKeys) ? data.renderedPointKeys : []
                    ),
                    knownEmptyPointKeys: new Set<string>(
                        Array.isArray(data.knownEmptyPointKeys) ? data.knownEmptyPointKeys : []
                    ),
                });

                const renderedKeys = Array.isArray(data.renderedPointKeys)
                    ? data.renderedPointKeys
                    : [];

                let cellsF32: Float32Array;
                if (isSplitMode0) {
                    const activeSplitGrids = new Map<string, DecodedSplitAreaGrid>();
                    for (const dt of plan.distinctAreaTiles) {
                        const fullKey = `${pairPrefix}${dt.key}`;
                        const g = cachedDecodedAreaGrids.get(fullKey) as
                            | DecodedSplitAreaGrid
                            | undefined;
                        if (g && 'cellOffsets' in g) {
                            cachedDecodedAreaGrids.delete(fullKey);
                            cachedDecodedAreaGrids.set(fullKey, g);
                            activeSplitGrids.set(dt.key, g);
                        }
                    }
                    const gainMode: false | 'tile' | 'local' =
                        data.gainMode === 'local' || data.gainMode === 'tile'
                            ? data.gainMode
                            : false;
                    cellsF32 = computeMode0SplitAreaCells({
                        cells,
                        splitColumn: colName,
                        splitStep: Number(data.splitStep ?? 0.0),
                        pow10: Number(data.pow10 ?? 0.0),
                        gainMode,
                        gainRegions: gainMode ? plan.regions : undefined,
                        linearPalette: data.linearPalette !== false,
                        isCategoricalColor: Boolean(data.isCategoricalColor),
                        hasColorField:
                            data.hasColorField !== undefined
                                ? Boolean(data.hasColorField)
                                : Boolean(data.colorColumn),
                        colorColumn: String(data.colorColumn ?? ''),
                        colorMin: Number(data.colorMin ?? 0.0),
                        colorMax: Number(data.colorMax ?? 1.0),
                        invertColorScale: Boolean(data.invertColorScale),
                        colorScale: data.colorScale ?? 'viridis',
                        brightCompression: data.brightCompression !== false,
                        cap: Number(data.cap ?? 0.0),
                        g: Number(data.g ?? 0.0),
                        ex: Number(data.ex ?? 1.0),
                        baseSigma: Number(data.baseSigma ?? 0.42),
                        deepSigmaAdd: Number(data.deepSigmaAdd ?? 0.25),
                        brightGrow: Number(data.brightGrow ?? 0.0),
                        maxSigma: Number(data.maxSigma ?? 4.0),
                        distinctAreaTiles: plan.distinctAreaTiles,
                        decodedGrids: activeSplitGrids,
                        renderedTileKeys: renderedKeys,
                        tileRowsMap: cachedTileAreaRows,
                    });
                } else {
                    const activeGrids = new Map<string, DecodedAreaGrid>();
                    for (const dt of plan.distinctAreaTiles) {
                        const fullKey = `${pairPrefix}${dt.key}`;
                        const g = cachedDecodedAreaGrids.get(fullKey) as
                            | DecodedAreaGrid
                            | undefined;
                        if (g && 'sum' in g) {
                            cachedDecodedAreaGrids.delete(fullKey);
                            cachedDecodedAreaGrids.set(fullKey, g);
                            activeGrids.set(dt.key, g);
                        }
                    }
                    cellsF32 = computeAreaResidualCells({
                        cells,
                        colName,
                        colOrigin,
                        distinctAreaTiles: plan.distinctAreaTiles,
                        decodedGrids: activeGrids,
                        renderedTileKeys: renderedKeys,
                        tileRowsMap: cachedTileAreaRows,
                    });
                }

                const cellsSq = cells * cells;
                for (const reg of plan.regions) {
                    reg.cellBaseIndex *= cellsSq;
                }

                const outBuf = cellsF32.buffer as ArrayBuffer;
                self.postMessage(
                    {
                        id: data.id,
                        action: 'resolve_area_grids',
                        areaKind: isSplitMode0 ? 'mode0_split' : 'mode2',
                        cells,
                        cellsStride: isSplitMode0 ? 4 : 2,
                        colName,
                        effectiveAreaZ: plan.effectiveAreaZ,
                        regions: plan.regions,
                        neededTiles: plan.neededTiles,
                        fullyCovered: plan.fullyCovered,
                        hasFailedUncovered: plan.hasFailedUncovered,
                        cellsBuffer: outBuf,
                        decodedGridBytes: decodedAreaGridBytes,
                        acceptedPieceKeys,
                        corruptPieces,
                    },
                    { transfer: outBuf.byteLength > 0 ? [outBuf] : [] } as any
                );
            } catch (error: any) {
                self.postMessage({
                    id: data.id,
                    action: 'resolve_area_grids',
                    error: error.message || String(error),
                });
            }
            return;
        }

        if (data.action === 'decode_append') {
            const { reqId, key, buffers, laneIndices, requestedColumns, pooledColumns, colOrigins } =
                data;
            if (!key || !buffers) return;
            const tDecode0 = performance.now();
            try {
                const tables = parseWorkerTables(buffers, laneIndices);
                const extracted = extractTileColumnsFromTables(
                    tables,
                    requestedColumns,
                    pooledColumns,
                    colOrigins,
                    workerCategoryDicts,
                    false,
                    workerMode2AreaCols.size > 0
                        ? { retainXY: false, areaColumns: workerMode2AreaCols }
                        : undefined
                );
                const topTileQuantiles =
                    Boolean(data.computeTopTileQuantiles) && key === '0/0/0'
                        ? extractTopTileColumnQuantilesFromTables(
                              tables,
                              undefined,
                              colOrigins
                          )
                        : undefined;
                self.postMessage(
                    {
                        action: 'decode_append',
                        reqId,
                        key,
                        columns: extracted.columns,
                        numRows: extracted.numRows,
                        decodeMs: performance.now() - tDecode0,
                        wasWarm,
                        dictionaries: extracted.dictionaries,
                        areaColBuffers: extracted.areaColBuffers,
                        ...(topTileQuantiles ? { topTileQuantiles } : {}),
                    },
                    { transfer: extracted.transferables }
                );
            } catch (error: any) {
                self.postMessage({
                    action: 'decode_append',
                    reqId,
                    key,
                    error: error.stack || error.message || 'Unknown error',
                });
            }
            return;
        }

        // Main tile column extraction
        const { reqId, key, buffers, laneIndices, requestedColumns, pooledColumns, colOrigins } =
            data;
        if (!key || !buffers) return;

        const tDecode0 = performance.now();
        try {
            const tables = parseWorkerTables(buffers, laneIndices);
            const extracted = extractTileColumnsFromTables(
                tables,
                requestedColumns,
                pooledColumns,
                colOrigins,
                workerCategoryDicts,
                true,
                workerRetainAreaXY
                    ? { retainXY: true, areaColumns: workerMode2AreaCols }
                    : undefined
            );

            let rowMaskSlices: ArrayBuffer[] | undefined;
            let rowMaskCatBitsets: Record<string, Uint32Array> | undefined;
            let egoRowMaskSlices: ArrayBuffer[] | undefined;
            let rowIndexBytes = 0;
            let rowIndexHasAllCats = false;
            const shouldIndexOnDecode =
                laneConfigs.length > 0
                    ? hasActiveRowIdFilter || hasActiveEgoFilter || Boolean(data.retainRowIds)
                    : retainRowIdsEnabled ||
                      hasActiveRowIdFilter ||
                      hasActiveEgoFilter ||
                      Boolean(data.retainRowIds);
            if (shouldIndexOnDecode) {
                const idxEntry = extractTileRowIndexFromTables(
                    tables,
                    workerCategoryDicts,
                    isLegacyV00
                );
                if (idxEntry) {
                    cachedTileRowIndex.set(key, idxEntry);
                    rowIndexBytes = idxEntry.byteLength;
                    rowIndexHasAllCats = indexHasAllCategoryDicts(idxEntry);
                    if (hasActiveRowIdFilter) {
                        rowMaskSlices = compileSlotBitmaskSlices(
                            idxEntry,
                            activeFilterU32,
                            activeFilterU64
                        );
                        rowMaskCatBitsets = compileTileCategoryBitsets(idxEntry, rowMaskSlices);
                        for (const s of rowMaskSlices) {
                            extracted.transferables.push(s);
                        }
                    }
                    if (hasActiveEgoFilter) {
                        egoRowMaskSlices = compileSlotBitmaskSlices(
                            idxEntry,
                            null,
                            egoFilterU64 ?? new BigUint64Array(0)
                        );
                        for (const s of egoRowMaskSlices) {
                            extracted.transferables.push(s);
                        }
                    }
                }
            }

            const topTileQuantiles =
                Boolean(data.computeTopTileQuantiles) && key === '0/0/0'
                    ? extractTopTileColumnQuantilesFromTables(tables, undefined, colOrigins)
                    : undefined;

            const decodeMs = performance.now() - tDecode0;
            self.postMessage(
                {
                    reqId,
                    key,
                    columns: extracted.columns,
                    numRows: extracted.numRows,
                    decodeMs,
                    wasWarm,
                    dictionaries: extracted.dictionaries,
                    rowMaskSlices,
                    rowMaskCatBitsets,
                    egoRowMaskSlices,
                    rowIndexBytes,
                    rowIndexHasAllCats,
                    areaXyBuffer: extracted.areaXyBuffer,
                    areaColBuffers: extracted.areaColBuffers,
                    ...(topTileQuantiles ? { topTileQuantiles } : {}),
                },
                { transfer: extracted.transferables }
            );
        } catch (error: any) {
            self.postMessage({
                reqId,
                key,
                error: error.stack || error.message || 'Unknown error',
            });
        }
    };
}
