import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { EtagMismatch, PMTiles, SharedPromiseCache, Compression, zxyToTileId } from 'pmtiles';
import { decompressSync } from 'fflate';
import {
    MAX_COALESCE_GAP_BYTES,
    MAX_COALESCE_SPAN_BYTES,
    PMTilesClient,
    V02_LANE_STEP,
    planCoalescedRanges,
} from '../../src/PMTilesClient.ts';
import {
    aggregateGroupsForLoadedTiles,
    compileSlotBitmaskSlices,
    compileTileCategoryBitsets,
    computeAreaResidualCells,
    computeMaxAreaScreenTiles,
    decodeRowFromTables,
    extractTileColumnsFromTables,
    extractTileRowIndexFromTables,
    inspectArchiveMetadata,
    mergeSpatialSelectionChunksInWorker,
    parseAreaGridAndSumTables,
    parseGroupsLaneTable,
    parseLaneTablesFromPayloads,
    parseRowIdIterableInWorker,
    parseTileTablesFromPayloads,
    queryTileSpatialSelection,
    safeZstdDecompress,
    selectDisjointAreaRegions,
    testProbeRowIdsInFilter,
    type DecodedAreaGrid,
    type DecodedGroupsTable,
    type ExtractedAreaColumnBuffer,
    type WorkerLaneConfig,
    type WorkerTileAreaRows,
    type WorkerTileRowIndex,
} from '../../src/workerCodec.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const zlibAny = zlib as any;

/**
 * Lightweight in-process Worker harness exercising `PMTilesClient`'s real message protocol
 * against `workerCodec.ts` in Node.js (`0` browser mocks needed).
 */
function installInProcessCodecWorker(): () => void {
    const prevWorker = (globalThis as any).Worker;
    const zstdDec = (b: Uint8Array) => new Uint8Array(zlibAny.zstdDecompressSync(b));

    (globalThis as any).Worker = class InProcessCodecWorker {
        public onmessage: ((e: { data: any }) => void) | null = null;
        private schemaBuf: Uint8Array | null = null;
        private isLegacyV00 = false;
        private laneConfigs: WorkerLaneConfig[] = [];
        private catDicts: Record<string, string[]> = {};
        private retainRowIds = false;
        private cachedRow: { key: string; tables: any[] } | null = null;
        private cachedGroups = new Map<number, DecodedGroupsTable>();
        private cachedRowIdx = new Map<string, WorkerTileRowIndex>();
        private workerAreaCols = new Set<string>();
        private cachedAreaRows = new Map<string, WorkerTileAreaRows>();
        private cachedAreaGrids = new Map<string, DecodedAreaGrid>();
        private decodedAreaBytes = 0;
        private hasRowFilt = false;
        private filtU32: Uint32Array | null = null;
        private filtU64: BigUint64Array | null = null;

        private hasAllCatDicts(idxEntry: WorkerTileRowIndex | null): boolean {
            if (!idxEntry) return false;
            const catNames = Object.keys(this.catDicts);
            if (catNames.length === 0) return true;
            return catNames.every((c) => Boolean(idxEntry.catCodes?.[c]));
        }

        private parseTables(buffers: any[], laneIndices?: number[]) {
            if (Array.isArray(laneIndices) && this.laneConfigs.length > 0) {
                return parseLaneTablesFromPayloads(buffers, laneIndices, this.laneConfigs, zstdDec);
            }
            return parseTileTablesFromPayloads(buffers, this.schemaBuf, (raw) =>
                safeZstdDecompress(raw, zstdDec)
            );
        }

        postMessage(data: any) {
            queueMicrotask(() => {
                if (!data || !this.onmessage) return;
                if (data.action === 'init_schema') {
                    this.schemaBuf = data.schemaBuffer ? new Uint8Array(data.schemaBuffer) : null;
                    this.isLegacyV00 = Boolean(data.isLegacyV00);
                    this.laneConfigs = [];
                    this.catDicts = {};
                    this.cachedRow = null;
                    this.cachedGroups.clear();
                    this.cachedRowIdx.clear();
                    return;
                }
                if (data.action === 'init_lanes') {
                    this.schemaBuf = null;
                    this.isLegacyV00 = false;
                    this.laneConfigs = (data.lanes || []).map((l: any, idx: number) => ({
                        index: idx,
                        name: l.name,
                        kind: l.kind,
                        isKnown: Boolean(
                            l.isKnown ??
                                (l.kind === 'columns' ||
                                    l.kind === 'area' ||
                                    l.kind === 'groups')
                        ),
                        schemaBytes: l.schemaBuffer ? new Uint8Array(l.schemaBuffer) : new Uint8Array(0),
                        packing: l.packing,
                        requireChecksum: l.requireChecksum !== false,
                    }));
                    this.catDicts = {};
                    this.workerAreaCols = new Set<string>(
                        Array.isArray(data.mode2AreaColumns) ? data.mode2AreaColumns : []
                    );
                    this.cachedRow = null;
                    this.cachedGroups.clear();
                    this.cachedRowIdx.clear();
                    this.cachedAreaRows.clear();
                    this.cachedAreaGrids.clear();
                    this.decodedAreaBytes = 0;
                    return;
                }
                if (data.action === 'set_category_columns') {
                    this.catDicts = data.categoryDicts ? { ...data.categoryDicts } : {};
                    return;
                }
                if (data.action === 'set_retain_row_ids') {
                    this.retainRowIds = Boolean(data.enabled);
                    return;
                }
                if (data.action === 'drop_tile') {
                    this.cachedRowIdx.delete(data.key);
                    this.cachedAreaRows.delete(data.key);
                    return;
                }
                if (data.action === 'drop_tile_column') {
                    this.cachedAreaRows.get(data.key)?.cols.delete(data.colName);
                    return;
                }
                if (data.action === 'store_area_tile_cols') {
                    let entry = this.cachedAreaRows.get(data.key);
                    if (!entry) {
                        const parts = String(data.key).split('/');
                        entry = {
                            z: parseInt(parts[0], 10) || 0,
                            tx: parseInt(parts[1], 10) || 0,
                            ty: parseInt(parts[2], 10) || 0,
                            numRows: Number(data.numRows ?? 0),
                            xyU32: null,
                            cols: new Map(),
                        };
                        this.cachedAreaRows.set(data.key, entry);
                    }
                    if (data.xyBuffer instanceof ArrayBuffer) {
                        entry.xyU32 = new Uint32Array(data.xyBuffer);
                        if (entry.numRows <= 0) entry.numRows = entry.xyU32.length;
                    }
                    if (data.colBuffers && typeof data.colBuffers === 'object') {
                        for (const [cName, spec] of Object.entries<ExtractedAreaColumnBuffer>(
                            data.colBuffers
                        )) {
                            if (spec?.buffer instanceof ArrayBuffer) {
                                entry.cols.set(
                                    cName,
                                    spec.isFloat64
                                        ? new Float64Array(spec.buffer)
                                        : new Float32Array(spec.buffer)
                                );
                            }
                        }
                    }
                    return;
                }
                if (data.action === 'clear_row_cache') {
                    this.cachedRow = null;
                    if (data.clearArea) {
                        if (data.clearAreaRows) this.cachedAreaRows.clear();
                        this.cachedAreaGrids.clear();
                        this.decodedAreaBytes = 0;
                    }
                    if (data.clearRowIds) {
                        this.cachedRowIdx.clear();
                        this.hasRowFilt = false;
                        this.filtU32 = null;
                        this.filtU64 = null;
                    }
                    return;
                }
                if (data.action === 'inspect_archive_metadata') {
                    try {
                        const inspected = inspectArchiveMetadata(
                            data.rawMeta,
                            data.parsedStatsRaw,
                            data.opts
                        );
                        this.onmessage({
                            data: { id: data.id, action: 'inspect_archive_metadata', inspected },
                        });
                    } catch (e: any) {
                        this.onmessage({
                            data: { id: data.id, action: 'inspect_archive_metadata', error: e.message },
                        });
                    }
                    return;
                }
                if (data.action === 'decompress') {
                    try {
                        const out = zlibAny.zstdDecompressSync(new Uint8Array(data.buffer));
                        const ab = out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
                        this.onmessage({ data: { id: data.id, action: 'decompress', buffer: ab } });
                    } catch (e: any) {
                        this.onmessage({ data: { id: data.id, action: 'decompress', error: e.message } });
                    }
                    return;
                }
                if (data.action === 'index_tile_rowids') {
                    try {
                        let idxEntry = this.cachedRowIdx.get(data.key) ?? null;
                        const needsUpgrade =
                            Boolean(data.forceReindex) ||
                            (Boolean(data.needCategories) && !this.hasAllCatDicts(idxEntry));
                        if ((!idxEntry || needsUpgrade) && Array.isArray(data.buffers)) {
                            const tables = this.parseTables(data.buffers, data.laneIndices);
                            idxEntry = extractTileRowIndexFromTables(
                                tables,
                                this.catDicts,
                                this.isLegacyV00
                            );
                            if (idxEntry && (this.retainRowIds || this.hasRowFilt)) {
                                this.cachedRowIdx.set(data.key, idxEntry);
                            }
                        }
                        const slices =
                            idxEntry && this.hasRowFilt
                                ? compileSlotBitmaskSlices(idxEntry, this.filtU32, this.filtU64)
                                : [];
                        const catBitsets =
                            idxEntry && this.hasRowFilt
                                ? compileTileCategoryBitsets(idxEntry, slices)
                                : undefined;
                        this.onmessage({
                            data: {
                                id: data.id,
                                action: 'index_tile_rowids',
                                key: data.key,
                                slices,
                                catBitsets,
                                egoSlices: [],
                                rowIndexBytes: idxEntry?.byteLength ?? 0,
                                rowIndexHasAllCats: this.hasAllCatDicts(idxEntry),
                            },
                        });
                    } catch (e: any) {
                        this.onmessage({
                            data: { id: data.id, action: 'index_tile_rowids', error: e.message },
                        });
                    }
                    return;
                }
                if (data.action === 'set_rowid_filter') {
                    try {
                        this.hasRowFilt = Boolean(data.hasFilter);
                        let parsedCount = 0;
                        let parsedBytes = 0;
                        let u32Buf = data.u32Buffer instanceof ArrayBuffer ? data.u32Buffer : null;
                        let u64Buf = data.u64Buffer instanceof ArrayBuffer ? data.u64Buffer : null;
                        if (this.hasRowFilt && Array.isArray(data.rawItems)) {
                            const parsed = parseRowIdIterableInWorker(data.rawItems);
                            if (parsed.rawU32) u32Buf = parsed.rawU32.buffer as ArrayBuffer;
                            else if (parsed.rawU64) u64Buf = parsed.rawU64.buffer as ArrayBuffer;
                        }
                        if (this.hasRowFilt && u32Buf) {
                            this.filtU32 = new Uint32Array(u32Buf).sort();
                            parsedCount = this.filtU32.length;
                            parsedBytes = this.filtU32.byteLength;
                        } else this.filtU32 = null;
                        if (this.hasRowFilt && u64Buf) {
                            this.filtU64 = new BigUint64Array(u64Buf).sort();
                            parsedCount = this.filtU64.length;
                            parsedBytes = this.filtU64.byteLength;
                        } else this.filtU64 = null;

                        let probeMaskBuffer: ArrayBuffer | null = null;
                        if (this.hasRowFilt && data.probeRowIdsBuffer instanceof ArrayBuffer) {
                            probeMaskBuffer = testProbeRowIdsInFilter(
                                new BigUint64Array(data.probeRowIdsBuffer),
                                this.filtU32,
                                this.filtU64
                            ).buffer as ArrayBuffer;
                        }
                        const masks: any[] = [];
                        if (this.hasRowFilt) {
                            for (const [k, idxEntry] of this.cachedRowIdx.entries()) {
                                const slices = compileSlotBitmaskSlices(
                                    idxEntry,
                                    this.filtU32,
                                    this.filtU64
                                );
                                const catBitsets = compileTileCategoryBitsets(idxEntry, slices);
                                masks.push({ key: k, slices, ...(catBitsets ? { catBitsets } : {}) });
                            }
                        }
                        this.onmessage({
                            data: {
                                id: data.id,
                                action: 'set_rowid_filter',
                                masks,
                                probeMaskBuffer,
                                hasEffectiveMask: this.hasRowFilt,
                                hasAnyActiveFilter: this.hasRowFilt,
                                parsedCount,
                                parsedBytes,
                            },
                        });
                    } catch (e: any) {
                        this.onmessage({
                            data: { id: data.id, action: 'set_rowid_filter', error: e.message },
                        });
                    }
                    return;
                }
                if (data.action === 'query_loaded_selection') {
                    try {
                        const chunks: BigUint64Array[] = [];
                        let totalMatched = 0;
                        for (const [k, idxEntry] of this.cachedRowIdx.entries()) {
                            if (Array.isArray(data.visibleKeys) && !data.visibleKeys.includes(k)) {
                                continue;
                            }
                            const m = queryTileSpatialSelection(
                                k,
                                idxEntry,
                                data.spec,
                                this.hasRowFilt,
                                this.filtU32,
                                this.filtU64
                            );
                            if (m.length > 0) {
                                totalMatched += m.length;
                                chunks.push(m);
                            }
                        }
                        const combined = new BigUint64Array(totalMatched);
                        let off = 0;
                        for (const c of chunks) {
                            combined.set(c, off);
                            off += c.length;
                        }
                        this.onmessage({
                            data: {
                                id: data.id,
                                action: 'query_loaded_selection',
                                idsBuffer: combined.buffer,
                                totalMatched,
                            },
                        });
                    } catch (e: any) {
                        this.onmessage({
                            data: { id: data.id, action: 'query_loaded_selection', error: e.message },
                        });
                    }
                    return;
                }
                if (data.action === 'merge_selection_chunks') {
                    const merged = mergeSpatialSelectionChunksInWorker(data.results || [], data.cap);
                    this.onmessage({
                        data: { id: data.id, action: 'merge_selection_chunks', ...merged },
                    });
                    return;
                }
                if (data.action === 'query_group_counts') {
                    try {
                        const laneIndex = Number(data.laneIndex);
                        let gTable = this.cachedGroups.get(laneIndex);
                        if (!gTable) {
                            if (!data.buffer) {
                                this.onmessage({
                                    data: { id: data.id, action: 'query_group_counts', cacheMiss: true },
                                });
                                return;
                            }
                            gTable = parseGroupsLaneTable(
                                data.buffer,
                                laneIndex,
                                this.laneConfigs,
                                zstdDec
                            );
                            this.cachedGroups.set(laneIndex, gTable);
                        }
                        const summary = aggregateGroupsForLoadedTiles(
                            gTable,
                            Number(data.numCategories ?? 0),
                            data.loadedTiles || []
                        );
                        this.onmessage({
                            data: { id: data.id, action: 'query_group_counts', ...summary },
                        });
                    } catch (e: any) {
                        this.onmessage({
                            data: { id: data.id, action: 'query_group_counts', error: e.message },
                        });
                    }
                    return;
                }
                if (data.action === 'decode_row') {
                    try {
                        let tables: any[];
                        if (data.key && this.cachedRow && this.cachedRow.key === data.key) {
                            tables = this.cachedRow.tables;
                        } else if (!Array.isArray(data.buffers)) {
                            this.onmessage({ data: { id: data.id, action: 'decode_row', cacheMiss: true } });
                            return;
                        } else {
                            tables = this.parseTables(data.buffers, data.laneIndices);
                            if (data.key && tables.length > 0) {
                                this.cachedRow = { key: data.key, tables };
                            }
                        }
                        const result = decodeRowFromTables(
                            tables,
                            data.rowIndex,
                            data.categories,
                            data.fallbackXY
                        );
                        this.onmessage({
                            data: {
                                id: data.id,
                                action: 'decode_row',
                                cachedKey: data.key,
                                result,
                            },
                        });
                    } catch (e: any) {
                        this.onmessage({ data: { id: data.id, action: 'decode_row', error: e.message } });
                    }
                    return;
                }
                if (data.action === 'resolve_area_grids') {
                    try {
                        const cells = Number(data.cells ?? 32);
                        const gridLane = Number(data.gridLane);
                        const sumLane = Number(data.sumLane);
                        const colName = String(data.colName ?? '');
                        const colOrigin = Number(data.colOrigin ?? 0);
                        const pairPrefix = `${gridLane}:${sumLane}:`;
                        const acceptedPieceKeys: string[] = [];
                        const corruptPieces: { key: string; error: string }[] = [];
                        if (Array.isArray(data.newPieces)) {
                            for (const item of data.newPieces) {
                                try {
                                    const gBuf = Array.isArray(item.buffers)
                                        ? item.buffers[0]
                                        : item.gridBuffer;
                                    const sBuf = Array.isArray(item.buffers)
                                        ? item.buffers[1]
                                        : item.sumBuffer;
                                    const decoded = parseAreaGridAndSumTables(
                                        gBuf,
                                        sBuf,
                                        gridLane,
                                        sumLane,
                                        cells,
                                        this.laneConfigs,
                                        zstdDec
                                    );
                                    const prev = this.cachedAreaGrids.get(`${pairPrefix}${item.key}`);
                                    if (prev) this.decodedAreaBytes -= prev.byteLength;
                                    this.cachedAreaGrids.set(`${pairPrefix}${item.key}`, decoded);
                                    this.decodedAreaBytes += decoded.byteLength;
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
                        for (const k of this.cachedAreaGrids.keys()) {
                            if (k.startsWith(pairPrefix)) readySet.add(k.slice(pairPrefix.length));
                        }
                        const plan = selectDisjointAreaRegions({
                            normBounds: data.normBounds,
                            targetAreaZ: Number(data.targetAreaZ ?? 0),
                            archiveMaxZoom: Number(data.archiveMaxZoom ?? 0),
                            cells,
                            readyAreaKeys: readySet,
                            absentAreaKeys: new Set<string>(data.absentAreaKeys || []),
                            failedAreaKeys: new Set<string>(data.failedAreaKeys || []),
                            renderedPointKeys: new Set<string>(data.renderedPointKeys || []),
                            knownEmptyPointKeys: new Set<string>(data.knownEmptyPointKeys || []),
                        });
                        const activeGrids = new Map<string, DecodedAreaGrid>();
                        for (const dt of plan.distinctAreaTiles) {
                            const g = this.cachedAreaGrids.get(`${pairPrefix}${dt.key}`);
                            if (g) activeGrids.set(dt.key, g);
                        }
                        const cellsF32 = computeAreaResidualCells({
                            cells,
                            colName,
                            colOrigin,
                            distinctAreaTiles: plan.distinctAreaTiles,
                            decodedGrids: activeGrids,
                            renderedTileKeys: data.renderedPointKeys || [],
                            tileRowsMap: this.cachedAreaRows,
                        });
                        const cellsSq = cells * cells;
                        for (const reg of plan.regions) reg.cellBaseIndex *= cellsSq;
                        this.onmessage({
                            data: {
                                id: data.id,
                                action: 'resolve_area_grids',
                                cells,
                                colName,
                                effectiveAreaZ: plan.effectiveAreaZ,
                                regions: plan.regions,
                                neededTiles: plan.neededTiles,
                                cellsBuffer: cellsF32.buffer,
                                decodedGridBytes: this.decodedAreaBytes,
                                acceptedPieceKeys,
                                corruptPieces,
                            },
                        });
                    } catch (e: any) {
                        this.onmessage({
                            data: { id: data.id, action: 'resolve_area_grids', error: e.message },
                        });
                    }
                    return;
                }
                if (data.action === 'decode_append') {
                    try {
                        const tables = this.parseTables(data.buffers, data.laneIndices);
                        const ext = extractTileColumnsFromTables(
                            tables,
                            data.requestedColumns,
                            data.pooledColumns,
                            data.colOrigins,
                            this.catDicts,
                            false,
                            this.workerAreaCols.size > 0
                                ? { retainXY: false, areaColumns: this.workerAreaCols }
                                : undefined
                        );
                        this.onmessage({
                            data: {
                                action: 'decode_append',
                                reqId: data.reqId,
                                key: data.key,
                                columns: ext.columns,
                                numRows: ext.numRows,
                                dictionaries: ext.dictionaries,
                                areaColBuffers: ext.areaColBuffers,
                                decodeMs: 0.1,
                                wasWarm: true,
                            },
                        });
                    } catch (e: any) {
                        this.onmessage({
                            data: {
                                action: 'decode_append',
                                reqId: data.reqId,
                                key: data.key,
                                error: e.message,
                            },
                        });
                    }
                    return;
                }
                if (data.action === 'decode') {
                    try {
                        const tables = this.parseTables(data.buffers, data.laneIndices);
                        const ext = extractTileColumnsFromTables(
                            tables,
                            data.requestedColumns,
                            data.pooledColumns,
                            data.colOrigins,
                            this.catDicts,
                            true,
                            this.workerAreaCols.size > 0
                                ? { retainXY: true, areaColumns: this.workerAreaCols }
                                : undefined
                        );
                        let rowIndexBytes = 0;
                        let rowIndexHasAllCats = false;
                        let rowMaskSlices: ArrayBuffer[] | undefined;
                        let rowMaskCatBitsets: Record<string, Uint32Array> | undefined;
                        const shouldIndexOnDecode =
                            this.laneConfigs.length > 0
                                ? this.hasRowFilt || Boolean(data.retainRowIds)
                                : this.retainRowIds || this.hasRowFilt || Boolean(data.retainRowIds);
                        if (shouldIndexOnDecode) {
                            const idxEntry = extractTileRowIndexFromTables(
                                tables,
                                this.catDicts,
                                this.isLegacyV00
                            );
                            if (idxEntry) {
                                this.cachedRowIdx.set(data.key, idxEntry);
                                rowIndexBytes = idxEntry.byteLength;
                                rowIndexHasAllCats = this.hasAllCatDicts(idxEntry);
                                if (this.hasRowFilt) {
                                    rowMaskSlices = compileSlotBitmaskSlices(
                                        idxEntry,
                                        this.filtU32,
                                        this.filtU64
                                    );
                                    rowMaskCatBitsets = compileTileCategoryBitsets(
                                        idxEntry,
                                        rowMaskSlices
                                    );
                                }
                            }
                        }
                        this.onmessage({
                            data: {
                                reqId: data.reqId,
                                key: data.key,
                                columns: ext.columns,
                                numRows: ext.numRows,
                                dictionaries: ext.dictionaries,
                                rowMaskSlices,
                                rowMaskCatBitsets,
                                rowIndexBytes,
                                rowIndexHasAllCats,
                                areaXyBuffer: ext.areaXyBuffer,
                                areaColBuffers: ext.areaColBuffers,
                                decodeMs: 0.1,
                                wasWarm: true,
                            },
                        });
                    } catch (e: any) {
                        this.onmessage({
                            data: { reqId: data.reqId, key: data.key, error: e.message },
                        });
                    }
                }
            });
        }
        terminate() {}
    };

    return () => {
        if (prevWorker === undefined) delete (globalThis as any).Worker;
        else (globalThis as any).Worker = prevWorker;
    };
}

describe('PMTilesClient v0.2 — Range Coalescer, Z=0..2 Tier Isolation, Deferred Leaf Prefetch & Trap M-4', () => {
    it('coalesces ranges with gap <= 16 KiB and span <= 8 MiB while deduplicating shared run_length > 1 slices', () => {
        assert.equal(MAX_COALESCE_GAP_BYTES, 16_384);
        assert.equal(MAX_COALESCE_SPAN_BYTES, 8_388_608);

        // 1. Exact gap boundary (16,384 merges; 16,385 splits) + duplicate (offset, length) dedup
        const plans1 = planCoalescedRanges([
            { offset: 1000, length: 500, tag: 'a1' },
            { offset: 1000, length: 500, tag: 'a2_dup' },
            { offset: 1500 + 16_384, length: 200, tag: 'b_exact_gap' },
            { offset: 1500 + 16_384 + 200 + 16_385, length: 300, tag: 'c_over_gap' },
        ]);
        assert.equal(plans1.length, 2);
        assert.equal(plans1[0].offset, 1000);
        assert.equal(plans1[0].length, 500 + 16_384 + 200);
        assert.equal(plans1[0].slices.length, 2);
        assert.deepEqual(plans1[0].slices[0].tags, ['a1', 'a2_dup']);
        assert.equal(plans1[1].slices[0].tags[0], 'c_over_gap');

        // 2. Exact 8 MiB span boundary (8,388,608 merges; 8,388,609 splits)
        const plans2 = planCoalescedRanges([
            { offset: 0, length: 4_000_000, tag: 's0' },
            { offset: 4_000_000, length: 4_388_608, tag: 's1_exact_8m' },
            { offset: 8_388_608, length: 1, tag: 's2_over_8m' },
        ]);
        assert.equal(plans2.length, 2);
        assert.equal(plans2[0].offset, 0);
        assert.equal(plans2[0].length, 8_388_608);
        assert.equal(plans2[1].offset, 8_388_608);
        assert.equal(plans2[1].length, 1);

        // 3. Single oversize piece (> 8 MiB, up to 64 MiB) stays intact as its own standalone Range
        const plans3 = planCoalescedRanges([
            { offset: 100, length: 12 * 1024 * 1024, tag: 'huge' },
            { offset: 100 + 12 * 1024 * 1024, length: 1024, tag: 'after_huge' },
        ]);
        assert.equal(plans3.length, 2);
        assert.equal(plans3[0].length, 12 * 1024 * 1024);
        assert.equal(plans3[1].length, 1024);
    });

    it('skips upfront leaf-directory prefetch on v0.2 while preserving it on v0.1 (Adjustment 3)', async () => {
        const restoreWorker = installInProcessCodecWorker();
        try {
            const v01Buf = fs.readFileSync(
                path.resolve(__dirname, '..', 'fixtures', 'real_builder_v01.arrowtiles')
            );
            const v02Buf = fs.readFileSync(
                path.resolve(__dirname, '..', 'fixtures', 'real_builder_v02.arrowtiles')
            );

            // Inject a synthetic non-zero leaf directory region in header bytes 40..55 (offset=20000, len=4096)
            // to prove FastFetchSource never prefetches [20000, 24096) on v0.2!
            function withSyntheticLeafHeader(src: Buffer): Buffer {
                const copy = Buffer.from(src);
                copy.writeBigUInt64LE(20000n, 40); // leafDirectoryOffset
                copy.writeBigUInt64LE(4096n, 48); // leafDirectoryLength
                return copy;
            }

            const patched01 = withSyntheticLeafHeader(v01Buf);
            const patched02 = withSyntheticLeafHeader(v02Buf);

            const v01Calls: [number, number][] = [];
            const client01 = new PMTilesClient(
                {
                    key: 'v01_leaf_test',
                    maxLeafPrefetchBytes: 16 * 1024 * 1024,
                    getBytes: async (off, len) => {
                        v01Calls.push([off, len]);
                        return {
                            data: patched01.buffer.slice(
                                patched01.byteOffset + off,
                                patched01.byteOffset + Math.min(patched01.length, off + len)
                            ) as ArrayBuffer,
                        };
                    },
                },
                [],
                { minX: -1, maxX: 1, minY: -1, maxY: 1 }
            );
            await client01.getHeaderAndMetadata();
            assert.equal(
                v01Calls.some(([o, l]) => o === 20000 && l === 4096),
                true,
                'v0.1 must preserve upfront leaf directory prefetch'
            );
            client01.destroy();

            const v02Calls: [number, number][] = [];
            const client02 = new PMTilesClient(
                {
                    key: 'v02_leaf_test',
                    maxLeafPrefetchBytes: 16 * 1024 * 1024,
                    getBytes: async (off, len) => {
                        v02Calls.push([off, len]);
                        return {
                            data: patched02.buffer.slice(
                                patched02.byteOffset + off,
                                patched02.byteOffset + Math.min(patched02.length, off + len)
                            ) as ArrayBuffer,
                        };
                    },
                },
                [],
                { minX: -1, maxX: 1, minY: -1, maxY: 1 }
            );
            await client02.getHeaderAndMetadata();
            assert.equal(
                v02Calls.some(([o, l]) => o === 20000 && l === 4096),
                false,
                'v0.2 must NOT prefetch entire multi-lane leaf directory up front before Frame 1'
            );
            client02.destroy();
        } finally {
            restoreWorker();
        }
    });

    it('isolates Z=0..2 Tier 0 ahead of Z>=3 Tier 1 (never coalescing across tiers), ref-counts AbortSignals, retries EtagMismatch, and avoids Trap M-4 hover poisoning on real_builder_v02', async () => {
        const restoreWorker = installInProcessCodecWorker();
        try {
            const v02Buf = fs.readFileSync(
                path.resolve(__dirname, '..', 'fixtures', 'real_builder_v02.arrowtiles')
            );

            // Inspect exact physical byte offsets of all pieces in real_builder_v02.arrowtiles
            const decomp = async (ab: ArrayBuffer, comp: Compression): Promise<ArrayBuffer> => {
                const code = comp as number;
                if (comp === Compression.None || code === 1) return ab;
                if (comp === Compression.Gzip || code === 2) {
                    return decompressSync(new Uint8Array(ab)).slice().buffer as ArrayBuffer;
                }
                const out = zlibAny.zstdDecompressSync(new Uint8Array(ab));
                return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength) as ArrayBuffer;
            };
            const rawSrc = {
                getKey: () => 'inspect_v02',
                getBytes: async (off: number, len: number) => ({
                    data: v02Buf.buffer.slice(
                        v02Buf.byteOffset + off,
                        v02Buf.byteOffset + off + len
                    ) as ArrayBuffer,
                }),
            };
            const rawCache = new SharedPromiseCache(128, true, decomp);
            const rawPm = new PMTiles(rawSrc, rawCache, decomp);
            const hdr = await rawPm.getHeader();
            const rootDir = await rawCache.getDirectory(
                rawSrc,
                hdr.rootDirectoryOffset,
                hdr.rootDirectoryLength,
                hdr
            );

            // Boundary between Z<=2 (`tileId <= 20`) and Z>=3 (`tileId >= 21`) inside each lane!
            const z2PieceRanges: { lane: number; start: number; end: number }[] = [];
            const z3PieceRanges: { lane: number; start: number; end: number }[] = [];
            for (const entry of rootDir) {
                if (entry.runLength <= 0) continue;
                const lane = Math.floor(entry.tileId / V02_LANE_STEP);
                const tid = entry.tileId - lane * V02_LANE_STEP;
                const start = hdr.tileDataOffset + entry.offset;
                const end = start + entry.length;
                if (tid <= 20) z2PieceRanges.push({ lane, start, end });
                else z3PieceRanges.push({ lane, start, end });
            }
            assert.ok(z2PieceRanges.length > 0 && z3PieceRanges.length > 0);

            const recordedRanges: { offset: number; length: number }[] = [];
            let injectOneEtagMismatch = false;
            let currentEtag = '"etag-v1"';

            const client = new PMTilesClient(
                {
                    key: 'real_v02_stream',
                    getBytes: async (off, len, signal, etag) => {
                        if (signal?.aborted) {
                            throw new DOMException('Aborted', 'AbortError');
                        }
                        if (injectOneEtagMismatch && etag && off >= hdr.tileDataOffset) {
                            injectOneEtagMismatch = false;
                            currentEtag = '"etag-v2"';
                            throw new EtagMismatch();
                        }
                        recordedRanges.push({ offset: off, length: len });
                        return {
                            data: v02Buf.buffer.slice(
                                v02Buf.byteOffset + off,
                                v02Buf.byteOffset + Math.min(v02Buf.length, off + len)
                            ) as ArrayBuffer,
                            etag: currentEtag,
                        };
                    },
                },
                [],
                { minX: -1, maxX: 1, minY: -1, maxY: 1 }
            );

            const { metadata } = await client.getHeaderAndMetadata();
            const inspected = await client.inspectMetadataInWorker(metadata, metadata.stats);
            assert.ok(inspected.v02Catalog !== null);
            client.configureV02Lanes({
                lanes: inspected.v02Catalog!.lanes,
                columnToLane: inspected.v02Catalog!.columnToLane,
                placeLaneIndex: inspected.v02Catalog!.placeLaneIndex,
                rowIdLaneIndex: inspected.v02Catalog!.rowIdLaneIndex,
                groupsColumnToLane: inspected.v02Catalog!.groupsColumnToLane,
                archiveMaxZoom: hdr.maxZoom,
                rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
            });

            // Request ONLY `sort_val` (`lane 2`) + `xy_u16` (`lane 0`) on Frame 1
            client.setRequestedColumns(['xy_u16', 'sort_val']);
            recordedRanges.length = 0;

            // Request visible tiles up to Z = 3 (includes BOTH Z = 0..2 AND Z = 3 tiles in the same frame!)
            client.getVisibleTiles({ minX: -1, maxX: 1, minY: -1, maxY: 1 }, 3, false, true, true);

            // Wait for all tile loads to complete
            const tDeadline = Date.now() + 5000;
            while ((client as any).loadingTiles.size > 0 && Date.now() < tDeadline) {
                await new Promise((r) => setTimeout(r, 10));
            }
            assert.equal((client as any).loadingTiles.size, 0);
            assert.equal((client as any).activeTiles.size, 19);

            // Adjustment 4 Check 1: ZERO Range requests may overlap both a Z<=2 piece AND a Z>=3 piece,
            // even though Z=2 and Z=3 pieces of the same lane are physically adjacent (< 1 KiB apart)!
            const tileDataRanges = recordedRanges.filter((r) => r.offset >= hdr.tileDataOffset);
            assert.ok(tileDataRanges.length >= 4, 'expected separate Tier 0 and Tier 1 Range batches');

            let lastTier0Idx = -1;
            let firstTier1Idx = Infinity;
            for (let idx = 0; idx < tileDataRanges.length; idx++) {
                const r = tileDataRanges[idx];
                const rStart = r.offset;
                const rEnd = r.offset + r.length;
                const hitsZ2 = z2PieceRanges.some((p) => p.start >= rStart && p.end <= rEnd);
                const hitsZ3 = z3PieceRanges.some((p) => p.start >= rStart && p.end <= rEnd);
                assert.equal(
                    hitsZ2 && hitsZ3,
                    false,
                    `Range [${rStart}, ${rEnd}) illegally coalesced Z<=2 and Z>=3 pieces!`
                );
                // Frame 1 lane isolation: ZERO unused column lanes (1=row_id, 3=val_i16, 4=val_f32, 5=val_f64, 6=cat_group) fetched!
                const allColdPieces = [...z2PieceRanges, ...z3PieceRanges].filter(
                    (p) => p.lane !== 0 && p.lane !== 2
                );
                const hitCold = allColdPieces.some((p) => p.start >= rStart && p.end <= rEnd);
                assert.equal(
                    hitCold,
                    false,
                    `Frame 1 illegally fetched cold/unused lane bytes in [${rStart}, ${rEnd})`
                );

                if (hitsZ2) lastTier0Idx = Math.max(lastTier0Idx, idx);
                if (hitsZ3) firstTier1Idx = Math.min(firstTier1Idx, idx);
            }
            // Adjustment 4 Check 2: All Tier 0 (Z=0..2) Range fetches started strictly BEFORE any Tier 1 (Z>=3) Range fetch!
            assert.ok(
                lastTier0Idx >= 0 && firstTier1Idx < Infinity && lastTier0Idx < firstTier1Idx,
                `Expected Tier 0 Ranges (last=${lastTier0Idx}) before Tier 1 Ranges (first=${firstTier1Idx})`
            );

            // Trap M-4 Check: Hover fetches ONLY row_id (lane 1) — reusing cached place (lane 0) & sort_val (lane 2),
            // and 0 cold columns (val_i16, val_f32, val_f64, cat_group)!
            recordedRanges.length = 0;
            const hoverHit = await client.decodeTileRow(
                0,
                0,
                0,
                0,
                { cat_group: metadata.stats.cat_group.categories },
                undefined,
                { mode: 'hover', columns: ['sort_val'], fallbackXY: { xU16: 123, yU16: 456 } }
            );
            assert.ok(hoverHit !== null);
            assert.equal(typeof hoverHit!.attributes.sort_val, 'number');
            assert.equal('val_i16' in hoverHit!.attributes, false);
            assert.equal('val_f32' in hoverHit!.attributes, false);
            assert.equal(
                recordedRanges.length,
                1,
                'hover should issue exactly 1 Range read for row_id lane only'
            );

            // Subsequent click (`mode: 'full'`) on the EXACT SAME tile & row MUST NOT return poisoned hover cache;
            // it reuses lanes 0, 1, 2 from rawPickPieceCache and fetches ONLY lanes 3, 4, 5, 6 (with EtagMismatch retry tested too!)
            recordedRanges.length = 0;
            injectOneEtagMismatch = true;
            const clickHit = await client.decodeTileRow(
                0,
                0,
                0,
                0,
                { cat_group: metadata.stats.cat_group.categories },
                undefined,
                { mode: 'full' }
            );
            assert.ok(clickHit !== null);
            assert.equal(clickHit!.rowId, hoverHit!.rowId);
            assert.equal('sort_val' in clickHit!.attributes, true);
            assert.equal('val_i16' in clickHit!.attributes, true);
            assert.equal('val_f32' in clickHit!.attributes, true);
            assert.equal('val_f64' in clickHit!.attributes, true);
            assert.equal('cat_group' in clickHit!.attributes, true);

            // Ref-counted AbortSignal test: two concurrent cold-piece requests in one coalesced Range;
            // aborting tile A leaves tile B succeeding!
            (client as any).clearRawPickTileCache(true, false);
            const sigA = new AbortController();
            const sigB = new AbortController();
            const pA = (client as any).fetchSingleV02Piece(
                1,
                zxyToTileId(1, 0, 0),
                3,
                '1/0/0',
                100,
                sigA.signal,
                false,
                false
            );
            const pB = (client as any).fetchSingleV02Piece(
                1,
                zxyToTileId(1, 0, 1),
                3,
                '1/0/1',
                100,
                sigB.signal,
                false,
                false
            );
            sigA.abort();
            await assert.rejects(pA, /Abort/i);
            const bufB = await pB;
            assert.ok(bufB instanceof ArrayBuffer && bufB.byteLength > 0);

            client.destroy();
        } finally {
            restoreWorker();
        }
    });

    it('opens small_unknown_{first,middle,last} via DatasetSession with 1 warning per file and 0 byte requests to unknown lanes across load, hover, and click', async () => {
        const restoreWorker = installInProcessCodecWorker();
        const warnings: string[] = [];
        const origWarn = console.warn;
        console.warn = (...args: any[]) => {
            warnings.push(args.map(String).join(' '));
        };
        try {
            const { DatasetSession } = await import('../../src/lib/DatasetSession.ts');
            const { PMTiles, SharedPromiseCache, Compression } = await import('pmtiles');

            for (const file of [
                'tests/fixtures/small_unknown_first.arrowtiles',
                'tests/fixtures/small_unknown_middle.arrowtiles',
                'tests/fixtures/small_unknown_last.arrowtiles',
            ]) {
                warnings.length = 0;
                const rawBytes = fs.readFileSync(path.resolve(process.cwd(), file));
                const ab = rawBytes.buffer.slice(
                    rawBytes.byteOffset,
                    rawBytes.byteOffset + rawBytes.byteLength
                ) as ArrayBuffer;

                // Locate exact byte intervals of unknown lanes in the PMTiles directory
                const probeSrc = {
                    getKey: () => `probe_${file}`,
                    getBytes: async (o: number, l: number) => ({ data: ab.slice(o, o + l) }),
                };
                const probeDecomp = async (b: ArrayBuffer, c: any): Promise<ArrayBuffer> => {
                    if (c === Compression.None || (c as number) === 1) return b;
                    if (c === Compression.Gzip || (c as number) === 2) {
                        const out = zlib.gunzipSync(new Uint8Array(b));
                        return out.buffer.slice(
                            out.byteOffset,
                            out.byteOffset + out.byteLength
                        ) as ArrayBuffer;
                    }
                    const out = zlibAny.zstdDecompressSync(new Uint8Array(b));
                    return out.buffer.slice(
                        out.byteOffset,
                        out.byteOffset + out.byteLength
                    ) as ArrayBuffer;
                };
                const probeCache = new SharedPromiseCache(128, true, probeDecomp);
                const probePm = new PMTiles(probeSrc, probeCache, probeDecomp);
                const hdr = await probePm.getHeader();
                const meta: any = await probePm.getMetadata();
                const rootDir = await probeCache.getDirectory(
                    probeSrc,
                    hdr.rootDirectoryOffset,
                    hdr.rootDirectoryLength,
                    hdr
                );
                const unknownLaneSet = new Set<number>(
                    meta.lanes
                        .map((l: any, i: number) =>
                            l.kind !== 'columns' && l.kind !== 'area' && l.kind !== 'groups'
                                ? i
                                : -1
                        )
                        .filter((i: number) => i >= 0)
                );
                assert.equal(unknownLaneSet.size, 2);
                const forbiddenSpans = rootDir
                    .filter(
                        (e) =>
                            e.runLength > 0 &&
                            unknownLaneSet.has(Math.floor(e.tileId / V02_LANE_STEP))
                    )
                    .map((e) => ({
                        start: hdr.tileDataOffset + e.offset,
                        end: hdr.tileDataOffset + e.offset + e.length,
                    }));
                assert.ok(forbiddenSpans.length >= 2);

                const requestedSpans: { start: number; end: number }[] = [];
                const session = await DatasetSession.open(
                    {
                        key: `sess_${file}`,
                        getBytes: async (offset, length) => {
                            requestedSpans.push({ start: offset, end: offset + length });
                            return { data: ab.slice(offset, offset + length) };
                        },
                    },
                    { maxTileCache: 1500 }
                );

                // Exactly ONE console.warn per file naming both skipped lanes
                assert.equal(warnings.length, 1, `expected 1 warning for ${file}, got ${warnings.length}`);
                assert.match(warnings[0], /links/);
                assert.match(warnings[0], /bare/);

                const firstField = session.summary.schemaFields[0];
                session.setRequestedColumns(['xy_u16', firstField]);
                const frustum = { minX: -10, maxX: 10, minY: -10, maxY: 10 };
                const deadline = Date.now() + 8000;
                for (let z = 0; z <= session.archiveMaxZoom; z++) {
                    session.getVisibleTiles(frustum, z, false, true, true);
                    while (
                        (session.tileClient as any).loadingTiles.size > 0 &&
                        Date.now() < deadline
                    ) {
                        await new Promise((r) => setTimeout(r, 5));
                    }
                }
                assert.equal((session.tileClient as any).activeTiles.size, 80);

                // Hover and full click decodes must also touch 0 unknown-lane bytes
                const hoverHit = await session.decodeTileRow(0, 0, 0, 0, session.summary.categories, undefined, {
                    mode: 'hover',
                    columns: [firstField],
                    fallbackXY: { xU16: 32768, yU16: 32768 },
                });
                assert.ok(hoverHit !== null);
                const clickHit = await session.decodeTileRow(0, 0, 0, 0, session.summary.categories, undefined, {
                    mode: 'full',
                });
                assert.ok(clickHit !== null);

                // Direct fetchSingleV02Piece on an unknown lane is explicitly rejected
                for (const unkIdx of unknownLaneSet) {
                    await assert.rejects(
                        session.tileClient.fetchSingleV02Piece(0, 0, unkIdx, '0/0/0', 1, undefined, false, false),
                        /unknown/i
                    );
                }

                // Verify ZERO tile/piece Range requests overlap any unknown lane piece
                // (excluding pmtiles's fixed [0, 16384) header+root-dir boot read on <16 KiB headers)!
                for (const req of requestedSpans) {
                    if (req.start === 0 && req.end === 16384) continue;
                    for (const bad of forbiddenSpans) {
                        const overlaps = req.start < bad.end && bad.start < req.end;
                        assert.equal(
                            overlaps,
                            false,
                            `${file}: Range [${req.start}, ${req.end}) overlapped unknown lane [${bad.start}, ${bad.end})`
                        );
                    }
                }

                session.destroy();
            }
        } finally {
            console.warn = origWarn;
            restoreWorker();
        }
    });

    it('appends missing column lanes blink-free (0 onTileUnloaded, 0 place re-downloads, Z<=2 before Z>=3), lazily indexes row_id on setRowIdFilter, and decodes getCategoryCounts groups lane on real_builder_v02', async () => {
        const restoreWorker = installInProcessCodecWorker();
        try {
            const { DatasetSession } = await import('../../src/lib/DatasetSession.ts');
            const v02Bytes = fs.readFileSync(
                path.resolve(__dirname, '..', 'fixtures', 'real_builder_v02.arrowtiles')
            );
            const v02Ab = v02Bytes.buffer.slice(
                v02Bytes.byteOffset,
                v02Bytes.byteOffset + v02Bytes.byteLength
            ) as ArrayBuffer;

            // Map every physical byte span in real_builder_v02.arrowtiles to (lane, zTier)
            const probeDecomp = async (ab: ArrayBuffer, comp: Compression): Promise<ArrayBuffer> => {
                const code = comp as number;
                if (comp === Compression.None || code === 1) return ab;
                if (comp === Compression.Gzip || code === 2) {
                    return decompressSync(new Uint8Array(ab)).slice().buffer as ArrayBuffer;
                }
                const out = zlibAny.zstdDecompressSync(new Uint8Array(ab));
                return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength) as ArrayBuffer;
            };
            const probeSrc = {
                getKey: () => 'probe_commit13_v02',
                getBytes: async (o: number, l: number) => ({ data: v02Ab.slice(o, o + l) }),
            };
            const probeCache = new SharedPromiseCache(128, true, probeDecomp);
            const probePm = new PMTiles(probeSrc, probeCache, probeDecomp);
            const hdr = await probePm.getHeader();
            const meta: any = await probePm.getMetadata();
            const rootDir = await probeCache.getDirectory(
                probeSrc,
                hdr.rootDirectoryOffset,
                hdr.rootDirectoryLength,
                hdr
            );
            const pieceSpans = rootDir
                .filter((e) => e.runLength > 0)
                .map((e) => {
                    const lane = Math.floor(e.tileId / V02_LANE_STEP);
                    const tid = e.tileId - lane * V02_LANE_STEP;
                    return {
                        lane,
                        laneName: meta.lanes[lane]?.name ?? `lane_${lane}`,
                        tid,
                        isTier0: tid <= 20,
                        start: hdr.tileDataOffset + e.offset,
                        end: hdr.tileDataOffset + e.offset + e.length,
                    };
                });

            let unloadedCount = 0;
            const recordedRanges: { start: number; end: number }[] = [];
            const session = await DatasetSession.open(
                {
                    key: 'commit13_v02_stream',
                    getBytes: async (off, len) => {
                        recordedRanges.push({ start: off, end: off + len });
                        return { data: v02Ab.slice(off, off + len) };
                    },
                },
                {
                    keepColumns: ['val_f32'],
                    onTileUnloaded: () => {
                        unloadedCount++;
                    },
                }
            );

            // 1. Frame 1 requests ONLY `xy_u16` (`place`) + `sort_val` (`0` keepColumns `val_f32` downloads!)
            const valF32Lane = session.v02Catalog!.columnToLane['val_f32'];
            const placeLane = session.v02Catalog!.placeLaneIndex;
            const rowIdLane = session.v02Catalog!.rowIdLaneIndex;
            const sortValLane = session.v02Catalog!.columnToLane['sort_val'];

            recordedRanges.length = 0;
            session.setRequestedColumns(['xy_u16', 'sort_val']);
            const frustum = { minX: -10, maxX: 10, minY: -10, maxY: 10 };
            session.getVisibleTiles(frustum, 3, false, true, true);
            const deadline = Date.now() + 5000;
            while ((session.tileClient as any).loadingTiles.size > 0 && Date.now() < deadline) {
                await new Promise((r) => setTimeout(r, 5));
            }
            assert.equal((session.tileClient as any).activeTiles.size, 19);
            for (const tile of (session.tileClient as any).activeTiles.values()) {
                session.releaseTileCpuBuffers(tile);
            }

            const overlapsLane = (r: { start: number; end: number }, targetLane: number) =>
                pieceSpans.some(
                    (p) => p.lane === targetLane && r.start < p.end && p.start < r.end
                );
            assert.equal(
                recordedRanges.some((r) => overlapsLane(r, valF32Lane)),
                false,
                'keepColumns must NOT download val_f32 on Frame 1'
            );
            assert.equal(
                recordedRanges.some((r) => overlapsLane(r, rowIdLane)),
                false,
                'row_id lane must NOT download on Frame 1 when no row_id filter/index is active'
            );

            // 2. Blink-free incremental column append (`setRequestedColumns(['xy_u16', 'val_f32'])`):
            // - 0 tiles unloaded
            // - 0 `place` or `sort_val` bytes re-downloaded
            // - ONLY `val_f32` lane bytes downloaded, with Z<=2 Tier 0 strictly before Z>=3 Tier 1!
            recordedRanges.length = 0;
            session.setRequestedColumns(['xy_u16', 'val_f32']);
            while (session.hasInflightColumnAppends && Date.now() < deadline) {
                await new Promise((r) => setTimeout(r, 5));
            }
            assert.equal(unloadedCount, 0, 'column append on v0.2 must NEVER unload active tiles');
            assert.ok(recordedRanges.length >= 2);

            let lastTier0 = -1;
            let firstTier1 = Infinity;
            for (let i = 0; i < recordedRanges.length; i++) {
                const r = recordedRanges[i];
                assert.equal(overlapsLane(r, placeLane), false, 'must NOT re-download place lane');
                assert.equal(overlapsLane(r, sortValLane), false, 'must NOT re-download sort_val lane');
                assert.equal(overlapsLane(r, valF32Lane), true, 'must download missing val_f32 lane');
                const hitT0 = pieceSpans.some(
                    (p) => p.lane === valF32Lane && p.isTier0 && r.start < p.end && p.start < r.end
                );
                const hitT1 = pieceSpans.some(
                    (p) => p.lane === valF32Lane && !p.isTier0 && r.start < p.end && p.start < r.end
                );
                assert.equal(hitT0 && hitT1, false, 'Tier 0 and Tier 1 appends must never coalesce');
                if (hitT0) lastTier0 = Math.max(lastTier0, i);
                if (hitT1) firstTier1 = Math.min(firstTier1, i);
            }
            assert.ok(lastTier0 >= 0 && firstTier1 < Infinity && lastTier0 < firstTier1);

            for (const tile of (session.tileClient as any).activeTiles.values()) {
                assert.equal(tile.needsColumnAppend, true);
                assert.ok(tile.appendedColumns?.val_f32 instanceof ArrayBuffer);
                session.releaseTileCpuBuffers(tile);
                tile.needsColumnAppend = false;
            }

            // Switching back to a resident column (`sort_val`) and back to `val_f32` downloads 0 bytes!
            recordedRanges.length = 0;
            session.setRequestedColumns(['xy_u16', 'sort_val']);
            session.setRequestedColumns(['xy_u16', 'val_f32']);
            await new Promise((r) => setTimeout(r, 15));
            assert.equal(recordedRanges.length, 0, 'switching among resident columns must fetch 0 bytes');

            // 3. Lazy on-demand `row_id` indexing when `setRowIdFilter` is called after Frame 1 (`Trap M-1`)
            const sampleHit0 = await session.decodeTileRow(
                0,
                0,
                0,
                0,
                session.summary.categories,
                undefined,
                { mode: 'hover', columns: ['val_f32'], fallbackXY: { xU16: 100, yU16: 100 } }
            );
            assert.ok(sampleHit0 !== null);
            const targetId = sampleHit0!.rowIdBigInt ?? BigInt(sampleHit0!.rowId);
            // Clear pick cache so setRowIdFilter proves it fetches row_id across all 19 tiles on demand
            session.tileClient.clearRawPickTileCache(true, false);
            recordedRanges.length = 0;
            const filtRes = await session.setRowIdFilter([targetId], new BigUint64Array([targetId, 999999999n]));
            assert.equal(filtRes.hasEffectiveMask, true);
            assert.equal(filtRes.inputRowCount, 1);
            assert.deepEqual(Array.from(filtRes.probeMatches ?? []), [1, 0]);
            assert.equal(filtRes.masks.size, 19);
            assert.equal(
                recordedRanges.some((r) => overlapsLane(r, rowIdLane)),
                true,
                'setRowIdFilter must lazily fetch row_id lane on demand'
            );
            // Count total set bits across all 19 tile masks: must equal 1 (unique row_id in pyramid!)
            let setBits = 0;
            for (const slices of filtRes.masks.values()) {
                for (const s of slices) {
                    const u32 = new Uint32Array(s);
                    for (let w = 0; w < u32.length; w++) {
                        let v = u32[w];
                        while (v) {
                            v &= v - 1;
                            setBits++;
                        }
                    }
                }
            }
            assert.equal(setBits, 1, 'exact 1 row across all 19 tiles must match target row_id');

            // 4. Adjustment 2: `getCategoryCounts('cat_group')` returns whole-table stats.counts AND
            // off-main-thread decoded per-loaded-tile `"groups"` own-row counts (with 0 tile skipping!)
            const catCounts = await session.getCategoryCounts('cat_group');
            assert.ok(catCounts !== null);
            assert.equal(catCounts!.hasGroupsLane, true);
            assert.ok(Array.isArray(catCounts!.totalCounts));
            assert.ok(Array.isArray(catCounts!.loadedCounts));
            assert.equal(catCounts!.loadedTiles?.length, 19);
            // Because all 19 tiles of the 240-row archive are loaded, loadedCounts MUST equal totalCounts!
            assert.deepEqual(catCounts!.loadedCounts, catCounts!.totalCounts);
            assert.equal(catCounts!.loadedNullCount, catCounts!.totalNullCount);
            const sumCounts =
                catCounts!.loadedCounts!.reduce((a, b) => a + b, 0) +
                (catCounts!.loadedNullCount ?? 0);
            assert.equal(sumCounts, 240);

            // Second call hits warm cached groups table in worker with 0 additional network Range fetches!
            recordedRanges.length = 0;
            const catCountsWarm = await session.getCategoryCounts('cat_group');
            assert.deepEqual(catCountsWarm, catCounts);
            assert.equal(recordedRanges.length, 0);

            // Non-existent / non-categorical column returns null cleanly
            assert.equal(await session.getCategoryCounts('val_f32'), null);
            assert.equal(await session.getCategoryCounts('does_not_exist'), null);
            session.destroy();

            // v0.1 fallback check: `real_builder_v01.arrowtiles` has no groups lane -> hasGroupsLane === false
            const v01Bytes = fs.readFileSync(
                path.resolve(__dirname, '..', 'fixtures', 'real_builder_v01.arrowtiles')
            );
            const v01Ab = v01Bytes.buffer.slice(
                v01Bytes.byteOffset,
                v01Bytes.byteOffset + v01Bytes.byteLength
            ) as ArrayBuffer;
            const sess01 = await DatasetSession.open({
                key: 'commit13_v01_fallback',
                getBytes: async (o, l) => ({ data: v01Ab.slice(o, o + l) }),
            });
            const counts01 = await sess01.getCategoryCounts('cat_group');
            assert.ok(counts01 !== null);
            assert.equal(counts01!.hasGroupsLane, false);
            assert.equal(counts01!.loadedCounts, null);
            assert.equal(counts01!.loadedTiles, null);
            sess01.destroy();
        } finally {
            restoreWorker();
        }
    });

    it('bounds persistent EtagMismatch on getBytes to 1 retry (2 attempts total), exercises true mid-flight coalesced AbortSignal ref-counting, and cleans evicted multi-column lane appends', async () => {
        const restoreWorker = installInProcessCodecWorker();
        try {
            const v02Buf = fs.readFileSync(
                path.resolve(__dirname, '..', 'fixtures', 'real_builder_v02.arrowtiles')
            );
            const decomp = async (ab: ArrayBuffer, comp: Compression): Promise<ArrayBuffer> => {
                const code = comp as number;
                if (comp === Compression.None || code === 1) return ab;
                if (comp === Compression.Gzip || code === 2) {
                    return decompressSync(new Uint8Array(ab)).slice().buffer as ArrayBuffer;
                }
                const out = zlibAny.zstdDecompressSync(new Uint8Array(ab));
                return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength) as ArrayBuffer;
            };
            const hdrPm = new PMTiles(
                {
                    getKey: () => 'hdr_only',
                    getBytes: async (o, l) => ({
                        data: v02Buf.buffer.slice(
                            v02Buf.byteOffset + o,
                            v02Buf.byteOffset + o + l
                        ) as ArrayBuffer,
                    }),
                },
                new SharedPromiseCache(32, true, decomp),
                decomp
            );
            const hdr = await hdrPm.getHeader();
            const meta: any = await hdrPm.getMetadata();

            // 1. Persistent EtagMismatch on tile data Range read MUST stop after 1 retry (2 attempts, never infinite recursion!)
            let persistentEtagAttempts = 0;
            const etagClient = new PMTilesClient(
                {
                    key: 'persistent_etag_test',
                    getBytes: async (off, len, _signal, etag) => {
                        if (etag && off >= hdr.tileDataOffset) {
                            persistentEtagAttempts++;
                            throw new EtagMismatch();
                        }
                        return {
                            data: v02Buf.buffer.slice(
                                v02Buf.byteOffset + off,
                                v02Buf.byteOffset + Math.min(v02Buf.length, off + len)
                            ) as ArrayBuffer,
                            etag: `"etag-${persistentEtagAttempts}"`,
                        };
                    },
                },
                [],
                { minX: -1, maxX: 1, minY: -1, maxY: 1 }
            );
            await etagClient.getHeaderAndMetadata();
            const insp = await etagClient.inspectMetadataInWorker(meta, meta.stats);
            etagClient.configureV02Lanes({
                lanes: insp.v02Catalog!.lanes,
                columnToLane: insp.v02Catalog!.columnToLane,
                placeLaneIndex: insp.v02Catalog!.placeLaneIndex,
                rowIdLaneIndex: insp.v02Catalog!.rowIdLaneIndex,
                groupsColumnToLane: insp.v02Catalog!.groupsColumnToLane,
                archiveMaxZoom: hdr.maxZoom,
                rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
            });
            await assert.rejects(
                etagClient.fetchSingleV02Piece(0, 0, 2, '0/0/0', 100, undefined, false, false)
            );
            assert.equal(
                persistentEtagAttempts,
                2,
                'persistent EtagMismatch must execute initial attempt + exactly 1 retry (2 total)'
            );
            etagClient.destroy();

            // 2. True mid-flight coalesced Range AbortSignal ref-counting:
            // Pause inside getBytes AFTER coalescing pA + pB into 1 shared Range request!
            let holdRelease: () => void = () => {};
            let hitInFlightResolve: ((sig: AbortSignal | undefined) => void) | null = null;
            const makeMidFlightPromise = () =>
                new Promise<AbortSignal | undefined>((r) => {
                    hitInFlightResolve = r;
                });

            let rangeCallCount = 0;
            const midClient = new PMTilesClient(
                {
                    key: 'midflight_abort_test',
                    getBytes: async (off, len, signal) => {
                        if (off >= hdr.tileDataOffset) {
                            rangeCallCount++;
                            if (hitInFlightResolve) {
                                const notify = hitInFlightResolve;
                                hitInFlightResolve = null;
                                await new Promise<void>((r) => {
                                    holdRelease = r;
                                    notify(signal);
                                });
                            }
                            if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
                        }
                        return {
                            data: v02Buf.buffer.slice(
                                v02Buf.byteOffset + off,
                                v02Buf.byteOffset + Math.min(v02Buf.length, off + len)
                            ) as ArrayBuffer,
                        };
                    },
                },
                [],
                { minX: -1, maxX: 1, minY: -1, maxY: 1 }
            );
            await midClient.getHeaderAndMetadata();
            midClient.configureV02Lanes({
                lanes: insp.v02Catalog!.lanes,
                columnToLane: insp.v02Catalog!.columnToLane,
                placeLaneIndex: insp.v02Catalog!.placeLaneIndex,
                rowIdLaneIndex: insp.v02Catalog!.rowIdLaneIndex,
                groupsColumnToLane: insp.v02Catalog!.groupsColumnToLane,
                archiveMaxZoom: hdr.maxZoom,
                rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
            });

            // 2a. Aborting 1 of 2 subscribers MID-FLIGHT keeps shared Range signal unaborted and resolves sibling!
            let inFlightSigP = makeMidFlightPromise();
            const sigA = new AbortController();
            const sigB = new AbortController();
            const pA = midClient.fetchSingleV02Piece(1, zxyToTileId(1, 0, 0), 3, '1/0/0', 100, sigA.signal, false, false);
            const pB = midClient.fetchSingleV02Piece(1, zxyToTileId(1, 0, 1), 3, '1/0/1', 100, sigB.signal, false, false);
            const sharedSig1 = await inFlightSigP;
            assert.equal(rangeCallCount, 1, '1/0/0 and 1/0/1 in lane 3 must coalesce into 1 Range call');
            assert.equal(sharedSig1?.aborted, false);
            sigA.abort();
            await new Promise((r) => setTimeout(r, 5));
            assert.equal(
                sharedSig1?.aborted,
                false,
                'aborting 1 of 2 coalesced subscribers mid-flight must NOT abort shared Range fetch'
            );
            holdRelease();
            await assert.rejects(pA, /Abort/i);
            const resB = await pB;
            assert.ok(resB instanceof ArrayBuffer && resB.byteLength > 0);

            // 2b. Aborting ALL subscribers MID-FLIGHT immediately aborts shared Range signal!
            inFlightSigP = makeMidFlightPromise();
            const sigC = new AbortController();
            const sigD = new AbortController();
            const pC = midClient.fetchSingleV02Piece(1, zxyToTileId(1, 0, 0), 4, '1/0/0', 100, sigC.signal, false, false);
            const pD = midClient.fetchSingleV02Piece(1, zxyToTileId(1, 0, 1), 4, '1/0/1', 100, sigD.signal, false, false);
            const sharedSig2 = await inFlightSigP;
            sigC.abort();
            sigD.abort();
            await new Promise((r) => setTimeout(r, 5));
            assert.equal(
                sharedSig2?.aborted,
                true,
                'aborting all coalesced subscribers mid-flight MUST abort shared Range fetch'
            );
            holdRelease();
            await assert.rejects(pC, /Abort/i);
            await assert.rejects(pD, /Abort/i);

            // 3. Multi-column lane + dropEvictedTileColumn cleans unuploaded appendedColumns cleanly
            // Bundle `sort_val` and `sibling_alias` onto lane 2 (`pickCache` re-extracts with 0 network reads)
            const multiLaneMap = { ...insp.v02Catalog!.columnToLane, sibling_alias: 2 };
            midClient.configureV02Lanes({
                lanes: insp.v02Catalog!.lanes,
                columnToLane: multiLaneMap,
                placeLaneIndex: insp.v02Catalog!.placeLaneIndex,
                rowIdLaneIndex: insp.v02Catalog!.rowIdLaneIndex,
                groupsColumnToLane: insp.v02Catalog!.groupsColumnToLane,
                archiveMaxZoom: hdr.maxZoom,
                rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
            });
            midClient.setRequestedColumns(['xy_u16', 'sort_val']);
            midClient.getVisibleTiles({ minX: -1, maxX: 1, minY: -1, maxY: 1 }, 0, false, true, true);
            const dl = Date.now() + 3000;
            while ((midClient as any).loadingTiles.size > 0 && Date.now() < dl) {
                await new Promise((r) => setTimeout(r, 5));
            }
            const rootTile = (midClient as any).activeTiles.get('0/0/0');
            assert.ok(rootTile);
            midClient.releaseTileCpuBuffers(rootTile);
            const callsBeforeSibling = rangeCallCount;
            // Requesting `sibling_alias` (mapped to already-cached lane 2!) issues 0 network Range calls
            midClient.setRequestedColumns(['xy_u16', 'sort_val', 'sibling_alias']);
            while (midClient.hasInflightColumnAppends && Date.now() < dl) {
                await new Promise((r) => setTimeout(r, 5));
            }
            assert.equal(rangeCallCount, callsBeforeSibling, 'multi-column lane must reuse pickCache with 0 Range reads');
            assert.ok(rootTile.appendedColumns?.sibling_alias instanceof ArrayBuffer);
            // Evicting unuploaded `sibling_alias` drops both `tileCols` entry AND dangling `appendedColumns`!
            midClient.dropEvictedTileColumn('0/0/0', 'sibling_alias');
            assert.equal((midClient as any).tileCols.get('0/0/0').has('sibling_alias'), false);
            assert.equal(rootTile.appendedColumns, undefined);
            assert.equal(rootTile.needsColumnAppend, false);

            midClient.destroy();
        } finally {
            restoreWorker();
        }
    });

    it('skips Frame-1 row_id downloads on v0.2 even with retainRowIds=true, upgrades row_id-only indexes with categories on setRowIdFilter, and prevents double-counting on concurrent selection calls in v0.1 and v0.2', async () => {
        const restoreWorker = installInProcessCodecWorker();
        try {
            const { DatasetSession } = await import('../../src/lib/DatasetSession.ts');
            const v01Buf = fs.readFileSync(
                path.resolve(__dirname, '..', 'fixtures', 'real_builder_v01.arrowtiles')
            );
            const v02Buf = fs.readFileSync(
                path.resolve(__dirname, '..', 'fixtures', 'real_builder_v02.arrowtiles')
            );
            const v01Ab = v01Buf.buffer.slice(
                v01Buf.byteOffset,
                v01Buf.byteOffset + v01Buf.byteLength
            ) as ArrayBuffer;
            const v02Ab = v02Buf.buffer.slice(
                v02Buf.byteOffset,
                v02Buf.byteOffset + v02Buf.byteLength
            ) as ArrayBuffer;

            // Locate v0.2 row_id lane byte spans so we can prove Frame 1 downloads 0 row_id bytes!
            const decomp = async (ab: ArrayBuffer, comp: Compression): Promise<ArrayBuffer> => {
                const code = comp as number;
                if (comp === Compression.None || code === 1) return ab;
                if (comp === Compression.Gzip || code === 2) {
                    return decompressSync(new Uint8Array(ab)).slice().buffer as ArrayBuffer;
                }
                const out = zlibAny.zstdDecompressSync(new Uint8Array(ab));
                return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength) as ArrayBuffer;
            };
            const pm = new PMTiles(
                { getKey: () => 'v02_dir_inspect', getBytes: async (o, l) => ({ data: v02Ab.slice(o, o + l) }) },
                new SharedPromiseCache(64, true, decomp),
                decomp
            );
            const hdr = await pm.getHeader();
            const meta: any = await pm.getMetadata();
            const rowIdLaneIdx = meta.lanes.findIndex(
                (l: any) => l.kind === 'columns' && l.name === 'row_id'
            );
            assert.ok(rowIdLaneIdx >= 0);
            const cache = new SharedPromiseCache(64, true, decomp);
            const rowIdSpans: { start: number; end: number }[] = [];
            const walk = async (off: number, len: number) => {
                if (!len || len <= 0) return;
                const entries = await cache.getDirectory(
                    { getKey: () => 'v02_dir_inspect', getBytes: async (o, l) => ({ data: v02Ab.slice(o, o + l) }) },
                    off,
                    len,
                    hdr
                );
                for (const e of entries) {
                    if (e.runLength > 0) {
                        const lane = Math.floor(e.tileId / V02_LANE_STEP);
                        if (lane === rowIdLaneIdx) {
                            rowIdSpans.push({
                                start: hdr.tileDataOffset + e.offset,
                                end: hdr.tileDataOffset + e.offset + e.length,
                            });
                        }
                    } else {
                        await walk(hdr.leafDirectoryOffset + e.offset, e.length);
                    }
                }
            };
            await walk(hdr.rootDirectoryOffset, hdr.rootDirectoryLength);
            assert.ok(rowIdSpans.length > 0);
            const touchesRowId = (reqs: { start: number; end: number }[]) =>
                reqs.some((r) => rowIdSpans.some((s) => r.start < s.end && s.start < r.end));

            const waitLoaded = async (
                sess: Awaited<ReturnType<typeof DatasetSession.open>>,
                z: number
            ) => {
                const box = sess.summary.rootBounds;
                sess.getVisibleTiles(box, z, false, true, true);
                const deadline = Date.now() + 3000;
                while ((sess.tileClient as any).loadingTiles.size > 0 && Date.now() < deadline) {
                    await new Promise((r) => setTimeout(r, 5));
                }
                return sess.getVisibleTiles(box, z, false, true, true);
            };

            const collectActiveCatCodes = (catBitsets: Map<string, Record<string, Uint32Array>>) => {
                const out: Record<string, number[]> = {};
                for (const tileMap of catBitsets.values()) {
                    for (const [col, words] of Object.entries(tileMap)) {
                        const set = new Set<number>(out[col] ?? []);
                        for (let wIdx = 0; wIdx < words.length; wIdx++) {
                            let w = words[wIdx];
                            while (w !== 0) {
                                const lsb = w & -w;
                                set.add((wIdx << 5) + (31 - Math.clz32(lsb)));
                                w ^= lsb;
                            }
                        }
                        out[col] = Array.from(set).sort((a, b) => a - b);
                    }
                }
                return out;
            };

            // Pick a deterministic subset of row_ids across all loaded tiles (`Z=0..3` = all 240 rows!)
            const refV01 = await DatasetSession.open({
                key: 'ref_v01_cats',
                getBytes: async (o, l) => ({ data: v01Ab.slice(o, o + l) }),
            });
            refV01.setRequestedColumns(['xy_u16', 'val_f32']);
            const allV01Tiles = await waitLoaded(refV01, 3);
            const expectedTotalRows = allV01Tiles.reduce(
                (sum: number, t: { numRows: number }) => sum + t.numRows,
                0
            );
            assert.equal(expectedTotalRows, 240);
            const db = refV01.summary.dataBounds!;
            const fullRect = {
                minX: db.min_x - 1,
                maxX: db.max_x + 1,
                minY: db.min_y - 1,
                maxY: db.max_y + 1,
            };
            // Item 4 on v0.1: Two concurrent selection calls at once on cold unindexed tiles + a 3rd call after!
            const [v01SelA, v01SelB] = await Promise.all([
                refV01.queryLoadedSpatialSelection({ rect: fullRect, effectiveFlipY: false }),
                refV01.queryLoadedSpatialSelection({ rect: fullRect, effectiveFlipY: false }),
            ]);
            const v01SelAfter = await refV01.queryLoadedSpatialSelection({
                rect: fullRect,
                effectiveFlipY: false,
            });
            assert.equal(v01SelA.totalMatched, 240, 'v0.1 concurrent selection A must not double-count');
            assert.equal(v01SelB.totalMatched, 240, 'v0.1 concurrent selection B must not double-count');
            assert.equal(v01SelAfter.totalMatched, 240, 'v0.1 subsequent selection must remain exact');
            assert.equal(new Set(v01SelA.rowIds).size, 240);

            const filterIds = v01SelA.rowIds.filter((_, idx) => idx % 3 === 0);
            const v01Filt = await refV01.setRowIdFilter(filterIds);
            const expectedCats = collectActiveCatCodes(v01Filt.catBitsets);
            assert.ok((expectedCats.cat_group?.length ?? 0) > 0);
            refV01.destroy();

            // Item 3A: v0.2 with `setRetainRowIds(true)` ON FROM THE START (`pydeepgraph` path):
            // 1) First picture downloads ZERO row_id bytes!
            // 2) After zooming to deeper tiles, `setRowIdFilter(filterIds)` produces exact v0.1 categories!
            const reqsStartOn: { start: number; end: number }[] = [];
            const v02StartOn = await DatasetSession.open({
                key: 'v02_retain_start_on',
                getBytes: async (o, l) => {
                    reqsStartOn.push({ start: o, end: o + l });
                    return { data: v02Ab.slice(o, o + l) };
                },
            });
            v02StartOn.setRetainRowIds(true);
            v02StartOn.setRequestedColumns(['xy_u16', 'val_f32']); // numeric column only (no cat_group!)
            reqsStartOn.length = 0;
            await waitLoaded(v02StartOn, 1);
            assert.equal(
                touchesRowId(reqsStartOn),
                false,
                'First picture on v0.2 must download ZERO row_id bytes even when retainRowIds is on from the start'
            );
            await waitLoaded(v02StartOn, 3);
            assert.equal(touchesRowId(reqsStartOn), false);

            const v02FiltStartOn = await v02StartOn.setRowIdFilter(filterIds);
            assert.deepEqual(
                collectActiveCatCodes(v02FiltStartOn.catBitsets),
                expectedCats,
                'v0.2 with row index on from start must match v0.1 categories identically'
            );
            v02StartOn.destroy();

            // Item 3B + Item 4 on v0.2: `retainRowIds` OFF at start, switched on first by TWO concurrent
            // spatial selection calls at Z=1 (indexing Z=0..1 tiles WITHOUT categories), then zoomed to Z=2,
            // then `setRowIdFilter(filterIds)` upgrades Z=0..1 indexes and indexes Z=2 with categories!
            const v02Later = await DatasetSession.open({
                key: 'v02_retain_switched_later',
                getBytes: async (o, l) => ({ data: v02Ab.slice(o, o + l) }),
            });
            v02Later.setRequestedColumns(['xy_u16', 'val_f32']);
            const z1Tiles = await waitLoaded(v02Later, 1);
            const expectedZ1Rows = z1Tiles.reduce(
                (sum: number, t: { numRows: number }) => sum + t.numRows,
                0
            );

            const [v02Sel1, v02Sel2] = await Promise.all([
                v02Later.queryLoadedSpatialSelection({ rect: fullRect, effectiveFlipY: false }),
                v02Later.queryLoadedSpatialSelection({ rect: fullRect, effectiveFlipY: false }),
            ]);
            const v02Sel3 = await v02Later.queryLoadedSpatialSelection({
                rect: fullRect,
                effectiveFlipY: false,
            });
            assert.equal(v02Sel1.totalMatched, expectedZ1Rows, 'v0.2 concurrent selection 1 must not double-count');
            assert.equal(v02Sel2.totalMatched, expectedZ1Rows, 'v0.2 concurrent selection 2 must not double-count');
            assert.equal(v02Sel3.totalMatched, expectedZ1Rows, 'v0.2 subsequent selection must remain exact');
            assert.equal(new Set(v02Sel1.rowIds).size, expectedZ1Rows);

            // Zoom to Z=3 to load remaining tiles, then run `queryLoadedSpatialSelection` AND `setRowIdFilter`
            // CONCURRENTLY to prove single-owner `tileIndexWorker` upgrade never double-counts across workers!
            await waitLoaded(v02Later, 3);
            const [v02SelDuringUpgrade, v02FiltLater] = await Promise.all([
                v02Later.queryLoadedSpatialSelection({ rect: fullRect, effectiveFlipY: false }),
                v02Later.setRowIdFilter(filterIds),
            ]);
            assert.equal(
                v02SelDuringUpgrade.totalMatched,
                240,
                'concurrent selection during category-index upgrade must never double-count across workers'
            );
            assert.equal(new Set(v02SelDuringUpgrade.rowIds).size, 240);
            assert.deepEqual(
                collectActiveCatCodes(v02FiltLater.catBitsets),
                expectedCats,
                'v0.2 with row index switched on via brush before zoom must re-index with categories to match v0.1'
            );
            v02Later.destroy();
        } finally {
            restoreWorker();
        }
    });

    it('counts failed column tries per (tile, column) up to 4 with growing pauses (never deadTiles), handles 500/404/damaged piece, and treats missing v0.2 pieces as failed tiles with warnings', async () => {
        const restoreWorker = installInProcessCodecWorker();
        const origWarn = console.warn;
        const warnings: string[] = [];
        console.warn = (...args: any[]) => {
            warnings.push(args.map((a) => (a instanceof Error ? a.message : String(a))).join(' '));
        };
        try {
            const v02Buf = fs.readFileSync(
                path.resolve(__dirname, '..', 'fixtures', 'real_builder_v02.arrowtiles')
            );
            const v02Ab = v02Buf.buffer.slice(
                v02Buf.byteOffset,
                v02Buf.byteOffset + v02Buf.byteLength
            ) as ArrayBuffer;
            const decomp = async (ab: ArrayBuffer, comp: Compression): Promise<ArrayBuffer> => {
                const code = comp as number;
                if (comp === Compression.None || code === 1) return ab;
                if (comp === Compression.Gzip || code === 2) {
                    return decompressSync(new Uint8Array(ab)).slice().buffer as ArrayBuffer;
                }
                const out = zlibAny.zstdDecompressSync(new Uint8Array(ab));
                return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength) as ArrayBuffer;
            };
            const pm = new PMTiles(
                { getKey: () => 'v02_fail_inspect', getBytes: async (o, l) => ({ data: v02Ab.slice(o, o + l) }) },
                new SharedPromiseCache(64, true, decomp),
                decomp
            );
            const hdr = await pm.getHeader();
            const meta: any = await pm.getMetadata();
            const cache = new SharedPromiseCache(64, true, decomp);
            const pieces: { lane: number; tileId: number; start: number; end: number }[] = [];
            const walk = async (off: number, len: number) => {
                if (!len || len <= 0) return;
                const entries = await cache.getDirectory(
                    { getKey: () => 'v02_fail_inspect', getBytes: async (o, l) => ({ data: v02Ab.slice(o, o + l) }) },
                    off,
                    len,
                    hdr
                );
                for (const e of entries) {
                    if (e.runLength > 0) {
                        const lane = Math.floor(e.tileId / V02_LANE_STEP);
                        pieces.push({
                            lane,
                            tileId: e.tileId - lane * V02_LANE_STEP,
                            start: hdr.tileDataOffset + e.offset,
                            end: hdr.tileDataOffset + e.offset + e.length,
                        });
                    } else {
                        await walk(hdr.leafDirectoryOffset + e.offset, e.length);
                    }
                }
            };
            await walk(hdr.rootDirectoryOffset, hdr.rootDirectoryLength);

            const laneValF32 = meta.lanes.findIndex((l: any) => l.name === 'val_f32');
            const laneValI16 = meta.lanes.findIndex((l: any) => l.name === 'val_i16');
            const rootValF32Piece = pieces.find((p) => p.lane === laneValF32 && p.tileId === 0)!;
            assert.ok(rootValF32Piece);

            let faultMode: 'none' | '500' | '404' | 'damaged_root' = 'none';
            const badAttemptTimes: number[] = [];

            const client = new PMTilesClient(
                {
                    key: 'v02_col_backoff_unit',
                    getBytes: async (off, len) => {
                        const end = off + len;
                        const hitsRootValF32 =
                            off < rootValF32Piece.end && rootValF32Piece.start < end;
                        if (faultMode !== 'none' && hitsRootValF32) {
                            badAttemptTimes.push(performance.now());
                            if (faultMode === '500') {
                                throw new Error('HTTP 500 Internal Server Error');
                            }
                            if (faultMode === '404') {
                                throw new Error('HTTP 404 Not Found');
                            }
                            if (faultMode === 'damaged_root') {
                                const slice = new Uint8Array(v02Ab.slice(off, end));
                                const relEnd = Math.min(slice.length, rootValF32Piece.end - off);
                                // Corrupt last byte (XXH64 content checksum) of root tile's val_f32 piece ONLY!
                                slice[relEnd - 1] ^= 0xff;
                                return { data: slice.buffer as ArrayBuffer };
                            }
                        }
                        return { data: v02Ab.slice(off, end) };
                    },
                },
                [],
                { minX: -1, maxX: 1, minY: -1, maxY: 1 }
            );
            await client.getHeaderAndMetadata();
            const insp = await client.inspectMetadataInWorker(meta, meta.stats);
            client.configureV02Lanes({
                lanes: insp.v02Catalog!.lanes,
                columnToLane: insp.v02Catalog!.columnToLane,
                placeLaneIndex: insp.v02Catalog!.placeLaneIndex,
                rowIdLaneIndex: insp.v02Catalog!.rowIdLaneIndex,
                groupsColumnToLane: insp.v02Catalog!.groupsColumnToLane,
                archiveMaxZoom: hdr.maxZoom,
                rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
            });

            const box = { minX: -1, maxX: 1, minY: -1, maxY: 1 };
            client.setRequestedColumns(['xy_u16', 'sort_val']);
            client.getVisibleTiles(box, 1, false, true, true);
            const dl0 = Date.now() + 3000;
            while ((client as any).loadingTiles.size > 0 && Date.now() < dl0) {
                await new Promise((r) => setTimeout(r, 10));
            }
            const loadedAtZ1 = client.getVisibleTiles(box, 1, false, true, true);
            assert.ok(loadedAtZ1.length >= 2, 'Z=0..1 should load multiple tiles');

            // 1. Damaged piece on tile 0/0/0 for `val_f32` while Z=1 tiles succeed:
            faultMode = 'damaged_root';
            warnings.length = 0;
            badAttemptTimes.length = 0;
            client.cacheChanged = false;
            client.setRequestedColumns(['xy_u16', 'val_f32']);

            const retryDeadline = Date.now() + 6000;
            while (client.hasPendingColumnAppends && Date.now() < retryDeadline) {
                if (client.cacheChanged) {
                    client.cacheChanged = false;
                    client.getVisibleTiles(box, 1, false, true, true);
                }
                await new Promise((r) => setTimeout(r, 30));
            }

            assert.equal(badAttemptTimes.length, 4, 'must try at most 4 times for (0/0/0, val_f32)');
            const d1 = badAttemptTimes[1] - badAttemptTimes[0];
            const d2 = badAttemptTimes[2] - badAttemptTimes[1];
            const d3 = badAttemptTimes[3] - badAttemptTimes[2];
            assert.ok(d1 >= 420 && d2 > d1 && d3 > d2, `expected growing pauses (~500 < ~1000 < ~2000ms), got ${d1.toFixed(0)}, ${d2.toFixed(0)}, ${d3.toFixed(0)}`);
            assert.equal((client as any).deadTiles.size, 0, 'column failure must NEVER add tile to deadTiles');
            assert.equal(
                warnings.some((w) => w.includes('0/0/0') && w.includes('val_f32')),
                true,
                'warning must name both tile 0/0/0 and column val_f32'
            );
            // All OTHER Z=1 tiles loaded `val_f32` cleanly!
            for (const t of loadedAtZ1) {
                if (t.key !== '0/0/0') {
                    assert.equal((client as any).tileCols.get(t.key)?.has('val_f32'), true);
                }
            }
            // Extra getVisibleTiles polls AND unrelated/pending column requests (`resetExhaustedFailures` scoped
            // strictly to newly picked columns) issue ZERO extra retries on exhausted ('0/0/0', 'val_f32')!
            client.getVisibleTiles(box, 1, false, true, true);
            client.setRequestedColumns(['xy_u16', 'val_f32'], []);
            client.setRequestedColumns(['xy_u16', 'val_f32', 'val_i16'], ['val_i16']);
            const dlPendingI16 = Date.now() + 3000;
            while (client.hasPendingColumnAppends && Date.now() < dlPendingI16) {
                await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => setTimeout(r, 80));
            assert.equal(
                badAttemptTimes.length,
                4,
                'unrelated view/column changes must NOT re-trigger exhausted (0/0/0, val_f32) retries'
            );

            // 2. Switch cleanly to `val_i16` (pruning `val_f32`), then verify HTTP 500 & 404 retry caps too!
            assert.ok(laneValI16 >= 0);
            client.setRequestedColumns(['xy_u16', 'val_i16']);
            assert.equal((client as any).tileCols.get('0/0/0')?.has('val_i16'), true);

            for (const httpFault of ['500', '404'] as const) {
                faultMode = httpFault;
                warnings.length = 0;
                badAttemptTimes.length = 0;
                client.cacheChanged = false;
                client.setRequestedColumns(['xy_u16', 'val_f32'], ['val_f32']);
                const dlHttp = Date.now() + 6000;
                while (client.hasPendingColumnAppends && Date.now() < dlHttp) {
                    if (client.cacheChanged) {
                        client.cacheChanged = false;
                        client.getVisibleTiles(box, 1, false, true, true);
                    }
                    await new Promise((r) => setTimeout(r, 30));
                }
                assert.equal(
                    badAttemptTimes.length,
                    4,
                    `HTTP ${httpFault} on (0/0/0, val_f32) must stop at 4 tries`
                );
                const hd1 = badAttemptTimes[1] - badAttemptTimes[0];
                const hd2 = badAttemptTimes[2] - badAttemptTimes[1];
                const hd3 = badAttemptTimes[3] - badAttemptTimes[2];
                assert.ok(
                    hd1 >= 420 && hd2 > hd1 && hd3 > hd2,
                    `HTTP ${httpFault} expected growing pauses (~500 < ~1000 < ~2000ms), got ${hd1.toFixed(0)}, ${hd2.toFixed(0)}, ${hd3.toFixed(0)}`
                );
                assert.equal((client as any).deadTiles.size, 0);
                assert.equal(
                    warnings.some((w) => w.includes('0/0/0') && w.includes('val_f32')),
                    true
                );
                client.setRequestedColumns(['xy_u16', 'val_i16'], ['val_i16']);
            }

            // 3. Clear fault and pick `val_f32` again later -> `0/0/0` tries `val_f32` again and succeeds!
            faultMode = 'none';
            badAttemptTimes.length = 0;
            client.setRequestedColumns(['xy_u16', 'val_f32'], ['val_f32']);
            const dl3 = Date.now() + 3000;
            while (client.hasPendingColumnAppends && Date.now() < dl3) {
                await new Promise((r) => setTimeout(r, 15));
            }
            assert.equal((client as any).tileCols.get('0/0/0')?.has('val_f32'), true);

            client.destroy();

            // 4. Item 6: Missing piece in v0.2 directory (null payload on one lane while another lane exists)
            // -> treated as a failed tile with a warning (never silent NaN or silent knownEmptyTiles!)
            for (const dropLane of [insp.v02Catalog!.placeLaneIndex, laneValF32]) {
                warnings.length = 0;
                const missingClient = new PMTilesClient(
                    {
                        key: `v02_missing_lane_${dropLane}`,
                        getBytes: async (o, l) => ({ data: v02Ab.slice(o, o + l) }),
                    },
                    [],
                    { minX: -1, maxX: 1, minY: -1, maxY: 1 }
                );
                await missingClient.getHeaderAndMetadata();
                missingClient.configureV02Lanes({
                    lanes: insp.v02Catalog!.lanes,
                    columnToLane: insp.v02Catalog!.columnToLane,
                    placeLaneIndex: insp.v02Catalog!.placeLaneIndex,
                    rowIdLaneIndex: insp.v02Catalog!.rowIdLaneIndex,
                    groupsColumnToLane: insp.v02Catalog!.groupsColumnToLane,
                    archiveMaxZoom: hdr.maxZoom,
                    rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
                });
                const origFetch = missingClient.fetchSingleV02Piece.bind(missingClient);
                missingClient.fetchSingleV02Piece = ((
                    z: number,
                    tId: number,
                    lIdx: number,
                    ...rest: any[]
                ) => {
                    if (tId === 0 && lIdx === dropLane) return Promise.resolve(null);
                    return (origFetch as any)(z, tId, lIdx, ...rest);
                }) as any;

                missingClient.setRequestedColumns(['xy_u16', 'val_f32']);
                missingClient.getVisibleTiles(box, 0, false, true, true);
                const dlM = Date.now() + 2000;
                while ((missingClient as any).loadingTiles.size > 0 && Date.now() < dlM) {
                    await new Promise((r) => setTimeout(r, 10));
                }
                assert.equal(
                    (missingClient as any).knownEmptyTiles.has('0/0/0'),
                    false,
                    `missing lane ${dropLane} piece must NOT misclassify tile as knownEmptyTiles`
                );
                assert.equal(
                    (missingClient as any).activeTiles.has('0/0/0'),
                    false,
                    `missing lane ${dropLane} piece must NOT silently admit poison/NaN tile`
                );
                assert.equal(
                    warnings.some((w) => w.includes('0/0/0') && w.includes('missing piece')),
                    true,
                    `missing lane ${dropLane} piece must emit warning naming tile 0/0/0`
                );
                missingClient.destroy();
            }

            // Also verify `parseLaneTablesFromPayloads` throws directly on null/empty `"columns"` buffer
            assert.throws(
                () =>
                    parseLaneTablesFromPayloads(
                        [null],
                        [laneValF32],
                        insp.v02Catalog!.lanes.map((l) => ({
                            index: l.index,
                            name: l.name,
                            kind: l.kind,
                            isKnown: l.isKnown,
                            schemaBytes: l.schemaBytes,
                            packing: l.packing,
                            requireChecksum: true,
                        })),
                        (b) => new Uint8Array(zlibAny.zstdDecompressSync(b))
                    ),
                /missing or empty/i
            );

            // 5. Windows sub-millisecond early-wakeup race regression (`setTimeout` firing while
            // `performance.now() < nextRetryAt`) for BOTH `recordTileColumnFailure` (`colBackoff`)
            // and `loadTile` (`backoff`), plus premature-poll blocking and overwritten-entry safety:
            const origSetTimeout = globalThis.setTimeout;
            const origClearTimeout = globalThis.clearTimeout;
            type CapturedRetryTimer = {
                handle: { __earlyTimer: true; idx: number };
                delay: number;
                cb: () => void;
                cleared: boolean;
            };
            const capturedTimers: CapturedRetryTimer[] = [];
            let nextTimerIdx = 1;
            (globalThis as any).setTimeout = (cb: (...args: any[]) => void, ms?: number, ...args: any[]) => {
                const delay = Number(ms ?? 0);
                if (delay >= 500 && delay <= 16000) {
                    const rec = {
                        handle: { __earlyTimer: true as const, idx: nextTimerIdx++ },
                        delay,
                        cb: () => cb(...args),
                        cleared: false,
                    };
                    capturedTimers.push(rec);
                    return rec.handle;
                }
                return origSetTimeout(cb, ms, ...args);
            };
            (globalThis as any).clearTimeout = (id: any) => {
                if (id && id.__earlyTimer) {
                    const found = capturedTimers.find((t) => t.handle === id);
                    if (found) found.cleared = true;
                    return;
                }
                return origClearTimeout(id);
            };
            try {
                // 5a. `recordTileColumnFailure` (`colBackoff`) early timer wakeup + overwritten-entry guard:
                let colTries = 0;
                const earlyColClient = new PMTilesClient(
                    {
                        key: 'v02_early_timer_col',
                        getBytes: async (off, len) => {
                            const end = off + len;
                            if (off < rootValF32Piece.end && rootValF32Piece.start < end) {
                                colTries++;
                                throw new Error('HTTP 500 Early Timer Col');
                            }
                            return { data: v02Ab.slice(off, end) };
                        },
                    },
                    [],
                    { minX: -1, maxX: 1, minY: -1, maxY: 1 }
                );
                await earlyColClient.getHeaderAndMetadata();
                earlyColClient.configureV02Lanes({
                    lanes: insp.v02Catalog!.lanes,
                    columnToLane: insp.v02Catalog!.columnToLane,
                    placeLaneIndex: insp.v02Catalog!.placeLaneIndex,
                    rowIdLaneIndex: insp.v02Catalog!.rowIdLaneIndex,
                    groupsColumnToLane: insp.v02Catalog!.groupsColumnToLane,
                    archiveMaxZoom: hdr.maxZoom,
                    rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
                });
                earlyColClient.setRequestedColumns(['xy_u16', 'sort_val']);
                earlyColClient.getVisibleTiles(box, 0, false, true, true);
                while ((earlyColClient as any).loadingTiles.size > 0) {
                    await new Promise((r) => origSetTimeout(r, 5));
                }
                earlyColClient.getVisibleTiles(box, 0, false, true, true);
                capturedTimers.length = 0;

                earlyColClient.cacheChanged = false;
                earlyColClient.setRequestedColumns(['xy_u16', 'val_f32'], ['val_f32']);
                while ((earlyColClient as any).appendCtrls.size > 0) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
                assert.equal(colTries, 1);
                assert.equal(capturedTimers.length, 1);
                assert.equal(capturedTimers[0].delay, 500);

                // Premature pan/zoom poll BEFORE timer fires must stay blocked (`now < bo.nextRetryAt`):
                earlyColClient.cacheChanged = false;
                earlyColClient.getVisibleTiles(box, 0, false, true, true);
                await new Promise((r) => origSetTimeout(r, 2));
                assert.equal(colTries, 1, 'premature getVisibleTiles before timer fires must not retry');

                // Overwritten backoff entry must NOT have its `nextRetryAt` clobbered by a stale timer:
                const staleColTimer = capturedTimers[0];
                earlyColClient.resetFailedColumns(['val_f32']);
                earlyColClient.getVisibleTiles(box, 0, false, true, true);
                while ((earlyColClient as any).appendCtrls.size > 0) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
                assert.equal(colTries, 2);
                assert.equal(capturedTimers.length, 2);
                earlyColClient.cacheChanged = false;
                staleColTimer.cb(); // Stale timer from earlier entry fires early
                assert.equal(
                    earlyColClient.cacheChanged,
                    false,
                    'stale timer from overwritten/abandoned entry must not wake idle RenderLoop'
                );
                earlyColClient.getVisibleTiles(box, 0, false, true, true);
                await new Promise((r) => origSetTimeout(r, 2));
                assert.equal(colTries, 2, 'stale timer must not clobber overwritten colBackoff entry');

                // Now fire the active 500ms, 1000ms, and 2000ms timers hundreds of ms early
                // (`performance.now() << nextRetryAt`): each woken pass must immediately advance!
                colTries = 1; // logical attempt 1 of the reset sequence just completed
                let expectedAttempt = 1;
                for (const expectedDelay of [500, 1000, 2000]) {
                    const activeTimer: CapturedRetryTimer = capturedTimers[capturedTimers.length - 1];
                    assert.equal(activeTimer.delay, expectedDelay);
                    assert.equal(activeTimer.cleared, false);
                    earlyColClient.cacheChanged = false;
                    activeTimer.cb();
                    assert.equal(earlyColClient.cacheChanged, true);
                    earlyColClient.cacheChanged = false;
                    earlyColClient.getVisibleTiles(box, 0, false, true, true);
                    while ((earlyColClient as any).appendCtrls.size > 0) {
                        await new Promise((r) => origSetTimeout(r, 2));
                    }
                    expectedAttempt++;
                    assert.equal(colTries, expectedAttempt);
                }
                assert.equal(colTries, 4);
                assert.equal(earlyColClient.hasPendingColumnAppends, false);
                assert.equal((earlyColClient as any).deadTiles.size, 0);

                // Mixed-attempt shared-lane failure (colA exhausted on attempt 4 while sibling colB is on attempt 1)
                // must still schedule colB's 500ms retry timer:
                const timersBeforeMixed = capturedTimers.length;
                (earlyColClient as any).colBackoff.set('0/0/0\0mix_a', {
                    attempts: 3,
                    nextRetryAt: 0,
                    lastError: new Error('prev'),
                });
                (earlyColClient as any).recordTileColumnFailure(
                    '0/0/0',
                    ['mix_a', 'mix_b'],
                    new Error('shared lane fail')
                );
                assert.equal(
                    capturedTimers.length,
                    timersBeforeMixed + 1,
                    'non-exhausted sibling column must still receive its retry timer when co-column exhausts'
                );
                assert.equal(capturedTimers[capturedTimers.length - 1].delay, 500);
                earlyColClient.destroy();

                // 5b. `loadTile` (`backoff`) early timer wakeup:
                capturedTimers.length = 0;
                const rootPlacePiece = pieces.find(
                    (p) => p.lane === insp.v02Catalog!.placeLaneIndex && p.tileId === 0
                )!;
                assert.ok(rootPlacePiece);
                let tileTries = 0;
                const zeroTilesErrors: Error[] = [];
                const earlyTileClient = new PMTilesClient(
                    {
                        key: 'v02_early_timer_tile',
                        getBytes: async (off, len) => {
                            const end = off + len;
                            if (off < rootPlacePiece.end && rootPlacePiece.start < end) {
                                tileTries++;
                                throw new Error('HTTP 503 Early Timer Place');
                            }
                            return { data: v02Ab.slice(off, end) };
                        },
                    },
                    [],
                    { minX: -1, maxX: 1, minY: -1, maxY: 1 }
                );
                earlyTileClient.onError = (err: Error) => {
                    zeroTilesErrors.push(err);
                };
                await earlyTileClient.getHeaderAndMetadata();
                earlyTileClient.configureV02Lanes({
                    lanes: insp.v02Catalog!.lanes,
                    columnToLane: insp.v02Catalog!.columnToLane,
                    placeLaneIndex: insp.v02Catalog!.placeLaneIndex,
                    rowIdLaneIndex: insp.v02Catalog!.rowIdLaneIndex,
                    groupsColumnToLane: insp.v02Catalog!.groupsColumnToLane,
                    archiveMaxZoom: hdr.maxZoom,
                    rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
                });
                earlyTileClient.setRequestedColumns(['xy_u16']);
                earlyTileClient.getVisibleTiles(box, 0, false, true, true);
                while ((earlyTileClient as any).loadingTiles.size > 0) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
                assert.equal(tileTries, 1);
                assert.equal(capturedTimers.length, 1);
                assert.equal(capturedTimers[0].delay, 500);

                // Premature getVisibleTiles before timer fires stays blocked (`now < backoff.nextRetryAt`):
                earlyTileClient.cacheChanged = false;
                earlyTileClient.getVisibleTiles(box, 0, false, true, true);
                await new Promise((r) => origSetTimeout(r, 2));
                assert.equal(tileTries, 1, 'premature getVisibleTiles before tile timer fires must not retry');

                // Calling `setRequestedColumns` on v0.2 while `0/0/0` is in `backoff` (`activeTiles.size === 0`
                // and `loadingTiles.size === 0`) must NOT wipe `backoff` or cancel `retryTimers`:
                earlyTileClient.cacheChanged = false;
                earlyTileClient.setRequestedColumns(['xy_u16', 'val_f32']);
                assert.equal(capturedTimers[0].cleared, false, 'v0.2 setRequestedColumns must not cancel active base-tile retry timer');
                assert.equal((earlyTileClient as any).backoff.get('0/0/0')?.attempts, 1);
                earlyTileClient.getVisibleTiles(box, 0, false, true, true);
                await new Promise((r) => origSetTimeout(r, 2));
                assert.equal(tileTries, 1, 'setRequestedColumns during base-tile backoff must not bypass cooldown');

                // Seed an unrelated off-screen timer in `retryTimers` to verify it never suppresses 0-tile `onError`
                // once all currently visible tiles exhaust their 4th attempt:
                const offscreenDummyTimer = { __earlyTimer: true as const, idx: 999999 } as any;
                (earlyTileClient as any).retryTimers.add(offscreenDummyTimer);

                for (const expectedDelay of [500, 1000, 2000]) {
                    const activeTimer: CapturedRetryTimer = capturedTimers[capturedTimers.length - 1];
                    assert.equal(activeTimer.delay, expectedDelay);
                    earlyTileClient.cacheChanged = false;
                    activeTimer.cb(); // Fires hundreds of ms before performance.now() reaches nextRetryAt
                    assert.equal(earlyTileClient.cacheChanged, true);
                    earlyTileClient.cacheChanged = false;
                    earlyTileClient.getVisibleTiles(box, 0, false, true, true);
                    while ((earlyTileClient as any).loadingTiles.size > 0) {
                        await new Promise((r) => origSetTimeout(r, 2));
                    }
                }
                assert.equal(tileTries, 4, 'base tile retry must complete all 4 attempts despite early timer wakeup');
                assert.equal((earlyTileClient as any).deadTiles.has('0/0/0'), true);
                assert.equal(
                    zeroTilesErrors.length,
                    1,
                    '0-tile failure must emit onError after 4th attempt even when an off-screen timer remains in retryTimers'
                );
                earlyTileClient.destroy();

                // 5c. Panning a failing v0.2 tile in and out of the frustum across 500/1000/2000ms timer firings
                // while concurrently toggling `setRequestedColumns` across a multi-column shared lane (`val_f32` + `shared_f32_b`):
                capturedTimers.length = 0;
                const z1TopLeftValF32 = pieces.find((p) => p.lane === laneValF32 && p.tileId === 1)!;
                assert.ok(z1TopLeftValF32, 'expected Z=1 tileId=1 piece for val_f32');
                let z1SharedLaneTries = 0;
                let armZ1Fault = false;
                const panClient = new PMTilesClient(
                    {
                        key: 'v02_pan_shared_lane',
                        getBytes: async (off, len) => {
                            const end = off + len;
                            if (armZ1Fault && off < z1TopLeftValF32.end && z1TopLeftValF32.start < end) {
                                z1SharedLaneTries++;
                                throw new Error('HTTP 502 Z1 Shared Lane');
                            }
                            return { data: v02Ab.slice(off, end) };
                        },
                    },
                    [],
                    { minX: -1, maxX: 1, minY: -1, maxY: 1 }
                );
                await panClient.getHeaderAndMetadata();
                panClient.configureV02Lanes({
                    lanes: insp.v02Catalog!.lanes,
                    columnToLane: {
                        ...insp.v02Catalog!.columnToLane,
                        shared_f32_b: laneValF32,
                    },
                    placeLaneIndex: insp.v02Catalog!.placeLaneIndex,
                    rowIdLaneIndex: insp.v02Catalog!.rowIdLaneIndex,
                    groupsColumnToLane: insp.v02Catalog!.groupsColumnToLane,
                    archiveMaxZoom: hdr.maxZoom,
                    rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
                });
                const topLeftFrustum = { minX: -0.95, maxX: -0.05, minY: 0.05, maxY: 0.95 };
                const bottomRightFrustum = { minX: 0.05, maxX: 0.95, minY: -0.95, maxY: -0.05 };
                panClient.setRequestedColumns(['xy_u16', 'sort_val']);
                panClient.getVisibleTiles(box, 1, false, true, true);
                while ((panClient as any).loadingTiles.size > 0) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
                for (const t of panClient.getVisibleTiles(box, 1, false, true, true)) {
                    panClient.releaseTileCpuBuffers(t);
                }
                // Hydrate `val_f32` on bottom-right (`0/0/0` + `1/1/1`) before arming `1/0/0`'s HTTP 502 fault:
                panClient.getVisibleTiles(bottomRightFrustum, 1, false, true, true);
                panClient.setRequestedColumns(['xy_u16', 'val_f32'], ['val_f32']);
                while ((panClient as any).appendCtrls.size > 0) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
                armZ1Fault = true;
                capturedTimers.length = 0;

                // Pan to top-left (`1/0/0` requests `val_f32` and fails attempt 1 while `0/0/0` is already ready):
                panClient.getVisibleTiles(topLeftFrustum, 1, false, true, true);
                while ((panClient as any).appendCtrls.size > 0) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
                assert.equal(z1SharedLaneTries, 1);
                assert.equal(panClient.hasPendingColumnAppends, true);

                // Pan away to bottom-right (`1/0/0` off-screen -> healthy visible tiles have `0` pending appends!):
                panClient.getVisibleTiles(bottomRightFrustum, 1, false, true, true);
                while ((panClient as any).appendCtrls.size > 0) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
                assert.equal(
                    panClient.hasPendingColumnAppends,
                    false,
                    'off-screen failing tile must not block pendingLanes promotion on healthy visible tiles'
                );

                // Fire the 500ms timer while `1/0/0` is OFF-SCREEN, and add co-column `shared_f32_b` on the same lane:
                capturedTimers[capturedTimers.length - 1].cb();
                panClient.cacheChanged = false;
                panClient.getVisibleTiles(bottomRightFrustum, 1, false, true, true);
                while ((panClient as any).appendCtrls.size > 0) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
                assert.equal(z1SharedLaneTries, 1, 'off-screen tile must not retry until panned back into frustum');

                for (const [k, s] of (panClient as any).tileCols.entries()) {
                    if (k !== '1/0/0') s.add('shared_f32_b');
                }
                panClient.setRequestedColumns(['xy_u16', 'val_f32', 'shared_f32_b'], ['shared_f32_b']);
                while ((panClient as any).appendCtrls.size > 0) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }

                // Pan `1/0/0` back into view -> `val_f32` (attempt 2, 1000ms) & `shared_f32_b` (attempt 1, 500ms) both run together!
                panClient.getVisibleTiles(topLeftFrustum, 1, false, true, true);
                while ((panClient as any).appendCtrls.size > 0) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
                assert.equal(z1SharedLaneTries, 2);

                // Drain all remaining captured timers while panning out & back until both columns exhaust at 4 attempts:
                let drainedIdx = 1;
                while (panClient.hasPendingColumnAppends && drainedIdx < capturedTimers.length) {
                    const t = capturedTimers[drainedIdx++];
                    // Alternate off-screen / on-screen across timer wakeup instants:
                    panClient.getVisibleTiles(bottomRightFrustum, 1, false, true, true);
                    t.cb();
                    panClient.cacheChanged = false;
                    panClient.getVisibleTiles(topLeftFrustum, 1, false, true, true);
                    while ((panClient as any).appendCtrls.size > 0) {
                        await new Promise((r) => origSetTimeout(r, 2));
                    }
                }
                assert.equal(
                    panClient.hasPendingColumnAppends,
                    false,
                    'hasPendingColumnAppends must converge to false across frustum pans and mixed-attempt shared-lane timers'
                );
                assert.equal((panClient as any).colBackoff.get('1/0/0\0val_f32')?.attempts, 4);
                assert.equal((panClient as any).colBackoff.get('1/0/0\0shared_f32_b')?.attempts, 4);
                assert.equal((panClient as any).deadTiles.size, 0);
                panClient.destroy();
            } finally {
                globalThis.setTimeout = origSetTimeout;
                globalThis.clearTimeout = origClearTimeout;
            }
        } finally {
            console.warn = origWarn;
            restoreWorker();
        }
    });

    it('Step 2A.1 Hardening: SharedPromiseCache rejected-directory eviction, 4-try area exponential backoff + column-reselection reset, deadTiles recovery & 16 MiB grid cap', async () => {
        // 1. Verify computeMaxAreaScreenTiles bounds working set cleanly below Worker 0's 16 MiB decoded grid cap
        assert.equal(computeMaxAreaScreenTiles(32), 160);
        assert.equal(computeMaxAreaScreenTiles(256), 10);

        const restoreWorker = installInProcessCodecWorker();
        const origWarn = console.warn;
        console.warn = () => {};
        const origSetTimeout = globalThis.setTimeout;
        const origClearTimeout = globalThis.clearTimeout;
        type CapturedRetryTimer = {
            handle: { __earlyTimer: true; idx: number };
            delay: number;
            cb: () => void;
            cleared: boolean;
        };
        const capturedTimers: CapturedRetryTimer[] = [];
        let nextTimerIdx = 1;
        (globalThis as any).setTimeout = (
            cb: (...args: any[]) => void,
            ms?: number,
            ...args: any[]
        ) => {
            const delay = Number(ms ?? 0);
            if (delay >= 500 && delay <= 16000) {
                const rec = {
                    handle: { __earlyTimer: true as const, idx: nextTimerIdx++ },
                    delay,
                    cb: () => cb(...args),
                    cleared: false,
                };
                capturedTimers.push(rec);
                return rec.handle;
            }
            return origSetTimeout(cb, ms, ...args);
        };
        (globalThis as any).clearTimeout = (id: any) => {
            if (id && id.__earlyTimer) {
                const found = capturedTimers.find((t) => t.handle === id);
                if (found) found.cleared = true;
                return;
            }
            return origClearTimeout(id);
        };

        try {
            const v02Path = path.resolve(__dirname, '../fixtures/real_builder_v02.arrowtiles');
            const v02Buf = fs.readFileSync(v02Path);
            const v02Ab = v02Buf.buffer.slice(
                v02Buf.byteOffset,
                v02Buf.byteOffset + v02Buf.byteLength
            );

            // 2. SharedPromiseCache rejected directory/header eviction + deadTiles recovery (via resetFailedColumns & 15s cooldown):
            let failAllNetwork = true;
            let headerOrDirFetches = 0;
            const outageClient = new PMTilesClient(
                {
                    key: 'v02_shared_cache_evict_test',
                    getBytes: async (off, len) => {
                        headerOrDirFetches++;
                        if (failAllNetwork) {
                            throw new Error('HTTP 500 Transient Outage');
                        }
                        return { data: v02Ab.slice(off, off + len) };
                    },
                },
                [],
                { minX: -1, maxX: 1, minY: -1, maxY: 1 }
            );
            await assert.rejects(() => outageClient.getHeaderAndMetadata(), /HTTP 500/);
            assert.equal(headerOrDirFetches, 1);
            // Once outage clears, SharedPromiseCache must NOT keep the rejected header Promise!
            failAllNetwork = false;
            const { header: hdr, metadata: meta } = await outageClient.getHeaderAndMetadata();
            assert.ok(hdr.maxZoom >= 1);
            const insp = inspectArchiveMetadata(meta, undefined, {});
            outageClient.configureV02Lanes({
                lanes: insp.v02Catalog!.lanes,
                columnToLane: insp.v02Catalog!.columnToLane,
                placeLaneIndex: insp.v02Catalog!.placeLaneIndex,
                rowIdLaneIndex: insp.v02Catalog!.rowIdLaneIndex,
                groupsColumnToLane: insp.v02Catalog!.groupsColumnToLane,
                archiveMaxZoom: hdr.maxZoom,
                rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
            });

            // Now force root tile `0/0/0` to fail all 4 attempts -> enters `deadTiles`:
            failAllNetwork = true;
            capturedTimers.length = 0;
            const fullBox = { minX: -1, maxX: 1, minY: -1, maxY: 1 };
            outageClient.setRequestedColumns(['xy_u16', 'val_f32']);
            outageClient.getVisibleTiles(fullBox, 0, false, true, true);
            while ((outageClient as any).loadingTiles.size > 0) {
                await new Promise((r) => origSetTimeout(r, 2));
            }
            for (const expectedDelay of [500, 1000, 2000]) {
                const t = capturedTimers[capturedTimers.length - 1];
                assert.equal(t.delay, expectedDelay);
                t.cb();
                outageClient.cacheChanged = false;
                outageClient.getVisibleTiles(fullBox, 0, false, true, true);
                while ((outageClient as any).loadingTiles.size > 0) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
            }
            assert.equal((outageClient as any).deadTiles.has('0/0/0'), true);
            // When `activeTiles.size === 0`, a tracked ~15s wakeup timer must fire `cacheChanged = true` at rest!
            const tWake = capturedTimers[capturedTimers.length - 1];
            assert.ok(tWake && tWake.delay >= 15_000, 'expected >=15s deadTiles auto-wakeup timer when activeTiles is empty');
            outageClient.cacheChanged = false;
            tWake.cb();
            assert.equal(outageClient.cacheChanged, true);

            // Recovery path A: 15s cooldown expiry allows re-fetching `0/0/0` when network recovers!
            failAllNetwork = false;
            (outageClient as any).deadTileTimestamps.set('0/0/0', performance.now() - 16_000);
            outageClient.getVisibleTiles(fullBox, 0, false, true, true);
            while ((outageClient as any).loadingTiles.size > 0) {
                await new Promise((r) => origSetTimeout(r, 2));
            }
            assert.equal((outageClient as any).deadTiles.has('0/0/0'), false);
            assert.equal((outageClient as any).activeTiles.has('0/0/0'), true);

            // Recovery path B: `resetFailedColumns` immediately clears `deadTiles` without waiting 15s!
            (outageClient as any).deadTiles.add('1/0/0');
            (outageClient as any).deadTileTimestamps.set('1/0/0', performance.now());
            outageClient.resetFailedColumns(['val_f32']);
            assert.equal((outageClient as any).deadTiles.has('1/0/0'), false);
            outageClient.destroy();

            // 3. 4-try `"area"` exponential backoff (500 / 1000 / 2000 ms) + column-reselection reset
            //    + leaf-directory SharedPromiseCache eviction on local v0.2 Gaia archives when available:
            const localGaiaSample = path.resolve(
                __dirname,
                '../../logs/assets/v02_test_files/p_gaia_sample.arrowtiles'
            );
            const localViews135m = path.resolve(
                __dirname,
                '../../logs/assets/v02_test_files/gaia_135m_views.arrowtiles'
            );
            if (fs.existsSync(localGaiaSample)) {
                const sampleBuf = fs.readFileSync(localGaiaSample);
                const sampleAb = sampleBuf.buffer.slice(
                    sampleBuf.byteOffset,
                    sampleBuf.byteOffset + sampleBuf.byteLength
                );
                // Discover `area.0` (`teff_gspphot`) Z=2 pieces so we can inject HTTP 500 specifically on Z=2 area pieces:
                const decomp = async (ab: ArrayBuffer, comp: Compression): Promise<ArrayBuffer> => {
                    if (comp === Compression.None || (comp as number) === 1) return ab;
                    if (comp === Compression.Gzip || (comp as number) === 2) {
                        const out = zlib.gunzipSync(new Uint8Array(ab));
                        return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
                    }
                    const out = zlibAny.zstdDecompressSync(new Uint8Array(ab));
                    return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
                };
                const probeSrc = {
                    getKey: () => 'probe_sample',
                    getBytes: async (o: number, l: number) => ({ data: sampleAb.slice(o, o + l) }),
                };
                const probeCache = new SharedPromiseCache(64, true, decomp);
                const probePm = new PMTiles(probeSrc, probeCache, decomp);
                const sHdr = await probePm.getHeader();
                const sMeta: any = await probePm.getMetadata();
                const sInsp = inspectArchiveMetadata(sMeta, undefined, {});
                const rootEntries = await probeCache.getDirectory(
                    probeSrc,
                    sHdr.rootDirectoryOffset,
                    sHdr.rootDirectoryLength,
                    sHdr
                );
                const areaMatch = sInsp.v02Catalog!.mode2AreaMatches['teff_gspphot']!;
                assert.ok(areaMatch, 'expected Mode 2 teff_gspphot area grid match');
                const z3AreaSpans: { start: number; end: number }[] = [];
                for (const e of rootEntries) {
                    if (e.runLength <= 0) continue;
                    const lIdx = Math.floor(e.tileId / V02_LANE_STEP);
                    const tId = e.tileId - lIdx * V02_LANE_STEP;
                    if (
                        (lIdx === areaMatch.gridLane || lIdx === areaMatch.sumLane) &&
                        tId >= 21 &&
                        tId <= 84
                    ) {
                        z3AreaSpans.push({
                            start: sHdr.tileDataOffset + e.offset,
                            end: sHdr.tileDataOffset + e.offset + e.length,
                        });
                    }
                }
                assert.ok(z3AreaSpans.length > 0);

                let failZ3Area = false;
                let z3AreaAttempts = 0;
                const areaClient = new PMTilesClient(
                    {
                        key: 'v02_area_4try_backoff',
                        getBytes: async (off, len) => {
                            const end = off + len;
                            if (
                                failZ3Area &&
                                z3AreaSpans.some((s) => off < s.end && s.start < end)
                            ) {
                                z3AreaAttempts++;
                                throw new Error('HTTP 500 Z3 Area Outage');
                            }
                            return { data: sampleAb.slice(off, end) };
                        },
                    },
                    [],
                    { minX: -1, maxX: 1, minY: -1, maxY: 1 }
                );
                await areaClient.getHeaderAndMetadata();
                areaClient.configureV02Lanes({
                    lanes: sInsp.v02Catalog!.lanes,
                    columnToLane: sInsp.v02Catalog!.columnToLane,
                    placeLaneIndex: sInsp.v02Catalog!.placeLaneIndex,
                    rowIdLaneIndex: sInsp.v02Catalog!.rowIdLaneIndex,
                    groupsColumnToLane: sInsp.v02Catalog!.groupsColumnToLane,
                    mode2AreaMatches: sInsp.v02Catalog!.mode2AreaMatches,
                    archiveMaxZoom: sHdr.maxZoom,
                    rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
                });
                // Warm Z=0 points + Z=0..2 Tier-0 area grids first:
                areaClient.setRequestedColumns(['xy_u16', 'teff_gspphot']);
                areaClient.getVisibleTiles(fullBox, 0, false, true, true);
                while ((areaClient as any).loadingTiles.size > 0) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
                const renderedZ0 = ['0/0/0'] as const;
                const fullNorm = { minU: 0, maxU: 1, minV: 0, maxV: 1 };
                areaClient.syncMode2AreaGrids({
                    colorField: 'teff_gspphot',
                    colOrigin: 0,
                    normBounds: fullNorm,
                    targetAreaZ: 2,
                    renderedPointKeys: renderedZ0,
                });
                while (areaClient.hasPendingAreaWork) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }

                // Arm Z=3 Tier-1 area HTTP 500 and request `targetAreaZ = 3` on Galactic center `[0.45, 0.55]^2`:
                failZ3Area = true;
                capturedTimers.length = 0;
                const qNorm = { minU: 0.45, maxU: 0.55, minV: 0.45, maxV: 0.55 };
                areaClient.syncMode2AreaGrids({
                    colorField: 'teff_gspphot',
                    colOrigin: 0,
                    normBounds: qNorm,
                    targetAreaZ: 3,
                    renderedPointKeys: renderedZ0,
                });
                // Wait for worker plan -> ensureAreaPieceFetched (Z=3) -> attempt 1 failure:
                while (
                    (areaClient as any).areaResolveInFlight || Boolean((areaClient as any).areaQueuedJob) ||
                    (areaClient as any).areaFetchInflight.size > 0
                ) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
                const pairKey = `${areaMatch.gridLane}:${areaMatch.sumLane}`;
                const bMap = (areaClient as any).areaBackoffByPair.get(pairKey) as Map<
                    string,
                    { attempts: number; nextRetryAt: number }
                >;
                assert.ok(bMap && bMap.size > 0, 'expected Z=3 area key in areaBackoffByPair');
                const [firstKey, firstEntry] = Array.from(bMap.entries())[0];
                assert.equal(firstEntry.attempts, 1);

                // Drive attempts 2, 3, and 4 via the 500 / 1000 / 2000 ms exponential retry timers:
                for (const expectedAttempt of [2, 3, 4]) {
                    const batch = capturedTimers.filter((t) => !t.cleared);
                    assert.ok(batch.length > 0);
                    for (const t of batch) {
                        t.cleared = true;
                        t.cb();
                    }
                    areaClient.syncMode2AreaGrids({
                        colorField: 'teff_gspphot',
                        colOrigin: 0,
                        normBounds: qNorm,
                        targetAreaZ: 3,
                        renderedPointKeys: renderedZ0,
                    });
                    while (
                        (areaClient as any).areaFetchInflight.size > 0 ||
                        (areaClient as any).areaResolveInFlight || Boolean((areaClient as any).areaQueuedJob)
                    ) {
                        await new Promise((r) => origSetTimeout(r, 2));
                    }
                    assert.equal(bMap.get(firstKey)?.attempts, expectedAttempt);
                }
                // After attempt 4, `hasPendingAreaWork` settles to `false` (0 retry storms at rest!):
                assert.equal(areaClient.hasPendingAreaWork, false);

                // Re-selecting the column (`resetFailedColumns(['teff_gspphot'])`) when the server recovers
                // clears the exhausted 4-try backoff and promotes the view from Z=2 fallback to Z=3 fine grids!
                failZ3Area = false;
                areaClient.resetFailedColumns(['teff_gspphot']);
                assert.equal(bMap.size, 0);
                areaClient.syncMode2AreaGrids({
                    colorField: 'teff_gspphot',
                    colOrigin: 0,
                    normBounds: qNorm,
                    targetAreaZ: 3,
                    renderedPointKeys: renderedZ0,
                });
                while (areaClient.hasPendingAreaWork) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
                const resolvedRegions: any[] = (areaClient as any).areaResolvedData?.regions ?? [];
                assert.equal(
                    resolvedRegions.some((r) => r.z === 3),
                    true,
                    'expected fine Z=3 area regions after resetFailedColumns recovery'
                );
                areaClient.destroy();
            }

            // 4. Multi-million-row leaf-directory `SharedPromiseCache` rejection eviction on `gaia_135m_views.arrowtiles`:
            if (fs.existsSync(localViews135m)) {
                const fd = fs.openSync(localViews135m, 'r');
                try {
                    let failLeafDirs = false;
                    let leafDirReads = 0;
                    let leafDirStart = -1;
                    let leafDirEnd = -1;
                    const leafClient = new PMTilesClient(
                        {
                            key: 'v02_leaf_dir_evict_135m',
                            getBytes: async (off, len) => {
                                if (
                                    failLeafDirs &&
                                    leafDirStart >= 0 &&
                                    off < leafDirEnd &&
                                    leafDirStart < off + len
                                ) {
                                    leafDirReads++;
                                    throw new Error('HTTP 500 Leaf Directory Outage');
                                }
                                if (leafDirStart >= 0 && off < leafDirEnd && leafDirStart < off + len) {
                                    leafDirReads++;
                                }
                                const buf = Buffer.alloc(len);
                                const n = fs.readSync(fd, buf, 0, len, off);
                                return {
                                    data: buf.buffer.slice(buf.byteOffset, buf.byteOffset + n),
                                };
                            },
                        },
                        [],
                        { minX: -1, maxX: 1, minY: -1, maxY: 1 }
                    );
                    const { header: lHdr, metadata: lMeta } =
                        await leafClient.getHeaderAndMetadata();
                    assert.ok(lHdr.leafDirectoryLength > 0, 'expected leaf directories on 135M archive');
                    leafDirStart = lHdr.leafDirectoryOffset;
                    leafDirEnd = lHdr.leafDirectoryOffset + lHdr.leafDirectoryLength;
                    const lInsp = inspectArchiveMetadata(lMeta, undefined, {});
                    leafClient.configureV02Lanes({
                        lanes: lInsp.v02Catalog!.lanes,
                        columnToLane: lInsp.v02Catalog!.columnToLane,
                        placeLaneIndex: lInsp.v02Catalog!.placeLaneIndex,
                        rowIdLaneIndex: lInsp.v02Catalog!.rowIdLaneIndex,
                        groupsColumnToLane: lInsp.v02Catalog!.groupsColumnToLane,
                        mode2AreaMatches: lInsp.v02Catalog!.mode2AreaMatches,
                        archiveMaxZoom: lHdr.maxZoom,
                        rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
                    });
                    // Find an actual populated piece inside a PMTiles leaf directory (`runLength === 0` in rootDir):
                    const rootDir = await (leafClient as any).sharedCache.getDirectory(
                        (leafClient as any).coreSource,
                        lHdr.rootDirectoryOffset,
                        lHdr.rootDirectoryLength,
                        lHdr
                    );
                    const firstLeafPtr = rootDir.find((e: any) => e.runLength === 0);
                    assert.ok(firstLeafPtr, 'expected at least one leaf directory pointer in rootDir');
                    const leafLane = Math.floor(firstLeafPtr.tileId / V02_LANE_STEP);
                    const deepTid = firstLeafPtr.tileId - leafLane * V02_LANE_STEP;
                    const leafCtrl = new AbortController();
                    failLeafDirs = true;
                    await assert.rejects(
                        () =>
                            (leafClient as any).fetchSingleV02Piece(
                                null,
                                deepTid,
                                leafLane,
                                null,
                                300,
                                leafCtrl.signal,
                                false,
                                false
                            ),
                        /HTTP 500 Leaf Directory Outage/
                    );
                    assert.ok(leafDirReads >= 1);
                    // When the outage ends, SharedPromiseCache must have evicted the rejected leaf directory Promise!
                    failLeafDirs = false;
                    const recoveredPiece = await (leafClient as any).fetchSingleV02Piece(
                        null,
                        deepTid,
                        leafLane,
                        null,
                        300,
                        leafCtrl.signal,
                        false,
                        false
                    );
                    assert.ok(
                        recoveredPiece instanceof ArrayBuffer && recoveredPiece.byteLength > 0,
                        'expected deep Z=8 piece fetch to succeed after leaf-directory SharedPromiseCache eviction'
                    );
                    leafClient.destroy();
                } finally {
                    fs.closeSync(fd);
                }
            }
        } finally {
            globalThis.setTimeout = origSetTimeout;
            globalThis.clearTimeout = origClearTimeout;
            console.warn = origWarn;
            restoreWorker();
        }
    });

    it('automatically self-heals exhausted 4-try areaBackoffByPair entries after 15s cooldown with zero user interaction', async () => {
        const localGaiaSample = path.resolve(
            __dirname,
            '../../logs/assets/v02_test_files/p_gaia_sample.arrowtiles'
        );
        if (!fs.existsSync(localGaiaSample)) return;

        const restoreWorker = installInProcessCodecWorker();
        const origWarn = console.warn;
        console.warn = () => {};
        const origSetTimeout = globalThis.setTimeout;
        const origClearTimeout = globalThis.clearTimeout;
        type CapturedTimer = {
            handle: { __earlyTimer: true; idx: number };
            delay: number;
            cb: () => void;
            cleared: boolean;
        };
        const capturedTimers: CapturedTimer[] = [];
        let nextIdx = 1;
        (globalThis as any).setTimeout = (
            cb: (...args: any[]) => void,
            ms?: number,
            ...args: any[]
        ) => {
            const delay = Number(ms ?? 0);
            if (delay >= 500 && delay <= 16_000) {
                const rec = {
                    handle: { __earlyTimer: true as const, idx: nextIdx++ },
                    delay,
                    cb: () => cb(...args),
                    cleared: false,
                };
                capturedTimers.push(rec);
                return rec.handle;
            }
            return origSetTimeout(cb, ms, ...args);
        };
        (globalThis as any).clearTimeout = (id: any) => {
            if (id && id.__earlyTimer) {
                const found = capturedTimers.find((t) => t.handle === id);
                if (found) found.cleared = true;
                return;
            }
            return origClearTimeout(id);
        };

        try {
            const sampleBuf = fs.readFileSync(localGaiaSample);
            const sampleAb = sampleBuf.buffer.slice(
                sampleBuf.byteOffset,
                sampleBuf.byteOffset + sampleBuf.byteLength
            );
            const decomp = async (ab: ArrayBuffer, comp: Compression): Promise<ArrayBuffer> => {
                if (comp === Compression.None || (comp as number) === 1) return ab;
                if (comp === Compression.Gzip || (comp as number) === 2) {
                    const out = zlib.gunzipSync(new Uint8Array(ab));
                    return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
                }
                const out = zlibAny.zstdDecompressSync(new Uint8Array(ab));
                return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
            };
            const probeSrc = {
                getKey: () => 'probe_auto_recover',
                getBytes: async (o: number, l: number) => ({ data: sampleAb.slice(o, o + l) }),
            };
            const probeCache = new SharedPromiseCache(64, true, decomp);
            const probePm = new PMTiles(probeSrc, probeCache, decomp);
            const sHdr = await probePm.getHeader();
            const sMeta: any = await probePm.getMetadata();
            const sInsp = inspectArchiveMetadata(sMeta, undefined, {});
            const rootEntries = await probeCache.getDirectory(
                probeSrc,
                sHdr.rootDirectoryOffset,
                sHdr.rootDirectoryLength,
                sHdr
            );
            const areaMatch = sInsp.v02Catalog!.mode2AreaMatches['teff_gspphot']!;
            const z3AreaSpans: { start: number; end: number }[] = [];
            for (const e of rootEntries) {
                if (e.runLength <= 0) continue;
                const lIdx = Math.floor(e.tileId / V02_LANE_STEP);
                const tId = e.tileId - lIdx * V02_LANE_STEP;
                if (
                    (lIdx === areaMatch.gridLane || lIdx === areaMatch.sumLane) &&
                    tId >= 21 &&
                    tId <= 84
                ) {
                    z3AreaSpans.push({
                        start: sHdr.tileDataOffset + e.offset,
                        end: sHdr.tileDataOffset + e.offset + e.length,
                    });
                }
            }

            let failZ3Area = false;
            const client = new PMTilesClient(
                {
                    key: 'v02_area_15s_auto_recover',
                    getBytes: async (off, len) => {
                        const end = off + len;
                        if (failZ3Area && z3AreaSpans.some((s) => off < s.end && s.start < end)) {
                            throw new Error('HTTP 500 6s Outage');
                        }
                        return { data: sampleAb.slice(off, end) };
                    },
                },
                [],
                { minX: -1, maxX: 1, minY: -1, maxY: 1 }
            );
            await client.getHeaderAndMetadata();
            client.configureV02Lanes({
                lanes: sInsp.v02Catalog!.lanes,
                columnToLane: sInsp.v02Catalog!.columnToLane,
                placeLaneIndex: sInsp.v02Catalog!.placeLaneIndex,
                rowIdLaneIndex: sInsp.v02Catalog!.rowIdLaneIndex,
                groupsColumnToLane: sInsp.v02Catalog!.groupsColumnToLane,
                mode2AreaMatches: sInsp.v02Catalog!.mode2AreaMatches,
                archiveMaxZoom: sHdr.maxZoom,
                rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
            });
            const fullBox = { minX: -1, maxX: 1, minY: -1, maxY: 1 };
            client.setRequestedColumns(['xy_u16', 'teff_gspphot']);
            client.getVisibleTiles(fullBox, 0, false, true, true);
            while ((client as any).loadingTiles.size > 0) {
                await new Promise((r) => origSetTimeout(r, 2));
            }

            // Start 6s outage: exhaust all 4 tries (initial + 500 + 1000 + 2000 = 3.5s < 6s):
            failZ3Area = true;
            capturedTimers.length = 0;
            const qNorm = { minU: 0.45, maxU: 0.55, minV: 0.45, maxV: 0.55 };
            client.syncMode2AreaGrids({
                colorField: 'teff_gspphot',
                colOrigin: 0,
                normBounds: qNorm,
                targetAreaZ: 3,
                renderedPointKeys: ['0/0/0'],
            });
            const waitAreaIdle = async () => {
                while (
                    (client as any).areaFetchInflight.size > 0 ||
                    (client as any).areaResolveInFlight ||
                    Boolean((client as any).areaQueuedJob)
                ) {
                    await new Promise((r) => origSetTimeout(r, 2));
                }
            };
            await waitAreaIdle();
            for (const _attempt of [2, 3, 4]) {
                const retryBatch = capturedTimers.filter((t) => !t.cleared && t.delay < 15_000);
                assert.ok(retryBatch.length > 0);
                for (const t of retryBatch) {
                    t.cleared = true;
                    t.cb();
                }
                await waitAreaIdle();
            }
            // All 4 tries exhausted -> fallback is Z=2, and >=15s recovery timers are scheduled:
            const fallbackRegions: any[] = (client as any).areaResolvedData?.regions ?? [];
            assert.equal(
                fallbackRegions.every((r) => r.z <= 2),
                true,
                'during outage after 4 tries, regions must hold coarse Z<=2 fallback'
            );
            const recBatch = capturedTimers.filter((t) => !t.cleared && t.delay >= 15_000);
            assert.ok(recBatch.length > 0, 'expected >=15s automatic recovery timers on exhausted area pieces');

            // Outage ends before 15s! Fire ONLY the 15s recovery timers with ZERO user clicks / syncMode2AreaGrids calls!
            failZ3Area = false;
            for (const t of recBatch) {
                t.cleared = true;
                t.cb();
            }
            await waitAreaIdle();
            const healedRegions: any[] = (client as any).areaResolvedData?.regions ?? [];
            assert.equal(
                healedRegions.length > 0 && healedRegions.every((r) => r.z === 3),
                true,
                `expected automatic self-heal to fine Z=3 regions with 0 user clicks, got ${JSON.stringify(healedRegions.map((r) => r.z))}`
            );
            client.destroy();
        } finally {
            globalThis.setTimeout = origSetTimeout;
            globalThis.clearTimeout = origClearTimeout;
            console.warn = origWarn;
            restoreWorker();
        }
    });
});
