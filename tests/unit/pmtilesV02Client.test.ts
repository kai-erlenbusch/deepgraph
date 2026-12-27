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
    decodeRowFromTables,
    extractTileColumnsFromTables,
    inspectArchiveMetadata,
    parseLaneTablesFromPayloads,
    type WorkerLaneConfig,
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
        private laneConfigs: WorkerLaneConfig[] = [];
        private cachedRow: { key: string; tables: any[] } | null = null;

        postMessage(data: any) {
            queueMicrotask(() => {
                if (!data || !this.onmessage) return;
                if (data.action === 'init_lanes') {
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
                    this.cachedRow = null;
                    return;
                }
                if (data.action === 'init_schema' || data.action === 'set_category_columns' || data.action === 'set_retain_row_ids' || data.action === 'drop_tile') {
                    return;
                }
                if (data.action === 'clear_row_cache') {
                    this.cachedRow = null;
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
                if (data.action === 'decode_row') {
                    try {
                        let tables: any[];
                        if (data.key && this.cachedRow && this.cachedRow.key === data.key) {
                            tables = this.cachedRow.tables;
                        } else if (!Array.isArray(data.buffers)) {
                            this.onmessage({ data: { id: data.id, action: 'decode_row', cacheMiss: true } });
                            return;
                        } else {
                            tables = parseLaneTablesFromPayloads(
                                data.buffers,
                                data.laneIndices,
                                this.laneConfigs,
                                zstdDec
                            );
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
                if (data.action === 'decode') {
                    try {
                        const tables = parseLaneTablesFromPayloads(
                            data.buffers,
                            data.laneIndices,
                            this.laneConfigs,
                            zstdDec
                        );
                        const ext = extractTileColumnsFromTables(
                            tables,
                            data.requestedColumns,
                            data.pooledColumns,
                            data.colOrigins
                        );
                        this.onmessage({
                            data: {
                                reqId: data.reqId,
                                key: data.key,
                                columns: ext.columns,
                                numRows: ext.numRows,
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
});
