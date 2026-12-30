import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { PMTiles, SharedPromiseCache, Compression, findTile, tileIdToZxy } from 'pmtiles';
import { decompressSync } from 'fflate';
import {
    bool,
    columnFromArray,
    dateDay,
    dateMillisecond,
    decimal,
    dictionary,
    duration,
    fixedSizeBinary,
    float16,
    float32,
    float64,
    int8,
    int16,
    int32,
    int64,
    interval,
    tableFromArrays,
    tableFromColumns,
    tableFromIPC,
    tableToIPC,
    timeMicrosecond,
    timeMillisecond,
    timeNanosecond,
    timeSecond,
    timestamp,
    TimeUnit,
    uint8,
    uint16,
    uint32,
    uint64,
    utf8,
} from '@uwdata/flechette';
import {
    compileSlotBitmaskSlices,
    compileTileCategoryBitsets,
    computeAreaResidualCells,
    computeColumnPercentileDomain,
    computeMode0SplitAreaCells,
    decodeRowFromTables,
    evaluateWorkerColorRampRgb,
    extractTileColumnsFromTables,
    extractTileRowIndexFromTables,
    extractTopTileColumnQuantilesFromTables,
    FLECHETTE_IPC_OPTIONS,
    getPackedByteWidth,
    listMode0PlainAreaMatches,
    listMode0SplitAreaMatches,
    listMode2AreaMatches,
    matchCount1AreaGrid,
    matchMode2AreaGrid,
    MAX_ZSTD_UNCOMPRESSED_BYTES,
    parseAreaGridAndSumTables,
    parseArrowSchemaFields,
    parseCount1AreaTables,
    parseLaneTablesFromPayloads,
    parseMode0SplitAreaTables,
    parseTileTablesFromPayloads,
    projectRowToAreaCell64,
    safeZstdDecompress,
    selectDisjointAreaRegions,
    srgbChannelToLinear,
    unpackTableInPlace,
    validateArchiveHeaderMetadata,
    validateV02LaneCatalog,
    validateZstdFrameHeader,
    type DecodedAreaGrid,
    type DecodedSplitAreaGrid,
    type LanePackingMode,
    type WorkerLaneConfig,
    type WorkerTileAreaRows,
} from '../../src/workerCodec.ts';
import { isGaiaSourceHint } from '../../apps/gaia/gaiaPreset.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const zlibAny = zlib as any;

// Canonical 3-row PyArrow IPC stream with Utf8View (`pa.string_view()`):
// row_id=[0,1,2], x_u16=[100,200,300], y_u16=[400,500,600], z=[0,0,0],
// uv=['hi', null, 'a_very_long_string_view_over_12_bytes']
const UTF8VIEW_IPC_B64 =
    '/////zABAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAUAAADMAAAAjAAAAFwAAAAwAAAABAAAAFj///8AAAEYEAAAABgAAAAEAAAAAAAAAAIAAAB1dgAABAAEAAQAAACA////AAABAhAAAAAUAAAABAAAAAAAAAABAAAAegAAAGr///8IAAAAqP///wAAAQIQAAAAGAAAAAQAAAAAAAAABQAAAHlfdTE2AAAAlv///xAAAADU////AAABAhAAAAAYAAAABAAAAAAAAAAFAAAAeF91MTYAAADC////EAAAABAAFAAIAAYABwAMAAAAEAAQAAAAAAABAhAAAAAgAAAABAAAAAAAAAAGAAAAcm93X2lkAAAAAAYACAAEAAYAAABAAAAA/////3ABAAAUAAAAAAAAAAwAFgAGAAUACAAMAAwAAAAAAwQAHAAAAJAAAAAAAAAAAAAOABwAEAAEAAgAAAAMAA4AAADgAAAAJAAAABAAAAADAAAAAAAAAAAAAAABAAAAAQAAAAAAAAAAAAAACwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABgAAAAAAAAAGAAAAAAAAAAAAAAAAAAAABgAAAAAAAAABgAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAGAAAAAAAAACgAAAAAAAAAAAAAAAAAAAAoAAAAAAAAAAMAAAAAAAAAMAAAAAAAAAABAAAAAAAAADgAAAAAAAAAMAAAAAAAAABoAAAAAAAAACUAAAAAAAAAAAAAAAUAAAADAAAAAAAAAAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAAAADAAAAAAAAAAAAAAAAAAAAAwAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAACAAAAAAAAAGQAyAAsAQAAkAH0AVgCAAAAAAAAAAAAAAUAAAAAAAAAAgAAAGhpAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAlAAAAYV92ZQAAAAAAAAAAYV92ZXJ5X2xvbmdfc3RyaW5nX3ZpZXdfb3Zlcl8xMl9ieXRlcwAAAP////8AAAAA';

function b64ToBytes(b64: string): Uint8Array {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
}

describe('workerCodec — Flechette IPC, 1D RTO & Zstd Bomb Guard', () => {
    it('decodes Utf8View IPC streams (short inline, null, and >12B out-of-line view)', () => {
        const bytes = b64ToBytes(UTF8VIEW_IPC_B64);
        const tables = parseTileTablesFromPayloads([bytes], null, (b) => b);
        assert.equal(tables.length, 1);
        assert.equal(tables[0].numRows, 3);

        const row0 = decodeRowFromTables(tables, 0);
        const row1 = decodeRowFromTables(tables, 1);
        const row2 = decodeRowFromTables(tables, 2);
        assert.equal(row0?.attributes.uv, 'hi');
        assert.equal(row1?.attributes.uv, null);
        assert.equal(row2?.attributes.uv, 'a_very_long_string_view_over_12_bytes');
    });

    it('decodes Decimal128, Date32/Date64, Timestamp(s/ms/us/ns), Float16, Dictionary, and 3-row padded Uint16', () => {
        const table = tableFromColumns({
            row_id: columnFromArray([0n, 2_147_483_648n, 9_007_199_254_740_995n]),
            x_u16: columnFromArray(new Uint16Array([10, 32768, 65535])),
            y_u16: columnFromArray(new Uint16Array([20, 16384, 60000])),
            z: columnFromArray(new Uint8Array([0, 0, 0])),
            d32: columnFromArray([1704067200000, null, 1704153600000], dateDay()),
            d64: columnFromArray([1704067200000, null, 1704153600000], dateMillisecond()),
            ts_s: columnFromArray([1704067200000, null, 1704067201000], timestamp(TimeUnit.SECOND)),
            ts_us: columnFromArray(
                [1704067200000, null, 1704067200500],
                timestamp(TimeUnit.MICROSECOND)
            ),
            ts_ns: columnFromArray(
                [1704067200000, null, 1704067200500],
                timestamp(TimeUnit.NANOSECOND)
            ),
            dec: columnFromArray([123.45, null, -67.89], decimal(10, 2)),
            f16: columnFromArray([1.5, null, -2.25], float16()),
            legacy_cat: columnFromArray(['alpha', null, 'beta'], dictionary(utf8(), int8())),
        });

        const ipc = tableToIPC(table, { format: 'stream' })!;
        const schemaFields = parseArrowSchemaFields(ipc);
        const typeMap = Object.fromEntries(schemaFields.map((f) => [f.name, f.type]));
        assert.equal(typeMap.row_id, 'int64');
        assert.equal(typeMap.d32, 'date32');
        assert.equal(typeMap.ts_us, 'timestamp');
        assert.equal(typeMap.dec, 'decimal128');
        assert.equal(typeMap.f16, 'float16');
        assert.equal(typeMap.legacy_cat, 'dictionary');

        const parsed = parseTileTablesFromPayloads([ipc], null, (b) => b);
        const colOrigins = {
            d32: 1704067200000,
            ts_us: 1704067200000,
            ts_ns: 1704067200000,
        };
        const extracted = extractTileColumnsFromTables(
            parsed,
            ['xy_u16', 'x_u16', 'y_u16', 'd32', 'ts_us', 'ts_ns', 'dec', 'f16', 'legacy_cat'],
            undefined,
            colOrigins
        );

        // 3-row 8-byte padded Uint16 buffers MUST slice strictly to numRows = 3 (6 bytes, 12 bytes for xy_u16)
        assert.equal(extracted.numRows, 3);
        assert.equal(extracted.columns.x_u16.byteLength, 6);
        assert.equal(extracted.columns.xy_u16.byteLength, 12);

        // 1D RTO preserves sub-second precision in Float32 on modern epoch-ms timestamps!
        const tsUsF32 = new Float32Array(extracted.columns.ts_us);
        assert.equal(tsUsF32[0], 0);
        assert.ok(Number.isNaN(tsUsF32[1]));
        assert.equal(tsUsF32[2], 500);

        const d32F32 = new Float32Array(extracted.columns.d32);
        assert.equal(d32F32[0], 0);
        assert.ok(Number.isNaN(d32F32[1]));
        assert.equal(d32F32[2], 86_400_000);

        const decF32 = new Float32Array(extracted.columns.dec);
        assert.ok(Math.abs(decF32[0] - 123.45) < 1e-4);
        assert.ok(Number.isNaN(decF32[1]));
        assert.ok(Math.abs(decF32[2] - -67.89) < 1e-4);

        const f16F32 = new Float32Array(extracted.columns.f16);
        assert.equal(f16F32[0], 1.5);
        assert.ok(Number.isNaN(f16F32[1]));
        assert.equal(f16F32[2], -2.25);

        // Legacy v0.0 Dictionary extracts integer codes + dictionary strings (not NaN!)
        assert.deepEqual(extracted.dictionaries?.legacy_cat, ['alpha', 'beta']);
        const catF32 = new Float32Array(extracted.columns.legacy_cat);
        assert.equal(catF32[0], 0);
        assert.ok(Number.isNaN(catF32[1]));
        assert.equal(catF32[2], 1);

        // Row decoding preserves > i32::MAX and > 2^53 - 1 BigInt IDs & unshifted attributes
        const r1 = decodeRowFromTables(parsed, 1);
        assert.equal(r1?.rowId, 2_147_483_648);
        assert.equal(r1?.rowIdBigIntStr, undefined);

        const r2 = decodeRowFromTables(parsed, 2);
        assert.equal(r2?.rowIdBigIntStr, '9007199254740995');
        assert.equal(r2?.attributes.ts_us, 1704067200500);
        assert.equal(r2?.attributes.legacy_cat, 'beta');
    });

    it('subtracts colOrigin in BigInt before Float32 cast on high-offset Int64 columns', () => {
        const base = 1_710_000_000_000n;
        const ipc = tableToIPC(
            tableFromArrays({
                row_id: new BigUint64Array([1n, 2n]),
                x_u16: new Uint16Array([0, 65535]),
                y_u16: new Uint16Array([0, 65535]),
                z: new Uint8Array([0, 0]),
                ns_off: new BigInt64Array([base, base + 250n]),
            }),
            { format: 'stream' }
        )!;
        const parsed = parseTileTablesFromPayloads([ipc], null, (b) => b);
        const extracted = extractTileColumnsFromTables(parsed, ['ns_off'], undefined, {
            ns_off: Number(base),
        });
        const f32 = new Float32Array(extracted.columns.ns_off);
        assert.equal(f32[0], 0);
        assert.equal(f32[1], 250);
    });

    it('rejects Zstd frame headers declaring > 256 MiB before invoking WASM decompress', () => {
        // RFC 8878: Magic (4B) + FHD (FCS_Flag=3 -> 8-byte contentSize, Single_Segment=1 -> 0xE0) + 8-byte LE uint64
        const bomb = new Uint8Array(13);
        bomb.set([0x28, 0xb5, 0x2f, 0xfd, 0xe0], 0);
        const dv = new DataView(bomb.buffer);
        dv.setBigUint64(5, BigInt(MAX_ZSTD_UNCOMPRESSED_BYTES) + 1n, true);

        let wasmCalled = false;
        assert.throws(() => {
            safeZstdDecompress(bomb, () => {
                wasmCalled = true;
                return new Uint8Array(0);
            });
        }, /exceeds 256 MiB safety limit/);
        assert.equal(wasmCalled, false);

        // Valid <= 256 MiB header passes pre-check
        dv.setBigUint64(5, 1024n, true);
        validateZstdFrameHeader(bomb);
    });

    it('decodes multi-batch negative-scale Decimal128 (scale=-2), extreme negative Decimal128, and TZ Timestamps', () => {
        // Real 2-batch PyArrow 24.0 IPC stream + schema-stripped v0.1 tile payload with:
        // dec_neg_scale: pa.decimal128(10, -2) = [1200, None, -3400, 0]
        // dec_huge_neg:  pa.decimal128(38, 2)  = [-1.23456789e29, 0.05, None, -1e35]
        // ts_ns_tz:      pa.timestamp('ns', tz='America/Chicago') = [1767312000123456789, None, +2s, +3s]
        // ts_us_utc:     pa.timestamp('us', tz='UTC') = [1767312000500000, +1.5s, None, +3.5s]
        // dict_col:      2-batch Dictionary(int8, utf8) = ['catA', None, 'catB', 'catA']
        const schemaB64 =
            '/////5ACAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAEAAAAlP///wQAAAAJAAAAMAIAAPABAADAAQAAlAEAAFABAAAEAQAAsAAAAHAAAAAUAAAAEAAYAAgABgAHAAwAEAAUABAAAAAAAAEFFAAAAEgAAAAkAAAABAAAAAAAAAAIAAAAZGljdF9jb2wAAAAACAAIAAAABAAIAAAADAAAAAgADAAIAAcACAAAAAAAAAEIAAAABAAEAAQAAAA8////AAABChAAAAAcAAAABAAAAAAAAAAJAAAAdHNfdXNfdXRjAAAAxP///wAAAgAEAAAAAwAAAFVUQwB4////AAABChAAAAAkAAAABAAAAAAAAAAIAAAAdHNfbnNfdHoAAAAACAAMAAYACAAIAAAAAAADAAQAAAAPAAAAQW1lcmljYS9DaGljYWdvAMj///8AAAEHEAAAACAAAAAEAAAAAAAAAAwAAABkZWNfaHVnZV9uZWcAAAAAuP///yYAAAACAAAAEAAUAAgABgAHAAwAAAAQABAAAAAAAAEHEAAAACgAAAAEAAAAAAAAAA0AAABkZWNfbmVnX3NjYWxlAAAACAAMAAQACAAIAAAACgAAAP7///+A////AAAAAhAAAAAUAAAABAAAAAAAAAABAAAAegAAAGr///8IAAAAqP///wAAAAIQAAAAGAAAAAQAAAAAAAAABQAAAHlfdTE2AAAAlv///xAAAADU////AAAAAhAAAAAYAAAABAAAAAAAAAAFAAAAeF91MTYAAADC////EAAAABAAFAAIAAAABwAMAAAAEAAQAAAAAAAAAhAAAAAgAAAABAAAAAAAAAAGAAAAcm93X2lkAAAAAAYACAAEAAYAAABAAAAAAAAAAA==';
        const full2BatchB64 =
            '/////5ACAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAEAAAAlP///wQAAAAJAAAAMAIAAPABAADAAQAAlAEAAFABAAAEAQAAsAAAAHAAAAAUAAAAEAAYAAgABgAHAAwAEAAUABAAAAAAAAEFFAAAAEgAAAAkAAAABAAAAAAAAAAIAAAAZGljdF9jb2wAAAAACAAIAAAABAAIAAAADAAAAAgADAAIAAcACAAAAAAAAAEIAAAABAAEAAQAAAA8////AAABChAAAAAcAAAABAAAAAAAAAAJAAAAdHNfdXNfdXRjAAAAxP///wAAAgAEAAAAAwAAAFVUQwB4////AAABChAAAAAkAAAABAAAAAAAAAAIAAAAdHNfbnNfdHoAAAAACAAMAAYACAAIAAAAAAADAAQAAAAPAAAAQW1lcmljYS9DaGljYWdvAMj///8AAAEHEAAAACAAAAAEAAAAAAAAAAwAAABkZWNfaHVnZV9uZWcAAAAAuP///yYAAAACAAAAEAAUAAgABgAHAAwAAAAQABAAAAAAAAEHEAAAACgAAAAEAAAAAAAAAA0AAABkZWNfbmVnX3NjYWxlAAAACAAMAAQACAAIAAAACgAAAP7///+A////AAAAAhAAAAAUAAAABAAAAAAAAAABAAAAegAAAGr///8IAAAAqP///wAAAAIQAAAAGAAAAAQAAAAAAAAABQAAAHlfdTE2AAAAlv///xAAAADU////AAAAAhAAAAAYAAAABAAAAAAAAAAFAAAAeF91MTYAAADC////EAAAABAAFAAIAAAABwAMAAAAEAAQAAAAAAAAAhAAAAAgAAAABAAAAAAAAAAGAAAAcm93X2lkAAAAAAYACAAEAAYAAABAAAAAAAAAAP////+oAAAAFAAAAAAAAAAMABQABgAFAAgADAAMAAAAAAIEABQAAAAYAAAAAAAAAAgACgAAAAQACAAAABAAAAAAAAoAGAAMAAQACAAKAAAATAAAABAAAAACAAAAAAAAAAAAAAADAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAgAAAAAAAAAAAAAAAEAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAIAAAAAAAAAGNhdEFjYXRC/////wgCAAAUAAAAAAAAAAwAFgAGAAUACAAMAAwAAAAAAwQAGAAAAKgAAAAAAAAAAAAKABgADAAEAAgACgAAADwBAAAQAAAAAgAAAAAAAAAAAAAAEgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAABAAAAAAAAAAYAAAAAAAAAAAAAAAAAAAAGAAAAAAAAAAEAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAIAAAAAAAAAKAAAAAAAAAABAAAAAAAAADAAAAAAAAAAIAAAAAAAAABQAAAAAAAAAAAAAAAAAAAAUAAAAAAAAAAgAAAAAAAAAHAAAAAAAAAAAQAAAAAAAAB4AAAAAAAAABAAAAAAAAAAiAAAAAAAAAAAAAAAAAAAAIgAAAAAAAAAEAAAAAAAAACYAAAAAAAAAAEAAAAAAAAAoAAAAAAAAAACAAAAAAAAAAAAAAAJAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAQAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAABAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAEAAAAAAAAACgAAAAAAAAALAAAAAAAAAGQAyAAAAAAALAGQAQAAAAAAAAAAAAAAAAEAAAAAAAAADAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADfxV9v6SK8ppvD9Sxk////BQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAFc2khubAhhgAAAAAAAAAACBB/2NcRwYAYIMOZFxHBgABAAAAAAAAAAAAAAAAAAAA/////wgCAAAUAAAAAAAAAAwAFgAGAAUACAAMAAwAAAAAAwQAGAAAAKAAAAAAAAAAAAAKABgADAAEAAgACgAAADwBAAAQAAAAAgAAAAAAAAAAAAAAEgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAABAAAAAAAAAAYAAAAAAAAAAAAAAAAAAAAGAAAAAAAAAAEAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAIAAAAAAAAAKAAAAAAAAAAAAAAAAAAAACgAAAAAAAAAIAAAAAAAAABIAAAAAAAAAAEAAAAAAAAAUAAAAAAAAAAgAAAAAAAAAHAAAAAAAAAAAAAAAAAAAABwAAAAAAAAABAAAAAAAAAAgAAAAAAAAAABAAAAAAAAAIgAAAAAAAAAEAAAAAAAAACYAAAAAAAAAAAAAAAAAAAAmAAAAAAAAAACAAAAAAAAAAAAAAAJAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAEAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAQAAAAAAAAACAAAAAAAAAAAAAAAAAAAADAAAAAAAAAANAAAAAAAAAPQBWAIAAAAAvAIgAwAAAAAAAAAAAAAAAN7///////////////////8AAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAGDJC/8muSUq7xF6+ACUfvbmwIYYAF4ZMufAhhgCAAAAAAAAAAAAAAAAAAAA4ActZFxHBgABAAAAAAAAAP////8AAAAA';
        const v01StrippedB64 =
            '/////6gAAAAUAAAAAAAAAAwAFAAGAAUACAAMAAwAAAAAAgQAFAAAABgAAAAAAAAACAAKAAAABAAIAAAAEAAAAAAACgAYAAwABAAIAAoAAABMAAAAEAAAAAIAAAAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAMAAAAAAAAABAAAAAAAAAACAAAAAAAAAAAAAAAAQAAAAIAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAgAAAAAAAAAY2F0QWNhdEL/////CAIAABQAAAAAAAAADAAWAAYABQAIAAwADAAAAAADBAAYAAAAqAAAAAAAAAAAAAoAGAAMAAQACAAKAAAAPAEAABAAAAACAAAAAAAAAAAAAAASAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAEAAAAAAAAABgAAAAAAAAAAAAAAAAAAAAYAAAAAAAAAAQAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAgAAAAAAAAAoAAAAAAAAAAEAAAAAAAAAMAAAAAAAAAAgAAAAAAAAAFAAAAAAAAAAAAAAAAAAAABQAAAAAAAAACAAAAAAAAAAcAAAAAAAAAABAAAAAAAAAHgAAAAAAAAAEAAAAAAAAACIAAAAAAAAAAAAAAAAAAAAiAAAAAAAAAAQAAAAAAAAAJgAAAAAAAAAAQAAAAAAAACgAAAAAAAAAAIAAAAAAAAAAAAAAAkAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAABAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAEAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAQAAAAAAAAAKAAAAAAAAAAsAAAAAAAAAZADIAAAAAAAsAZABAAAAAAAAAAAAAAAAAQAAAAAAAAAMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADfxV9v6SK8ppvD9Sxk////BQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAFc2khubAhhgAAAAAAAAAACBB/2NcRwYAYIMOZFxHBgABAAAAAAAAAAAAAAAAAAAD/////AAAAAA==';

        const schemaBytes = b64ToBytes(schemaB64);
        const full2Bytes = b64ToBytes(full2BatchB64);

        // Verify schema-stripped v0.1 payload with negative-scale Decimal128
        const singleBatchFull = b64ToBytes(full2BatchB64);
        const v01Tables = parseTileTablesFromPayloads(
            [singleBatchFull.subarray(schemaBytes.byteLength)],
            schemaBytes,
            (x) => x
        );
        assert.equal(v01Tables[0].numRows, 4);
        void v01StrippedB64;

        // Verify self-contained 2-batch stream with globalSchemaBuffer === null AND with globalSchemaBuffer
        for (const gs of [null, schemaBytes]) {
            const tables = parseTileTablesFromPayloads([full2Bytes], gs, (x) => x);
            assert.equal(tables[0].numRows, 4);
            const extracted = extractTileColumnsFromTables(
                tables,
                ['xy_u16', 'dec_neg_scale', 'dec_huge_neg', 'ts_ns_tz', 'ts_us_utc', 'dict_col'],
                undefined,
                { ts_ns_tz: 1767312000000, ts_us_utc: 1767312000000 }
            );
            const negScaleF32 = new Float32Array(extracted.columns.dec_neg_scale);
            assert.equal(negScaleF32[0], 1200);
            assert.ok(Number.isNaN(negScaleF32[1]));
            assert.equal(negScaleF32[2], -3400);
            assert.equal(negScaleF32[3], 0);

            const hugeNegF32 = new Float32Array(extracted.columns.dec_huge_neg);
            assert.ok(hugeNegF32[0] < -1e29);
            assert.ok(Math.abs(hugeNegF32[1] - 0.05) < 1e-6);
            assert.ok(Number.isNaN(hugeNegF32[2]));
            assert.ok(hugeNegF32[3] < -9.9e34);

            const tsNsF32 = new Float32Array(extracted.columns.ts_ns_tz);
            assert.ok(Math.abs(tsNsF32[0] - 123.456789) < 1e-3);
            assert.ok(Number.isNaN(tsNsF32[1]));
            assert.equal(tsNsF32[2], 2000);
            assert.equal(tsNsF32[3], 3000);

            const row0 = decodeRowFromTables(tables, 0)!;
            const row2 = decodeRowFromTables(tables, 2)!;
            assert.equal(row0.attributes.dec_neg_scale, 1200);
            assert.equal(row2.attributes.dec_neg_scale, -3400);
            assert.equal(row0.attributes.dict_col, 'catA');
            assert.equal(row2.attributes.dict_col, 'catB');
        }

        // Also verify CustomRangeSource.getKey() hint detection in gaiaPreset
        assert.equal(
            isGaiaSourceHint({
                getKey: () => 'mem://gaia_v011_full.arrowtiles',
                getBytes: async () => ({ data: new ArrayBuffer(0) }),
            }),
            true
        );
    });

    it('imports pmtiles.worker.ts cleanly in Node v24 without ReferenceError on self or eager WASM fetch', async () => {
        const mod = await import('../../src/pmtiles.worker.ts');
        assert.ok(mod !== null && typeof mod === 'object');
    });

    it('compiles worker 512-bit category bitsets off-main-thread even when only numeric GPU columns are requested', () => {
        const table = tableFromColumns({
            row_id: columnFromArray([10n, 20n, 30n, 40n]),
            x_u16: columnFromArray(new Uint16Array([100, 200, 300, 400])),
            y_u16: columnFromArray(new Uint16Array([500, 600, 700, 800])),
            z: columnFromArray(new Uint8Array([0, 0, 0, 0])),
            deg: columnFromArray(new Float32Array([4.0, 12.0, 8.0, 31.0])),
            clusters_28: columnFromArray(new Int32Array([3, 19, 3, 27])),
            community: columnFromArray(['hep-th', null, 'cond-mat', 'q-bio'], dictionary(utf8(), int8())),
        });
        const ipc = tableToIPC(table, { format: 'stream' })!;
        const parsed = parseTileTablesFromPayloads([ipc], null, (b) => b);

        // Request ONLY numeric GPU columns (`xy_u16`, `deg`) — categorical columns are NOT extracted as GPU Float32 buffers
        const extracted = extractTileColumnsFromTables(parsed, ['xy_u16', 'deg']);
        assert.deepEqual(Object.keys(extracted.columns).sort(), ['deg', 'xy_u16']);
        assert.deepEqual(extracted.dictionaries?.community, ['hep-th', 'cond-mat', 'q-bio']);

        // Worker row index indexes both `clusters_28` (via `categoryMaxCodes`) and `community` (`Type.Dictionary` auto-fallback)
        // and accounts every byte in `idx.byteLength` (`4*4` rowIds + `4*2` xU16 + `4*2` yU16 + `4` clusters_28 + `4` community = 40 B)
        const idx = extractTileRowIndexFromTables(parsed, { clusters_28: 28 })!;
        assert.ok(idx !== null);
        assert.equal(idx.byteLength, 16 + 8 + 8 + 4 + 4);

        const slices = compileSlotBitmaskSlices(idx, new Uint32Array([20, 40]), null);
        const bitsets = compileTileCategoryBitsets(idx, slices)!;
        assert.ok(bitsets !== undefined);

        // Row 1 (`row_id=20`) has `clusters_28=19, community=null`; Row 3 (`row_id=40`) has `clusters_28=27, community='q-bio' (code 2)`
        const hasBit = (words: Uint32Array, code: number) =>
            ((words[code >>> 5] >>> (code & 31)) & 1) !== 0;
        assert.equal(hasBit(bitsets.clusters_28, 19), true);
        assert.equal(hasBit(bitsets.clusters_28, 27), true);
        assert.equal(hasBit(bitsets.clusters_28, 3), false);
        assert.equal(hasBit(bitsets.community, 2), true);
        assert.equal(hasBit(bitsets.community, 0), false);
        assert.equal(hasBit(bitsets.community, 1), false);

        // Multi-tile subset Type.Dictionary remapping: leaf tile batch only contains `['q-bio']` (local code 0),
        // which MUST remap to global index `2` (`['hep-th', 'cond-mat', 'q-bio']`) in both GPU Float32 & 512-bit bitsets!
        const leafTbl = tableFromColumns({
            row_id: columnFromArray([99n]),
            x_u16: columnFromArray(new Uint16Array([512])),
            y_u16: columnFromArray(new Uint16Array([512])),
            community: columnFromArray(['q-bio'], dictionary(utf8(), int8())),
        });
        const leafParsed = parseTileTablesFromPayloads(
            [tableToIPC(leafTbl, { format: 'stream' })!],
            null,
            (b) => b
        );
        const globalCats = { community: ['hep-th', 'cond-mat', 'q-bio'] };
        const leafExtracted = extractTileColumnsFromTables(
            leafParsed,
            ['xy_u16', 'community'],
            undefined,
            undefined,
            globalCats
        );
        assert.equal(new Float32Array(leafExtracted.columns.community)[0], 2.0);
        const leafIdx = extractTileRowIndexFromTables(leafParsed, globalCats)!;
        const leafSlices = compileSlotBitmaskSlices(leafIdx, new Uint32Array([99]), null);
        const leafBitsets = compileTileCategoryBitsets(leafIdx, leafSlices)!;
        assert.equal(hasBit(leafBitsets.community, 2), true);
        assert.equal(hasBit(leafBitsets.community, 0), false);
    });

    it('gates extractTileRowIndexFromTables sequential 0..numRows-1 fallback strictly on isLegacyV00 (Trap M-1)', () => {
        const noRowIdTbl = tableFromColumns({
            x_u16: columnFromArray(new Uint16Array([10, 20, 30])),
            y_u16: columnFromArray(new Uint16Array([40, 50, 60])),
            val: columnFromArray(new Float32Array([1.0, 2.0, 3.0])),
        });
        const parsed = parseTileTablesFromPayloads(
            [tableToIPC(noRowIdTbl, { format: 'stream' })!],
            null,
            (b) => b
        );

        // v0.1 / v0.2 default (`allowSequentialFallback = false`) MUST return null rather than fabricating 0..numRows-1
        assert.equal(extractTileRowIndexFromTables(parsed, undefined, false), null);
        assert.equal(extractTileRowIndexFromTables(parsed), null);

        // Legacy v0.0 (`allowSequentialFallback = true`) preserves sequential fallback
        const legacyIdx = extractTileRowIndexFromTables(parsed, undefined, true);
        assert.ok(legacyIdx !== null);
        assert.deepEqual(Array.from(legacyIdx.rowIds as Uint32Array), [0, 1, 2]);
    });

    it('unpacks all 6 (w=2,4,8 x shuffle/delta-shuffle) modes across all 16 allowlisted Arrow types, unaligned subarrays, and WeakSet double-unpack guard', () => {
        // Reference packer mirroring arrowtiles-engine/src/packing.rs byte-for-byte
        function packBytesReference(raw: Uint8Array, n: number, w: 2 | 4 | 8, delta: boolean): Uint8Array {
            const out = new Uint8Array(n * w);
            const dv = new DataView(raw.buffer, raw.byteOffset, n * w);
            if (w === 2) {
                let last = 0;
                for (let i = 0; i < n; i++) {
                    let v = dv.getUint16(i * 2, true);
                    if (delta) {
                        const d = (v - last) & 0xffff;
                        last = v;
                        v = ((d << 1) ^ -(d >>> 15)) & 0xffff;
                    }
                    out[i] = v & 0xff;
                    out[n + i] = (v >>> 8) & 0xff;
                }
            } else if (w === 4) {
                let last = 0;
                for (let i = 0; i < n; i++) {
                    let v = dv.getUint32(i * 4, true);
                    if (delta) {
                        const d = (v - last) >>> 0;
                        last = v;
                        v = (((d << 1) >>> 0) ^ (d & 0x80000000 ? 0xffffffff : 0)) >>> 0;
                    }
                    out[i] = v & 0xff;
                    out[n + i] = (v >>> 8) & 0xff;
                    out[2 * n + i] = (v >>> 16) & 0xff;
                    out[3 * n + i] = (v >>> 24) & 0xff;
                }
            } else {
                let last = 0n;
                const mask64 = 0xffffffffffffffffn;
                for (let i = 0; i < n; i++) {
                    let v = dv.getBigUint64(i * 8, true);
                    if (delta) {
                        const d = (v - last) & mask64;
                        last = v;
                        const sign = (d >> 63n) !== 0n ? mask64 : 0n;
                        v = ((d << 1n) & mask64) ^ sign;
                    }
                    for (let b = 0; b < 8; b++) {
                        out[b * n + i] = Number((v >> BigInt(b * 8)) & 0xffn);
                    }
                }
            }
            return out;
        }

        function splitSchemaAndBody(fullIpc: Uint8Array): { schema: Uint8Array; body: Uint8Array } {
            const dv = new DataView(fullIpc.buffer, fullIpc.byteOffset, fullIpc.byteLength);
            const metaLen = dv.getInt32(4, true);
            const splitAt = 8 + metaLen;
            return {
                schema: fullIpc.slice(0, splitAt),
                body: fullIpc.slice(splitAt),
            };
        }

        // Build a 5-row table (non-multiple-of-8 length so 8B IPC buffer padding is exercised!)
        // covering all 16 packed types + untouched types (Int8, UInt8, Bool, Decimal128, Interval, FixedSizeBinary, Utf8) + nulls
        const origTable = tableFromColumns({
            i16: columnFromArray([-32768, 0, null, 32767, -1], int16()),
            u16: columnFromArray([0, 65535, 32768, 1, 65534], uint16()),
            f16: columnFromArray([1.5, -0.5, null, 65504, -2.25], float16()),
            i32: columnFromArray([-2147483648, -1, 0, 2147483647, null], int32()),
            u32: columnFromArray([0, 4294967295, 2147483648, 1, 42], uint32()),
            f32: columnFromArray([0.0, -0.0, 3.1415927, -1e20, null], float32()),
            d32: columnFromArray([19723 * 86400000, 0, -1 * 86400000, 20000 * 86400000, null], dateDay()),
            t32s: columnFromArray([0, 3600, 86399, 12345, null], timeSecond()),
            t32ms: columnFromArray([0, 123456, 86399999, 1, null], timeMillisecond()),
            i64: columnFromArray(
                [-9223372036854775808n, -1n, 0n, 9223372036854775807n, null],
                int64()
            ),
            u64: columnFromArray(
                [0n, 18446744073709551615n, 9223372036854775808n, 4294967296n, 1n],
                uint64()
            ),
            f64: columnFromArray(
                [1700000000.125, -1700000000.875, Number.MAX_SAFE_INTEGER, 1e-300, null],
                float64()
            ),
            d64: columnFromArray([1704067200000, 0, -86400000, 1704153600000, null], dateMillisecond()),
            t64us: columnFromArray([0n, 86399999999n, 1n, 5000000000n, null], timeMicrosecond()),
            t64ns: columnFromArray([0n, 86399999999999n, 999999999n, 1n, null], timeNanosecond()),
            ts64: columnFromArray(
                [1704067200000, 1704067200500, 0, -1000, null],
                timestamp(TimeUnit.MILLISECOND)
            ),
            dur64: columnFromArray([0n, -5000000000n, 9000000000000n, 1n, null], duration(TimeUnit.NANOSECOND)),
            // Untouched types:
            i8: columnFromArray([-128, 0, 127, -1, null], int8()),
            u8: columnFromArray([0, 255, 128, 1, null], uint8()),
            b: columnFromArray([true, false, null, true, false], bool()),
            dec: columnFromArray([123.45, -67.89, 0.01, null, 999.99], decimal(12, 2)),
            ivl: columnFromArray([1, 2, 3, 4, 5], interval(0)),
            fsb: columnFromArray(
                [
                    new Uint8Array([1, 2, 3, 4]),
                    new Uint8Array([5, 6, 7, 8]),
                    new Uint8Array([9, 10, 11, 12]),
                    new Uint8Array([13, 14, 15, 16]),
                    new Uint8Array([17, 18, 19, 20]),
                ],
                fixedSizeBinary(4)
            ),
            txt: columnFromArray(['alpha', null, 'gamma', '', 'omega'], utf8()),
        });

        const baseIpc = tableToIPC(origTable, { format: 'stream' })!;
        const refParsed = tableFromIPC(baseIpc, FLECHETTE_IPC_OPTIONS);

        // Verify exact allowlist widths
        for (const f of refParsed.schema.fields) {
            const w = getPackedByteWidth(f.type);
            if (['i16', 'u16', 'f16'].includes(f.name)) assert.equal(w, 2, f.name);
            else if (['i32', 'u32', 'f32', 'd32', 't32s', 't32ms'].includes(f.name))
                assert.equal(w, 4, f.name);
            else if (['i64', 'u64', 'f64', 'd64', 't64us', 't64ns', 'ts64', 'dur64'].includes(f.name))
                assert.equal(w, 8, f.name);
            else assert.equal(w, null, `expected untouched type for ${f.name}`);
        }

        for (const mode of ['shuffle', 'delta-shuffle'] as LanePackingMode[]) {
            const ipcCopy = baseIpc.slice();
            const mutTable = tableFromIPC(ipcCopy, FLECHETTE_IPC_OPTIONS);
            // Zero null value slots before packing (matching SPEC.md §7.2.6 writer rule) & pack in-place inside ipcCopy
            for (const f of mutTable.schema.fields) {
                const w = getPackedByteWidth(f.type);
                if (!w) continue;
                const ch = mutTable.getChild(f.name)!.data[0];
                const n = ch.length;
                const bytes = new Uint8Array(ch.values.buffer, ch.values.byteOffset, n * w);
                if (ch.nullCount > 0 && ch.validity) {
                    for (let r = 0; r < n; r++) {
                        if ((ch.validity[r >> 3] & (1 << (r & 7))) === 0) {
                            bytes.fill(0, r * w, (r + 1) * w);
                        }
                    }
                }
                const packed = packBytesReference(bytes, n, w, mode === 'delta-shuffle');
                bytes.set(packed);
            }

            const { schema, body } = splitSchemaAndBody(ipcCopy);
            // Compress with Zstd WITH 4-byte XXH64 checksum enabled (`ZSTD_c_checksumFlag`)
            const zstdWithChecksum = new Uint8Array(
                zlibAny.zstdCompressSync(body, {
                    params: { [zlibAny.constants.ZSTD_c_checksumFlag]: 1 },
                })
            );
            assert.notEqual(zstdWithChecksum[4] & 0x04, 0, 'expected FHD content-checksum bit set');

            // Slice at odd offset (+3 bytes) to exercise unaligned coalesced Range subarray guard!
            const unalignedCarrier = new Uint8Array(zstdWithChecksum.byteLength + 7);
            unalignedCarrier.set(zstdWithChecksum, 3);
            const unalignedSub = unalignedCarrier.subarray(3, 3 + zstdWithChecksum.byteLength);
            assert.notEqual(unalignedSub.byteOffset % 8, 0);

            const unalignedSchemaCarrier = new Uint8Array(schema.byteLength + 5);
            unalignedSchemaCarrier.set(schema, 1);
            const unalignedSchema = unalignedSchemaCarrier.subarray(1, 1 + schema.byteLength);

            const laneCfg: WorkerLaneConfig = {
                index: 0,
                name: `test_${mode}`,
                kind: 'columns',
                isKnown: true,
                schemaBytes: unalignedSchema,
                packing: mode,
                requireChecksum: true,
            };

            const [decoded] = parseLaneTablesFromPayloads(
                [unalignedSub],
                [0],
                [laneCfg],
                (b) => new Uint8Array(zlibAny.zstdDecompressSync(b))
            );
            assert.equal(decoded.numRows, 5);

            // Calling unpackTableInPlace a second time on a cached Table MUST be a no-op!
            unpackTableInPlace(decoded, mode);

            for (const f of refParsed.schema.fields) {
                const expChild = refParsed.getChild(f.name)!;
                const gotChild = decoded.getChild(f.name)!;
                for (let r = 0; r < 5; r++) {
                    const expV = expChild.at(r);
                    const gotV = gotChild.at(r);
                    if (f.name === 'f32' && r === 1) {
                        assert.equal(Object.is(gotV, -0.0), true, 'preserves IEEE-754 -0.0 sign bit');
                    } else if (gotV instanceof Uint8Array && expV instanceof Uint8Array) {
                        assert.deepEqual(Array.from(gotV), Array.from(expV), `${mode}:${f.name}[${r}]`);
                    } else {
                        assert.equal(gotV, expV, `${mode}:${f.name}[${r}]`);
                    }
                }
            }

            // Zstd WITHOUT checksum MUST be rejected when requireChecksum=true (`v0.2`)
            const zstdNoChecksum = new Uint8Array(
                zlibAny.zstdCompressSync(body, {
                    params: { [zlibAny.constants.ZSTD_c_checksumFlag]: 0 },
                })
            );
            assert.equal(zstdNoChecksum[4] & 0x04, 0);
            assert.throws(
                () => validateZstdFrameHeader(zstdNoChecksum, true),
                /content checksum/i
            );
            assert.throws(
                () =>
                    parseLaneTablesFromPayloads(
                        [zstdNoChecksum],
                        [0],
                        [laneCfg],
                        (b) => new Uint8Array(zlibAny.zstdDecompressSync(b))
                    ),
                /content checksum/i
            );
            // Uncompressed raw Arrow IPC MUST also be rejected when requireChecksum=true
            assert.throws(() => validateZstdFrameHeader(body, true), /Zstd frame/i);
        }
    });

    it('validates SPEC.md §7 v0.2 metadata rules and matches real duckdb-arrowtiles 0.2 builder output row-for-row against v0.1', async () => {
        const v01Path = path.resolve(__dirname, '..', 'fixtures', 'real_builder_v01.arrowtiles');
        const v02Path = path.resolve(__dirname, '..', 'fixtures', 'real_builder_v02.arrowtiles');
        assert.equal(fs.existsSync(v01Path), true, 'missing real_builder_v01.arrowtiles fixture');
        assert.equal(fs.existsSync(v02Path), true, 'missing real_builder_v02.arrowtiles fixture');

        const v01Bytes = fs.readFileSync(v01Path);
        const v02Bytes = fs.readFileSync(v02Path);

        const makePm = (buf: Buffer, key: string) => {
            const decomp = async (ab: ArrayBuffer, comp: Compression): Promise<ArrayBuffer> => {
                const code = comp as number;
                if (comp === Compression.None || code === 1) return ab;
                if (comp === Compression.Gzip || code === 2) {
                    const out = decompressSync(new Uint8Array(ab));
                    return out.slice().buffer as ArrayBuffer;
                }
                if (code === 4) {
                    const out = zlibAny.zstdDecompressSync(new Uint8Array(ab));
                    return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength) as ArrayBuffer;
                }
                throw new Error(`Unsupported compression ${comp}`);
            };
            const src = {
                getKey: () => key,
                getBytes: async (offset: number, length: number) => ({
                    data: buf.buffer.slice(
                        buf.byteOffset + offset,
                        buf.byteOffset + offset + length
                    ) as ArrayBuffer,
                }),
            };
            const cache = new SharedPromiseCache(256, true, decomp);
            const tileNoDecomp = async (ab: ArrayBuffer, comp: Compression) =>
                (comp as number) === 4 ? ab : decomp(ab, comp);
            return { pm: new PMTiles(src, cache, tileNoDecomp), src, cache };
        };

        const pm01 = makePm(v01Bytes, 'v01');
        const pm02 = makePm(v02Bytes, 'v02');
        const meta01: any = await pm01.pm.getMetadata();
        const meta02: any = await pm02.pm.getMetadata();
        const hdr02 = await pm02.pm.getHeader();

        // 1. Validate real v0.2 metadata & lane catalog
        const hdrCheck = validateArchiveHeaderMetadata(meta02);
        assert.equal(hdrCheck.isV02, true);
        assert.equal(hdrCheck.isLegacyV00, false);
        assert.equal(hdrCheck.rawLaneSpecs.length, 13);

        const parsedLaneFields = hdrCheck.rawLaneSpecs.map((l) =>
            parseArrowSchemaFields(l.schemaBytes)
        );
        const catalog = validateV02LaneCatalog(
            meta02,
            hdrCheck.rawLaneSpecs,
            parsedLaneFields,
            meta02.stats
        );
        assert.equal(catalog.placeLaneIndex, 0);
        assert.equal(catalog.rowIdLaneIndex, 1);
        assert.equal(catalog.groupsColumnToLane.cat_group, 12);
        assert.ok(catalog.area !== null);
        assert.equal(catalog.area.cells, 16);

        // 2. Negative metadata validation gates (`SPEC.md` §7.1–7.7)
        assert.throws(
            () => validateArchiveHeaderMetadata({ ...meta02, version: '0.3' }),
            /minor version.*0\.3/i
        );
        assert.throws(
            () => validateArchiveHeaderMetadata({ ...meta02, version: '1.0' }),
            /major version.*1\.0/i
        );
        assert.throws(
            () => validateArchiveHeaderMetadata({ ...meta01, required_features: ['lanes'] }),
            /required_features.*lanes/i
        );
        assert.throws(
            () => validateArchiveHeaderMetadata({ ...meta01, lanes: meta02.lanes }),
            /lanes is not allowed/i
        );
        assert.throws(
            () => validateArchiveHeaderMetadata({ ...meta02, required_features: [] }),
            /must include 'lanes'/i
        );
        assert.throws(
            () => validateArchiveHeaderMetadata({ ...meta02, required_features: ['lanes', 'future-x'] }),
            /future-x/
        );
        assert.throws(
            () => validateArchiveHeaderMetadata({ ...meta02, tiling: 'rows' }),
            /tiling 'rows'/i
        );
        assert.throws(
            () => validateArchiveHeaderMetadata({ ...meta02, arrow_schema: meta01.arrow_schema }),
            /arrow_schema must not be present/i
        );

        // 3. Full 19-tile, 240-row, 13-lane decode & parity check against real_builder_v01.arrowtiles!
        const workerLaneConfigs: WorkerLaneConfig[] = catalog.lanes.map((l) => ({
            index: l.index,
            name: l.name,
            kind: l.kind,
            isKnown: l.isKnown,
            schemaBytes: l.schemaBytes,
            packing: l.packing,
            requireChecksum: true,
        }));
        const v01SchemaBytes = Uint8Array.from(Buffer.from(meta01.arrow_schema, 'base64'));
        const zstdDec = (b: Uint8Array) => new Uint8Array(zlibAny.zstdDecompressSync(b));

        async function readPiece(laneIdx: number, tileId: number): Promise<Uint8Array | null> {
            const pieceId = laneIdx * 2199023255552 + tileId;
            let dirOff = hdr02.rootDirectoryOffset;
            let dirLen = hdr02.rootDirectoryLength;
            for (let depth = 0; depth <= 3; depth++) {
                const dir = await pm02.cache.getDirectory(pm02.src, dirOff, dirLen, hdr02);
                const entry = findTile(dir, pieceId);
                if (!entry) return null;
                if (entry.runLength > 0) {
                    const res = await pm02.src.getBytes(
                        hdr02.tileDataOffset + entry.offset,
                        entry.length
                    );
                    return new Uint8Array(res.data);
                }
                dirOff = hdr02.leafDirectoryOffset + entry.offset;
                dirLen = entry.length;
            }
            return null;
        }

        // Collect all tileIds from lane 0 (`place`) in real_builder_v02.arrowtiles
        const rootDir02 = await pm02.cache.getDirectory(
            pm02.src,
            hdr02.rootDirectoryOffset,
            hdr02.rootDirectoryLength,
            hdr02
        );
        const tileIds = rootDir02
            .filter((e) => e.runLength > 0 && e.tileId < 2199023255552)
            .flatMap((e) =>
                Array.from({ length: e.runLength }, (_, k) => e.tileId + k)
            );
        assert.equal(tileIds.length, 19);

        const colLaneIndices = catalog.lanes
            .filter((l) => l.kind === 'columns')
            .map((l) => l.index);
        const cats = { cat_group: meta02.stats.cat_group.categories as string[] };

        let verifiedRows = 0;
        for (const tid of tileIds) {
            const [z, x, y] = tileIdToZxy(tid);
            const v01Tile = await pm01.pm.getZxy(z, x, y);
            assert.ok(v01Tile?.data, `missing v0.1 tile ${z}/${x}/${y}`);
            const v01Tables = parseTileTablesFromPayloads(
                [new Uint8Array(v01Tile.data)],
                v01SchemaBytes,
                (b) => safeZstdDecompress(b, zstdDec)
            );

            const v02Buffers = await Promise.all(
                colLaneIndices.map((lIdx) => readPiece(lIdx, tid))
            );
            assert.equal(v02Buffers.every((b) => b !== null), true);
            const v02Tables = parseLaneTablesFromPayloads(
                v02Buffers,
                colLaneIndices,
                workerLaneConfigs,
                zstdDec
            );
            assert.equal(v02Tables[0].numRows, v01Tables[0].numRows);

            const reqCols = ['xy_u16', 'sort_val', 'val_i16', 'val_f32', 'val_f64', 'cat_group'];
            const origins = { val_f64: meta02.stats.val_f64.min };
            const ext01 = extractTileColumnsFromTables(v01Tables, reqCols, undefined, origins, cats);
            const ext02 = extractTileColumnsFromTables(v02Tables, reqCols, undefined, origins, cats);
            for (const c of reqCols) {
                assert.deepEqual(
                    new Uint8Array(ext02.columns[c]),
                    new Uint8Array(ext01.columns[c]),
                    `GPU buffer mismatch on tile ${z}/${x}/${y} column ${c}`
                );
            }

            for (let r = 0; r < v01Tables[0].numRows; r++) {
                const row01 = decodeRowFromTables(v01Tables, r, cats)!;
                const row02 = decodeRowFromTables(v02Tables, r, cats)!;
                assert.deepEqual(row02, row01, `row mismatch at ${z}/${x}/${y}#${r}`);
                verifiedRows++;
            }
        }
        assert.equal(verifiedRows, 240);

        // 4. Also decode real Rust-built `groups.cat_group` (`w=8` tile UInt64 + `w=4` n UInt32 delta-shuffle!)
        // and real `area` lanes (`w=2` Int16/UInt16 delta-shuffle + `w=4`/`w=8` shuffle!)
        const groupsPiece = await readPiece(12, 0);
        assert.ok(groupsPiece !== null);
        const [groupsTbl] = parseLaneTablesFromPayloads(
            [groupsPiece],
            [12],
            workerLaneConfigs,
            zstdDec
        );
        let groupTotalRows = 0;
        const perCatCounts = [0, 0, 0, 0];
        let groupNullCount = 0;
        const nCol = groupsTbl.getChild('n')!;
        const codeCol = groupsTbl.getChild('code')!;
        for (let i = 0; i < groupsTbl.numRows; i++) {
            const count = Number(nCol.at(i));
            const code = codeCol.at(i);
            groupTotalRows += count;
            if (code === null || code === undefined) groupNullCount += count;
            else perCatCounts[Number(code)] += count;
        }
        assert.equal(groupTotalRows, 240);
        assert.deepEqual(perCatCounts, meta02.stats.cat_group.counts);
        assert.equal(groupNullCount, meta02.stats.cat_group.null_count);

        // Root tile 0 has deeper tiles, so all 5 area lanes (7..11) exist at tile_id = 0
        const areaPieces = await Promise.all([7, 8, 9, 10, 11].map((l) => readPiece(l, 0)));
        assert.equal(areaPieces.every((p) => p !== null), true);
        const areaTables = parseLaneTablesFromPayloads(
            areaPieces,
            [7, 8, 9, 10, 11],
            workerLaneConfigs,
            zstdDec
        );
        assert.equal(areaTables.length, 5);
        let rootAreaTotalN = 0;
        const area0N = areaTables[0].getChild('n')!;
        for (let i = 0; i < areaTables[0].numRows; i++) {
            rootAreaTotalN += Number(area0N.at(i));
        }
        assert.equal(rootAreaTotalN, 240, 'root Z=0 area grid accounts for all 240 rows');
    });

    it('skips unknown v0.2 lane kinds while preserving lane indices and exact 80-tile / 3,009-row parity across small_unknown_{first,middle,last}', async () => {
        const fs = await import('node:fs');
        const path = await import('node:path');
        const zlib = await import('node:zlib');
        const zlibAny = zlib as any;
        const { PMTiles, SharedPromiseCache, Compression, findTile, tileIdToZxy } =
            await import('pmtiles');
        const {
            inspectArchiveMetadata,
            validateArchiveHeaderMetadata,
            parseLaneTablesFromPayloads,
            extractTileColumnsFromTables,
            decodeRowFromTables,
        } = await import('../../src/workerCodec.ts');

        const openBuf = (relPath: string) => {
            const bytes = fs.readFileSync(path.resolve(process.cwd(), relPath));
            const ab = bytes.buffer.slice(
                bytes.byteOffset,
                bytes.byteOffset + bytes.byteLength
            ) as ArrayBuffer;
            const src = {
                getKey: () => relPath,
                getBytes: async (offset: number, length: number) => ({
                    data: ab.slice(offset, offset + length),
                }),
            };
            const decomp = async (buf: ArrayBuffer, comp: any): Promise<ArrayBuffer> => {
                if (comp === Compression.None || (comp as number) === 1) return buf;
                if (comp === Compression.Gzip || (comp as number) === 2) {
                    const out = zlib.gunzipSync(new Uint8Array(buf));
                    return out.buffer.slice(
                        out.byteOffset,
                        out.byteOffset + out.byteLength
                    ) as ArrayBuffer;
                }
                if ((comp as number) === 4) {
                    const out = zlibAny.zstdDecompressSync(new Uint8Array(buf));
                    return out.buffer.slice(
                        out.byteOffset,
                        out.byteOffset + out.byteLength
                    ) as ArrayBuffer;
                }
                throw new Error(`Unsupported compression ${comp}`);
            };
            const cache = new SharedPromiseCache(256, true, decomp);
            return { pm: new PMTiles(src, cache, decomp), src, cache };
        };

        async function readPiece(
            inst: ReturnType<typeof openBuf>,
            hdr: any,
            laneIdx: number,
            tileId: number
        ): Promise<Uint8Array | null> {
            const pieceId = laneIdx * 2199023255552 + tileId;
            let dirOff = hdr.rootDirectoryOffset;
            let dirLen = hdr.rootDirectoryLength;
            for (let depth = 0; depth <= 3; depth++) {
                const dir = await inst.cache.getDirectory(inst.src, dirOff, dirLen, hdr);
                const entry = findTile(dir, pieceId);
                if (!entry) return null;
                if (entry.runLength > 0) {
                    const res = await inst.src.getBytes(
                        hdr.tileDataOffset + entry.offset,
                        entry.length
                    );
                    return new Uint8Array(res.data);
                }
                dirOff = hdr.leafDirectoryOffset + entry.offset;
                dirLen = entry.length;
            }
            return null;
        }

        const plain = openBuf('tests/fixtures/small_plain.arrowtiles');
        const plainHdr = await plain.pm.getHeader();
        const plainMeta: any = await plain.pm.getMetadata();
        const plainInspected = inspectArchiveMetadata(plainMeta);
        const plainCat = plainInspected.v02Catalog!;
        assert.ok(plainCat !== null);
        assert.equal(plainCat.skippedLanes.length, 0);

        // Negative gates (DONE WHEN #2): missing/empty kind, repeated/empty name, known lane with unknown packing/missing schema, 0.3, unknown required_features
        const sampleLane = plainMeta.lanes[0];
        assert.throws(
            () =>
                validateArchiveHeaderMetadata({
                    ...plainMeta,
                    lanes: [{ name: 'bad_no_kind', schema: sampleLane.schema }],
                }),
            /lanes\[0\]\.kind must be a non-empty string/i
        );
        assert.throws(
            () =>
                validateArchiveHeaderMetadata({
                    ...plainMeta,
                    lanes: [{ name: 'bad_empty_kind', kind: '', schema: sampleLane.schema }],
                }),
            /lanes\[0\]\.kind must be a non-empty string/i
        );
        assert.throws(
            () =>
                validateArchiveHeaderMetadata({
                    ...plainMeta,
                    lanes: [{ name: '', kind: 'by_row' }, ...plainMeta.lanes],
                }),
            /lanes\[0\]\.name must be a unique non-empty string/i
        );
        assert.throws(
            () =>
                validateArchiveHeaderMetadata({
                    ...plainMeta,
                    lanes: [{ name: sampleLane.name, kind: 'by_row' }, ...plainMeta.lanes],
                }),
            /unique non-empty string/i
        );
        assert.throws(
            () =>
                validateArchiveHeaderMetadata({
                    ...plainMeta,
                    lanes: [
                        { ...sampleLane, packing: 'lz4' },
                        ...plainMeta.lanes.slice(1),
                    ],
                }),
            /packing.*lz4.*unknown/i
        );
        assert.throws(
            () =>
                validateArchiveHeaderMetadata({
                    ...plainMeta,
                    lanes: [
                        { name: sampleLane.name, kind: 'columns' },
                        ...plainMeta.lanes.slice(1),
                    ],
                }),
            /schema/i
        );
        assert.throws(
            () => validateArchiveHeaderMetadata({ ...plainMeta, version: '0.3' }),
            /minor version.*0\.3/i
        );
        assert.throws(
            () =>
                validateArchiveHeaderMetadata({
                    ...plainMeta,
                    required_features: ['lanes', 'links'],
                }),
            /required_features.*links/i
        );

        // Collect all 80 tileIds from small_plain's place lane
        const zstdDec = (b: Uint8Array) => new Uint8Array(zlibAny.zstdDecompressSync(b));
        const plainRoot = await plain.cache.getDirectory(
            plain.src,
            plainHdr.rootDirectoryOffset,
            plainHdr.rootDirectoryLength,
            plainHdr
        );
        const placeStart = plainCat.placeLaneIndex * 2199023255552;
        const placeEnd = (plainCat.placeLaneIndex + 1) * 2199023255552;
        const tileIds = plainRoot
            .filter((e) => e.runLength > 0 && e.tileId >= placeStart && e.tileId < placeEnd)
            .flatMap((e) =>
                Array.from({ length: e.runLength }, (_, k) => e.tileId - placeStart + k)
            );
        assert.equal(tileIds.length, 80);

        const plainConfigs = plainCat.lanes.map((l) => ({
            index: l.index,
            name: l.name,
            kind: l.kind,
            isKnown: l.isKnown,
            schemaBytes: l.schemaBytes,
            packing: l.packing,
            requireChecksum: true,
        }));
        const plainColLanes = plainCat.lanes
            .filter((l) => l.kind === 'columns')
            .map((l) => l.index);
        const reqCols = ['xy_u16', ...plainInspected.sessionData.schemaFields];
        const cats = plainInspected.sessionData.categories;
        const origins = plainInspected.sessionData.colOrigins;

        const variants: { file: string; expectedUnknownIndices: number[] }[] = [
            {
                file: 'tests/fixtures/small_unknown_first.arrowtiles',
                expectedUnknownIndices: [0, 1],
            },
            {
                file: 'tests/fixtures/small_unknown_middle.arrowtiles',
                expectedUnknownIndices: [
                    plainMeta.lanes.findIndex((l: any) => l.name === 'area.0'),
                    plainMeta.lanes.findIndex((l: any) => l.name === 'area.0') + 1,
                ],
            },
            {
                file: 'tests/fixtures/small_unknown_last.arrowtiles',
                expectedUnknownIndices: [plainMeta.lanes.length, plainMeta.lanes.length + 1],
            },
        ];

        for (const variant of variants) {
            const unk = openBuf(variant.file);
            const unkHdr = await unk.pm.getHeader();
            const unkMeta: any = await unk.pm.getMetadata();
            const unkInspected = inspectArchiveMetadata(unkMeta);
            const unkCat = unkInspected.v02Catalog!;
            assert.ok(unkCat !== null);

            // Lane list keeps unknown lanes in-place (`plain + 2` total lanes)
            assert.equal(unkCat.lanes.length, plainCat.lanes.length + 2);
            assert.deepEqual(
                unkCat.skippedLanes.map((l) => l.index),
                variant.expectedUnknownIndices
            );
            assert.deepEqual(
                unkCat.lanes.map((l) => l.index),
                Array.from({ length: unkCat.lanes.length }, (_, i) => i)
            );
            assert.deepEqual(
                unkInspected.sessionData.schemaFields,
                plainInspected.sessionData.schemaFields
            );

            const unkConfigs = unkCat.lanes.map((l) => ({
                index: l.index,
                name: l.name,
                kind: l.kind,
                isKnown: l.isKnown,
                schemaBytes: l.schemaBytes,
                packing: l.packing,
                requireChecksum: true,
            }));
            const unkColLanes = unkCat.lanes
                .filter((l) => l.kind === 'columns')
                .map((l) => l.index);

            // Attempting to decode an unknown lane throws cleanly
            assert.throws(
                () =>
                    parseLaneTablesFromPayloads(
                        [new Uint8Array([1, 2, 3])],
                        [variant.expectedUnknownIndices[0]],
                        unkConfigs,
                        zstdDec
                    ),
                /unknown kind/i
            );

            // Full 80-tile, 3,009-row comparison against small_plain!
            let totalRows = 0;
            for (const tid of tileIds) {
                const [z, x, y] = tileIdToZxy(tid);
                const plainSlices = await Promise.all(
                    plainColLanes.map((lIdx) => readPiece(plain, plainHdr, lIdx, tid))
                );
                const unkSlices = await Promise.all(
                    unkColLanes.map((lIdx) => readPiece(unk, unkHdr, lIdx, tid))
                );
                const plainTables = parseLaneTablesFromPayloads(
                    plainSlices,
                    plainColLanes,
                    plainConfigs,
                    zstdDec
                );
                const unkTables = parseLaneTablesFromPayloads(
                    unkSlices,
                    unkColLanes,
                    unkConfigs,
                    zstdDec
                );
                assert.equal(unkTables[0].numRows, plainTables[0].numRows);

                const extPlain = extractTileColumnsFromTables(
                    plainTables,
                    reqCols,
                    undefined,
                    origins,
                    cats
                );
                const extUnk = extractTileColumnsFromTables(
                    unkTables,
                    reqCols,
                    undefined,
                    origins,
                    cats
                );
                for (const c of reqCols) {
                    assert.deepEqual(
                        new Uint8Array(extUnk.columns[c]),
                        new Uint8Array(extPlain.columns[c]),
                        `${variant.file} tile ${z}/${x}/${y} column ${c} mismatch`
                    );
                }

                for (let r = 0; r < plainTables[0].numRows; r++) {
                    const rPlain = decodeRowFromTables(plainTables, r, cats);
                    const rUnk = decodeRowFromTables(unkTables, r, cats);
                    assert.deepEqual(
                        rUnk,
                        rPlain,
                        `${variant.file} tile ${z}/${x}/${y} row ${r} mismatch`
                    );
                    totalRows++;
                }
            }
            assert.equal(totalRows, 3009);
        }
    });
});

describe('Step 2A — SPEC.md §7.5 Mode 2 area grid matching, 64-bit cell projection, mixed quadrants & real Gaia subtraction', () => {
    it('matches Mode 2 area grids declaratively (!grid.split && sum.column === field && !sum.weight) with 0 domain hardcoding', () => {
        const areaMeta = {
            cells: 32,
            grids: [
                {
                    lane: 9,
                    sums: [
                        { name: 'val_a', column: 'metric_alpha', lane: 10 },
                        {
                            name: 'weighted_alpha',
                            column: 'metric_alpha',
                            weight: { column: 'w_col' },
                            lane: 11,
                        },
                    ],
                },
                {
                    lane: 12,
                    split: { column: 'mag_col', step: 2 },
                    sums: [
                        { name: 'split_unweighted', column: 'split_only_col', lane: 13 },
                        {
                            name: 'flux',
                            weight: { column: 'mag_col', pow10: -0.4 },
                            lane: 14,
                        },
                    ],
                },
            ],
        };

        const all = listMode2AreaMatches(areaMeta);
        assert.deepEqual(Object.keys(all), ['metric_alpha']);
        assert.deepEqual(matchMode2AreaGrid(areaMeta, 'metric_alpha'), {
            cells: 32,
            gridLane: 9,
            sumLane: 10,
            column: 'metric_alpha',
        });
        // Split grids, weighted sums, and unsummarized columns must NOT match Mode 2
        assert.equal(matchMode2AreaGrid(areaMeta, 'split_only_col'), null);
        assert.equal(matchMode2AreaGrid(areaMeta, 'unsummarized_col'), null);
        assert.equal(matchMode2AreaGrid(areaMeta, ''), null);
        assert.equal(matchMode2AreaGrid(null, 'metric_alpha'), null);
    });

    it('matches exact BigInt SPEC.md §7.5.3 cell projection across all 65,536 u16 values at extreme e = 28 (a=20, C=256, z=0) and e < 0', () => {
        const cells = 256; // q = 8
        const areaZ = 20;
        const z = 0;
        const e = 28n;
        const twoPowE = 1n << e;
        const maxInside = twoPowE - 1n;

        for (let u = 0; u <= 65535; u++) {
            const insideBig = (BigInt(u) * twoPowE) / 65535n;
            const clampedBig = insideBig > maxInside ? maxInside : insideBig;
            const expectedAx = Number(clampedBig >> 8n);
            const expectedCx = Number(clampedBig & 255n);

            const proj = projectRowToAreaCell64(z, 0, 0, u, 65535 - u, areaZ, cells);
            assert.equal(proj.ax, expectedAx, `ax mismatch at u=${u}`);
            assert.equal(proj.cx, expectedCx, `cx mismatch at u=${u}`);
        }

        // Edge clamp at u = 65535 must stay inside tile tx (never spill into tx + 1!)
        const edge = projectRowToAreaCell64(2, 3, 1, 65535, 65535, 5, 32);
        // tx=3 at z=2 covers ax in [24..31] at areaZ=5
        assert.equal(edge.ax, 31);
        assert.equal(edge.cx, 31);
        assert.equal(edge.ay, 15);
        assert.equal(edge.cy, 31);

        // Finer loaded descendant (e < 0: areaZ = 1, C = 4 -> q = 2, z = 5 -> e = 1 + 2 - 5 = -2)
        const finer = projectRowToAreaCell64(5, 19, 27, 65535, 0, 1, 4);
        // gx = floor(19 / 4) = 4 -> ax = 1, cx = 0; gy = floor(27 / 4) = 6 -> ay = 1, cy = 2
        assert.equal(finer.ax, 1);
        assert.equal(finer.cx, 0);
        assert.equal(finer.ay, 1);
        assert.equal(finer.cy, 2);
        assert.equal(finer.cell, 2 * 4 + 0);
    });

    it('handles mixed child quadrants (ready child grid + rendered leaf child + unloaded leaf fallback + in-flight child hold) without overlap or holes', () => {
        // Parent 0/0/0 has a ready area grid.
        // Its 4 children at z = 1:
        // - 1/0/0 (top-left): has its own ready area grid -> covered by 1/0/0!
        // - 1/1/0 (top-right): absent area grid (sparse leaf) AND 1/1/0 points ARE rendered -> nothing hidden!
        // - 1/0/1 (bottom-left): absent area grid (sparse leaf) AND 1/0/1 points are NOT rendered yet -> fallback to 0/0/0 bottom-left!
        // - 1/1/1 (bottom-right): area grid still in flight (neither ready nor absent) -> fallback to 0/0/0 bottom-right + requested in neededTiles!
        const plan = selectDisjointAreaRegions({
            normBounds: { minU: 0, maxU: 1, minV: 0, maxV: 1 },
            targetAreaZ: 1,
            archiveMaxZoom: 4,
            readyAreaKeys: new Set(['0/0/0', '1/0/0']),
            absentAreaKeys: new Set(['1/1/0', '1/0/1']),
            renderedPointKeys: new Set(['0/0/0', '1/1/0']),
            knownEmptyPointKeys: new Set(),
        });

        // Bottom two quadrants (1/0/1 + 1/1/1) merge into 0/0/0 [0..1] x [0.5..1], plus 1/0/0 [0..1] x [0..1] (= norm [0..0.5] x [0..0.5]),
        // while top-right 1/1/0 ([0.5..1] x [0..0.5]) emits NO region at all!
        assert.equal(plan.regions.length, 2);
        const parentFallback = plan.regions.find((r) => r.key === '0/0/0');
        const childGrid = plan.regions.find((r) => r.key === '1/0/0');
        assert.ok(parentFallback);
        assert.ok(childGrid);
        assert.deepEqual(
            [parentFallback.normX0, parentFallback.normX1, parentFallback.normY0, parentFallback.normY1],
            [0, 1, 0.5, 1]
        );
        assert.deepEqual(
            [childGrid.normX0, childGrid.normX1, childGrid.normY0, childGrid.normY1],
            [0, 0.5, 0, 0.5]
        );
        // Only 1/1/1 should be requested (`1/1/0` and `1/0/1` are already known absent)
        assert.deepEqual(
            plan.neededTiles.map((t) => t.key),
            ['1/1/1']
        );
    });

    it('preserves negative residual sums when n_rem > 0, clamps Float32 rounding leftovers to 0 when n_rem <= 0, and preserves 1D-RTO high-offset precision', () => {
        const C = 4;
        const n = new Uint32Array(16);
        const sum = new Float64Array(16);
        // Cell 0: 3 rows with negative values (-30, -20, -10 -> sum = -60); 1 row (-30) loaded -> n_rem = 2, remSum = -30 (mean = -15)
        n[0] = 3;
        sum[0] = -60.0;
        // Cell 1: 2 rows fully loaded, plus +0.0625 Float32 leftover -> n_rem = 0 -> must clamp BOTH count and sum to 0!
        n[1] = 2;
        sum[1] = 200.0625;
        // Cell 2: High-offset narrow-span 1D RTO (colOrigin = 1_700_000_000, values 1_700_000_001.25 and 1_700_000_003.75)
        const origin = 1_700_000_000.0;
        n[2] = 2;
        sum[2] = (origin + 1.25) + (origin + 3.75);

        const decodedGrids = new Map<string, DecodedAreaGrid>([
            ['0/0/0', { cells: C, n, sum, byteLength: n.byteLength + sum.byteLength }],
        ]);

        // Loaded tile 0/0/0 has:
        // - row 0 in cell 0: val = -30.0
        // - row 1 in cell 0: val = NaN (must be excluded from BOTH n and sum!)
        // - row 2 & 3 in cell 1 (`cx=1, cy=0 -> u = 20000, v = 1000`): vals = 100, 100
        // - row 4 in cell 2 (`cx=2, cy=0 -> u = 40000, v = 1000`): val = origin + 1.25
        const xyU32 = new Uint32Array([
            1000 | (1000 << 16),
            1000 | (1000 << 16),
            20000 | (1000 << 16),
            20000 | (1000 << 16),
            40000 | (1000 << 16),
        ]);
        const valsNeg = new Float64Array([-30.0, Number.NaN, 100.0, 100.0, 0.0]);
        const tileRowsNeg = new Map<string, WorkerTileAreaRows>([
            [
                '0/0/0',
                {
                    z: 0,
                    tx: 0,
                    ty: 0,
                    numRows: 4, // first 4 rows for negative test
                    xyU32,
                    cols: new Map([['rv', valsNeg]]),
                },
            ],
        ]);

        const outNeg = computeAreaResidualCells({
            cells: C,
            colName: 'rv',
            colOrigin: 0,
            distinctAreaTiles: [{ z: 0, tx: 0, ty: 0, key: '0/0/0' }],
            decodedGrids,
            renderedTileKeys: ['0/0/0'],
            tileRowsMap: tileRowsNeg,
        });
        assert.equal(outNeg[0], 2); // NaN row was NOT subtracted!
        assert.equal(outNeg[1], -30.0); // Negative residual sum preserved!
        assert.equal(outNeg[2], 0); // Cell 1 n_rem == 0
        assert.equal(outNeg[3], 0); // Cell 1 Float32 leftover clamped to exact 0!

        // Now test high-offset narrow-span 1D RTO on cell 2
        const valsRto = new Float64Array([Number.NaN, Number.NaN, Number.NaN, Number.NaN, origin + 1.25]);
        const tileRowsRto = new Map<string, WorkerTileAreaRows>([
            [
                '0/0/0',
                {
                    z: 0,
                    tx: 0,
                    ty: 0,
                    numRows: 5,
                    xyU32,
                    cols: new Map([['ts', valsRto]]),
                },
            ],
        ]);
        const outRto = computeAreaResidualCells({
            cells: C,
            colName: 'ts',
            colOrigin: origin,
            distinctAreaTiles: [{ z: 0, tx: 0, ty: 0, key: '0/0/0' }],
            decodedGrids,
            renderedTileKeys: ['0/0/0'],
            tileRowsMap: tileRowsRto,
        });
        assert.equal(outRto[2 * 2], 1); // 1 row remaining in cell 2
        assert.ok(Math.abs(outRto[2 * 2 + 1] - 3.75) < 1e-5); // Exact 3.75 preserved despite 1.7e9 offset!
    });

    it('distinguishes failedAreaKeys (network/checksum error -> fallback without retry) from absentAreaKeys (SPEC.md §7.5.1 leaf -> nothing_hidden)', () => {
        // Both `0/0/0` and all 4 `1/x/y` point tiles are rendered (`selfAndAncComplete === true`),
        // while `Z >= 2` deeper point tiles exist below `1/0/0` and `1/1/0`.
        // - `1/1/0`: failed with HTTP 500 (`failedAreaKeys`) -> MUST fall back to `0/0/0` top-right
        //   quadrant `[0.5, 1.0] x [0.0, 0.5]` (NOT punch a blank `nothing_hidden` hole!) and MUST NOT
        //   appear in `neededTiles` (`0` retry storm!).
        // - `1/0/0`: failed with HTTP 500 (`failedAreaKeys`), while its 4 `Z = 2` children (`2/0..1/0..1`)
        //   ARE ready -> MUST walk through `1/0/0` and cover top-left `[0.0, 0.5]^2` with the 4 `Z = 2` grids!
        // - `1/0/1` & `1/1/1`: genuinely absent in PMTiles directory (`absentAreaKeys`) -> `nothing_hidden`!
        const plan = selectDisjointAreaRegions({
            normBounds: { minU: 0, maxU: 1, minV: 0, maxV: 1 },
            targetAreaZ: 2,
            archiveMaxZoom: 4,
            readyAreaKeys: new Set(['0/0/0', '2/0/0', '2/1/0', '2/0/1', '2/1/1']),
            absentAreaKeys: new Set(['1/0/1', '1/1/1']),
            failedAreaKeys: new Set(['1/0/0', '1/1/0', '2/2/0', '2/3/0', '2/2/1', '2/3/1']),
            renderedPointKeys: new Set(['0/0/0', '1/0/0', '1/1/0', '1/0/1', '1/1/1']),
            knownEmptyPointKeys: new Set(),
        });

        assert.deepEqual(plan.neededTiles, []); // 0 retries on failed pieces!
        const z0Fallback = plan.regions.filter((r) => r.key === '0/0/0');
        assert.equal(z0Fallback.length, 1);
        assert.deepEqual(
            [z0Fallback[0].qx0, z0Fallback[0].qx1, z0Fallback[0].qy0, z0Fallback[0].qy1],
            [0.5, 1, 0, 0.5]
        );
        const z2Children = plan.regions.filter((r) => r.z === 2).map((r) => r.key).sort();
        assert.deepEqual(z2Children, ['2/0/0', '2/0/1', '2/1/0', '2/1/1']);
        assert.equal(plan.fullyCovered, true);
        assert.equal(plan.hasFailedUncovered, false);

        // Root partial-quadrant failure (`0/0/0` failed + 3 of 4 `Z = 1` children failed while `1/0/0` is ready):
        // keeps `1/0/0` in `regions` so the ready quadrant renders, while reporting `fullyCovered === false`
        // and `hasFailedUncovered === true` so `getDensityInfo()` never claims `'exact'` or `'estimate'`!
        const rootPartialFailed = selectDisjointAreaRegions({
            normBounds: { minU: 0, maxU: 1, minV: 0, maxV: 1 },
            targetAreaZ: 1,
            archiveMaxZoom: 4,
            readyAreaKeys: new Set(['1/0/0']),
            absentAreaKeys: new Set(),
            failedAreaKeys: new Set(['0/0/0', '1/1/0', '1/0/1', '1/1/1']),
            renderedPointKeys: new Set(['0/0/0']),
            knownEmptyPointKeys: new Set(),
        });
        assert.deepEqual(
            rootPartialFailed.regions.map((r) => r.key),
            ['1/0/0']
        );
        assert.deepEqual(rootPartialFailed.neededTiles, []);
        assert.equal(rootPartialFailed.fullyCovered, false);
        assert.equal(rootPartialFailed.hasFailedUncovered, true);

        // Root `0/0/0` failed while `1/1/0` is still loading (`neededTiles` non-empty):
        // `fullyCovered === false`, `hasFailedUncovered === false` (`'area_loading'`, not `'area_failed'`)!
        const rootPartialLoading = selectDisjointAreaRegions({
            normBounds: { minU: 0, maxU: 1, minV: 0, maxV: 1 },
            targetAreaZ: 1,
            archiveMaxZoom: 4,
            readyAreaKeys: new Set(['1/0/0']),
            absentAreaKeys: new Set(),
            failedAreaKeys: new Set(['0/0/0']),
            renderedPointKeys: new Set(['0/0/0']),
            knownEmptyPointKeys: new Set(),
        });
        assert.equal(rootPartialLoading.fullyCovered, false);
        assert.equal(rootPartialLoading.hasFailedUncovered, false);
        assert.deepEqual(
            rootPartialLoading.neededTiles.map((t) => t.key),
            ['1/1/0', '1/0/1', '1/1/1']
        );

        // Root `0/0/0` failed while all 4 `Z = 1` children ARE ready -> 100% covered (`fullyCovered === true`)!
        const rootCoveredByChildren = selectDisjointAreaRegions({
            normBounds: { minU: 0, maxU: 1, minV: 0, maxV: 1 },
            targetAreaZ: 1,
            archiveMaxZoom: 4,
            readyAreaKeys: new Set(['1/0/0', '1/1/0', '1/0/1', '1/1/1']),
            absentAreaKeys: new Set(),
            failedAreaKeys: new Set(['0/0/0']),
            renderedPointKeys: new Set(['0/0/0']),
            knownEmptyPointKeys: new Set(),
        });
        assert.equal(rootCoveredByChildren.fullyCovered, true);
        assert.equal(rootCoveredByChildren.hasFailedUncovered, false);

        // Deep-zoom `'nothing_hidden'` (`regions === []` because all leaf point tiles in view are rendered):
        const nothingHidden = selectDisjointAreaRegions({
            normBounds: { minU: 0, maxU: 0.5, minV: 0, maxV: 0.5 },
            targetAreaZ: 1,
            archiveMaxZoom: 1,
            readyAreaKeys: new Set(),
            absentAreaKeys: new Set(),
            failedAreaKeys: new Set(['0/0/0']),
            renderedPointKeys: new Set(['0/0/0', '1/0/0']),
            knownEmptyPointKeys: new Set(),
        });
        assert.deepEqual(nothingHidden.regions, []);
        assert.equal(nothingHidden.fullyCovered, true);
        assert.equal(nothingHidden.hasFailedUncovered, false);
    });

    it('verifies exact 0-row leftover and Z=0..2 -> Z=4 (e=9 > 5) residual accuracy across all 149,942 stars of real gaia_sample.arrowtiles', async () => {
        const __dirname = path.dirname(fileURLToPath(import.meta.url));
        const gaiaV02Path = path.resolve(
            __dirname,
            '..',
            '..',
            '..',
            'duckdb-arrowtiles',
            'logs',
            'assets',
            'v02_test_files',
            'gaia_sample.arrowtiles'
        );
        if (!fs.existsSync(gaiaV02Path)) return;

        const zstdDec = (raw: Uint8Array): Uint8Array =>
            new Uint8Array((zlib as any).zstdDecompressSync(raw));
        const fd = fs.openSync(gaiaV02Path, 'r');
        try {
            const src = {
                getKey: () => gaiaV02Path,
                getBytes: async (offset: number, length: number) => {
                    const buf = Buffer.alloc(length);
                    const n = fs.readSync(fd, buf, 0, length, offset);
                    return {
                        data: buf.buffer.slice(buf.byteOffset, buf.byteOffset + n) as ArrayBuffer,
                    };
                },
            };
            const decomp = async (ab: ArrayBuffer, comp: Compression): Promise<ArrayBuffer> => {
                const code = comp as number;
                if (comp === Compression.None || code === 1) return ab;
                if (comp === Compression.Gzip || code === 2) {
                    const out = decompressSync(new Uint8Array(ab));
                    return out.slice().buffer as ArrayBuffer;
                }
                const out = zstdDec(new Uint8Array(ab));
                return out.slice().buffer as ArrayBuffer;
            };
            const cache = new SharedPromiseCache(512, true, decomp);
            const pm = new PMTiles(src, cache, decomp);
            const header = await pm.getHeader();
            const metadata: any = await pm.getMetadata();

            const hdrMeta = validateArchiveHeaderMetadata(metadata);
            const parsedFields = hdrMeta.rawLaneSpecs.map((s) =>
                s.isKnown ? parseArrowSchemaFields(s.schemaBytes) : []
            );
            const catalog = validateV02LaneCatalog(
                metadata,
                hdrMeta.rawLaneSpecs,
                parsedFields,
                metadata.stats
            );
            const match = catalog.mode2AreaMatches['teff_gspphot'];
            assert.ok(match, 'Expected teff_gspphot Mode 2 area match in gaia_sample.arrowtiles');
            assert.equal(match.cells, 32);

            const laneConfigs: WorkerLaneConfig[] = catalog.lanes.map((l) => ({
                index: l.index,
                name: l.name,
                kind: l.kind,
                isKnown: l.isKnown,
                schemaBytes: l.schemaBytes,
                packing: l.packing,
                requireChecksum: true,
            }));

            const STEP = 2199023255552;
            const entriesByLane = new Map<number, Map<number, { offset: number; length: number }>>();
            const walkDir = async (dirOff: number, dirLen: number) => {
                if (!dirLen || dirLen <= 0) return;
                const entries = await cache.getDirectory(src, dirOff, dirLen, header);
                for (const e of entries) {
                    if (e.runLength > 0) {
                        for (let r = 0; r < e.runLength; r++) {
                            const pid = e.tileId + r;
                            const lane = Math.floor(pid / STEP);
                            const tid = pid - lane * STEP;
                            let m = entriesByLane.get(lane);
                            if (!m) {
                                m = new Map();
                                entriesByLane.set(lane, m);
                            }
                            m.set(tid, {
                                offset: header.tileDataOffset + e.offset,
                                length: e.length,
                            });
                        }
                    } else {
                        await walkDir(header.leafDirectoryOffset + e.offset, e.length);
                    }
                }
            };
            await walkDir(header.rootDirectoryOffset, header.rootDirectoryLength);

            const readRaw = (loc: { offset: number; length: number }): Uint8Array => {
                const buf = Buffer.alloc(loc.length);
                fs.readSync(fd, buf, 0, loc.length, loc.offset);
                return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
            };

            const placeMap = entriesByLane.get(catalog.placeLaneIndex)!;
            const teffColLane = catalog.columnToLane['teff_gspphot'];
            const teffMap = entriesByLane.get(teffColLane)!;
            const tileRowsMap = new Map<string, WorkerTileAreaRows>();
            const allTileKeys: string[] = [];
            const tier0Keys: string[] = [];
            const areaColsSet = new Set(['teff_gspphot']);

            for (const [tid, pLoc] of placeMap.entries()) {
                const [z, tx, ty] = tileIdToZxy(tid);
                const key = `${z}/${tx}/${ty}`;
                const tLoc = teffMap.get(tid)!;
                const tables = parseLaneTablesFromPayloads(
                    [readRaw(pLoc), readRaw(tLoc)],
                    [catalog.placeLaneIndex, teffColLane],
                    laneConfigs,
                    zstdDec
                );
                const ext = extractTileColumnsFromTables(
                    tables,
                    ['xy_u16', 'teff_gspphot'],
                    undefined,
                    undefined,
                    undefined,
                    true,
                    { retainXY: true, areaColumns: areaColsSet }
                );
                const ac = ext.areaColBuffers!['teff_gspphot'];
                tileRowsMap.set(key, {
                    z,
                    tx,
                    ty,
                    numRows: ext.numRows,
                    xyU32: new Uint32Array(ext.areaXyBuffer!),
                    cols: new Map([
                        [
                            'teff_gspphot',
                            ac.isFloat64
                                ? new Float64Array(ac.buffer)
                                : new Float32Array(ac.buffer),
                        ],
                    ]),
                });
                allTileKeys.push(key);
                if (z <= 2) tier0Keys.push(key);
            }

            const gridPieceMap = entriesByLane.get(match.gridLane)!;
            const sumPieceMap = entriesByLane.get(match.sumLane)!;
            const decodedGrids = new Map<string, DecodedAreaGrid>();
            const allAreaCoords: { z: number; tx: number; ty: number; key: string }[] = [];

            for (const [tid, gLoc] of gridPieceMap.entries()) {
                const sLoc = sumPieceMap.get(tid)!;
                const [z, tx, ty] = tileIdToZxy(tid);
                const key = `${z}/${tx}/${ty}`;
                const grid = parseAreaGridAndSumTables(
                    readRaw(gLoc),
                    readRaw(sLoc),
                    match.gridLane,
                    match.sumLane,
                    match.cells,
                    laneConfigs,
                    zstdDec
                );
                decodedGrids.set(key, grid);
                allAreaCoords.push({ z, tx, ty, key });
            }
            assert.ok(allAreaCoords.length > 20);

            // 1. Subtracting 100% of tiles (Z=0..7) must leave EXACTLY 0 count and 0.0 sum in EVERY cell!
            const zeroResidual = computeAreaResidualCells({
                cells: 32,
                colName: 'teff_gspphot',
                colOrigin: 0,
                distinctAreaTiles: allAreaCoords,
                decodedGrids,
                renderedTileKeys: allTileKeys,
                tileRowsMap,
            });
            for (let i = 0; i < zeroResidual.length; i++) {
                assert.equal(zeroResidual[i], 0, `Non-zero leftover at index ${i}`);
            }

            // 2. Subtracting Z=0..2 from Z=4 area grids (e = 4 + 5 - 0 = 9 > 5!) must match exact hidden Z=3..7 stars!
            const z4Areas = allAreaCoords.filter((c) => c.z === 4);
            assert.ok(z4Areas.length > 0);
            const z4Res = computeAreaResidualCells({
                cells: 32,
                colName: 'teff_gspphot',
                colOrigin: 5000,
                distinctAreaTiles: z4Areas,
                decodedGrids,
                renderedTileKeys: tier0Keys,
                tileRowsMap,
            });

            // Independently accumulate ground-truth Z >= 3 hidden stars into Z=4 32x32 cells
            const z4IdxByKey = new Map(z4Areas.map((c, idx) => [c.key, idx]));
            const truthN = new Uint32Array(z4Areas.length * 1024);
            const truthSum = new Float64Array(z4Areas.length * 1024);
            for (const rows of tileRowsMap.values()) {
                if (rows.z <= 2) continue;
                const col = rows.cols.get('teff_gspphot')!;
                for (let i = 0; i < rows.numRows; i++) {
                    const val = col[i];
                    if (!Number.isFinite(val)) continue;
                    const xy = rows.xyU32![i];
                    const p = projectRowToAreaCell64(
                        rows.z,
                        rows.tx,
                        rows.ty,
                        xy & 0xffff,
                        xy >>> 16,
                        4,
                        32
                    );
                    const aIdx = z4IdxByKey.get(`4/${p.ax}/${p.ay}`);
                    if (aIdx !== undefined) {
                        truthN[aIdx * 1024 + p.cell] += 1;
                        truthSum[aIdx * 1024 + p.cell] += val;
                    }
                }
            }

            let checkedNonEmpty = 0;
            for (let c = 0; c < truthN.length; c++) {
                assert.equal(z4Res[c * 2], truthN[c], `Hidden count mismatch at cell ${c}`);
                if (truthN[c] > 0) {
                    checkedNonEmpty++;
                    const gotMean = z4Res[c * 2 + 1] / truthN[c] + 5000;
                    const wantMean = truthSum[c] / truthN[c];
                    // Stored Float32 sum rounding is within ~1e-3 K on 3000..10000 K
                    assert.ok(
                        Math.abs(gotMean - wantMean) < 0.05,
                        `Hidden mean mismatch at cell ${c}: got ${gotMean}, want ${wantMean}`
                    );
                } else {
                    assert.equal(z4Res[c * 2 + 1], 0);
                }
            }
            assert.ok(checkedNonEmpty > 50);
        } finally {
            fs.closeSync(fd);
        }
    });
});

describe('Step 2C Mode 0 Split-Flux Area Grids (SPEC.md §7.5.4-7.5.5 & Trap M-2)', () => {
    it('matches split-flux area lanes declaratively without domain-specific column names', () => {
        const matches = listMode0SplitAreaMatches({
            cells: 32,
            grids: [
                {
                    lane: 3,
                    split: { column: 'energy_mag', step: 1.5 },
                    sums: [
                        { name: 'flux', lane: 4, weight: { column: 'energy_mag', pow10: -0.4 } },
                        {
                            name: 'cflux',
                            column: 'color_idx',
                            lane: 5,
                            weight: { column: 'energy_mag', pow10: -0.4 },
                        },
                        {
                            name: 'bad_pow',
                            column: 'wrong_pow',
                            lane: 6,
                            weight: { column: 'energy_mag', pow10: -0.2 },
                        },
                    ],
                },
                {
                    lane: 7,
                    split: { column: 'other_mag', step: 2.0 },
                    sums: [
                        {
                            name: 'only_color',
                            column: 'color_idx',
                            lane: 8,
                            weight: { column: 'other_mag', pow10: -0.4 },
                        },
                    ],
                },
            ],
        });

        assert.deepEqual(Object.keys(matches), ['energy_mag']);
        assert.equal(matches.energy_mag.cells, 32);
        assert.equal(matches.energy_mag.splitStep, 1.5);
        assert.equal(matches.energy_mag.pow10, -0.4);
        assert.equal(matches.energy_mag.gridLane, 3);
        assert.equal(matches.energy_mag.fluxSumLane, 4);
        assert.deepEqual(matches.energy_mag.colorSumLaneByColumn, { color_idx: 5 });
    });

    it('guards zeroed NULL Int16 range slots (Trap M-2) from colliding with range=0 and supports SPEC.md §7.5.5 omitted color weight', () => {
        const splitIpc = (full: Uint8Array) => {
            const dv = new DataView(full.buffer, full.byteOffset, full.byteLength);
            const metaLen = dv.getInt32(4, true);
            const schemaEnd = (8 + metaLen + 7) & ~7;
            return {
                schemaBytes: full.slice(0, schemaEnd),
                bodyBytes: full.slice(schemaEnd),
            };
        };

        // Row 0: range = null (physical Int16 buffer has 0!) in cell 5 with bogus huge flux 99999
        // Row 1: range = 0 (valid!) in cell 5 with n = 2, flux = 10.0, color*flux = 5.0
        // Row 2: range = -2 (valid negative Int16!) in cell 5 with n = 1, flux = 4.0, color*flux = -4.0
        const rangeCol = columnFromArray([null, 0, -2], int16());
        // Verify physical slot 0 is 0 so Trap M-2 would trigger if validity bitmap were ignored!
        assert.equal(rangeCol.data[0].values[0], 0);
        assert.equal(rangeCol.nullCount, 1);

        const gridIpc = splitIpc(
            tableToIPC(
                tableFromColumns({
                    range: rangeCol,
                    cell: columnFromArray([5, 5, 5], uint16()),
                    n: columnFromArray([77, 2, 1], uint32()),
                }),
                { format: 'stream' }
            )!
        );
        const fluxIpc = splitIpc(
            tableToIPC(
                tableFromColumns({
                    sum: columnFromArray([99999.0, 10.0, 4.0], float64()),
                }),
                { format: 'stream' }
            )!
        );
        // SPEC.md §7.5.5: omit `weight` column in color-weighted sum table (0 nulls in color column -> weight === flux.sum)
        const colorOmittedWeightIpc = splitIpc(
            tableToIPC(
                tableFromColumns({
                    sum: columnFromArray([88888.0, 5.0, -4.0], float64()),
                }),
                { format: 'stream' }
            )!
        );

        const laneConfigs: WorkerLaneConfig[] = [
            {
                index: 0,
                name: 'area.grid',
                kind: 'area',
                isKnown: true,
                schemaBytes: gridIpc.schemaBytes,
                packing: 'none',
                requireChecksum: false,
            },
            {
                index: 1,
                name: 'area.flux',
                kind: 'area',
                isKnown: true,
                schemaBytes: fluxIpc.schemaBytes,
                packing: 'none',
                requireChecksum: false,
            },
            {
                index: 2,
                name: 'area.cflux',
                kind: 'area',
                isKnown: true,
                schemaBytes: colorOmittedWeightIpc.schemaBytes,
                packing: 'none',
                requireChecksum: false,
            },
        ];

        const parsed = parseMode0SplitAreaTables(
            gridIpc.bodyBytes,
            fluxIpc.bodyBytes,
            colorOmittedWeightIpc.bodyBytes,
            0,
            1,
            2,
            4,
            laneConfigs,
            (x) => x
        );

        // Cell 5 must contain ONLY the 2 valid sorted bins [-2, 0] (NULL row 0 excluded!)
        const k0 = parsed.cellOffsets[5];
        const k1 = parsed.cellOffsets[6];
        assert.equal(k1 - k0, 2);
        assert.deepEqual(Array.from(parsed.binRanges.slice(k0, k1)), [-2, 0]);
        assert.deepEqual(Array.from(parsed.n.slice(k0, k1)), [1, 2]);
        assert.deepEqual(Array.from(parsed.flux.slice(k0, k1)), [4.0, 10.0]);
        assert.deepEqual(Array.from(parsed.colorFlux.slice(k0, k1)), [-4.0, 5.0]);
        // Fallback `colorWeight` must equal `flux` [4.0, 10.0]!
        assert.deepEqual(Array.from(parsed.colorWeight.slice(k0, k1)), [4.0, 10.0]);
    });

    it('verifies exact 0.0 leftover on 100%-loaded subtraction and Z=0..2 -> Z=4 split-flux linear RGB accuracy on rescued p_gaia_sample.arrowtiles', async () => {
        const __dirname = path.dirname(fileURLToPath(import.meta.url));
        const localRescued = path.resolve(
            __dirname,
            '..',
            '..',
            'logs',
            'assets',
            'v02_test_files',
            'p_gaia_sample.arrowtiles'
        );
        const siblingFallback = path.resolve(
            __dirname,
            '..',
            '..',
            '..',
            'duckdb-arrowtiles',
            'logs',
            'assets',
            'v02_test_files',
            'gaia_sample.arrowtiles'
        );
        const archivePath = fs.existsSync(localRescued) ? localRescued : siblingFallback;
        if (!fs.existsSync(archivePath)) return;

        const zstdDec = (raw: Uint8Array): Uint8Array =>
            new Uint8Array((zlib as any).zstdDecompressSync(raw));
        const fd = fs.openSync(archivePath, 'r');
        try {
            const src = {
                getKey: () => archivePath,
                getBytes: async (offset: number, length: number) => {
                    const buf = Buffer.alloc(length);
                    const n = fs.readSync(fd, buf, 0, length, offset);
                    return {
                        data: buf.buffer.slice(buf.byteOffset, buf.byteOffset + n) as ArrayBuffer,
                    };
                },
            };
            const decomp = async (ab: ArrayBuffer, comp: Compression): Promise<ArrayBuffer> => {
                const code = comp as number;
                if (comp === Compression.None || code === 1) return ab;
                if (comp === Compression.Gzip || code === 2) {
                    return decompressSync(new Uint8Array(ab)).slice().buffer as ArrayBuffer;
                }
                return zstdDec(new Uint8Array(ab)).slice().buffer as ArrayBuffer;
            };
            const cache = new SharedPromiseCache(512, true, decomp);
            const pm = new PMTiles(src, cache, decomp);
            const header = await pm.getHeader();
            const metadata: any = await pm.getMetadata();

            const hdrMeta = validateArchiveHeaderMetadata(metadata);
            const parsedFields = hdrMeta.rawLaneSpecs.map((s) =>
                s.isKnown ? parseArrowSchemaFields(s.schemaBytes) : []
            );
            const catalog = validateV02LaneCatalog(
                metadata,
                hdrMeta.rawLaneSpecs,
                parsedFields,
                metadata.stats
            );
            const splitCol = Object.keys(catalog.mode0SplitAreaMatches)[0];
            assert.ok(splitCol, 'Expected split-flux area match in v0.2 sample archive');
            const sMatch = catalog.mode0SplitAreaMatches[splitCol];
            const colorCol = Object.keys(sMatch.colorSumLaneByColumn)[0];
            assert.ok(colorCol, 'Expected weighted color sum lane in v0.2 sample archive');
            const colorSumLane = sMatch.colorSumLaneByColumn[colorCol];

            const laneConfigs: WorkerLaneConfig[] = catalog.lanes.map((l) => ({
                index: l.index,
                name: l.name,
                kind: l.kind,
                isKnown: l.isKnown,
                schemaBytes: l.schemaBytes,
                packing: l.packing,
                requireChecksum: true,
            }));

            const STEP = 2199023255552;
            const entriesByLane = new Map<number, Map<number, { offset: number; length: number }>>();
            const walkDir = async (dirOff: number, dirLen: number) => {
                if (!dirLen || dirLen <= 0) return;
                const entries = await cache.getDirectory(src, dirOff, dirLen, header);
                for (const e of entries) {
                    if (e.runLength > 0) {
                        for (let r = 0; r < e.runLength; r++) {
                            const pid = e.tileId + r;
                            const lane = Math.floor(pid / STEP);
                            const tid = pid - lane * STEP;
                            let m = entriesByLane.get(lane);
                            if (!m) {
                                m = new Map();
                                entriesByLane.set(lane, m);
                            }
                            m.set(tid, {
                                offset: header.tileDataOffset + e.offset,
                                length: e.length,
                            });
                        }
                    } else {
                        await walkDir(header.leafDirectoryOffset + e.offset, e.length);
                    }
                }
            };
            await walkDir(header.rootDirectoryOffset, header.rootDirectoryLength);

            const readRaw = (loc: { offset: number; length: number }): Uint8Array => {
                const buf = Buffer.alloc(loc.length);
                fs.readSync(fd, buf, 0, loc.length, loc.offset);
                return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
            };

            const placeMap = entriesByLane.get(catalog.placeLaneIndex)!;
            const sizeLane = catalog.columnToLane[splitCol];
            const colorLane = catalog.columnToLane[colorCol];
            const reqLanes = Array.from(new Set([catalog.placeLaneIndex, sizeLane, colorLane]));
            const areaColsSet = new Set([splitCol, colorCol]);

            const tileRowsMap = new Map<string, WorkerTileAreaRows>();
            const allTileKeys: string[] = [];
            const tier0Keys: string[] = [];

            for (const [tid] of placeMap.entries()) {
                const [z, tx, ty] = tileIdToZxy(tid);
                const key = `${z}/${tx}/${ty}`;
                const bufs = reqLanes.map((l) => readRaw(entriesByLane.get(l)!.get(tid)!));
                const tables = parseLaneTablesFromPayloads(bufs, reqLanes, laneConfigs, zstdDec);
                const ext = extractTileColumnsFromTables(
                    tables,
                    ['xy_u16', splitCol, colorCol],
                    undefined,
                    undefined,
                    undefined,
                    true,
                    { retainXY: true, areaColumns: areaColsSet }
                );
                const cols = new Map<string, Float32Array | Float64Array>();
                for (const c of [splitCol, colorCol]) {
                    const ac = ext.areaColBuffers![c];
                    cols.set(
                        c,
                        ac.isFloat64 ? new Float64Array(ac.buffer) : new Float32Array(ac.buffer)
                    );
                }
                tileRowsMap.set(key, {
                    z,
                    tx,
                    ty,
                    numRows: ext.numRows,
                    xyU32: new Uint32Array(ext.areaXyBuffer!),
                    cols,
                });
                allTileKeys.push(key);
                if (z <= 2) tier0Keys.push(key);
            }

            const gridPieceMap = entriesByLane.get(sMatch.gridLane)!;
            const fluxPieceMap = entriesByLane.get(sMatch.fluxSumLane)!;
            const cFluxPieceMap = entriesByLane.get(colorSumLane)!;
            const decodedGrids = new Map<string, DecodedSplitAreaGrid>();
            const allAreaCoords: { z: number; tx: number; ty: number; key: string }[] = [];

            for (const [tid, gLoc] of gridPieceMap.entries()) {
                const [z, tx, ty] = tileIdToZxy(tid);
                const key = `${z}/${tx}/${ty}`;
                const grid = parseMode0SplitAreaTables(
                    readRaw(gLoc),
                    readRaw(fluxPieceMap.get(tid)!),
                    readRaw(cFluxPieceMap.get(tid)!),
                    sMatch.gridLane,
                    sMatch.fluxSumLane,
                    colorSumLane,
                    sMatch.cells,
                    laneConfigs,
                    zstdDec
                );
                decodedGrids.set(key, grid);
                allAreaCoords.push({ z, tx, ty, key });
            }

            const colorScale = [0x1122aa, 0x55aadd, 0xffffff, 0xff9900, 0xcc2200];
            // 1. Subtracting 100% of tiles leaves EXACT 0.0 across all (linR, linG, linB, remCount)!
            const zeroCells = computeMode0SplitAreaCells({
                cells: sMatch.cells,
                splitColumn: splitCol,
                splitStep: sMatch.splitStep,
                pow10: sMatch.pow10,
                colorColumn: colorCol,
                colorMin: -0.5,
                colorMax: 2.5,
                invertColorScale: false,
                colorScale,
                brightCompression: true,
                cap: 13.0,
                g: 0.25,
                ex: 0.2,
                baseSigma: 0.42,
                deepSigmaAdd: 0.25,
                distinctAreaTiles: allAreaCoords,
                decodedGrids,
                renderedTileKeys: allTileKeys,
                tileRowsMap,
            });
            for (let i = 0; i < zeroCells.length; i++) {
                assert.equal(zeroCells[i], 0, `Expected exact 0 leftover at float index ${i}`);
            }

            // 2. Subtracting Z=0..2 from Z=4 split area grids matches independent Float64 bin summation of hidden Z=3..7 rows!
            const z4Areas = allAreaCoords.filter((c) => c.z === 4);
            const z4Cells = computeMode0SplitAreaCells({
                cells: 32,
                splitColumn: splitCol,
                splitStep: sMatch.splitStep,
                pow10: sMatch.pow10,
                colorColumn: colorCol,
                colorMin: -0.5,
                colorMax: 2.5,
                invertColorScale: false,
                colorScale,
                brightCompression: true,
                cap: 13.0,
                g: 0.25,
                ex: 0.2,
                baseSigma: 0.42,
                deepSigmaAdd: 0.25,
                distinctAreaTiles: z4Areas,
                decodedGrids,
                renderedTileKeys: tier0Keys,
                tileRowsMap,
            });

            const z4IdxByKey = new Map(z4Areas.map((c, idx) => [c.key, idx]));
            const truthBins = new Map<
                string,
                { n: number; f: number; cf: number; cw: number }
            >();
            for (const rows of tileRowsMap.values()) {
                if (rows.z <= 2) continue;
                const sArr = rows.cols.get(splitCol)!;
                const cArr = rows.cols.get(colorCol)!;
                for (let i = 0; i < rows.numRows; i++) {
                    const sv = sArr[i];
                    if (!Number.isFinite(sv)) continue;
                    const xy = rows.xyU32![i];
                    const p = projectRowToAreaCell64(
                        rows.z,
                        rows.tx,
                        rows.ty,
                        xy & 0xffff,
                        xy >>> 16,
                        4,
                        32
                    );
                    const aIdx = z4IdxByKey.get(`4/${p.ax}/${p.ay}`);
                    if (aIdx === undefined) continue;
                    const rBin = Math.floor(sv / sMatch.splitStep);
                    const fVal = 10.0 ** (sMatch.pow10 * sv);
                    const cv = cArr[i];
                    const bKey = `${aIdx * 1024 + p.cell}:${rBin}`;
                    let b = truthBins.get(bKey);
                    if (!b) {
                        b = { n: 0, f: 0, cf: 0, cw: 0 };
                        truthBins.set(bKey, b);
                    }
                    b.n += 1;
                    b.f += fVal;
                    if (Number.isFinite(cv)) {
                        b.cf += fVal * cv;
                        b.cw += fVal;
                    }
                }
            }

            const invKnee = 1.0 / 10.0 ** (sMatch.pow10 * 13.0);
            const ampScale = ((0.42 + 0.25 * 0.25) / 0.42) ** 2;
            const truthR = new Float64Array(z4Areas.length * 1024);
            const truthG = new Float64Array(z4Areas.length * 1024);
            const truthB = new Float64Array(z4Areas.length * 1024);
            const truthCnt = new Uint32Array(z4Areas.length * 1024);
            for (const [bKey, b] of truthBins.entries()) {
                const flatCell = Number(bKey.split(':')[0]);
                let fDisp = (b.f / b.n) * invKnee;
                if (fDisp > 1.0) fDisp = fDisp ** 0.2;
                const binFlux = b.n * fDisp * ampScale;
                const cBar = b.cw > 0 ? b.cf / b.cw : 1.0;
                const tCol = Math.max(0.0, Math.min(1.0, (cBar - -0.5) / 3.0));
                const [cr, cg, cb] = evaluateWorkerColorRampRgb(tCol, colorScale);
                truthR[flatCell] += binFlux * cr;
                truthG[flatCell] += binFlux * cg;
                truthB[flatCell] += binFlux * cb;
                truthCnt[flatCell] += b.n;
            }

            let nonEmptyCells = 0;
            for (let c = 0; c < truthCnt.length; c++) {
                assert.equal(z4Cells[c * 4 + 3], truthCnt[c], `Count mismatch at cell ${c}`);
                if (truthCnt[c] > 0) {
                    nonEmptyCells++;
                    for (const [ch, want] of [
                        [0, truthR[c]],
                        [1, truthG[c]],
                        [2, truthB[c]],
                    ] as const) {
                        const got = z4Cells[c * 4 + ch];
                        const relErr = Math.abs(got - want) / Math.max(1e-6, want);
                        assert.ok(
                            relErr < 1e-3,
                            `Split linear RGB channel ${ch} mismatch at cell ${c}: got=${got} want=${want}`
                        );
                    }
                } else {
                    assert.equal(z4Cells[c * 4], 0);
                    assert.equal(z4Cells[c * 4 + 1], 0);
                    assert.equal(z4Cells[c * 4 + 2], 0);
                }
            }
            assert.ok(nonEmptyCells > 50);

            // 3. Verify `brightGrow > 0` & `maxSigma` PSF energy conservation on bright hidden split bins (`G < cap` at deep zoom `g > 0`):
            const z4GrowCells = computeMode0SplitAreaCells({
                cells: 32,
                splitColumn: splitCol,
                splitStep: sMatch.splitStep,
                pow10: sMatch.pow10,
                colorColumn: colorCol,
                colorMin: -0.5,
                colorMax: 2.5,
                invertColorScale: false,
                colorScale,
                brightCompression: true,
                cap: 16.0,
                g: 0.6,
                ex: 0.24,
                baseSigma: 0.42,
                deepSigmaAdd: 0.25,
                brightGrow: 0.08,
                maxSigma: 1.05,
                distinctAreaTiles: z4Areas,
                decodedGrids,
                renderedTileKeys: tier0Keys,
                tileRowsMap,
            });
            const invKneeGrow = 1.0 / 10.0 ** (sMatch.pow10 * 16.0);
            const growTruthR = new Float64Array(z4Areas.length * 1024);
            let brightExpandedBins = 0;
            for (const [bKey, b] of truthBins.entries()) {
                const flatCell = Number(bKey.split(':')[0]);
                const fRatio = (b.f / b.n) * invKneeGrow;
                let fDisp = fRatio;
                let brightExcess = 0.0;
                if (fRatio > 1.0) {
                    brightExpandedBins++;
                    brightExcess = Math.log10(fRatio) / Math.abs(sMatch.pow10);
                    fDisp = fRatio ** 0.24;
                }
                const rawSig = Math.min(0.42 + 0.25 * 0.6 + 0.08 * 0.6 * brightExcess, 1.05);
                const binFlux = b.n * fDisp * (rawSig / 0.42) ** 2;
                const cBar = b.cw > 0 ? b.cf / b.cw : 1.0;
                const tCol = Math.max(0.0, Math.min(1.0, (cBar - -0.5) / 3.0));
                const [cr, ,] = evaluateWorkerColorRampRgb(tCol, colorScale);
                growTruthR[flatCell] += binFlux * cr;
            }
            assert.ok(brightExpandedBins > 10, 'expected hidden split bins brighter than cap=16');
            for (let c = 0; c < truthCnt.length; c++) {
                if (truthCnt[c] > 0) {
                    const got = z4GrowCells[c * 4];
                    const want = growTruthR[c];
                    const relErr = Math.abs(got - want) / Math.max(1e-6, want);
                    assert.ok(
                        relErr < 1e-3,
                        `brightGrow/maxSigma split channel R mismatch at cell ${c}: got=${got} want=${want}`
                    );
                }
            }
        } finally {
            fs.closeSync(fd);
        }
    });
});

describe('Any-Number-As-Light — Plain Weights, Count-1 Nullable Grids, Local Sample Gain & Linear Palette', () => {
    it('treats omitted pow10 as 0 (plain weight per SPEC.md §7.5.6) and matches unsplit plain-weight & fallback grids', () => {
        const areaSpec: any = {
            cells: 16,
            grids: [
                {
                    lane: 5,
                    sums: [
                        { lane: 6, column: 'tokens' },
                        { lane: 7, column: 'score' },
                    ],
                },
                {
                    lane: 8,
                    sums: [
                        { lane: 9, weight: { column: 'tokens' } },
                        { lane: 10, column: 'score', weight: { column: 'tokens' } },
                    ],
                },
                {
                    lane: 11,
                    split: { column: 'tokens', step: 50 },
                    sums: [
                        { lane: 12, weight: { column: 'tokens' } },
                        { lane: 13, column: 'score', weight: { column: 'tokens' } },
                    ],
                },
            ],
        };
        const splitMatches = listMode0SplitAreaMatches(areaSpec);
        assert.equal(splitMatches.tokens.pow10, 0, 'omitted pow10 in split grid must be 0, not 1');

        const plainMatches = listMode0PlainAreaMatches(areaSpec);
        assert.equal(plainMatches.tokens.gridLane, 8);
        assert.equal(plainMatches.tokens.fluxSumLane, 9);
        assert.equal(plainMatches.tokens.pow10, 0);
        assert.equal(plainMatches.tokens.colorSumLaneByColumn.score, 10);
        // Unweighted `score` falls back to grid 0's unweighted sum lane 7!
        assert.equal(plainMatches.score.gridLane, 5);
        assert.equal(plainMatches.score.fluxSumLane, 7);
        assert.equal(plainMatches.score.pow10, 0);
    });

    it('preserves exact grid.n row counts when color sum has NULLs and supports 1-lane count-only categorical decode', () => {
        const splitIpc = (full: Uint8Array) => {
            const dv = new DataView(full.buffer, full.byteOffset, full.byteLength);
            const metaLen = dv.getInt32(4, true);
            const schemaEnd = (8 + metaLen + 7) & ~7;
            return { schemaBytes: full.slice(0, schemaEnd), bodyBytes: full.slice(schemaEnd) };
        };
        const mkIpc = (cols: Record<string, any>) => splitIpc(tableToIPC(tableFromColumns(cols), { format: 'stream' })!);
        const gridIpc = mkIpc({
            cell: columnFromArray([0, 3], uint16()),
            n: columnFromArray([100, 50], uint32()),
        });
        // Cell 0 had 40 NULLs in nullable `score` (`sum.n = 60 < grid.n = 100`), Cell 3 had all NULLs (`sum.n = 0` at row 1, SPEC.md §7.5.5):
        const sumIpc = mkIpc({
            n: columnFromArray([60, 0], uint32()),
            sum: columnFromArray([300.0, 0.0], float64()),
        });
        const laneConfigs: WorkerLaneConfig[] = [
            { index: 0, name: 'g', kind: 'area', isKnown: true, schemaBytes: gridIpc.schemaBytes, packing: 'none', requireChecksum: false },
            { index: 1, name: 's', kind: 'area', isKnown: true, schemaBytes: sumIpc.schemaBytes, packing: 'none', requireChecksum: false },
        ];
        const noopZstd = (u: Uint8Array) => u;

        const withColor = parseCount1AreaTables(gridIpc.bodyBytes, sumIpc.bodyBytes, 0, 1, 4, laneConfigs, noopZstd);
        assert.equal(withColor.hasColorWeight, true);
        // Cell 0: total count/flux MUST stay 100 (from grid.n), while colorWeight is 60 (from sum.n)!
        const k0 = withColor.cellOffsets[0];
        assert.equal(withColor.n[k0], 100);
        assert.equal(withColor.flux[k0], 100);
        assert.equal(withColor.colorWeight[k0], 60);
        assert.equal(withColor.colorFlux[k0], 300.0);
        // Cell 3: absent from sum table -> still preserves 50 rows of count-1 light with 0 colorWeight!
        const k3 = withColor.cellOffsets[3];
        assert.equal(withColor.n[k3], 50);
        assert.equal(withColor.flux[k3], 50);
        assert.equal(withColor.colorWeight[k3], 0);

        // 1-lane categorical count-only decode (`colorSumPayload = null`, `colorSumLaneIndex = -1`):
        const catOnly = parseCount1AreaTables(gridIpc.bodyBytes, null, 0, -1, 4, laneConfigs, noopZstd);
        assert.equal(catOnly.hasColorWeight, false);
        assert.equal(catOnly.flux[catOnly.cellOffsets[0]], 100);
        assert.equal(catOnly.flux[catOnly.cellOffsets[3]], 50);
    });

    it('conserves 100.0% exact region total under gainMode: "local" with scale-invariant prior and converts smooth cells via linearPalette', () => {
        const cells = 8;
        const cellsSq = cells * cells;
        const cellOffsets = new Uint32Array(cellsSq + 1);
        for (let i = 0; i <= cellsSq; i++) cellOffsets[i] = i;

        for (const scaleMul of [1.0, 120.0, 0.0005]) {
            const flux = new Float64Array(cellsSq);
            const count = new Uint32Array(cellsSq);
            const colorFlux = new Float64Array(cellsSq);
            const colorWeight = new Float64Array(cellsSq);
            let totalTrueFlux = 0;
            for (let c = 0; c < cellsSq; c++) {
                const nAll = 10 + (c % 9) * 25;
                count[c] = nAll;
                flux[c] = nAll * scaleMul;
                colorFlux[c] = flux[c] * 0.5;
                colorWeight[c] = flux[c];
                totalTrueFlux += flux[c];
            }
            const grid: DecodedSplitAreaGrid = {
                cells,
                cellOffsets,
                binRanges: new Int16Array(cellsSq),
                n: count,
                flux,
                colorFlux,
                colorWeight,
                hasColorWeight: true,
                byteLength: 1024,
            };
            // Simulate loaded sample rows covering ~20% of cells non-uniformly:
            const loadedRows = 64;
            const xyU32 = new Uint32Array(loadedRows);
            const wCol = new Float64Array(loadedRows);
            const cCol = new Float32Array(loadedRows);
            const perCellLoaded = new Float64Array(cellsSq);
            for (let r = 0; r < loadedRows; r++) {
                const cx = (r * 3) % cells;
                const cy = (r * 5) % cells;
                const xu = Math.floor(((cx + 0.5) / cells) * 65536);
                const yu = Math.floor(((cy + 0.5) / cells) * 65536);
                xyU32[r] = (xu & 0xffff) | ((yu & 0xffff) << 16);
                const w = (1 + (r % 4)) * scaleMul;
                wCol[r] = w;
                cCol[r] = 0.5;
                perCellLoaded[cy * cells + cx] += w;
            }
            const tileRowsMap = new Map<string, WorkerTileAreaRows>([
                [
                    '0/0/0',
                    {
                        z: 0,
                        tx: 0,
                        ty: 0,
                        numRows: loadedRows,
                        xyU32,
                        cols: new Map<string, Float32Array | Float64Array>([
                            ['w', wCol],
                            ['c', cCol],
                        ]),
                    },
                ],
            ]);
            const localCells = computeMode0SplitAreaCells({
                cells,
                splitColumn: 'w',
                splitStep: 0,
                pow10: 0,
                gainMode: 'local',
                gainRegions: [
                    {
                        cellBaseIndex: 0,
                        qx0: 0,
                        qx1: 1,
                        qy0: 0,
                        qy1: 1,
                    },
                ],
                colorColumn: 'c',
                colorMin: 0,
                colorMax: 1,
                invertColorScale: false,
                colorScale: [0x3366cc, 0x3366cc],
                brightCompression: false,
                cap: scaleMul,
                g: 0,
                ex: 0.2,
                baseSigma: 0.42,
                deepSigmaAdd: 0,
                distinctAreaTiles: [{ z: 0, tx: 0, ty: 0, key: '0/0/0' }],
                decodedGrids: new Map([['0/0/0', grid]]),
                renderedTileKeys: ['0/0/0'],
                tileRowsMap,
            });
            let reconstructedTotal = 0;
            for (let c = 0; c < cellsSq; c++) {
                assert.equal(localCells[c * 4 + 3], -1.0, 'expected -1.0 gain sentinel in w');
                reconstructedTotal += localCells[c * 4] * perCellLoaded[c];
            }
            const relErr = Math.abs(reconstructedTotal - totalTrueFlux) / totalTrueFlux;
            assert.ok(
                relErr < 1e-6,
                `Expected exact 100.0% flux conservation at scale=${scaleMul}, relErr=${relErr}`
            );

            // Smooth filled cells:
            // - `linearPalette: false` -> raw sRGB `[cellR, cellG, cellB, remCount]`
            // - `linearPalette: true, isCategoricalColor: true` -> linear RGB `[cellR_lin, cellG_lin, cellB_lin, cellFlux]`
            // - `linearPalette: true` (numeric default) -> `[cellWT, cellWC, 0, cellFlux]` (`meanT = cellWT / cellWC`)
            const baseParams = {
                cells,
                splitColumn: 'w',
                splitStep: 0,
                pow10: 0,
                colorColumn: 'c',
                colorMin: 0,
                colorMax: 1,
                invertColorScale: false,
                colorScale: [0x4488cc, 0x4488cc],
                brightCompression: false,
                cap: scaleMul,
                g: 0,
                ex: 0.2,
                baseSigma: 0.42,
                deepSigmaAdd: 0,
                distinctAreaTiles: [{ z: 0, tx: 0, ty: 0, key: '0/0/0' }],
                decodedGrids: new Map([['0/0/0', grid]]),
                renderedTileKeys: [] as string[],
                tileRowsMap,
            };
            const rawCells = computeMode0SplitAreaCells({ ...baseParams, linearPalette: false });
            const linCatCells = computeMode0SplitAreaCells({
                ...baseParams,
                linearPalette: true,
                isCategoricalColor: true,
            });
            const linNumCells = computeMode0SplitAreaCells({ ...baseParams, linearPalette: true });
            const sR = 0x44 / 255;
            const sG = 0x88 / 255;
            const sB = 0xcc / 255;
            assert.ok(Math.abs(linCatCells[0] / rawCells[0] - srgbChannelToLinear(sR) / sR) < 1e-5);
            assert.ok(Math.abs(linCatCells[1] / rawCells[1] - srgbChannelToLinear(sG) / sG) < 1e-5);
            assert.ok(Math.abs(linCatCells[2] / rawCells[2] - srgbChannelToLinear(sB) / sB) < 1e-5);
            assert.equal(rawCells[3], count[0]);
            assert.ok(linCatCells[3] > 0);
            assert.ok(Math.abs(linCatCells[0] / linCatCells[3] - srgbChannelToLinear(sR)) < 1e-5);
            assert.ok(Math.abs(linCatCells[1] / linCatCells[3] - srgbChannelToLinear(sG)) < 1e-5);
            assert.ok(Math.abs(linCatCells[2] / linCatCells[3] - srgbChannelToLinear(sB)) < 1e-5);

            // Numeric default (`isCategoricalColor` omitted/false): `[cellWT, cellWC, 0, cellFlux]` with `cBar = 0.5 -> tCol = 0.5`
            assert.equal(linNumCells[3], linCatCells[3]);
            assert.equal(linNumCells[2], 0.0);
            assert.ok(Math.abs(linNumCells[1] - linNumCells[3]) < 1e-5);
            assert.ok(Math.abs(linNumCells[0] / linNumCells[1] - 0.5) < 1e-5);
        }

        // Verify dark Viridis purple (t=0), bright Viridis yellow (t=1), mixed purple+yellow (items 1..9 mean 2.9 -> t=0.2375),
        // partial-NULL colour (colorWeight = 30 < flux = 50), and all-NULL colour (colorWeight = 0) cells:
        const fourCellGrid: DecodedSplitAreaGrid = {
            cells: 2,
            // Cell 0: 50 rows at c=1 (t=0)
            // Cell 1: 50 rows at c=9 (t=1)
            // Cell 2: 2 bins mixing 61 rows at c=1 and 19 rows at c=9 (80 rows total, mean c = (61*1 + 19*9)/80 = 2.9 -> meanT = 0.2375!)
            // Cell 3: 50 rows where 30 have c=5 (t=0.5) and 20 are NULL (`colorWeight = 30`, `colorFlux = 150`)
            cellOffsets: new Uint32Array([0, 1, 2, 4, 5]),
            binRanges: new Int16Array([0, 0, 0, 1, 0]),
            n: new Uint32Array([50, 50, 61, 19, 50]),
            flux: new Float64Array([50, 50, 61, 19, 50]),
            colorFlux: new Float64Array([50.0, 450.0, 61.0, 171.0, 150.0]),
            colorWeight: new Float64Array([50, 50, 61, 19, 30]),
            hasColorWeight: true,
            byteLength: 256,
        };
        const virCells = computeMode0SplitAreaCells({
            cells: 2,
            splitColumn: 'w',
            splitStep: 4,
            pow10: 0,
            linearPalette: true,
            colorColumn: 'items',
            colorMin: 1,
            colorMax: 9,
            invertColorScale: false,
            colorScale: 'viridis',
            brightCompression: false,
            cap: 10.0,
            g: 0,
            ex: 1.0,
            baseSigma: 0.42,
            deepSigmaAdd: 0,
            distinctAreaTiles: [{ z: 0, tx: 0, ty: 0, key: '0/0/0' }],
            decodedGrids: new Map([['0/0/0', fourCellGrid]]),
            renderedTileKeys: [],
            tileRowsMap: new Map(),
        });
        assert.ok(virCells[3] > 0);
        assert.equal(virCells[3], virCells[7], 'dark purple and bright yellow Viridis cells with equal count must have identical .w cellFlux');
        // Cell 0: meanT = 0.0
        assert.equal(virCells[0], 0.0);
        assert.equal(virCells[1], virCells[3]);
        assert.equal(virCells[2], 0.0);
        // Cell 1: meanT = 1.0
        assert.ok(Math.abs(virCells[4] / virCells[5] - 1.0) < 1e-6);
        // Cell 2: mixed 61*(c=1) + 19*(c=9) -> mean value 2.9 -> meanT = (2.9 - 1)/8 = 0.2375 -> Viridis blue (B > G > R, never grey!)
        const meanTCell2 = virCells[8] / virCells[9];
        assert.ok(Math.abs(meanTCell2 - 0.2375) < 1e-6, `expected meanT=0.2375, got ${meanTCell2}`);
        const [vAvgR, vAvgG, vAvgB] = evaluateWorkerColorRampRgb(meanTCell2, 'viridis');
        assert.ok(vAvgB > vAvgG + 0.15 && vAvgB > vAvgR + 0.2, 'Viridis at 2.9/9 must be true blue, never grey');
        // Cell 3: partial NULL colour preserves 100% total cellFlux in .w while cellWC = 0.6 * cellFlux and meanT = 0.5!
        assert.equal(virCells[15], virCells[3], 'NULL colour rows must still contribute 100% to .w cellFlux');
        assert.ok(Math.abs(virCells[13] / virCells[15] - 0.6) < 1e-6);
        assert.ok(Math.abs(virCells[12] / virCells[13] - 0.5) < 1e-6);

        // Invert scale (`invertColorScale: true`) flips meanT -> 1 - meanT, and all-NULL cell yields `[0, 0, 0, cellFlux]`:
        const allNullGrid: DecodedSplitAreaGrid = {
            ...fourCellGrid,
            colorFlux: new Float64Array([50.0, 450.0, 61.0, 171.0, 0.0]),
            colorWeight: new Float64Array([50, 50, 61, 19, 0]),
        };
        const invCells = computeMode0SplitAreaCells({
            cells: 2,
            splitColumn: 'w',
            splitStep: 4,
            pow10: 0,
            linearPalette: true,
            colorColumn: 'items',
            colorMin: 1,
            colorMax: 9,
            invertColorScale: true,
            colorScale: 'viridis',
            brightCompression: false,
            cap: 10.0,
            g: 0,
            ex: 1.0,
            baseSigma: 0.42,
            deepSigmaAdd: 0,
            distinctAreaTiles: [{ z: 0, tx: 0, ty: 0, key: '0/0/0' }],
            decodedGrids: new Map([['0/0/0', allNullGrid]]),
            renderedTileKeys: [],
            tileRowsMap: new Map(),
        });
        assert.ok(Math.abs(invCells[8] / invCells[9] - (1.0 - 0.2375)) < 1e-6);
        assert.equal(invCells[12], 0.0);
        assert.equal(invCells[13], 0.0);
        assert.equal(invCells[14], 0.0);
        assert.equal(invCells[15], virCells[3]);

        // SPEC.md §7.5 Float32 rounding leftover guard (`colorN`): when all non-null colour rows in a bin
        // are already loaded (`remCN === 0`) while 1 NULL-colour row remains unloaded (`remN === 1 > 0`),
        // a positive Float32 rounding residual in `colorWeight - subCW` must NOT divide two leftovers!
        const f32LeftoverGrid: DecodedSplitAreaGrid = {
            cells: 1,
            cellOffsets: new Uint32Array([0, 1]),
            binRanges: new Int16Array([0]),
            n: new Uint32Array([2]),
            flux: new Float64Array([150.1]),
            // 1 non-null colour row (`w = 100.1, c = 9.0`) + 1 unloaded NULL-colour row (`w = 50.0`):
            // simulate Float32 upward rounding on stored `colorWeight` (+1e-4) and downward leftover on `colorFlux` (-0.05)
            colorFlux: new Float64Array([100.1 * 9.0 - 0.05]),
            colorWeight: new Float64Array([100.1 + 1e-4]),
            colorN: new Uint32Array([1]),
            hasColorWeight: true,
            byteLength: 64,
        };
        const leftoverCells = computeMode0SplitAreaCells({
            cells: 1,
            splitColumn: 'w',
            splitStep: 0,
            pow10: 0,
            linearPalette: true,
            colorColumn: 'items',
            colorMin: 1,
            colorMax: 9,
            invertColorScale: false,
            colorScale: 'viridis',
            brightCompression: false,
            cap: 10.0,
            g: 0,
            ex: 1.0,
            baseSigma: 0.42,
            deepSigmaAdd: 0,
            distinctAreaTiles: [{ z: 0, tx: 0, ty: 0, key: '0/0/0' }],
            decodedGrids: new Map([['0/0/0', f32LeftoverGrid]]),
            renderedTileKeys: ['0/0/0'],
            tileRowsMap: new Map([
                [
                    '0/0/0',
                    {
                        z: 0,
                        tx: 0,
                        ty: 0,
                        numRows: 1,
                        xyU32: new Uint32Array([0]),
                        cols: new Map([
                            ['w', new Float32Array([100.1])],
                            ['items', new Float32Array([9.0])],
                        ]),
                    },
                ],
            ]),
        });
        assert.ok(leftoverCells[3] > 0, 'unloaded NULL-colour row must still emit full cellFlux');
        assert.equal(leftoverCells[0], 0.0, 'remCN === 0 must ignore Float32 colour leftovers');
        assert.equal(leftoverCells[1], 0.0, 'remCN === 0 must emit 0 cellWC for remaining NULL row');
        assert.equal(leftoverCells[2], 0.0);

        // Count-only `"area"` grid (`sums: []`, pure-categorical v0.2 archive):
        assert.deepEqual(
            matchCount1AreaGrid({ cells: 32, grids: [{ lane: 4, sums: [] }] }),
            { cells: 32, gridLane: 4 }
        );
    });

    it('validates real lmsys_light.arrowtiles plain-weight & count-1 area grids when present locally', async () => {
        const lmsysPath = path.resolve(
            __dirname,
            '../../../duckdb-arrowtiles/logs/assets/v02_test_files/lmsys_light.arrowtiles'
        );
        if (!fs.existsSync(lmsysPath)) return;
        const fd = fs.openSync(lmsysPath, 'r');
        try {
            const zstdDec = (raw: Uint8Array): Uint8Array =>
                new Uint8Array(zlibAny.zstdDecompressSync(raw));
            const src = {
                getKey: () => lmsysPath,
                getBytes: async (offset: number, length: number) => {
                    const buf = Buffer.alloc(length);
                    const n = fs.readSync(fd, buf, 0, length, offset);
                    return {
                        data: buf.buffer.slice(buf.byteOffset, buf.byteOffset + n) as ArrayBuffer,
                    };
                },
            };
            const decomp = async (ab: ArrayBuffer, comp: Compression): Promise<ArrayBuffer> => {
                const code = comp as number;
                if (comp === Compression.None || code === 1) return ab;
                if (comp === Compression.Gzip || code === 2) {
                    return decompressSync(new Uint8Array(ab)).slice().buffer as ArrayBuffer;
                }
                return zstdDec(new Uint8Array(ab)).slice().buffer as ArrayBuffer;
            };
            const cache = new SharedPromiseCache(128, true, decomp);
            const pm = new PMTiles(src, cache, decomp);
            const header = await pm.getHeader();
            const metadata: any = await pm.getMetadata();
            const hdrMeta = validateArchiveHeaderMetadata(metadata);
            const parsedFields = hdrMeta.rawLaneSpecs.map((s) =>
                s.isKnown ? parseArrowSchemaFields(s.schemaBytes) : []
            );
            const catalog = validateV02LaneCatalog(
                metadata,
                hdrMeta.rawLaneSpecs,
                parsedFields,
                metadata.stats
            );
            assert.ok(catalog.mode0PlainAreaMatches.num_of_tokens, 'expected plain-weight match for num_of_tokens');
            assert.equal(catalog.mode0PlainAreaMatches.num_of_tokens.pow10, 0);
            assert.equal(catalog.mode0PlainAreaMatches.num_of_tokens.splitStep, 0);
            assert.ok(catalog.mode0PlainAreaMatches.turn, 'expected unweighted fallback plain match for turn');
            assert.equal(header.maxZoom >= 4, true);
        } finally {
            fs.closeSync(fd);
        }
    });

    it('computes 1%..99% top-tile quantiles (quantile_cont) across skewed distributions, 99.5% zeros, constants, NULL/NaN, N<2, 1D RTO & real lmsys_light', async () => {
        // 1. Exact DuckDB `quantile_cont` (`pos = p * (N - 1)`) on continuous Float64 skewed distribution:
        const nSkew = 1001; // pos(0.01) = 10, pos(0.99) = 990
        const skewFloats = new Float64Array(nSkew);
        for (let i = 0; i < nSkew; i++) {
            skewFloats[i] = Math.exp(i * 0.008) + 0.125;
        }
        const qFloat = computeColumnPercentileDomain(skewFloats);
        assert.ok(qFloat);
        assert.ok(Math.abs(qFloat[0] - skewFloats[10]) < 1e-12);
        assert.ok(Math.abs(qFloat[1] - skewFloats[990]) < 1e-12);

        // 2. Integer column cleans fractional `.01` / `.99` endpoints while matching exact quantiles:
        const skewInts = new Float64Array(1000);
        for (let i = 0; i < 990; i++) skewInts[i] = 1 + Math.floor((i / 990) * 605);
        for (let i = 990; i < 1000; i++) skewInts[i] = 606 + (i - 990) * 750; // outliers up to 7,356
        const qInt = computeColumnPercentileDomain(skewInts, { statBounds: [1, 8113] });
        assert.ok(qInt);
        assert.equal(Number.isInteger(qInt[0]), true);
        assert.equal(Number.isInteger(qInt[1]), true);
        assert.ok(qInt[0] >= 5 && qInt[0] <= 8);
        assert.ok(qInt[1] >= 605 && qInt[1] <= 606);

        // 3. 99.5% zeros (`9,950` zeros + `50` positive values `10..500`) AND 99.00% zeros on all-integer
        //    indicator/rebate columns (`24,750` zeros + `250` ones or `10..500`, where `0.99 * 24999 = 24749.01`
        //    straddles `0` and `1`/`10` and rounds to `[0, 0]`) -> `null` fallback (never fractional `[0, 0.01]`!):
        const mostlyZeros = new Float64Array(10_000);
        for (let i = 9_950; i < 10_000; i++) {
            mostlyZeros[i] = 10 + ((i - 9_950) / 49) * 490;
        }
        assert.equal(
            computeColumnPercentileDomain(mostlyZeros),
            null,
            '99.5% zeros has empty 1%..99% interval and must return null for [min, max] fallback'
        );
        const binary99PctZeros = new Float64Array(25_000);
        binary99PctZeros.fill(1, 24_750);
        assert.equal(
            computeColumnPercentileDomain(binary99PctZeros),
            null,
            '99.00% zeros binary 0/1 integer column must fall back to null ([0, 1]) instead of fractional [0, 0.01]'
        );
        const intRebate99PctZeros = new Float64Array(25_000);
        for (let i = 24_750; i < 25_000; i++) {
            intRebate99PctZeros[i] = 10 + ((i - 24_750) % 491);
        }
        assert.equal(
            computeColumnPercentileDomain(intRebate99PctZeros),
            null,
            '99.00% zeros integer column where p99 < 0.5 must fall back to null ([0, 500]) instead of fractional [0, 0.1]'
        );

        // 3b. High-offset 1D RTO (`colOrigin >= 2^53`, e.g. `1e16` or nanosecond `1.7e18` Int64 timestamps):
        //     Sorting & `quantile_cont` interpolation run on shifted residuals before adding `colOrigin` back!
        const rtoResiduals = Float64Array.from({ length: 101 }, (_, i) => i);
        const qHighRto = computeColumnPercentileDomain(rtoResiduals, {
            colOrigin: 18_014_398_509_481_984, // 2^54 (> Number.MAX_SAFE_INTEGER)
            roundIfAllIntegers: false,
        });
        assert.ok(qHighRto);
        assert.ok(qHighRto[1] > qHighRto[0], '2^54 1D-RTO residual span must remain non-degenerate');
        const nsBase = 1_704_067_200_000_000_000n; // ~1.704e18 ns (> 2^60)
        const nsOriginNum = Number(nsBase);
        const nsExactOrigin = BigInt(nsOriginNum);
        const tNs = tableFromColumns({
            ts_ns: columnFromArray(
                Array.from({ length: 101 }, (_, i) => nsExactOrigin + BigInt(i * 1_000)),
                int64()
            ),
        });
        const extractedNs = extractTopTileColumnQuantilesFromTables([tNs], undefined, {
            ts_ns: nsOriginNum,
        });
        assert.ok(extractedNs?.ts_ns);
        assert.ok(extractedNs!.ts_ns![1] > extractedNs!.ts_ns![0]);

        // 4. All-equal constant column & N < 2 (0 rows, 1 row, or 99 NaNs + 1 finite row) -> `null`:
        assert.equal(computeColumnPercentileDomain(new Float64Array(500).fill(42.0)), null);
        assert.equal(computeColumnPercentileDomain([]), null);
        assert.equal(computeColumnPercentileDomain([123.4]), null);
        const oneFiniteAmongNaNs = new Float64Array(100).fill(Number.NaN);
        oneFiniteAmongNaNs[37] = 99.5;
        assert.equal(computeColumnPercentileDomain(oneFiniteAmongNaNs), null);

        // 5. NaN / NULL / Infinity exclusion + 1D RTO `colOrigin` restoration in Arrow IPC lane tables:
        const baseEpoch = 1_710_000_000_000n;
        const tMetric = tableFromColumns({
            metric_f64: columnFromArray(
                [null, 10.5, Number.NaN, 20.5, 30.5, null, 40.5, 5000.25],
                float64()
            ),
        });
        const tTs = tableFromColumns({
            ts_i64: columnFromArray(
                [
                    baseEpoch + 100n,
                    null,
                    baseEpoch + 200n,
                    baseEpoch + 300n,
                    baseEpoch + 400n,
                    baseEpoch + 90_000n,
                ],
                int64()
            ),
        });
        const tMostlyZero = tableFromColumns({
            mostly_zero: columnFromArray(
                Array.from({ length: 400 }, (_, i) => (i === 399 ? 500 : 0)),
                int32()
            ),
        });
        const tCat = tableFromColumns({
            cat_col: columnFromArray(['a', 'b', 'a', 'c', 'b', 'a'], dictionary(utf8(), int8())),
        });
        const extractedQ = extractTopTileColumnQuantilesFromTables(
            [tMetric, tTs, tMostlyZero, tCat],
            undefined,
            { ts_i64: Number(baseEpoch) }
        );
        assert.ok(extractedQ);
        // `cat_col` is dictionary-encoded -> skipped!
        assert.equal('cat_col' in extractedQ, false);
        // `mostly_zero` (399/400 = 99.75% zeros) -> `null`!
        assert.equal(extractedQ.mostly_zero, null);
        // `metric_f64` has 5 finite values `[10.5, 20.5, 30.5, 40.5, 5000.25]` (`N = 5`, `0.01*4 = 0.04`, `0.99*4 = 3.96`):
        assert.ok(extractedQ.metric_f64);
        assert.ok(Math.abs(extractedQ.metric_f64![0] - (10.5 + 0.04 * 10.0)) < 1e-9);
        assert.ok(Math.abs(extractedQ.metric_f64![1] - (40.5 + 0.96 * (5000.25 - 40.5))) < 1e-9);
        // `ts_i64` restored `baseEpoch` (`1.71e12`) in Float64:
        assert.ok(extractedQ.ts_i64);
        assert.ok(extractedQ.ts_i64![0] >= Number(baseEpoch) + 100);
        assert.ok(extractedQ.ts_i64![1] <= Number(baseEpoch) + 90_000);

        // 6. Real `lmsys_light.arrowtiles` top-tile `0/0/0` vs full 2,835,490-row `quantile_cont` (`<= 10%` on both 1% & 99%):
        const siblingLmsys = path.resolve(
            path.dirname(fileURLToPath(import.meta.url)),
            '..',
            '..',
            '..',
            'duckdb-arrowtiles',
            'logs',
            'assets',
            'v02_test_files',
            'lmsys_light.arrowtiles'
        );
        const zstdDec = (zlib as any).zstdDecompressSync as
            | ((buf: Uint8Array) => Buffer)
            | undefined;
        if (fs.existsSync(siblingLmsys) && typeof zstdDec === 'function') {
            const { parseLaneTablesFromPayloads } = await import('../../src/workerCodec.ts');
            const { V02_LANE_STEP } = await import('../../src/PMTilesClient.ts');
            const fd = fs.openSync(siblingLmsys, 'r');
            try {
                const src = {
                    getKey: () => siblingLmsys,
                    getBytes: async (offset: number, length: number) => {
                        const buf = Buffer.alloc(length);
                        const n = fs.readSync(fd, buf, 0, length, offset);
                        return {
                            data: buf.buffer.slice(
                                buf.byteOffset,
                                buf.byteOffset + n
                            ) as ArrayBuffer,
                        };
                    },
                };
                const decomp = async (ab: ArrayBuffer, comp: Compression): Promise<ArrayBuffer> => {
                    const code = comp as number;
                    if (comp === Compression.None || code === 1) return ab;
                    if (comp === Compression.Gzip || code === 2) {
                        return decompressSync(new Uint8Array(ab)).slice().buffer as ArrayBuffer;
                    }
                    return zstdDec(new Uint8Array(ab)).slice().buffer as ArrayBuffer;
                };
                const cache = new SharedPromiseCache(256, true, decomp);
                const pm = new PMTiles(src, cache, decomp);
                const header = await pm.getHeader();
                const metadata: any = await pm.getMetadata();
                const hdrMeta = validateArchiveHeaderMetadata(metadata);
                const laneConfigs = hdrMeta.rawLaneSpecs.map((s) => ({
                    index: s.index,
                    name: s.name,
                    kind: s.kind,
                    isKnown: s.isKnown,
                    schemaBytes: s.schemaBytes,
                    packing: s.packing,
                    requireChecksum: true,
                }));

                const readPieceRaw = async (pieceId: number): Promise<ArrayBuffer | null> => {
                    const walk = async (dirOff: number, dirLen: number): Promise<ArrayBuffer | null> => {
                        const entries = await cache.getDirectory(src, dirOff, dirLen, header);
                        const hit = findTile(entries, pieceId);
                        if (!hit) return null;
                        if (hit.runLength === 0) {
                            return walk(header.leafDirectoryOffset + hit.offset, hit.length);
                        }
                        const r = await src.getBytes(header.tileDataOffset + hit.offset, hit.length);
                        return r.data;
                    };
                    return walk(header.rootDirectoryOffset, header.rootDirectoryLength);
                };

                for (const [colName, laneIdx, trueP01Ref, trueP99Ref] of [
                    ['num_of_tokens', 2, 1, 606],
                    ['turn', 3, 1, 45],
                ] as const) {
                    const topBuf = await readPieceRaw(laneIdx * V02_LANE_STEP + 0);
                    assert.ok(topBuf, `expected 0/0/0 piece for ${colName}`);
                    const topTables = parseLaneTablesFromPayloads(
                        [topBuf],
                        [laneIdx],
                        laneConfigs,
                        (u8) => new Uint8Array(zstdDec(u8))
                    );
                    const qTop = extractTopTileColumnQuantilesFromTables(topTables)?.[colName];
                    assert.ok(qTop, `expected valid [p01, p99] on 0/0/0 ${colName}`);
                    const relErr01 = Math.abs(qTop[0] - trueP01Ref) / Math.max(1, Math.abs(trueP01Ref));
                    const relErr99 = Math.abs(qTop[1] - trueP99Ref) / Math.max(1, Math.abs(trueP99Ref));
                    assert.ok(
                        relErr01 <= 0.1,
                        `${colName} p01=${qTop[0]} vs exact=${trueP01Ref} (relErr=${relErr01})`
                    );
                    assert.ok(
                        relErr99 <= 0.1,
                        `${colName} p99=${qTop[1]} vs exact=${trueP99Ref} (relErr=${relErr99})`
                    );
                }
            } finally {
                fs.closeSync(fd);
            }
        }
    });
});
