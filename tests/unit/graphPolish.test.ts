import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
    DGE1_EP_FLAG_DIR_VALUE,
    DGE1_EP_FLAG_HAS_COLOR_OVERRIDE,
    DGE1_EP_FLAG_HAS_DIR_OVERRIDE,
    DGE1_EP_FLAG_HAS_DST_ID,
    DGE1_EP_FLAG_HAS_SRC_ID,
    decodeDge1ColumnarEdgeBatch,
    encodeDge1ColumnarEdgeBatch,
} from '../../src/edgeBinaryCodec.ts';
import {
    evaluateNonGeoFilterColumnarCpu,
    evaluateNonGeoFilterCpu,
    parseExactRowIdBigInt,
    parseOptionalRowId64,
    projectDataToWorld64,
    type AxisProjectionContext,
} from '../../src/core/FilterGpuResources.ts';
import {
    isSameHighlightMarker,
    type HighlightMarkerSpec,
} from '../../src/core/HighlightOverlay.ts';
import type { ColumnarEdgeBatch, DeepgraphFilter } from '../../src/lib/types.ts';

describe('Horizon 1 v0.1.3 — DGE1 Binary Codec, Non-Geo CPU Filters & Marker Identity', () => {
    it('round-trips DGE1 ColumnarEdgeBatch across odd counts, >= 2^63 UBIGINT IDs, NaN sentinels, and unaligned Uint8Array views', () => {
        for (const N of [0, 1, 3, 7, 131]) {
            const sourceXY = new Float64Array(N * 2);
            const targetXY = new Float64Array(N * 2);
            const sourceRowIds = new BigUint64Array(N);
            const targetRowIds = new BigUint64Array(N);
            const endpointFlags = new Uint8Array(N);
            const weights = new Float32Array(N);
            const curvatures = new Float32Array(N);
            const colorHexes = new Uint32Array(N);
            const srcXNcvis = new Float64Array(N);
            const dstXNcvis = new Float64Array(N);
            const srcModels: (string | null)[] = [];

            for (let i = 0; i < N; i++) {
                sourceXY[i * 2] = -12.5 + i * 0.25;
                sourceXY[i * 2 + 1] = 8.125 - i * 0.125;
                targetXY[i * 2] = 42.75 + i * 0.5;
                targetXY[i * 2 + 1] = -19.5 + i * 0.375;
                sourceRowIds[i] = (1n << 63n) + BigInt(i * 17 + 3);
                targetRowIds[i] = BigInt(i + 1000);
                endpointFlags[i] =
                    DGE1_EP_FLAG_HAS_SRC_ID |
                    DGE1_EP_FLAG_HAS_DST_ID |
                    DGE1_EP_FLAG_HAS_DIR_OVERRIDE |
                    (i % 2 === 0 ? DGE1_EP_FLAG_DIR_VALUE : 0) |
                    (i % 3 === 0 ? DGE1_EP_FLAG_HAS_COLOR_OVERRIDE : 0);
                weights[i] = i % 4 === 0 ? Number.NaN : 0.1 + (i % 9) * 0.1;
                curvatures[i] = i % 5 === 0 ? Number.NaN : -0.25 + (i % 7) * 0.08;
                colorHexes[i] = (0x38bdf8 + i) >>> 0;
                srcXNcvis[i] = i % 6 === 0 ? Number.NaN : i * 1.5;
                dstXNcvis[i] = i * -2.25;
                srcModels.push(i % 2 === 0 ? 'gpt-4' : null);
            }

            const batch: ColumnarEdgeBatch = {
                count: N,
                sourceXY,
                targetXY,
                sourceRowIds,
                targetRowIds,
                endpointFlags,
                weights,
                curvatures,
                colorHexes,
                sourceAttributes: {
                    x_ncvis: srcXNcvis,
                    model: srcModels,
                },
                targetAttributes: {
                    x_ncvis: dstXNcvis,
                },
                truncated: N === 131,
            };

            const encoded = encodeDge1ColumnarEdgeBatch(batch);
            assert.equal(encoded.byteLength % 8, 0, `totalBytes must be 8-byte aligned for N=${N}`);

            // Test both aligned ArrayBuffer AND unaligned Uint8Array(offset=3) decoding
            const unalignedBacking = new Uint8Array(encoded.byteLength + 5);
            unalignedBacking.set(new Uint8Array(encoded), 3);
            const unalignedSlice = unalignedBacking.subarray(3, 3 + encoded.byteLength);

            for (const decoded of [
                decodeDge1ColumnarEdgeBatch(encoded),
                decodeDge1ColumnarEdgeBatch(unalignedSlice),
            ]) {
                assert.equal(decoded.count, N);
                assert.equal(decoded.truncated, N === 131);
                assert.equal(decoded.sourceXY.length, N * 2);
                assert.equal(decoded.targetXY.length, N * 2);
                for (let i = 0; i < N; i++) {
                    assert.equal(decoded.sourceXY[i * 2], sourceXY[i * 2]);
                    assert.equal(decoded.targetXY[i * 2 + 1], targetXY[i * 2 + 1]);
                    assert.equal(decoded.sourceRowIds![i], sourceRowIds[i]);
                    assert.equal(decoded.targetRowIds![i], targetRowIds[i]);
                    assert.equal(decoded.endpointFlags![i], endpointFlags[i]);
                    if (Number.isNaN(weights[i])) {
                        assert.ok(Number.isNaN(decoded.weights![i]));
                    } else {
                        assert.ok(Math.abs(decoded.weights![i] - weights[i]) < 1e-6);
                    }
                    if (Number.isNaN(curvatures[i])) {
                        assert.ok(Number.isNaN(decoded.curvatures![i]));
                    } else {
                        assert.ok(Math.abs(decoded.curvatures![i] - curvatures[i]) < 1e-6);
                    }
                    const decSrcX = (decoded.sourceAttributes!.x_ncvis as Float64Array)[i];
                    if (Number.isNaN(srcXNcvis[i])) {
                        assert.ok(Number.isNaN(decSrcX));
                    } else {
                        assert.equal(decSrcX, srcXNcvis[i]);
                    }
                    assert.equal(
                        (decoded.sourceAttributes!.model as ReadonlyArray<string | null>)[i],
                        srcModels[i]
                    );
                }
            }
        }
    });

    it('rejects malformed DGE1 magic and truncated payloads cleanly', () => {
        const badMagic = new ArrayBuffer(32);
        new Uint32Array(badMagic)[0] = 0xdeadbeef;
        assert.throws(() => decodeDge1ColumnarEdgeBatch(badMagic), /Invalid DGE1 magic/);

        const validOne = encodeDge1ColumnarEdgeBatch({
            count: 2,
            sourceXY: new Float64Array([0, 0, 1, 1]),
            targetXY: new Float64Array([2, 2, 3, 3]),
        });
        assert.throws(
            () => decodeDge1ColumnarEdgeBatch(new Uint8Array(validOne, 0, validOne.byteLength - 16)),
            /Truncated DGE1 payload/
        );

        // Hostile 32-bit bitwise integer overflow (`0xFFFFFF60` / `0x80000000`) in `attrBinByteLen`
        const overflowBuf = new ArrayBuffer(160);
        const ovHdr = new DataView(overflowBuf, 0, 32);
        ovHdr.setUint32(0, 0x31454744, true);
        ovHdr.setUint32(4, 1, true);
        ovHdr.setUint32(8, 1, true);
        ovHdr.setUint32(12, 128, true); // HAS_ATTRIBUTES
        ovHdr.setUint32(16, 64, true);
        ovHdr.setUint32(20, 0xffffff60, true);
        assert.throws(() => decodeDge1ColumnarEdgeBatch(overflowBuf), /Truncated DGE1 payload/);

        // Hostile `__proto__` attribute name and non-integer `byteOffset: 8.5`
        const protoJson = new TextEncoder().encode(
            JSON.stringify([{ side: 'source', name: '__proto__', kind: 'json', values: ['x'] }])
        );
        const protoLen = Math.ceil(protoJson.byteLength / 8) * 8;
        const protoBuf = new ArrayBuffer(96 + protoLen);
        const pHdr = new DataView(protoBuf, 0, 32);
        pHdr.setUint32(0, 0x31454744, true);
        pHdr.setUint32(4, 1, true);
        pHdr.setUint32(8, 1, true);
        pHdr.setUint32(12, 128, true);
        pHdr.setUint32(16, protoJson.byteLength, true);
        pHdr.setUint32(20, 0, true);
        new Uint8Array(protoBuf, 96, protoJson.byteLength).set(protoJson);
        assert.throws(() => decodeDge1ColumnarEdgeBatch(protoBuf), /Disallowed DGE1 attribute/);

        const fracJson = new TextEncoder().encode(
            JSON.stringify([{ side: 'source', name: 'score', kind: 'f64', byteOffset: 8.5 }])
        );
        const fracLen = Math.ceil(fracJson.byteLength / 8) * 8;
        const fracBuf = new ArrayBuffer(96 + fracLen + 16);
        const fHdr = new DataView(fracBuf, 0, 32);
        fHdr.setUint32(0, 0x31454744, true);
        fHdr.setUint32(4, 1, true);
        fHdr.setUint32(8, 1, true);
        fHdr.setUint32(12, 128, true);
        fHdr.setUint32(16, fracJson.byteLength, true);
        fHdr.setUint32(20, 16, true);
        new Uint8Array(fracBuf, 96, fracJson.byteLength).set(fracJson);
        assert.throws(() => decodeDge1ColumnarEdgeBatch(fracBuf), /Invalid DGE1 f64 column/);
    });

    it('preserves negative int64 row_id vs pendingDecode hover markers and unloaded neighbor identity', () => {
        const negSelected: HighlightMarkerSpec = {
            kind: 'selected',
            rowId: -42,
            rawRowIdx: 41,
            tileZ: 2,
            tileX: 1,
            tileY: 1,
            xU16: 100,
            yU16: 200,
            attributes: {},
        };
        const pendingHoverOtherTile: HighlightMarkerSpec = {
            kind: 'hover',
            rowId: -42, // -1 - 41
            pendingDecode: true,
            rawRowIdx: 41,
            tileZ: 3,
            tileX: 0,
            tileY: 0,
            xU16: 500,
            yU16: 600,
            attributes: {},
        };
        assert.equal(isSameHighlightMarker(negSelected, pendingHoverOtherTile), false);

        const unloadedNb1: HighlightMarkerSpec = {
            kind: 'neighbor',
            rowId: 1001,
            rawRowIdx: -1,
            tileZ: 0,
            tileX: 0,
            tileY: 0,
            xU16: 0,
            yU16: 0,
            spatialX: 10,
            spatialY: 20,
            attributes: {},
        };
        const unloadedNb2: HighlightMarkerSpec = {
            ...unloadedNb1,
            rowId: 1002,
            spatialX: 30,
            spatialY: 40,
        };
        assert.equal(isSameHighlightMarker(unloadedNb1, unloadedNb2), false);
        assert.equal(isSameHighlightMarker(unloadedNb1, { ...unloadedNb1 }), true);
        assert.equal(parseOptionalRowId64(-42), BigInt.asUintN(64, -42n));
        assert.equal(parseOptionalRowId64('5900000000000000123'), 5900000000000000123n);
        assert.equal(parseOptionalRowId64('18446744073709551615'), 18446744073709551615n);
        assert.equal(
            parseOptionalRowId64('-9223372036854775800'),
            BigInt.asUintN(64, -9223372036854775800n)
        );
        assert.equal(parseExactRowIdBigInt('-9223372036854775800'), -9223372036854775800n);
        assert.equal(parseExactRowIdBigInt(-9223372036854775800n), -9223372036854775800n);
        assert.equal(parseOptionalRowId64('0x10'), null);
        assert.equal(parseOptionalRowId64('1.5'), null);
        assert.equal(parseOptionalRowId64(''), null);
    });

    it('matches swapped spatial axes in projectDataToWorld64 and non-geometric CPU filter helpers', () => {
        const swappedCtx: AxisProjectionContext = {
            xAxis: { field: 'y_u16', transform: 'linear', domain: [0, 1], range: [-1, 1] },
            yAxis: { field: 'x_u16', transform: 'linear', domain: [0, 1], range: [-2, 2] },
            rootBounds: { minX: -1, maxX: 1, minY: -2, maxY: 2 },
            dataBounds: { min_x: 10, max_x: 30, min_y: 100, max_y: 500 },
            effectiveFlipY: false,
            colOrigins: {},
        };
        // dataX on xAxis ('y_u16'): 500 -> norm 0 -> range[0] = -1; 100 -> norm 1 -> range[1] = +1
        // dataY on yAxis ('x_u16'): 20 -> norm (20 - 10) / 20 = 0.5 -> range midpoint = 0
        const w = projectDataToWorld64(100, 20, swappedCtx);
        assert.ok(Math.abs(w.worldX - 1.0) < 1e-12);
        assert.ok(Math.abs(w.worldY - 0.0) < 1e-12);

        const filter: DeepgraphFilter = {
            ranges: { num_of_tokens: [50, 200] },
            categories: { model: ['gpt-4', 2] },
        };
        const dicts = { model: ['claude-2', 'gpt-4', 'vicuna-13b'] };
        assert.equal(
            evaluateNonGeoFilterCpu({ num_of_tokens: 120, model: 1 }, filter, dicts),
            true
        );
        assert.equal(
            evaluateNonGeoFilterCpu({ num_of_tokens: 120, model: 'claude-2' }, filter, dicts),
            false
        );

        const colAttrs = {
            num_of_tokens: new Float64Array([120, 15, 180]),
            model: ['vicuna-13b', 'gpt-4', 'claude-2'],
        };
        assert.equal(evaluateNonGeoFilterColumnarCpu(0, colAttrs, filter, dicts), true);
        assert.equal(evaluateNonGeoFilterColumnarCpu(1, colAttrs, filter, dicts), false);
        assert.equal(evaluateNonGeoFilterColumnarCpu(2, colAttrs, filter, dicts), false);

        // Mosaic 1D spatial range filter (`ranges.x_u16` / `ranges.y_u16`) evaluates against `(spatialX, spatialY)`
        const spatialRangeFilter: DeepgraphFilter = {
            ranges: { x_u16: [5, 15], y_u16: [20, 40] },
        };
        assert.equal(evaluateNonGeoFilterCpu({}, spatialRangeFilter, {}, 10, 30), true);
        assert.equal(evaluateNonGeoFilterCpu({}, spatialRangeFilter, {}, 18, 30), false);
        assert.equal(evaluateNonGeoFilterColumnarCpu(0, undefined, spatialRangeFilter, {}, 10, 30), true);
        assert.equal(evaluateNonGeoFilterColumnarCpu(0, undefined, spatialRangeFilter, {}, 10, 50), false);

        // Null, undefined, boolean, and empty-string attributes cull identically to WebGPU NaN when range spans 0
        const zeroSpanFilter: DeepgraphFilter = {
            ranges: { score: [-10, 10] },
        };
        assert.equal(evaluateNonGeoFilterCpu({ score: 0 }, zeroSpanFilter, {}), true);
        assert.equal(evaluateNonGeoFilterCpu({ score: '0' }, zeroSpanFilter, {}), true);
        assert.equal(evaluateNonGeoFilterCpu({ score: null }, zeroSpanFilter, {}), false);
        assert.equal(evaluateNonGeoFilterCpu({ score: undefined }, zeroSpanFilter, {}), false);
        assert.equal(evaluateNonGeoFilterCpu({ score: false }, zeroSpanFilter, {}), false);
        assert.equal(evaluateNonGeoFilterCpu({ score: true }, zeroSpanFilter, {}), false);
        assert.equal(evaluateNonGeoFilterCpu({ score: '' }, zeroSpanFilter, {}), false);
        assert.equal(evaluateNonGeoFilterCpu({ score: '   ' }, zeroSpanFilter, {}), false);

        const colWithNulls = {
            score: [0, null as unknown as string, '', '  ', '2.5'],
        };
        assert.equal(evaluateNonGeoFilterColumnarCpu(0, colWithNulls, zeroSpanFilter, {}), true);
        assert.equal(evaluateNonGeoFilterColumnarCpu(1, colWithNulls, zeroSpanFilter, {}), false);
        assert.equal(evaluateNonGeoFilterColumnarCpu(2, colWithNulls, zeroSpanFilter, {}), false);
        assert.equal(evaluateNonGeoFilterColumnarCpu(3, colWithNulls, zeroSpanFilter, {}), false);
        assert.equal(evaluateNonGeoFilterColumnarCpu(4, colWithNulls, zeroSpanFilter, {}), true);

        // Non-finite `batch.count` (`NaN`, `-Infinity`) encodes cleanly as 0-edge `DGE1` payload
        const nanDge1 = decodeDge1ColumnarEdgeBatch(
            encodeDge1ColumnarEdgeBatch({
                count: Number.NaN,
                sourceXY: new Float64Array(0),
                targetXY: new Float64Array(0),
            })
        );
        assert.equal(nanDge1.count, 0);
    });
});
