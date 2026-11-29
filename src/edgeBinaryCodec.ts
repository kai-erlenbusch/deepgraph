import type { ColumnarEdgeBatch } from './lib/types.ts';

export const DGE1_MAGIC = 0x31454744; // ASCII 'DGE1' little-endian
export const DGE1_VERSION = 1;
export const DGE1_MAX_EDGES = 100_000;

export const DGE1_HEADER_FLAG_TRUNCATED = 1;
export const DGE1_HEADER_FLAG_HAS_ENDPOINT_FLAGS = 2;
export const DGE1_HEADER_FLAG_HAS_WEIGHTS = 4;
export const DGE1_HEADER_FLAG_HAS_CURVATURES = 8;
export const DGE1_HEADER_FLAG_HAS_COLOR_HEXES = 16;
export const DGE1_HEADER_FLAG_HAS_SOURCE_ROW_IDS = 32;
export const DGE1_HEADER_FLAG_HAS_TARGET_ROW_IDS = 64;
export const DGE1_HEADER_FLAG_HAS_ATTRIBUTES = 128;

export const DGE1_EP_FLAG_HAS_SRC_ID = 1;
export const DGE1_EP_FLAG_HAS_DST_ID = 2;
export const DGE1_EP_FLAG_HAS_DIR_OVERRIDE = 4;
export const DGE1_EP_FLAG_DIR_VALUE = 8;
export const DGE1_EP_FLAG_HAS_COLOR_OVERRIDE = 16;

interface Dge1AttrColumnDescriptor {
    side: 'source' | 'target';
    name: string;
    kind: 'f64' | 'json';
    byteOffset?: number;
    values?: ReadonlyArray<string | number | null>;
}

const utf8Encoder = new TextEncoder();
const utf8Decoder = new TextDecoder();

function align8(byteOffset: number): number {
    if (!Number.isSafeInteger(byteOffset) || byteOffset < 0) {
        throw new RangeError(`Invalid DGE1 byte offset: ${byteOffset}`);
    }
    const r = byteOffset % 8;
    return r === 0 ? byteOffset : byteOffset + (8 - r);
}

function isNumericTypedColumn(
    col: unknown
): col is Float32Array | Float64Array | Int32Array | Uint32Array {
    return (
        col instanceof Float64Array ||
        col instanceof Float32Array ||
        col instanceof Int32Array ||
        col instanceof Uint32Array
    );
}

/**
 * Encodes a `ColumnarEdgeBatch` into an 8-byte-aligned `DGE1` binary `ArrayBuffer`.
 *
 * Byte layout for `N = count` (`0 <= N <= 100,000`):
 * - `[0..32)`: 32-byte header (`magic`, `version`, `count`, `headerFlags`, `attrJsonByteLen`, `attrBinByteLen`, `rsv0`, `rsv1`)
 * - `[32 .. 32 + 8*N)`: `sourceRowIds` (`BigUint64Array`, 8-byte aligned)
 * - `[32 + 8*N .. 32 + 16*N)`: `targetRowIds` (`BigUint64Array`, 8-byte aligned)
 * - `[32 + 16*N .. 32 + 32*N)`: `sourceXY` (`Float64Array`, `2*N`, 8-byte aligned)
 * - `[32 + 32*N .. 32 + 48*N)`: `targetXY` (`Float64Array`, `2*N`, 8-byte aligned)
 * - `[32 + 48*N .. 32 + 52*N)`: `weights` (`Float32Array`, 4-byte aligned)
 * - `[32 + 52*N .. 32 + 56*N)`: `curvatures` (`Float32Array`, 4-byte aligned)
 * - `[32 + 56*N .. 32 + 60*N)`: `colorHexes` (`Uint32Array`, 4-byte aligned)
 * - `[32 + 60*N .. 32 + 61*N)`: `endpointFlags` (`Uint8Array`, 1-byte aligned)
 * - `jsonStart = (32 + 61*N + 7) & ~7`: optional UTF-8 attribute manifest JSON
 * - `attrBinStart = (jsonStart + attrJsonByteLen + 7) & ~7`: optional 8-byte-aligned `Float64Array(N)` attribute columns
 * - `totalBytes = (attrBinStart + attrBinByteLen + 7) & ~7`
 */
export function encodeDge1ColumnarEdgeBatch(batch: ColumnarEdgeBatch): ArrayBuffer {
    const rawCount = Number.isFinite(batch.count) ? Math.max(0, Math.trunc(batch.count)) : 0;
    const truncated = Boolean(batch.truncated) || rawCount > DGE1_MAX_EDGES;
    const N = Math.min(rawCount, DGE1_MAX_EDGES);

    if (batch.sourceXY.length < N * 2 || batch.targetXY.length < N * 2) {
        throw new RangeError(
            `ColumnarEdgeBatch sourceXY/targetXY length (${batch.sourceXY.length}/${batch.targetXY.length}) < ${N * 2}`
        );
    }

    const descriptors: Dge1AttrColumnDescriptor[] = [];
    const numericColsToCopy: { src: Float32Array | Float64Array | Int32Array | Uint32Array; byteOffset: number }[] = [];
    let attrBinByteLen = 0;

    const collectSideAttrs = (
        side: 'source' | 'target',
        dict: ColumnarEdgeBatch['sourceAttributes']
    ) => {
        if (!dict) return;
        for (const [name, col] of Object.entries(dict)) {
            if (!col) continue;
            if (isNumericTypedColumn(col)) {
                const byteOffset = attrBinByteLen;
                attrBinByteLen += N * 8;
                descriptors.push({ side, name, kind: 'f64', byteOffset });
                numericColsToCopy.push({ src: col, byteOffset });
            } else if (Array.isArray(col)) {
                descriptors.push({
                    side,
                    name,
                    kind: 'json',
                    values: col.slice(0, N),
                });
            }
        }
    };
    collectSideAttrs('source', batch.sourceAttributes);
    collectSideAttrs('target', batch.targetAttributes);

    const hasAttrs = descriptors.length > 0;
    const jsonBytes = hasAttrs ? utf8Encoder.encode(JSON.stringify(descriptors)) : new Uint8Array(0);
    const attrJsonByteLen = jsonBytes.byteLength;

    const flagsOffset = 32 + 60 * N;
    const flagsEnd = 32 + 61 * N;
    const jsonStart = align8(flagsEnd);
    const attrBinStart = align8(jsonStart + attrJsonByteLen);
    const totalBytes = align8(attrBinStart + attrBinByteLen);

    let headerFlags = 0;
    if (truncated) headerFlags |= DGE1_HEADER_FLAG_TRUNCATED;
    if (batch.endpointFlags) headerFlags |= DGE1_HEADER_FLAG_HAS_ENDPOINT_FLAGS;
    if (batch.weights) headerFlags |= DGE1_HEADER_FLAG_HAS_WEIGHTS;
    if (batch.curvatures) headerFlags |= DGE1_HEADER_FLAG_HAS_CURVATURES;
    if (batch.colorHexes) headerFlags |= DGE1_HEADER_FLAG_HAS_COLOR_HEXES;
    if (batch.sourceRowIds) headerFlags |= DGE1_HEADER_FLAG_HAS_SOURCE_ROW_IDS;
    if (batch.targetRowIds) headerFlags |= DGE1_HEADER_FLAG_HAS_TARGET_ROW_IDS;
    if (hasAttrs) headerFlags |= DGE1_HEADER_FLAG_HAS_ATTRIBUTES;

    const out = new ArrayBuffer(totalBytes);
    const hdrU32 = new Uint32Array(out, 0, 8);
    hdrU32[0] = DGE1_MAGIC;
    hdrU32[1] = DGE1_VERSION;
    hdrU32[2] = N >>> 0;
    hdrU32[3] = headerFlags >>> 0;
    hdrU32[4] = attrJsonByteLen >>> 0;
    hdrU32[5] = attrBinByteLen >>> 0;
    hdrU32[6] = 0;
    hdrU32[7] = 0;

    if (N > 0) {
        const srcIdsOut = new BigUint64Array(out, 32, N);
        if (batch.sourceRowIds) {
            const sIds = batch.sourceRowIds;
            const lim = Math.min(N, sIds.length);
            for (let i = 0; i < lim; i++) {
                const v = sIds[i];
                srcIdsOut[i] = typeof v === 'bigint' ? BigInt.asUintN(64, v) : BigInt(v >>> 0);
            }
        }

        const dstIdsOut = new BigUint64Array(out, 32 + 8 * N, N);
        if (batch.targetRowIds) {
            const tIds = batch.targetRowIds;
            const lim = Math.min(N, tIds.length);
            for (let i = 0; i < lim; i++) {
                const v = tIds[i];
                dstIdsOut[i] = typeof v === 'bigint' ? BigInt.asUintN(64, v) : BigInt(v >>> 0);
            }
        }

        const srcXYOut = new Float64Array(out, 32 + 16 * N, 2 * N);
        for (let i = 0; i < 2 * N; i++) srcXYOut[i] = batch.sourceXY[i];

        const dstXYOut = new Float64Array(out, 32 + 32 * N, 2 * N);
        for (let i = 0; i < 2 * N; i++) dstXYOut[i] = batch.targetXY[i];

        const weightsOut = new Float32Array(out, 32 + 48 * N, N);
        if (batch.weights) {
            const w = batch.weights;
            const lim = Math.min(N, w.length);
            for (let i = 0; i < lim; i++) weightsOut[i] = w[i];
            for (let i = lim; i < N; i++) weightsOut[i] = Number.NaN;
        } else {
            weightsOut.fill(Number.NaN);
        }

        const curvOut = new Float32Array(out, 32 + 52 * N, N);
        if (batch.curvatures) {
            const c = batch.curvatures;
            const lim = Math.min(N, c.length);
            for (let i = 0; i < lim; i++) curvOut[i] = c[i];
            for (let i = lim; i < N; i++) curvOut[i] = Number.NaN;
        } else {
            curvOut.fill(Number.NaN);
        }

        const colorsOut = new Uint32Array(out, 32 + 56 * N, N);
        if (batch.colorHexes) {
            colorsOut.set(batch.colorHexes.subarray(0, Math.min(N, batch.colorHexes.length)));
        }

        const epFlagsOut = new Uint8Array(out, flagsOffset, N);
        if (batch.endpointFlags) {
            epFlagsOut.set(batch.endpointFlags.subarray(0, Math.min(N, batch.endpointFlags.length)));
        } else {
            const defaultMask =
                (batch.sourceRowIds ? DGE1_EP_FLAG_HAS_SRC_ID : 0) |
                (batch.targetRowIds ? DGE1_EP_FLAG_HAS_DST_ID : 0) |
                (batch.colorHexes ? DGE1_EP_FLAG_HAS_COLOR_OVERRIDE : 0);
            if (defaultMask !== 0) {
                epFlagsOut.fill(defaultMask);
            }
        }
    }

    if (attrJsonByteLen > 0) {
        new Uint8Array(out, jsonStart, attrJsonByteLen).set(jsonBytes);
    }

    for (const item of numericColsToCopy) {
        const dstF64 = new Float64Array(out, attrBinStart + item.byteOffset, N);
        const lim = Math.min(N, item.src.length);
        for (let i = 0; i < lim; i++) {
            dstF64[i] = item.src[i];
        }
        for (let i = lim; i < N; i++) {
            dstF64[i] = Number.NaN;
        }
    }

    return out;
}

/**
 * Decodes an 8-byte-aligned `DGE1` binary payload into a `ColumnarEdgeBatch` using zero-copy
 * TypedArray views whenever `input` is 8-byte aligned.
 */
export function decodeDge1ColumnarEdgeBatch(input: ArrayBuffer | Uint8Array): ColumnarEdgeBatch {
    let buf: ArrayBuffer;
    let baseOffset = 0;
    let byteLength: number;

    if (input instanceof Uint8Array) {
        byteLength = input.byteLength;
        if ((input.byteOffset & 7) === 0 && input.buffer instanceof ArrayBuffer) {
            buf = input.buffer;
            baseOffset = input.byteOffset;
        } else {
            const copy = input.slice();
            buf = copy.buffer as ArrayBuffer;
            baseOffset = 0;
        }
    } else {
        buf = input;
        byteLength = input.byteLength;
    }

    if (byteLength < 32) {
        throw new Error(`Invalid DGE1 buffer: byteLength (${byteLength}) < 32`);
    }

    const hdr = new DataView(buf, baseOffset, 32);
    const magic = hdr.getUint32(0, true);
    if (magic !== DGE1_MAGIC) {
        throw new Error(`Invalid DGE1 magic: 0x${magic.toString(16)} (expected 0x31454744)`);
    }
    const version = hdr.getUint32(4, true);
    if (version !== DGE1_VERSION) {
        throw new Error(`Unsupported DGE1 version: ${version} (expected ${DGE1_VERSION})`);
    }
    const N = hdr.getUint32(8, true);
    if (N > DGE1_MAX_EDGES) {
        throw new RangeError(`DGE1 edge count (${N}) exceeds cap (${DGE1_MAX_EDGES})`);
    }
    const headerFlags = hdr.getUint32(12, true);
    const attrJsonByteLen = hdr.getUint32(16, true);
    const attrBinByteLen = hdr.getUint32(20, true);
    if (attrJsonByteLen > byteLength || attrBinByteLen > byteLength) {
        throw new RangeError(
            `Truncated DGE1 payload: attr lengths (${attrJsonByteLen} + ${attrBinByteLen} B) exceed ${byteLength} B`
        );
    }

    const flagsOffset = 32 + 60 * N;
    const flagsEnd = 32 + 61 * N;
    const jsonStart = align8(flagsEnd);
    const attrBinStart = align8(jsonStart + attrJsonByteLen);
    const requiredBytes = align8(attrBinStart + attrBinByteLen);

    if (
        requiredBytes > byteLength ||
        jsonStart + attrJsonByteLen > byteLength ||
        attrBinStart + attrBinByteLen > byteLength
    ) {
        throw new RangeError(
            `Truncated DGE1 payload: required ${requiredBytes} B, got ${byteLength} B`
        );
    }

    const sourceRowIds =
        (headerFlags & DGE1_HEADER_FLAG_HAS_SOURCE_ROW_IDS) !== 0
            ? new BigUint64Array(buf, baseOffset + 32, N)
            : undefined;
    const targetRowIds =
        (headerFlags & DGE1_HEADER_FLAG_HAS_TARGET_ROW_IDS) !== 0
            ? new BigUint64Array(buf, baseOffset + 32 + 8 * N, N)
            : undefined;
    const sourceXY = new Float64Array(buf, baseOffset + 32 + 16 * N, 2 * N);
    const targetXY = new Float64Array(buf, baseOffset + 32 + 32 * N, 2 * N);
    const weights =
        (headerFlags & DGE1_HEADER_FLAG_HAS_WEIGHTS) !== 0
            ? new Float32Array(buf, baseOffset + 32 + 48 * N, N)
            : undefined;
    const curvatures =
        (headerFlags & DGE1_HEADER_FLAG_HAS_CURVATURES) !== 0
            ? new Float32Array(buf, baseOffset + 32 + 52 * N, N)
            : undefined;
    const colorHexes =
        (headerFlags & DGE1_HEADER_FLAG_HAS_COLOR_HEXES) !== 0
            ? new Uint32Array(buf, baseOffset + 32 + 56 * N, N)
            : undefined;
    const endpointFlags =
        (headerFlags & DGE1_HEADER_FLAG_HAS_ENDPOINT_FLAGS) !== 0 ||
        sourceRowIds !== undefined ||
        targetRowIds !== undefined ||
        colorHexes !== undefined
            ? new Uint8Array(buf, baseOffset + flagsOffset, N)
            : undefined;

    let sourceAttributes: NonNullable<ColumnarEdgeBatch['sourceAttributes']> | undefined;
    let targetAttributes: NonNullable<ColumnarEdgeBatch['targetAttributes']> | undefined;

    if ((headerFlags & DGE1_HEADER_FLAG_HAS_ATTRIBUTES) !== 0 && attrJsonByteLen > 0) {
        const jsonSlice = new Uint8Array(buf, baseOffset + jsonStart, attrJsonByteLen);
        const parsed = JSON.parse(utf8Decoder.decode(jsonSlice)) as Dge1AttrColumnDescriptor[];
        if (Array.isArray(parsed)) {
            for (const col of parsed) {
                if (!col || typeof col.name !== 'string') continue;
                if (
                    col.name === '__proto__' ||
                    col.name === 'constructor' ||
                    col.name === 'prototype'
                ) {
                    throw new Error(`Disallowed DGE1 attribute column name: '${col.name}'`);
                }
                const targetBag =
                    col.side === 'target'
                        ? (targetAttributes ??= {})
                        : (sourceAttributes ??= {});
                if (col.kind === 'f64' && col.byteOffset !== undefined) {
                    if (
                        !Number.isSafeInteger(col.byteOffset) ||
                        col.byteOffset < 0 ||
                        col.byteOffset % 8 !== 0 ||
                        col.byteOffset + N * 8 > attrBinByteLen
                    ) {
                        throw new RangeError(
                            `Invalid DGE1 f64 column '${col.name}' offset ${col.byteOffset}`
                        );
                    }
                    Object.defineProperty(targetBag, col.name, {
                        value: new Float64Array(
                            buf,
                            baseOffset + attrBinStart + col.byteOffset,
                            N
                        ),
                        enumerable: true,
                        writable: true,
                        configurable: true,
                    });
                } else if (col.kind === 'json' && Array.isArray(col.values)) {
                    Object.defineProperty(targetBag, col.name, {
                        value: col.values,
                        enumerable: true,
                        writable: true,
                        configurable: true,
                    });
                }
            }
        }
    }

    return {
        count: N,
        sourceXY,
        targetXY,
        ...(sourceRowIds ? { sourceRowIds } : {}),
        ...(targetRowIds ? { targetRowIds } : {}),
        ...(endpointFlags ? { endpointFlags } : {}),
        ...(weights ? { weights } : {}),
        ...(curvatures ? { curvatures } : {}),
        ...(colorHexes ? { colorHexes } : {}),
        ...(sourceAttributes ? { sourceAttributes } : {}),
        ...(targetAttributes ? { targetAttributes } : {}),
        truncated: (headerFlags & DGE1_HEADER_FLAG_TRUNCATED) !== 0,
    };
}
