import {
    decimal as flDecimal,
    field as flField,
    Table,
    tableFromIPC,
    tableToIPC,
    Type,
} from '@uwdata/flechette';

export const tableNegDecimalMultipliers = new WeakMap<object, Record<string, number>>();

interface NormalizedSchemaCacheEntry {
    schemaBytes: Uint8Array;
    negDecimalMultipliers: Record<string, number> | null;
}

const normalizedSchemaCache = new WeakMap<Uint8Array, NormalizedSchemaCacheEntry>();

function normalizeNegativeDecimalSchema(schemaBytes: Uint8Array): NormalizedSchemaCacheEntry {
    const cached = normalizedSchemaCache.get(schemaBytes);
    if (cached) return cached;

    const schemaTbl = tableFromIPC([schemaBytes], FLECHETTE_IPC_OPTIONS);
    let negDecimalMultipliers: Record<string, number> | null = null;
    const patchedFields = schemaTbl.schema.fields.map((f: any) => {
        if (
            f.type?.typeId === Type.Decimal &&
            typeof f.type.scale === 'number' &&
            f.type.scale < 0
        ) {
            if (!negDecimalMultipliers) negDecimalMultipliers = {};
            negDecimalMultipliers[String(f.name)] = Math.pow(10, -f.type.scale);
            return flField(
                f.name,
                flDecimal(f.type.precision ?? 38, 0, f.type.bitWidth ?? 128),
                f.nullable,
                f.metadata
            );
        }
        return f;
    });

    if (!negDecimalMultipliers) {
        const entry: NormalizedSchemaCacheEntry = { schemaBytes, negDecimalMultipliers: null };
        normalizedSchemaCache.set(schemaBytes, entry);
        return entry;
    }

    const fullPatched = tableToIPC(
        new Table({ ...schemaTbl.schema, fields: patchedFields }, []),
        { format: 'stream' }
    )!;
    const entry: NormalizedSchemaCacheEntry = {
        schemaBytes: fullPatched.subarray(0, fullPatched.byteLength - 8),
        negDecimalMultipliers,
    };
    normalizedSchemaCache.set(schemaBytes, entry);
    return entry;
}

function splitLeadingIpcMessage(
    raw: Uint8Array
): { firstMsg: Uint8Array; rest: Uint8Array } | null {
    if (raw.byteLength < 8) return null;
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    let offset = 0;
    if (dv.getUint32(0, true) === 0xffffffff) {
        offset = 4;
    }
    if (offset + 4 > raw.byteLength) return null;
    const metaLen = dv.getInt32(offset, true);
    if (metaLen <= 0) return null;
    const end = offset + 4 + metaLen;
    if (end > raw.byteLength) return null;
    return {
        firstMsg: raw.subarray(0, end),
        rest: raw.subarray(end),
    };
}

export type LanePackingMode = 'none' | 'shuffle' | 'delta-shuffle';
export type KnownV02LaneKind = 'columns' | 'area' | 'groups';
export type V02LaneKind = KnownV02LaneKind | (string & {});

export function isKnownV02LaneKind(kind: unknown): kind is KnownV02LaneKind {
    return kind === 'columns' || kind === 'area' || kind === 'groups';
}

export interface WorkerLaneConfig {
    index: number;
    name: string;
    kind: V02LaneKind;
    isKnown: boolean;
    schemaBytes: Uint8Array;
    packing: LanePackingMode;
    requireChecksum: boolean;
}

export interface ParsedArrowSchemaField {
    name: string;
    type: string;
    nullable: boolean;
}

const unpackedTables = new WeakSet<object>();
let unpackScratch = new Uint8Array(0);

function ensureAlignedBytes(bytes: Uint8Array): Uint8Array {
    return bytes.byteOffset % 8 === 0 ? bytes : bytes.slice();
}

export function hasTrailingIpcEos(bytes: Uint8Array): boolean {
    const n = bytes.byteLength;
    return (
        n >= 8 &&
        bytes[n - 8] === 0xff &&
        bytes[n - 7] === 0xff &&
        bytes[n - 6] === 0xff &&
        bytes[n - 5] === 0xff &&
        bytes[n - 4] === 0x00 &&
        bytes[n - 3] === 0x00 &&
        bytes[n - 2] === 0x00 &&
        bytes[n - 1] === 0x00
    );
}

/**
 * Exact `SPEC.md` §7.2.6 / `packing.rs` byte-width allowlist:
 * `Int16/UInt16/Float16` -> `2`, `Int32/UInt32/Float32/Date32/Time32` -> `4`,
 * `Int64/UInt64/Float64/Date64/Time64/Timestamp/Duration` -> `8`.
 * Leaves `Int8/UInt8`, `Bool`, `Decimal*`, `Interval*`, `FixedSizeBinary`, `Utf8`, `Binary`, etc. untouched.
 */
export function getPackedByteWidth(type: any): 2 | 4 | 8 | null {
    if (!type || typeof type !== 'object') return null;
    switch (type.typeId) {
        case Type.Int:
            return type.bitWidth === 16
                ? 2
                : type.bitWidth === 32
                  ? 4
                  : type.bitWidth === 64
                    ? 8
                    : null;
        case Type.Float:
            return type.precision === 0
                ? 2
                : type.precision === 1
                  ? 4
                  : type.precision === 2
                    ? 8
                    : null;
        case Type.Date:
            return type.unit === 0 ? 4 : type.unit === 1 ? 8 : null;
        case Type.Time:
            return type.bitWidth === 32 ? 4 : type.bitWidth === 64 ? 8 : null;
        case Type.Timestamp:
        case Type.Duration:
            return 8;
        default:
            return null;
    }
}

function unpackByteSliceInPlace(
    targetBytes: Uint8Array,
    n: number,
    w: 2 | 4 | 8,
    delta: boolean
): void {
    const totalBytes = n * w;
    if (n <= 0 || totalBytes <= 0) return;
    if (unpackScratch.byteLength < totalBytes) {
        unpackScratch = new Uint8Array(Math.max(totalBytes, unpackScratch.byteLength * 2, 4096));
    }
    const src = unpackScratch;
    src.set(targetBytes);
    const aligned = targetBytes.byteOffset % w === 0;

    if (w === 2) {
        let last = 0;
        if (aligned) {
            const out16 = new Uint16Array(targetBytes.buffer, targetBytes.byteOffset, n);
            if (!delta) {
                for (let i = 0; i < n; i++) {
                    out16[i] = src[i] | (src[n + i] << 8);
                }
            } else {
                for (let i = 0; i < n; i++) {
                    const z = src[i] | (src[n + i] << 8);
                    last = (last + ((z >>> 1) ^ -(z & 1))) & 0xffff;
                    out16[i] = last;
                }
            }
        } else {
            for (let i = 0; i < n; i++) {
                let v = src[i] | (src[n + i] << 8);
                if (delta) {
                    v = (last + ((v >>> 1) ^ -(v & 1))) & 0xffff;
                    last = v;
                }
                targetBytes[i * 2] = v & 0xff;
                targetBytes[i * 2 + 1] = (v >>> 8) & 0xff;
            }
        }
        return;
    }

    if (w === 4) {
        const n2 = n * 2;
        const n3 = n * 3;
        let last = 0;
        if (aligned) {
            const out32 = new Uint32Array(targetBytes.buffer, targetBytes.byteOffset, n);
            if (!delta) {
                for (let i = 0; i < n; i++) {
                    out32[i] =
                        (src[i] |
                            (src[n + i] << 8) |
                            (src[n2 + i] << 16) |
                            (src[n3 + i] << 24)) >>>
                        0;
                }
            } else {
                for (let i = 0; i < n; i++) {
                    const z =
                        src[i] | (src[n + i] << 8) | (src[n2 + i] << 16) | (src[n3 + i] << 24);
                    last = (last + ((z >>> 1) ^ -(z & 1))) | 0;
                    out32[i] = last >>> 0;
                }
            }
        } else {
            const dv = new DataView(targetBytes.buffer, targetBytes.byteOffset, totalBytes);
            for (let i = 0; i < n; i++) {
                let v = src[i] | (src[n + i] << 8) | (src[n2 + i] << 16) | (src[n3 + i] << 24);
                if (delta) {
                    v = (last + ((v >>> 1) ^ -(v & 1))) | 0;
                    last = v;
                }
                dv.setUint32(i * 4, v >>> 0, true);
            }
        }
        return;
    }

    // w === 8: allocation-free 2 x 32-bit limb unpack & carry addition (`0` BigInt heap nodes)
    const n2 = n * 2;
    const n3 = n * 3;
    const n4 = n * 4;
    const n5 = n * 5;
    const n6 = n * 6;
    const n7 = n * 7;
    let lastLo = 0;
    let lastHi = 0;
    if (targetBytes.byteOffset % 4 === 0) {
        const out32 = new Uint32Array(targetBytes.buffer, targetBytes.byteOffset, n * 2);
        if (!delta) {
            for (let i = 0; i < n; i++) {
                out32[i * 2] =
                    (src[i] | (src[n + i] << 8) | (src[n2 + i] << 16) | (src[n3 + i] << 24)) >>> 0;
                out32[i * 2 + 1] =
                    (src[n4 + i] |
                        (src[n5 + i] << 8) |
                        (src[n6 + i] << 16) |
                        (src[n7 + i] << 24)) >>>
                    0;
            }
        } else {
            for (let i = 0; i < n; i++) {
                const zLo =
                    (src[i] | (src[n + i] << 8) | (src[n2 + i] << 16) | (src[n3 + i] << 24)) >>> 0;
                const zHi =
                    (src[n4 + i] |
                        (src[n5 + i] << 8) |
                        (src[n6 + i] << 16) |
                        (src[n7 + i] << 24)) >>>
                    0;
                const signMask = -(zLo & 1);
                const dLo = (((zLo >>> 1) | ((zHi & 1) << 31)) ^ signMask) >>> 0;
                const dHi = ((zHi >>> 1) ^ signMask) >>> 0;
                const sumLo = lastLo + dLo;
                lastLo = sumLo >>> 0;
                lastHi = (lastHi + dHi + (sumLo > 0xffffffff ? 1 : 0)) >>> 0;
                out32[i * 2] = lastLo;
                out32[i * 2 + 1] = lastHi;
            }
        }
    } else {
        const dv = new DataView(targetBytes.buffer, targetBytes.byteOffset, totalBytes);
        for (let i = 0; i < n; i++) {
            const zLo =
                (src[i] | (src[n + i] << 8) | (src[n2 + i] << 16) | (src[n3 + i] << 24)) >>> 0;
            const zHi =
                (src[n4 + i] |
                    (src[n5 + i] << 8) |
                    (src[n6 + i] << 16) |
                    (src[n7 + i] << 24)) >>>
                0;
            if (!delta) {
                dv.setUint32(i * 8, zLo, true);
                dv.setUint32(i * 8 + 4, zHi, true);
            } else {
                const signMask = -(zLo & 1);
                const dLo = (((zLo >>> 1) | ((zHi & 1) << 31)) ^ signMask) >>> 0;
                const dHi = ((zHi >>> 1) ^ signMask) >>> 0;
                const sumLo = lastLo + dLo;
                lastLo = sumLo >>> 0;
                lastHi = (lastHi + dHi + (sumLo > 0xffffffff ? 1 : 0)) >>> 0;
                dv.setUint32(i * 8, lastLo, true);
                dv.setUint32(i * 8 + 4, lastHi, true);
            }
        }
    }
}

/**
 * Unpacks all `SPEC.md` §7.2.6 numeric/temporal columns of `table` in-place once (`WeakSet`-guarded
 * so cached worker `Table` instances are never unpacked twice).
 */
export function unpackTableInPlace(table: any, packing: LanePackingMode | null | undefined): void {
    if (!table || !packing || packing === 'none' || unpackedTables.has(table)) {
        return;
    }
    unpackedTables.add(table);
    const delta = packing === 'delta-shuffle';
    const fields = table.schema?.fields;
    if (!Array.isArray(fields)) return;

    for (const field of fields) {
        const w = getPackedByteWidth(field?.type);
        if (!w) continue;
        const child = table.getChild(field.name);
        if (!child || !Array.isArray(child.data)) continue;
        for (const chunk of child.data) {
            const n = typeof chunk?.length === 'number' ? chunk.length : 0;
            const vals = chunk?.values;
            if (n <= 0 || !vals || !ArrayBuffer.isView(vals)) continue;
            const elemOff = typeof chunk.offset === 'number' && chunk.offset > 0 ? chunk.offset : 0;
            const byteStart = vals.byteOffset + elemOff * w;
            const byteLen = n * w;
            if (byteStart + byteLen > vals.buffer.byteLength) {
                throw new Error(
                    `Corrupt packed buffer in column '${String(field.name)}' (needed ${byteLen} bytes)`
                );
            }
            const slice = new Uint8Array(vals.buffer, byteStart, byteLen);
            unpackByteSliceInPlace(slice, n, w, delta);
        }
    }
}

export const MAX_ZSTD_UNCOMPRESSED_BYTES = 256 * 1024 * 1024; // 256 MiB hard WASM allocation ceiling
export const MAX_SAFE_BIGINT = 9007199254740991n;

export const FLECHETTE_IPC_OPTIONS = {
    useBigInt: true,
    useDate: false,
} as const;

export function hasZstdMagic(bytes: Uint8Array): boolean {
    return (
        bytes.byteLength >= 4 &&
        bytes[0] === 0x28 &&
        bytes[1] === 0xb5 &&
        bytes[2] === 0x2f &&
        bytes[3] === 0xfd
    );
}

/**
 * Parses the RFC 8878 §3.1.1.1 Zstandard Frame Header before WASM `_malloc` runs,
 * rejecting frames declaring `> 256 MiB` uncompressed content size (`DG-P2-3`).
 */
export function validateZstdFrameHeader(raw: Uint8Array, requireChecksum = false): void {
    if (!hasZstdMagic(raw)) {
        if (requireChecksum) {
            throw new Error('ArrowTiles v0.2 piece must be a Zstd frame with content checksum');
        }
        return;
    }
    if (raw.byteLength < 5) {
        throw new Error('Truncated Zstd frame header (< 5 bytes)');
    }
    const fhd = raw[4];
    if (requireChecksum && (fhd & 0x04) === 0) {
        throw new Error(
            'ArrowTiles v0.2 piece is missing required Zstd 4-byte content checksum (FHD bit 2)'
        );
    }
    const fcsFlag = (fhd >>> 6) & 0x3;
    const singleSegment = ((fhd >>> 5) & 0x1) !== 0;
    const dictIdFlag = fhd & 0x3;
    const dictBytes =
        dictIdFlag === 0 ? 0 : dictIdFlag === 1 ? 1 : dictIdFlag === 2 ? 2 : 4;
    const fcsOffset = 5 + (singleSegment ? 0 : 1) + dictBytes;
    const fcsBytes = fcsFlag === 0 ? (singleSegment ? 1 : 0) : 1 << fcsFlag;

    if (fcsBytes === 0) return;
    if (raw.byteLength < fcsOffset + fcsBytes) {
        throw new Error('Truncated Zstd frame content size header');
    }

    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    let contentSize: bigint;
    if (fcsBytes === 1) {
        contentSize = BigInt(raw[fcsOffset]);
    } else if (fcsBytes === 2) {
        contentSize = BigInt(dv.getUint16(fcsOffset, true) + 256);
    } else if (fcsBytes === 4) {
        contentSize = BigInt(dv.getUint32(fcsOffset, true));
    } else {
        contentSize = dv.getBigUint64(fcsOffset, true);
    }

    if (contentSize > BigInt(MAX_ZSTD_UNCOMPRESSED_BYTES)) {
        throw new Error(
            `Zstd frame content size (${contentSize.toString()} bytes) exceeds 256 MiB safety limit`
        );
    }
}

export function safeZstdDecompress(
    raw: Uint8Array,
    decompressFn: (input: Uint8Array) => Uint8Array,
    requireChecksum = false
): Uint8Array {
    validateZstdFrameHeader(raw, requireChecksum);
    const out = decompressFn(raw);
    if (out.byteLength > MAX_ZSTD_UNCOMPRESSED_BYTES) {
        throw new Error(
            `Decompressed Zstd payload (${out.byteLength} bytes) exceeds 256 MiB safety limit`
        );
    }
    return out;
}

export function flechetteTypeToString(type: any): string {
    if (!type || typeof type !== 'object') return String(type ?? 'unknown');
    switch (type.typeId) {
        case Type.Null:
            return 'null';
        case Type.Bool:
            return 'bool';
        case Type.Int: {
            const prefix = type.signed === false ? 'uint' : 'int';
            return `${prefix}${type.bitWidth ?? 32}`;
        }
        case Type.Float: {
            if (type.precision === 0) return 'float16';
            if (type.precision === 1) return 'float32';
            return 'float64';
        }
        case Type.Utf8:
            return 'utf8';
        case Type.LargeUtf8:
            return 'largeutf8';
        case Type.Utf8View:
            return 'utf8view';
        case Type.Binary:
            return 'binary';
        case Type.LargeBinary:
            return 'largebinary';
        case Type.BinaryView:
            return 'binaryview';
        case Type.FixedSizeBinary:
            return 'fixedsizebinary';
        case Type.Decimal:
            return `decimal${type.bitWidth ?? 128}`;
        case Type.Date:
            return type.unit === 0 ? 'date32' : 'date64';
        case Type.Timestamp:
            return 'timestamp';
        case Type.Time:
            return 'time';
        case Type.Duration:
            return 'duration';
        case Type.Interval:
            return 'interval';
        case Type.Dictionary:
            return 'dictionary';
        case Type.List:
        case Type.LargeList:
        case Type.FixedSizeList:
        case Type.ListView:
        case Type.LargeListView:
            return 'list';
        case Type.Struct:
            return 'struct';
        case Type.Map:
            return 'map';
        default:
            return `type_${String(type.typeId)}`;
    }
}

export function parseArrowSchemaFields(
    schemaBytes: Uint8Array
): ParsedArrowSchemaField[] {
    const aligned = ensureAlignedBytes(schemaBytes);
    const table = tableFromIPC([aligned], FLECHETTE_IPC_OPTIONS);
    return table.schema.fields.map((f: any) => ({
        name: String(f.name),
        type: flechetteTypeToString(f.type),
        nullable: Boolean(f.nullable),
    }));
}

export function parseTileTablesFromPayloads(
    buffers: (ArrayBuffer | Uint8Array | null)[],
    globalSchemaBuffer: Uint8Array | null,
    decompressFn: (input: Uint8Array) => Uint8Array
): any[] {
    const alignedGlobalSchema = globalSchemaBuffer ? ensureAlignedBytes(globalSchemaBuffer) : null;
    return buffers
        .map((buffer) => {
            if (!buffer || buffer.byteLength === 0) return null;
            let rawData: Uint8Array =
                buffer instanceof Uint8Array
                    ? buffer
                    : new Uint8Array(buffer);
            if (hasZstdMagic(rawData)) {
                rawData = safeZstdDecompress(rawData, decompressFn);
            }
            rawData = ensureAlignedBytes(rawData);

            let table: any = null;
            try {
                const direct = tableFromIPC(rawData, FLECHETTE_IPC_OPTIONS);
                if (direct && direct.numRows > 0 && direct.schema.fields.length > 0) {
                    table = direct;
                }
            } catch (err) {
                // Handle self-contained streams with negative-scale Decimal (`10n ** BigInt(scale)`)
                if (err instanceof RangeError) {
                    const split = splitLeadingIpcMessage(rawData);
                    if (split && split.rest.byteLength > 0) {
                        try {
                            const norm = normalizeNegativeDecimalSchema(
                                ensureAlignedBytes(split.firstMsg)
                            );
                            if (norm.negDecimalMultipliers) {
                                const patched = tableFromIPC(
                                    [norm.schemaBytes, ensureAlignedBytes(split.rest)],
                                    FLECHETTE_IPC_OPTIONS
                                );
                                if (patched && patched.numRows > 0) {
                                    tableNegDecimalMultipliers.set(
                                        patched,
                                        norm.negDecimalMultipliers
                                    );
                                    table = patched;
                                }
                            }
                        } catch {
                            // Fall through to globalSchemaBuffer fallback
                        }
                    }
                }
            }
            if ((!table || table.numRows === 0) && alignedGlobalSchema) {
                const norm = normalizeNegativeDecimalSchema(alignedGlobalSchema);
                table = tableFromIPC(
                    [norm.schemaBytes, rawData],
                    FLECHETTE_IPC_OPTIONS
                );
                if (table && norm.negDecimalMultipliers) {
                    tableNegDecimalMultipliers.set(table, norm.negDecimalMultipliers);
                }
            }
            return table;
        })
        .filter((t: any) => t !== null && t.numRows > 0);
}

/**
 * Decodes per-lane `.arrowtiles v0.2` payloads using each lane's schema, mandatory Zstd 4-byte
 * content checksum enforcement (`requireChecksum`), 8-byte alignment guard, and fused in-place
 * `(w = 2, 4, 8) x (shuffle, delta-shuffle)` unpacking.
 */
export function parseLaneTablesFromPayloads(
    buffers: (ArrayBuffer | Uint8Array | null)[],
    laneIndices: ReadonlyArray<number>,
    laneConfigs: ReadonlyArray<WorkerLaneConfig>,
    rawDecompressFn: (input: Uint8Array) => Uint8Array
): any[] {
    const out: any[] = [];
    let expectedRows = -1;
    for (let idx = 0; idx < laneIndices.length; idx++) {
        const laneIdx = laneIndices[idx];
        const cfg = laneConfigs[laneIdx];
        if (!cfg) {
            throw new Error(`Unknown v0.2 lane index ${laneIdx}`);
        }
        if (!cfg.isKnown) {
            throw new Error(
                `Lane '${cfg.name}' (#${laneIdx}) has unknown kind '${cfg.kind}' and cannot be decoded`
            );
        }
        const buffer = idx < buffers.length ? buffers[idx] : null;
        if (!buffer || buffer.byteLength === 0) {
            if (cfg.kind === 'columns') {
                throw new Error(
                    `ArrowTiles v0.2 lane '${cfg.name}' piece is missing or empty`
                );
            }
            continue;
        }
        let rawData: Uint8Array =
            buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
        if (cfg.requireChecksum || hasZstdMagic(rawData)) {
            rawData = safeZstdDecompress(rawData, rawDecompressFn, cfg.requireChecksum);
        }
        if (cfg.requireChecksum) {
            if (
                rawData.byteLength < 16 ||
                rawData[0] !== 0xff ||
                rawData[1] !== 0xff ||
                rawData[2] !== 0xff ||
                rawData[3] !== 0xff ||
                !hasTrailingIpcEos(rawData)
            ) {
                throw new Error(
                    `ArrowTiles v0.2 lane '${cfg.name}' piece has invalid Arrow IPC framing`
                );
            }
        }
        rawData = ensureAlignedBytes(rawData);
        const norm = normalizeNegativeDecimalSchema(ensureAlignedBytes(cfg.schemaBytes));
        const table = tableFromIPC([norm.schemaBytes, rawData], FLECHETTE_IPC_OPTIONS);
        if (!table || table.numRows <= 0) {
            if (cfg.kind === 'columns') {
                throw new Error(
                    `ArrowTiles v0.2 lane '${cfg.name}' piece decoded to 0 rows`
                );
            }
            continue;
        }
        if (cfg.kind === 'columns') {
            if (expectedRows < 0) {
                expectedRows = table.numRows;
            } else if (table.numRows !== expectedRows) {
                throw new Error(
                    `ArrowTiles v0.2 lane '${cfg.name}' row count (${table.numRows}) mismatches tile row count (${expectedRows})`
                );
            }
        }
        if (norm.negDecimalMultipliers) {
            tableNegDecimalMultipliers.set(table, norm.negDecimalMultipliers);
        }
        unpackTableInPlace(table, cfg.packing);
        out.push(table);
    }
    return out;
}
