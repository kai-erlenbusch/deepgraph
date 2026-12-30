import {
    decimal as flDecimal,
    field as flField,
    Table,
    tableFromIPC,
    tableToIPC,
    Type,
} from '@uwdata/flechette';

const tableNegDecimalMultipliers = new WeakMap<object, Record<string, number>>();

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

function hasTrailingIpcEos(bytes: Uint8Array): boolean {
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
const MAX_SAFE_BIGINT = 9007199254740991n;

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

export interface ValidatedV02LaneDescriptor {
    index: number;
    name: string;
    kind: V02LaneKind;
    isKnown: boolean;
    schemaBytes: Uint8Array;
    packing: LanePackingMode;
    fields: ParsedArrowSchemaField[];
}

export interface SkippedV02LaneSummary {
    index: number;
    name: string;
    kind: string;
}

export interface Mode2AreaGridMatch {
    cells: number;
    gridLane: number;
    sumLane: number;
    column: string;
}

export interface Mode0SplitAreaGridMatch {
    cells: number;
    gridLane: number;
    splitColumn: string;
    splitStep: number;
    fluxSumLane: number;
    pow10: number;
    colorSumLaneByColumn: Record<string, number>;
}

export interface ValidatedV02Catalog {
    lanes: ValidatedV02LaneDescriptor[];
    skippedLanes: SkippedV02LaneSummary[];
    columnToLane: Record<string, number>;
    columnFields: ParsedArrowSchemaField[];
    placeLaneIndex: number;
    rowIdLaneIndex: number;
    groupsColumnToLane: Record<string, number>;
    area: Record<string, any> | null;
    count1AreaMatch: { cells: number; gridLane: number } | null;
    mode2AreaMatches: Record<string, Mode2AreaGridMatch>;
    mode0SplitAreaMatches: Record<string, Mode0SplitAreaGridMatch>;
    mode0PlainAreaMatches: Record<string, Mode0SplitAreaGridMatch>;
}

export function matchCount1AreaGrid(
    areaMeta: Record<string, any> | null | undefined
): { cells: number; gridLane: number } | null {
    if (!areaMeta || typeof areaMeta !== 'object' || Array.isArray(areaMeta)) {
        return null;
    }
    const cells = areaMeta.cells;
    if (
        typeof cells !== 'number' ||
        !Number.isInteger(cells) ||
        cells < 2 ||
        cells > 256 ||
        (cells & (cells - 1)) !== 0
    ) {
        return null;
    }
    const grids = areaMeta.grids;
    if (!Array.isArray(grids)) return null;
    let splitFallback: { cells: number; gridLane: number } | null = null;
    for (const grid of grids) {
        if (!grid || typeof grid !== 'object' || Array.isArray(grid)) continue;
        const gridLane = grid.lane;
        if (typeof gridLane !== 'number' || !Number.isInteger(gridLane) || gridLane < 0) continue;
        if (grid.split === undefined || grid.split === null) {
            return { cells, gridLane };
        }
        if (!splitFallback) {
            splitFallback = { cells, gridLane };
        }
    }
    return splitFallback;
}

export function listMode2AreaMatches(
    areaMeta: Record<string, any> | null | undefined
): Record<string, Mode2AreaGridMatch> {
    const out: Record<string, Mode2AreaGridMatch> = {};
    if (!areaMeta || typeof areaMeta !== 'object' || Array.isArray(areaMeta)) {
        return out;
    }
    const cells = areaMeta.cells;
    if (
        typeof cells !== 'number' ||
        !Number.isInteger(cells) ||
        cells < 2 ||
        cells > 256 ||
        (cells & (cells - 1)) !== 0
    ) {
        return out;
    }
    const grids = areaMeta.grids;
    if (!Array.isArray(grids)) return out;

    for (const grid of grids) {
        if (!grid || typeof grid !== 'object' || Array.isArray(grid)) continue;
        // Mode 2 mean-field matches unsplit grids only (`!grid.split`)
        if (grid.split !== undefined && grid.split !== null) continue;
        const gridLane = grid.lane;
        if (typeof gridLane !== 'number' || !Number.isInteger(gridLane) || gridLane < 0) continue;
        const sums = grid.sums;
        if (!Array.isArray(sums)) continue;
        for (const s of sums) {
            if (!s || typeof s !== 'object' || Array.isArray(s)) continue;
            // Unweighted direct column sum (`sum.column === field && !sum.weight`)
            if (s.weight !== undefined && s.weight !== null) continue;
            const col = s.column;
            const sumLane = s.lane;
            if (
                typeof col !== 'string' ||
                col.length === 0 ||
                col === 'row_id' ||
                col === 'x_u16' ||
                col === 'y_u16' ||
                typeof sumLane !== 'number' ||
                !Number.isInteger(sumLane) ||
                sumLane < 0 ||
                Object.prototype.hasOwnProperty.call(out, col)
            ) {
                continue;
            }
            out[col] = { cells, gridLane, sumLane, column: col };
        }
    }
    return out;
}

export function matchMode2AreaGrid(
    areaMeta: Record<string, any> | null | undefined,
    colorField: string
): Mode2AreaGridMatch | null {
    if (!colorField) return null;
    const matches = listMode2AreaMatches(areaMeta);
    return Object.prototype.hasOwnProperty.call(matches, colorField) ? matches[colorField] : null;
}

/**
 * Declaratively matches `Mode 0` split-flux `"area"` grids (`SPEC.md §7.5.4`) keyed by `split.column`:
 * - requires `grid.split = { column, step > 0 }`
 * - requires a pure-weight sum `{ !column, weight: { column: split.column, pow10 } }`
 * - collects any color-weighted sums `{ column: colorCol, weight: { column: split.column, pow10 } }`
 */
export function listMode0SplitAreaMatches(
    areaMeta: Record<string, any> | null | undefined
): Record<string, Mode0SplitAreaGridMatch> {
    const out: Record<string, Mode0SplitAreaGridMatch> = {};
    if (!areaMeta || typeof areaMeta !== 'object' || Array.isArray(areaMeta)) {
        return out;
    }
    const cells = areaMeta.cells;
    if (
        typeof cells !== 'number' ||
        !Number.isInteger(cells) ||
        cells < 2 ||
        cells > 256 ||
        (cells & (cells - 1)) !== 0
    ) {
        return out;
    }
    const grids = areaMeta.grids;
    if (!Array.isArray(grids)) return out;

    for (const grid of grids) {
        if (!grid || typeof grid !== 'object' || Array.isArray(grid)) continue;
        const split = grid.split;
        if (!split || typeof split !== 'object' || Array.isArray(split)) continue;
        const splitColumn = split.column;
        const splitStep = split.step;
        if (
            typeof splitColumn !== 'string' ||
            splitColumn.length === 0 ||
            splitColumn === 'row_id' ||
            splitColumn === 'x_u16' ||
            splitColumn === 'y_u16' ||
            typeof splitStep !== 'number' ||
            !Number.isFinite(splitStep) ||
            splitStep <= 0 ||
            Object.prototype.hasOwnProperty.call(out, splitColumn)
        ) {
            continue;
        }
        const gridLane = grid.lane;
        if (typeof gridLane !== 'number' || !Number.isInteger(gridLane) || gridLane < 0) continue;
        const sums = grid.sums;
        if (!Array.isArray(sums)) continue;

        let fluxSumLane = -1;
        let pow10 = 0.0;
        for (const s of sums) {
            if (!s || typeof s !== 'object' || Array.isArray(s)) continue;
            if (s.column !== undefined && s.column !== null) continue;
            const w = s.weight;
            if (!w || typeof w !== 'object' || Array.isArray(w)) continue;
            if (w.column !== splitColumn) continue;
            const sLane = s.lane;
            const p10 = w.pow10 === undefined ? 0.0 : w.pow10;
            if (
                typeof sLane === 'number' &&
                Number.isInteger(sLane) &&
                sLane >= 0 &&
                typeof p10 === 'number' &&
                Number.isFinite(p10)
            ) {
                fluxSumLane = sLane;
                pow10 = p10;
                break;
            }
        }
        if (fluxSumLane < 0) continue;

        const colorSumLaneByColumn: Record<string, number> = {};
        for (const s of sums) {
            if (!s || typeof s !== 'object' || Array.isArray(s)) continue;
            const cCol = s.column;
            const w = s.weight;
            const sLane = s.lane;
            const p10 = w?.pow10 === undefined ? 0.0 : w.pow10;
            if (
                typeof cCol === 'string' &&
                cCol.length > 0 &&
                cCol !== 'row_id' &&
                cCol !== 'x_u16' &&
                cCol !== 'y_u16' &&
                w &&
                typeof w === 'object' &&
                w.column === splitColumn &&
                Math.abs(p10 - pow10) <= 1e-12 &&
                typeof sLane === 'number' &&
                Number.isInteger(sLane) &&
                sLane >= 0 &&
                !Object.prototype.hasOwnProperty.call(colorSumLaneByColumn, cCol)
            ) {
                colorSumLaneByColumn[cCol] = sLane;
            }
        }

        out[splitColumn] = {
            cells,
            gridLane,
            splitColumn,
            splitStep,
            fluxSumLane,
            pow10,
            colorSumLaneByColumn,
        };
    }
    return out;
}

export function matchMode0SplitAreaGrid(
    areaMeta: Record<string, any> | null | undefined,
    sizeField: string
): Mode0SplitAreaGridMatch | null {
    if (!sizeField) return null;
    const matches = listMode0SplitAreaMatches(areaMeta);
    return Object.prototype.hasOwnProperty.call(matches, sizeField) ? matches[sizeField] : null;
}

/**
 * Declaratively matches unsplit `Mode 0` plain-weight `"area"` grids (`SPEC.md §7.5.5–§7.5.6`, `pow10 === 0`)
 * keyed strictly by real payload column name:
 * - Pass 1: unsplit grids (`!grid.split`) with `{ !column, weight: { column: wc, pow10: undefined | 0 } }`
 *   plus any matching `{ column: colorCol, weight: { column: wc, pow10: undefined | 0 } }`.
 * - Pass 2: fallback to ordinary unweighted unsplit sums `{ column: wc, !weight }` (which store the exact
 *   same `\sum wc` values and `n` counts under `SPEC.md §7.5.5`) when no explicit weight entry exists.
 */
export function listMode0PlainAreaMatches(
    areaMeta: Record<string, any> | null | undefined
): Record<string, Mode0SplitAreaGridMatch> {
    const out: Record<string, Mode0SplitAreaGridMatch> = {};
    if (!areaMeta || typeof areaMeta !== 'object' || Array.isArray(areaMeta)) {
        return out;
    }
    const cells = areaMeta.cells;
    if (
        typeof cells !== 'number' ||
        !Number.isInteger(cells) ||
        cells < 2 ||
        cells > 256 ||
        (cells & (cells - 1)) !== 0
    ) {
        return out;
    }
    const grids = areaMeta.grids;
    if (!Array.isArray(grids)) return out;

    const isPayloadCol = (c: unknown): c is string =>
        typeof c === 'string' &&
        c.length > 0 &&
        c !== 'row_id' &&
        c !== 'x_u16' &&
        c !== 'y_u16';

    for (const grid of grids) {
        if (!grid || typeof grid !== 'object' || Array.isArray(grid)) continue;
        if (grid.split !== undefined && grid.split !== null) continue;
        const gridLane = grid.lane;
        if (typeof gridLane !== 'number' || !Number.isInteger(gridLane) || gridLane < 0) continue;
        const sums = grid.sums;
        if (!Array.isArray(sums)) continue;

        for (const s of sums) {
            if (!s || typeof s !== 'object' || Array.isArray(s)) continue;
            if (s.column !== undefined && s.column !== null) continue;
            const w = s.weight;
            if (!w || typeof w !== 'object' || Array.isArray(w)) continue;
            const wc = w.column;
            const sLane = s.lane;
            const p10 = w.pow10 === undefined ? 0.0 : w.pow10;
            if (
                !isPayloadCol(wc) ||
                Object.prototype.hasOwnProperty.call(out, wc) ||
                typeof sLane !== 'number' ||
                !Number.isInteger(sLane) ||
                sLane < 0 ||
                p10 !== 0
            ) {
                continue;
            }
            const colorSumLaneByColumn: Record<string, number> = {};
            for (const t of sums) {
                if (!t || typeof t !== 'object' || Array.isArray(t)) continue;
                const tc = t.column;
                const tw = t.weight;
                const tLane = t.lane;
                const tp10 = tw?.pow10 === undefined ? 0.0 : tw.pow10;
                if (
                    isPayloadCol(tc) &&
                    tw &&
                    typeof tw === 'object' &&
                    tw.column === wc &&
                    tp10 === 0 &&
                    typeof tLane === 'number' &&
                    Number.isInteger(tLane) &&
                    tLane >= 0 &&
                    !Object.prototype.hasOwnProperty.call(colorSumLaneByColumn, tc)
                ) {
                    colorSumLaneByColumn[tc] = tLane;
                }
            }
            out[wc] = {
                cells,
                gridLane,
                splitColumn: wc,
                splitStep: 0,
                fluxSumLane: sLane,
                pow10: 0,
                colorSumLaneByColumn,
            };
        }
    }

    for (const grid of grids) {
        if (!grid || typeof grid !== 'object' || Array.isArray(grid)) continue;
        if (grid.split !== undefined && grid.split !== null) continue;
        const gridLane = grid.lane;
        if (typeof gridLane !== 'number' || !Number.isInteger(gridLane) || gridLane < 0) continue;
        const sums = grid.sums;
        if (!Array.isArray(sums)) continue;
        for (const s of sums) {
            if (!s || typeof s !== 'object' || Array.isArray(s)) continue;
            if (s.weight !== undefined && s.weight !== null) continue;
            const col = s.column;
            const sLane = s.lane;
            if (
                !isPayloadCol(col) ||
                Object.prototype.hasOwnProperty.call(out, col) ||
                typeof sLane !== 'number' ||
                !Number.isInteger(sLane) ||
                sLane < 0
            ) {
                continue;
            }
            out[col] = {
                cells,
                gridLane,
                splitColumn: col,
                splitStep: 0,
                fluxSumLane: sLane,
                pow10: 0,
                colorSumLaneByColumn: {},
            };
        }
    }

    return out;
}

const MAX_V02_LANES = 2048;
const BASE64_STRICT_RE = /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/;

export function decodeSchemaBase64(
    b64: unknown,
    label: string,
    checkAlignedNoEos: boolean
): Uint8Array {
    if (typeof b64 !== 'string' || b64.length === 0) {
        throw new Error(`Missing or empty ${label}`);
    }
    const clean = b64.trim();
    if (clean.length === 0 || clean.length % 4 !== 0 || !BASE64_STRICT_RE.test(clean)) {
        throw new Error(`Invalid base64 in ${label}`);
    }
    const bin = atob(clean);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    if (checkAlignedNoEos && (bytes.byteLength < 8 || bytes.byteLength % 8 !== 0 || hasTrailingIpcEos(bytes))) {
        throw new Error(`${label} must be 8-byte aligned and have no EOS marker`);
    }
    return bytes;
}

function isPlainObj(v: unknown): v is Record<string, any> {
    return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function isSafeNonNegInt(v: unknown): v is number {
    return typeof v === 'number' && Number.isInteger(v) && v >= 0;
}

export function validateArchiveHeaderMetadata(rawMeta: Record<string, any>): {
    isLegacyV00: boolean;
    isV02: boolean;
    rawLaneSpecs: {
        index: number;
        name: string;
        kind: V02LaneKind;
        isKnown: boolean;
        packing: LanePackingMode;
        schemaBytes: Uint8Array;
    }[];
} {
    if (!rawMeta || (rawMeta.format === undefined && rawMeta.version === undefined)) {
        if (rawMeta && rawMeta.lanes !== undefined) {
            throw new Error('metadata.lanes is not allowed in legacy v0.0 archives');
        }
        return { isLegacyV00: true, isV02: false, rawLaneSpecs: [] };
    }
    if (rawMeta.format !== 'arrowtiles') {
        throw new Error(`Unsupported archive format '${rawMeta.format}' (expected 'arrowtiles')`);
    }
    const verStr = typeof rawMeta.version === 'string' ? rawMeta.version : '';
    const verMatch = /^(\d+)\.(\d+)$/.exec(verStr);
    if (!verMatch) {
        throw new Error(
            `Invalid ArrowTiles version '${rawMeta.version}' (expected '<major>.<minor>')`
        );
    }
    const major = Number(verMatch[1]);
    const minor = Number(verMatch[2]);
    if (major !== 0) {
        throw new Error(
            `Unsupported ArrowTiles major version '${verStr}' (viewer supports 0.x up to '0.2')`
        );
    }
    if (minor > 2) {
        throw new Error(
            `Unsupported ArrowTiles minor version '${verStr}' (viewer supports up to '0.2')`
        );
    }
    const isV02 = minor === 2;

    if (rawMeta.required_features !== undefined) {
        if (
            !Array.isArray(rawMeta.required_features) ||
            !rawMeta.required_features.every((f: unknown) => typeof f === 'string')
        ) {
            throw new Error('Invalid ArrowTiles required_features (expected array of strings)');
        }
    }

    if (!isV02) {
        if (rawMeta.tiling !== undefined && rawMeta.tiling !== 'quadtree-2d') {
            throw new Error(
                `Unsupported ArrowTiles tiling '${rawMeta.tiling}' (viewer supports 'quadtree-2d')`
            );
        }
        if (Array.isArray(rawMeta.required_features) && rawMeta.required_features.length > 0) {
            throw new Error(
                `Unsupported ArrowTiles required_features [${rawMeta.required_features.join(', ')}] (v0.1 archives support none)`
            );
        }
        if (rawMeta.lanes !== undefined) {
            throw new Error(`metadata.lanes is not allowed in ArrowTiles v${verStr}`);
        }
        return { isLegacyV00: false, isV02: false, rawLaneSpecs: [] };
    }

    const feats: string[] | undefined = rawMeta.required_features;
    if (!Array.isArray(feats) || !feats.includes('lanes')) {
        throw new Error("Invalid ArrowTiles v0.2 required_features (must include 'lanes')");
    }
    const unknownFeats = feats.filter((f) => f !== 'lanes');
    if (unknownFeats.length > 0) {
        throw new Error(
            `Unsupported ArrowTiles required_features [${unknownFeats.join(', ')}] (v0.2 viewer supports ['lanes'])`
        );
    }
    if (typeof rawMeta.tiling !== 'string' || rawMeta.tiling.length === 0) {
        throw new Error('Missing required metadata.tiling in ArrowTiles v0.2 archive');
    }
    if (rawMeta.tiling === 'rows') {
        throw new Error(
            "Unsupported ArrowTiles tiling 'rows' (map-less row-block tables are not supported)"
        );
    }
    if (rawMeta.tiling !== 'quadtree-2d') {
        throw new Error(
            `Unsupported ArrowTiles tiling '${rawMeta.tiling}' (viewer supports 'quadtree-2d')`
        );
    }
    if ('arrow_schema' in rawMeta && rawMeta.arrow_schema !== undefined) {
        throw new Error('metadata.arrow_schema must not be present in ArrowTiles v0.2');
    }

    const rawLanes = rawMeta.lanes;
    if (!Array.isArray(rawLanes) || rawLanes.length < 1 || rawLanes.length > MAX_V02_LANES) {
        throw new Error(`metadata.lanes must be a list of 1 to ${MAX_V02_LANES} lanes`);
    }
    const seenNames = new Set<string>();
    const rawLaneSpecs = rawLanes.map((raw, index) => {
        if (!isPlainObj(raw)) {
            throw new Error(`lanes[${index}] must be a JSON object`);
        }
        const { name, kind } = raw;
        if (typeof name !== 'string' || name.length === 0 || seenNames.has(name)) {
            throw new Error(`lanes[${index}].name must be a unique non-empty string`);
        }
        if (typeof kind !== 'string' || kind.length === 0) {
            throw new Error(`lanes[${index}].kind must be a non-empty string`);
        }
        seenNames.add(name);
        if (!isKnownV02LaneKind(kind)) {
            return {
                index,
                name,
                kind,
                isKnown: false,
                packing: 'none' as LanePackingMode,
                schemaBytes: new Uint8Array(0),
            };
        }
        const { schema, packing } = raw;
        if (
            packing !== undefined &&
            packing !== null &&
            packing !== 'shuffle' &&
            packing !== 'delta-shuffle'
        ) {
            throw new Error(`lanes[${index}].packing '${String(packing)}' is unknown`);
        }
        const schemaBytes = decodeSchemaBase64(schema, `lanes[${index}].schema`, true);
        return {
            index,
            name,
            kind,
            isKnown: true,
            packing: (packing ?? 'none') as LanePackingMode,
            schemaBytes,
        };
    });

    return { isLegacyV00: false, isV02: true, rawLaneSpecs };
}

export function validateV02LaneCatalog(
    rawMeta: Record<string, any>,
    rawLaneSpecs: {
        index: number;
        name: string;
        kind: V02LaneKind;
        isKnown?: boolean;
        packing: LanePackingMode;
        schemaBytes: Uint8Array;
    }[],
    parsedLaneFields: ParsedArrowSchemaField[][],
    parsedStatsRaw: Record<string, any> | undefined
): ValidatedV02Catalog {
    const lanes: ValidatedV02LaneDescriptor[] = rawLaneSpecs.map((spec, idx) => ({
        ...spec,
        isKnown: spec.isKnown ?? isKnownV02LaneKind(spec.kind),
        fields: parsedLaneFields[idx] ?? [],
    }));
    const columnToLane: Record<string, number> = {};
    const columnFieldByName = new Map<string, ParsedArrowSchemaField>();
    const columnFields: ParsedArrowSchemaField[] = [];
    let colLaneCount = 0;

    for (const lane of lanes) {
        if (lane.kind !== 'columns') continue;
        colLaneCount++;
        for (const f of lane.fields) {
            if (Object.prototype.hasOwnProperty.call(columnToLane, f.name)) {
                throw new Error(`Column '${f.name}' appears in more than one lane`);
            }
            if (f.type === 'dictionary') {
                throw new Error(`Column '${f.name}' uses forbidden DictionaryType`);
            }
            if (f.name === 'z' || f.name === 'final_tile_id' || f.name.startsWith('__at_')) {
                throw new Error(`Forbidden reserved column '${f.name}' in v0.2 lane`);
            }
            columnToLane[f.name] = lane.index;
            columnFieldByName.set(f.name, f);
            columnFields.push(f);
        }
    }
    if (colLaneCount === 0) {
        throw new Error('ArrowTiles v0.2 archive has no column lane');
    }

    const reqTypes: [string, string][] = [
        ['row_id', 'uint64'],
        ['x_u16', 'uint16'],
        ['y_u16', 'uint16'],
    ];
    for (const [reqCol, wantType] of reqTypes) {
        const f = columnFieldByName.get(reqCol);
        if (!f || f.type !== wantType || f.nullable) {
            throw new Error(`Required column '${reqCol}' must be non-nullable ${wantType}`);
        }
    }
    const placeLaneIndex = columnToLane['x_u16'];
    if (placeLaneIndex !== columnToLane['y_u16']) {
        throw new Error("Columns 'x_u16' and 'y_u16' must be in the same lane");
    }
    const rowIdLaneIndex = columnToLane['row_id'];

    if (rawMeta.dropped_columns !== undefined) {
        if (
            !Array.isArray(rawMeta.dropped_columns) ||
            !rawMeta.dropped_columns.every((c: unknown) => typeof c === 'string')
        ) {
            throw new Error('metadata.dropped_columns must be a list of strings');
        }
        for (const c of rawMeta.dropped_columns) {
            if (Object.prototype.hasOwnProperty.call(columnToLane, c)) {
                throw new Error(`Dropped column '${c}' is still stored in a lane`);
            }
        }
    }

    const stats = isPlainObj(parsedStatsRaw) ? parsedStatsRaw : {};
    for (const [colName, stat] of Object.entries(stats)) {
        if (!isPlainObj(stat) || stat.type !== 'categorical' || !Array.isArray(stat.categories)) {
            continue;
        }
        const f = columnFieldByName.get(colName);
        if (!f) {
            throw new Error(`Categorical stats column '${colName}' is in no lane`);
        }
        const wantCatType = stat.categories.length <= 256 ? 'uint8' : 'uint16';
        if (f.type !== wantCatType) {
            throw new Error(`Categorical column '${colName}' must have type ${wantCatType}`);
        }
        if (stat.counts !== undefined && stat.counts !== null) {
            if (
                !Array.isArray(stat.counts) ||
                stat.counts.length !== stat.categories.length ||
                !stat.counts.every(isSafeNonNegInt)
            ) {
                throw new Error(`stats['${colName}'].counts must have one whole number per category`);
            }
            if (isSafeNonNegInt(stat.null_count) && isSafeNonNegInt(rawMeta.total_rows)) {
                const sum = stat.counts.reduce((a: number, b: number) => a + b, 0);
                if (sum + stat.null_count !== rawMeta.total_rows) {
                    throw new Error(
                        `stats['${colName}'].counts and null_count do not sum to total_rows`
                    );
                }
            }
        }
    }

    const isStoredNumericCol = (name: unknown): name is string => {
        if (
            typeof name !== 'string' ||
            name === 'row_id' ||
            name === 'x_u16' ||
            name === 'y_u16'
        ) {
            return false;
        }
        const f = columnFieldByName.get(name);
        if (!f || !/^(u?int(8|16|32|64)|float(16|32|64))$/i.test(f.type)) return false;
        const st = stats[name];
        return !(isPlainObj(st) && st.type === 'categorical');
    };

    const usedSummaryLanes: number[] = [];
    const requireLaneOfKind = (ref: unknown, kind: 'area' | 'groups', label: string) => {
        if (!isSafeNonNegInt(ref) || ref >= lanes.length || lanes[ref].kind !== kind) {
            throw new Error(`${label}: ${String(ref)} is not a lane of kind '${kind}'`);
        }
        usedSummaryLanes.push(ref);
        return lanes[ref];
    };

    const groupsColumnToLane: Record<string, number> = {};
    if (rawMeta.groups !== undefined && rawMeta.groups !== null) {
        if (!isPlainObj(rawMeta.groups)) {
            throw new Error("metadata.groups must map column names to {'lane': <int>}");
        }
        for (const [colName, item] of Object.entries(rawMeta.groups)) {
            if (!isPlainObj(item)) {
                throw new Error(`groups['${colName}'] must be a JSON object`);
            }
            const colField = columnFieldByName.get(colName);
            const st = stats[colName];
            if (!colField || !isPlainObj(st) || st.type !== 'categorical') {
                throw new Error(`groups['${colName}'] is not a stored categorical column`);
            }
            const gLane = requireLaneOfKind(item.lane, 'groups', `groups['${colName}']`);
            const gf = gLane.fields;
            if (
                gf.length !== 3 ||
                gf[0].name !== 'tile' ||
                gf[0].type !== 'uint64' ||
                gf[0].nullable ||
                gf[1].name !== 'code' ||
                gf[1].type !== colField.type ||
                gf[2].name !== 'n' ||
                gf[2].type !== 'uint32' ||
                gf[2].nullable
            ) {
                throw new Error(`groups['${colName}'] lane '${gLane.name}' has invalid schema`);
            }
            groupsColumnToLane[colName] = gLane.index;
        }
    }

    let validatedArea: Record<string, any> | null = null;
    if (rawMeta.area !== undefined && rawMeta.area !== null) {
        if (!isPlainObj(rawMeta.area)) {
            throw new Error('metadata.area must be a JSON object');
        }
        const { cells, grids } = rawMeta.area;
        if (!isSafeNonNegInt(cells) || cells < 2 || cells > 256 || (cells & (cells - 1)) !== 0) {
            throw new Error('area.cells must be a power of 2 from 2 to 256');
        }
        if (!Array.isArray(grids) || grids.length === 0 || !grids.every(isPlainObj)) {
            throw new Error('area.grids must be a non-empty list of JSON objects');
        }
        grids.forEach((grid, gi) => {
            const label = `area.grids[${gi}]`;
            const hasSplit = grid.split !== undefined && grid.split !== null;
            if (hasSplit) {
                if (
                    !isPlainObj(grid.split) ||
                    !isStoredNumericCol(grid.split.column) ||
                    typeof grid.split.step !== 'number' ||
                    !Number.isFinite(grid.split.step) ||
                    grid.split.step <= 0
                ) {
                    throw new Error(`${label}.split requires a numeric column and step > 0`);
                }
                const splitStat = stats[grid.split.column];
                if (isPlainObj(splitStat)) {
                    for (const boundKey of ['min', 'max'] as const) {
                        const bv = splitStat[boundKey];
                        if (typeof bv === 'number' && Number.isFinite(bv)) {
                            const rBin = Math.floor(bv / grid.split.step);
                            if (!Number.isFinite(rBin) || rBin < -32768 || rBin > 32767) {
                                throw new Error(
                                    `${label}.split step ${grid.split.step} overflows Int16 range`
                                );
                            }
                        }
                    }
                }
            }
            const gridLane = requireLaneOfKind(grid.lane, 'area', label);
            const gf = gridLane.fields;
            const wantLen = hasSplit ? 3 : 2;
            const cellIdx = hasSplit ? 1 : 0;
            if (
                gf.length !== wantLen ||
                (hasSplit && (gf[0].name !== 'range' || gf[0].type !== 'int16')) ||
                gf[cellIdx].name !== 'cell' ||
                gf[cellIdx].type !== 'uint16' ||
                gf[cellIdx].nullable ||
                gf[cellIdx + 1].name !== 'n' ||
                gf[cellIdx + 1].type !== 'uint32' ||
                gf[cellIdx + 1].nullable
            ) {
                throw new Error(`${label} lane '${gridLane.name}' has invalid schema`);
            }

            const sums = grid.sums ?? [];
            if (!Array.isArray(sums) || !sums.every(isPlainObj)) {
                throw new Error(`${label}.sums must be a list of JSON objects`);
            }
            const sumNames = new Set<string>();
            for (const item of sums) {
                if (typeof item.name !== 'string' || item.name.length === 0 || sumNames.has(item.name)) {
                    throw new Error(`${label}.sums require unique non-empty names`);
                }
                sumNames.add(item.name);
                const hasCol = item.column !== undefined && item.column !== null;
                const hasWeight = item.weight !== undefined && item.weight !== null;
                if (!hasCol && !hasWeight) {
                    throw new Error(`${label} sum '${item.name}' needs a column, weight, or both`);
                }
                if (hasCol && !isStoredNumericCol(item.column)) {
                    throw new Error(`${label} sum '${item.name}' column is not numeric`);
                }
                if (hasWeight) {
                    if (
                        !isPlainObj(item.weight) ||
                        !isStoredNumericCol(item.weight.column) ||
                        Object.keys(item.weight).some((k) => k !== 'column' && k !== 'pow10') ||
                        (item.weight.pow10 !== undefined &&
                            (typeof item.weight.pow10 !== 'number' ||
                                !Number.isFinite(item.weight.pow10)))
                    ) {
                        throw new Error(`${label} sum '${item.name}' has invalid weight`);
                    }
                }
                const sLane = requireLaneOfKind(item.lane, 'area', `${label} sum '${item.name}'`);
                const sf = sLane.fields;
                if (
                    sf.length < 1 ||
                    sf.length > 3 ||
                    sf[0].name !== 'sum' ||
                    (sf[0].type !== 'float32' && sf[0].type !== 'float64') ||
                    sf[0].nullable
                ) {
                    throw new Error(`${label} sum '${item.name}' lane has invalid sum column`);
                }
                const floatType = sf[0].type;
                let cursor = 1;
                if (cursor < sf.length && sf[cursor].name === 'n') {
                    if (sf[cursor].type !== 'uint32' || sf[cursor].nullable) {
                        throw new Error(`${label} sum '${item.name}' lane has invalid n column`);
                    }
                    cursor++;
                }
                if (cursor < sf.length && sf[cursor].name === 'weight') {
                    if (sf[cursor].type !== floatType || sf[cursor].nullable) {
                        throw new Error(
                            `${label} sum '${item.name}' lane has invalid weight column`
                        );
                    }
                    cursor++;
                }
                if (cursor !== sf.length) {
                    throw new Error(`${label} sum '${item.name}' lane has unexpected columns`);
                }
            }
        });
        validatedArea = rawMeta.area;
    }

    if (new Set(usedSummaryLanes).size !== usedSummaryLanes.length) {
        throw new Error('Two entries of metadata.area or metadata.groups reuse the same lane');
    }
    const skippedLanes: SkippedV02LaneSummary[] = [];
    for (const lane of lanes) {
        if (!lane.isKnown) {
            skippedLanes.push({ index: lane.index, name: lane.name, kind: lane.kind });
            continue;
        }
        if (
            (lane.kind === 'area' || lane.kind === 'groups') &&
            !usedSummaryLanes.includes(lane.index)
        ) {
            throw new Error(
                `Summary lane '${lane.name}' is not referenced by metadata.area or metadata.groups`
            );
        }
    }

    return {
        lanes,
        skippedLanes,
        columnToLane,
        columnFields,
        placeLaneIndex,
        rowIdLaneIndex,
        groupsColumnToLane,
        area: validatedArea,
        count1AreaMatch: matchCount1AreaGrid(validatedArea),
        mode2AreaMatches: listMode2AreaMatches(validatedArea),
        mode0SplitAreaMatches: listMode0SplitAreaMatches(validatedArea),
        mode0PlainAreaMatches: listMode0PlainAreaMatches(validatedArea),
    };
}

export interface ArchiveInspectOptions {
    headerMaxZoom?: number;
    presetName?: string;
    fallbackStats?: Record<string, { min: number; max: number }>;
    fallbackRootBounds?: { minX: number; maxX: number; minY: number; maxY: number };
    discretePatternSource?: string;
    discretePatternFlags?: string;
    presetKeepColumns?: string[];
    explicitKeepColumns?: string[];
}

export interface SynthesizedSessionMetadata {
    archiveMaxZoom: number;
    rootBounds: { minX: number; maxX: number; minY: number; maxY: number };
    dataBounds?: { min_x: number; max_x: number; min_y: number; max_y: number };
    schemaFields: string[];
    stats: Record<string, any>;
    categories: Record<string, string[]>;
    splitAreaColumns?: string[];
    colOrigins: Record<string, number>;
    keepColumns: string[];
    embeddedView: {
        mode?: string;
        colorField?: string;
        colorMin?: number;
        colorMax?: number;
        sizeField?: string;
        sizeMin?: number;
        sizeMax?: number;
        colorScale?: any;
        preserveAspect: boolean;
        xField?: string;
        yField?: string;
    };
    pyramidSummary: string;
    format: string;
    version: string;
    tiling: string;
    totalRows?: number;
    droppedRows?: number;
    droppedColumns?: string[];
    presetName?: string;
}

export interface InspectedArchiveMetadata {
    isLegacyV00: boolean;
    isV02: boolean;
    schemaBuffer: ArrayBuffer | null;
    parsedSchema: ParsedArrowSchemaField[];
    v02Catalog: ValidatedV02Catalog | null;
    sessionData: SynthesizedSessionMetadata;
}

const DEFAULT_DISCRETE_CLUSTER_RE = /^(clusters?(_|$)|cat_|label|class)/i;

function formatPyramidSummaryInCodec(
    metadata: Record<string, any> | null | undefined,
    isLegacyV00: boolean
): string {
    let priorityText = isLegacyV00 ? 'Priority: legacy v0.0' : 'Priority: unknown';
    const prio = metadata?.priority;
    if (prio && typeof prio === 'object') {
        if (prio.kind === 'random') {
            priorityText = `Priority: random (seed=${prio.seed ?? 42})`;
        } else if (prio.kind === 'column') {
            priorityText = `Priority: ${String(prio.column ?? '?')} ${String(prio.order ?? 'asc').toUpperCase()}`;
        } else if (prio.kind) {
            priorityText = `Priority: ${String(prio.kind)}`;
        }
    }
    let samplingText = isLegacyV00 ? 'Sampling: legacy v0.0' : 'Sampling: unknown';
    if (typeof metadata?.sampling === 'string' && metadata.sampling.length > 0) {
        if (
            metadata.sampling === 'even_coverage' &&
            Number.isFinite(Number(metadata.grid_size))
        ) {
            samplingText = `Sampling: even_coverage (${Number(metadata.grid_size)}x${Number(metadata.grid_size)})`;
        } else {
            samplingText = `Sampling: ${metadata.sampling}`;
        }
    }
    return `${priorityText} | ${samplingText}`;
}

function synthesizeSessionMetadata(
    rawMeta: Record<string, any>,
    parsedStatsRaw: Record<string, any> | undefined,
    isLegacyV00: boolean,
    parsedSchema: ParsedArrowSchemaField[],
    opts?: ArchiveInspectOptions
): SynthesizedSessionMetadata {
    const archiveMaxZoom = isLegacyV00
        ? opts?.headerMaxZoom !== undefined && opts.headerMaxZoom <= 20
            ? opts.headerMaxZoom
            : 14
        : Math.max(0, Math.min(20, opts?.headerMaxZoom ?? 14));

    const viewObj =
        rawMeta && typeof rawMeta.view === 'object' && rawMeta.view !== null
            ? rawMeta.view
            : rawMeta;

    const mergedStats: Record<string, any> = {};
    if (opts?.fallbackStats) {
        for (const [k, v] of Object.entries(opts.fallbackStats)) {
            mergedStats[k] = { type: 'numeric', min: v.min, max: v.max };
        }
    }
    const categories: Record<string, string[]> = {};
    if (parsedStatsRaw && typeof parsedStatsRaw === 'object') {
        for (const [colName, colStat] of Object.entries<any>(parsedStatsRaw)) {
            if (!colStat || typeof colStat !== 'object') continue;
            if (colStat.type === 'categorical' && Array.isArray(colStat.categories)) {
                const labels = colStat.categories.map((c: any) => String(c));
                categories[colName] = labels;
                const validCounts =
                    Array.isArray(colStat.counts) &&
                    colStat.counts.length === labels.length &&
                    colStat.counts.every(
                        (c: unknown) => typeof c === 'number' && Number.isInteger(c) && c >= 0
                    )
                        ? colStat.counts.map((c: number) => Number(c))
                        : undefined;
                mergedStats[colName] = {
                    type: 'categorical',
                    categories: labels,
                    ...(validCounts ? { counts: validCounts } : {}),
                    null_count:
                        typeof colStat.null_count === 'number' ? colStat.null_count : undefined,
                };
            } else if (Number.isFinite(colStat.min) && Number.isFinite(colStat.max)) {
                mergedStats[colName] = {
                    type: 'numeric',
                    min: Number(colStat.min),
                    max: Number(colStat.max),
                    null_count:
                        typeof colStat.null_count === 'number' ? colStat.null_count : undefined,
                };
            }
        }
    }

    const parseOptNum = (val: unknown): number | undefined => {
        if (val === undefined || val === null || val === '') return undefined;
        const n = Number(val);
        return Number.isFinite(n) ? n : undefined;
    };

    const embeddedView = {
        mode: viewObj?.mode ?? rawMeta.mode,
        colorField: viewObj?.colorField ?? rawMeta.colorField,
        colorMin: parseOptNum(viewObj?.colorMin ?? rawMeta.colorMin),
        colorMax: parseOptNum(viewObj?.colorMax ?? rawMeta.colorMax),
        sizeField: viewObj?.sizeField ?? rawMeta.sizeField,
        sizeMin: parseOptNum(viewObj?.sizeMin ?? rawMeta.sizeMin),
        sizeMax: parseOptNum(viewObj?.sizeMax ?? rawMeta.sizeMax),
        colorScale: viewObj?.colorScale ?? rawMeta.colorScale,
        preserveAspect: viewObj?.preserveAspect ?? true,
        xField: viewObj?.xField ?? rawMeta.xField,
        yField: viewObj?.yField ?? rawMeta.yField,
    };

    const initialBounds = { minX: -1.0, maxX: 1.0, minY: -1.0, maxY: 1.0 };
    let rootBounds = opts?.fallbackRootBounds ?? initialBounds;
    let dataBounds: { min_x: number; max_x: number; min_y: number; max_y: number } | undefined;
    const rawBounds = rawMeta.bounds;
    if (
        rawBounds &&
        typeof rawBounds === 'object' &&
        Number.isFinite(rawBounds.min_x) &&
        Number.isFinite(rawBounds.max_x) &&
        Number.isFinite(rawBounds.min_y) &&
        Number.isFinite(rawBounds.max_y)
    ) {
        dataBounds = {
            min_x: Number(rawBounds.min_x),
            max_x: Number(rawBounds.max_x),
            min_y: Number(rawBounds.min_y),
            max_y: Number(rawBounds.max_y),
        };
        if (embeddedView.preserveAspect !== false) {
            const spanX = Math.max(1e-9, dataBounds.max_x - dataBounds.min_x);
            const spanY = Math.max(1e-9, dataBounds.max_y - dataBounds.min_y);
            const dataAspect = spanX / spanY;
            if (dataAspect > 2.0) {
                const halfW = 2.0;
                const halfH = Math.max(0.1, 2.0 / dataAspect);
                rootBounds = { minX: -halfW, maxX: halfW, minY: -halfH, maxY: halfH };
            } else {
                const halfH = 1.0;
                const halfW = Math.max(0.1, dataAspect);
                rootBounds = { minX: -halfW, maxX: halfW, minY: -halfH, maxY: halfH };
            }
        }
    }

    const intFieldNames = new Set<string>();
    for (const f of parsedSchema) {
        if (/^(u?int(8|16|32|64))$/i.test(f.type)) intFieldNames.add(f.name);
    }
    const schemaFields = parsedSchema
        .filter(
            (f) =>
                f.name !== 'x_u16' &&
                f.name !== 'y_u16' &&
                f.name !== 'z' &&
                f.name !== 'row_id' &&
                !/^(utf8|largeutf8|utf8view|binary|largebinary|binaryview|fixedsizebinary)$/i.test(
                    f.type
                )
        )
        .map((f) => f.name);

    const discreteRe = opts?.discretePatternSource
        ? new RegExp(opts.discretePatternSource, opts.discretePatternFlags ?? '')
        : DEFAULT_DISCRETE_CLUSTER_RE;
    for (const colName of schemaFields) {
        if (categories[colName] || !intFieldNames.has(colName) || !discreteRe.test(colName)) {
            continue;
        }
        const st = mergedStats[colName];
        if (
            st &&
            st.type !== 'categorical' &&
            Number.isFinite(st.min) &&
            Number.isFinite(st.max) &&
            st.min >= 0 &&
            st.max >= st.min &&
            st.max < 256 &&
            Number.isInteger(st.min) &&
            Number.isInteger(st.max)
        ) {
            const labels: string[] = [];
            for (let k = 0; k <= st.max; k++) labels.push(String(k));
            categories[colName] = labels;
        }
    }

    const excludedRtoCols = new Set<string>(['x_u16', 'y_u16', 'z', 'row_id']);
    const colOrigins: Record<string, number> = {};
    for (const f of parsedSchema) {
        if (excludedRtoCols.has(f.name) || categories[f.name]) continue;
        const st = mergedStats[f.name];
        if (
            !st ||
            st.type === 'categorical' ||
            !Number.isFinite(st.min) ||
            !Number.isFinite(st.max)
        ) {
            continue;
        }
        const isTemporal = /^(date(32|64)?|timestamp)$/i.test(f.type);
        const maxAbs = Math.max(Math.abs(st.min), Math.abs(st.max));
        const isNarrowHighOffset =
            maxAbs > 1e5 && st.max >= st.min && st.max - st.min < maxAbs * 1e-3;
        if ((isTemporal || isNarrowHighOffset) && st.min !== 0) {
            colOrigins[f.name] = st.min;
        }
    }

    const validSchemaSet = new Set(schemaFields);
    const resolvedKeepSet = new Set<string>();
    for (const list of [opts?.presetKeepColumns, opts?.explicitKeepColumns]) {
        if (!Array.isArray(list)) continue;
        for (const col of list) {
            if (typeof col === 'string' && validSchemaSet.has(col)) resolvedKeepSet.add(col);
        }
    }

    return {
        archiveMaxZoom,
        rootBounds,
        dataBounds,
        schemaFields,
        stats: mergedStats,
        categories,
        splitAreaColumns: Object.keys(listMode0SplitAreaMatches(rawMeta?.area)),
        colOrigins,
        keepColumns: Array.from(resolvedKeepSet),
        embeddedView,
        pyramidSummary: formatPyramidSummaryInCodec(rawMeta, isLegacyV00),
        format: String(rawMeta.format ?? 'arrowtiles'),
        version: isLegacyV00 ? '0.0' : String(rawMeta.version ?? '0.1'),
        tiling: String(rawMeta.tiling ?? 'quadtree-2d'),
        totalRows: typeof rawMeta.total_rows === 'number' ? rawMeta.total_rows : undefined,
        droppedRows: typeof rawMeta.dropped_rows === 'number' ? rawMeta.dropped_rows : undefined,
        droppedColumns: Array.isArray(rawMeta.dropped_columns)
            ? rawMeta.dropped_columns
            : undefined,
        presetName: opts?.presetName,
    };
}

export function inspectArchiveMetadata(
    rawMeta: Record<string, any>,
    parsedStatsRaw?: Record<string, any>,
    opts?: ArchiveInspectOptions
): InspectedArchiveMetadata {
    const statsObj =
        parsedStatsRaw ??
        (typeof rawMeta?.stats === 'string' ? JSON.parse(rawMeta.stats) : rawMeta?.stats);
    const { isLegacyV00, isV02, rawLaneSpecs } = validateArchiveHeaderMetadata(rawMeta);
    if (isV02) {
        const parsedLaneFields = rawLaneSpecs.map((l) =>
            l.isKnown ? parseArrowSchemaFields(l.schemaBytes) : []
        );
        const v02Catalog = validateV02LaneCatalog(
            rawMeta,
            rawLaneSpecs,
            parsedLaneFields,
            statsObj
        );
        return {
            isLegacyV00: false,
            isV02: true,
            schemaBuffer: null,
            parsedSchema: v02Catalog.columnFields,
            v02Catalog,
            sessionData: synthesizeSessionMetadata(
                rawMeta,
                statsObj,
                false,
                v02Catalog.columnFields,
                opts
            ),
        };
    }

    let schemaBytes: Uint8Array | null = null;
    if (typeof rawMeta?.arrow_schema === 'string' && rawMeta.arrow_schema.length > 0) {
        if (isLegacyV00) {
            const bin = atob(rawMeta.arrow_schema);
            schemaBytes = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) schemaBytes[i] = bin.charCodeAt(i);
        } else {
            schemaBytes = decodeSchemaBase64(rawMeta.arrow_schema, 'metadata.arrow_schema', false);
        }
    } else if (!isLegacyV00) {
        throw new Error('Missing or empty metadata.arrow_schema in ArrowTiles v0.1 archive');
    }

    let parsedSchema: ParsedArrowSchemaField[] = [];
    if (schemaBytes) {
        try {
            parsedSchema = parseArrowSchemaFields(schemaBytes);
        } catch (err) {
            if (!isLegacyV00) {
                throw new Error(
                    `Failed to parse metadata.arrow_schema in ArrowTiles v0.1 archive: ${
                        err instanceof Error ? err.message : String(err)
                    }`
                );
            }
        }
    }
    return {
        isLegacyV00,
        isV02: false,
        schemaBuffer: schemaBytes ? (schemaBytes.slice().buffer as ArrayBuffer) : null,
        parsedSchema,
        v02Catalog: null,
        sessionData: synthesizeSessionMetadata(rawMeta, statsObj, isLegacyV00, parsedSchema, opts),
    };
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

export interface DecodedRowPayload {
    rowId: number;
    rowIdBigIntStr?: string;
    xU16: number;
    yU16: number;
    attributes: Record<string, unknown>;
}

export function decodeRowFromTables(
    tables: any[],
    rowIndex: number,
    categories?: Record<string, string[]>,
    fallbackXY?: { xU16: number; yU16: number }
): DecodedRowPayload | null {
    if (tables.length === 0 || rowIndex < 0 || rowIndex >= tables[0].numRows) {
        return null;
    }

    let rowId = rowIndex;
    let rowIdBigIntStr: string | undefined = undefined;
    let xU16 = fallbackXY?.xU16 ?? 0;
    let yU16 = fallbackXY?.yU16 ?? 0;
    const attributes: Record<string, unknown> = {};

    for (const table of tables) {
        for (const field of table.schema.fields) {
            const name: string = field.name;
            const child = table.getChild(name);
            if (!child) continue;

            if (name === 'row_id') {
                const rawId = child.at(rowIndex);
                if (typeof rawId === 'bigint') {
                    rowId = Number(rawId);
                    if (rawId > MAX_SAFE_BIGINT || rawId < -MAX_SAFE_BIGINT) {
                        rowIdBigIntStr = rawId.toString();
                    }
                } else if (typeof rawId === 'number') {
                    rowId = rawId;
                }
                continue;
            }
            if (name === 'x_u16') {
                xU16 = Number(child.at(rowIndex) ?? 0);
                continue;
            }
            if (name === 'y_u16') {
                yU16 = Number(child.at(rowIndex) ?? 0);
                continue;
            }
            if (name === 'z') {
                continue;
            }

            const rawVal = child.at(rowIndex);
            if (rawVal === null || rawVal === undefined) {
                attributes[name] = null;
                continue;
            }
            const decMult: number | undefined = tableNegDecimalMultipliers.get(table)?.[name];
            const val =
                decMult !== undefined && typeof rawVal === 'number' ? rawVal * decMult : rawVal;

            const catList: string[] | undefined = categories?.[name];
            if (catList && (typeof val === 'number' || typeof val === 'bigint')) {
                const code = Number(val);
                attributes[name] =
                    code >= 0 && code < catList.length ? String(catList[code]) : code;
            } else if (typeof val === 'bigint') {
                attributes[name] =
                    val <= MAX_SAFE_BIGINT && val >= -MAX_SAFE_BIGINT
                        ? Number(val)
                        : val.toString();
            } else {
                attributes[name] = val;
            }
        }
    }

    return {
        rowId,
        rowIdBigIntStr,
        xU16,
        yU16,
        attributes,
    };
}

function buildChunkDictRemap(
    chunkDict: any,
    globalLabels: ReadonlyArray<string> | undefined
): Int16Array | null {
    if (!chunkDict || !globalLabels || globalLabels.length === 0) return null;
    const localArr: any[] = chunkDict.toArray();
    const n = localArr.length;
    if (n === 0) return null;
    if (n <= globalLabels.length) {
        let isIdentity = true;
        for (let d = 0; d < n; d++) {
            if (String(localArr[d]) !== globalLabels[d]) {
                isIdentity = false;
                break;
            }
        }
        if (isIdentity) return null;
    }
    const indexByLabel = new Map<string, number>();
    for (let g = 0; g < globalLabels.length; g++) {
        indexByLabel.set(globalLabels[g], g);
    }
    const remap = new Int16Array(n);
    for (let d = 0; d < n; d++) {
        const hit = indexByLabel.get(String(localArr[d]));
        remap[d] = hit !== undefined ? hit : -1;
    }
    return remap;
}

export interface ExtractedAreaColumnBuffer {
    buffer: ArrayBuffer;
    isFloat64: boolean;
}

export function extractTileColumnsFromTables(
    tables: any[],
    requestedColumns: string[] | undefined,
    pooledColumns?: Record<string, ArrayBuffer>,
    colOrigins?: Record<string, number>,
    globalCategories?: Record<string, string[]>,
    requireXY = true,
    areaRetention?: {
        retainXY?: boolean;
        areaColumns?: ReadonlySet<string>;
    }
): {
    columns: Record<string, ArrayBuffer>;
    transferables: ArrayBuffer[];
    numRows: number;
    dictionaries?: Record<string, string[]>;
    areaXyBuffer?: ArrayBuffer;
    areaColBuffers?: Record<string, ExtractedAreaColumnBuffer>;
} {
    if (tables.length === 0) {
        throw new Error('No tables found');
    }

    const numRows: number = tables[0].numRows;
    const getRawColEntry = (name: string): { child: any; decMult: number } | null => {
        for (const table of tables) {
            const child = table.getChild(name);
            if (child) {
                const decMult = tableNegDecimalMultipliers.get(table)?.[name] ?? 1;
                return { child, decMult };
            }
        }
        return null;
    };
    const getRawCol = (name: string) => getRawColEntry(name)?.child ?? null;

    const extractU16Coord = (name: string): Uint16Array | null => {
        const child = getRawCol(name);
        if (!child || !child.data || child.data.length === 0) return null;
        if (child.data.length === 1 && child.data[0].values instanceof Uint16Array) {
            return child.data[0].values.subarray(0, Math.min(numRows, child.data[0].length));
        }
        const out = new Uint16Array(numRows);
        let dst = 0;
        for (const chunk of child.data) {
            const len = Math.min(chunk.length, numRows - dst);
            if (len <= 0) break;
            if (chunk.values instanceof Uint16Array) {
                out.set(chunk.values.subarray(0, len), dst);
            } else {
                for (let i = 0; i < len; i++) {
                    out[dst + i] = Number(chunk.at(i) ?? 0);
                }
            }
            dst += len;
        }
        return out;
    };

    const xU16 = requireXY ? extractU16Coord('x_u16') : null;
    const yU16 = requireXY ? extractU16Coord('y_u16') : null;
    if (requireXY && (!xU16 || !yU16 || xU16.length < numRows || yU16.length < numRows)) {
        throw new Error('Missing x_u16 or y_u16');
    }

    const dictionaries: Record<string, string[]> = {};
    for (const table of tables) {
        for (const field of table.schema.fields) {
            const fname: string = field.name;
            if (field.type?.typeId === Type.Dictionary) {
                const child = table.getChild(fname);
                if (!child?.data) continue;
                let acc = dictionaries[fname];
                for (const ch of child.data) {
                    if (!ch?.dictionary) continue;
                    const arr = ch.dictionary.toArray();
                    if (!acc) {
                        acc = arr.map((v: any) => String(v));
                        dictionaries[fname] = acc;
                    } else {
                        for (let d = 0; d < arr.length; d++) {
                            const s = String(arr[d]);
                            if (!acc.includes(s)) acc.push(s);
                        }
                    }
                }
            }
        }
    }
    const columns: Record<string, ArrayBuffer> = {};
    const transferables: ArrayBuffer[] = [];

    const getU16Col = (raw: Uint16Array, pooled: ArrayBuffer | undefined): ArrayBuffer => {
        const buf =
            pooled && pooled.byteLength === numRows * 2
                ? new Uint16Array(pooled, 0, numRows)
                : new Uint16Array(numRows);
        buf.set(raw.subarray(0, numRows));
        return buf.buffer as ArrayBuffer;
    };

    const getXYU16Col = (
        rawX: Uint16Array,
        rawY: Uint16Array,
        pooled: ArrayBuffer | undefined
    ): ArrayBuffer => {
        const outBuf =
            pooled && pooled.byteLength >= numRows * 4 && pooled.byteLength <= numRows * 8
                ? pooled
                : new ArrayBuffer(numRows * 4);
        const out32 = new Uint32Array(outBuf, 0, numRows);
        for (let i = 0; i < numRows; i++) {
            out32[i] = rawX[i] | (rawY[i] << 16);
        }
        return outBuf;
    };

    const getFloat32Col = (
        name: string,
        pooled: ArrayBuffer | undefined
    ): ArrayBuffer => {
        const usePooled =
            pooled && pooled.byteLength >= numRows * 4 && pooled.byteLength <= numRows * 8;
        const rawBuf = usePooled ? pooled! : new ArrayBuffer(numRows * 4);
        const buf = new Float32Array(rawBuf, 0, numRows);

        const colEntry = getRawColEntry(name);
        const child = colEntry?.child ?? null;
        const decMult = colEntry?.decMult ?? 1;
        if (!child || !child.data || child.data.length === 0) {
            buf.fill(NaN);
            return rawBuf;
        }

        const type = child.type;
        const typeId: number = type?.typeId;
        if (typeId === Type.Dictionary) {
            if (!dictionaries[name] && child.data[0]?.dictionary) {
                dictionaries[name] = child.data[0].dictionary.toArray().map((v: any) => String(v));
            }
        }

        const colOrigin =
            colOrigins &&
            typeof colOrigins[name] === 'number' &&
            Number.isFinite(colOrigins[name])
                ? colOrigins[name]
                : 0;
        const hasBigIntSafeOrigin =
            colOrigin !== 0 && Number.isFinite(colOrigin) && Math.abs(colOrigin) < 1e300;
        const originBig = hasBigIntSafeOrigin ? BigInt(Math.trunc(colOrigin)) : 0n;
        const originFrac = hasBigIntSafeOrigin ? colOrigin - Math.trunc(colOrigin) : 0;

        const canUseValuesArray =
            (typeId === Type.Float && (type?.precision ?? 1) > 0) ||
            typeId === Type.Int ||
            typeId === Type.Dictionary;
        const effectiveCatDict =
            typeId === Type.Dictionary
                ? (globalCategories?.[name] ?? dictionaries[name])
                : undefined;

        let dstOffset = 0;
        for (const chunk of child.data) {
            const chunkLen = Math.min(chunk.length, numRows - dstOffset);
            if (chunkLen <= 0) break;

            const hasNulls = chunk.nullCount > 0 && chunk.validity != null;
            const validity: Uint8Array | null = hasNulls ? chunk.validity : null;
            const dictRemap =
                typeId === Type.Dictionary
                    ? buildChunkDictRemap(chunk.dictionary, effectiveCatDict)
                    : null;

            if (canUseValuesArray && chunk.values) {
                const vals = chunk.values;
                const isBigInt =
                    vals instanceof BigInt64Array || vals instanceof BigUint64Array;

                if (dictRemap) {
                    for (let i = 0; i < chunkLen; i++) {
                        if (hasNulls && (validity![i >> 3] & (1 << (i & 7))) === 0) {
                            buf[dstOffset + i] = NaN;
                            continue;
                        }
                        const li = Number(vals[i]);
                        const mapped =
                            Number.isInteger(li) && li >= 0 && li < dictRemap.length
                                ? dictRemap[li]
                                : -1;
                        buf[dstOffset + i] = mapped >= 0 ? mapped - colOrigin : NaN;
                    }
                } else if (
                    !hasNulls &&
                    !isBigInt &&
                    colOrigin === 0 &&
                    vals instanceof Float32Array
                ) {
                    buf.set(vals.subarray(0, chunkLen), dstOffset);
                } else if (!hasNulls && !isBigInt) {
                    for (let i = 0; i < chunkLen; i++) {
                        buf[dstOffset + i] = vals[i] - colOrigin;
                    }
                } else if (!hasNulls && isBigInt) {
                    for (let i = 0; i < chunkLen; i++) {
                        const raw = vals[i];
                        buf[dstOffset + i] = hasBigIntSafeOrigin
                            ? Number(raw - originBig) - originFrac
                            : Number(raw) - colOrigin;
                    }
                } else {
                    for (let i = 0; i < chunkLen; i++) {
                        const isValid = (validity![i >> 3] & (1 << (i & 7))) !== 0;
                        if (!isValid) {
                            buf[dstOffset + i] = NaN;
                        } else {
                            const raw = vals[i];
                            if (typeof raw === 'bigint') {
                                buf[dstOffset + i] = hasBigIntSafeOrigin
                                    ? Number(raw - originBig) - originFrac
                                    : Number(raw) - colOrigin;
                            } else {
                                buf[dstOffset + i] = raw - colOrigin;
                            }
                        }
                    }
                }
            } else {
                // Bool, Float16 (precision === 0), Decimal128/256, Date32/64, Timestamp, Time
                for (let i = 0; i < chunkLen; i++) {
                    const v = chunk.at(i);
                    if (v === null || v === undefined) {
                        buf[dstOffset + i] = NaN;
                    } else if (typeof v === 'boolean') {
                        buf[dstOffset + i] = (v ? 1.0 : 0.0) - colOrigin;
                    } else if (typeof v === 'bigint') {
                        buf[dstOffset + i] = hasBigIntSafeOrigin
                            ? Number(v - originBig) - originFrac
                            : Number(v) - colOrigin;
                    } else if (typeof v === 'number') {
                        buf[dstOffset + i] = v * decMult - colOrigin;
                    } else {
                        buf[dstOffset + i] = NaN;
                    }
                }
            }

            dstOffset += chunkLen;
        }

        if (dstOffset < numRows) {
            buf.fill(NaN, dstOffset);
        }
        return rawBuf;
    };

    const reqCols = requestedColumns || ['xy_u16'];
    for (const col of reqCols) {
        const pooled = pooledColumns && pooledColumns[col] ? pooledColumns[col] : undefined;
        let buf: ArrayBuffer;
        if (col === 'xy_u16') {
            if (!xU16 || !yU16) continue;
            buf = getXYU16Col(xU16, yU16, pooled);
        } else if (col === 'x_u16') {
            if (!xU16) continue;
            buf = getU16Col(xU16, pooled);
        } else if (col === 'y_u16') {
            if (!yU16) continue;
            buf = getU16Col(yU16, pooled);
        } else {
            buf = getFloat32Col(col, pooled);
        }
        columns[col] = buf;
        transferables.push(buf);
    }

    let areaXyBuffer: ArrayBuffer | undefined;
    if (areaRetention?.retainXY && requireXY && xU16 && yU16) {
        if (columns['xy_u16']) {
            areaXyBuffer = columns['xy_u16'].slice(0, numRows * 4);
        } else {
            areaXyBuffer = getXYU16Col(xU16, yU16, undefined);
        }
        transferables.push(areaXyBuffer);
    }

    let areaColBuffers: Record<string, ExtractedAreaColumnBuffer> | undefined;
    const wantedAreaCols = areaRetention?.areaColumns;
    if (wantedAreaCols && wantedAreaCols.size > 0) {
        for (const col of reqCols) {
            if (!wantedAreaCols.has(col)) continue;
            const colEntry = getRawColEntry(col);
            const child = colEntry?.child ?? null;
            if (!child || !child.data || child.data.length === 0) continue;
            const decMult = colEntry?.decMult ?? 1;
            const type = child.type;
            const typeId: number = type?.typeId;
            // Exact Float32 holds Float16, Float32, Int8/UInt8, and Int16/UInt16 losslessly (SPEC.md §7.3)
            const losslessInF32 =
                (typeId === Type.Float && (type?.precision ?? 1) <= 1) ||
                (typeId === Type.Int && (type?.bitWidth ?? 32) <= 16);
            const colOrigin =
                colOrigins &&
                typeof colOrigins[col] === 'number' &&
                Number.isFinite(colOrigins[col])
                    ? colOrigins[col]
                    : 0;

            if (losslessInF32 && colOrigin === 0 && columns[col]) {
                const copyBuf = columns[col].slice(0, numRows * 4);
                if (!areaColBuffers) areaColBuffers = {};
                areaColBuffers[col] = { buffer: copyBuf, isFloat64: false };
                transferables.push(copyBuf);
                continue;
            }

            const outArr = losslessInF32
                ? new Float32Array(numRows)
                : new Float64Array(numRows);
            const canUseVals =
                (typeId === Type.Float && (type?.precision ?? 1) > 0) || typeId === Type.Int;
            let dst = 0;
            for (const chunk of child.data) {
                const chunkLen = Math.min(chunk.length, numRows - dst);
                if (chunkLen <= 0) break;
                const hasNulls = chunk.nullCount > 0 && chunk.validity != null;
                const validity: Uint8Array | null = hasNulls ? chunk.validity : null;
                if (canUseVals && chunk.values) {
                    const vals = chunk.values;
                    if (!hasNulls && !(vals instanceof BigInt64Array || vals instanceof BigUint64Array)) {
                        for (let i = 0; i < chunkLen; i++) {
                            const rv = vals[i];
                            outArr[dst + i] = Number.isFinite(rv) ? rv : NaN;
                        }
                    } else {
                        for (let i = 0; i < chunkLen; i++) {
                            if (hasNulls && (validity![i >> 3] & (1 << (i & 7))) === 0) {
                                outArr[dst + i] = NaN;
                            } else {
                                const rv = vals[i];
                                const nv = typeof rv === 'bigint' ? Number(rv) : rv;
                                outArr[dst + i] = Number.isFinite(nv) ? nv : NaN;
                            }
                        }
                    }
                } else {
                    for (let i = 0; i < chunkLen; i++) {
                        const v = chunk.at(i);
                        if (v === null || v === undefined) {
                            outArr[dst + i] = NaN;
                        } else if (typeof v === 'bigint') {
                            outArr[dst + i] = Number(v);
                        } else if (typeof v === 'number') {
                            const nv = v * decMult;
                            outArr[dst + i] = Number.isFinite(nv) ? nv : NaN;
                        } else {
                            outArr[dst + i] = NaN;
                        }
                    }
                }
                dst += chunkLen;
            }
            if (dst < numRows) outArr.fill(NaN, dst);
            const outBuf = outArr.buffer as ArrayBuffer;
            if (!areaColBuffers) areaColBuffers = {};
            areaColBuffers[col] = { buffer: outBuf, isFloat64: !losslessInF32 };
            transferables.push(outBuf);
        }
    }

    return {
        columns,
        transferables,
        numRows,
        dictionaries: Object.keys(dictionaries).length > 0 ? dictionaries : undefined,
        ...(areaXyBuffer ? { areaXyBuffer } : {}),
        ...(areaColBuffers ? { areaColBuffers } : {}),
    };
}

const INTERNAL_TILE_NON_METRIC_COLS = new Set(['x_u16', 'y_u16', 'xy_u16', 'z', 'row_id']);

function isQuantileEligibleArrowTypeId(typeId: number | undefined): boolean {
    return (
        typeId === Type.Int ||
        typeId === Type.Float ||
        typeId === Type.Decimal ||
        typeId === Type.Date ||
        typeId === Type.Time ||
        typeId === Type.Timestamp ||
        typeId === Type.Duration
    );
}

/**
 * Computes linear-interpolated `[pLow, pHigh]` (`[1%, 99%]` default, DuckDB `quantile_cont`
 * `pos = p * (N - 1)`) in `Float64` over all finite values, adding `colOrigin` back to restore
 * true data units. Returns `null` when `N < 2` or the `[pLow, pHigh]` span is empty/degenerate
 * (e.g. `99.5%` zeros where `p01 === 0 && p99 === 0`) so callers fall back to `[stats.min, stats.max]`.
 */
export function computeColumnPercentileDomain(
    values: ArrayLike<number | null | undefined>,
    options?: {
        colOrigin?: number;
        lowQuantile?: number;
        highQuantile?: number;
        statBounds?: readonly [number, number] | null;
        roundIfAllIntegers?: boolean;
    }
): [number, number] | null {
    const len = values?.length ?? 0;
    if (len < 2) return null;
    const colOrigin =
        options?.colOrigin !== undefined && Number.isFinite(options.colOrigin)
            ? options.colOrigin
            : 0;
    const pLow = options?.lowQuantile ?? 0.01;
    const pHigh = options?.highQuantile ?? 0.99;

    const originIsInt = Number.isInteger(colOrigin);
    const finite = new Float64Array(len);
    let n = 0;
    let allIntegers = options?.roundIfAllIntegers !== false;
    for (let i = 0; i < len; i++) {
        const raw = values[i];
        if (typeof raw !== 'number' || !Number.isFinite(raw)) continue;
        const v = raw + colOrigin;
        if (!Number.isFinite(v)) continue;
        if (allIntegers) {
            const isInt = originIsInt ? Number.isInteger(raw) : Number.isInteger(v);
            if (!isInt) allIntegers = false;
        }
        finite[n++] = raw;
    }
    if (n < 2) return null;

    const sorted = finite.subarray(0, n);
    sorted.sort();

    const evalQuantileCont = (p: number): number => {
        const pos = Math.max(0.0, Math.min(n - 1, p * (n - 1)));
        const lo = Math.floor(pos);
        const hi = Math.min(n - 1, lo + 1);
        const frac = pos - lo;
        return frac === 0.0 ? sorted[lo] : sorted[lo] + frac * (sorted[hi] - sorted[lo]);
    };

    const qLoShifted = evalQuantileCont(pLow);
    const qHiShifted = evalQuantileCont(pHigh);
    let qLo = qLoShifted + colOrigin;
    let qHi = qHiShifted + colOrigin;

    if (allIntegers) {
        qLo = Math.round(qLo);
        qHi = Math.round(qHi);
    }

    if (
        options?.statBounds &&
        Number.isFinite(options.statBounds[0]) &&
        Number.isFinite(options.statBounds[1])
    ) {
        const sLo = Math.min(options.statBounds[0], options.statBounds[1]);
        const sHi = Math.max(options.statBounds[0], options.statBounds[1]);
        qLo = Math.max(sLo, Math.min(sHi, qLo));
        qHi = Math.max(sLo, Math.min(sHi, qHi));
    }

    const shiftedScale = Math.max(1.0, Math.abs(qLoShifted), Math.abs(qHiShifted));
    const absScale = Math.max(1.0, Math.abs(qLo), Math.abs(qHi));
    const minSpan = Math.max(1e-12 * shiftedScale, 4 * Number.EPSILON * absScale);
    if (!Number.isFinite(qLo) || !Number.isFinite(qHi) || qHi - qLo <= minSpan) {
        return null;
    }
    return [qLo, qHi];
}

/**
 * Extracts exact `Float64` `[1%, 99%]` quantiles from parsed top-tile (`0/0/0`) Arrow IPC tables
 * for the requested numeric payload columns (`null` per degenerate/sparse column).
 */
export function extractTopTileColumnQuantilesFromTables(
    tables: any[],
    requestedColumns?: ReadonlyArray<string>,
    colOrigins?: Record<string, number>
): Record<string, [number, number] | null> | undefined {
    if (!Array.isArray(tables) || tables.length === 0) return undefined;
    const numRows: number = tables[0]?.numRows ?? 0;
    const targetCols: string[] = [];
    if (Array.isArray(requestedColumns) && requestedColumns.length > 0) {
        for (const col of requestedColumns) {
            if (!INTERNAL_TILE_NON_METRIC_COLS.has(col) && !targetCols.includes(col)) {
                targetCols.push(col);
            }
        }
    } else {
        for (const table of tables) {
            for (const field of table?.schema?.fields ?? []) {
                const fname = String(field?.name ?? '');
                if (
                    fname &&
                    !INTERNAL_TILE_NON_METRIC_COLS.has(fname) &&
                    isQuantileEligibleArrowTypeId(field?.type?.typeId) &&
                    !targetCols.includes(fname)
                ) {
                    targetCols.push(fname);
                }
            }
        }
    }
    if (targetCols.length === 0) return undefined;

    let out: Record<string, [number, number] | null> | undefined;
    let scratch = numRows > 0 ? new Float64Array(numRows) : new Float64Array(0);

    for (const colName of targetCols) {
        let child: any = null;
        let decMult = 1;
        let colNumRows = numRows;
        for (const table of tables) {
            const found = table?.getChild?.(colName);
            if (found) {
                child = found;
                decMult = tableNegDecimalMultipliers.get(table)?.[colName] ?? 1;
                colNumRows = table?.numRows ?? numRows;
                break;
            }
        }
        if (!child || !isQuantileEligibleArrowTypeId(child.type?.typeId)) {
            continue;
        }
        if (colNumRows < 2 || !child.data || child.data.length === 0) {
            if (!out) out = {};
            out[colName] = null;
            continue;
        }
        if (scratch.length < colNumRows) {
            scratch = new Float64Array(colNumRows);
        }

        const type = child.type;
        const typeId: number = type?.typeId;
        const colOrigin =
            colOrigins &&
            typeof colOrigins[colName] === 'number' &&
            Number.isFinite(colOrigins[colName])
                ? colOrigins[colName]
                : 0;
        const hasBigIntSafeOrigin =
            colOrigin !== 0 && Number.isFinite(colOrigin) && Math.abs(colOrigin) < 1e300;
        const originBig = hasBigIntSafeOrigin ? BigInt(Math.trunc(colOrigin)) : 0n;
        const originFrac = hasBigIntSafeOrigin ? colOrigin - Math.trunc(colOrigin) : 0;
        const canUseValues =
            (typeId === Type.Float && (type?.precision ?? 1) > 0) || typeId === Type.Int;

        let dst = 0;
        for (const chunk of child.data) {
            const chunkLen = Math.min(chunk.length, colNumRows - dst);
            if (chunkLen <= 0) break;
            const hasNulls = chunk.nullCount > 0 && chunk.validity != null;
            const validity: Uint8Array | null = hasNulls ? chunk.validity : null;
            if (canUseValues && chunk.values) {
                const vals = chunk.values;
                const isBigInt =
                    vals instanceof BigInt64Array || vals instanceof BigUint64Array;
                if (!hasNulls && !isBigInt) {
                    for (let i = 0; i < chunkLen; i++) {
                        scratch[dst + i] = vals[i] - colOrigin;
                    }
                } else {
                    for (let i = 0; i < chunkLen; i++) {
                        if (hasNulls && (validity![i >> 3] & (1 << (i & 7))) === 0) {
                            scratch[dst + i] = NaN;
                        } else {
                            const raw = vals[i];
                            if (typeof raw === 'bigint') {
                                scratch[dst + i] = hasBigIntSafeOrigin
                                    ? Number(raw - originBig) - originFrac
                                    : Number(raw) - colOrigin;
                            } else {
                                scratch[dst + i] = raw - colOrigin;
                            }
                        }
                    }
                }
            } else {
                for (let i = 0; i < chunkLen; i++) {
                    const v = chunk.at(i);
                    if (v === null || v === undefined) {
                        scratch[dst + i] = NaN;
                    } else if (typeof v === 'bigint') {
                        scratch[dst + i] = hasBigIntSafeOrigin
                            ? Number(v - originBig) - originFrac
                            : Number(v) - colOrigin;
                    } else if (typeof v === 'number') {
                        scratch[dst + i] = v * decMult - colOrigin;
                    } else {
                        scratch[dst + i] = NaN;
                    }
                }
            }
            dst += chunkLen;
        }
        if (dst < colNumRows) {
            scratch.fill(NaN, dst, colNumRows);
        }

        if (!out) out = {};
        out[colName] = computeColumnPercentileDomain(scratch.subarray(0, colNumRows), {
            colOrigin,
        });
    }

    return out;
}

const WORKER_MASK_ROWS_PER_SLICE = 262144;
const WORKER_MASK_WORDS_PER_SLICE = 8192; // 32,768 bytes (2,048 x vec4<u32>)
const WORKER_MAX_CATEGORY_CODES = 512;
const WORKER_CAT_BITSET_WORDS = WORKER_MAX_CATEGORY_CODES >>> 5; // 16 u32 words (64 bytes)

export interface WorkerTileRowIndex {
    rowIds: Uint32Array | BigUint64Array;
    isBigInt64: boolean;
    xU16: Uint16Array;
    yU16: Uint16Array;
    catCodes?: Record<string, Uint8Array | Uint16Array>;
    byteLength: number;
}

export interface WorkerSpatialQuerySpec {
    rect?: { minX: number; maxX: number; minY: number; maxY: number } | null;
    lasso?: ReadonlyArray<readonly [number, number]> | null;
    dataBounds?: { min_x: number; max_x: number; min_y: number; max_y: number };
    rootBounds: { minX: number; maxX: number; minY: number; maxY: number };
    effectiveFlipY: boolean;
}

/**
 * Extracts a compact per-tile `(row_id, x_u16, y_u16, catCodes)` index (`Uint32Array` when all IDs
 * fit in `0 .. 2^32 - 1`, `BigUint64Array` when any ID exceeds `2^32 - 1` on 64-bit integer ID
 * columns, plus `1–2 B`/row category code vectors for all categorical columns regardless of active
 * GPU `color.field`, fully accounted in `byteLength` -> `cpuPoolMB`).
 */
export function extractTileRowIndexFromTables(
    tables: any[],
    categoryConfig?: Record<string, number | ReadonlyArray<string>>,
    allowSequentialFallback = false
): WorkerTileRowIndex | null {
    if (!tables || tables.length === 0) return null;
    const numRows: number = tables[0].numRows;
    if (numRows <= 0) return null;

    const getCol = (name: string): any => {
        for (const t of tables) {
            const c = t.getChild(name);
            if (c) return c;
        }
        return null;
    };

    const copyU16 = (name: string): Uint16Array => {
        const out = new Uint16Array(numRows);
        const child = getCol(name);
        if (!child || !child.data) return out;
        let dst = 0;
        for (const chunk of child.data) {
            const len = Math.min(chunk.length, numRows - dst);
            if (len <= 0) break;
            if (chunk.values instanceof Uint16Array) {
                out.set(chunk.values.subarray(0, len), dst);
            } else {
                for (let i = 0; i < len; i++) {
                    out[dst + i] = Number(chunk.at(i) ?? 0);
                }
            }
            dst += len;
        }
        return out;
    };

    const xU16 = copyU16('x_u16');
    const yU16 = copyU16('y_u16');

    const catCodes: Record<string, Uint8Array | Uint16Array> = {};
    let catBytes = 0;
    for (const t of tables) {
        for (const field of t.schema.fields) {
            const fname: string = field.name;
            if (
                fname === 'row_id' ||
                fname === 'x_u16' ||
                fname === 'y_u16' ||
                fname === 'z' ||
                catCodes[fname]
            ) {
                continue;
            }
            const child = t.getChild(fname);
            if (!child || !child.data || child.data.length === 0) continue;
            const cfgEntry = categoryConfig?.[fname];
            let effectiveLabels: ReadonlyArray<string> | undefined = Array.isArray(cfgEntry)
                ? cfgEntry
                : undefined;
            if (!effectiveLabels && field.type?.typeId === Type.Dictionary) {
                const acc: string[] = [];
                for (const ch of child.data) {
                    if (!ch?.dictionary) continue;
                    for (const v of ch.dictionary.toArray()) {
                        const s = String(v);
                        if (!acc.includes(s)) acc.push(s);
                    }
                }
                if (acc.length > 0) effectiveLabels = acc;
            }
            const maxCodes =
                typeof cfgEntry === 'number'
                    ? Math.trunc(cfgEntry)
                    : effectiveLabels
                      ? effectiveLabels.length
                      : 0;
            if (maxCodes <= 0 || maxCodes > WORKER_MAX_CATEGORY_CODES) continue;

            const useU8 = maxCodes <= 254;
            const invalid = useU8 ? 0xff : 0xffff;
            const outCodes = useU8 ? new Uint8Array(numRows) : new Uint16Array(numRows);
            outCodes.fill(invalid);

            const typeId: number = child.type?.typeId;
            const canUseValues =
                (typeId === Type.Float && (child.type?.precision ?? 1) > 0) ||
                typeId === Type.Int ||
                typeId === Type.Dictionary;

            let dst = 0;
            for (const chunk of child.data) {
                const len = Math.min(chunk.length, numRows - dst);
                if (len <= 0) break;
                const hasNulls = chunk.nullCount > 0 && chunk.validity != null;
                const validity: Uint8Array | null = hasNulls ? chunk.validity : null;
                const vals = canUseValues ? chunk.values : null;
                const dictRemap =
                    typeId === Type.Dictionary
                        ? buildChunkDictRemap(chunk.dictionary, effectiveLabels)
                        : null;

                if (vals) {
                    const isBig =
                        vals instanceof BigInt64Array || vals instanceof BigUint64Array;
                    if (dictRemap) {
                        for (let i = 0; i < len; i++) {
                            if (hasNulls && (validity![i >> 3] & (1 << (i & 7))) === 0) {
                                continue;
                            }
                            const li = Number(vals[i]);
                            if (Number.isInteger(li) && li >= 0 && li < dictRemap.length) {
                                const mapped = dictRemap[li];
                                if (mapped >= 0 && mapped < maxCodes) {
                                    outCodes[dst + i] = mapped;
                                }
                            }
                        }
                    } else {
                        for (let i = 0; i < len; i++) {
                            if (hasNulls && (validity![i >> 3] & (1 << (i & 7))) === 0) {
                                continue;
                            }
                            if (isBig) {
                                const bv = vals[i] as bigint;
                                if (bv >= 0n && bv < BigInt(maxCodes)) {
                                    outCodes[dst + i] = Number(bv);
                                }
                            } else {
                                const nv = Number(vals[i]);
                                if (nv >= -0.25 && nv < maxCodes - 0.5) {
                                    const code = Math.trunc(nv + 0.5);
                                    if (Math.abs(nv - code) <= 0.05) {
                                        outCodes[dst + i] = code;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (let i = 0; i < len; i++) {
                        const raw = chunk.at(i);
                        if (raw === null || raw === undefined) continue;
                        if (typeof raw === 'bigint') {
                            if (raw >= 0n && raw < BigInt(maxCodes)) {
                                outCodes[dst + i] = Number(raw);
                            }
                        } else if (typeof raw === 'number') {
                            if (raw >= -0.25 && raw < maxCodes - 0.5) {
                                const code = Math.trunc(raw + 0.5);
                                if (Math.abs(raw - code) <= 0.05) {
                                    outCodes[dst + i] = code;
                                }
                            }
                        }
                    }
                }
                dst += len;
            }
            catCodes[fname] = outCodes;
            catBytes += outCodes.byteLength;
        }
    }
    const hasCats = catBytes > 0;

    const rowIdCol = getCol('row_id');
    if (!rowIdCol || !rowIdCol.data || rowIdCol.data.length === 0) {
        if (!allowSequentialFallback) {
            return null;
        }
        const seq = new Uint32Array(numRows);
        for (let i = 0; i < numRows; i++) seq[i] = i;
        return {
            rowIds: seq,
            isBigInt64: false,
            xU16,
            yU16,
            ...(hasCats ? { catCodes } : {}),
            byteLength: seq.byteLength + xU16.byteLength + yU16.byteLength + catBytes,
        };
    }

    let needs64 = false;
    for (const chunk of rowIdCol.data) {
        const vals = chunk.values;
        if (vals instanceof BigUint64Array || vals instanceof BigInt64Array) {
            for (let i = 0; i < chunk.length; i++) {
                const v = vals[i];
                if (v < 0n || v > 0xffffffffn) {
                    needs64 = true;
                    break;
                }
            }
        } else if (vals && ArrayBuffer.isView(vals)) {
            for (let i = 0; i < chunk.length; i++) {
                const v = (vals as any)[i] as number;
                if (!Number.isInteger(v) || v < 0 || v > 0xffffffff) {
                    needs64 = true;
                    break;
                }
            }
        } else {
            for (let i = 0; i < chunk.length; i++) {
                const v = chunk.at(i);
                if (typeof v === 'bigint') {
                    if (v < 0n || v > 0xffffffffn) {
                        needs64 = true;
                        break;
                    }
                } else if (typeof v === 'number') {
                    if (!Number.isInteger(v) || v < 0 || v > 0xffffffff) {
                        needs64 = true;
                        break;
                    }
                }
            }
        }
        if (needs64) break;
    }

    if (!needs64) {
        const u32 = new Uint32Array(numRows);
        let dst = 0;
        for (const chunk of rowIdCol.data) {
            const len = Math.min(chunk.length, numRows - dst);
            if (len <= 0) break;
            const vals = chunk.values;
            if (vals instanceof Uint32Array) {
                u32.set(vals.subarray(0, len), dst);
            } else if (vals instanceof BigUint64Array || vals instanceof BigInt64Array) {
                for (let i = 0; i < len; i++) u32[dst + i] = Number(vals[i]);
            } else {
                for (let i = 0; i < len; i++) u32[dst + i] = Number(chunk.at(i) ?? 0) >>> 0;
            }
            dst += len;
        }
        return {
            rowIds: u32,
            isBigInt64: false,
            xU16,
            yU16,
            ...(hasCats ? { catCodes } : {}),
            byteLength: u32.byteLength + xU16.byteLength + yU16.byteLength + catBytes,
        };
    }

    const u64 = new BigUint64Array(numRows);
    let dst = 0;
    for (const chunk of rowIdCol.data) {
        const len = Math.min(chunk.length, numRows - dst);
        if (len <= 0) break;
        const vals = chunk.values;
        if (vals instanceof BigUint64Array) {
            u64.set(vals.subarray(0, len), dst);
        } else if (vals instanceof BigInt64Array) {
            for (let i = 0; i < len; i++) u64[dst + i] = BigInt.asUintN(64, vals[i]);
        } else {
            for (let i = 0; i < len; i++) {
                const v = chunk.at(i);
                if (typeof v === 'bigint') {
                    u64[dst + i] = BigInt.asUintN(64, v);
                } else if (typeof v === 'number' && Number.isFinite(v)) {
                    u64[dst + i] = BigInt.asUintN(64, BigInt(Math.trunc(v)));
                }
            }
        }
        dst += len;
    }
    return {
        rowIds: u64,
        isBigInt64: true,
        xU16,
        yU16,
        ...(hasCats ? { catCodes } : {}),
        byteLength: u64.byteLength + xU16.byteLength + yU16.byteLength + catBytes,
    };
}

function binarySearchU32(sorted: Uint32Array, target: number): boolean {
    let lo = 0;
    let hi = sorted.length - 1;
    while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const v = sorted[mid];
        if (v === target) return true;
        if (v < target) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

function binarySearchU64(sorted: BigUint64Array, target: bigint): boolean {
    let lo = 0;
    let hi = sorted.length - 1;
    while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const v = sorted[mid];
        if (v === target) return true;
        if (v < target) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

/**
 * Compiles `1 .. ceil(numRows / 262144)` `32,768`-byte `SlotVisibilityMask` slices
 * (`vec4<u32>`-aligned in WGSL) by binary-searching a sorted `Uint32Array` or `BigUint64Array`.
 */
export function compileSlotBitmaskSlices(
    index: WorkerTileRowIndex,
    sortedU32: Uint32Array | null,
    sortedU64: BigUint64Array | null
): ArrayBuffer[] {
    const numRows = index.rowIds.length;
    const numSlices = Math.max(1, Math.ceil(numRows / WORKER_MASK_ROWS_PER_SLICE));
    const slices: ArrayBuffer[] = [];
    const hasU32Set = Boolean(sortedU32 && sortedU32.length > 0);
    const hasU64Set = Boolean(sortedU64 && sortedU64.length > 0);

    for (let s = 0; s < numSlices; s++) {
        const buf = new ArrayBuffer(WORKER_MASK_WORDS_PER_SLICE * 4);
        const words = new Uint32Array(buf);
        if (hasU32Set || hasU64Set) {
            const rowBase = s * WORKER_MASK_ROWS_PER_SLICE;
            const count = Math.min(WORKER_MASK_ROWS_PER_SLICE, numRows - rowBase);
            if (!index.isBigInt64) {
                const ids32 = index.rowIds as Uint32Array;
                if (hasU32Set) {
                    const set32 = sortedU32!;
                    for (let localI = 0; localI < count; localI++) {
                        if (binarySearchU32(set32, ids32[rowBase + localI])) {
                            words[localI >>> 5] |= (1 << (localI & 31)) >>> 0;
                        }
                    }
                } else {
                    const set64 = sortedU64!;
                    for (let localI = 0; localI < count; localI++) {
                        if (binarySearchU64(set64, BigInt(ids32[rowBase + localI]))) {
                            words[localI >>> 5] |= (1 << (localI & 31)) >>> 0;
                        }
                    }
                }
            } else {
                const ids64 = index.rowIds as BigUint64Array;
                if (hasU64Set) {
                    const set64 = sortedU64!;
                    for (let localI = 0; localI < count; localI++) {
                        if (binarySearchU64(set64, ids64[rowBase + localI])) {
                            words[localI >>> 5] |= (1 << (localI & 31)) >>> 0;
                        }
                    }
                } else {
                    const set32 = sortedU32!;
                    for (let localI = 0; localI < count; localI++) {
                        const v = ids64[rowBase + localI];
                        if (v <= 0xffffffffn && binarySearchU32(set32, Number(v))) {
                            words[localI >>> 5] |= (1 << (localI & 31)) >>> 0;
                        }
                    }
                }
            }
        }
        slices.push(buf);
    }
    return slices;
}

/**
 * Compiles compact `64-byte` (`512-bit`, `16 × u32`) active-category presence bitsets per
 * categorical column off the main thread in $O(\text{popcount})$ over matched `slices` bits.
 */
export function compileTileCategoryBitsets(
    index: WorkerTileRowIndex,
    slices: ReadonlyArray<ArrayBuffer>
): Record<string, Uint32Array> | undefined {
    const catEntries = index.catCodes ? Object.entries(index.catCodes) : [];
    if (catEntries.length === 0) return undefined;

    const out: Record<string, Uint32Array> = {};
    for (let cIdx = 0; cIdx < catEntries.length; cIdx++) {
        out[catEntries[cIdx][0]] = new Uint32Array(WORKER_CAT_BITSET_WORDS);
    }
    if (slices.length === 0) return out;

    const nRows = index.rowIds.length;
    for (let sIdx = 0; sIdx < slices.length; sIdx++) {
        const words = new Uint32Array(slices[sIdx]);
        const sliceRowBase = sIdx * WORKER_MASK_ROWS_PER_SLICE;
        if (sliceRowBase >= nRows) break;
        const maxWords = Math.min(words.length, Math.ceil((nRows - sliceRowBase) / 32));
        for (let wIdx = 0; wIdx < maxWords; wIdx++) {
            let w = words[wIdx];
            if (w === 0) continue;
            const wordRowBase = sliceRowBase + (wIdx << 5);
            while (w !== 0) {
                const lsb = w & -w;
                const bit = 31 - Math.clz32(lsb);
                const rIdx = wordRowBase + bit;
                if (rIdx < nRows) {
                    for (let cIdx = 0; cIdx < catEntries.length; cIdx++) {
                        const [colName, codes] = catEntries[cIdx];
                        const invalid = codes instanceof Uint8Array ? 0xff : 0xffff;
                        const c = codes[rIdx];
                        if (c !== invalid && c < WORKER_MAX_CATEGORY_CODES) {
                            out[colName][c >>> 5] |= (1 << (c & 31)) >>> 0;
                        }
                    }
                }
                w ^= lsb;
            }
        }
    }
    return out;
}

function pointInPolyWorker(
    px: number,
    py: number,
    verts: ReadonlyArray<readonly [number, number]>
): boolean {
    const n = verts.length;
    if (n < 3) return false;
    let inside = false;
    for (let i = 0, j = n - 1; i < n; j = i++) {
        const xi = verts[i][0];
        const yi = verts[i][1];
        const xj = verts[j][0];
        const yj = verts[j][1];
        if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) {
            inside = !inside;
        }
    }
    return inside;
}

function pcgHashWorker(vIn: number): number {
    const state = (Math.imul(vIn >>> 0, 747796405) + 2891336453) >>> 0;
    const shift = ((state >>> 28) + 4) >>> 0;
    const word = Math.imul((state >>> shift) ^ state, 277803737) >>> 0;
    const res = ((word >>> 22) ^ word) >>> 0;
    return res / 4294967295.0;
}

/**
 * Binary-searches a small probe vector (`<= 64` pinned `HighlightOverlay` markers) against
 * the worker's sorted `row_id` filter without allocating any main-thread `Set<bigint>`.
 */
export function testProbeRowIdsInFilter(
    probeIds: BigUint64Array,
    sortedU32: Uint32Array | null,
    sortedU64: BigUint64Array | null
): Uint8Array {
    const out = new Uint8Array(probeIds.length);
    const hasU32 = Boolean(sortedU32 && sortedU32.length > 0);
    const hasU64 = Boolean(sortedU64 && sortedU64.length > 0);
    if (!hasU32 && !hasU64) return out;

    for (let i = 0; i < probeIds.length; i++) {
        const v = probeIds[i];
        if (hasU64) {
            out[i] = binarySearchU64(sortedU64!, v) ? 1 : 0;
        } else if (v <= 0xffffffffn) {
            out[i] = binarySearchU32(sortedU32!, Number(v)) ? 1 : 0;
        }
    }
    return out;
}

/** Evaluates a committed spatial `rect` or `lasso` query against a cached tile's `row_id`s in a worker. */
export function queryTileSpatialSelection(
    tileKey: string,
    index: WorkerTileRowIndex,
    spec: WorkerSpatialQuerySpec,
    hasActiveFilter = false,
    sortedU32: Uint32Array | null = null,
    sortedU64: BigUint64Array | null = null
): BigUint64Array {
    const [zStr, txStr, tyStr] = tileKey.split('/');
    const z = parseInt(zStr, 10);
    const tx = parseInt(txStr, 10);
    const ty = parseInt(tyStr, 10);
    const scale = Math.pow(0.5, z);
    const tileOffX = tx * scale;
    const tileOffY = ty * scale;

    const db = spec.dataBounds;
    const rb = spec.rootBounds;
    const effFlip = spec.effectiveFlipY;

    const mapX = (normX: number): number =>
        db ? db.min_x + normX * (db.max_x - db.min_x) : rb.minX + normX * (rb.maxX - rb.minX);
    const mapY = (normY: number): number =>
        db
            ? db.max_y - normY * (db.max_y - db.min_y)
            : effFlip
              ? rb.minY + normY * (rb.maxY - rb.minY)
              : rb.maxY - normY * (rb.maxY - rb.minY);

    let aabbMinX = -Infinity;
    let aabbMaxX = Infinity;
    let aabbMinY = -Infinity;
    let aabbMaxY = Infinity;

    if (spec.rect) {
        aabbMinX = Math.max(aabbMinX, Math.min(spec.rect.minX, spec.rect.maxX));
        aabbMaxX = Math.min(aabbMaxX, Math.max(spec.rect.minX, spec.rect.maxX));
        aabbMinY = Math.max(aabbMinY, Math.min(spec.rect.minY, spec.rect.maxY));
        aabbMaxY = Math.min(aabbMaxY, Math.max(spec.rect.minY, spec.rect.maxY));
    }

    const lasso = spec.lasso && spec.lasso.length >= 3 ? spec.lasso : null;
    if (lasso) {
        let lMinX = Infinity;
        let lMaxX = -Infinity;
        let lMinY = Infinity;
        let lMaxY = -Infinity;
        for (const [lx, ly] of lasso) {
            if (lx < lMinX) lMinX = lx;
            if (lx > lMaxX) lMaxX = lx;
            if (ly < lMinY) lMinY = ly;
            if (ly > lMaxY) lMaxY = ly;
        }
        aabbMinX = Math.max(aabbMinX, lMinX);
        aabbMaxX = Math.min(aabbMaxX, lMaxX);
        aabbMinY = Math.max(aabbMinY, lMinY);
        aabbMaxY = Math.min(aabbMaxY, lMaxY);
    }

    // Tile-level AABB early-out (with 2-ulp u16 jitter margin)
    const padNorm = (2.0 / 65535.0) * scale;
    const tX0 = mapX(tileOffX - padNorm);
    const tX1 = mapX(tileOffX + scale + padNorm);
    const tY0 = mapY(tileOffY - padNorm);
    const tY1 = mapY(tileOffY + scale + padNorm);
    if (
        Math.max(tX0, tX1) < aabbMinX ||
        Math.min(tX0, tX1) > aabbMaxX ||
        Math.max(tY0, tY1) < aabbMinY ||
        Math.min(tY0, tY1) > aabbMaxY
    ) {
        return new BigUint64Array(0);
    }

    const hits: bigint[] = [];
    const n = index.rowIds.length;
    const xArr = index.xU16;
    const yArr = index.yU16;
    const is64 = index.isBigInt64;
    const ids32 = !is64 ? (index.rowIds as Uint32Array) : null;
    const ids64 = is64 ? (index.rowIds as BigUint64Array) : null;
    const hasU32Set = Boolean(sortedU32 && sortedU32.length > 0);
    const hasU64Set = Boolean(sortedU64 && sortedU64.length > 0);

    if (hasActiveFilter && !hasU32Set && !hasU64Set) {
        return new BigUint64Array(0);
    }

    for (let i = 0; i < n; i++) {
        if (hasActiveFilter) {
            if (!is64) {
                const rid32 = ids32![i];
                const ok = hasU32Set
                    ? binarySearchU32(sortedU32!, rid32)
                    : binarySearchU64(sortedU64!, BigInt(rid32));
                if (!ok) continue;
            } else {
                const rid64 = ids64![i];
                const ok = hasU64Set
                    ? binarySearchU64(sortedU64!, rid64)
                    : rid64 <= 0xffffffffn && binarySearchU32(sortedU32!, Number(rid64));
                if (!ok) continue;
            }
        }
        const subX = (xArr[i] + (pcgHashWorker(i) - 0.5)) / 65535.0;
        const subY = (yArr[i] + (pcgHashWorker(i + 12345) - 0.5)) / 65535.0;
        const dx = mapX(tileOffX + subX * scale);
        if (dx < aabbMinX || dx > aabbMaxX) continue;
        const dy = mapY(tileOffY + subY * scale);
        if (dy < aabbMinY || dy > aabbMaxY) continue;
        if (lasso && !pointInPolyWorker(dx, dy, lasso)) continue;
        hits.push(is64 ? ids64![i] : BigInt(ids32![i]));
    }

    const out = new BigUint64Array(hits.length);
    for (let i = 0; i < hits.length; i++) out[i] = hits[i];
    return out;
}

export interface DecodedGroupsTable {
    tiles: BigUint64Array;
    /** `-1` for NULL, `>= 0` for category code. */
    codes: Int32Array;
    counts: Uint32Array;
    isSortedByTile: boolean;
}

export function parseGroupsLaneTable(
    rawBuffer: ArrayBuffer | Uint8Array,
    laneIndex: number,
    laneConfigs: ReadonlyArray<WorkerLaneConfig>,
    rawDecompressFn: (input: Uint8Array) => Uint8Array
): DecodedGroupsTable {
    const tables = parseLaneTablesFromPayloads(
        [rawBuffer],
        [laneIndex],
        laneConfigs,
        rawDecompressFn
    );
    if (tables.length === 0 || tables[0].numRows === 0) {
        return {
            tiles: new BigUint64Array(0),
            codes: new Int32Array(0),
            counts: new Uint32Array(0),
            isSortedByTile: true,
        };
    }
    const tbl = tables[0];
    const nRows: number = tbl.numRows;
    const tileChild = tbl.getChild('tile');
    const codeChild = tbl.getChild('code');
    const nChild = tbl.getChild('n');
    if (!tileChild || !codeChild || !nChild) {
        throw new Error("Invalid v0.2 'groups' lane table (missing tile, code, or n)");
    }

    const tiles = new BigUint64Array(nRows);
    let dst = 0;
    for (const ch of tileChild.data) {
        const len = Math.min(ch.length, nRows - dst);
        if (len <= 0) break;
        if (ch.values instanceof BigUint64Array) {
            tiles.set(ch.values.subarray(0, len), dst);
        } else {
            for (let i = 0; i < len; i++) tiles[dst + i] = BigInt(ch.at(i) ?? 0);
        }
        dst += len;
    }

    const codes = new Int32Array(nRows);
    dst = 0;
    for (const ch of codeChild.data) {
        const len = Math.min(ch.length, nRows - dst);
        if (len <= 0) break;
        const hasNulls = ch.nullCount > 0 && ch.validity != null;
        const valBitmap: Uint8Array | null = hasNulls ? ch.validity : null;
        const vals = ch.values;
        if (vals instanceof Uint8Array || vals instanceof Uint16Array) {
            for (let i = 0; i < len; i++) {
                if (hasNulls && (valBitmap![i >> 3] & (1 << (i & 7))) === 0) {
                    codes[dst + i] = -1;
                } else {
                    codes[dst + i] = vals[i];
                }
            }
        } else {
            for (let i = 0; i < len; i++) {
                const v = ch.at(i);
                codes[dst + i] = v === null || v === undefined ? -1 : Number(v);
            }
        }
        dst += len;
    }

    const counts = new Uint32Array(nRows);
    dst = 0;
    for (const ch of nChild.data) {
        const len = Math.min(ch.length, nRows - dst);
        if (len <= 0) break;
        if (ch.values instanceof Uint32Array) {
            counts.set(ch.values.subarray(0, len), dst);
        } else {
            for (let i = 0; i < len; i++) counts[dst + i] = Number(ch.at(i) ?? 0) >>> 0;
        }
        dst += len;
    }

    let isSortedByTile = true;
    for (let i = 1; i < nRows; i++) {
        if (tiles[i] < tiles[i - 1]) {
            isSortedByTile = false;
            break;
        }
    }

    return { tiles, codes, counts, isSortedByTile };
}

export function aggregateGroupsForLoadedTiles(
    table: DecodedGroupsTable,
    numCategories: number,
    loadedTiles: ReadonlyArray<{ tileKey: string; tileId: number }>
): {
    loadedCounts: number[];
    loadedNullCount: number;
    loadedTiles: { tileKey: string; tileId: number; counts: number[]; nullCount: number }[];
} {
    const kLen = Math.max(0, Math.trunc(numCategories));
    const loadedCounts = new Array<number>(kLen).fill(0);
    let loadedNullCount = 0;
    const nRows = table.tiles.length;

    const lowerBoundTile = (target: bigint): number => {
        let lo = 0;
        let hi = nRows;
        while (lo < hi) {
            const mid = (lo + hi) >>> 1;
            if (table.tiles[mid] < target) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };

    const outTiles = loadedTiles.map(({ tileKey, tileId }) => {
        const counts = new Array<number>(kLen).fill(0);
        let nullCount = 0;
        const target = BigInt(tileId);

        if (table.isSortedByTile) {
            let idx = lowerBoundTile(target);
            while (idx < nRows && table.tiles[idx] === target) {
                const c = table.codes[idx];
                const cnt = table.counts[idx];
                if (c < 0) {
                    nullCount += cnt;
                    loadedNullCount += cnt;
                } else if (c < kLen) {
                    counts[c] += cnt;
                    loadedCounts[c] += cnt;
                }
                idx++;
            }
        } else {
            for (let idx = 0; idx < nRows; idx++) {
                if (table.tiles[idx] !== target) continue;
                const c = table.codes[idx];
                const cnt = table.counts[idx];
                if (c < 0) {
                    nullCount += cnt;
                    loadedNullCount += cnt;
                } else if (c < kLen) {
                    counts[c] += cnt;
                    loadedCounts[c] += cnt;
                }
            }
        }
        return { tileKey, tileId, counts, nullCount };
    });

    return { loadedCounts, loadedNullCount, loadedTiles: outTiles };
}

export function parseRowIdIterableInWorker(
    ids: Iterable<number | bigint | string>
): { rawU32: Uint32Array | null; rawU64: BigUint64Array | null } {
    let needs64 = false;
    const nums: number[] = [];
    const bigs: bigint[] = [];
    for (const item of ids) {
        if (typeof item === 'bigint') {
            bigs.push(BigInt.asUintN(64, item));
            if (item < 0n || item > 0xffffffffn) needs64 = true;
        } else if (typeof item === 'string') {
            const s = item.trim();
            if (!s) continue;
            const b = BigInt.asUintN(64, BigInt(s));
            bigs.push(b);
            if (b > 0xffffffffn) needs64 = true;
        } else if (typeof item === 'number' && Number.isFinite(item)) {
            if (item >= 0 && item <= 0xffffffff && Number.isInteger(item)) nums.push(item >>> 0);
            else {
                bigs.push(BigInt.asUintN(64, BigInt(Math.trunc(item))));
                needs64 = true;
            }
        }
    }
    if (!needs64 && bigs.length === 0) return { rawU32: new Uint32Array(nums), rawU64: null };
    if (!needs64) {
        const out = new Uint32Array(nums.length + bigs.length);
        for (let i = 0; i < nums.length; i++) out[i] = nums[i];
        for (let i = 0; i < bigs.length; i++) out[nums.length + i] = Number(bigs[i]);
        return { rawU32: out, rawU64: null };
    }
    const out = new BigUint64Array(nums.length + bigs.length);
    for (let i = 0; i < nums.length; i++) out[i] = BigInt(nums[i]);
    for (let i = 0; i < bigs.length; i++) out[nums.length + i] = bigs[i];
    return { rawU32: null, rawU64: out };
}

export function mergeSpatialSelectionChunksInWorker(
    results: ReadonlyArray<{ idsBuffer: ArrayBuffer; totalMatched: number }>,
    cap: number
): { rowIds: number[]; rowIdsBigInt: bigint[]; totalMatched: number; truncated: boolean } {
    const effCap = typeof cap === 'number' && Number.isFinite(cap) && cap >= 0 ? cap : Infinity;
    let totalMatched = 0;
    let combinedLen = 0;
    for (const r of results) {
        totalMatched += r.totalMatched;
        combinedLen += Math.floor(r.idsBuffer.byteLength / 8);
    }
    if (combinedLen === 0) {
        return { rowIds: [], rowIdsBigInt: [], totalMatched: 0, truncated: false };
    }
    const merged = new BigUint64Array(combinedLen);
    let offset = 0;
    for (const r of results) {
        const view = new BigUint64Array(r.idsBuffer);
        merged.set(view, offset);
        offset += view.length;
    }
    merged.sort();
    let uniqueTotal = 0;
    for (let i = 0; i < merged.length; i++) {
        if (i === 0 || merged[i] !== merged[i - 1]) uniqueTotal++;
    }
    const reportedTotal = Math.max(uniqueTotal, totalMatched);
    const outLen = Math.min(uniqueTotal, effCap);
    const rowIds = new Array<number>(outLen);
    const rowIdsBigInt = new Array<bigint>(outLen);
    let outIdx = 0;
    for (let i = 0; i < merged.length && outIdx < outLen; i++) {
        const v = merged[i];
        if (i > 0 && v === merged[i - 1]) continue;
        rowIdsBigInt[outIdx] = v;
        rowIds[outIdx] = Number(v);
        outIdx++;
    }
    return { rowIds, rowIdsBigInt, totalMatched: reportedTotal, truncated: reportedTotal > outLen };
}

// ============================================================================
// Step 2A — Format v0.2 §7.5 "area" Grid Decoding, Disjoint Quadtree Partition
// & Exact Float64 Pre-colOrigins Residual Subtraction (0 B in dist/index.js)
// ============================================================================

export interface DecodedAreaGrid {
    cells: number;
    n: Uint32Array;
    sum: Float64Array;
    byteLength: number;
}

export interface WorkerTileAreaRows {
    z: number;
    tx: number;
    ty: number;
    numRows: number;
    xyU32: Uint32Array | null;
    cols: Map<string, Float32Array | Float64Array>;
}

export interface AreaTileCoord {
    z: number;
    tx: number;
    ty: number;
    key: string;
}

export interface AreaSubRegion {
    z: number;
    tx: number;
    ty: number;
    key: string;
    qx0: number;
    qx1: number;
    qy0: number;
    qy1: number;
    normX0: number;
    normX1: number;
    normY0: number;
    normY1: number;
    cellBaseIndex: number;
}

function readTableU16Column(child: any, nRows: number): Uint16Array {
    const out = new Uint16Array(nRows);
    if (!child?.data) return out;
    let dst = 0;
    for (const ch of child.data) {
        const len = Math.min(ch.length, nRows - dst);
        if (len <= 0) break;
        if (ch.values instanceof Uint16Array) {
            out.set(ch.values.subarray(0, len), dst);
        } else {
            for (let i = 0; i < len; i++) out[dst + i] = Number(ch.at(i) ?? 0) & 0xffff;
        }
        dst += len;
    }
    return out;
}

function readTableU32Column(child: any, nRows: number): Uint32Array {
    const out = new Uint32Array(nRows);
    if (!child?.data) return out;
    let dst = 0;
    for (const ch of child.data) {
        const len = Math.min(ch.length, nRows - dst);
        if (len <= 0) break;
        if (ch.values instanceof Uint32Array) {
            out.set(ch.values.subarray(0, len), dst);
        } else {
            for (let i = 0; i < len; i++) out[dst + i] = Number(ch.at(i) ?? 0) >>> 0;
        }
        dst += len;
    }
    return out;
}

function readTableF64Column(child: any, nRows: number): Float64Array {
    const out = new Float64Array(nRows);
    if (!child?.data) return out;
    let dst = 0;
    for (const ch of child.data) {
        const len = Math.min(ch.length, nRows - dst);
        if (len <= 0) break;
        const vals = ch.values;
        if (vals instanceof Float64Array || vals instanceof Float32Array) {
            for (let i = 0; i < len; i++) out[dst + i] = vals[i];
        } else {
            for (let i = 0; i < len; i++) out[dst + i] = Number(ch.at(i) ?? 0);
        }
        dst += len;
    }
    return out;
}

/**
 * Decodes an unsplit `.arrowtiles v0.2` `"area"` `(gridLane, sumLane)` piece pair into dense
 * `C × C` `(n: Uint32Array, sum: Float64Array)` arrays, honoring `sumTable.n` when present
 * (`SPEC.md §7.5.4–7.5.5`).
 */
export function parseAreaGridAndSumTables(
    gridPayload: ArrayBuffer | Uint8Array,
    sumPayload: ArrayBuffer | Uint8Array,
    gridLane: number,
    sumLane: number,
    cells: number,
    laneConfigs: ReadonlyArray<WorkerLaneConfig>,
    rawDecompressFn: (input: Uint8Array) => Uint8Array
): DecodedAreaGrid {
    const totalCells = cells * cells;
    const outN = new Uint32Array(totalCells);
    const outSum = new Float64Array(totalCells);

    const tables = parseLaneTablesFromPayloads(
        [gridPayload, sumPayload],
        [gridLane, sumLane],
        laneConfigs,
        rawDecompressFn
    );
    if (tables.length === 0) {
        return { cells, n: outN, sum: outSum, byteLength: outN.byteLength + outSum.byteLength };
    }
    if (tables.length !== 2) {
        throw new Error('ArrowTiles v0.2 area grid/sum piece pair is incomplete');
    }
    const gridTbl = tables[0];
    const sumTbl = tables[1];
    const nRows: number = gridTbl.numRows;
    if (sumTbl.numRows !== nRows) {
        throw new Error(
            `ArrowTiles v0.2 area sum row count (${sumTbl.numRows}) mismatches grid row count (${nRows})`
        );
    }
    const cellChild = gridTbl.getChild('cell');
    const gridNChild = gridTbl.getChild('n');
    const sumChild = sumTbl.getChild('sum');
    if (!cellChild || !gridNChild || !sumChild) {
        throw new Error("Invalid ArrowTiles v0.2 'area' piece schema (missing cell, n, or sum)");
    }
    const sumNChild = sumTbl.getChild('n');
    const cellIds = readTableU16Column(cellChild, nRows);
    const counts = readTableU32Column(sumNChild ?? gridNChild, nRows);
    const sums = readTableF64Column(sumChild, nRows);

    for (let i = 0; i < nRows; i++) {
        const c = cellIds[i];
        if (c >= totalCells) {
            throw new Error(`ArrowTiles v0.2 area cell index ${c} exceeds ${totalCells - 1}`);
        }
        outN[c] += counts[i];
        outSum[c] += sums[i];
    }
    return {
        cells,
        n: outN,
        sum: outSum,
        byteLength: outN.byteLength + outSum.byteLength,
    };
}

/**
 * Exact `SPEC.md §7.5.3` row-to-area-cell formula in IEEE-754 `Float64` safe integers
 * (`65535 * 2^28 = 1.759e13 < Number.MAX_SAFE_INTEGER = 9.007e15`).
 */
export function projectRowToAreaCell64(
    z: number,
    tx: number,
    ty: number,
    xU16: number,
    yU16: number,
    areaZ: number,
    cells: number
): { ax: number; ay: number; cx: number; cy: number; cell: number } {
    const q = 31 - Math.clz32(cells);
    const maskC = cells - 1;
    const e = areaZ + q - z;
    let gx: number;
    let gy: number;
    if (e < 0) {
        const div = 2 ** -e;
        gx = Math.floor(tx / div);
        gy = Math.floor(ty / div);
    } else {
        const twoPowE = 2 ** e;
        const maxInside = twoPowE - 1;
        gx = tx * twoPowE + Math.min(maxInside, Math.floor((xU16 * twoPowE) / 65535));
        gy = ty * twoPowE + Math.min(maxInside, Math.floor((yU16 * twoPowE) / 65535));
    }
    const cx = gx & maskC;
    const cy = gy & maskC;
    const ax = (gx - cx) / cells;
    const ay = (gy - cy) / cells;
    return { ax, ay, cx, cy, cell: (cy << q) | cx };
}

/**
 * Caps active on-screen `"area"` tile regions as a function of `cells` (`C`) so the active
 * working set never thrashes Worker 0's `16 MiB` (`256`-grid) decoded `"area"` LRU cache
 * (`C = 32` -> `160` tiles [`1.9 MiB`]; `C = 256` -> `10` tiles [`7.5 MiB`]).
 */
export function computeMaxAreaScreenTiles(cells: number): number {
    const safeCells = Number.isFinite(cells) && cells >= 2 ? Math.trunc(cells) : 32;
    const perGridEst = Math.max(12_288, safeCells * safeCells * 12);
    return Math.min(160, Math.max(8, Math.floor((8 * 1024 * 1024) / perGridEst)));
}

/**
 * Walks the `[0, 1]^2` spatial quadtree over `normBounds` (`SPEC.md §7.5`) and selects a
 * pairwise-disjoint cover of `"area"` tile regions/quadrants, stepping into a child quadrant's
 * deeper `"area"` grid ONLY when that child has a ready `"area"` piece, clearing leaf quadrants
 * whose points (and ancestors) are completely rendered, and retaining parent fallback quadrants
 * while deeper `"area"` pieces are still in flight or where a sparse unloaded leaf lacks its own grid.
 */
export function selectDisjointAreaRegions(params: {
    normBounds: { minU: number; maxU: number; minV: number; maxV: number };
    targetAreaZ: number;
    archiveMaxZoom: number;
    readyAreaKeys: ReadonlySet<string>;
    absentAreaKeys: ReadonlySet<string>;
    failedAreaKeys?: ReadonlySet<string>;
    renderedPointKeys: ReadonlySet<string>;
    knownEmptyPointKeys: ReadonlySet<string>;
    cells?: number;
    maxScreenTiles?: number;
}): {
    effectiveAreaZ: number;
    regions: AreaSubRegion[];
    distinctAreaTiles: AreaTileCoord[];
    neededTiles: AreaTileCoord[];
    fullyCovered: boolean;
    hasFailedUncovered: boolean;
} {
    const {
        normBounds,
        archiveMaxZoom,
        readyAreaKeys,
        absentAreaKeys,
        failedAreaKeys,
        renderedPointKeys,
        knownEmptyPointKeys,
    } = params;
    const minU = Math.max(0.0, normBounds.minU);
    const maxU = Math.min(1.0, normBounds.maxU);
    const minV = Math.max(0.0, normBounds.minV);
    const maxV = Math.min(1.0, normBounds.maxV);

    if (minU >= maxU || minV >= maxV) {
        return {
            effectiveAreaZ: 0,
            regions: [],
            distinctAreaTiles: [],
            neededTiles: [],
            fullyCovered: true,
            hasFailedUncovered: false,
        };
    }
    if (archiveMaxZoom <= 0) {
        const rootDone =
            renderedPointKeys.has('0/0/0') || knownEmptyPointKeys.has('0/0/0');
        return {
            effectiveAreaZ: 0,
            regions: [],
            distinctAreaTiles: [],
            neededTiles: [],
            fullyCovered: rootDone,
            hasFailedUncovered: false,
        };
    }

    const maxTilesCap =
        params.maxScreenTiles ?? computeMaxAreaScreenTiles(params.cells ?? 32);
    let effectiveAreaZ = Math.max(0, Math.min(archiveMaxZoom - 1, Math.trunc(params.targetAreaZ)));
    while (effectiveAreaZ > 0) {
        const nSide = 2 ** effectiveAreaZ;
        const tx0 = Math.max(0, Math.floor(minU * nSide));
        const tx1 = Math.min(nSide - 1, Math.floor(Math.min(0.999999999999, maxU) * nSide));
        const ty0 = Math.max(0, Math.floor(minV * nSide));
        const ty1 = Math.min(nSide - 1, Math.floor(Math.min(0.999999999999, maxV) * nSide));
        const est = Math.max(1, tx1 - tx0 + 1) * Math.max(1, ty1 - ty0 + 1);
        if (est <= maxTilesCap) break;
        effectiveAreaZ--;
    }

    const neededMap = new Map<string, AreaTileCoord>();
    const pushNeeded = (z: number, tx: number, ty: number, key: string) => {
        if (z < archiveMaxZoom && !neededMap.has(key)) {
            neededMap.set(key, { z, tx, ty, key });
        }
    };

    const isPointComplete = (key: string): boolean =>
        renderedPointKeys.has(key) || knownEmptyPointKeys.has(key);
    const isAreaAbsent = (z: number, key: string): boolean =>
        z >= archiveMaxZoom || absentAreaKeys.has(key);
    const isAreaReady = (z: number, key: string): boolean =>
        z < archiveMaxZoom && readyAreaKeys.has(key);
    const isAreaFailed = (key: string): boolean => Boolean(failedAreaKeys?.has(key));

    const intersectsNorm = (z: number, tx: number, ty: number): boolean => {
        const s = 0.5 ** z;
        return (tx + 1) * s > minU && tx * s < maxU && (ty + 1) * s > minV && ty * s < maxV;
    };

    const makeRegion = (
        z: number,
        tx: number,
        ty: number,
        key: string,
        qx0: number,
        qx1: number,
        qy0: number,
        qy1: number
    ): AreaSubRegion => {
        const s = 0.5 ** z;
        return {
            z,
            tx,
            ty,
            key,
            qx0,
            qx1,
            qy0,
            qy1,
            normX0: (tx + qx0) * s,
            normX1: (tx + qx1) * s,
            normY0: (ty + qy0) * s,
            normY1: (ty + qy1) * s,
            cellBaseIndex: 0,
        };
    };

    const emitFallbackQuadrants = (
        z: number,
        tx: number,
        ty: number,
        key: string,
        fb00: boolean,
        fb10: boolean,
        fb01: boolean,
        fb11: boolean
    ): AreaSubRegion[] => {
        if (fb00 && fb10 && fb01 && fb11) {
            return [makeRegion(z, tx, ty, key, 0, 1, 0, 1)];
        }
        if (fb00 && fb01 && !fb10 && !fb11) {
            return [makeRegion(z, tx, ty, key, 0, 0.5, 0, 1)];
        }
        if (fb10 && fb11 && !fb00 && !fb01) {
            return [makeRegion(z, tx, ty, key, 0.5, 1, 0, 1)];
        }
        const out: AreaSubRegion[] = [];
        if (fb00 && fb10) out.push(makeRegion(z, tx, ty, key, 0, 1, 0, 0.5));
        else if (fb00) out.push(makeRegion(z, tx, ty, key, 0, 0.5, 0, 0.5));
        else if (fb10) out.push(makeRegion(z, tx, ty, key, 0.5, 1, 0, 0.5));

        if (fb01 && fb11) out.push(makeRegion(z, tx, ty, key, 0, 1, 0.5, 1));
        else if (fb01) out.push(makeRegion(z, tx, ty, key, 0, 0.5, 0.5, 1));
        else if (fb11) out.push(makeRegion(z, tx, ty, key, 0.5, 1, 0.5, 1));
        return out;
    };

    type WalkStatus = 'nothing_hidden' | 'covered' | 'fallback';
    let rootUncoveredFallback = false;

    const walk = (
        z: number,
        tx: number,
        ty: number,
        ancComplete: boolean
    ): { status: WalkStatus; regions: AreaSubRegion[] } => {
        const key = `${z}/${tx}/${ty}`;
        const selfAndAncComplete = ancComplete && isPointComplete(key);
        const absent = isAreaAbsent(z, key);

        if (absent) {
            // SPEC.md §7.5.1: No rows exist below `z` in this branch.
            return selfAndAncComplete
                ? { status: 'nothing_hidden', regions: [] }
                : { status: 'fallback', regions: [] };
        }

        const ready = isAreaReady(z, key);
        if (!ready && !isAreaFailed(key) && z <= effectiveAreaZ) {
            pushNeeded(z, tx, ty, key);
        }

        const canInspectChildren =
            z < effectiveAreaZ || (selfAndAncComplete && z + 1 <= archiveMaxZoom);
        if (!canInspectChildren) {
            return ready
                ? { status: 'covered', regions: [makeRegion(z, tx, ty, key, 0, 1, 0, 1)] }
                : { status: 'fallback', regions: [] };
        }

        const qStatuses: (WalkStatus | 'offscreen')[] = ['offscreen', 'offscreen', 'offscreen', 'offscreen'];
        const childRegions: AreaSubRegion[] = [];
        for (let qy = 0; qy <= 1; qy++) {
            for (let qx = 0; qx <= 1; qx++) {
                const qi = qy * 2 + qx;
                const cx = tx * 2 + qx;
                const cy = ty * 2 + qy;
                if (!intersectsNorm(z + 1, cx, cy)) {
                    qStatuses[qi] = 'offscreen';
                    continue;
                }
                if (z < effectiveAreaZ) {
                    const sub = walk(z + 1, cx, cy, selfAndAncComplete);
                    qStatuses[qi] = sub.status;
                    for (let k = 0; k < sub.regions.length; k++) {
                        childRegions.push(sub.regions[k]);
                    }
                } else {
                    const cKey = `${z + 1}/${cx}/${cy}`;
                    if (
                        selfAndAncComplete &&
                        isPointComplete(cKey) &&
                        isAreaAbsent(z + 1, cKey)
                    ) {
                        qStatuses[qi] = 'nothing_hidden';
                    } else {
                        qStatuses[qi] = 'fallback';
                    }
                }
            }
        }

        let anyFallback = false;
        let anyCovered = false;
        for (let qi = 0; qi < 4; qi++) {
            if (qStatuses[qi] === 'fallback') anyFallback = true;
            else if (qStatuses[qi] === 'covered') anyCovered = true;
        }

        if (!anyFallback) {
            return {
                status: anyCovered ? 'covered' : 'nothing_hidden',
                regions: childRegions,
            };
        }

        if (ready) {
            const ownFallback = emitFallbackQuadrants(
                z,
                tx,
                ty,
                key,
                qStatuses[0] === 'fallback',
                qStatuses[1] === 'fallback',
                qStatuses[2] === 'fallback',
                qStatuses[3] === 'fallback'
            );
            return {
                status: 'covered',
                regions:
                    childRegions.length > 0
                        ? [...ownFallback, ...childRegions]
                        : ownFallback,
            };
        }

        // Parent `key` is not ready yet: at z > 0 discard partial child regions so an ancestor
        // fallback never overlaps a ready deeper grandchild; at root z === 0 keep any ready descendants.
        if (z === 0 && childRegions.length > 0) {
            rootUncoveredFallback = true;
            return { status: 'covered', regions: childRegions };
        }
        return { status: 'fallback', regions: [] };
    };

    const rootRes = intersectsNorm(0, 0, 0)
        ? walk(0, 0, 0, true)
        : { status: 'nothing_hidden' as WalkStatus, regions: [] as AreaSubRegion[] };

    const tileIndexByKey = new Map<string, number>();
    const distinctAreaTiles: AreaTileCoord[] = [];
    const cellsSq = 1; // caller multiplies or we store tileIdx; let's store exact cell offset when `cells` is passed, or `tileIndex`!
    void cellsSq;
    for (const reg of rootRes.regions) {
        let tIdx = tileIndexByKey.get(reg.key);
        if (tIdx === undefined) {
            tIdx = distinctAreaTiles.length;
            tileIndexByKey.set(reg.key, tIdx);
            distinctAreaTiles.push({ z: reg.z, tx: reg.tx, ty: reg.ty, key: reg.key });
        }
        reg.cellBaseIndex = tIdx;
    }

    const neededTiles = Array.from(neededMap.values()).sort(
        (a, b) => a.z - b.z || a.ty - b.ty || a.tx - b.tx
    );
    const fullyCovered =
        (rootRes.status === 'nothing_hidden' || rootRes.status === 'covered') &&
        !rootUncoveredFallback;
    const hasFailedUncovered =
        !fullyCovered &&
        neededTiles.length === 0 &&
        (failedAreaKeys?.size ?? 0) > 0;
    return {
        effectiveAreaZ,
        regions: rootRes.regions,
        distinctAreaTiles,
        neededTiles,
        fullyCovered,
        hasFailedUncovered,
    };
}

/**
 * Computes exact `Float64` pre-`colOrigins` residual `(remCount, remShiftedSum)` `vec2<f32>` cells
 * for `distinctAreaTiles` by subtracting all currently rendered (`slot.visible`) overlapping tiles
 * (`SPEC.md §7.5.3`, excluding `NaN`/null rows from both `n` and `sum`, clamping residual sum to `0`
 * whenever `n_rem <= 0`, and shifting `remMean - colOrigin` in `Float64` before `Float32` packing).
 */
export function computeAreaResidualCells(params: {
    cells: number;
    colName: string;
    colOrigin: number;
    distinctAreaTiles: ReadonlyArray<AreaTileCoord>;
    decodedGrids: ReadonlyMap<string, DecodedAreaGrid>;
    renderedTileKeys: ReadonlyArray<string>;
    tileRowsMap: ReadonlyMap<string, WorkerTileAreaRows>;
}): Float32Array {
    const {
        cells,
        colName,
        colOrigin,
        distinctAreaTiles,
        decodedGrids,
        renderedTileKeys,
        tileRowsMap,
    } = params;
    const M = distinctAreaTiles.length;
    const cellsSq = cells * cells;
    if (M === 0 || cellsSq <= 0) {
        return new Float32Array(0);
    }

    const q = 31 - Math.clz32(cells);
    const maskC = cells - 1;
    const invC = 1.0 / cells;
    const COORD_STRIDE = 2_097_152; // > 2^20 max tile coord, ay * 2^21 + ax fits well inside 2^53

    const byZoom = new Map<
        number,
        {
            map: Map<number, number>;
            minAx: number;
            maxAx: number;
            minAy: number;
            maxAy: number;
        }
    >();
    for (let t = 0; t < M; t++) {
        const dt = distinctAreaTiles[t];
        let bucket = byZoom.get(dt.z);
        if (!bucket) {
            bucket = {
                map: new Map(),
                minAx: dt.tx,
                maxAx: dt.tx,
                minAy: dt.ty,
                maxAy: dt.ty,
            };
            byZoom.set(dt.z, bucket);
        } else {
            if (dt.tx < bucket.minAx) bucket.minAx = dt.tx;
            if (dt.tx > bucket.maxAx) bucket.maxAx = dt.tx;
            if (dt.ty < bucket.minAy) bucket.minAy = dt.ty;
            if (dt.ty > bucket.maxAy) bucket.maxAy = dt.ty;
        }
        bucket.map.set(dt.ty * COORD_STRIDE + dt.tx, t);
    }

    const subN = new Uint32Array(M * cellsSq);
    const subSum = new Float64Array(M * cellsSq);

    for (let rIdx = 0; rIdx < renderedTileKeys.length; rIdx++) {
        const rKey = renderedTileKeys[rIdx];
        const rows = tileRowsMap.get(rKey);
        if (!rows || !rows.xyU32 || rows.numRows <= 0) continue;
        const colVals = rows.cols.get(colName);
        if (!colVals) continue;

        const { z, tx, ty, xyU32 } = rows;
        const nRows = Math.min(rows.numRows, xyU32.length, colVals.length);
        if (nRows <= 0) continue;

        for (const [areaZ, bucket] of byZoom.entries()) {
            const { map: zoomMap, minAx, maxAx, minAy, maxAy } = bucket;
            const e = areaZ + q - z;

            if (z >= areaZ) {
                const shift = 2 ** (z - areaZ);
                const targetAx = Math.floor(tx / shift);
                const targetAy = Math.floor(ty / shift);
                const singleTileIdx = zoomMap.get(targetAy * COORD_STRIDE + targetAx);
                if (singleTileIdx === undefined) continue;

                const cellBase = singleTileIdx * cellsSq;
                if (e < 0) {
                    const div = 2 ** -e;
                    const gx = Math.floor(tx / div);
                    const gy = Math.floor(ty / div);
                    const dst = cellBase + (((gy & maskC) << q) | (gx & maskC));
                    let cAdd = 0;
                    let sAdd = 0.0;
                    for (let i = 0; i < nRows; i++) {
                        const val = colVals[i];
                        if (!Number.isFinite(val)) continue;
                        cAdd++;
                        sAdd += val;
                    }
                    subN[dst] += cAdd;
                    subSum[dst] += sAdd;
                } else {
                    const twoPowE = 2 ** e;
                    const maxInside = twoPowE - 1;
                    const baseGx = tx * twoPowE;
                    const baseGy = ty * twoPowE;
                    for (let i = 0; i < nRows; i++) {
                        const val = colVals[i];
                        if (!Number.isFinite(val)) continue;
                        const xy = xyU32[i];
                        const u = xy & 0xffff;
                        const v = xy >>> 16;
                        const gx = baseGx + Math.min(maxInside, Math.floor((u * twoPowE) / 65535));
                        const gy = baseGy + Math.min(maxInside, Math.floor((v * twoPowE) / 65535));
                        const dst = cellBase + (((gy & maskC) << q) | (gx & maskC));
                        subN[dst] += 1;
                        subSum[dst] += val;
                    }
                }
                continue;
            }

            // Coarse ancestor (`z < areaZ`, so `e = areaZ + q - z > q >= 1`)
            const tileFactor = 2 ** (areaZ - z);
            const covMinAx = tx * tileFactor;
            const covMaxAx = covMinAx + tileFactor - 1;
            const covMinAy = ty * tileFactor;
            const covMaxAy = covMinAy + tileFactor - 1;
            if (
                covMaxAx < minAx ||
                covMinAx > maxAx ||
                covMaxAy < minAy ||
                covMinAy > maxAy
            ) {
                continue;
            }

            const twoPowE = 2 ** e;
            const maxInside = twoPowE - 1;
            const baseGx = tx * twoPowE;
            const baseGy = ty * twoPowE;
            for (let i = 0; i < nRows; i++) {
                const val = colVals[i];
                if (!Number.isFinite(val)) continue;
                const xy = xyU32[i];
                const u = xy & 0xffff;
                const gx = baseGx + Math.min(maxInside, Math.floor((u * twoPowE) / 65535));
                const cx = gx & maskC;
                const ax = (gx - cx) * invC;
                if (ax < minAx || ax > maxAx) continue;
                const v = xy >>> 16;
                const gy = baseGy + Math.min(maxInside, Math.floor((v * twoPowE) / 65535));
                const cy = gy & maskC;
                const ay = (gy - cy) * invC;
                if (ay < minAy || ay > maxAy) continue;
                const tIdx = zoomMap.get(ay * COORD_STRIDE + ax);
                if (tIdx === undefined) continue;
                const dst = tIdx * cellsSq + ((cy << q) | cx);
                subN[dst] += 1;
                subSum[dst] += val;
            }
        }
    }

    const outCells = new Float32Array(M * cellsSq * 2);
    const safeOrigin = Number.isFinite(colOrigin) ? colOrigin : 0.0;
    for (let t = 0; t < M; t++) {
        const grid = decodedGrids.get(distinctAreaTiles[t].key);
        if (!grid) continue;
        const baseCell = t * cellsSq;
        for (let c = 0; c < cellsSq; c++) {
            const idx = baseCell + c;
            const remN = grid.n[c] - subN[idx];
            if (remN <= 0) {
                outCells[idx * 2] = 0.0;
                outCells[idx * 2 + 1] = 0.0;
            } else {
                const remSum64 = grid.sum[c] - subSum[idx];
                const shiftedMean64 = remSum64 / remN - safeOrigin;
                outCells[idx * 2] = remN;
                outCells[idx * 2 + 1] = shiftedMean64 * remN;
            }
        }
    }
    return outCells;
}

// ============================================================================
// Step 2C — Format v0.2 §7.5.4 Split-Flux "area" Grid Decoding (Trap M-2 Guard),
// CSR-by-Cell Float64 Subtraction & Per-Bin Linear RGB Evaluation (0 B in dist/index.js)
// ============================================================================

export interface DecodedSplitAreaGrid {
    cells: number;
    hasColorWeight: boolean;
    /** Length `cells * cells + 1`; cell `c` owns slice `[cellOffsets[c] .. cellOffsets[c + 1])`. */
    cellOffsets: Uint32Array;
    /** Sorted unique `range: Int16` values within each cell's CSR slice. */
    binRanges: Int16Array;
    n: Uint32Array;
    flux: Float64Array;
    colorFlux: Float64Array;
    colorWeight: Float64Array;
    /** Exact integer count of non-missing colour rows per bin (`SPEC.md §7.5.5`, prevents `Float32` leftover division when `remCN <= 0`). */
    colorN?: Uint32Array;
    byteLength: number;
}

/**
 * Reads `range: Int16` while honoring Arrow validity bitmaps (`SPEC.md §7.2.6` Trap M-2:
 * writers zero null `Int16` slots before `delta-shuffle`, so `nullCount > 0` MUST check `validity`
 * so `NULL` never collides with `range === 0`).
 */
function readTableNullableI16Column(
    child: any,
    nRows: number
): { values: Int16Array; valid: Uint8Array | null } {
    const values = new Int16Array(nRows);
    if (!child?.data || nRows <= 0) return { values, valid: null };
    let valid: Uint8Array | null = null;
    let dst = 0;
    for (const ch of child.data) {
        const len = Math.min(ch.length, nRows - dst);
        if (len <= 0) break;
        if (ch.values instanceof Int16Array) {
            values.set(ch.values.subarray(0, len), dst);
        } else {
            for (let i = 0; i < len; i++) {
                values[dst + i] = (Number(ch.at(i) ?? 0) << 16) >> 16;
            }
        }
        if ((ch.nullCount ?? 0) > 0) {
            if (!valid) {
                valid = new Uint8Array(nRows);
                valid.fill(1, 0, dst);
            }
            const bm: Uint8Array | null | undefined = ch.validity;
            if (bm instanceof Uint8Array && bm.byteLength > 0) {
                const off = ch.offset ?? 0;
                for (let i = 0; i < len; i++) {
                    const bitIdx = off + i;
                    valid[dst + i] = (bm[bitIdx >> 3] >> (bitIdx & 7)) & 1;
                }
            } else {
                for (let i = 0; i < len; i++) {
                    const v = ch.at(i);
                    valid[dst + i] = v !== null && v !== undefined ? 1 : 0;
                }
            }
        } else if (valid) {
            valid.fill(1, dst, dst + len);
        }
        dst += len;
    }
    return { values, valid };
}

/**
 * Decodes a split `.arrowtiles v0.2` `"area"` piece tuple `(gridLane, fluxSumLane, optional colorFluxSumLane)`
 * into a compact CSR-by-cell `DecodedSplitAreaGrid` (`< 80 KiB` per `32×32` tile, arbitrary `Int16` ranges,
 * Trap M-2 null-`range` guard, and `SPEC.md §7.5.5` optional `weight` column fallback to `fluxSum.sum`).
 */
export function parseMode0SplitAreaTables(
    gridPayload: ArrayBuffer | Uint8Array,
    fluxPayload: ArrayBuffer | Uint8Array,
    colorFluxPayload: ArrayBuffer | Uint8Array | null,
    gridLane: number,
    fluxSumLane: number,
    colorFluxSumLane: number,
    cells: number,
    laneConfigs: ReadonlyArray<WorkerLaneConfig>,
    rawDecompressFn: (input: Uint8Array) => Uint8Array
): DecodedSplitAreaGrid {
    const totalCells = cells * cells;
    const hasColorLane = colorFluxSumLane >= 0 && colorFluxPayload !== null && colorFluxPayload.byteLength > 0;
    const payloads = hasColorLane
        ? [gridPayload, fluxPayload, colorFluxPayload!]
        : [gridPayload, fluxPayload];
    const laneIds = hasColorLane
        ? [gridLane, fluxSumLane, colorFluxSumLane]
        : [gridLane, fluxSumLane];

    const tables = parseLaneTablesFromPayloads(payloads, laneIds, laneConfigs, rawDecompressFn);
    if (tables.length === 0) {
        const emptyOffsets = new Uint32Array(totalCells + 1);
        return {
            cells,
            hasColorWeight: false,
            cellOffsets: emptyOffsets,
            binRanges: new Int16Array(0),
            n: new Uint32Array(0),
            flux: new Float64Array(0),
            colorFlux: new Float64Array(0),
            colorWeight: new Float64Array(0),
            byteLength: emptyOffsets.byteLength + 32,
        };
    }
    const wantTables = hasColorLane ? 3 : 2;
    if (tables.length !== wantTables) {
        throw new Error('ArrowTiles v0.2 split area piece tuple is incomplete');
    }

    const gridTbl = tables[0];
    const fluxTbl = tables[1];
    const colorTbl = hasColorLane ? tables[2] : null;
    const nRows: number = gridTbl.numRows;
    if (fluxTbl.numRows !== nRows || (colorTbl && colorTbl.numRows !== nRows)) {
        throw new Error('ArrowTiles v0.2 split area sum row count mismatches grid row count');
    }

    const rangeChild = gridTbl.getChild('range');
    const cellChild = gridTbl.getChild('cell');
    const gridNChild = gridTbl.getChild('n');
    const fluxSumChild = fluxTbl.getChild('sum');
    if (!cellChild || !gridNChild || !fluxSumChild) {
        throw new Error("Invalid ArrowTiles v0.2 split 'area' piece schema");
    }
    const fluxNChild = fluxTbl.getChild('n');
    const { values: rawRanges, valid: rangeValid } = rangeChild
        ? readTableNullableI16Column(rangeChild, nRows)
        : { values: new Int16Array(nRows), valid: null };
    const cellIds = readTableU16Column(cellChild, nRows);
    const counts = readTableU32Column(fluxNChild ?? gridNChild, nRows);
    const fluxSums = readTableF64Column(fluxSumChild, nRows);

    let colorSums: Float64Array | null = null;
    let colorWeights: Float64Array | null = null;
    let colorNs: Uint32Array | null = null;
    if (colorTbl) {
        const cSumChild = colorTbl.getChild('sum');
        if (!cSumChild) {
            throw new Error("Invalid ArrowTiles v0.2 weighted color 'area' sum schema");
        }
        colorSums = readTableF64Column(cSumChild, nRows);
        const cWeightChild = colorTbl.getChild('weight');
        // SPEC.md §7.5.5: When color column has 0 nulls in the piece, `weight` is omitted and equals `flux.sum`!
        colorWeights = cWeightChild ? readTableF64Column(cWeightChild, nRows) : fluxSums;
        const cNChild = colorTbl.getChild('n');
        colorNs = cNChild ? readTableU32Column(cNChild, nRows) : counts;
    }

    // Pass 1: count valid non-null `range` rows per cell
    const cellCounts = new Uint32Array(totalCells);
    for (let i = 0; i < nRows; i++) {
        if (rangeValid && rangeValid[i] === 0) continue;
        const c = cellIds[i];
        if (c >= totalCells) {
            throw new Error(`ArrowTiles v0.2 split area cell index ${c} exceeds ${totalCells - 1}`);
        }
        if (counts[i] > 0) cellCounts[c]++;
    }

    const rawOffsets = new Uint32Array(totalCells + 1);
    for (let c = 0; c < totalCells; c++) {
        rawOffsets[c + 1] = rawOffsets[c] + cellCounts[c];
    }
    const totalValid = rawOffsets[totalCells];
    const cursor = rawOffsets.slice(0, totalCells);

    const tmpR = new Int16Array(totalValid);
    const tmpN = new Uint32Array(totalValid);
    const tmpF = new Float64Array(totalValid);
    const tmpCF = new Float64Array(totalValid);
    const tmpCW = new Float64Array(totalValid);
    const tmpCN = new Uint32Array(colorNs ? totalValid : 0);

    for (let i = 0; i < nRows; i++) {
        if (rangeValid && rangeValid[i] === 0) continue;
        const cnt = counts[i];
        if (cnt === 0) continue;
        const c = cellIds[i];
        const dst = cursor[c]++;
        tmpR[dst] = rawRanges[i];
        tmpN[dst] = cnt;
        tmpF[dst] = fluxSums[i];
        if (colorSums && colorWeights && colorNs) {
            tmpCF[dst] = colorSums[i];
            tmpCW[dst] = colorWeights[i];
            tmpCN[dst] = colorNs[i];
        }
    }

    // Pass 2: insertion-sort each cell's tiny slice (`<= ~16` bins) by `range` and coalesce duplicates
    const cellOffsets = new Uint32Array(totalCells + 1);
    let outWrite = 0;
    for (let c = 0; c < totalCells; c++) {
        cellOffsets[c] = outWrite;
        const s0 = rawOffsets[c];
        const s1 = rawOffsets[c + 1];
        if (s0 >= s1) continue;

        for (let a = s0 + 1; a < s1; a++) {
            const kr = tmpR[a];
            const kn = tmpN[a];
            const kf = tmpF[a];
            const kcf = tmpCF[a];
            const kcw = tmpCW[a];
            const kcn = colorNs ? tmpCN[a] : 0;
            let b = a - 1;
            while (b >= s0 && tmpR[b] > kr) {
                tmpR[b + 1] = tmpR[b];
                tmpN[b + 1] = tmpN[b];
                tmpF[b + 1] = tmpF[b];
                tmpCF[b + 1] = tmpCF[b];
                tmpCW[b + 1] = tmpCW[b];
                if (colorNs) tmpCN[b + 1] = tmpCN[b];
                b--;
            }
            tmpR[b + 1] = kr;
            tmpN[b + 1] = kn;
            tmpF[b + 1] = kf;
            tmpCF[b + 1] = kcf;
            tmpCW[b + 1] = kcw;
            if (colorNs) tmpCN[b + 1] = kcn;
        }

        for (let a = s0; a < s1; a++) {
            if (outWrite > cellOffsets[c] && tmpR[outWrite - 1] === tmpR[a]) {
                tmpN[outWrite - 1] += tmpN[a];
                tmpF[outWrite - 1] += tmpF[a];
                tmpCF[outWrite - 1] += tmpCF[a];
                tmpCW[outWrite - 1] += tmpCW[a];
                if (colorNs) tmpCN[outWrite - 1] += tmpCN[a];
            } else {
                tmpR[outWrite] = tmpR[a];
                tmpN[outWrite] = tmpN[a];
                tmpF[outWrite] = tmpF[a];
                tmpCF[outWrite] = tmpCF[a];
                tmpCW[outWrite] = tmpCW[a];
                if (colorNs) tmpCN[outWrite] = tmpCN[a];
                outWrite++;
            }
        }
    }
    cellOffsets[totalCells] = outWrite;

    const binRanges = outWrite === totalValid ? tmpR : tmpR.slice(0, outWrite);
    const n = outWrite === totalValid ? tmpN : tmpN.slice(0, outWrite);
    const flux = outWrite === totalValid ? tmpF : tmpF.slice(0, outWrite);
    const colorFlux = outWrite === totalValid ? tmpCF : tmpCF.slice(0, outWrite);
    const colorWeight = outWrite === totalValid ? tmpCW : tmpCW.slice(0, outWrite);
    const colorN = colorNs
        ? outWrite === totalValid
            ? tmpCN
            : tmpCN.slice(0, outWrite)
        : undefined;
    const byteLength =
        cellOffsets.byteLength +
        binRanges.byteLength +
        n.byteLength +
        flux.byteLength +
        colorFlux.byteLength +
        colorWeight.byteLength +
        (colorN?.byteLength ?? 0);

    return {
        cells,
        hasColorWeight: Boolean(colorTbl),
        cellOffsets,
        binRanges,
        n,
        flux,
        colorFlux,
        colorWeight,
        ...(colorN ? { colorN } : {}),
        byteLength,
    };
}

function workerSmoothstep(e0: number, e1: number, x: number): number {
    const t = Math.max(0.0, Math.min(1.0, (x - e0) / Math.max(1e-12, e1 - e0)));
    return t * t * (3.0 - 2.0 * t);
}

const BUILTIN_RAMP5_STOPS: Record<string, readonly [number, number, number][]> = {
    viridis: [
        [0.267, 0.005, 0.329],
        [0.23, 0.322, 0.546],
        [0.128, 0.567, 0.551],
        [0.369, 0.789, 0.383],
        [0.993, 0.906, 0.144],
    ],
    plasma: [
        [0.05, 0.03, 0.528],
        [0.494, 0.012, 0.658],
        [0.798, 0.28, 0.47],
        [0.973, 0.58, 0.254],
        [0.94, 0.975, 0.131],
    ],
    magma: [
        [0.001, 0.0, 0.014],
        [0.316, 0.071, 0.485],
        [0.716, 0.215, 0.475],
        [0.987, 0.535, 0.382],
        [0.987, 0.991, 0.75],
    ],
    inferno: [
        [0.001, 0.0, 0.014],
        [0.341, 0.062, 0.429],
        [0.735, 0.216, 0.33],
        [0.978, 0.557, 0.035],
        [0.988, 0.998, 0.645],
    ],
    rdbu: [
        [0.035, 0.188, 0.42],
        [0.259, 0.573, 0.776],
        [0.965, 0.965, 0.965],
        [0.937, 0.396, 0.282],
        [0.502, 0.0, 0.149],
    ],
    coolwarm: [
        [0.23, 0.299, 0.754],
        [0.553, 0.69, 0.996],
        [0.865, 0.865, 0.865],
        [0.957, 0.604, 0.482],
        [0.706, 0.016, 0.15],
    ],
    jet: [
        [0.05, 0.05, 0.65],
        [0.0, 0.65, 0.95],
        [0.35, 0.9, 0.35],
        [0.98, 0.75, 0.05],
        [0.8, 0.05, 0.05],
    ],
};

/**
 * Evaluates the active `ComputeRasterizer` color ramp (`[0..1]` -> `[r, g, b]` in `[0..1]^3`)
 * matching `sharedColormapWGSL` bit-for-bit across all 8 built-in scales and custom `0xRRGGBB` stops.
 */
export function evaluateWorkerColorRampRgb(
    rawT: number,
    colorScale: string | ReadonlyArray<number>
): [number, number, number] {
    const t = Math.max(0.0, Math.min(1.0, rawT));
    if (Array.isArray(colorScale) && colorScale.length >= 2) {
        const nStops = Math.min(colorScale.length, 16);
        const scaled = t * (nStops - 1);
        const idx0 = Math.min(Math.floor(scaled), nStops - 2);
        const idx1 = idx0 + 1;
        const localT = workerSmoothstep(0.0, 1.0, scaled - idx0);
        const h0 = colorScale[idx0] >>> 0;
        const h1 = colorScale[idx1] >>> 0;
        const r0 = ((h0 >>> 16) & 255) / 255.0;
        const g0 = ((h0 >>> 8) & 255) / 255.0;
        const b0 = (h0 & 255) / 255.0;
        const r1 = ((h1 >>> 16) & 255) / 255.0;
        const g1 = ((h1 >>> 8) & 255) / 255.0;
        const b1 = (h1 & 255) / 255.0;
        return [r0 + (r1 - r0) * localT, g0 + (g1 - g0) * localT, b0 + (b1 - b0) * localT];
    }
    if (colorScale === 'turbo') {
        const x = t;
        const x2 = x * x;
        const x3 = x2 * x;
        const x4 = x2 * x2;
        const x5 = x3 * x2;
        const r = Math.max(
            0.0,
            Math.min(
                1.0,
                0.13572138 +
                    4.6153926 * x -
                    42.66032258 * x2 +
                    132.13108234 * x3 -
                    152.94239396 * x4 +
                    59.28637943 * x5
            )
        );
        const g = Math.max(
            0.0,
            Math.min(
                1.0,
                0.09140261 +
                    2.19418839 * x +
                    4.84296658 * x2 -
                    14.18503333 * x3 +
                    4.27729857 * x4 +
                    2.82956604 * x5
            )
        );
        const b = Math.max(
            0.0,
            Math.min(
                1.0,
                0.1066733 +
                    12.64194608 * x -
                    60.58204836 * x2 +
                    110.36276771 * x3 -
                    89.90310912 * x4 +
                    27.34824973 * x5
            )
        );
        return [r, g, b];
    }
    const stops =
        (typeof colorScale === 'string' && BUILTIN_RAMP5_STOPS[colorScale]) ||
        BUILTIN_RAMP5_STOPS.viridis;
    const w1 = workerSmoothstep(0.0, 0.25, t);
    const w2 = workerSmoothstep(0.25, 0.5, t);
    const w3 = workerSmoothstep(0.5, 0.75, t);
    const w4 = workerSmoothstep(0.75, 1.0, t);
    let r = stops[0][0] + (stops[1][0] - stops[0][0]) * w1;
    let g = stops[0][1] + (stops[1][1] - stops[0][1]) * w1;
    let b = stops[0][2] + (stops[1][2] - stops[0][2]) * w1;
    r += (stops[2][0] - r) * w2;
    g += (stops[2][1] - g) * w2;
    b += (stops[2][2] - b) * w2;
    r += (stops[3][0] - r) * w3;
    g += (stops[3][1] - g) * w3;
    b += (stops[3][2] - b) * w3;
    r += (stops[4][0] - r) * w4;
    g += (stops[4][1] - g) * w4;
    b += (stops[4][2] - b) * w4;
    return [r, g, b];
}

export function srgbChannelToLinear(v: number): number {
    if (v <= 0.04045) return Math.max(0.0, v / 12.92);
    return ((v + 0.055) / 1.055) ** 2.4;
}

/**
 * Decodes an `"area"` grid lane (and optional unweighted color sum lane) into a 1-bin-per-cell
 * `DecodedSplitAreaGrid` where every row has unit weight (`1`), preserving total `grid.n` counts
 * even when the optional color column contains `NULL`s (`sum.n < grid.n`, `SPEC.md §7.5.5`).
 */
export function parseCount1AreaTables(
    gridPayload: ArrayBuffer | Uint8Array,
    colorSumPayload: ArrayBuffer | Uint8Array | null,
    gridLane: number,
    colorSumLane: number,
    cells: number,
    laneConfigs: ReadonlyArray<WorkerLaneConfig>,
    rawDecompressFn: (input: Uint8Array) => Uint8Array
): DecodedSplitAreaGrid {
    const totalCells = cells * cells;
    const hasColor = colorSumLane >= 0 && colorSumPayload !== null && colorSumPayload.byteLength > 0;
    const tables = parseLaneTablesFromPayloads(
        hasColor ? [gridPayload, colorSumPayload!] : [gridPayload],
        hasColor ? [gridLane, colorSumLane] : [gridLane],
        laneConfigs,
        rawDecompressFn
    );
    if (tables.length === 0) {
        const emptyOffsets = new Uint32Array(totalCells + 1);
        return {
            cells,
            hasColorWeight: false,
            cellOffsets: emptyOffsets,
            binRanges: new Int16Array(0),
            n: new Uint32Array(0),
            flux: new Float64Array(0),
            colorFlux: new Float64Array(0),
            colorWeight: new Float64Array(0),
            byteLength: emptyOffsets.byteLength + 32,
        };
    }
    if (tables.length !== (hasColor ? 2 : 1)) {
        throw new Error('ArrowTiles v0.2 count-1 area piece tuple is incomplete');
    }
    const gridTbl = tables[0];
    const sumTbl = hasColor ? tables[1] : null;
    const nRows: number = gridTbl.numRows;
    if (sumTbl && sumTbl.numRows !== nRows) {
        throw new Error('ArrowTiles v0.2 count-1 area sum row count mismatches grid row count');
    }
    const cellChild = gridTbl.getChild('cell');
    const gridNChild = gridTbl.getChild('n');
    if (!cellChild || !gridNChild) {
        throw new Error("Invalid ArrowTiles v0.2 'area' grid piece schema");
    }
    const cellIds = readTableU16Column(cellChild, nRows);
    const gridCounts = readTableU32Column(gridNChild, nRows);

    const cellN = new Uint32Array(totalCells);
    const cellColorSum = hasColor ? new Float64Array(totalCells) : null;
    const cellColorWeight = hasColor ? new Float64Array(totalCells) : null;
    let rawColorSums: Float64Array | null = null;
    let rawColorCounts: Uint32Array | null = null;
    if (sumTbl) {
        const sumChild = sumTbl.getChild('sum');
        if (!sumChild) {
            throw new Error("Invalid ArrowTiles v0.2 'area' sum piece schema");
        }
        rawColorSums = readTableF64Column(sumChild, nRows);
        const sumNChild = sumTbl.getChild('n');
        rawColorCounts = sumNChild ? readTableU32Column(sumNChild, nRows) : gridCounts;
    }

    for (let i = 0; i < nRows; i++) {
        const c = cellIds[i];
        if (c >= totalCells) {
            throw new Error(`ArrowTiles v0.2 area cell index ${c} exceeds ${totalCells - 1}`);
        }
        cellN[c] += gridCounts[i];
        if (cellColorSum && cellColorWeight && rawColorSums && rawColorCounts) {
            cellColorSum[c] += rawColorSums[i];
            cellColorWeight[c] += rawColorCounts[i];
        }
    }

    const cellOffsets = new Uint32Array(totalCells + 1);
    let nnz = 0;
    for (let c = 0; c < totalCells; c++) {
        cellOffsets[c] = nnz;
        if (cellN[c] > 0) nnz++;
    }
    cellOffsets[totalCells] = nnz;

    const n = new Uint32Array(nnz);
    const flux = new Float64Array(nnz);
    const colorFlux = new Float64Array(hasColor ? nnz : 0);
    const colorWeight = new Float64Array(hasColor ? nnz : 0);
    const colorN = hasColor ? new Uint32Array(nnz) : undefined;
    let wIdx = 0;
    for (let c = 0; c < totalCells; c++) {
        const cnt = cellN[c];
        if (cnt === 0) continue;
        n[wIdx] = cnt;
        flux[wIdx] = cnt;
        if (cellColorSum && cellColorWeight && colorN) {
            colorFlux[wIdx] = cellColorSum[c];
            colorWeight[wIdx] = cellColorWeight[c];
            colorN[wIdx] = Math.round(cellColorWeight[c]);
        }
        wIdx++;
    }

    return {
        cells,
        hasColorWeight: hasColor,
        cellOffsets,
        binRanges: new Int16Array(nnz),
        n,
        flux,
        colorFlux,
        colorWeight,
        ...(colorN ? { colorN } : {}),
        byteLength:
            cellOffsets.byteLength +
            nnz * 14 +
            colorFlux.byteLength +
            colorWeight.byteLength +
            (colorN?.byteLength ?? 0),
    };
}

export interface Mode0SplitFluxEvalParams {
    cells: number;
    splitColumn: string;
    splitStep: number;
    pow10: number;
    gainMode?: false | 'tile' | 'local';
    gainRegions?: ReadonlyArray<{
        cellBaseIndex: number;
        qx0: number;
        qx1: number;
        qy0: number;
        qy1: number;
    }>;
    linearPalette?: boolean;
    isCategoricalColor?: boolean;
    hasColorField?: boolean;
    colorColumn: string;
    colorMin: number;
    colorMax: number;
    invertColorScale: boolean;
    colorScale: string | ReadonlyArray<number>;
    brightCompression: boolean;
    cap: number;
    g: number;
    ex: number;
    baseSigma: number;
    deepSigmaAdd: number;
    brightGrow?: number;
    maxSigma?: number;
    distinctAreaTiles: ReadonlyArray<AreaTileCoord>;
    decodedGrids: ReadonlyMap<string, DecodedSplitAreaGrid>;
    renderedTileKeys: ReadonlyArray<string>;
    tileRowsMap: ReadonlyMap<string, WorkerTileAreaRows>;
}

/**
 * Subtracts all rendered (`slot.visible`) overlapping tiles from `distinctAreaTiles`'s CSR split-flux
 * bins in IEEE-754 `Float64` (`SPEC.md §7.5.3–7.5.4`), clamps residual sums to `0` whenever `remN <= 0`,
 * evaluates per-bin linear RGB flux with the active `OpticalFluxModel` & color ramp, and outputs
 * `M * C * C * 4` `Float32Array` (`[linR, linG, linB, cellFlux | remCount]`) cells.
 */
export function computeMode0SplitAreaCells(params: Mode0SplitFluxEvalParams): Float32Array {
    const {
        cells,
        splitColumn,
        splitStep,
        pow10,
        colorColumn,
        colorMin,
        colorMax,
        invertColorScale,
        colorScale,
        brightCompression,
        cap,
        g,
        ex,
        baseSigma,
        deepSigmaAdd,
        brightGrow,
        maxSigma,
        distinctAreaTiles,
        decodedGrids,
        renderedTileKeys,
        tileRowsMap,
    } = params;

    const M = distinctAreaTiles.length;
    const cellsSq = cells * cells;
    if (M === 0 || cellsSq <= 0) {
        return new Float32Array(0);
    }

    const q = 31 - Math.clz32(cells);
    const maskC = cells - 1;
    const invC = 1.0 / cells;
    const invStep = splitStep > 0 ? 1.0 / splitStep : 0.0;
    const COORD_STRIDE = 2_097_152;

    // Allocate per-tile subtraction arrays sized strictly to each decoded grid's CSR `nnz`!
    const subByTile: ({
        grid: DecodedSplitAreaGrid;
        subN: Uint32Array;
        subF: Float64Array;
        subCF: Float64Array;
        subCW: Float64Array;
        subCN: Uint32Array;
    } | null)[] = new Array(M).fill(null);

    const byZoom = new Map<
        number,
        {
            map: Map<number, number>;
            minAx: number;
            maxAx: number;
            minAy: number;
            maxAy: number;
        }
    >();

    for (let t = 0; t < M; t++) {
        const dt = distinctAreaTiles[t];
        const grid = decodedGrids.get(dt.key);
        if (!grid || grid.binRanges.length === 0) continue;
        const nnz = grid.binRanges.length;
        subByTile[t] = {
            grid,
            subN: new Uint32Array(nnz),
            subF: new Float64Array(nnz),
            subCF: grid.hasColorWeight ? new Float64Array(nnz) : new Float64Array(0),
            subCW: grid.hasColorWeight ? new Float64Array(nnz) : new Float64Array(0),
            subCN: grid.hasColorWeight ? new Uint32Array(nnz) : new Uint32Array(0),
        };
        let bucket = byZoom.get(dt.z);
        if (!bucket) {
            bucket = {
                map: new Map(),
                minAx: dt.tx,
                maxAx: dt.tx,
                minAy: dt.ty,
                maxAy: dt.ty,
            };
            byZoom.set(dt.z, bucket);
        } else {
            if (dt.tx < bucket.minAx) bucket.minAx = dt.tx;
            if (dt.tx > bucket.maxAx) bucket.maxAx = dt.tx;
            if (dt.ty < bucket.minAy) bucket.minAy = dt.ty;
            if (dt.ty > bucket.maxAy) bucket.maxAy = dt.ty;
        }
        bucket.map.set(dt.ty * COORD_STRIDE + dt.tx, t);
    }

    const addRowToTileCell = (
        tIdx: number,
        cellIdx: number,
        rBin: number,
        fVal: number,
        hasColor: boolean,
        cVal: number
    ) => {
        const st = subByTile[tIdx];
        if (!st) return;
        const { grid, subN, subF, subCF, subCW, subCN } = st;
        const k0 = grid.cellOffsets[cellIdx];
        const k1 = grid.cellOffsets[cellIdx + 1];
        for (let k = k0; k < k1; k++) {
            const br = grid.binRanges[k];
            if (br === rBin) {
                subN[k] += 1;
                subF[k] += fVal;
                if (grid.hasColorWeight && hasColor) {
                    subCF[k] += fVal * cVal;
                    subCW[k] += fVal;
                    subCN[k] += 1;
                }
                return;
            }
            if (br > rBin) return;
        }
    };

    for (let rIdx = 0; rIdx < renderedTileKeys.length; rIdx++) {
        const rKey = renderedTileKeys[rIdx];
        const rows = tileRowsMap.get(rKey);
        if (!rows || !rows.xyU32 || rows.numRows <= 0) continue;
        const sizeVals = splitColumn ? (rows.cols.get(splitColumn) ?? null) : null;
        if (splitColumn && !sizeVals) continue;
        const colorVals = colorColumn ? (rows.cols.get(colorColumn) ?? null) : null;

        const { z, tx, ty, xyU32 } = rows;
        const nRows = sizeVals
            ? Math.min(rows.numRows, xyU32.length, sizeVals.length)
            : Math.min(rows.numRows, xyU32.length);
        if (nRows <= 0) continue;

        for (const [areaZ, bucket] of byZoom.entries()) {
            const { map: zoomMap, minAx, maxAx, minAy, maxAy } = bucket;
            const e = areaZ + q - z;

            if (z >= areaZ) {
                const shift = 2 ** (z - areaZ);
                const targetAx = Math.floor(tx / shift);
                const targetAy = Math.floor(ty / shift);
                const singleTileIdx = zoomMap.get(targetAy * COORD_STRIDE + targetAx);
                if (singleTileIdx === undefined || !subByTile[singleTileIdx]) continue;

                if (e < 0) {
                    const div = 2 ** -e;
                    const gx = Math.floor(tx / div);
                    const gy = Math.floor(ty / div);
                    const cellIdx = ((gy & maskC) << q) | (gx & maskC);
                    for (let i = 0; i < nRows; i++) {
                        const sv = sizeVals ? sizeVals[i] : 1.0;
                        if (!Number.isFinite(sv)) continue;
                        const rBin = invStep > 0 ? Math.floor(sv * invStep) : 0;
                        const fVal = pow10 === 0 ? sv : 10.0 ** (pow10 * sv);
                        const cv = colorVals && i < colorVals.length ? colorVals[i] : NaN;
                        addRowToTileCell(
                            singleTileIdx,
                            cellIdx,
                            rBin,
                            fVal,
                            Number.isFinite(cv),
                            cv
                        );
                    }
                } else {
                    const twoPowE = 2 ** e;
                    const maxInside = twoPowE - 1;
                    const baseGx = tx * twoPowE;
                    const baseGy = ty * twoPowE;
                    for (let i = 0; i < nRows; i++) {
                        const sv = sizeVals ? sizeVals[i] : 1.0;
                        if (!Number.isFinite(sv)) continue;
                        const xy = xyU32[i];
                        const u = xy & 0xffff;
                        const v = xy >>> 16;
                        const gx = baseGx + Math.min(maxInside, Math.floor((u * twoPowE) / 65535));
                        const gy = baseGy + Math.min(maxInside, Math.floor((v * twoPowE) / 65535));
                        const cellIdx = ((gy & maskC) << q) | (gx & maskC);
                        const rBin = invStep > 0 ? Math.floor(sv * invStep) : 0;
                        const fVal = pow10 === 0 ? sv : 10.0 ** (pow10 * sv);
                        const cv = colorVals && i < colorVals.length ? colorVals[i] : NaN;
                        addRowToTileCell(
                            singleTileIdx,
                            cellIdx,
                            rBin,
                            fVal,
                            Number.isFinite(cv),
                            cv
                        );
                    }
                }
                continue;
            }

            // Coarse ancestor (`z < areaZ`, `e > q >= 1`)
            const tileFactor = 2 ** (areaZ - z);
            const covMinAx = tx * tileFactor;
            const covMaxAx = covMinAx + tileFactor - 1;
            const covMinAy = ty * tileFactor;
            const covMaxAy = covMinAy + tileFactor - 1;
            if (
                covMaxAx < minAx ||
                covMinAx > maxAx ||
                covMaxAy < minAy ||
                covMinAy > maxAy
            ) {
                continue;
            }

            const twoPowE = 2 ** e;
            const maxInside = twoPowE - 1;
            const baseGx = tx * twoPowE;
            const baseGy = ty * twoPowE;
            for (let i = 0; i < nRows; i++) {
                const sv = sizeVals ? sizeVals[i] : 1.0;
                if (!Number.isFinite(sv)) continue;
                const xy = xyU32[i];
                const u = xy & 0xffff;
                const gx = baseGx + Math.min(maxInside, Math.floor((u * twoPowE) / 65535));
                const cx = gx & maskC;
                const ax = (gx - cx) * invC;
                if (ax < minAx || ax > maxAx) continue;
                const v = xy >>> 16;
                const gy = baseGy + Math.min(maxInside, Math.floor((v * twoPowE) / 65535));
                const cy = gy & maskC;
                const ay = (gy - cy) * invC;
                if (ay < minAy || ay > maxAy) continue;
                const tIdx = zoomMap.get(ay * COORD_STRIDE + ax);
                if (tIdx === undefined || !subByTile[tIdx]) continue;
                const cellIdx = (cy << q) | cx;
                const rBin = invStep > 0 ? Math.floor(sv * invStep) : 0;
                const fVal = pow10 === 0 ? sv : 10.0 ** (pow10 * sv);
                const cv = colorVals && i < colorVals.length ? colorVals[i] : NaN;
                addRowToTileCell(tIdx, cellIdx, rBin, fVal, Number.isFinite(cv), cv);
            }
        }
    }

    const outCells = new Float32Array(M * cellsSq * 4);
    if (params.gainMode && params.gainRegions) {
        for (const reg of params.gainRegions) {
            const st = subByTile[reg.cellBaseIndex];
            if (!st) continue;
            const x0 = Math.max(0, Math.min(cells, Math.round(reg.qx0 * cells)));
            const x1 = Math.max(x0, Math.min(cells, Math.round(reg.qx1 * cells)));
            const y0 = Math.max(0, Math.min(cells, Math.round(reg.qy0 * cells)));
            const y1 = Math.max(y0, Math.min(cells, Math.round(reg.qy1 * cells)));
            if (x1 <= x0 || y1 <= y0) continue;
            let all = 0;
            let loaded = 0;
            let loadedN = 0;
            for (let y = y0; y < y1; y++) {
                const kStart = st.grid.cellOffsets[y * cells + x0];
                const kEnd = st.grid.cellOffsets[y * cells + x1];
                for (let k = kStart; k < kEnd; k++) {
                    all += st.grid.flux[k];
                    loaded += st.subF[k];
                    loadedN += st.subN[k];
                }
            }
            const gain = loaded > 0 ? Math.max(1.0, all / loaded) : 1.0;
            if (params.gainMode === 'local') {
                const w = x1 - x0;
                const h = y1 - y0;
                const allCell = new Float64Array(w * h);
                const ldCell = new Float64Array(w * h);
                for (let y = 0; y < h; y++) {
                    for (let x = 0; x < w; x++) {
                        const c = (y0 + y) * cells + x0 + x;
                        for (let k = st.grid.cellOffsets[c]; k < st.grid.cellOffsets[c + 1]; k++) {
                            allCell[y * w + x] += st.grid.flux[k];
                            ldCell[y * w + x] += st.subF[k];
                        }
                    }
                }
                const meanRowWeight = loadedN > 0 && loaded > 0 ? loaded / loadedN : 1.0;
                const priorWeight = 20.0 * meanRowWeight;
                const cellGain = new Float64Array(w * h);
                let scaledSum = 0.0;
                const R = 2;
                for (let y = 0; y < h; y++) {
                    const j0 = Math.max(0, y - R);
                    const j1 = Math.min(h - 1, y + R);
                    for (let x = 0; x < w; x++) {
                        const i0 = Math.max(0, x - R);
                        const i1 = Math.min(w - 1, x + R);
                        let winAll = 0.0;
                        let winLd = 0.0;
                        for (let j = j0; j <= j1; j++) {
                            for (let i = i0; i <= i1; i++) {
                                winAll += allCell[j * w + i];
                                winLd += ldCell[j * w + i];
                            }
                        }
                        const gLocal = (winAll + priorWeight * gain) / (winLd + priorWeight);
                        const gClamped = Math.max(1.0, gLocal);
                        cellGain[y * w + x] = gClamped;
                        scaledSum += gClamped * ldCell[y * w + x];
                    }
                }
                const exactTotalFix = scaledSum > 0 ? all / scaledSum : 1.0;
                for (let y = 0; y < h; y++) {
                    for (let x = 0; x < w; x++) {
                        const o = (reg.cellBaseIndex * cellsSq + (y0 + y) * cells + x0 + x) * 4;
                        outCells[o] = cellGain[y * w + x] * exactTotalFix;
                        outCells[o + 3] = -1.0;
                    }
                }
                continue;
            }
            for (let y = y0; y < y1; y++) {
                for (let x = x0; x < x1; x++) {
                    const o = (reg.cellBaseIndex * cellsSq + y * cells + x) * 4;
                    outCells[o] = gain;
                    outCells[o + 3] = -1.0;
                }
            }
        }
        return outCells;
    }

    const useLinPal = Boolean(params.linearPalette);
    const useNumericScalePos = useLinPal && !params.isCategoricalColor;
    const invKneeFlux = 1.0 / Math.max(1e-300, pow10 === 0 ? cap : 10.0 ** (pow10 * cap));
    const safeS0 = Math.max(0.2, baseSigma);
    const safeMaxSig = Math.max(safeS0, maxSigma ?? 4.0);
    const baseSigG = Math.min(safeS0 + Math.max(0.0, deepSigmaAdd) * g, safeMaxSig);
    const baseAmpScale = (baseSigG / safeS0) ** 2;
    const growG = Math.max(0.0, brightGrow ?? 0.0) * g;
    const invAbsPow10 = 1.0 / Math.max(1e-9, Math.abs(pow10));
    const rawCSpan = colorMax - colorMin;
    const cSpan = Math.abs(rawCSpan) < 1e-6 ? 1e-6 : rawCSpan;
    const neutralColor = 0.5 * (colorMin + colorMax);

    for (let t = 0; t < M; t++) {
        const st = subByTile[t];
        if (!st) continue;
        const { grid, subN, subF, subCF, subCW, subCN } = st;
        const baseCell = t * cellsSq;
        for (let c = 0; c < cellsSq; c++) {
            const k0 = grid.cellOffsets[c];
            const k1 = grid.cellOffsets[c + 1];
            if (k0 >= k1) continue;
            let cellC0 = 0.0;
            let cellC1 = 0.0;
            let cellC2 = 0.0;
            let cellFlux = 0.0;
            let cellCount = 0;
            for (let k = k0; k < k1; k++) {
                const remN = grid.n[k] - subN[k];
                if (remN <= 0) continue;
                const remF = grid.flux[k] - subF[k];
                if (!(remF > 0.0)) continue;
                const fRatio = (remF / remN) * invKneeFlux;
                let binAmp = baseAmpScale;
                if (growG > 0.0 && fRatio > 1.0) {
                    const brightExcess = Math.log10(fRatio) * invAbsPow10;
                    const rawSig = Math.min(baseSigG + growG * brightExcess, safeMaxSig);
                    binAmp = (rawSig / safeS0) ** 2;
                }
                const fDisp = brightCompression && fRatio > 1.0 ? fRatio ** ex : fRatio;
                const binFlux = remN * fDisp * binAmp;
                cellFlux += binFlux;
                cellCount += remN;
                const remCN = grid.hasColorWeight
                    ? grid.colorN
                        ? grid.colorN[k] - subCN[k]
                        : remN
                    : remN;
                if (useNumericScalePos) {
                    if (grid.hasColorWeight) {
                        const remCW = grid.colorWeight[k] - subCW[k];
                        if (remCN > 0 && remCW > 0.0) {
                            const cBar = (grid.colorFlux[k] - subCF[k]) / remCW;
                            let tCol = Math.max(0.0, Math.min(1.0, (cBar - colorMin) / cSpan));
                            if (invertColorScale) tCol = 1.0 - tCol;
                            const coloredBinFlux =
                                binFlux * Math.min(1.0, Math.max(0.0, remCW / remF));
                            cellC0 += coloredBinFlux * tCol;
                            cellC1 += coloredBinFlux;
                        }
                    } else {
                        const cBar = params.hasColorField === false ? 0.0 : neutralColor;
                        let tCol = Math.max(0.0, Math.min(1.0, (cBar - colorMin) / cSpan));
                        if (invertColorScale) tCol = 1.0 - tCol;
                        cellC0 += binFlux * tCol;
                        cellC1 += binFlux;
                    }
                } else {
                    let cBar = neutralColor;
                    if (grid.hasColorWeight) {
                        const remCW = grid.colorWeight[k] - subCW[k];
                        if (remCN > 0 && remCW > 0.0) {
                            cBar = (grid.colorFlux[k] - subCF[k]) / remCW;
                        }
                    }
                    let tCol = Math.max(0.0, Math.min(1.0, (cBar - colorMin) / cSpan));
                    if (invertColorScale) tCol = 1.0 - tCol;
                    let [cr, cg, cb] = evaluateWorkerColorRampRgb(tCol, colorScale);
                    if (useLinPal) {
                        cr = srgbChannelToLinear(cr);
                        cg = srgbChannelToLinear(cg);
                        cb = srgbChannelToLinear(cb);
                    }
                    cellC0 += binFlux * cr;
                    cellC1 += binFlux * cg;
                    cellC2 += binFlux * cb;
                }
            }
            if (cellCount > 0) {
                const o = (baseCell + c) * 4;
                outCells[o] = cellC0;
                outCells[o + 1] = cellC1;
                outCells[o + 2] = cellC2;
                outCells[o + 3] = useLinPal ? cellFlux : cellCount;
            }
        }
    }

    return outCells;
}
