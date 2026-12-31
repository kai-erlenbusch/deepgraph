import { Type } from '@uwdata/flechette';
import { parseLaneTablesFromPayloads, type WorkerLaneConfig } from './ipcUnpack.ts';
import { buildChunkDictRemap } from './tileColumns.ts';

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
