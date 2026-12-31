import { Type } from '@uwdata/flechette';
import { MAX_SAFE_BIGINT, tableNegDecimalMultipliers } from './ipcUnpack.ts';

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

export function buildChunkDictRemap(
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
