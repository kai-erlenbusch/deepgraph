import { parseLaneTablesFromPayloads, type WorkerLaneConfig } from './ipcUnpack.ts';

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
    const cSpan = Math.abs(rawCSpan) < 1e-30 ? 1e-30 : rawCSpan;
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
