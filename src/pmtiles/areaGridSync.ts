import { zxyToTileId } from 'pmtiles';
import { isConstantColorScale } from '../core/areaDensityPlan.ts';
import type { PMTilesClient } from '../PMTilesClient.ts';
import type {
    AreaSubRegion,
    AreaTileCoord,
    ExtractedAreaColumnBuffer,
} from '../workerCodec.ts';
import {
    BASE_RETRY_DELAY_MS,
    DEAD_TILE_RECOVERY_COOLDOWN_MS,
    MAX_TILE_FAILURE_ATTEMPTS,
} from './rangeTransport.ts';

const AREA_PROGRESSIVE_WAKEUP_MS = 105;
const AREA_PROGRESSIVE_BATCH_SIZE = 16;
const AREA_POINT_COALESCE_MS = 260;

export interface Mode2AreaSyncSpec {
    areaKind?: 'mode2';
    colorField: string;
    colOrigin: number;
    targetAreaZ: number;
    normBounds: { minU: number; maxU: number; minV: number; maxV: number };
    renderedPointKeys: ReadonlyArray<string>;
}

export interface Mode0AreaSyncSpec {
    areaKind: 'mode0_split';
    sizeField: string;
    reqPow10: number;
    sampleGain?: false | 'tile' | 'local';
    linearPalette?: boolean;
    isCategoricalColor?: boolean;
    colorField: string;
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
    targetAreaZ: number;
    normBounds: { minU: number; maxU: number; minV: number; maxV: number };
    renderedPointKeys: ReadonlyArray<string>;
}

export interface ResolvedMode2AreaData {
    areaKind?: 'mode2' | 'mode0_split';
    column: string;
    colorColumn?: string;
    bakedColorSig?: string;
    resolvedNormBounds?: { minU: number; maxU: number; minV: number; maxV: number };
    hasGain?: boolean;
    fullyCovered?: boolean;
    hasFailedUncovered?: boolean;
    cells: number;
    cellsStride?: 2 | 4;
    regions: AreaSubRegion[];
    cellsBuffer: Float32Array;
    subtractedTileKeys: ReadonlySet<string>;
}

export function resetAreaBackoffForCols(
    c: PMTilesClient,
    shouldReset: (col: string) => boolean,
    clearAll: boolean
): void {
    if (c.count1AreaMatch) {
        clearExhaustedAreaBackoff(c, `s0:${c.count1AreaMatch.gridLane}:-1:-1`, clearAll);
    }
    for (const [col, m] of Object.entries(c.mode2AreaMatches)) {
        if (shouldReset(col)) {
            clearExhaustedAreaBackoff(c, `${m.gridLane}:${m.sumLane}`, clearAll);
            clearExhaustedAreaBackoff(c, `s0:${m.gridLane}:-1:${m.sumLane}`, clearAll);
            clearExhaustedAreaBackoff(c, `s0:${m.gridLane}:-1:-1`, clearAll);
        }
    }
    for (const sm of [
        ...Object.values(c.mode0SplitAreaMatches),
        ...Object.values(c.mode0PlainAreaMatches),
    ]) {
        const hitSplit = Boolean(sm.splitColumn && shouldReset(sm.splitColumn));
        if (hitSplit) {
            clearExhaustedAreaBackoff(c, `s0:${sm.gridLane}:${sm.fluxSumLane}:-1`, clearAll);
        }
        for (const [cCol, cLane] of Object.entries(sm.colorSumLaneByColumn)) {
            if (hitSplit || shouldReset(cCol)) {
                clearExhaustedAreaBackoff(
                    c,
                    `s0:${sm.gridLane}:${sm.fluxSumLane}:${cLane}`,
                    clearAll
                );
            }
        }
    }
}

export function clearExhaustedAreaBackoff(
    c: PMTilesClient,
    pairKey?: string,
    clearAllAttempts = false
): void {
    const pruneMap = (bMap: Map<string, { attempts: number; nextRetryAt: number }>) => {
        let changed = false;
        if (clearAllAttempts) {
            if (bMap.size > 0) {
                bMap.clear();
                changed = true;
            }
            return changed;
        }
        for (const [k, entry] of Array.from(bMap.entries())) {
            if (entry.attempts >= MAX_TILE_FAILURE_ATTEMPTS) {
                bMap.delete(k);
                changed = true;
            }
        }
        return changed;
    };
    let anyChanged = false;
    if (pairKey !== undefined) {
        if (c.areaStickyFailedPairs.delete(pairKey)) anyChanged = true;
    } else if (c.areaStickyFailedPairs.size > 0) {
        c.areaStickyFailedPairs.clear();
        anyChanged = true;
    }
    const targets =
        pairKey !== undefined ? [[pairKey, c.areaBackoffByPair.get(pairKey)] as const] : Array.from(c.areaBackoffByPair.entries());
    for (const [pk, bMap] of targets) {
        if (bMap) {
            if (pruneMap(bMap)) anyChanged = true;
            if (bMap.size === 0) c.areaBackoffByPair.delete(pk);
        }
    }
    if (anyChanged) {
        c.areaLastResolvedSig = '';
        c.cacheChanged = true;
    }
}

function buildAreaFullSig(c: PMTilesClient, pairKey: string, baseSig: string): {
    fullSig: string;
    pendingCount: number;
    retryReadyCount: number;
} {
    const absentCount = c.areaAbsentByPair.get(pairKey)?.size ?? 0;
    const { exhaustedCount, retryReadyCount } = getAreaBackoffCounts(c, pairKey);
    const pendingCount = c.areaPendingPieces.get(pairKey)?.size ?? 0;
    return {
        fullSig: `${baseSig}|${absentCount}|${exhaustedCount}|${pendingCount}|${retryReadyCount}`,
        pendingCount,
        retryReadyCount,
    };
}

export function getExhaustedAreaKeys(c: PMTilesClient, pairKey: string): string[] {
    const bMap = c.areaBackoffByPair.get(pairKey);
    if (!bMap || bMap.size === 0) return [];
    const out: string[] = [];
    for (const [k, entry] of bMap.entries()) {
        if (entry.attempts >= MAX_TILE_FAILURE_ATTEMPTS) out.push(k);
    }
    return out;
}

export function getAreaBackoffCounts(
    c: PMTilesClient,
    pairKey: string
): { exhaustedCount: number; retryReadyCount: number; waitingCount: number } {
    const bMap = c.areaBackoffByPair.get(pairKey);
    if (!bMap || bMap.size === 0) {
        return { exhaustedCount: 0, retryReadyCount: 0, waitingCount: 0 };
    }
    let exhaustedCount = 0;
    let retryReadyCount = 0;
    let waitingCount = 0;
    for (const entry of bMap.values()) {
        if (entry.attempts >= MAX_TILE_FAILURE_ATTEMPTS) exhaustedCount++;
        else if (entry.nextRetryAt <= 0) retryReadyCount++;
        else waitingCount++;
    }
    return { exhaustedCount, retryReadyCount, waitingCount };
}

export function commitAreaTileColumns(
    c: PMTilesClient,
    key: string,
    numRows: number,
    xyBuffer: ArrayBuffer | undefined,
    colBuffers: Record<string, ExtractedAreaColumnBuffer> | undefined
): void {
    if (
        c.destroyed ||
        c.allWorkers.length === 0 ||
        (!c.count1AreaMatch && c.retainedAreaCols.size === 0)
    ) {
        return;
    }
    const transfers: ArrayBuffer[] = [];
    if (xyBuffer && xyBuffer.byteLength > 0) {
        c.tileAreaXyBytes.set(key, xyBuffer.byteLength);
        transfers.push(xyBuffer);
    }
    let filteredCols: Record<string, ExtractedAreaColumnBuffer> | undefined;
    if (colBuffers) {
        let colMap = c.tileAreaColBytes.get(key);
        for (const [col, spec] of Object.entries(colBuffers)) {
            if (!spec?.buffer || spec.buffer.byteLength <= 0 || !c.retainedAreaCols.has(col)) {
                continue;
            }
            if (!colMap) {
                colMap = new Map();
                c.tileAreaColBytes.set(key, colMap);
            }
            colMap.set(col, spec.buffer.byteLength);
            if (!filteredCols) filteredCols = {};
            filteredCols[col] = spec;
            transfers.push(spec.buffer);
        }
    }
    if (transfers.length > 0) {
        c.allWorkers[0].postMessage(
            {
                action: 'store_area_tile_cols',
                key,
                numRows,
                ...(xyBuffer ? { xyBuffer } : {}),
                ...(filteredCols ? { colBuffers: filteredCols } : {}),
            },
            transfers
        );
    }
}

function clearAreaTimers(c: PMTilesClient): void {
    if (c.areaWakeupTimer !== null) {
        clearTimeout(c.areaWakeupTimer);
        c.areaWakeupTimer = null;
    }
    if (c.areaCoalesceTimer !== null) {
        clearTimeout(c.areaCoalesceTimer);
        c.areaCoalesceTimer = null;
    }
    c.areaNewlySettledCount = 0;
}

export function abortAreaPieceFetches(c: PMTilesClient): void {
    clearAreaTimers(c);
    for (const ctrl of c.areaFetchCtrls) ctrl.abort();
    c.areaFetchCtrls.clear();
    c.areaFetchInflight.clear();
}

export function resetAllAreaState(c: PMTilesClient, notifyWorker: boolean): void {
    c.clearMode2AreaActiveResult();
    c.tileAreaXyBytes.clear();
    c.tileAreaColBytes.clear();
    c.workerDecodedAreaGridBytes = 0;
    c.areaAbsentByPair.clear();
    c.areaBackoffByPair.clear();
    c.areaStickyFailedPairs.clear();
    c.areaPendingPieces.clear();
    if (notifyWorker && c.allWorkers.length > 0) {
        c.allWorkers[0].postMessage({
            action: 'clear_row_cache',
            clearArea: true,
            clearAreaRows: true,
        });
    }
}

function flushAreaResolveNow(c: PMTilesClient): void {
    clearAreaTimers(c);
    if (c.destroyed || !c.areaLatestSpec || c.areaLatestSpec.pairKey !== c.areaActivePairKey) {
        return;
    }
    c.areaQueuedJob = c.areaLatestSpec;
    if (!c.areaResolveInFlight) void pumpAreaResolveLoop(c);
}

function scheduleAreaPieceWakeup(c: PMTilesClient, pairKey: string, gen: number): void {
    if (c.destroyed || gen !== c.areaResolveGeneration || pairKey !== c.areaActivePairKey) return;
    c.areaNewlySettledCount++;
    if (c.areaFetchInflight.size === 0 || c.areaNewlySettledCount >= AREA_PROGRESSIVE_BATCH_SIZE) {
        flushAreaResolveNow(c);
        return;
    }
    if (c.areaWakeupTimer === null) {
        c.areaWakeupTimer = setTimeout(() => {
            c.areaWakeupTimer = null;
            if (!c.destroyed && gen === c.areaResolveGeneration && pairKey === c.areaActivePairKey) {
                flushAreaResolveNow(c);
            }
        }, AREA_PROGRESSIVE_WAKEUP_MS);
    }
}

function recordAreaPieceFailure(
    c: PMTilesClient,
    pairKey: string,
    tileKey: string,
    rawErr: unknown,
    gen: number
): boolean {
    if (c.destroyed || gen !== c.areaResolveGeneration) return false;
    let bMap = c.areaBackoffByPair.get(pairKey);
    if (!bMap) {
        bMap = new Map();
        c.areaBackoffByPair.set(pairKey, bMap);
    }
    const prev = bMap.get(tileKey);
    const attempts = (prev?.attempts ?? 0) + 1;
    const exhausted = attempts >= MAX_TILE_FAILURE_ATTEMPTS;
    const delayMs = exhausted
        ? DEAD_TILE_RECOVERY_COOLDOWN_MS + 25
        : Math.min(16_000, BASE_RETRY_DELAY_MS * Math.pow(2, attempts - 1));
    const entry = { attempts, nextRetryAt: exhausted ? Infinity : performance.now() + delayMs };
    bMap.set(tileKey, entry);
    if (exhausted) {
        console.warn(`[ArrowTiles] Area piece ${tileKey} failed:`, rawErr);
        c.areaLastResolvedSig = '';
    }
    const timer = setTimeout(() => {
        c.retryTimers.delete(timer);
        const curMap = c.areaBackoffByPair.get(pairKey);
        if (c.destroyed || curMap?.get(tileKey) !== entry) return;
        if (exhausted) {
            curMap.delete(tileKey);
            if (curMap.size === 0) c.areaBackoffByPair.delete(pairKey);
        } else {
            entry.nextRetryAt = 0;
        }
        c.areaLastResolvedSig = '';
        c.cacheChanged = true;
        if (c.areaActivePairKey === pairKey && c.areaLatestSpec) flushAreaResolveNow(c);
    }, delayMs);
    c.retryTimers.add(timer);
    return exhausted;
}

export function syncAreaGridsImpl(
    c: PMTilesClient,
    spec: Mode2AreaSyncSpec | Mode0AreaSyncSpec | null
): void {
    if (!spec || c.destroyed || !c.v02Lanes || c.allWorkers.length === 0 || c.archiveMaxZoom <= 0) {
        c.clearMode2AreaActiveResult();
        return;
    }

    let areaKind: 'mode2' | 'mode0_split' = 'mode2';
    let cells = 32;
    let column = '';
    let laneIndices: number[] = [];
    let pairKey = '';
    let rpcExtras: Record<string, any> = {};
    let evalSig = '';

    if (spec.areaKind === 'mode0_split') {
        const sMatch = c.getMode0SplitAreaMatch(spec.sizeField, spec.reqPow10, spec.colorField);
        if (!sMatch) {
            c.clearMode2AreaActiveResult();
            return;
        }
        areaKind = 'mode0_split';
        cells = sMatch.cells;
        column = sMatch.splitColumn;
        const gainMode: false | 'tile' | 'local' =
            sMatch.pow10 === 0 && (spec.sampleGain === 'local' || spec.sampleGain === 'tile')
                ? spec.sampleGain
                : false;
        const isCatColor =
            spec.isCategoricalColor !== undefined
                ? Boolean(spec.isCategoricalColor)
                : Boolean(spec.colorField && c.catCols.includes(spec.colorField));
        const constantColor = !isCatColor && isConstantColorScale(spec.colorScale);
        const cLane =
            !gainMode &&
            !constantColor &&
            spec.colorField &&
            Object.prototype.hasOwnProperty.call(sMatch.colorSumLaneByColumn, spec.colorField)
                ? sMatch.colorSumLaneByColumn[spec.colorField]
                : -1;
        // If colour is categorical or lacks a matching colour sum lane (`cLane < 0`) with a non-constant scale,
        // smooth filled cells cannot reconstruct unloaded cell hues accurately; only run when `sampleGain` is active!
        if (
            cLane < 0 &&
            !gainMode &&
            spec.colorField &&
            (isCatColor || !constantColor)
        ) {
            c.clearMode2AreaActiveResult();
            return;
        }
        laneIndices =
            sMatch.fluxSumLane < 0
                ? cLane >= 0
                    ? [sMatch.gridLane, cLane]
                    : [sMatch.gridLane]
                : cLane >= 0
                  ? [sMatch.gridLane, sMatch.fluxSumLane, cLane]
                  : [sMatch.gridLane, sMatch.fluxSumLane];
        pairKey = `s0:${sMatch.gridLane}:${sMatch.fluxSumLane}:${cLane}`;
        const linPal = spec.linearPalette !== false;
        rpcExtras = {
            areaKind,
            gridLane: sMatch.gridLane,
            sumLane: sMatch.fluxSumLane,
            colorFluxSumLane: cLane,
            colName: column,
            splitStep: sMatch.splitStep,
            pow10: sMatch.pow10,
            gainMode,
            linearPalette: linPal,
            isCategoricalColor: isCatColor,
            hasColorField: Boolean(spec.colorField) && !constantColor,
            colorColumn: cLane >= 0 ? spec.colorField : '',
            colorMin: spec.colorMin,
            colorMax: spec.colorMax,
            invertColorScale: spec.invertColorScale,
            colorScale: spec.colorScale,
            brightCompression: spec.brightCompression,
            cap: spec.cap,
            g: spec.g,
            ex: spec.ex,
            baseSigma: spec.baseSigma,
            deepSigmaAdd: spec.deepSigmaAdd,
            brightGrow: spec.brightGrow ?? 0,
            maxSigma: spec.maxSigma ?? 4,
        };
        const scaleSig = Array.isArray(spec.colorScale)
            ? spec.colorScale.join(',')
            : spec.colorScale;
        rpcExtras.bakedColorSig =
            !gainMode && Boolean(spec.colorField) && !constantColor
                ? `${spec.colorField}:${spec.colorMin}:${spec.colorMax}:${spec.invertColorScale ? 1 : 0}:${scaleSig}`
                : '';
        evalSig = `${column}:${gainMode || 0}:${linPal ? 1 : 0}:${isCatColor ? 1 : 0}:${spec.colorField}:${spec.colorMin}:${spec.colorMax}:${spec.invertColorScale ? 1 : 0}:${scaleSig}:${spec.brightCompression ? 1 : 0}:${spec.cap.toFixed(4)}:${spec.g.toFixed(4)}:${spec.ex.toFixed(4)}:${spec.baseSigma}:${spec.deepSigmaAdd}:${spec.brightGrow ?? 0}:${spec.maxSigma ?? 4}`;
    } else {
        const match = c.getMode2AreaMatch(spec.colorField);
        if (!match) {
            c.clearMode2AreaActiveResult();
            return;
        }
        cells = match.cells;
        column = match.column;
        laneIndices = [match.gridLane, match.sumLane];
        pairKey = `${match.gridLane}:${match.sumLane}`;
        rpcExtras = {
            areaKind,
            gridLane: match.gridLane,
            sumLane: match.sumLane,
            colName: column,
            colOrigin: spec.colOrigin,
        };
        evalSig = `${column}:${spec.colOrigin}`;
    }

    const minU = Math.max(0.0, spec.normBounds.minU);
    const maxU = Math.min(1.0, spec.normBounds.maxU);
    const minV = Math.max(0.0, spec.normBounds.minV);
    const maxV = Math.min(1.0, spec.normBounds.maxV);
    if (minU >= maxU || minV >= maxV) {
        c.clearMode2AreaActiveResult();
        return;
    }

    const maxScreenTiles = Math.min(
        160,
        Math.max(8, Math.floor((8 * 1024 * 1024) / Math.max(12_288, cells * cells * 12)))
    );
    let candZ = Math.max(0, Math.min(c.archiveMaxZoom - 1, Math.trunc(spec.targetAreaZ)));
    let tx0 = 0;
    let tx1 = 0;
    let ty0 = 0;
    let ty1 = 0;
    while (true) {
        const nSide = 2 ** candZ;
        tx0 = Math.max(0, Math.floor(minU * nSide));
        tx1 = Math.min(nSide - 1, Math.floor(Math.min(0.999999999999, maxU) * nSide));
        ty0 = Math.max(0, Math.floor(minV * nSide));
        ty1 = Math.min(nSide - 1, Math.floor(Math.min(0.999999999999, maxV) * nSide));
        if (candZ <= 0 || Math.max(1, tx1 - tx0 + 1) * Math.max(1, ty1 - ty0 + 1) <= maxScreenTiles) {
            break;
        }
        candZ--;
    }
    const invSide = 1.0 / 2 ** candZ;
    const quantizedNormBounds = {
        minU: tx0 * invSide,
        maxU: (tx1 + 1) * invSide,
        minV: ty0 * invSide,
        maxV: (ty1 + 1) * invSide,
    };

    const renderedSorted = [...spec.renderedPointKeys].sort();
    const wantGain = Boolean(rpcExtras.gainMode);
    if (pairKey !== c.areaActivePairKey || (c.areaResolvedData !== null && wantGain !== c.areaResolvedHasGain)) {
        const pairChanged = pairKey !== c.areaActivePairKey;
        c.areaResolveGeneration++;
        c.areaActivePairKey = pairKey;
        c.areaLatestSpec = null;
        c.areaQueuedJob = null;
        c.areaLastResolvedSig = '';
        c.areaLastBoundsSig = '';
        c.areaResolvedBoundsSig = '';
        if (pairChanged) {
            abortAreaPieceFetches(c);
            c.areaPendingPieces.clear();
            clearExhaustedAreaBackoff(c, pairKey, false);
        }
        if (c.areaResolvedData !== null) {
            c.areaResolvedData = null;
            c.onAreaDataUpdated?.(null);
        }
    }
    const boundsSig = `${pairKey}:${evalSig}|${candZ}:${tx0},${tx1},${ty0},${ty1}`;
    const baseSig = `${boundsSig}|${renderedSorted.join(',')}|${c.knownEmptyTiles.size}`;
    const { fullSig, pendingCount, retryReadyCount } = buildAreaFullSig(c, pairKey, baseSig);
    if (fullSig === c.areaLastResolvedSig && pendingCount === 0 && retryReadyCount === 0) {
        c.areaLastBoundsSig = boundsSig;
        c.areaQueuedJob = null;
        return;
    }

    c.areaLatestSpec = {
        areaKind,
        cells,
        column,
        laneIndices,
        pairKey,
        rpcExtras,
        candZ,
        quantizedNormBounds,
        renderedSorted,
        boundsSig,
        baseSig,
    };

    const boundsChanged = boundsSig !== c.areaLastBoundsSig;
    c.areaLastBoundsSig = boundsSig;

    let droppedSubtractedTile = false;
    const prevSubtracted = c.areaResolvedData?.subtractedTileKeys;
    if (prevSubtracted && prevSubtracted.size > 0) {
        const nextSet = new Set(renderedSorted);
        for (const k of prevSubtracted) {
            if (!nextSet.has(k)) {
                droppedSubtractedTile = true;
                break;
            }
        }
    }

    const allDownloadsIdle =
        c.loadingTiles.size === 0 && c.areaFetchInflight.size === 0 && !c.hasPendingColumnAppends;
    if (
        boundsChanged ||
        c.areaResolvedData === null ||
        droppedSubtractedTile ||
        retryReadyCount > 0 ||
        allDownloadsIdle
    ) {
        flushAreaResolveNow(c);
    } else if (c.areaCoalesceTimer === null) {
        c.areaCoalesceTimer = setTimeout(() => {
            c.areaCoalesceTimer = null;
            if (!c.destroyed && c.areaLatestSpec?.pairKey === c.areaActivePairKey) {
                flushAreaResolveNow(c);
            }
        }, AREA_POINT_COALESCE_MS);
    }
}

function ensureAreaPieceFetched(
    c: PMTilesClient,
    pairKey: string,
    laneIndices: ReadonlyArray<number>,
    coord: AreaTileCoord,
    gen: number
): Promise<void> {
    if (
        c.areaAbsentByPair.get(pairKey)?.has(coord.key) ||
        c.areaPendingPieces.get(pairKey)?.has(coord.key)
    ) {
        return Promise.resolve();
    }
    const bo = c.areaBackoffByPair.get(pairKey)?.get(coord.key);
    if (bo && (bo.attempts >= MAX_TILE_FAILURE_ATTEMPTS || performance.now() < bo.nextRetryAt)) {
        return Promise.resolve();
    }

    const fetchKey = `${pairKey}:${coord.key}`;
    const existing = c.areaFetchInflight.get(fetchKey);
    if (existing) return existing;

    if (bo) bo.nextRetryAt = performance.now() + 60_000;

    const ctrl = new AbortController();
    c.areaFetchCtrls.add(ctrl);
    const tileId = zxyToTileId(coord.z, coord.tx, coord.ty);
    const areaBasePrio = Math.max(260, c.maxCacheSize + 20);
    const prio =
        coord.z <= 2 ? areaBasePrio + 190 : Math.max(areaBasePrio, areaBasePrio + 120 - coord.z * 12);

    let settledMeaningfully = false;
    const p = Promise.all(
        laneIndices.map((lIdx) =>
            c.fetchSingleV02Piece(coord.z, tileId, lIdx, null, prio, ctrl.signal, false, false)
        )
    )
        .then((bufs: (ArrayBuffer | null)[]) => {
            if (c.destroyed || ctrl.signal.aborted || gen !== c.areaResolveGeneration) return;
            if (bufs.every((b) => !b)) {
                c.areaBackoffByPair.get(pairKey)?.delete(coord.key);
                let set = c.areaAbsentByPair.get(pairKey);
                if (!set) {
                    set = new Set();
                    c.areaAbsentByPair.set(pairKey, set);
                }
                set.add(coord.key);
                settledMeaningfully = true;
                return;
            }
            if (bufs.some((b) => !b)) {
                settledMeaningfully = recordAreaPieceFailure(
                    c,
                    pairKey,
                    coord.key,
                    new Error(`Incomplete area piece ${coord.key}`),
                    gen
                );
                return;
            }
            let pMap = c.areaPendingPieces.get(pairKey);
            if (!pMap) {
                pMap = new Map();
                c.areaPendingPieces.set(pairKey, pMap);
            }
            pMap.set(
                coord.key,
                bufs.map((b) => b!.slice(0))
            );
            settledMeaningfully = true;
        })
        .catch((err: any) => {
            if (
                c.destroyed ||
                ctrl.signal.aborted ||
                err?.name === 'AbortError' ||
                gen !== c.areaResolveGeneration
            ) {
                return;
            }
            settledMeaningfully = recordAreaPieceFailure(c, pairKey, coord.key, err, gen);
        })
        .finally(() => {
            c.areaFetchCtrls.delete(ctrl);
            if (c.areaFetchInflight.get(fetchKey) === p) c.areaFetchInflight.delete(fetchKey);
            if (settledMeaningfully) scheduleAreaPieceWakeup(c, pairKey, gen);
        });

    c.areaFetchInflight.set(fetchKey, p);
    return p;
}

async function pumpAreaResolveLoop(c: PMTilesClient): Promise<void> {
    if (c.areaResolveInFlight) return;
    c.areaResolveInFlight = true;
    try {
        while (!c.destroyed && c.areaQueuedJob && c.allWorkers.length > 0) {
            const job = c.areaQueuedJob;
            c.areaQueuedJob = null;
            const myGen = c.areaResolveGeneration;
            if (job.pairKey !== c.areaActivePairKey) continue;

            const newPieces: { key: string; buffers: ArrayBuffer[] }[] = [];
            const transfers: ArrayBuffer[] = [];
            const pendingMap = c.areaPendingPieces.get(job.pairKey);
            if (pendingMap && pendingMap.size > 0) {
                for (const [k, bufs] of pendingMap.entries()) {
                    newPieces.push({ key: k, buffers: bufs });
                    transfers.push(...bufs);
                }
                pendingMap.clear();
            }

            let res: any;
            try {
                res = await c.sendRpc(
                    {
                        action: 'resolve_area_grids',
                        cells: job.cells,
                        ...job.rpcExtras,
                        newPieces,
                        normBounds: job.quantizedNormBounds,
                        targetAreaZ: job.candZ,
                        archiveMaxZoom: c.archiveMaxZoom,
                        absentAreaKeys: Array.from(c.areaAbsentByPair.get(job.pairKey) ?? []),
                        failedAreaKeys: getExhaustedAreaKeys(c, job.pairKey),
                        renderedPointKeys: job.renderedSorted,
                        knownEmptyPointKeys: Array.from(c.knownEmptyTiles),
                    },
                    transfers,
                    c.allWorkers[0]
                );
            } catch (err: any) {
                if (c.destroyed || myGen !== c.areaResolveGeneration) break;
                let anyExhausted = false;
                for (const np of newPieces) {
                    if (recordAreaPieceFailure(c, job.pairKey, np.key, err, myGen)) {
                        anyExhausted = true;
                    }
                }
                if (anyExhausted && !c.areaQueuedJob && c.areaActivePairKey === job.pairKey) {
                    c.areaQueuedJob = c.areaLatestSpec ?? job;
                }
                continue;
            }

            if (c.destroyed || myGen !== c.areaResolveGeneration || job.pairKey !== c.areaActivePairKey) {
                break;
            }
            if (typeof res.decodedGridBytes === 'number') {
                c.workerDecodedAreaGridBytes = res.decodedGridBytes;
            }
            if (Array.isArray(res.acceptedPieceKeys) && res.acceptedPieceKeys.length > 0) {
                const bMap = c.areaBackoffByPair.get(job.pairKey);
                if (bMap) {
                    for (const k of res.acceptedPieceKeys) bMap.delete(k);
                    if (bMap.size === 0) c.areaBackoffByPair.delete(job.pairKey);
                }
            }
            let anyCorruptExhausted = false;
            if (Array.isArray(res.corruptPieces) && res.corruptPieces.length > 0) {
                for (const cp of res.corruptPieces) {
                    if (
                        cp &&
                        typeof cp.key === 'string' &&
                        recordAreaPieceFailure(
                            c,
                            job.pairKey,
                            cp.key,
                            new Error(String(cp.error ?? 'Corrupt area piece')),
                            myGen
                        )
                    ) {
                        anyCorruptExhausted = true;
                    }
                }
            }

            const fullyCovered = Boolean(res.fullyCovered);
            if (res.hasFailedUncovered) {
                c.areaStickyFailedPairs.add(job.pairKey);
            } else if (fullyCovered) {
                c.areaStickyFailedPairs.delete(job.pairKey);
            }
            const hasFailedUncovered =
                !fullyCovered &&
                (Boolean(res.hasFailedUncovered) || c.areaStickyFailedPairs.has(job.pairKey));
            const hasGain = Boolean(job.rpcExtras.gainMode);
            c.areaLastResolvedSig = buildAreaFullSig(c, job.pairKey, job.baseSig).fullSig;
            c.areaResolvedBoundsSig = job.boundsSig;
            c.areaResolvedHasGain = hasGain;

            c.areaResolvedData = {
                areaKind: job.areaKind,
                column: job.column,
                colorColumn: String(job.rpcExtras.colorColumn ?? ''),
                bakedColorSig: String(job.rpcExtras.bakedColorSig ?? ''),
                resolvedNormBounds: { ...job.quantizedNormBounds },
                hasGain,
                fullyCovered,
                hasFailedUncovered,
                cells: job.cells,
                cellsStride: job.areaKind === 'mode0_split' ? 4 : 2,
                regions: Array.isArray(res.regions) ? res.regions : [],
                cellsBuffer:
                    res.cellsBuffer instanceof ArrayBuffer
                        ? new Float32Array(res.cellsBuffer)
                        : new Float32Array(0),
                subtractedTileKeys: new Set(job.renderedSorted),
            };
            c.onAreaDataUpdated?.(c.areaResolvedData);

            const canQueueCurrent = () =>
                !c.destroyed &&
                myGen === c.areaResolveGeneration &&
                c.areaActivePairKey === job.pairKey;
            const neededTiles: AreaTileCoord[] = Array.isArray(res.neededTiles)
                ? res.neededTiles
                : [];
            if (neededTiles.length > 0) {
                const tier0 = neededTiles.filter((t) => t.z <= 2);
                const tier1 = neededTiles.filter((t) => t.z > 2);
                if (tier0.length > 0) {
                    await Promise.all(
                        tier0.map((nt) =>
                            ensureAreaPieceFetched(c, job.pairKey, job.laneIndices, nt, myGen)
                        )
                    );
                    if (canQueueCurrent() && !c.areaQueuedJob) {
                        c.areaQueuedJob = c.areaLatestSpec ?? job;
                    }
                }
                if (tier1.length > 0 && canQueueCurrent()) {
                    for (const nt of tier1) {
                        void ensureAreaPieceFetched(c, job.pairKey, job.laneIndices, nt, myGen);
                    }
                }
            }
            if (anyCorruptExhausted && canQueueCurrent() && !c.areaQueuedJob) {
                c.areaQueuedJob = c.areaLatestSpec ?? job;
            }
        }
    } finally {
        c.areaResolveInFlight = false;
        if (!c.destroyed && c.areaQueuedJob) void pumpAreaResolveLoop(c);
    }
}
