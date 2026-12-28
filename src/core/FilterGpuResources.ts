import type { BoundingBox, ColumnarEdgeBatch, DeepgraphFilter } from '../lib/types.ts';
import type { Camera2D } from './Renderer.ts';
import type { InternalAxisConfig, TileGpuStore } from './TileGpuStore.ts';

export const GLOBAL_FILTER_UNIFORM_BYTES = 1024;
export const SLOT_MASK_SLICE_BYTES = 32768; // 2,048 x vec4<u32> = 8,192 u32 = 262,144 bits (16B & 256B aligned)
export const SLOT_MASK_ROWS_PER_SLICE = 262144;
export const MAX_LASSO_GPU_VERTICES = 64;
export const MAX_GPU_CATEGORY_CODES = 512;

export const FILTER_FLAG_HAS_GLOBAL = 1;
export const FILTER_FLAG_HAS_SLOT_MASK = 2;
export const FILTER_FLAG_HAS_RECT = 4;
export const FILTER_FLAG_HAS_LASSO = 8;
export const FILTER_FLAG_HAS_CAT0 = 16;
export const FILTER_FLAG_HAS_CAT1 = 32;
export const FILTER_FLAG_HAS_EGO_MASK = 64;

export function hasNonGeoFilterClauses(filter: DeepgraphFilter | null | undefined): boolean {
    const hasRng =
        filter?.ranges &&
        Object.values(filter.ranges).some(
            (p) => p && p.length >= 2 && Number.isFinite(p[0]) && Number.isFinite(p[1])
        );
    const hasCat =
        filter?.categories && Object.values(filter.categories).some((v) => Array.isArray(v));
    return Boolean(hasRng || hasCat);
}

export interface AxisProjectionContext {
    xAxis: InternalAxisConfig;
    yAxis: InternalAxisConfig;
    rootBounds: BoundingBox;
    dataBounds?: { min_x: number; max_x: number; min_y: number; max_y: number };
    effectiveFlipY: boolean;
    colOrigins: Record<string, number>;
}

export interface GpuFilterPlan {
    supported: boolean;
    hasActivePredicates: boolean;
    extraFilterField1: string;
    extraFilterField2: string;
    reason?: string;
}

export interface GpuFilterCapabilityContext {
    isXSpatial: boolean;
    isYSpatial: boolean;
    xField: string;
    yField: string;
    colorField: string;
    sizeField: string;
    schemaFields: ReadonlyArray<string>;
    categories: Record<string, string[]>;
}

function sqSegDist(
    px: number,
    py: number,
    x1: number,
    y1: number,
    x2: number,
    y2: number
): number {
    let x = x1;
    let y = y1;
    const dx = x2 - x1;
    const dy = y2 - y1;
    if (dx !== 0 || dy !== 0) {
        const t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy);
        if (t > 1) {
            x = x2;
            y = y2;
        } else if (t > 0) {
            x += dx * t;
            y += dy * t;
        }
    }
    const ex = px - x;
    const ey = py - y;
    return ex * ex + ey * ey;
}

function rdpPass(
    pts: ReadonlyArray<readonly [number, number]>,
    sqTolerance: number
): [number, number][] {
    const n = pts.length;
    if (n <= 2) {
        return pts.map((p) => [p[0], p[1]]);
    }
    const keep = new Uint8Array(n);
    keep[0] = 1;
    keep[n - 1] = 1;
    const stack: [number, number][] = [[0, n - 1]];

    while (stack.length > 0) {
        const [first, last] = stack.pop()!;
        let maxSq = 0;
        let idx = -1;
        const [x1, y1] = pts[first];
        const [x2, y2] = pts[last];
        for (let i = first + 1; i < last; i++) {
            const dSq = sqSegDist(pts[i][0], pts[i][1], x1, y1, x2, y2);
            if (dSq > maxSq) {
                maxSq = dSq;
                idx = i;
            }
        }
        if (maxSq > sqTolerance && idx !== -1) {
            keep[idx] = 1;
            stack.push([first, idx], [idx, last]);
        }
    }

    const out: [number, number][] = [];
    for (let i = 0; i < n; i++) {
        if (keep[i]) {
            out.push([pts[i][0], pts[i][1]]);
        }
    }
    return out;
}

/**
 * Simplifies a closed 2D polygon via Ramer-Douglas-Peucker to `<= maxVertices` vertices
 * while preserving `>= 3` non-degenerate vertices.
 */
export function simplifyRdpPolygon(
    points: ReadonlyArray<readonly [number, number]>,
    maxVertices = MAX_LASSO_GPU_VERTICES
): [number, number][] {
    const nIn = points.length;
    const strideLen = nIn > 16384 ? 16384 : nIn;
    const cleaned: [number, number][] = [];
    for (let k = 0; k < strideLen; k++) {
        const idx = nIn > 16384 ? Math.floor((k * nIn) / 16384) : k;
        const x = Number(points[idx][0]);
        const y = Number(points[idx][1]);
        if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
        if (cleaned.length > 0) {
            const prev = cleaned[cleaned.length - 1];
            if (prev[0] === x && prev[1] === y) continue;
        }
        cleaned.push([x, y]);
    }
    if (
        cleaned.length > 3 &&
        cleaned[0][0] === cleaned[cleaned.length - 1][0] &&
        cleaned[0][1] === cleaned[cleaned.length - 1][1]
    ) {
        cleaned.pop();
    }
    if (cleaned.length <= maxVertices) {
        return cleaned;
    }
    const cappedInput: [number, number][] =
        cleaned.length > 4096
            ? Array.from(
                  { length: 4096 },
                  (_, k) => cleaned[Math.floor((k * cleaned.length) / 4096)]
              )
            : cleaned;

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const [x, y] of cappedInput) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
    }
    const spanX = maxX - minX;
    const spanY = maxY - minY;
    const rawDiagSq = spanX * spanX + spanY * spanY;

    if (Number.isFinite(rawDiagSq)) {
        const diagSq = Math.max(1e-24, rawDiagSq);
        // Close seam temporarily during RDP so start/end anchor preserves loop topology
        const closedInput: [number, number][] = [
            ...cappedInput,
            [cappedInput[0][0], cappedInput[0][1]],
        ];
        let lo = 0.0;
        let hi = diagSq * 0.25;
        let best: [number, number][] | null = null;

        for (let iter = 0; iter < 24; iter++) {
            const mid = iter === 0 ? diagSq * 1e-8 : 0.5 * (lo + hi);
            const cand = rdpPass(closedInput, mid);
            const openCand = cand.length > 1 ? cand.slice(0, cand.length - 1) : cand;
            if (openCand.length <= maxVertices) {
                if (openCand.length >= 3) {
                    best = openCand;
                }
                hi = mid;
            } else {
                lo = mid;
            }
        }

        if (best && best.length >= 3 && best.length <= maxVertices) {
            return best;
        }
    }

    // Deterministic uniform stride fallback if colinear/degenerate or extreme float span
    const fallback: [number, number][] = [];
    const target = Math.max(3, maxVertices);
    for (let k = 0; k < target; k++) {
        const idx = Math.min(
            cappedInput.length - 1,
            Math.floor((k * cappedInput.length) / target)
        );
        fallback.push(cappedInput[idx]);
    }
    return fallback;
}

/** Exact CPU even-odd horizontal ray-cast matching WGSL `eval_lasso_contains`. */
export function pointInPolygon2D(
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
        const intersects =
            yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi;
        if (intersects) {
            inside = !inside;
        }
    }
    return inside;
}

/** Projects a single active-axis data coordinate `(dataX, dataY)` into world space `(worldX, worldY)` in Float64. */
export function projectDataToWorld64(
    dataX: number,
    dataY: number,
    ctx: AxisProjectionContext,
    clampLinearChart = false
): { worldX: number; worldY: number } {
    const { xAxis, yAxis, rootBounds: rb, dataBounds: db, effectiveFlipY, colOrigins } = ctx;

    const mapSpatialNorm = (dataVal: number, fieldName: string): number => {
        if (fieldName === 'y_u16') {
            if (db) {
                const span = Math.max(1e-12, db.max_y - db.min_y);
                return (db.max_y - dataVal) / span;
            }
            const span = Math.max(1e-12, rb.maxY - rb.minY);
            return effectiveFlipY ? (dataVal - rb.minY) / span : (rb.maxY - dataVal) / span;
        }
        if (db && fieldName === 'x_u16') {
            const span = Math.max(1e-12, db.max_x - db.min_x);
            return (dataVal - db.min_x) / span;
        }
        const span = Math.max(1e-12, rb.maxX - rb.minX);
        return (dataVal - rb.minX) / span;
    };

    let worldX: number;
    if (xAxis.field === 'x_u16' || xAxis.field === 'y_u16') {
        const norm = mapSpatialNorm(dataX, xAxis.field);
        const domSpan = xAxis.domain[1] - xAxis.domain[0];
        const safeDom = Math.abs(domSpan) < 1e-12 ? 1.0 : domSpan;
        worldX =
            xAxis.range[0] +
            ((norm - xAxis.domain[0]) / safeDom) * (xAxis.range[1] - xAxis.range[0]);
    } else {
        const rawShifted = dataX - (colOrigins[xAxis.field] ?? 0);
        const shifted =
            clampLinearChart && xAxis.transform !== 'literal'
                ? Math.max(
                      Math.min(xAxis.domain[0], xAxis.domain[1]),
                      Math.min(Math.max(xAxis.domain[0], xAxis.domain[1]), rawShifted)
                  )
                : rawShifted;
        const domSpan = xAxis.domain[1] - xAxis.domain[0];
        const safeDom = Math.abs(domSpan) < 1e-12 ? 1.0 : domSpan;
        worldX =
            xAxis.range[0] +
            ((shifted - xAxis.domain[0]) / safeDom) * (xAxis.range[1] - xAxis.range[0]);
    }

    let worldY: number;
    if (yAxis.field === 'y_u16' || yAxis.field === 'x_u16') {
        const norm = mapSpatialNorm(dataY, yAxis.field);
        const domSpan = yAxis.domain[1] - yAxis.domain[0];
        const safeDom = Math.abs(domSpan) < 1e-12 ? 1.0 : domSpan;
        worldY =
            yAxis.range[0] +
            ((norm - yAxis.domain[0]) / safeDom) * (yAxis.range[1] - yAxis.range[0]);
    } else {
        const rawShifted = dataY - (colOrigins[yAxis.field] ?? 0);
        const shifted =
            clampLinearChart && yAxis.transform !== 'literal'
                ? Math.max(
                      Math.min(yAxis.domain[0], yAxis.domain[1]),
                      Math.min(Math.max(yAxis.domain[0], yAxis.domain[1]), rawShifted)
                  )
                : rawShifted;
        const domSpan = yAxis.domain[1] - yAxis.domain[0];
        const safeDom = Math.abs(domSpan) < 1e-12 ? 1.0 : domSpan;
        worldY =
            yAxis.range[0] +
            ((shifted - yAxis.domain[0]) / safeDom) * (yAxis.range[1] - yAxis.range[0]);
    }

    return { worldX, worldY };
}

/** Unprojects a CSS pixel `(cssX, cssY)` on the canvas into active-axis **data coordinates** `(dataX, dataY)` in Float64. */
export function unprojectCssToData64(
    cssX: number,
    cssY: number,
    cssWidth: number,
    cssHeight: number,
    camera: Camera2D,
    ctx: AxisProjectionContext
): { dataX: number; dataY: number } {
    const safeW = Math.max(1, cssWidth);
    const safeH = Math.max(1, cssHeight);
    const camLeft = camera.position.x + camera.left / camera.zoom;
    const camRight = camera.position.x + camera.right / camera.zoom;
    const camBottom = camera.position.y + camera.bottom / camera.zoom;
    const camTop = camera.position.y + camera.top / camera.zoom;

    const worldX = camLeft + (cssX / safeW) * (camRight - camLeft);
    const worldY = camTop - (cssY / safeH) * (camTop - camBottom);

    const { xAxis, yAxis, rootBounds: rb, dataBounds: db, effectiveFlipY, colOrigins } = ctx;

    const unmapSpatialNorm = (norm: number, fieldName: string): number => {
        if (fieldName === 'y_u16') {
            if (db) {
                return db.max_y - norm * (db.max_y - db.min_y);
            }
            return effectiveFlipY
                ? rb.minY + norm * (rb.maxY - rb.minY)
                : rb.maxY - norm * (rb.maxY - rb.minY);
        }
        if (db) {
            return db.min_x + norm * (db.max_x - db.min_x);
        }
        return rb.minX + norm * (rb.maxX - rb.minX);
    };

    let dataX: number;
    {
        const rangeSpan = xAxis.range[1] - xAxis.range[0];
        const t = Math.abs(rangeSpan) < 1e-12 ? 0.0 : (worldX - xAxis.range[0]) / rangeSpan;
        const shiftedOrNorm = xAxis.domain[0] + t * (xAxis.domain[1] - xAxis.domain[0]);
        if (xAxis.field === 'x_u16' || xAxis.field === 'y_u16') {
            dataX = unmapSpatialNorm(shiftedOrNorm, xAxis.field);
        } else {
            dataX = shiftedOrNorm + (colOrigins[xAxis.field] ?? 0);
        }
    }

    let dataY: number;
    {
        const rangeSpan = yAxis.range[1] - yAxis.range[0];
        const t = Math.abs(rangeSpan) < 1e-12 ? 0.0 : (worldY - yAxis.range[0]) / rangeSpan;
        const shiftedOrNorm = yAxis.domain[0] + t * (yAxis.domain[1] - yAxis.domain[0]);
        if (yAxis.field === 'y_u16' || yAxis.field === 'x_u16') {
            dataY = unmapSpatialNorm(shiftedOrNorm, yAxis.field);
        } else {
            dataY = shiftedOrNorm + (colOrigins[yAxis.field] ?? 0);
        }
    }

    return { dataX, dataY };
}

/**
 * Determines whether `filter` can be evaluated 100% on the GPU uniform fast path (`Path A`),
 * and assigns up to 2 unmapped columns into idle `@binding(4)` / `@binding(5)` slots when
 * `isXSpatial` / `isYSpatial`.
 */
export function planGpuFilterExecution(
    filter: DeepgraphFilter | null | undefined,
    ctx: GpuFilterCapabilityContext
): GpuFilterPlan {
    if (!filter) {
        return {
            supported: true,
            hasActivePredicates: false,
            extraFilterField1: '',
            extraFilterField2: '',
        };
    }

    const schemaSet = new Set(ctx.schemaFields);
    const boundCols = new Set<string>();
    if (ctx.colorField && ctx.colorField !== 'x_u16' && ctx.colorField !== 'y_u16') {
        boundCols.add(ctx.colorField);
    }
    if (ctx.sizeField && ctx.sizeField !== 'x_u16' && ctx.sizeField !== 'y_u16') {
        boundCols.add(ctx.sizeField);
    }
    if (!ctx.isXSpatial && ctx.xField && ctx.xField !== 'x_u16' && ctx.xField !== 'y_u16') {
        boundCols.add(ctx.xField);
    }
    if (!ctx.isYSpatial && ctx.yField && ctx.yField !== 'x_u16' && ctx.yField !== 'y_u16') {
        boundCols.add(ctx.yField);
    }

    const neededExtraCols: string[] = [];
    const requireGpuColumn = (col: string): boolean => {
        if (col === 'x_u16' || col === 'y_u16') return true;
        if (!schemaSet.has(col) && !ctx.categories[col]) return false;
        if (!boundCols.has(col) && !neededExtraCols.includes(col)) {
            neededExtraCols.push(col);
        }
        return true;
    };

    let hasActive = false;
    if (filter.rect) {
        const r = filter.rect;
        if (
            Number.isFinite(r.minX) &&
            Number.isFinite(r.maxX) &&
            Number.isFinite(r.minY) &&
            Number.isFinite(r.maxY)
        ) {
            hasActive = true;
        }
    }
    if (filter.lasso && Array.isArray(filter.lasso.points) && filter.lasso.points.length >= 3) {
        hasActive = true;
    }

    if (filter.ranges) {
        for (const [col, pair] of Object.entries(filter.ranges)) {
            if (!pair || pair.length < 2) continue;
            if (!Number.isFinite(pair[0]) || !Number.isFinite(pair[1])) continue;
            hasActive = true;
            if (!requireGpuColumn(col)) {
                return {
                    supported: false,
                    hasActivePredicates: true,
                    extraFilterField1: '',
                    extraFilterField2: '',
                    reason: `Column '${col}' is not resident in archive schemaFields`,
                };
            }
        }
    }

    if (filter.categories) {
        const catEntries = Object.entries(filter.categories).filter(
            ([, vals]) => Array.isArray(vals)
        );
        if (catEntries.length > 2) {
            return {
                supported: false,
                hasActivePredicates: true,
                extraFilterField1: '',
                extraFilterField2: '',
                reason: 'More than 2 simultaneous categorical column filters',
            };
        }
        for (const [col, vals] of catEntries) {
            hasActive = true;
            if (col === 'x_u16' || col === 'y_u16' || !requireGpuColumn(col)) {
                return {
                    supported: false,
                    hasActivePredicates: true,
                    extraFilterField1: '',
                    extraFilterField2: '',
                    reason: `Categorical column '${col}' is not GPU-resident`,
                };
            }
            const dict = ctx.categories[col];
            if (dict && dict.length > MAX_GPU_CATEGORY_CODES) {
                return {
                    supported: false,
                    hasActivePredicates: true,
                    extraFilterField1: '',
                    extraFilterField2: '',
                    reason: `Categorical column '${col}' has ${dict.length} > ${MAX_GPU_CATEGORY_CODES} categories`,
                };
            }
            for (const v of vals) {
                if (typeof v === 'number') {
                    if (!Number.isInteger(v) || v < 0 || v >= MAX_GPU_CATEGORY_CODES) {
                        return {
                            supported: false,
                            hasActivePredicates: true,
                            extraFilterField1: '',
                            extraFilterField2: '',
                            reason: `Category code '${v}' out of [0, ${MAX_GPU_CATEGORY_CODES - 1}]`,
                        };
                    }
                } else if (typeof v === 'string') {
                    if (!dict) {
                        return {
                            supported: false,
                            hasActivePredicates: true,
                            extraFilterField1: '',
                            extraFilterField2: '',
                            reason: `Missing dictionary for categorical column '${col}'`,
                        };
                    }
                    const code = dict.indexOf(v);
                    if (code >= MAX_GPU_CATEGORY_CODES) {
                        return {
                            supported: false,
                            hasActivePredicates: true,
                            extraFilterField1: '',
                            extraFilterField2: '',
                            reason: `Category '${v}' exceeds 512-code GPU fast-path cap`,
                        };
                    }
                }
            }
        }
    }

    const slot1Free = ctx.isXSpatial;
    const slot2Free = ctx.isYSpatial;
    const freeCount = (slot1Free ? 1 : 0) + (slot2Free ? 1 : 0);

    if (neededExtraCols.length > freeCount) {
        return {
            supported: false,
            hasActivePredicates: hasActive,
            extraFilterField1: '',
            extraFilterField2: '',
            reason: `Filter needs ${neededExtraCols.length} extra GPU columns, only ${freeCount} idle axis slot(s) available`,
        };
    }

    let extraFilterField1 = '';
    let extraFilterField2 = '';
    let idx = 0;
    if (slot1Free && idx < neededExtraCols.length) {
        extraFilterField1 = neededExtraCols[idx++];
    }
    if (slot2Free && idx < neededExtraCols.length) {
        extraFilterField2 = neededExtraCols[idx++];
    }

    return {
        supported: true,
        hasActivePredicates: hasActive,
        extraFilterField1,
        extraFilterField2,
    };
}

export function normalizeFilterRangeBounds(
    col: string,
    rawLo: number,
    rawHi: number,
    projCtx: AxisProjectionContext
): { kind: 'gx' | 'gy' | 'col'; lo: number; hi: number } {
    const db = projCtx.dataBounds;
    const rb = projCtx.rootBounds;
    if (col === 'x_u16') {
        const minD = db ? db.min_x : rb.minX;
        const spanD = Math.max(1e-12, (db ? db.max_x : rb.maxX) - minD);
        const g0 = (rawLo - minD) / spanD;
        const g1 = (rawHi - minD) / spanD;
        return { kind: 'gx', lo: Math.min(g0, g1), hi: Math.max(g0, g1) };
    }
    if (col === 'y_u16') {
        const spanY = Math.max(1e-12, db ? db.max_y - db.min_y : rb.maxY - rb.minY);
        const g0 = db
            ? (db.max_y - rawLo) / spanY
            : projCtx.effectiveFlipY
              ? (rawLo - rb.minY) / spanY
              : (rb.maxY - rawLo) / spanY;
        const g1 = db
            ? (db.max_y - rawHi) / spanY
            : projCtx.effectiveFlipY
              ? (rawHi - rb.minY) / spanY
              : (rb.maxY - rawHi) / spanY;
        return { kind: 'gy', lo: Math.min(g0, g1), hi: Math.max(g0, g1) };
    }
    const origin = projCtx.colOrigins[col] ?? 0;
    return { kind: 'col', lo: rawLo - origin, hi: rawHi - origin };
}

export function packCategoryBitset512(
    allowed: ReadonlyArray<string | number>,
    dict: string[] | undefined,
    outU32: Uint32Array,
    baseOffset = 0
): void {
    for (const item of allowed) {
        let code = -1;
        if (typeof item === 'number' && Number.isInteger(item)) {
            code = item;
        } else if (typeof item === 'string' && dict) {
            code = dict.indexOf(item);
        }
        if (code >= 0 && code < MAX_GPU_CATEGORY_CODES) {
            outU32[baseOffset + (code >>> 5)] |= (1 << (code & 31)) >>> 0;
        }
    }
}

export interface PackFilterUniformParams {
    filter: DeepgraphFilter | null;
    hasSlotBitmask: boolean;
    hasEgoSlotBitmask?: boolean;
    camLeft: number;
    camTop: number;
    projCtx: AxisProjectionContext;
    /** Active storage channel names `[colorCol, sizeCol, xOrExtra1Col, yOrExtra2Col]`. */
    boundChannelCols: [string, string, string, string];
    categories: Record<string, string[]>;
    fallbackUnselectedOpacity?: number;
    egoFocusUnselectedOpacity?: number | null;
}

/**
 * Packs the 1,024-byte `GlobalFilterUniforms` buffer in exact Float64 camera-relative `(relWorldX, fromTopY)`
 * and `1D RTO`-shifted column space.
 * - `styleParams.x` (`f32[12]`): effective 2-subpass background dim opacity (`focus` opacity when ego isolation is active, or `user` opacity when > 0).
 * - `styleParams.y` (`f32[13]`): user-filter unselected opacity (`0.0` default, or `filter.unselectedOpacity` / `fallbackUnselectedOpacity`).
 */
export function packGlobalFilterUniforms(
    outBuffer: ArrayBuffer,
    params: PackFilterUniformParams
): {
    activeFlags: number;
    unselectedOpacity: number;
    userUnselectedOpacity: number;
    simplifiedLasso: [number, number][] | null;
} {
    const u32 = new Uint32Array(outBuffer, 0, GLOBAL_FILTER_UNIFORM_BYTES / 4);
    const f32 = new Float32Array(outBuffer, 0, GLOBAL_FILTER_UNIFORM_BYTES / 4);
    u32.fill(0);

    const { filter, hasSlotBitmask, camLeft, camTop, projCtx, boundChannelCols, categories } =
        params;

    let activeFlags =
        (hasSlotBitmask ? FILTER_FLAG_HAS_SLOT_MASK : 0) |
        (params.hasEgoSlotBitmask ? FILTER_FLAG_HAS_EGO_MASK : 0);
    let rangeActiveMask = 0;
    let lassoVertCount = 0;
    let catChannels = 0;
    let simplifiedLasso: [number, number][] | null = null;

    const rawUserUnselected =
        filter?.unselectedOpacity !== undefined && Number.isFinite(filter.unselectedOpacity)
            ? filter.unselectedOpacity
            : params.fallbackUnselectedOpacity !== undefined &&
                Number.isFinite(params.fallbackUnselectedOpacity)
              ? params.fallbackUnselectedOpacity
              : 0.0;
    const userUnselectedOpacity = Math.max(0.0, Math.min(1.0, rawUserUnselected));

    if (filter) {
        // 1. 2D Rectangle Brush in active data coordinates -> target camera-relative world bounds
        if (filter.rect) {
            const r = filter.rect;
            if (
                Number.isFinite(r.minX) &&
                Number.isFinite(r.maxX) &&
                Number.isFinite(r.minY) &&
                Number.isFinite(r.maxY)
            ) {
                const p0 = projectDataToWorld64(r.minX, r.minY, projCtx);
                const p1 = projectDataToWorld64(r.maxX, r.maxY, projCtx);
                const relX0 = p0.worldX - camLeft;
                const relX1 = p1.worldX - camLeft;
                const topY0 = camTop - p0.worldY;
                const topY1 = camTop - p1.worldY;

                f32[4] = Math.min(relX0, relX1);
                f32[5] = Math.max(relX0, relX1);
                f32[6] = Math.min(topY0, topY1);
                f32[7] = Math.max(topY0, topY1);
                activeFlags |= FILTER_FLAG_HAS_GLOBAL | FILTER_FLAG_HAS_RECT;
            }
        }

        // 2. 2D Freehand Polygon Lasso (RDP <= 64 vertices) -> target camera-relative world space
        if (filter.lasso && Array.isArray(filter.lasso.points) && filter.lasso.points.length >= 3) {
            const simp = simplifyRdpPolygon(filter.lasso.points, MAX_LASSO_GPU_VERTICES);
            if (simp.length >= 3) {
                simplifiedLasso = simp;
                lassoVertCount = simp.length;
                let minRelX = Infinity;
                let maxRelX = -Infinity;
                let minTopY = Infinity;
                let maxTopY = -Infinity;
                // lassoVerts starts at byte 288 -> float index 72
                const vertBase = 72;
                for (let i = 0; i < simp.length; i++) {
                    const pw = projectDataToWorld64(simp[i][0], simp[i][1], projCtx);
                    const rx = pw.worldX - camLeft;
                    const ty = camTop - pw.worldY;
                    if (rx < minRelX) minRelX = rx;
                    if (rx > maxRelX) maxRelX = rx;
                    if (ty < minTopY) minTopY = ty;
                    if (ty > maxTopY) maxTopY = ty;
                    f32[vertBase + i * 2] = rx;
                    f32[vertBase + i * 2 + 1] = ty;
                }
                f32[8] = minRelX;
                f32[9] = maxRelX;
                f32[10] = minTopY;
                f32[11] = maxTopY;
                activeFlags |= FILTER_FLAG_HAS_GLOBAL | FILTER_FLAG_HAS_LASSO;
            }
        }

        // 3. Numeric Range Predicates (1D-RTO shifted into GPU column space)
        if (filter.ranges) {
            const chanRangesBase = 16; // byte 64 / 4 = 16
            for (const [col, pair] of Object.entries(filter.ranges)) {
                if (!col || !pair || pair.length < 2) continue;
                const rawLo = Math.min(pair[0], pair[1]);
                const rawHi = Math.max(pair[0], pair[1]);
                if (!Number.isFinite(rawLo) || !Number.isFinite(rawHi)) continue;
                const norm = normalizeFilterRangeBounds(col, rawLo, rawHi, projCtx);
                if (norm.kind === 'gx' || norm.kind === 'gy') {
                    const slot = norm.kind === 'gx' ? 4 : 5;
                    f32[chanRangesBase + slot * 4 + 0] = norm.lo;
                    f32[chanRangesBase + slot * 4 + 1] = norm.hi;
                    rangeActiveMask |= 1 << slot;
                    activeFlags |= FILTER_FLAG_HAS_GLOBAL;
                    continue;
                }
                for (let ch = 0; ch < 4; ch++) {
                    if (boundChannelCols[ch] === col) {
                        f32[chanRangesBase + ch * 4 + 0] = norm.lo;
                        f32[chanRangesBase + ch * 4 + 1] = norm.hi;
                        rangeActiveMask |= 1 << ch;
                        activeFlags |= FILTER_FLAG_HAS_GLOBAL;
                        break;
                    }
                }
            }
        }

        // 4. Up to 2 x 512-code Categorical Bitsets (catMask0 @ u32[40..55], catMask1 @ u32[56..71])
        if (filter.categories) {
            let catSlot = 0;
            for (const [col, allowed] of Object.entries(filter.categories)) {
                if (!col || !Array.isArray(allowed) || catSlot >= 2) continue;
                const chIdx = boundChannelCols.indexOf(col);
                if (chIdx < 0) continue;
                packCategoryBitset512(allowed, categories[col], u32, catSlot === 0 ? 40 : 56);
                if (catSlot === 0) {
                    catChannels |= chIdx & 0xff;
                    activeFlags |= FILTER_FLAG_HAS_GLOBAL | FILTER_FLAG_HAS_CAT0;
                } else {
                    catChannels |= (chIdx & 0xff) << 8;
                    activeFlags |= FILTER_FLAG_HAS_GLOBAL | FILTER_FLAG_HAS_CAT1;
                }
                catSlot++;
            }
        }
    }

    const hasAnyUserFilter =
        (activeFlags & (FILTER_FLAG_HAS_GLOBAL | FILTER_FLAG_HAS_SLOT_MASK)) !== 0;
    const egoOp =
        params.egoFocusUnselectedOpacity !== undefined &&
        params.egoFocusUnselectedOpacity !== null &&
        Number.isFinite(params.egoFocusUnselectedOpacity)
            ? Math.max(0.0, Math.min(1.0, params.egoFocusUnselectedOpacity))
            : null;
    const unselectedOpacity =
        egoOp !== null
            ? hasAnyUserFilter && userUnselectedOpacity > 1e-4
                ? Math.min(userUnselectedOpacity, egoOp)
                : egoOp
            : userUnselectedOpacity;

    u32[0] = activeFlags >>> 0;
    u32[1] = lassoVertCount >>> 0;
    u32[2] = rangeActiveMask >>> 0;
    u32[3] = catChannels >>> 0;
    f32[12] = unselectedOpacity;
    f32[13] = userUnselectedOpacity;

    return { activeFlags, unselectedOpacity, userUnselectedOpacity, simplifiedLasso };
}

/** Parses an optional numeric, `BigInt`, or decimal integer `string` `row_id` into exact signed/unsigned 64-bit `BigInt` (`[-2^63, 2^64 - 1]`). */
export function parseExactRowIdBigInt(
    raw: number | bigint | string | undefined | null
): bigint | null {
    if (typeof raw === 'bigint') {
        if (raw < -(1n << 63n) || raw > 0xffffffffffffffffn) return null;
        return raw;
    }
    if (typeof raw === 'number') {
        if (!Number.isFinite(raw)) return null;
        const b = BigInt(Math.trunc(raw));
        if (b < -(1n << 63n) || b > 0xffffffffffffffffn) return null;
        return b;
    }
    if (typeof raw === 'string') {
        const trimmed = raw.trim();
        if (!trimmed || !/^[+-]?\d+$/.test(trimmed)) return null;
        try {
            const b = BigInt(trimmed);
            if (b < -(1n << 63n) || b > 0xffffffffffffffffn) return null;
            return b;
        } catch {
            return null;
        }
    }
    return null;
}

/** Parses an optional numeric, `BigInt`, or decimal integer `string` `row_id` into canonical two's-complement unsigned 64-bit `BigInt` form. */
export function parseOptionalRowId64(
    raw: number | bigint | string | undefined | null
): bigint | null {
    const exact = parseExactRowIdBigInt(raw);
    return exact !== null ? BigInt.asUintN(64, exact) : null;
}

function matchesSingleCategoryValue(
    raw: unknown,
    allowed: ReadonlyArray<string | number>,
    dict: string[] | undefined
): boolean {
    if (allowed.length === 0 || raw === null || raw === undefined) return false;
    for (const item of allowed) {
        if (raw === item) return true;
        if (typeof raw === 'number' && typeof item === 'string' && dict) {
            if (dict[raw] === item) return true;
        } else if (typeof raw === 'string' && typeof item === 'number' && dict) {
            if (dict[item] === raw) return true;
        }
    }
    return false;
}

/** Evaluates non-geometric (`ranges` & `categories`) filter clauses on CPU for an attribute bag. */
function coerceFiniteRangeScalar(raw: unknown): number | null {
    if (raw === null || raw === undefined || typeof raw === 'boolean') {
        return null;
    }
    if (typeof raw === 'number') {
        return Number.isFinite(raw) ? raw : null;
    }
    if (typeof raw === 'string') {
        const trimmed = raw.trim();
        if (!trimmed) return null;
        const parsed = Number(trimmed);
        return Number.isFinite(parsed) ? parsed : null;
    }
    if (typeof raw === 'bigint') {
        const num = Number(raw);
        return Number.isFinite(num) ? num : null;
    }
    return null;
}

function evaluateNonGeoByGetter(
    getAttr: ((col: string) => { ok: boolean; value: unknown }) | null,
    filter: DeepgraphFilter | null,
    categories: Record<string, string[]>,
    spatialX?: number,
    spatialY?: number
): boolean {
    if (!filter) return true;
    if (filter.ranges) {
        for (const [col, pair] of Object.entries(filter.ranges)) {
            if (!pair || pair.length < 2) continue;
            const lo = Math.min(pair[0], pair[1]);
            const hi = Math.max(pair[0], pair[1]);
            if (!Number.isFinite(lo) || !Number.isFinite(hi)) continue;
            if (col === 'x_u16' && spatialX !== undefined) {
                if (!Number.isFinite(spatialX) || spatialX < lo || spatialX > hi) return false;
                continue;
            }
            if (col === 'y_u16' && spatialY !== undefined) {
                if (!Number.isFinite(spatialY) || spatialY < lo || spatialY > hi) return false;
                continue;
            }
            if (!getAttr) return false;
            const entry = getAttr(col);
            if (!entry.ok) return false;
            const v = coerceFiniteRangeScalar(entry.value);
            if (v === null || v < lo || v > hi) return false;
        }
    }
    if (filter.categories) {
        for (const [col, allowed] of Object.entries(filter.categories)) {
            if (!Array.isArray(allowed)) continue;
            if (!getAttr) return false;
            const entry = getAttr(col);
            if (!entry.ok || !matchesSingleCategoryValue(entry.value, allowed, categories[col])) {
                return false;
            }
        }
    }
    return true;
}

export function evaluateNonGeoFilterCpu(
    attributes: Record<string, unknown> | undefined,
    filter: DeepgraphFilter | null,
    categories: Record<string, string[]>,
    spatialX?: number,
    spatialY?: number
): boolean {
    return evaluateNonGeoByGetter(
        attributes ? (col) => ({ ok: true, value: attributes[col] }) : null,
        filter,
        categories,
        spatialX,
        spatialY
    );
}

/** Evaluates non-geometric (`ranges` & `categories`) filter clauses on CPU for row `rowIdx` of a `ColumnarEdgeBatch`. */
export function evaluateNonGeoFilterColumnarCpu(
    rowIdx: number,
    colAttrs: ColumnarEdgeBatch['sourceAttributes'],
    filter: DeepgraphFilter | null,
    categories: Record<string, string[]>,
    spatialX?: number,
    spatialY?: number
): boolean {
    return evaluateNonGeoByGetter(
        colAttrs && rowIdx >= 0
            ? (col) => {
                  const arr = colAttrs[col];
                  return arr && rowIdx < arr.length
                      ? { ok: true, value: arr[rowIdx] }
                      : { ok: false, value: undefined };
              }
            : null,
        filter,
        categories,
        spatialX,
        spatialY
    );
}

/** Evaluates a `DeepgraphFilter` on CPU for a single decoded marker/row (used by `HighlightOverlay` & tests). */
export function evaluatePointMatchesFilterCpu(
    dataX: number,
    dataY: number,
    attributes: Record<string, unknown>,
    filter: DeepgraphFilter | null,
    categories: Record<string, string[]>,
    activeFilteredRowIds?: ReadonlySet<bigint> | null,
    rowIdBigInt?: bigint,
    spatialX?: number,
    spatialY?: number
): boolean {
    if (activeFilteredRowIds && rowIdBigInt !== undefined) {
        if (!activeFilteredRowIds.has(rowIdBigInt)) return false;
    }
    if (!filter) return true;

    if (filter.rect) {
        const loX = Math.min(filter.rect.minX, filter.rect.maxX);
        const hiX = Math.max(filter.rect.minX, filter.rect.maxX);
        const loY = Math.min(filter.rect.minY, filter.rect.maxY);
        const hiY = Math.max(filter.rect.minY, filter.rect.maxY);
        if (dataX < loX || dataX > hiX || dataY < loY || dataY > hiY) return false;
    }

    if (filter.lasso && filter.lasso.points.length >= 3) {
        const simp = simplifyRdpPolygon(filter.lasso.points, MAX_LASSO_GPU_VERTICES);
        if (simp.length >= 3 && !pointInPolygon2D(dataX, dataY, simp)) {
            return false;
        }
    }

    return evaluateNonGeoFilterCpu(attributes, filter, categories, spatialX, spatialY);
}

/**
 * Shared `GlobalFilterUniforms` struct + 64-vertex even-odd polygon lasso WGSL helpers
 * bound with `0` storage buffers (`EdgeOverlay`, `ComputeRasterizer`, `PickingLayer`).
 */
export function buildGlobalFilterUniformsAndLassoWGSL(filterBinding: number): string {
    return /* wgsl */ `
struct GlobalFilterUniforms {
    header: vec4<u32>,
    rectRelBounds: vec4<f32>,
    lassoRelAabb: vec4<f32>,
    styleParams: vec4<f32>,
    chanRanges: array<vec4<f32>, 6>,
    catMask0: array<vec4<u32>, 4>,
    catMask1: array<vec4<u32>, 4>,
    lassoVerts: array<vec4<f32>, 32>,
    _tail: array<vec4<f32>, 14>,
};

@group(0) @binding(${filterBinding}) var<uniform> filterU: GlobalFilterUniforms;

fn get_lasso_vert(idx: u32) -> vec2<f32> {
    let pair = filterU.lassoVerts[idx >> 1u];
    if ((idx & 1u) == 0u) {
        return pair.xy;
    }
    return pair.zw;
}

fn eval_lasso_contains(px: f32, py: f32, nVerts: u32) -> bool {
    if (nVerts < 3u) {
        return false;
    }
    var inside = false;
    var j = nVerts - 1u;
    for (var k = 0u; k < nVerts; k = k + 1u) {
        let vk = get_lasso_vert(k);
        let vj = get_lasso_vert(j);
        let condY = (vk.y > py) != (vj.y > py);
        if (condY) {
            let xCross = ((vj.x - vk.x) * (py - vk.y)) / (vj.y - vk.y) + vk.x;
            if (px < xCross) {
                inside = !inside;
            }
        }
        j = k;
    }
    return inside;
}
`;
}

export function bgEntry(
    binding: number,
    buffer: GPUBuffer,
    size?: number
): GPUBindGroupEntry {
    return { binding, resource: size ? { buffer, offset: 0, size } : { buffer } };
}

export function compBglEntry(
    binding: number,
    type: GPUBufferBindingType = 'read-only-storage',
    minBindingSize?: number,
    hasDynamicOffset?: boolean
): GPUBindGroupLayoutEntry {
    return {
        binding,
        visibility: GPUShaderStage.COMPUTE,
        buffer: {
            type,
            ...(hasDynamicOffset ? { hasDynamicOffset } : {}),
            ...(minBindingSize ? { minBindingSize } : {}),
        },
    };
}

export const SHARED_PCG_RTC_WGSL = /* wgsl */ `
fn pcg_hash(v_in: u32) -> f32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return f32((word >> 22u) ^ word) / 4294967295.0;
}

fn project_non_spatial_rtc(
    val: f32,
    domMin: f32,
    domMax: f32,
    rtcAnchor: f32,
    rtcScale: f32,
    isLiteral: bool
) -> f32 {
    let effVal = select(clamp(val, min(domMin, domMax), max(domMin, domMax)), val, isLiteral);
    if (rtcScale == 0.0) {
        return rtcAnchor;
    }
    return (effVal - rtcAnchor) * rtcScale;
}
`;

/**
 * Shared WGSL struct definitions & predicates injected into both `ComputeRasterizer`
 * (`@binding(10..12)`) and `PickingLayer` (`@binding(9..11)`).
 */
export function buildSharedFilterWGSL(
    filterBinding: number,
    userMaskBinding: number,
    egoMaskBinding = userMaskBinding + 1
): string {
    return /* wgsl */ `
${buildGlobalFilterUniformsAndLassoWGSL(filterBinding)}

struct SlotVisibilityMask {
    words: array<vec4<u32>, 2048>,
};

@group(0) @binding(${userMaskBinding}) var<uniform> rowMaskU: SlotVisibilityMask;
@group(0) @binding(${egoMaskBinding}) var<uniform> egoRowMaskU: SlotVisibilityMask;

fn eval_cat_channel_val(
    ch: u32,
    cVal: f32, hasC: bool,
    sVal: f32, hasS: bool,
    xVal: f32, hasX: bool,
    yVal: f32, hasY: bool,
    outVal: ptr<function, f32>
) -> bool {
    if (ch == 0u) { (*outVal) = cVal; return hasC; }
    if (ch == 1u) { (*outVal) = sVal; return hasS; }
    if (ch == 2u) { (*outVal) = xVal; return hasX; }
    (*outVal) = yVal;
    return hasY;
}

fn eval_user_slot_mask_selected(localMaskIdx: u32) -> bool {
    let activeFlags = filterU.header.x;
    if ((activeFlags & 2u) == 0u) {
        return true;
    }
    if (localMaskIdx >= 262144u) {
        return false;
    }
    let w = rowMaskU.words[localMaskIdx >> 7u][(localMaskIdx >> 5u) & 3u];
    return ((w >> (localMaskIdx & 31u)) & 1u) != 0u;
}

fn eval_ego_slot_mask_selected(localMaskIdx: u32) -> bool {
    let activeFlags = filterU.header.x;
    if ((activeFlags & 64u) == 0u) {
        return true;
    }
    if (localMaskIdx >= 262144u) {
        return false;
    }
    let w = egoRowMaskU.words[localMaskIdx >> 7u][(localMaskIdx >> 5u) & 3u];
    return ((w >> (localMaskIdx & 31u)) & 1u) != 0u;
}

fn eval_slot_mask_selected(localMaskIdx: u32) -> bool {
    return eval_user_slot_mask_selected(localMaskIdx) && eval_ego_slot_mask_selected(localMaskIdx);
}

fn eval_global_filter_clauses(
    targetRelX: f32,
    targetFromTopY: f32,
    globalX: f32,
    globalY: f32,
    cVal: f32, hasC: bool,
    sVal: f32, hasS: bool,
    xVal: f32, hasX: bool,
    yVal: f32, hasY: bool
) -> bool {
    let activeFlags = filterU.header.x;
    if ((activeFlags & 1u) == 0u) {
        return true;
    }

    if ((activeFlags & 4u) != 0u) {
        if (targetRelX < filterU.rectRelBounds.x || targetRelX > filterU.rectRelBounds.y ||
            targetFromTopY < filterU.rectRelBounds.z || targetFromTopY > filterU.rectRelBounds.w) {
            return false;
        }
    }

    if ((activeFlags & 8u) != 0u) {
        if (targetRelX < filterU.lassoRelAabb.x || targetRelX > filterU.lassoRelAabb.y ||
            targetFromTopY < filterU.lassoRelAabb.z || targetFromTopY > filterU.lassoRelAabb.w) {
            return false;
        }
        if (!eval_lasso_contains(targetRelX, targetFromTopY, filterU.header.y)) {
            return false;
        }
    }

    let rangeMask = filterU.header.z;
    if (rangeMask != 0u) {
        if ((rangeMask & 1u) != 0u) {
            if (!hasC || !(cVal == cVal) || cVal < filterU.chanRanges[0].x || cVal > filterU.chanRanges[0].y) {
                return false;
            }
        }
        if ((rangeMask & 2u) != 0u) {
            if (!hasS || !(sVal == sVal) || sVal < filterU.chanRanges[1].x || sVal > filterU.chanRanges[1].y) {
                return false;
            }
        }
        if ((rangeMask & 4u) != 0u) {
            if (!hasX || !(xVal == xVal) || xVal < filterU.chanRanges[2].x || xVal > filterU.chanRanges[2].y) {
                return false;
            }
        }
        if ((rangeMask & 8u) != 0u) {
            if (!hasY || !(yVal == yVal) || yVal < filterU.chanRanges[3].x || yVal > filterU.chanRanges[3].y) {
                return false;
            }
        }
        if ((rangeMask & 16u) != 0u) {
            if (globalX < filterU.chanRanges[4].x || globalX > filterU.chanRanges[4].y) {
                return false;
            }
        }
        if ((rangeMask & 32u) != 0u) {
            if (globalY < filterU.chanRanges[5].x || globalY > filterU.chanRanges[5].y) {
                return false;
            }
        }
    }

    if ((activeFlags & 16u) != 0u) {
        var cv0 = 0.0;
        let ok0 = eval_cat_channel_val(
            filterU.header.w & 0xFFu,
            cVal, hasC, sVal, hasS, xVal, hasX, yVal, hasY, &cv0
        );
        if (!ok0 || !(cv0 == cv0) || cv0 < -0.25 || cv0 >= 511.5) {
            return false;
        }
        let code0 = u32(cv0 + 0.5);
        if (abs(cv0 - f32(code0)) > 0.05) {
            return false;
        }
        let w0 = filterU.catMask0[code0 >> 7u][(code0 >> 5u) & 3u];
        if (((w0 >> (code0 & 31u)) & 1u) == 0u) {
            return false;
        }
    }

    if ((activeFlags & 32u) != 0u) {
        var cv1 = 0.0;
        let ok1 = eval_cat_channel_val(
            (filterU.header.w >> 8u) & 0xFFu,
            cVal, hasC, sVal, hasS, xVal, hasX, yVal, hasY, &cv1
        );
        if (!ok1 || !(cv1 == cv1) || cv1 < -0.25 || cv1 >= 511.5) {
            return false;
        }
        let code1 = u32(cv1 + 0.5);
        if (abs(cv1 - f32(code1)) > 0.05) {
            return false;
        }
        let w1 = filterU.catMask1[code1 >> 7u][(code1 >> 5u) & 3u];
        if (((w1 >> (code1 & 31u)) & 1u) == 0u) {
            return false;
        }
    }

    return true;
}

fn eval_user_filter_selected(
    localMaskIdx: u32,
    targetRelX: f32,
    targetFromTopY: f32,
    globalX: f32,
    globalY: f32,
    cVal: f32, hasC: bool,
    sVal: f32, hasS: bool,
    xVal: f32, hasX: bool,
    yVal: f32, hasY: bool
) -> bool {
    if (!eval_user_slot_mask_selected(localMaskIdx)) {
        return false;
    }
    return eval_global_filter_clauses(
        targetRelX,
        targetFromTopY,
        globalX,
        globalY,
        cVal, hasC,
        sVal, hasS,
        xVal, hasX,
        yVal, hasY
    );
}

fn eval_filter_selected(
    localMaskIdx: u32,
    targetRelX: f32,
    targetFromTopY: f32,
    globalX: f32,
    globalY: f32,
    cVal: f32, hasC: bool,
    sVal: f32, hasS: bool,
    xVal: f32, hasX: bool,
    yVal: f32, hasY: bool
) -> bool {
    if (!eval_ego_slot_mask_selected(localMaskIdx)) {
        return false;
    }
    return eval_user_filter_selected(
        localMaskIdx,
        targetRelX,
        targetFromTopY,
        globalX,
        globalY,
        cVal, hasC,
        sVal, hasS,
        xVal, hasX,
        yVal, hasY
    );
}
`;
}

class GpuSlotMaskChannel {
    public active = false;
    public buffer: GPUBuffer | null = null;
    public allocatedSlices = 0;
    public overflowSlices = new Map<number, number[]>();
    public freeExtraIndices: number[] = [];
    public cpuMaskWords = new Map<number, Uint32Array[]>();
    public cpuCatBitsets = new Map<number, Record<string, Uint32Array>>();
    public nextExtraIdx = 0;

    private readonly label: string;
    private readonly maxSlots: number;

    constructor(label: string, maxSlots: number) {
        this.label = label;
        this.maxSlots = maxSlots;
    }

    public getDynamicOffset(slotIdx: number, chunkIdx = 0): number {
        if (!this.active || !this.buffer) {
            return 0;
        }
        if (chunkIdx === 0) {
            return slotIdx * SLOT_MASK_SLICE_BYTES;
        }
        const extras = this.overflowSlices.get(slotIdx);
        const sliceIdx = extras?.[chunkIdx - 1] ?? slotIdx;
        return sliceIdx * SLOT_MASK_SLICE_BYTES;
    }

    public ensureCapacity(device: GPUDevice, requiredSlices: number): boolean {
        if (this.buffer && this.allocatedSlices >= requiredSlices) {
            return false;
        }
        const targetSlices = Math.max(this.maxSlots, requiredSlices);
        const maxBuf = Number(device.limits?.maxBufferSize ?? 268_435_456);
        const alignedMaxBuf = Math.floor(maxBuf / 256) * 256;
        const byteSize = Math.max(
            SLOT_MASK_SLICE_BYTES,
            Math.min(alignedMaxBuf, targetSlices * SLOT_MASK_SLICE_BYTES)
        );
        const nextBuf = device.createBuffer({
            label: this.label,
            size: byteSize,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        if (this.buffer) {
            const copyBytes = Math.min(this.buffer.size, byteSize);
            const enc = device.createCommandEncoder({
                label: `${this.label}_GrowCopy`,
            });
            enc.copyBufferToBuffer(this.buffer, 0, nextBuf, 0, copyBytes);
            device.queue.submit([enc.finish()]);
            this.buffer.destroy();
        }
        this.buffer = nextBuf;
        this.allocatedSlices = Math.floor(byteSize / SLOT_MASK_SLICE_BYTES);
        return true;
    }

    public enable(device: GPUDevice): boolean {
        const grew = this.ensureCapacity(device, this.maxSlots);
        let toggled = false;
        if (!this.active) {
            this.active = true;
            toggled = true;
        }
        return grew || toggled;
    }

    public clearAll(): boolean {
        const hadBuf = this.buffer !== null || this.active;
        this.active = false;
        this.overflowSlices.clear();
        this.freeExtraIndices.length = 0;
        this.cpuMaskWords.clear();
        this.cpuCatBitsets.clear();
        this.nextExtraIdx = 0;
        if (this.buffer) {
            this.buffer.destroy();
            this.buffer = null;
            this.allocatedSlices = 0;
        }
        return hadBuf;
    }

    private releaseOverflow(slotIdx: number): void {
        const existing = this.overflowSlices.get(slotIdx);
        if (existing) {
            for (let i = existing.length - 1; i >= 0; i--) {
                this.freeExtraIndices.push(existing[i]);
            }
            this.overflowSlices.delete(slotIdx);
        }
    }

    public clearSingleSlot(device: GPUDevice, slotIdx: number, zeroSlice: Uint32Array): void {
        this.releaseOverflow(slotIdx);
        this.cpuMaskWords.delete(slotIdx);
        this.cpuCatBitsets.delete(slotIdx);
        if (
            this.active &&
            this.buffer &&
            (slotIdx + 1) * SLOT_MASK_SLICE_BYTES <= this.buffer.size
        ) {
            device.queue.writeBuffer(
                this.buffer,
                slotIdx * SLOT_MASK_SLICE_BYTES,
                zeroSlice.buffer,
                zeroSlice.byteOffset,
                zeroSlice.byteLength
            );
        }
    }

    public isRowSelected(slotIdx: number, rawRowIdx: number): boolean {
        if (!this.active) return true;
        if (rawRowIdx < 0) return false;
        const slices = this.cpuMaskWords.get(slotIdx);
        if (!slices || slices.length === 0) return false;
        const sliceIdx = Math.floor(rawRowIdx / SLOT_MASK_ROWS_PER_SLICE);
        const localIdx = rawRowIdx - sliceIdx * SLOT_MASK_ROWS_PER_SLICE;
        const words = slices[sliceIdx];
        if (!words || localIdx >>> 5 >= words.length) return false;
        return ((words[localIdx >>> 5] >>> (localIdx & 31)) & 1) !== 0;
    }

    public writeSlotSlices(
        device: GPUDevice,
        slotIdx: number,
        slices: ReadonlyArray<ArrayBuffer>,
        zeroSlice: Uint32Array,
        catBitsets?: Record<string, Uint32Array>
    ): boolean {
        if (slotIdx < 0 || slotIdx >= this.maxSlots) return false;
        if (slices.length === 0) {
            if (this.active) {
                this.clearSingleSlot(device, slotIdx, zeroSlice);
            }
            return false;
        }
        let changedBuf = this.enable(device);
        if (!this.buffer) return changedBuf;

        const extraCount = Math.max(0, slices.length - 1);
        let extraIndices: number[] | undefined;
        if (extraCount > 0) {
            extraIndices = this.overflowSlices.get(slotIdx);
            if (!extraIndices) {
                extraIndices = [];
                this.overflowSlices.set(slotIdx, extraIndices);
            }
            while (extraIndices.length > extraCount) {
                this.freeExtraIndices.push(extraIndices.pop()!);
            }
            while (extraIndices.length < extraCount) {
                const reused = this.freeExtraIndices.pop();
                extraIndices.push(
                    reused !== undefined ? reused : this.maxSlots + this.nextExtraIdx++
                );
            }
            let maxSliceIdx = slotIdx;
            for (const idx of extraIndices) {
                if (idx > maxSliceIdx) maxSliceIdx = idx;
            }
            if (this.ensureCapacity(device, maxSliceIdx + 1)) {
                changedBuf = true;
            }
        } else {
            this.releaseOverflow(slotIdx);
        }

        const cpuMirrors: Uint32Array[] = [];
        for (let c = 0; c < slices.length; c++) {
            const targetSlice = c === 0 ? slotIdx : extraIndices![c - 1];
            const byteOffset = targetSlice * SLOT_MASK_SLICE_BYTES;
            const buf = slices[c];
            if (buf.byteLength === SLOT_MASK_SLICE_BYTES) {
                // Keep a compact CPU copy (`32 KiB`) so `releaseTileCpuBuffers` can drop `tile.rowMaskSlices`
                const cpuCopy = new Uint32Array(buf.slice(0));
                cpuMirrors.push(cpuCopy);
                if (byteOffset + SLOT_MASK_SLICE_BYTES <= this.buffer.size) {
                    device.queue.writeBuffer(
                        this.buffer,
                        byteOffset,
                        cpuCopy.buffer,
                        0,
                        SLOT_MASK_SLICE_BYTES
                    );
                }
            } else {
                const padded = new Uint32Array(SLOT_MASK_SLICE_BYTES / 4);
                new Uint8Array(padded.buffer).set(
                    new Uint8Array(buf, 0, Math.min(buf.byteLength, SLOT_MASK_SLICE_BYTES))
                );
                cpuMirrors.push(padded);
                if (byteOffset + SLOT_MASK_SLICE_BYTES <= this.buffer.size) {
                    device.queue.writeBuffer(this.buffer, byteOffset, padded);
                }
            }
        }
        this.cpuMaskWords.set(slotIdx, cpuMirrors);
        if (catBitsets) {
            this.cpuCatBitsets.set(slotIdx, catBitsets);
        } else {
            this.cpuCatBitsets.delete(slotIdx);
        }
        return changedBuf;
    }

    public getRetainedCpuBytes(): number {
        let bytes = 0;
        for (const slices of this.cpuMaskWords.values()) {
            for (let i = 0; i < slices.length; i++) {
                bytes += slices[i].byteLength;
            }
        }
        for (const catMap of this.cpuCatBitsets.values()) {
            for (const words of Object.values(catMap)) {
                bytes += words.byteLength;
            }
        }
        return bytes;
    }
}

/**
 * Shared owner of `@binding(10)` (`GlobalFilterUniforms`, `1 KiB`), `@binding(11)`
 * (`user` `SlotVisibilityMask`, `32 KiB`/slot lazy), and `@binding(12)` (`ego` `SlotVisibilityMask`,
 * `32 KiB`/slot lazy; `32 KiB` shared `dummyAllOnesMaskBuffer` when idle).
 */
export class FilterGpuResources {
    private device: GPUDevice;
    private maxSlots: number;

    public globalFilterBuffer: GPUBuffer | null = null;
    public dummyAllOnesMaskBuffer: GPUBuffer | null = null;
    private userMaskChannel: GpuSlotMaskChannel;
    private egoMaskChannel: GpuSlotMaskChannel;

    private stagingBuffer = new ArrayBuffer(GLOBAL_FILTER_UNIFORM_BYTES);
    private zeroSlice = new Uint32Array(SLOT_MASK_SLICE_BYTES / 4);

    public currentFilter: DeepgraphFilter | null = null;
    public baseUnselectedOpacity = 0.0;
    public egoFocusUnselectedOpacity: number | null = null;
    public lastActiveFlags = 0;
    public lastUnselectedOpacity = 0.0;
    public lastUserUnselectedOpacity = 0.0;
    public maskBufferGeneration = 1;
    public maskContentGeneration = 1;
    public nonGeoFilterRevision = 0;
    private cachedCatGen = -1;
    private cachedCats = new Map<string, Uint32Array | null>();
    private lastCats = new Map<string, Uint32Array>();

    private initialized = false;
    private disposed = false;

    constructor(device: GPUDevice, maxSlots: number) {
        this.device = device;
        this.maxSlots = Math.max(64, maxSlots);
        this.userMaskChannel = new GpuSlotMaskChannel(
            'FilterGpuResources_UserSlotVisibilityMasks',
            this.maxSlots
        );
        this.egoMaskChannel = new GpuSlotMaskChannel(
            'FilterGpuResources_EgoSlotVisibilityMasks',
            this.maxSlots
        );
    }

    public get hasUserSlotBitmask(): boolean {
        return this.userMaskChannel.active;
    }

    public set hasUserSlotBitmask(val: boolean) {
        this.userMaskChannel.active = val;
    }

    public get hasEgoSlotBitmask(): boolean {
        return this.egoMaskChannel.active;
    }

    public set hasEgoSlotBitmask(val: boolean) {
        this.egoMaskChannel.active = val;
    }

    public get hasSlotBitmask(): boolean {
        return this.userMaskChannel.active || this.egoMaskChannel.active;
    }

    public init(): boolean {
        if (this.disposed) return false;
        if (this.initialized) return true;

        this.globalFilterBuffer = this.device.createBuffer({
            label: 'FilterGpuResources_GlobalUniforms_1KB',
            size: GLOBAL_FILTER_UNIFORM_BYTES,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        this.dummyAllOnesMaskBuffer = this.device.createBuffer({
            label: 'FilterGpuResources_DummyAllOnesMask_32KB',
            size: SLOT_MASK_SLICE_BYTES,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        const allOnes = new Uint32Array(SLOT_MASK_SLICE_BYTES / 4).fill(0xffffffff);
        this.device.queue.writeBuffer(this.dummyAllOnesMaskBuffer, 0, allOnes);

        this.initialized = true;
        return true;
    }

    private getChannelBuffer(ch: GpuSlotMaskChannel): GPUBuffer | null {
        if (!this.init()) return null;
        return ch.active && ch.buffer ? ch.buffer : this.dummyAllOnesMaskBuffer;
    }

    public getActiveUserMaskBuffer(): GPUBuffer | null {
        return this.getChannelBuffer(this.userMaskChannel);
    }

    public getActiveEgoMaskBuffer(): GPUBuffer | null {
        return this.getChannelBuffer(this.egoMaskChannel);
    }

    public getActiveMaskBuffer(): GPUBuffer | null {
        return this.getActiveUserMaskBuffer();
    }

    public getUserMaskDynamicOffset(slotIdx: number, chunkIdx = 0): number {
        return this.userMaskChannel.getDynamicOffset(slotIdx, chunkIdx);
    }

    public getEgoMaskDynamicOffset(slotIdx: number, chunkIdx = 0): number {
        return this.egoMaskChannel.getDynamicOffset(slotIdx, chunkIdx);
    }

    public getMaskDynamicOffset(slotIdx: number, chunkIdx = 0): number {
        return this.userMaskChannel.getDynamicOffset(slotIdx, chunkIdx);
    }

    public bumpNonGeoFilterRevision(): void {
        this.nonGeoFilterRevision++;
    }

    private enableChannel(ch: GpuSlotMaskChannel): void {
        if (this.disposed) return;
        this.init();
        if (ch.enable(this.device)) this.maskBufferGeneration++;
        this.maskContentGeneration++;
        this.nonGeoFilterRevision++;
    }

    private clearChannel(ch: GpuSlotMaskChannel): void {
        if (ch.clearAll()) this.maskBufferGeneration++;
        this.maskContentGeneration++;
        this.nonGeoFilterRevision++;
    }

    public enableUserSlotBitmasks(): void {
        this.lastCats.clear();
        this.enableChannel(this.userMaskChannel);
    }

    public enableEgoSlotBitmasks(): void {
        this.enableChannel(this.egoMaskChannel);
    }

    public enableSlotBitmasks(): void {
        this.enableUserSlotBitmasks();
    }

    public clearUserSlotBitmasks(): void {
        this.lastCats.clear();
        this.clearChannel(this.userMaskChannel);
    }

    public clearEgoSlotBitmasks(): void {
        this.clearChannel(this.egoMaskChannel);
    }

    public clearSlotBitmasks(): void {
        this.lastCats.clear();
        const u = this.userMaskChannel.clearAll();
        const e = this.egoMaskChannel.clearAll();
        if (u || e) this.maskBufferGeneration++;
        this.maskContentGeneration++;
        this.nonGeoFilterRevision++;
    }

    public clearSingleUserSlotMask(slotIdx: number): void {
        this.userMaskChannel.clearSingleSlot(this.device, slotIdx, this.zeroSlice);
        this.maskContentGeneration++;
    }

    public clearSingleEgoSlotMask(slotIdx: number): void {
        this.egoMaskChannel.clearSingleSlot(this.device, slotIdx, this.zeroSlice);
        this.maskContentGeneration++;
    }

    public clearSingleSlotMask(slotIdx: number): void {
        this.clearSingleUserSlotMask(slotIdx);
        this.clearSingleEgoSlotMask(slotIdx);
    }

    public isUserSlotRowSelected(slotIdx: number, rawRowIdx: number): boolean {
        return this.userMaskChannel.isRowSelected(slotIdx, rawRowIdx);
    }

    public isEgoSlotRowSelected(slotIdx: number, rawRowIdx: number): boolean {
        return this.egoMaskChannel.isRowSelected(slotIdx, rawRowIdx);
    }

    public isSlotRowSelected(slotIdx: number, rawRowIdx: number): boolean {
        return (
            this.userMaskChannel.isRowSelected(slotIdx, rawRowIdx) &&
            this.egoMaskChannel.isRowSelected(slotIdx, rawRowIdx)
        );
    }

    private writeChannelSlices(
        ch: GpuSlotMaskChannel,
        slotIdx: number,
        slices: ReadonlyArray<ArrayBuffer>,
        catBitsets?: Record<string, Uint32Array>
    ): void {
        if (this.disposed) return;
        this.init();
        if (ch.writeSlotSlices(this.device, slotIdx, slices, this.zeroSlice, catBitsets)) {
            this.maskBufferGeneration++;
        }
        this.maskContentGeneration++;
    }

    public writeUserSlotMaskSlices(
        slotIdx: number,
        slices: ReadonlyArray<ArrayBuffer>,
        catBitsets?: Record<string, Uint32Array>
    ): void {
        this.writeChannelSlices(this.userMaskChannel, slotIdx, slices, catBitsets);
    }

    public writeEgoSlotMaskSlices(slotIdx: number, slices: ReadonlyArray<ArrayBuffer>): void {
        this.writeChannelSlices(this.egoMaskChannel, slotIdx, slices);
    }

    public writeSlotMaskSlices(
        slotIdx: number,
        slices: ReadonlyArray<ArrayBuffer>,
        catBitsets?: Record<string, Uint32Array>
    ): void {
        this.writeUserSlotMaskSlices(slotIdx, slices, catBitsets);
    }

    /** $O(1)$-amortized category presence test against worker-compiled `512-bit` slot bitsets. */
    public isUserMaskCategoryPresent(
        colName: string,
        catValue: unknown,
        dictionaries: Record<string, string[]>
    ): boolean | null {
        const dict = dictionaries[colName];
        if (!dict || dict.length === 0 || dict.length > MAX_GPU_CATEGORY_CODES) return null;
        let code = -1;
        if (typeof catValue === 'number' && Number.isInteger(catValue)) {
            code = catValue;
        } else if (typeof catValue === 'string') {
            code = dict.indexOf(catValue);
            if (code < 0) {
                const trimmed = catValue.trim();
                if (trimmed !== catValue) code = dict.indexOf(trimmed);
            }
        }
        if (code < 0 || code >= dict.length) return false;

        if (this.cachedCatGen !== this.maskContentGeneration) {
            this.cachedCatGen = this.maskContentGeneration;
            this.cachedCats.clear();
        }

        let merged = this.cachedCats.get(colName);
        if (merged === undefined) {
            const wordLen = MAX_GPU_CATEGORY_CODES >>> 5;
            let slotsWithCol = 0;
            const acc = new Uint32Array(wordLen);
            for (const slotCats of this.userMaskChannel.cpuCatBitsets.values()) {
                const slotWords = slotCats[colName];
                if (!slotWords) continue;
                slotsWithCol++;
                const n = Math.min(wordLen, slotWords.length);
                for (let w = 0; w < n; w++) acc[w] = (acc[w] | slotWords[w]) >>> 0;
            }
            if (slotsWithCol > 0) {
                merged = acc;
                this.lastCats.set(colName, acc);
            } else {
                merged =
                    this.userMaskChannel.cpuMaskWords.size === 0
                        ? (this.lastCats.get(colName) ?? acc)
                        : null;
            }
            this.cachedCats.set(colName, merged);
        }
        return merged ? ((merged[code >>> 5] >>> (code & 31)) & 1) !== 0 : null;
    }

    /** Effective user-filter `unselectedOpacity` (`0..1`), independent of click ego-focus dimming. */
    public getEffectiveUserUnselectedOpacity(): number {
        const f = this.currentFilter;
        const raw =
            f?.unselectedOpacity !== undefined && Number.isFinite(f.unselectedOpacity)
                ? f.unselectedOpacity
                : this.baseUnselectedOpacity;
        return Math.max(0.0, Math.min(1.0, raw));
    }

    /** Updates `globalFilterBuffer` for the current camera & encoding frame. */
    public updateFrameUniforms(
        camera: Camera2D,
        tileStore: TileGpuStore,
        projCtx: AxisProjectionContext,
        boundChannelCols: [string, string, string, string]
    ): { isFilterActive: boolean; useTwoPassDim: boolean } {
        if (!this.init() || !this.globalFilterBuffer) {
            return { isFilterActive: false, useTwoPassDim: false };
        }

        const camLeft = camera.position.x + camera.left / camera.zoom;
        const camTop = camera.position.y + camera.top / camera.zoom;

        const packed = packGlobalFilterUniforms(this.stagingBuffer, {
            filter: this.currentFilter,
            hasSlotBitmask: this.userMaskChannel.active,
            hasEgoSlotBitmask: this.egoMaskChannel.active,
            camLeft,
            camTop,
            projCtx,
            boundChannelCols,
            categories: tileStore.categoricalDictionaries,
            fallbackUnselectedOpacity: this.baseUnselectedOpacity,
            egoFocusUnselectedOpacity: this.egoFocusUnselectedOpacity,
        });

        this.lastActiveFlags = packed.activeFlags;
        this.lastUnselectedOpacity = packed.unselectedOpacity;
        this.lastUserUnselectedOpacity = packed.userUnselectedOpacity;
        this.device.queue.writeBuffer(
            this.globalFilterBuffer,
            0,
            this.stagingBuffer,
            0,
            GLOBAL_FILTER_UNIFORM_BYTES
        );

        const isFilterActive = packed.activeFlags !== 0;
        const modeSupportsDim = tileStore.computeMode === 0 || tileStore.computeMode === 1;
        const useTwoPassDim =
            isFilterActive && modeSupportsDim && packed.unselectedOpacity > 1e-4;

        return { isFilterActive, useTwoPassDim };
    }

    public getLiveGpuBytes(): number {
        return (
            (this.globalFilterBuffer?.size ?? 0) +
            (this.dummyAllOnesMaskBuffer?.size ?? 0) +
            (this.userMaskChannel.buffer?.size ?? 0) +
            (this.egoMaskChannel.buffer?.size ?? 0)
        );
    }

    public getRetainedCpuBytes(): number {
        return (
            this.stagingBuffer.byteLength +
            this.zeroSlice.byteLength +
            this.userMaskChannel.getRetainedCpuBytes() +
            this.egoMaskChannel.getRetainedCpuBytes()
        );
    }

    public dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        if (this.globalFilterBuffer) {
            this.globalFilterBuffer.destroy();
            this.globalFilterBuffer = null;
        }
        if (this.dummyAllOnesMaskBuffer) {
            this.dummyAllOnesMaskBuffer.destroy();
            this.dummyAllOnesMaskBuffer = null;
        }
        this.userMaskChannel.clearAll();
        this.egoMaskChannel.clearAll();
        this.cachedCats.clear();
        this.lastCats.clear();
        this.initialized = false;
    }
}
