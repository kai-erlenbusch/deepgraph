import {
    hasTrailingIpcEos,
    isKnownV02LaneKind,
    parseArrowSchemaFields,
    type LanePackingMode,
    type ParsedArrowSchemaField,
    type V02LaneKind,
} from './ipcUnpack.ts';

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
    fieldTypes?: Record<string, string>;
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
    const fieldTypes: Record<string, string> = {};
    for (const f of parsedSchema) {
        if (/^(u?int(8|16|32|64))$/i.test(f.type)) intFieldNames.add(f.name);
        if (f.name !== 'x_u16' && f.name !== 'y_u16' && f.name !== 'z' && f.name !== 'row_id') {
            fieldTypes[f.name] = f.type;
        }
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
        fieldTypes,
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
