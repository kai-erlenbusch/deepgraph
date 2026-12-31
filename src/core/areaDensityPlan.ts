import type { ResolvedMode2AreaData } from '../PMTilesClient.ts';
import type {
    ColorScaleName,
    CustomColorStops,
    DensityAccuracy,
    DensityInfo,
    DensityReason,
} from '../lib/types.ts';

/**
 * Archive capability probe supplied by `DatasetSession` when evaluating `"area"` grid
 * eligibility and `DensityInfo` on the main thread.
 */
export interface AreaSummaryCatalogProbe {
    /** Whether the loaded archive contains any v0.2 `"area"` summary grid lanes at all. */
    hasAnyAreaGrids: boolean;
    /** Whether an unweighted `"area"` sum lane exists for `colorField` (`Mode 2` mean-field). */
    hasMode2AreaMatch(colorField: string): boolean;
    /**
     * Whether a `"area"` grid (and any required flux / smooth colour sum lane) exists
     * for `(sizeField, reqPow10, colorField)` under `sampleGain`.
     */
    hasMode0SplitAreaMatch(
        sizeField: string,
        reqPow10: number,
        colorField: string,
        sampleGain: false | 'tile' | 'local'
    ): boolean;
}

export interface LinearFluxPlanSummary {
    pow10: number;
    sampleGain: false | 'tile' | 'local';
}

export interface AreaDensityPlanInput {
    hasDataset: boolean;
    xField: string;
    yField: string;
    /** Optional currently drawn axes when `xField`/`yField` reflect a pending target config. */
    drawnXField?: string;
    drawnYField?: string;
    colorField: string;
    colorScale?: ColorScaleName | CustomColorStops;
    /** Active `[colorMin, colorMax]` domain in true data units (used to detect clipped stored colour sums). */
    colorDomain?: readonly [number, number];
    /** Archive `[min, max]` bounds of `colorField` in true data units (used to detect clipped stored colour sums). */
    colorStatBounds?: readonly [number, number] | null;
    /** Active `Mode 2` unclamped accumulation span `[encMin, encMax]` in true data units (optional). */
    mode2EncBounds?: readonly [number, number] | null;
    sizeField: string;
    isCategorical: boolean;
    /** Optional dictionary size for `colorField` (`<= 1` single-category columns use neutral single colour). */
    categoryCount?: number;
    computeMode: number;
    isOpticalPipeline: boolean;
    /** Whether `opticalTone?.fluxModel` is configured (even if rejected due to negative `size` min). */
    hasFluxModelConfig?: boolean;
    fluxParams: LinearFluxPlanSummary | null;
    isTransitioning: boolean;
    hasQueuedAxes: boolean;
    hasPendingLanesState: boolean;
    hasRowFilter: boolean;
    /** Whether every row of the archive is currently loaded and drawn (`readyRows >= totalRows`). */
    allArchiveRowsDrawn?: boolean;
    /** Optional archive catalog probe (`DatasetSession`); omitted in GPU-only `ComputeRasterizer.render`. */
    catalog?: AreaSummaryCatalogProbe | null;
}

export interface AreaDensityPlan {
    isOrthoSpatial: boolean;
    baseSpatialReady: boolean;
    gainOnly: boolean;
    neutralSingleColor: boolean;
    hasRowFilter: boolean;
    rawSizeField: string;
    effectiveSizeField: string;
    eligibleMode0Split: boolean;
    eligibleMode2: boolean;
    areaKind: 'mode0_split' | 'mode2' | null;
    expectedAreaColumn: string;
    expectedAreaColorColumn: string;
    densityKind: DensityAccuracy;
    densityReason: DensityReason;
}

export interface AreaRuntimeDensityState {
    activeArea: ResolvedMode2AreaData | null;
    hasGpuAreaBuffer: boolean;
    isAreaBoundsStale?: boolean;
    hasPendingLanesState?: boolean;
    hasPendingAreaWork: boolean;
    hasExhaustedAreaFailure: boolean;
}

const DENSITY_MESSAGES: Record<DensityReason, string> = {
    all_rows_loaded: 'Exact: every row of the dataset is loaded and drawn.',
    area_counts_and_sums: 'Exact density from archive area counts and sums.',
    row_filter: 'Estimated density using total area row counts under an active row filter.',
    missing_column_sums:
        'Estimated density using area row counts because the size column has no stored sums.',
    clipped_color_domain:
        'Estimated colours: stored area sums include values outside the clipped colour range.',
    no_dataset: 'No dataset is loaded.',
    area_loading: 'Loaded rows only: area summary counts are still loading.',
    area_failed: 'Loaded rows only: area summary counts could not be loaded.',
    no_area_summaries: 'Loaded rows only: archive has no area summary grids.',
    non_spatial_axes:
        'Loaded rows only: active axes are not fixed archive spatial coordinates.',
    points_mode: 'Loaded rows only: discrete points mode does not use area summaries.',
    row_filter_uncorrected:
        'Loaded rows only: area summaries are disabled under a row filter in this mode.',
    missing_summary_lane:
        'Loaded rows only: archive has no matching area summary lane for the active column.',
};

export function isOrthoSpatialFieldPair(xField: string, yField: string): boolean {
    return (
        (xField === 'x_u16' && yField === 'y_u16') ||
        (xField === 'y_u16' && yField === 'x_u16')
    );
}

export const NEUTRAL_DARK_BG_COLOR_HEX = 0xd1d6db;
export const NEUTRAL_LIGHT_BG_COLOR_HEX = 0x383d42;

export function isConstantColorScale(
    colorScale: ColorScaleName | CustomColorStops | string | ReadonlyArray<number> | undefined
): boolean {
    if (!Array.isArray(colorScale) || colorScale.length < 2) return false;
    const nStops = Math.min(colorScale.length, 16);
    const first = (colorScale[0] >>> 0) & 0xffffff;
    for (let i = 1; i < nStops; i++) {
        if (((colorScale[i] >>> 0) & 0xffffff) !== first) return false;
    }
    return true;
}

export function isNeutralSingleColorConfig(params: {
    colorField: string;
    colorScale?: ColorScaleName | CustomColorStops | string | ReadonlyArray<number>;
    colorDomain?: readonly [number, number];
    isCategorical?: boolean;
    hasNumericStats?: boolean;
    categoryCount?: number;
}): boolean {
    if (isConstantColorScale(params.colorScale)) return false;
    const cf = params.colorField;
    if (!cf) return true;
    if (params.isCategorical || (params.categoryCount ?? 0) > 0) {
        return false;
    }
    if (
        params.colorDomain != null &&
        Math.abs(params.colorDomain[1] - params.colorDomain[0]) < 1e-12
    ) {
        return true;
    }
    return false;
}

export function formatDensityMessage(reason: DensityReason): string {
    return DENSITY_MESSAGES[reason];
}

/**
 * Single source of truth for `"area"` summary eligibility, count-1 `sampleGain: 'local'` fallback,
 * `activeAreaData` matching, and public `DensityInfo` classification across `RenderLoop`,
 * `ViewerLayer`, and `ComputeRasterizer`.
 */
export function evaluateAreaDensityPlan(input: AreaDensityPlanInput): AreaDensityPlan {
    const rawSizeField = input.sizeField ?? '';
    if (!input.hasDataset) {
        return {
            isOrthoSpatial: false,
            baseSpatialReady: false,
            gainOnly: false,
            neutralSingleColor: false,
            hasRowFilter: input.hasRowFilter,
            rawSizeField,
            effectiveSizeField: rawSizeField,
            eligibleMode0Split: false,
            eligibleMode2: false,
            areaKind: null,
            expectedAreaColumn: '',
            expectedAreaColorColumn: '',
            densityKind: 'loaded_only',
            densityReason: 'no_dataset',
        };
    }

    const isTargetOrtho = isOrthoSpatialFieldPair(input.xField, input.yField);
    const isDrawnOrtho =
        input.drawnXField !== undefined && input.drawnYField !== undefined
            ? isOrthoSpatialFieldPair(input.drawnXField, input.drawnYField)
            : isTargetOrtho;
    const isOrthoSpatial = isTargetOrtho && isDrawnOrtho;
    const axesSettledSpatial =
        isOrthoSpatial && !input.isTransitioning && !input.hasQueuedAxes;
    const baseSpatialReady = axesSettledSpatial && !input.hasPendingLanesState;

    const fp = input.fluxParams;
    const gainOnly = fp !== null && fp.pow10 === 0 && Boolean(fp.sampleGain);
    const cat = input.catalog ?? null;
    const neutralSingleColor = isNeutralSingleColorConfig({
        colorField: input.colorField,
        colorScale: input.colorScale,
        colorDomain: input.colorDomain,
        hasNumericStats:
            input.colorStatBounds !== undefined ? input.colorStatBounds !== null : undefined,
        categoryCount: input.categoryCount ?? (input.isCategorical ? 2 : 0),
    });
    const constantColor =
        neutralSingleColor || (!input.isCategorical && isConstantColorScale(input.colorScale));
    const mode0ColorField = constantColor ? '' : input.colorField;

    const hasDirectSizeMatch = !cat
        ? true
        : fp !== null
          ? cat.hasMode0SplitAreaMatch(rawSizeField, fp.pow10, mode0ColorField, fp.sampleGain)
          : false;
    const fallbackToCount1 =
        gainOnly && (input.hasRowFilter || (Boolean(rawSizeField) && !hasDirectSizeMatch));
    const effectiveSizeField = fallbackToCount1 ? '' : rawSizeField;

    const hasMode2Match = !cat || cat.hasMode2AreaMatch(input.colorField);
    const eligibleMode2 =
        baseSpatialReady &&
        !input.hasRowFilter &&
        input.computeMode === 2 &&
        !input.isOpticalPipeline &&
        !input.isCategorical &&
        hasMode2Match;

    const canColorUseMode0Area =
        fp !== null &&
        (constantColor || !input.isCategorical || (fp.pow10 === 0 && Boolean(fp.sampleGain)));
    const hasEffectiveMode0Match =
        !cat ||
        (fp !== null &&
            cat.hasMode0SplitAreaMatch(
                effectiveSizeField,
                fp.pow10,
                mode0ColorField,
                fp.sampleGain
            ));
    const eligibleMode0Split =
        baseSpatialReady &&
        (!input.hasRowFilter || gainOnly) &&
        fp !== null &&
        canColorUseMode0Area &&
        hasEffectiveMode0Match;

    const areaKind: 'mode0_split' | 'mode2' | null = eligibleMode0Split
        ? 'mode0_split'
        : eligibleMode2
          ? 'mode2'
          : null;
    const expectedAreaColumn =
        areaKind === 'mode0_split'
            ? effectiveSizeField
            : areaKind === 'mode2'
              ? input.colorField
              : '';
    const expectedAreaColorColumn =
        areaKind === 'mode0_split' && !gainOnly ? mode0ColorField : '';

    let densityKind: DensityAccuracy;
    let densityReason: DensityReason;

    if (input.allArchiveRowsDrawn) {
        densityKind = 'exact';
        densityReason = 'all_rows_loaded';
    } else if (cat && !cat.hasAnyAreaGrids) {
        densityKind = 'loaded_only';
        densityReason = 'no_area_summaries';
    } else if (!axesSettledSpatial) {
        densityKind = 'loaded_only';
        densityReason = 'non_spatial_axes';
    } else if (
        input.computeMode === 1 ||
        (input.computeMode === 0 && fp === null && !input.hasFluxModelConfig)
    ) {
        densityKind = 'loaded_only';
        densityReason = 'points_mode';
    } else if (input.computeMode === 0 && fp === null) {
        densityKind = 'loaded_only';
        densityReason = 'missing_summary_lane';
    } else if (fp !== null) {
        if (gainOnly) {
            if (!canColorUseMode0Area || !hasEffectiveMode0Match) {
                densityKind = 'loaded_only';
                densityReason = 'missing_summary_lane';
            } else if (input.hasRowFilter) {
                densityKind = 'estimate';
                densityReason = 'row_filter';
            } else if (Boolean(rawSizeField) && !hasDirectSizeMatch) {
                densityKind = 'estimate';
                densityReason = 'missing_column_sums';
            } else {
                densityKind = 'exact';
                densityReason = 'area_counts_and_sums';
            }
        } else if (input.hasRowFilter) {
            densityKind = 'loaded_only';
            densityReason = 'row_filter_uncorrected';
        } else if (!canColorUseMode0Area || !hasEffectiveMode0Match) {
            densityKind = 'loaded_only';
            densityReason = 'missing_summary_lane';
        } else if (
            !fp.sampleGain &&
            !input.isCategorical &&
            Boolean(mode0ColorField) &&
            input.colorDomain != null &&
            input.colorStatBounds != null &&
            (Math.min(input.colorDomain[0], input.colorDomain[1]) >
                Math.min(input.colorStatBounds[0], input.colorStatBounds[1]) + 1e-9 ||
                Math.max(input.colorDomain[0], input.colorDomain[1]) <
                    Math.max(input.colorStatBounds[0], input.colorStatBounds[1]) - 1e-9)
        ) {
            densityKind = 'estimate';
            densityReason = 'clipped_color_domain';
        } else {
            densityKind = 'exact';
            densityReason = 'area_counts_and_sums';
        }
    } else if (input.computeMode === 2 && !input.isOpticalPipeline) {
        if (input.hasRowFilter) {
            densityKind = 'loaded_only';
            densityReason = 'row_filter_uncorrected';
        } else if (input.isCategorical || !hasMode2Match) {
            densityKind = 'loaded_only';
            densityReason = 'missing_summary_lane';
        } else if (
            Boolean(input.colorField) &&
            !constantColor &&
            input.colorStatBounds != null &&
            ((input.colorDomain != null &&
                (Math.min(input.colorDomain[0], input.colorDomain[1]) >
                    Math.min(input.colorStatBounds[0], input.colorStatBounds[1]) + 1e-9 ||
                    Math.max(input.colorDomain[0], input.colorDomain[1]) <
                        Math.max(input.colorStatBounds[0], input.colorStatBounds[1]) - 1e-9)) ||
                (input.mode2EncBounds != null &&
                    (Math.min(input.mode2EncBounds[0], input.mode2EncBounds[1]) >
                        Math.min(input.colorStatBounds[0], input.colorStatBounds[1]) + 1e-9 ||
                        Math.max(input.mode2EncBounds[0], input.mode2EncBounds[1]) <
                            Math.max(input.colorStatBounds[0], input.colorStatBounds[1]) - 1e-9)))
        ) {
            densityKind = 'estimate';
            densityReason = 'clipped_color_domain';
        } else {
            densityKind = 'exact';
            densityReason = 'area_counts_and_sums';
        }
    } else {
        densityKind = 'loaded_only';
        densityReason = 'points_mode';
    }

    return {
        isOrthoSpatial,
        baseSpatialReady,
        gainOnly,
        neutralSingleColor,
        hasRowFilter: input.hasRowFilter,
        rawSizeField,
        effectiveSizeField,
        eligibleMode0Split,
        eligibleMode2,
        areaKind,
        expectedAreaColumn,
        expectedAreaColorColumn,
        densityKind,
        densityReason,
    };
}

export function matchActiveAreaData(
    plan: AreaDensityPlan,
    activeArea: ResolvedMode2AreaData | null,
    hasCatalogProbe = true
): ResolvedMode2AreaData | null {
    if (!activeArea || !plan.areaKind) return null;
    const activeKind = activeArea.areaKind ?? 'mode2';
    if (plan.areaKind === 'mode2') {
        return activeKind === 'mode2' && activeArea.column === plan.expectedAreaColumn
            ? activeArea
            : null;
    }
    if (activeKind !== 'mode0_split') return null;
    if (activeArea.hasGain !== undefined && Boolean(activeArea.hasGain) !== plan.gainOnly) {
        return null;
    }
    if (
        !plan.gainOnly &&
        activeArea.colorColumn !== undefined &&
        activeArea.colorColumn !== plan.expectedAreaColorColumn
    ) {
        return null;
    }
    if (hasCatalogProbe) {
        return activeArea.column === plan.expectedAreaColumn ? activeArea : null;
    }
    if (plan.gainOnly && plan.hasRowFilter) {
        return activeArea.column === '' ? activeArea : null;
    }
    return activeArea.column === plan.rawSizeField ||
        (plan.gainOnly && activeArea.column === '')
        ? activeArea
        : null;
}

export interface AreaSessionProbeSource {
    hasAnyAreaGrids?: boolean;
    v02Catalog?: unknown;
    getMode2AreaMatch?(colorField: string): unknown;
    getMode0SplitAreaMatch?(
        sizeField: string,
        reqPow10?: number,
        colorField?: string
    ): {
        pow10: number;
        colorSumLaneByColumn: Record<string, number>;
    } | null;
}

export function buildSessionAreaCatalogProbe(
    session: AreaSessionProbeSource | null | undefined
): AreaSummaryCatalogProbe | null {
    if (!session) return null;
    const hasAnyAreaGrids =
        typeof session.hasAnyAreaGrids === 'boolean'
            ? session.hasAnyAreaGrids
            : session.v02Catalog !== null;
    return {
        hasAnyAreaGrids,
        hasMode2AreaMatch(colorField: string): boolean {
            return Boolean(session.getMode2AreaMatch?.(colorField));
        },
        hasMode0SplitAreaMatch(
            sizeField: string,
            reqPow10: number,
            colorField: string,
            sampleGain: false | 'tile' | 'local'
        ): boolean {
            const m = session.getMode0SplitAreaMatch?.(sizeField, reqPow10, colorField) ?? null;
            if (!m) return false;
            if (!sampleGain && colorField) {
                const cLane = Object.prototype.hasOwnProperty.call(
                    m.colorSumLaneByColumn,
                    colorField
                )
                    ? m.colorSumLaneByColumn[colorField]
                    : -1;
                if (cLane < 0) return false;
            }
            return true;
        },
    };
}

export function buildDensityInfo(
    plan: AreaDensityPlan,
    loadedRows: number,
    totalRows: number | null,
    runtimeArea?: AreaRuntimeDensityState
): DensityInfo {
    let kind = plan.densityKind;
    let reason = plan.densityReason;
    if (
        runtimeArea &&
        reason !== 'no_dataset' &&
        reason !== 'all_rows_loaded' &&
        (plan.areaKind !== null || kind === 'exact' || kind === 'estimate')
    ) {
        const matchedArea =
            !runtimeArea.hasPendingLanesState && plan.areaKind !== null
                ? matchActiveAreaData(plan, runtimeArea.activeArea, true)
                : null;
        const areaActiveOnScreen =
            matchedArea !== null &&
            matchedArea.fullyCovered !== false &&
            (runtimeArea.hasGpuAreaBuffer ||
                (matchedArea.regions.length === 0 && !runtimeArea.isAreaBoundsStale));
        if (!areaActiveOnScreen) {
            const isFailed =
                (matchedArea !== null && Boolean(matchedArea.hasFailedUncovered)) ||
                (!runtimeArea.hasPendingAreaWork && runtimeArea.hasExhaustedAreaFailure);
            kind = 'loaded_only';
            reason = isFailed ? 'area_failed' : 'area_loading';
        }
    }
    return {
        kind,
        reason,
        message: formatDensityMessage(reason),
        loadedRows,
        totalRows,
    };
}
