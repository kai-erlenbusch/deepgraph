import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
    buildDensityInfo,
    buildSessionAreaCatalogProbe,
    doesAreaCoverNormBounds,
    evaluateAreaDensityPlan,
    formatDensityMessage,
    matchActiveAreaData,
    tileKeyOverlapsNormBounds,
    type AreaDensityPlanInput,
    type AreaRuntimeDensityState,
    type AreaSummaryCatalogProbe,
} from '../../src/core/areaDensityPlan.ts';
import { TileGpuStore, resolveEffectiveSampleGain } from '../../src/core/TileGpuStore.ts';
import type { ResolvedMode2AreaData } from '../../src/PMTilesClient.ts';
import type { DensityReason } from '../../src/lib/types.ts';

function makeV02Catalog(): AreaSummaryCatalogProbe {
    return buildSessionAreaCatalogProbe({
        hasAnyAreaGrids: true,
        getMode2AreaMatch: (cf: string) =>
            cf === 'revenue' || cf === 'val_viridis'
                ? { cells: 32, gridLane: 7, sumLane: 8, column: cf }
                : null,
        getMode0SplitAreaMatch: (sf: string, reqPow10 = 0, cf = '') => {
            if (reqPow10 === -0.4 && sf === 'log_weight') {
                return {
                    cells: 32,
                    gridLane: 10,
                    splitColumn: 'log_weight',
                    splitStep: 2,
                    fluxSumLane: 11,
                    pow10: -0.4,
                    colorSumLaneByColumn: { color_split: 12 },
                };
            }
            if (reqPow10 !== 0) return null;
            if (!sf) {
                const hasOwn = cf === 'revenue' || cf === 'val_viridis';
                return {
                    cells: 32,
                    gridLane: 7,
                    splitColumn: '',
                    splitStep: 0,
                    fluxSumLane: -1,
                    pow10: 0,
                    colorSumLaneByColumn: hasOwn ? { [cf]: 8 } : {},
                };
            }
            if (sf === 'revenue') {
                return {
                    cells: 32,
                    gridLane: 7,
                    splitColumn: 'revenue',
                    splitStep: 0,
                    fluxSumLane: 8,
                    pow10: 0,
                    colorSumLaneByColumn: {},
                };
            }
            return null; // e.g. unsummarized 'items'
        },
    })!;
}

function baseInput(overrides: Partial<AreaDensityPlanInput> = {}): AreaDensityPlanInput {
    return {
        hasDataset: true,
        xField: 'x_u16',
        yField: 'y_u16',
        colorField: 'department',
        sizeField: '',
        isCategorical: true,
        computeMode: 0,
        isOpticalPipeline: true,
        hasFluxModelConfig: true,
        fluxParams: { pow10: 0, sampleGain: 'local' },
        isTransitioning: false,
        hasQueuedAxes: false,
        hasPendingLanesState: false,
        hasRowFilter: false,
        catalog: makeV02Catalog(),
        ...overrides,
    };
}

describe('areaDensityPlan — Shared "area" eligibility, activeAreaData matching & all 12 DensityReason classifications', () => {
    it('covers all 12 DensityReason values with exact kind, message, and row counts', () => {
        const seenReasons = new Set<DensityReason>();
        const check = (
            input: AreaDensityPlanInput,
            expKind: 'exact' | 'estimate' | 'loaded_only',
            expReason: DensityReason,
            expAreaKind: 'mode0_split' | 'mode2' | null,
            expCol = ''
        ) => {
            const plan = evaluateAreaDensityPlan(input);
            assert.equal(plan.densityKind, expKind, `reason=${expReason} kind`);
            assert.equal(plan.densityReason, expReason, `expected reason=${expReason}`);
            assert.equal(plan.areaKind, expAreaKind, `reason=${expReason} areaKind`);
            assert.equal(plan.expectedAreaColumn, expCol, `reason=${expReason} expectedAreaColumn`);
            const info = buildDensityInfo(plan, 25_000, input.hasDataset ? 180_000 : null);
            assert.equal(info.kind, expKind);
            assert.equal(info.reason, expReason);
            assert.ok(info.message.length > 10);
            assert.equal(info.loadedRows, 25_000);
            assert.equal(info.totalRows, input.hasDataset ? 180_000 : null);
            seenReasons.add(expReason);
            return plan;
        };

        // 1. no_dataset
        check(baseInput({ hasDataset: false }), 'loaded_only', 'no_dataset', null);

        // 2. no_area_summaries (v0.1 archive or v0.2 --area none, even in points mode)
        const noAreaCatalog = buildSessionAreaCatalogProbe({
            hasAnyAreaGrids: false,
            getMode2AreaMatch: () => null,
            getMode0SplitAreaMatch: () => null,
        });
        check(
            baseInput({
                computeMode: 1,
                isOpticalPipeline: false,
                hasFluxModelConfig: false,
                fluxParams: null,
                catalog: noAreaCatalog,
            }),
            'loaded_only',
            'no_area_summaries',
            null
        );

        // 3. non_spatial_axes (custom chart axes, swapped-to-same axis, transitioning, queuedAxes, or pending drawn non-spatial)
        check(
            baseInput({ xField: 'revenue', yField: 'items' }),
            'loaded_only',
            'non_spatial_axes',
            null
        );
        check(baseInput({ isTransitioning: true }), 'loaded_only', 'non_spatial_axes', null);
        check(baseInput({ hasQueuedAxes: true }), 'loaded_only', 'non_spatial_axes', null);
        check(
            baseInput({ drawnXField: 'revenue', drawnYField: 'items' }),
            'loaded_only',
            'non_spatial_axes',
            null
        );

        // 4. points_mode (Mode 1 discrete points & baseline Mode 0 without fluxModel)
        check(
            baseInput({
                computeMode: 1,
                isOpticalPipeline: false,
                hasFluxModelConfig: false,
                fluxParams: null,
            }),
            'loaded_only',
            'points_mode',
            null
        );
        check(
            baseInput({
                computeMode: 0,
                isOpticalPipeline: true,
                hasFluxModelConfig: false,
                fluxParams: null,
            }),
            'loaded_only',
            'points_mode',
            null
        );

        // 5. area_counts_and_sums (count-1, summarized numeric size, split pow10, smooth numeric, swapped spatial, Mode 2)
        check(baseInput(), 'exact', 'area_counts_and_sums', 'mode0_split', '');
        check(
            baseInput({ xField: 'y_u16', yField: 'x_u16', sizeField: 'revenue' }),
            'exact',
            'area_counts_and_sums',
            'mode0_split',
            'revenue'
        );
        check(
            baseInput({
                colorField: 'color_split',
                isCategorical: false,
                sizeField: 'log_weight',
                fluxParams: { pow10: -0.4, sampleGain: false },
            }),
            'exact',
            'area_counts_and_sums',
            'mode0_split',
            'log_weight'
        );
        check(
            baseInput({
                colorField: 'val_viridis',
                isCategorical: false,
                sizeField: '',
                fluxParams: { pow10: 0, sampleGain: false },
            }),
            'exact',
            'area_counts_and_sums',
            'mode0_split',
            ''
        );
        check(
            baseInput({
                colorField: 'revenue',
                isCategorical: false,
                computeMode: 2,
                isOpticalPipeline: false,
                hasFluxModelConfig: false,
                fluxParams: null,
            }),
            'exact',
            'area_counts_and_sums',
            'mode2',
            'revenue'
        );

        // 6. row_filter (sampleGain: 'local' under row filter falls back from 'revenue' to count-1 '')
        check(
            baseInput({ sizeField: 'revenue', hasRowFilter: true }),
            'estimate',
            'row_filter',
            'mode0_split',
            ''
        );

        // 7. missing_column_sums (unsummarized numeric size: 'items' with sampleGain: 'local' falls back to count-1 '')
        check(
            baseInput({ sizeField: 'items' }),
            'estimate',
            'missing_column_sums',
            'mode0_split',
            ''
        );

        // 8. row_filter_uncorrected (smooth sampleGain: false + row filter, and Mode 2 + row filter)
        check(
            baseInput({
                fluxParams: { pow10: 0, sampleGain: false },
                hasRowFilter: true,
            }),
            'loaded_only',
            'row_filter_uncorrected',
            null
        );
        check(
            baseInput({
                colorField: 'revenue',
                isCategorical: false,
                computeMode: 2,
                isOpticalPipeline: false,
                hasFluxModelConfig: false,
                fluxParams: null,
                hasRowFilter: true,
            }),
            'loaded_only',
            'row_filter_uncorrected',
            null
        );

        // 9. missing_summary_lane (Mode 2 unsummarized, smooth sampleGain: false unsummarized size/color/categorical, negative size rejected)
        check(
            baseInput({
                colorField: 'items',
                isCategorical: false,
                computeMode: 2,
                isOpticalPipeline: false,
                hasFluxModelConfig: false,
                fluxParams: null,
            }),
            'loaded_only',
            'missing_summary_lane',
            null
        );
        check(
            baseInput({
                colorField: 'val_viridis',
                isCategorical: false,
                sizeField: 'items',
                fluxParams: { pow10: 0, sampleGain: false },
            }),
            'loaded_only',
            'missing_summary_lane',
            null
        );
        check(
            baseInput({
                colorField: 'items',
                isCategorical: false,
                sizeField: '',
                fluxParams: { pow10: 0, sampleGain: false },
            }),
            'loaded_only',
            'missing_summary_lane',
            null
        );
        check(
            baseInput({
                colorField: 'department',
                isCategorical: true,
                sizeField: '',
                fluxParams: { pow10: 0, sampleGain: false },
            }),
            'loaded_only',
            'missing_summary_lane',
            null
        );
        check(
            baseInput({
                sizeField: 'profit',
                hasFluxModelConfig: true,
                fluxParams: null,
            }),
            'loaded_only',
            'missing_summary_lane',
            null
        );
        // Cross-column / unweighted smooth `"area"` (`sampleGain: false`) without `size * color` weighted sum lane (`cLane < 0`)
        // on a non-constant colour ramp MUST disable smooth `"area"` (`areaKind === null`) and report `missing_summary_lane`
        // instead of painting fake `t = 0.5` flat colours while claiming `'exact'`:
        check(
            baseInput({
                colorField: 'val_viridis',
                colorScale: 'viridis',
                isCategorical: false,
                sizeField: 'revenue',
                fluxParams: { pow10: 0, sampleGain: false },
            }),
            'loaded_only',
            'missing_summary_lane',
            null
        );
        check(
            baseInput({
                colorField: 'revenue',
                colorScale: 'viridis',
                isCategorical: false,
                sizeField: 'revenue',
                fluxParams: { pow10: 0, sampleGain: false },
            }),
            'loaded_only',
            'missing_summary_lane',
            null
        );
        check(
            baseInput({
                colorField: 'items',
                colorScale: 'magma',
                isCategorical: false,
                sizeField: 'log_weight',
                fluxParams: { pow10: -0.4, sampleGain: false },
            }),
            'loaded_only',
            'missing_summary_lane',
            null
        );
        check(
            baseInput({
                colorField: 'x_u16',
                colorScale: 'viridis',
                isCategorical: false,
                sizeField: '',
                fluxParams: { pow10: 0, sampleGain: false },
            }),
            'loaded_only',
            'missing_summary_lane',
            null
        );
        // Constant monochrome custom ramp (`[0xffffff, 0xffffff]`) needs no per-cell colour sum lane (`'exact'`):
        check(
            baseInput({
                colorField: 'items',
                colorScale: [0xffffff, 0xffffff],
                isCategorical: false,
                sizeField: 'revenue',
                fluxParams: { pow10: 0, sampleGain: false },
            }),
            'exact',
            'area_counts_and_sums',
            'mode0_split',
            'revenue'
        );
        // `sampleGain: 'tile'` shares count-1 gain fallback under row filters & unsummarized `size` columns:
        check(
            baseInput({
                sizeField: 'revenue',
                hasRowFilter: true,
                fluxParams: { pow10: 0, sampleGain: 'tile' },
            }),
            'estimate',
            'row_filter',
            'mode0_split',
            ''
        );
        check(
            baseInput({
                sizeField: 'items',
                fluxParams: { pow10: 0, sampleGain: 'tile' },
            }),
            'estimate',
            'missing_column_sums',
            'mode0_split',
            ''
        );

        // 9b. clipped_color_domain (Rule 5):
        // - Smooth `sampleGain: false` (`Mode 0`) with non-constant numeric ramp and clipped `colorDomain`
        //   narrower than `colorStatBounds` keeps `areaKind: 'mode0_split'` active, while reporting
        //   `'estimate' / 'clipped_color_domain'` because stored sums contain unclamped outlier values!
        check(
            baseInput({
                colorField: 'val_viridis',
                colorScale: 'viridis',
                colorDomain: [10, 80],
                colorStatBounds: [0, 100],
                isCategorical: false,
                sizeField: '',
                fluxParams: { pow10: 0, sampleGain: false },
            }),
            'estimate',
            'clipped_color_domain',
            'mode0_split',
            ''
        );
        // - Unclipped `[0, 100]` domain in smooth `sampleGain: false` stays `'exact' / 'area_counts_and_sums'`:
        check(
            baseInput({
                colorField: 'val_viridis',
                colorScale: 'viridis',
                colorDomain: [0, 100],
                colorStatBounds: [0, 100],
                isCategorical: false,
                sizeField: '',
                fluxParams: { pow10: 0, sampleGain: false },
            }),
            'exact',
            'area_counts_and_sums',
            'mode0_split',
            ''
        );
        // - Constant monochrome ramp `[0xffffff, 0xffffff]` with clipped `colorDomain` stays `'exact'`:
        check(
            baseInput({
                colorField: 'val_viridis',
                colorScale: [0xffffff, 0xffffff],
                colorDomain: [10, 80],
                colorStatBounds: [0, 100],
                isCategorical: false,
                sizeField: '',
                fluxParams: { pow10: 0, sampleGain: false },
            }),
            'exact',
            'area_counts_and_sums',
            'mode0_split',
            ''
        );
        // - `sampleGain: 'local'` with clipped `[p01, p99]` `colorDomain` stays `'exact'` (points clamp individually; only area counts used!):
        check(
            baseInput({
                colorField: 'revenue',
                colorScale: 'viridis',
                colorDomain: [12, 832],
                colorStatBounds: [0, 18000],
                isCategorical: false,
                sizeField: '',
                fluxParams: { pow10: 0, sampleGain: 'local' },
            }),
            'exact',
            'area_counts_and_sums',
            'mode0_split',
            ''
        );
        // - `Mode 2` (`mean_field`) stays `'exact'` when `colorDomain` covers `colorStatBounds` (`[min, max]`),
        //   and reports `'estimate' / 'clipped_color_domain'` when `colorDomain` is manually clipped narrower than
        //   `colorStatBounds` (because 32x32 area cells average outliers across multi-pixel cells before resolve clamping!):
        check(
            baseInput({
                colorField: 'revenue',
                colorScale: 'viridis',
                colorDomain: [0, 18000],
                colorStatBounds: [0, 18000],
                mode2EncBounds: [0, 18000],
                isCategorical: false,
                computeMode: 2,
                isOpticalPipeline: false,
                hasFluxModelConfig: false,
                fluxParams: null,
            }),
            'exact',
            'area_counts_and_sums',
            'mode2',
            'revenue'
        );
        check(
            baseInput({
                colorField: 'revenue',
                colorScale: 'viridis',
                colorDomain: [12, 832],
                colorStatBounds: [0, 18000],
                mode2EncBounds: [0, 18000],
                isCategorical: false,
                computeMode: 2,
                isOpticalPipeline: false,
                hasFluxModelConfig: false,
                fluxParams: null,
            }),
            'estimate',
            'clipped_color_domain',
            'mode2',
            'revenue'
        );

        assert.equal(seenReasons.size, 10, 'all 10 static plan DensityReason values must be exercised');

        // 10. all_rows_loaded (`allArchiveRowsDrawn: true` right after `no_dataset`)
        const allLoadedPlan = evaluateAreaDensityPlan(
            baseInput({ allArchiveRowsDrawn: true, catalog: noAreaCatalog })
        );
        assert.equal(allLoadedPlan.densityKind, 'exact');
        assert.equal(allLoadedPlan.densityReason, 'all_rows_loaded');
        const allLoadedInfo = buildDensityInfo(allLoadedPlan, 3_009, 3_009);
        assert.equal(allLoadedInfo.kind, 'exact');
        assert.equal(allLoadedInfo.reason, 'all_rows_loaded');
        assert.equal(
            allLoadedInfo.message,
            'Exact: every row of the dataset is loaded and drawn.'
        );
        seenReasons.add('all_rows_loaded');

        // 11. area_loading (runtime gating when `"area"` counts are not yet active on screen)
        const baseExactPlan = evaluateAreaDensityPlan(baseInput());
        const loadingInfo = buildDensityInfo(baseExactPlan, 12_000, 180_000, {
            activeArea: null,
            hasGpuAreaBuffer: false,
            hasPendingAreaWork: true,
            hasExhaustedAreaFailure: false,
        });
        assert.equal(loadingInfo.kind, 'loaded_only');
        assert.equal(loadingInfo.reason, 'area_loading');
        assert.equal(
            loadingInfo.message,
            'Loaded rows only: area summary counts are still loading.'
        );
        seenReasons.add('area_loading');

        // 12. area_failed (runtime gating when `"area"` counts failed after retry exhaustion)
        const failedInfo = buildDensityInfo(baseExactPlan, 12_000, 180_000, {
            activeArea: null,
            hasGpuAreaBuffer: false,
            hasPendingAreaWork: false,
            hasExhaustedAreaFailure: true,
        });
        assert.equal(failedInfo.kind, 'loaded_only');
        assert.equal(failedInfo.reason, 'area_failed');
        assert.equal(
            failedInfo.message,
            'Loaded rows only: area summary counts could not be loaded.'
        );
        seenReasons.add('area_failed');

        assert.equal(seenReasons.size, 13, 'all 13 DensityReason enum values must be exercised');
    });

    it('matches activeAreaData identically for catalog-aware and GPU-only callers and gates GPU area on hasPendingLanesState', () => {
        const mkArea = (areaKind: 'mode2' | 'mode0_split', column: string): ResolvedMode2AreaData => ({
            areaKind,
            column,
            cells: 32,
            regions: [],
            cellsBuffer: new Float32Array(4),
            subtractedTileKeys: new Set(),
        });

        // While `hasPendingLanesState: true`, GPU `"area"` rendering is held (`areaKind === null`) while `densityReason` stays stable!
        const pendingPlan = evaluateAreaDensityPlan(
            baseInput({ sizeField: 'items', hasPendingLanesState: true })
        );
        assert.equal(pendingPlan.areaKind, null);
        assert.equal(pendingPlan.densityKind, 'estimate');
        assert.equal(pendingPlan.densityReason, 'missing_column_sums');
        assert.equal(matchActiveAreaData(pendingPlan, mkArea('mode0_split', ''), true), null);

        // GPU-only caller (`catalog: null` in ComputeRasterizer): accepts either direct `sizeField` or count-1 `''` fallback under `gainOnly`
        const gpuUnsumPlan = evaluateAreaDensityPlan(
            baseInput({ sizeField: 'items', catalog: null })
        );
        const count1Area = mkArea('mode0_split', '');
        const revArea = mkArea('mode0_split', 'revenue');
        assert.equal(matchActiveAreaData(gpuUnsumPlan, count1Area, false), count1Area);
        assert.equal(matchActiveAreaData(gpuUnsumPlan, revArea, false), null);

        // Under `hasRowFilter: true` + `gainOnly`, GPU-only caller accepts ONLY count-1 `''` (never stale `'revenue'` sums!)
        const gpuFilteredPlan = evaluateAreaDensityPlan(
            baseInput({ sizeField: 'revenue', hasRowFilter: true, catalog: null })
        );
        assert.equal(matchActiveAreaData(gpuFilteredPlan, count1Area, false), count1Area);
        assert.equal(matchActiveAreaData(gpuFilteredPlan, revArea, false), null);

        // `hasGain` & `colorColumn` mismatch guards: a `sampleGain: 'local'` buffer NEVER matches a `sampleGain: false` smooth plan,
        // and a smooth `val_viridis` buffer NEVER matches a smooth `revenue` plan!
        const smoothVirPlan = evaluateAreaDensityPlan(
            baseInput({
                colorField: 'val_viridis',
                isCategorical: false,
                sizeField: '',
                fluxParams: { pow10: 0, sampleGain: false },
            })
        );
        const smoothRevPlan = evaluateAreaDensityPlan(
            baseInput({
                colorField: 'revenue',
                isCategorical: false,
                sizeField: '',
                fluxParams: { pow10: 0, sampleGain: false },
            })
        );
        const gainAreaBuf: ResolvedMode2AreaData = {
            ...mkArea('mode0_split', ''),
            hasGain: true,
            colorColumn: '',
        };
        const smoothVirBuf: ResolvedMode2AreaData = {
            ...mkArea('mode0_split', ''),
            hasGain: false,
            colorColumn: 'val_viridis',
        };
        assert.equal(matchActiveAreaData(smoothVirPlan, gainAreaBuf, true), null);
        assert.equal(matchActiveAreaData(evaluateAreaDensityPlan(baseInput()), smoothVirBuf, true), null);
        assert.equal(matchActiveAreaData(smoothVirPlan, smoothVirBuf, true), smoothVirBuf);
        assert.equal(matchActiveAreaData(smoothRevPlan, smoothVirBuf, true), null);
    });

    it('gates exact/estimate on runtime area coverage, keeps area_failed sticky across 15s background retry, and heals cleanly', () => {
        const exactPlan = evaluateAreaDensityPlan(baseInput());
        const estFilterPlan = evaluateAreaDensityPlan(
            baseInput({ sizeField: 'revenue', hasRowFilter: true })
        );
        const nonEmptyRegion = [
            {
                z: 0,
                tx: 0,
                ty: 0,
                key: '0/0/0',
                qx0: 0,
                qx1: 1,
                qy0: 0,
                qy1: 1,
                normX0: 0,
                normX1: 1,
                normY0: 0,
                normY1: 1,
                cellBaseIndex: 0,
            },
        ];

        const evalWith = (plan: ReturnType<typeof evaluateAreaDensityPlan>, rt: AreaRuntimeDensityState) =>
            buildDensityInfo(plan, 25_000, 180_000, rt);

        // (a) Before GPU buffer upload (`regions.length > 0 && hasGpuAreaBuffer === false`) -> `'area_loading'`
        const preGpuUpload: ResolvedMode2AreaData = {
            areaKind: 'mode0_split',
            column: '',
            colorColumn: '',
            hasGain: true,
            fullyCovered: true,
            hasFailedUncovered: false,
            cells: 32,
            regions: nonEmptyRegion,
            cellsBuffer: new Float32Array(4),
            subtractedTileKeys: new Set(),
        };
        assert.deepEqual(
            evalWith(exactPlan, {
                activeArea: preGpuUpload,
                hasGpuAreaBuffer: false,
                hasPendingAreaWork: false,
                hasExhaustedAreaFailure: false,
            }).reason,
            'area_loading'
        );
        assert.deepEqual(
            evalWith(estFilterPlan, {
                activeArea: preGpuUpload,
                hasGpuAreaBuffer: false,
                hasPendingAreaWork: false,
                hasExhaustedAreaFailure: false,
            }).reason,
            'area_loading'
        );

        // (b) Partial uncovered quadrant while still loading (`fullyCovered: false, hasFailedUncovered: false`) -> `'area_loading'`
        const partialLoading: ResolvedMode2AreaData = {
            ...preGpuUpload,
            fullyCovered: false,
            hasFailedUncovered: false,
        };
        assert.equal(
            evalWith(exactPlan, {
                activeArea: partialLoading,
                hasGpuAreaBuffer: true,
                hasPendingAreaWork: true,
                hasExhaustedAreaFailure: false,
            }).reason,
            'area_loading'
        );

        // (c) Retries exhausted on uncovered quadrant (`fullyCovered: false, hasFailedUncovered: true`) -> `'area_failed'`
        //     AND stays sticky `'area_failed'` even while `hasPendingAreaWork: true` during 15s background auto-retry!
        const partialFailed: ResolvedMode2AreaData = {
            ...preGpuUpload,
            fullyCovered: false,
            hasFailedUncovered: true,
        };
        for (const p of [exactPlan, estFilterPlan]) {
            const duringRetry = evalWith(p, {
                activeArea: partialFailed,
                hasGpuAreaBuffer: true,
                hasPendingAreaWork: true,
                hasExhaustedAreaFailure: true,
            });
            assert.equal(duringRetry.kind, 'loaded_only');
            assert.equal(duringRetry.reason, 'area_failed');
        }

        // (d) Retry succeeds (`fullyCovered: true, hasFailedUncovered: false, hasGpuAreaBuffer: true`) -> `'exact'` / `'estimate'`!
        const healedExact = evalWith(exactPlan, {
            activeArea: preGpuUpload,
            hasGpuAreaBuffer: true,
            hasPendingAreaWork: false,
            hasExhaustedAreaFailure: false,
        });
        assert.equal(healedExact.kind, 'exact');
        assert.equal(healedExact.reason, 'area_counts_and_sums');

        const healedEst = evalWith(estFilterPlan, {
            activeArea: preGpuUpload,
            hasGpuAreaBuffer: true,
            hasPendingAreaWork: false,
            hasExhaustedAreaFailure: false,
        });
        assert.equal(healedEst.kind, 'estimate');
        assert.equal(healedEst.reason, 'row_filter');

        // (e) Deep-zoom `'nothing_hidden'` (`regions: [], fullyCovered: true, hasGpuAreaBuffer: false`) -> `'exact'`
        //     ONLY while `!isAreaBoundsStale`; zooming out (`isAreaBoundsStale: true`) drops immediately to `'area_loading'`
        //     while `hasGpuAreaBuffer === false`, whereas `hasGpuAreaBuffer === true` stays `'exact'` across normal pan/zoom!
        const deepNothingHidden: ResolvedMode2AreaData = {
            ...preGpuUpload,
            regions: [],
            cellsBuffer: new Float32Array(0),
        };
        const deepExact = evalWith(exactPlan, {
            activeArea: deepNothingHidden,
            hasGpuAreaBuffer: false,
            isAreaBoundsStale: false,
            hasPendingAreaWork: false,
            hasExhaustedAreaFailure: false,
        });
        assert.equal(deepExact.kind, 'exact');
        assert.equal(deepExact.reason, 'area_counts_and_sums');

        const zoomedOutFromDeep = evalWith(exactPlan, {
            activeArea: deepNothingHidden,
            hasGpuAreaBuffer: false,
            isAreaBoundsStale: true,
            hasPendingAreaWork: true,
            hasExhaustedAreaFailure: false,
        });
        assert.equal(zoomedOutFromDeep.kind, 'loaded_only');
        assert.equal(zoomedOutFromDeep.reason, 'area_loading');

        const pannedWithGpuBuffer = evalWith(exactPlan, {
            activeArea: preGpuUpload,
            hasGpuAreaBuffer: true,
            isAreaBoundsStale: true,
            hasPendingAreaWork: true,
            hasExhaustedAreaFailure: false,
        });
        assert.equal(pannedWithGpuBuffer.kind, 'exact');
        assert.equal(pannedWithGpuBuffer.reason, 'area_counts_and_sums');
    });

    it('reports exact / all_rows_loaded across v0.1, --area none, filtered v0.2, unsummarized size, custom chart axes, and points/mean_field modes', () => {
        const noAreaCat = buildSessionAreaCatalogProbe({
            hasAnyAreaGrids: false,
            getMode2AreaMatch: () => null,
            getMode0SplitAreaMatch: () => null,
        });
        const cases: AreaDensityPlanInput[] = [
            // v0.1 / v0.2 `--area none`
            baseInput({
                allArchiveRowsDrawn: true,
                catalog: noAreaCat,
                computeMode: 1,
                isOpticalPipeline: false,
                hasFluxModelConfig: false,
                fluxParams: null,
            }),
            // v0.2 with counts + row filter
            baseInput({ allArchiveRowsDrawn: true, hasRowFilter: true, sizeField: 'revenue' }),
            // unsummarized size
            baseInput({ allArchiveRowsDrawn: true, sizeField: 'items' }),
            // custom non-spatial chart axes (including mid-transition)
            baseInput({
                allArchiveRowsDrawn: true,
                xField: 'revenue',
                yField: 'items',
                isTransitioning: true,
            }),
            // discrete `'points'` mode
            baseInput({
                allArchiveRowsDrawn: true,
                computeMode: 1,
                isOpticalPipeline: false,
                hasFluxModelConfig: false,
                fluxParams: null,
            }),
            // `'mean_field'` mode with row filter + unsummarized column
            baseInput({
                allArchiveRowsDrawn: true,
                colorField: 'items',
                isCategorical: false,
                computeMode: 2,
                isOpticalPipeline: false,
                hasFluxModelConfig: false,
                fluxParams: null,
                hasRowFilter: true,
            }),
        ];

        for (const c of cases) {
            const plan = evaluateAreaDensityPlan(c);
            assert.equal(plan.densityKind, 'exact');
            assert.equal(plan.densityReason, 'all_rows_loaded');
            // Even if runtime area failed or is absent, `all_rows_loaded` answers `'exact' / 'all_rows_loaded'`!
            const info = buildDensityInfo(plan, 3_000, 3_000, {
                activeArea: null,
                hasGpuAreaBuffer: false,
                hasPendingAreaWork: false,
                hasExhaustedAreaFailure: true,
            });
            assert.equal(info.kind, 'exact');
            assert.equal(info.reason, 'all_rows_loaded');
        }
    });

    it('deduplicates resolveEffectiveSampleGain and validates TileGpuStore.areAllArchiveRowsDrawn across overview, zoomed-in offscreen slots, and held-back states', () => {
        // 1. `resolveEffectiveSampleGain`
        assert.equal(resolveEffectiveSampleGain(-0.4, undefined, true), false);
        assert.equal(resolveEffectiveSampleGain(-0.4, 'local', true), false);
        assert.equal(resolveEffectiveSampleGain(0, false, true), false);
        assert.equal(resolveEffectiveSampleGain(0, 'tile', false), 'tile');
        assert.equal(resolveEffectiveSampleGain(0, 'local', false), 'local');
        assert.equal(resolveEffectiveSampleGain(0, true, false), 'local');
        assert.equal(resolveEffectiveSampleGain(0, undefined, true), 'local');
        assert.equal(resolveEffectiveSampleGain(0, undefined, false), false);

        // 2. `TileGpuStore.areAllArchiveRowsDrawn`
        const mockBuf = { destroy() {}, size: 64 } as unknown as GPUBuffer;
        const store = new TileGpuStore(
            { createBuffer: () => mockBuf } as unknown as GPUDevice,
            { minX: -1, maxX: 1, minY: -1, maxY: 1 },
            64
        );
        const mkSlot = (key: string, rows: number, inView: boolean, visible: boolean) => ({
            key,
            totalRows: rows,
            activeRows: rows,
            inView,
            visible,
            hasEverBeenVisible: visible,
            tileOffsetX: 0,
            tileOffsetY: 0,
            tileScale: 1,
            spawnTime: 0,
            buffers: new Map<string, GPUBuffer>([['xy_u16', mockBuf]]),
            sampleCount: 0,
            sampleRevision: 0,
            sampleRowIndices: null,
            samplePackedXY: null,
            sampleColumns: new Map(),
        });

        assert.equal(store.areAllArchiveRowsDrawn(null), false);
        assert.equal(store.areAllArchiveRowsDrawn(0), false);
        assert.equal(store.areAllArchiveRowsDrawn(3_000), false);

        // Overview 1x: 2 slots totaling 3,000 visible rows -> true!
        store.slots[0] = mkSlot('0/0/0', 1_800, true, true);
        store.slots[1] = mkSlot('1/0/0', 1_200, true, true);
        assert.equal(store.areAllArchiveRowsDrawn(3_000), true);
        // Mid-flight `setFilteredRowIds` holds back `all_rows_loaded`:
        assert.equal(
            store.areAllArchiveRowsDrawn(3_000, { hasPendingRowIdFilter: true }),
            false
        );

        // Held-back in-view slot (`inView: true, visible: false`) -> false!
        store.slots[1] = mkSlot('1/0/0', 1_200, true, false);
        assert.equal(
            store.areAllArchiveRowsDrawn(3_000, { allowOffscreenReadySlots: true }),
            false
        );

        // Zoomed in 3x on spatial axes: slot 0 visible (1,800 rows) + slot 1 off-screen ready (`inView: false, visible: false`, 1,200 rows):
        store.slots[1] = mkSlot('1/0/0', 1_200, false, false);
        assert.equal(
            store.areAllArchiveRowsDrawn(3_000, { allowOffscreenReadySlots: true }),
            true
        );
        // Without `allowOffscreenReadySlots` (e.g. depth-truncated overview/chart mode on Z>=3 archive) -> false!
        assert.equal(
            store.areAllArchiveRowsDrawn(3_000, { allowOffscreenReadySlots: false }),
            false
        );

        // Multi-zoom Z=0..4 archive where Z=3..4 slots still have `visible: true` before RenderLoop flushes
        // `setEncoding({ x: 'colA', y: 'colB' })` (`maxTileZoom: 2`) or `setViewOptions({ detailOffset: 0 })` (`maxTileZoom: 0`):
        store.slots[0] = mkSlot('0/0/0', 800, true, true);
        store.slots[1] = mkSlot('2/0/0', 1_000, true, true);
        store.slots[2] = mkSlot('3/0/0', 700, true, true);
        store.slots[3] = mkSlot('4/0/0', 509, true, true);
        assert.equal(store.areAllArchiveRowsDrawn(3_009, { maxTileZoom: 4 }), true);
        assert.equal(store.areAllArchiveRowsDrawn(3_009, { maxTileZoom: 2 }), false);
        assert.equal(store.areAllArchiveRowsDrawn(3_009, { maxTileZoom: 0 }), false);

        // 3. `Mode 0` with `pow10 !== 0` (`pow10: -0.4`) only flags `clipped_color_domain` when `sampleGain === false`
        //    (when `sampleGain !== false`, stored colour sums are not used):
        const logFluxGainCatalog = {
            hasAnyAreaGrids: true,
            hasMode2AreaMatch: () => true,
            hasMode0SplitAreaMatch: () => true,
        };
        const logFluxGainPlan = evaluateAreaDensityPlan(
            baseInput({
                sizeField: 'revenue',
                colorField: 'revenue',
                isCategorical: false,
                colorDomain: [20, 800],
                colorStatBounds: [14, 17968],
                fluxParams: { pow10: -0.4, sampleGain: 'local' },
                catalog: logFluxGainCatalog,
            })
        );
        assert.equal(logFluxGainPlan.densityKind, 'exact');
        assert.equal(logFluxGainPlan.densityReason, 'area_counts_and_sums');

        const logFluxSmoothClippedPlan = evaluateAreaDensityPlan(
            baseInput({
                sizeField: 'revenue',
                colorField: 'revenue',
                isCategorical: false,
                colorDomain: [20, 800],
                colorStatBounds: [14, 17968],
                fluxParams: { pow10: -0.4, sampleGain: false },
                catalog: logFluxGainCatalog,
            })
        );
        assert.equal(logFluxSmoothClippedPlan.densityKind, 'estimate');
        assert.equal(logFluxSmoothClippedPlan.densityReason, 'clipped_color_domain');

        // 4. Neutral single-colour views (`colorField: ''` and constant numeric `colorDomain: [250, 250]`)
        //    need NO colour sum lane even under `sampleGain: false`, while categorical columns (`categoryCount >= 1`)
        //    and un-statted non-zero-span numeric columns (`domain: [0, 8]`) preserve their palette/ramp colours:
        const countOnlyCatalog = {
            hasAnyAreaGrids: true,
            hasMode2AreaMatch: () => false,
            hasMode0SplitAreaMatch: (_sf: string, _p10: number, cf: string) => cf === '',
        };
        for (const neutralOverride of [
            { colorField: '', isCategorical: false, categoryCount: 0 },
            {
                colorField: 'const_num',
                isCategorical: false,
                colorDomain: [250, 250] as [number, number],
                colorStatBounds: [250, 250] as [number, number],
            },
        ]) {
            const p = evaluateAreaDensityPlan(
                baseInput({
                    ...neutralOverride,
                    sizeField: '',
                    fluxParams: { pow10: 0, sampleGain: false },
                    catalog: countOnlyCatalog,
                })
            );
            assert.equal(p.neutralSingleColor, true);
            assert.equal(p.expectedAreaColorColumn, '');
            assert.equal(p.densityKind, 'exact');
            assert.equal(p.densityReason, 'area_counts_and_sums');
        }
        assert.equal(
            evaluateAreaDensityPlan(
                baseInput({
                    colorField: 'language',
                    isCategorical: true,
                    categoryCount: 1,
                    sizeField: '',
                    fluxParams: { pow10: 0, sampleGain: 'local' },
                    catalog: countOnlyCatalog,
                })
            ).neutralSingleColor,
            false
        );
        assert.equal(
            evaluateAreaDensityPlan(
                baseInput({
                    colorField: 'link_count',
                    isCategorical: false,
                    colorDomain: [0, 8],
                    colorStatBounds: null,
                    sizeField: '',
                    fluxParams: { pow10: 0, sampleGain: 'local' },
                    catalog: countOnlyCatalog,
                })
            ).neutralSingleColor,
            false
        );
    });

    it('gates first-frame getDensityInfo() on viewport coverage, drawn subtracted tiles, and smooth bakedColorSig', () => {
        const plan = evaluateAreaDensityPlan(baseInput());
        const zoomedSubArea: ResolvedMode2AreaData = {
            areaKind: 'mode0_split',
            column: '',
            hasGain: true,
            fullyCovered: true,
            resolvedNormBounds: { minU: 0.25, maxU: 0.75, minV: 0.25, maxV: 0.75 },
            cells: 32,
            regions: [
                {
                    z: 2,
                    tx: 1,
                    ty: 1,
                    key: '2/1/1',
                    normX0: 0.25,
                    normX1: 0.5,
                    normY0: 0.25,
                    normY1: 0.5,
                    qx0: 0,
                    qx1: 1,
                    qy0: 0,
                    qy1: 1,
                    cellBaseIndex: 0,
                },
            ],
            cellsBuffer: new Float32Array(4096),
            subtractedTileKeys: new Set(['0/0/0', '1/0/0', '2/1/1']),
        };
        assert.equal(
            doesAreaCoverNormBounds(zoomedSubArea, { minU: 0.3, maxU: 0.7, minV: 0.3, maxV: 0.7 }),
            true
        );
        assert.equal(
            doesAreaCoverNormBounds(zoomedSubArea, { minU: 0.0, maxU: 1.0, minV: 0.0, maxV: 1.0 }),
            false
        );
        assert.equal(
            tileKeyOverlapsNormBounds('2/1/1', { minU: 0.3, maxU: 0.7, minV: 0.3, maxV: 0.7 }),
            true
        );
        assert.equal(
            tileKeyOverlapsNormBounds('2/3/3', { minU: 0.3, maxU: 0.7, minV: 0.3, maxV: 0.7 }),
            false
        );

        assert.deepEqual(
            buildDensityInfo(plan, 9_000, 180_000, {
                activeArea: zoomedSubArea,
                hasGpuAreaBuffer: true,
                coversViewport: false,
                subtractedTilesDrawn: true,
                hasPendingAreaWork: true,
                hasExhaustedAreaFailure: false,
            }),
            {
                kind: 'loaded_only',
                reason: 'area_loading',
                message: formatDensityMessage('area_loading'),
                loadedRows: 9_000,
                totalRows: 180_000,
            }
        );

        assert.deepEqual(
            buildDensityInfo(plan, 9_000, 180_000, {
                activeArea: zoomedSubArea,
                hasGpuAreaBuffer: true,
                coversViewport: true,
                subtractedTilesDrawn: false,
                hasPendingAreaWork: true,
                hasExhaustedAreaFailure: false,
            }),
            {
                kind: 'loaded_only',
                reason: 'area_loading',
                message: formatDensityMessage('area_loading'),
                loadedRows: 9_000,
                totalRows: 180_000,
            }
        );

        const smoothPlan = evaluateAreaDensityPlan(
            baseInput({
                colorField: 'val_viridis',
                colorScale: 'viridis',
                colorDomain: [0, 50],
                colorStatBounds: [0, 100],
                isCategorical: false,
                sizeField: '',
                fluxParams: { pow10: 0, sampleGain: false },
            })
        );
        assert.equal(
            matchActiveAreaData(smoothPlan, {
                ...zoomedSubArea,
                hasGain: false,
                colorColumn: 'val_viridis',
                bakedColorSig: 'val_viridis:0:100:0:viridis',
            }),
            null
        );
        assert.notEqual(
            matchActiveAreaData(smoothPlan, {
                ...zoomedSubArea,
                hasGain: false,
                colorColumn: 'val_viridis',
                bakedColorSig: 'val_viridis:0:50:0:viridis',
            }),
            null
        );
    });
});
