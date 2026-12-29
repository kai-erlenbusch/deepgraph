import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
    buildDensityInfo,
    buildSessionAreaCatalogProbe,
    evaluateAreaDensityPlan,
    matchActiveAreaData,
    type AreaDensityPlanInput,
    type AreaSummaryCatalogProbe,
} from '../../src/core/areaDensityPlan.ts';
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

describe('areaDensityPlan — Shared "area" eligibility, activeAreaData matching & all 9 DensityReason classifications', () => {
    it('covers all 9 DensityReason values with exact kind, message, and row counts', () => {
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

        assert.equal(seenReasons.size, 9, 'all 9 DensityReason enum values must be exercised');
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
    });
});
