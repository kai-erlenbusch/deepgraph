---
log_id: 2026-12-30_05
date: 2026-12-30
type: WALKTHROUGH
status: executed
scope: [viewer]
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough — Pre-Release Polish: First-Frame `getDensityInfo()`, `8 × 8` Window Light Check & Temporal/Small-Number Legends

Resolves all three pre-release items from [`2026-12-30_10_AUDIT_deepgraph_part4-complete-review.md`](../../../duckdb-arrowtiles/logs/2026-12-30_10_AUDIT_deepgraph_part4-complete-review.md) on branch `feat/arrowtiles-v02` in three focused commits (`fe8f396`..`a11381d`), keeping `dist/index.js` at **`364.1 KiB` raw / `108.04 KiB` gz (`107.66 KiB` level-9 gz)** (`< 110.0 KiB` packed ceiling) and **`0` pixel diffs** across all Gaia and LMSys reference images.

---

## 1. Commits Executed (1 Commit per Point)

1. **`fe8f396` — Point 1: First-frame `getDensityInfo()` & `"area"` handover screen truth**
   - **Root causes identified & reproduced on `0176a76`:**
     1. Zooming out (`detailOffset: -2` + `fitView()`) after `"area"` cells had been resolved only for a zoomed-in sub-box (`resolvedNormBounds` e.g. `[0.25..0.75] × [0.0..0.625]`) left `hasGpuAreaBuffer === true`, so Frame 1 reported `exact / area_counts_and_sums` while the newly uncovered outer viewport drew loaded points only (`ratioToSettled = 0.4688` on `regional_cities`, `0.5999` on `shop_sales`).
     2. When `100%` of visible leaves were loaded (`regions: []`, `nothing_hidden`), `detailOffset: -2` + a second change (`exposure: 1.1`) caused `TileGpuStore.applyAreaHandoverVisibility` (which previously gated handover on `regions.length > 0`) to drop `Z = 1..2` immediately on Frame 1 (`ratioToSettled = 0.6005`) while `isAreaResolvedBoundsStale` remained `false` (`candZ` unchanged), falsely reporting `exact / area_counts_and_sums`.
     3. In smooth `sampleGain: false`, pairing `detailOffset: -2` with a `colorDomain` / `colorScale` / `invertScale` change drew stale baked `[R, G, B, W]` cells for 1 frame before the worker recomputed `bakedColorSig`.
   - **Fixes:**
     - Recorded `resolvedNormBounds` and `bakedColorSig` on `ResolvedMode2AreaData` (`src/pmtiles/areaGridSync.ts`).
     - Added `computeVisibleNormBounds`, `doesAreaCoverNormBounds`, `tileKeyOverlapsNormBounds`, and `expectedBakedColorSig` matching in `src/core/areaDensityPlan.ts`, gating `buildDensityInfo`'s `areaActiveOnScreen` on `coversViewport !== false && subtractedTilesDrawn !== false`.
     - Updated `TileGpuStore.applyAreaHandoverVisibility` and `areAreaSubtractedTilesReady` (`src/core/TileGpuStore.ts`) so `regions.length === 0` (`nothing_hidden`) keeps subtracted visible leaves drawn until the replacement `"area"` buffer arrives, and drops stale `"area"` data if any subtracted tile is unloaded before handover.
   - **Proof (`tests/v02-legend-and-density-info.spec.ts` + `tests/unit/areaDensityPlan.test.ts`):**
     - Added a synchronous Frame-1 `accumBuffer` readback test (`copyBufferToBuffer` encoded inside the first `requestAnimationFrame` callback); verified it **failed on `0176a76`** (`ratioToSettled = 0.4688..0.6005` while claiming `exact`), and **passes `5/5` scenarios** on `fe8f396` (`loaded_only / area_loading` whenever light is incomplete, and `|ratioToSettled - 1.0| <= 0.0002` whenever `exact` or `estimate` is reported on Frame 1).

2. **`8b9ea82` — Point 2: `8 × 8` per-window screen-light truth check & `80 × 80` blackout proof**
   - Extended `compareScreenBlockLightAgainstTruth` (`tests/helpers/screenBlockLight.ts`) to partition `[0, 1]^2` into `8 × 8` table windows, select every window fully on screen with `>= 500` matching rows, and compare its rendered light share against ground truth (`maxWindowRelError < 0.30`).
   - Corrected the row-count comments in `tests/v02-default-look.spec.ts` from `180,000` / `120,000` to `320,000` / `200,000`.
   - Verified across all 11 chained actions on `shop_sales` (`320,000` rows) and `regional_cities` (`200,000` rows): `10–60` windows checked per step, worst window error across all 11 steps = **`11.19%` (`< 30%`)**.
   - Verified negative control: planting an `80 × 80` black square at canvas pixels `x: 630..709, y: 70..149` on `regional_cities` overview slips under whole-screen totals (`relTotalError = 0.31% < 1%`, `misplacedLightFraction = 1.74% < 3%`) and decisively trips the per-window check at **`maxWindowRelError = 66.76% > 30%`** (`wx = 6, wy = 0, rows = 598`).

3. **`a11381d` — Point 3: Arrow `Date32`/`Timestamp` & small-number (`~0.00001`, `< 1e-12`) legend formatting**
   - Exposed `fieldTypes: Record<string, string>` from `synthesizeSessionMetadata` (`src/worker/archiveCatalog.ts`) onto `DatasetMetadataSummary` (`src/lib/types.ts`).
   - Removed the `1.0` scale floor in `computeColumnPercentileDomain` (`src/worker/tileColumns.ts`) and `DatasetSession.recordTopTileQuantiles` (`src/lib/DatasetSession.ts`), switched `isNeutralSingleColorConfig` (`src/core/areaDensityPlan.ts`), `ControlsPanel.renderNumericLegend` (`apps/gaia/ControlsPanel.ts`), `ViewState.computeColorClampMetadata` / `computeMode2EncRange`, and WGSL / worker zero-span guards (`1e-6 -> 1e-30`) to scale-safe tolerances so small numeric domains (`~0.00001` down to `< 1e-12`) preserve `1%–99%` quantiles, `"or less"` / `"and more"` clamping flags, and full Viridis colour ramps.
   - Upgraded `formatColorBoundValue` (`src/lib/ViewState.ts`) to format `'date32'` as UTC `YYYY-MM-DD` (turning `1577851200000` into `"2020-01-01 or less"`), `'date64'` / `'timestamp'` adaptively in UTC (`YYYY-MM-DD` for `>= 2d` spans, `YYYY-MM-DD HH:MM` for `1m..48h`, `HH:MM:SS` for `1s..1m`, `HH:MM:SS.sss` for `< 1s`), plain decimals down to `1e-7` (`"0.00000383 or less"`, `"0.0000263 and more"`), and compact scientific notation below `1e-7` (`"7.28e-13 or less"`, `"8.42e-12 and more"`), returning `'0'` strictly for `val === 0`.

---

## 2. Verification Matrix

- `npm run typecheck`: **PASS**
- `npm run build:lib`: **PASS** (`dist/index.js` = **`364.1 KiB` raw / `108.04 KiB` gz [`110,636 B` < `110.0 KiB`]**)
- `npm run build:widget` & `python -m build`: **PASS** (`python/pydeepgraph/_static/widget.js` = `949.2 KiB`, `0` external imports)
- `npm run verify:types` & `npm run build:demo`: **PASS**
- `npm run test:unit`: **PASS (`85 / 85`)**
- `pytest python/tests -W error`: **PASS (`18 / 18`)**
- `marimo check` (all 3 showcase notebooks): **PASS (`3 / 3`)**
- `npm run test:e2e`: **PASS (`44 / 44` on Intel `xe-lpg` iGPU, `0` pixel diffs across all Gaia & LMSys reference images)**
- `npx playwright test tests/v02-area-mean-field.spec.ts -g "Step 2A.1 Hardening Proof"`: **PASS (`1 / 1`)**
- `npm run test:e2e:heavy`: **PASS (`3 / 3` on `1.35B` `gaia_full.arrowtiles`, `0` pixel diffs across 4 Gaia views & 8 deep-sky landmarks, `liveDevices = 0`, `liveBytes = 0`)**
- `nvidia-smi`: **`0 MiB`** Deepgraph VRAM on NVIDIA RTX 5090; no push or publish performed.
