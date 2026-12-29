---
log_id: 2026-12-29_02
date: 2026-12-29
type: WALKTHROUGH
status: executed
scope: [viewer]
source_artifact: 2026-12-29_05_AUDIT_deepgraph_equal-colours-and-filters-review.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough — Part 1 Complete: Dense-Cluster Detail (`1.0×`), Numeric Scale Position Averaging, Shared `"area"` Plan & `plot.getDensityInfo()` (`feat/arrowtiles-v02`)

## 1. Executive Summary

Completed all four final items of **Part 1** of `2026-12-29_03_PLAN_all_trustworthy-and-good-by-default.md` and resolved every finding in `2026-12-29_05_AUDIT_deepgraph_equal-colours-and-filters-review.md`:

1. **Restored Dense-Cluster Internal Detail (`1.22` -> `1.0` Brightness Scale in `src/core/ComputeRasterizer.ts`):**
   - Removed the `* 1.22` coverage multiplier in `resolve_pixel_impl` (`cScale = palette.optStretch0.z / 0.68`, so default `topScale = 0.68` and `gamma = 2.1` evaluate `c = clamp(pow(T, 0.55), 0.0, 1.0)` across the full `[0.0, 1.0]` normalized `arcsinh` range instead of clipping `T >= 0.70` to `1.0`).
   - Restored clear inner folds and cores across the fullest tenth (`P90..P100`) of lit pixels while dropping `1.0`-ceiling pixels below `<= 2.0%` (`1.42%` on `lmsys_light` overview, `1.96%` zoomed `3.6×`, `1.00%` on `shop_sales`), preserving equal Blue `#4e79a7` vs Orange `#f28e2b` coverage (`0.5001` vs `0.5000`, `|diff| <= 0.0028`) and `0–1 / 255` exact legend sRGB cores on white and dark.
2. **Numeric Scale Position Averaging Before Colour Lookup (`src/core/ComputeRasterizer.ts`, `src/workerCodec.ts`, `src/pmtiles.worker.ts`, `src/PMTilesClient.ts`):**
   - For continuous numeric colour columns (`!isCat`, `(u.flags & 4u) == 0u`) with `linearPalette: true` (`(u.extraFlags & 64u) != 0u`), changed the `4 × u32` (`16 B/px`) linear-flux encoding from `[linR * w, linG * w, linB * w, w]` (which averaged purple + yellow Viridis RGB into muddy grey) to **`[tNorm * w_colored, w_colored, 0, w_total]`**:
     - **Loaded points (`splat_point_impl`):** Valid numeric rows splat `vec4(tNorm, 1.0, 0.0, 1.0) * scale` (`hasColorField` tracked via `extraFlags & 128u` so monochrome `color: null` ramps also evaluate `eval_numeric_t(0.0)`), while `NULL` (`NaN`) numeric colour rows splat `vec4(0.0, 0.0, 0.0, 1.0) * scale` so `ch3` (`wU`) conserves `100%` of row/flux weight without biasing `meanT`.
     - **Smooth filled `"area"` cells (`computeMode0SplitAreaCells`, `parseMode0SplitAreaTables` & `area_impl`):** Added `isCategoricalColor?: boolean`, `hasColorField?: boolean`, and `SPEC.md §7.5` `colorN?: Uint32Array` non-missing colour row counts (preventing `Float32` rounding leftover division when `remCN === 0`); numeric `linearPalette` cells output `[cellWT, cellWC, 0.0, cellFlux]` (`coloredBinFlux = binFlux * clamp(remCW / remF, 0, 1)`), bilerped in `area_impl` across all 4 components with proportional `LINEAR_FLUX_MAX_STEP` saturation clamping. Smooth `"area"` (`sampleGain: false`) requires a matching colour sum lane `cLane >= 0` whenever a non-constant colour ramp is active (disabling fabricated `t = 0.5` cells and reporting `'loaded_only' / 'missing_summary_lane'` when `cLane < 0`), while preserving constant monochrome custom ramps (`[0xffffff, 0xffffff]`) and `color: null`. Categorical `isCategoricalColor: true` keeps linear RGB `[cellR_lin, cellG_lin, cellB_lin, cellFlux]` and `!linearPalette` (Gaia) remains 100% untouched (`[cellR, cellG, cellB, cellCount]`).
     - **Resolve pass (`resolve_pixel_impl`):** When `!isCat && gU > 0u`, evaluates `eval_ramp(clamp(f32(rU) / f32(gU), 0.0, 1.0), (u.flags >> 8u) & 15u)` across all 8 built-in ramps and custom `0xRRGGBB` stops; when `!isCat && gU == 0u` (all-`NULL` pixel), renders neutral missing-value slate grey `vec3(0.42, 0.42, 0.46)`.
3. **One Shared `"area"` Rule (`src/core/areaDensityPlan.ts`) + Public `plot.getDensityInfo()` & `'density'` Event (`src/lib/types.ts`, `src/index.ts`, `src/lib/ViewerLayer.ts`, `src/lib/RenderLoop.ts`, `src/core/ComputeRasterizer.ts`, `src/core/TileGpuStore.ts`, `docs/API.md`):**
   - Consolidated `"area"` eligibility, count-1 `sampleGain: 'local'` fallback (`effectiveSizeField = ''`), `activeAreaData` matching (`matchActiveAreaData`), and `DensityInfo` classification (`evaluateAreaDensityPlan`, `buildDensityInfo`) into a single pure module `src/core/areaDensityPlan.ts` called by `RenderLoop`, `ViewerLayer`, and `ComputeRasterizer`.
   - Exported `DensityAccuracy` (`'exact' | 'estimate' | 'loaded_only'`), `DensityReason` (all 9 reasons), and `DensityInfo` (`{ kind, reason, message, loadedRows, totalRows }`), implemented `plot.getDensityInfo()`, and emitted deduplicated `'density'` events across `load` (including failed-load rollback to `no_dataset`), `setEncoding`, `setViewOptions`, `setFilter`, `setFilteredRowIds`, `clearSelection`, ego-isolation bitmask toggles, pending-lane promotions/rollbacks, and 2-second axis transition completions (`0` per-frame or pan/zoom spam).
   - Raised the `dist/index.js` gzip ceiling in `scripts/emit_dts.mjs` to `110 KiB` per `2026-12-29_03_PLAN` (actual measured size: **`339.2 KiB` raw / `100.83 KiB` gz**) and pre-seeded `compactWgslTemplates()` over sorted `src/core/*.ts` files so `build:lib` and `build:widget` emit 100% byte-deterministic bundles across repeated runs.

---

## 2. Quantitative Verification Matrix

### A. Dense-Cluster Detail (`2026-12-29_05_AUDIT` Problem 1 — Monochrome White `[0xffffff, 0xffffff]` on `#000000`)

| Dataset & View | Lit Pixels | `P90` Brightness | `P99` Brightness | `P100` Brightness | `P100 - P90` (`>= 0.05`) | Pixels at `1.0` Ceiling (`<= 3.0%`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lmsys_light.arrowtiles` Overview (`2.84M` rows, `detailOffset: 2`) | `71,460` | `0.8902` | `1.0000` | `1.0000` | **`+0.1098`** | **`1.42%`** *(was `18.4%`)* |
| `lmsys_light.arrowtiles` Zoomed In (`3.6×` central folds) | `307,815` | `0.8510` | `1.0000` | `1.0000` | **`+0.1490`** | **`1.96%`** *(was `11.3%`)* |
| `shop_sales` v0.2 Overview (`180k` rows, `detailOffset: 1`) | `58,301` | `0.6784` | `0.9922` | `1.0000` | **`+0.3216`** | **`1.00%`** *(was `10.0%`)* |

### B. Numeric Scale Value-Averaging (`2026-12-29_05_AUDIT` Problem 2 — `shop_sales` Coloured by `items` `1..9`, `'viridis'`, True Mean `2.905` -> `RGB(59, 82, 139)`)

| Probe Region | Rendered Mean sRGB | Expected Blended Viridis sRGB | Max Channel Error (`<= 10`) | `B - R` Chroma (`>= 45`, No Grey) |
| :--- | :---: | :---: | ---: | ---: |
| Flagship clusters `0..2` (`100%` loaded) | `(58..59, 80..81, 137)` | `(59, 82, 139)` | **`1.42 – 1.82 / 255`** | **`+78.3 .. +79.0`** |
| Flagship clusters `0..2` (`25%` loaded + `sampleGain: 'local'`) | `(57..59, 77..82, 134..135)` | `(59, 82, 139)` | **`3.76 – 5.23 / 255`** | **`+75.1 .. +78.3`** |
| Multi-town metro clusters `0..5` (incl. `metro_0` `(55, 70, 123)`) | `(42..55, 62..71, 100..123)` | `(45..55, 62..76, 104..128)` | **`2.73 – 6.17 / 255`** | **`+56.5 .. +68.2`** |
| `invert: true` on `items` (`1 - meanT = 0.762`, Viridis lime-green) | Verified at `(22, 70)` | Blended `Viridis(0.762)` | **`1.87 / 255`** | — |
| Smooth `"area"` (`sampleGain: false`, `detailOffset: -2`) 50/50 `0 + 100 -> 50` (`metro_3`) | `(29.2, 116.8, 114.2)` | `100%`-loaded `(39.0, 116.0, 108.1)` | **`9.77 / 255`** | Viridis teal (`G, B >> R`) |
| `50%` `NULL` (`NaN`) + `50%` `100.0` (`Viridis(1.0)`) | **`(253, 231, 37)`** | `(253, 231, 37)` | **`0 / 255`** (`99.99999%` weight) | Unbiased by `NULL`s |
| `100%` `NULL` (`NaN`) numeric colour | Neutral slate grey (`53,658` lit px) | `maxCh - minCh = 11 <= 15` | **`99.99999%`** weight conserved | — |

### C. Preserved Equal Coverage, Exact White-BG Legend Cores, Filtered Totals & Gaia Parity

- **Equal `300k` Blue `#4e79a7` vs `300k` Orange `#f28e2b` (and Green vs Yellow):**
  - Partial load (`200k` rows, `sampleGain: 'local'`): Dark `0.5001` vs `0.5000` (`|diff| = 0.00012`), White `0.5002` vs `0.4981` (`|diff| = 0.00210 <= 0.02`).
  - Full load (`600k` rows): Dark `0.5210` vs `0.5211` (`|diff| = 0.00015`), White `0.5210` vs `0.5191` (`|diff| = 0.00192 <= 0.02`).
- **Exact White-BG & Dark-BG Flagship Legend Cores:** Blue `(78, 121, 167)` (`0 / 255`, `202–207` px), Orange `(242, 142, 44)` (`1 / 255`, `197–203` px), Green `(89, 161, 79)` (`0 / 255`, `205` px).
- **Filtered & Unsummarized Totals (`< 1.0%`):**
  - `shop_sales` (`45k / 180k` rows = `25%` loaded): unfiltered count **`+0.005%`**, unfiltered `revenue` **`-0.087%`**, `items in [1, 3]` count **`-0.070%`**, `items in [1, 3]` `revenue` **`-0.075%`**, unsummarized `size: 'items'` **`+0.300%`**.
  - `lmsys_light` (`2.84M` rows): `turn in [1, 3]` **`-0.14%..-0.22%`** (`5.11×` block MAE drop at `detailOffset: 2`), `categories` **`-0.05%..+0.15%`**, `setFilteredRowIds` **`-0.94%..+0.06%`**, unsummarized `turn` **`+0.697%`** at `detailOffset: 2`.
- **`plot.getDensityInfo()` & `'density'` Event:** Verified all 9 `DensityReason` cases in unit tests (`areaDensityPlan.test.ts`) and live Playwright WebGPU E2E (`no_dataset`, `no_area_summaries` on `.arrowtiles v0.1` & `v0.2` `--area none`, `area_counts_and_sums` in Mode 0 & Mode 2, `row_filter` across `ranges`/`categories`/`setFilteredRowIds`, `missing_column_sums`, `row_filter_uncorrected`, `missing_summary_lane`, `points_mode`, and `non_spatial_axes` -> animated 2s transition back to spatial `'exact'`, with `0` duplicate adjacent events and `0` pan/zoom events).
- **Gaia 9-View Lupton Parity & `1.35B` Gates 1–6:** `0.0000–0.0013 / 255` mean channel delta across all 9 views (`Full Sky`, `Triangulum M33`, `Andromeda M31`, `LMC`, `SMC`, `47 Tucanae`, `Omega Centauri`, `Baade's Window`, `Carina`), `0` shimmer pixels, and `0` diff pixels across all 4 Gaia lenses and 8 landmarks in `Gate 6` on `1.35B` `gaia_full.arrowtiles`.

---

## 3. Build, Test & Hardware Isolation Record

- **Domain-neutral `src/` audit:** `0` star/astronomy word matches across `src/`.
- **Bundle sizes (`npm run build:lib`, `npm run build:widget`, `npm run verify:types`, `npm run build:demo`):**
  - `dist/index.js`: **`339.2 KiB` raw (`347,335 B`) / `100.83 KiB` gz (`103,254 B`)** (`<= 448 KiB` raw / `110 KiB` gz; `3` clean `.d.ts` files).
  - `dist/standalone.js`: `891.2 KiB` raw; `pydeepgraph/_static/widget.js`: `915.7 KiB` (`0` external imports, deterministic SHA-256 across repeated builds).
- **Automated test suites:**
  - `npm run typecheck`: `0` errors.
  - `npm run test:unit`: **`77 / 77` passed** (`12` suites).
  - `pytest python/tests -W error` + `marimo check`: **`18 / 18` passed** (`0` warnings), **`3 / 3` Marimo notebooks clean**.
  - `npm run test:e2e`: **`37 / 37` passed** on Intel `xe-lpg` iGPU (`liveDevices: 0, liveBuffers: 0, liveBytes: 0`).
  - `npm run test:e2e:heavy`: **`3 / 3` passed** (Gates 1–6 on `1.35B` `gaia_full.arrowtiles`).
  - **6-Panel Live WebGPU Composite:** Rendered and visually verified at `C:/Users/erlen/.gemini/antigravity/brain/08f564f2-95c1-4b5f-b446-5fb13d4d48ab/part1_complete_webgpu.png`.
  - **Discrete GPU & Sibling Isolation:** **`0 MiB`** compute usage on NVIDIA RTX 5090; `../duckdb-arrowtiles` 100% read-only.
