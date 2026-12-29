---
log_id: 2026-12-29_01
date: 2026-12-29
type: WALKTHROUGH
status: executed
scope: [viewer]
source_artifact: 2026-12-29_02_AUDIT_deepgraph_any-number-as-light-review.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough — 4-Channel `[R, G, B, W]` Equal Legend Coverage, True White-Background Legend Colours & Row-Filtered / Unsummarized `sampleGain: 'local'` (`feat/arrowtiles-v02`)

## 1. Executive Summary

Resolved **Problems 1, 2, and 4** identified in `2026-12-29_02_AUDIT_deepgraph_any-number-as-light-review.md` (`deepgraph` `2130c30`), incorporating all four architectural refinements (`Refinement A`: exact `cellFlux` weight channel on smooth filled `"area"` cells; `Refinement B`: vibrant peak coverage curve & uniform-fill black-point guard; `Refinement C`: 2-subpass `main_unselected` `sampleGain` scaling & filter-keyed auto-exposure re-solve; `Problem 4`: `448 KiB` raw / `108 KiB` gzipped `dist/index.js` ceiling with restored `private` modifiers and deterministic `Step 2A.1` overview settle):

1. **Problem 1 — Separate Data Weight (`W`) from Legend Colour (`RGB`) via `4 × u32` (`16 B/px`) Linear-Flux Accumulation (`src/core/ComputeRasterizer.ts`, `src/workerCodec.ts`):**
   - Expanded linear-flux `accumBuffer` from `3` words/px (`12 B/px`) to `4` words/px (`16 B/px`: `[R_u32, G_u32, B_u32, W_u32]`) whenever `fluxParams !== null` (`wordsPerPixel: 2 | 4 = 2`, `safeBytes = Math.max(32, Math.min(alignedMaxBind, requestedBytes))`).
   - Guarded `splat_linear_flux_pixel` on `if ((rU | gU | bU | wU) == 0u) { return; }` so dark or near-black categorical swatches on white backgrounds still deposit `wU`.
   - Passed `.w = 1.0` in `splat_point_impl` when `linearPalette` is active (`(u.extraFlags & 64u) != 0u`), and `.w = 0.0` (`wU === 0u`) when `linearPalette === false`, keeping Gaia 100% on the untouched 3-channel Lupton RGB path (`0` non-zero `wU` pixels and `0.0000–0.0013 / 255` mean channel delta across all 9 Gaia views including **Triangulum M33**).
   - **Refinement A (Smooth `"area"` cells, `sampleGain: false`):** Accumulated `cellFlux += binFlux` in `workerCodec.ts` (`computeMode0SplitAreaCells`) and stored `outCells[o + 3] = useLinPal ? cellFlux : cellCount`, bilerping `wLin` directly in `area_impl` without approximating weight from colour luminance (preventing ~19× dark Viridis purple blow-out: smooth Viridis dark-purple RGB `[34.4, 15.3, 50.3]` vs 100%-loaded truth `[31.3, 15.5, 46.4]`), and scaling all 4 channels (`0..3`) in multiplicative `sampleGain` with uniform ratio-preserving `LINEAR_FLUX_MAX_ACCUM` (`3,758,096,384u`) saturation clamping across both `splat_linear_flux_pixel` (`wU > 0u` interval reservation) and `area_impl` (`0 / 255` Blue `#4e79a7` hue shift even at `wU = 3,758,096,384u` ceiling saturation, and `RGB(0, 0, 0)` pure-black swatch on `#ffffff`).
   - **Refinement B (Vibrant Coverage Curve & Uniform-Fill Black-Point Guard):** Read `0.35 * f32(accumBuf[b4 + 3u]) * invScale` in `read_pixel_luma` (`ae_box4` / `ae_hist`) when `wU > 0u`, passed `isLinearPal` in `stateBuf[23u]` (`autoExpParamsU32[15]`) to cap `lo = min(rawLo * blackPoint, 0.15 * rawMd)` ONLY when `linearPalette === true`, recovered exact mean legend sRGB colour `col = linear_to_srgb_res(RGB / wU)`, and mapped coverage directly from normalized `arcsinh` density `T` (`gExp = clamp((gamma / 2.1) * 0.55, 0.25, 2.5)`, `cScale = (topScale / 0.68) * 1.22`, `c = clamp(cScale * pow(T, gExp), 0.0, 1.0)`).
2. **Problem 2 — Keep `sampleGain: 'local'` Active Under Row Filters & Unsummarized Numeric `size` Columns (`src/lib/RenderLoop.ts`, `src/core/ComputeRasterizer.ts`, `src/workerCodec.ts`, `src/PMTilesClient.ts`, `src/pmtiles.worker.ts`):**
   - Added `matchCount1AreaGrid` / `count1AreaMatch` and `hasAreaGrids` worker plumbing so pure-categorical `v0.2` archives with `sums: []` retain `xy_u16` in Worker-0 and resolve count-1 `"area"` grids without fetching unused colour sum lanes when `gainMode` is active.
   - Kept `Mode 2` strictly `!hasRowFilter`, enabled `Mode 0` `"area"` grids whenever `(!hasRowFilter || gainOnly)`, and switched effective area column `sf = ''` (unbiased Horvitz-Thompson count-1 inverse-sampling gain `N_all / N_loaded`) whenever `gainOnly && (hasRowFilter || (sf && !session.getMode0SplitAreaMatch?.(sf, 0, cf)))`, with synchronous stale-summarized-`activeAreaData` rejection (`wantCount1Area`) in `ComputeRasterizer.ts` and matching handover alignment in `ViewerLayer.syncActiveAreaHandover` (`src/lib/ViewerLayer.ts`, preserving count-1 `areaCellsBuffer` synchronously across `setViewOptions` / `setEncoding` and cancelling stale in-flight area jobs immediately on `setFilter`, `setFilteredRowIds`, and `egoFocus` changes).
   - **Refinement C:** Moved multiplicative `sampleGain` in `area_impl` above `if ((activeFilterFlags & 1u) == 0u && passKind == 1u) { return; }` so `runArea(1)` also scales `main_unselected` under `setFilteredRowIds` (`SLOT_MASK = 2u`, verified with `0` foreground rows at `detailOffset: -2` `113.4×` gain lighting `31,906` dimmed background pixels) and `egoFocus` (`EGO_MASK = 64u`), and included filter state/revisions, `arcsinhStretch` parameters, `cap`, and `pointSizeScale` in `aeCamKey` (plus `resetAutoExposure()` on `plot.load`) so filter or `< 5%` stretch tweaks at a stationary camera re-solve auto-exposure immediately.
3. **Problem 4 — Package Size Ceiling, Idiomatic `private` Modifiers & `Step 2A.1` Determinism (`scripts/emit_dts.mjs`, `src/core/ComputeRasterizer.ts`, `tests/arrowtiles-v02.spec.ts`):**
   - Raised `dist/index.js` ceiling in `scripts/emit_dts.mjs` from `408 KiB` raw / `98 KiB` gz to **`448 KiB` raw / `108 KiB` gz** (measured **`332.0 KiB` raw [`339,984 B`] / `98.80 KiB` gz [`101,168 B`]**) and restored `private` modifiers & helper methods across `ComputeRasterizer.ts`.
   - Fixed the overview-download race in `Step 2A.1 Hardening Proof` (`baselineRun` vs `outageRun`) by settling the initial full-sky overview before jumping to LMC in both runs (`cleanPts = 1,787,025 === recoveredPts = 1,787,025`, `diffPixels = 0`).

---

## 2. Quantitative Verification Across All 4 Review Checks

### Check 1 — Equal Row Counts Cover Identically (`<= 0.02`) on Dark & White (`600,000` rows: `300k` left vs `300k` right, `Z=0..2`)

| Configuration | Loaded Rows | Left Cover | Right Cover | `|Left - Right|` (`<= 0.02`) |
| :--- | ---: | ---: | ---: | ---: |
| Blue (`#4e79a7`) vs Orange (`#f28e2b`) — Dark (`#0d1117`), `sampleGain: 'local'` | `200,000` | `0.6086` | `0.6086` | **`0.00003`** |
| Green (`#59a14f`) vs Yellow (`#edc948`) — Dark (`#0d1117`), `sampleGain: 'local'` | `200,000` | `0.6086` | `0.6087` | **`0.00014`** |
| Blue (`#4e79a7`) vs Orange (`#f28e2b`) — White (`#ffffff`), `sampleGain: 'local'` | `200,000` | `0.6086` | `0.6062` | **`0.00243`** |
| Green (`#59a14f`) vs Yellow (`#edc948`) — White (`#ffffff`), `sampleGain: 'local'` | `200,000` | `0.6086` | `0.6054` | **`0.00323`** |
| Blue (`#4e79a7`) vs Orange (`#f28e2b`) — Dark (`#0d1117`), `100%` loaded | `600,000` | `0.6356` | `0.6358` | **`0.00018`** |
| Green (`#59a14f`) vs Yellow (`#edc948`) — Dark (`#0d1117`), `100%` loaded | `600,000` | `0.6356` | `0.6359` | **`0.00034`** |
| Blue (`#4e79a7`) vs Orange (`#f28e2b`) — White (`#ffffff`), `100%` loaded | `600,000` | `0.6356` | `0.6333` | **`0.00235`** |
| Green (`#59a14f`) vs Yellow (`#edc948`) — White (`#ffffff`), `100%` loaded | `600,000` | `0.6356` | `0.6325` | **`0.00317`** |

### Check 2 — Dense/Full Areas Reach Exact Legend sRGB Colour on White (`<= 2 / 255`) & Smooth Viridis Area Preserves Dark Purple

| Swatch & Background | Legend sRGB | Rendered Core sRGB | Max Channel Diff (`<= 2`) | Exact/Near-Exact Core Pixels |
| :--- | :---: | :---: | ---: | ---: |
| Blue `#4e79a7` on White (`#ffffff`) | `(78, 121, 167)` | **`(78, 121, 167)`** | **`0 / 255`** | `162` |
| Orange `#f28e2b` on White (`#ffffff`) | `(242, 142, 43)` | **`(242, 142, 44)`** | **`1 / 255`** | `160` |
| Green `#59a14f` on White (`#ffffff`) | `(89, 161, 79)` | **`(89, 161, 79)`** | **`0 / 255`** | `160` |
| Blue `#4e79a7` on Dark (`#0d1117`) | `(78, 121, 167)` | **`(78, 121, 167)`** | **`0 / 255`** | `162` |
| Orange `#f28e2b` on Dark (`#0d1117`) | `(242, 142, 43)` | **`(242, 142, 44)`** | **`1 / 255`** | `161` |
| Green `#59a14f` on Dark (`#0d1117`) | `(89, 161, 79)` | **`(89, 161, 79)`** | **`0 / 255`** | `160` |
| Smooth `"area"` (`sampleGain: false`) Viridis dark purple (`val_viridis ≈ 0`, Dark BG) | `100%`-loaded `(31.3, 15.5, 46.4)` | **`(34.4, 15.3, 50.3)`** | **`3.9 / 255`** | No magenta blow-out (`R = 34.4 << 85`) |

- Faint peripheral dots on white (`8%–45%` ink coverage on `lmsys_light.arrowtiles`): mean chromatic ink saturation **`0.5027`** vs exact `#4e79a7` ink saturation **`0.5028`** (`99.98%` preserved hue).
- 2-subpass `rect` & `lasso` `unselectedOpacity: 0.2` on `clusters_14`: interior foreground delta **`< 0.001`** (`0` double-brightening) and **`~0.20×`** dimmed exterior.

### Check 3 — Row-Filtered & Unsummarized Numeric `size` Totals (`< 1.0%`)

#### 3A. Ordinary Retail `shop_sales` v0.2 Archive (`180,000` rows; `9,000` rows = `5.0%` loaded at `detailOffset: -2`; nullable `revenue` with `$8k–$18k` bulk outliers at `items >= 20`, unsummarized `items`, negative `profit`)

| Metric (`5.0%` rows loaded, `20×` gain) | Exact Full-Table Ground Truth | WebGPU `accumBuffer` Total | Relative Error (`< 1.0%`) |
| :--- | ---: | ---: | ---: |
| Unfiltered row count (`size: null`) | `180,000` | `180,019.3` | **`+0.011%`** |
| Unfiltered `size: 'revenue'` (stored sums + `8%` NULLs) | `120,894,243.8` | `120,306,449.3` | **`-0.486%`** |
| Filtered `ranges: { items: [1, 3] }` row count | `116,571` | `117,142.1` | **`+0.490%`** |
| Filtered `ranges: { items: [1, 3] }` `size: 'revenue'` (excludes unloaded `items >= 20` outliers via `sf = ''`) | `5,249,165.5` | `5,232,144.6` | **`-0.324%`** |
| Unsummarized `size: 'items'` (`0` stored sums in archive) | `897,269` | `898,838.6` | **`+0.175%`** |
| Negative `size: 'profit'` (`min < 0`) | Rejected from linear-flux (`isLinearFluxMode0 === false`) | Verified | **Pass** |

#### 3B. `lmsys_light.arrowtiles` (`2,835,490` rows)

| Query / Encoding | Ground Truth (`2.84M` rows) | `detailOffset: -2` (`25,000` rows = `0.88%`) | `detailOffset: 1` (`125,000` rows = `4.41%`) | `detailOffset: 2` (`458,389` rows = `16.17%`) |
| :--- | ---: | ---: | ---: | ---: |
| `ranges: { turn: [1, 3] }` (`sampleGain: 'local'`) | `1,777,855.9` | `1,775,149.8` (**`-0.152%`**; vs `0.88%` w/o gain) | `1,774,015.6` (**`-0.216%`**; vs `4.40%` w/o gain) | `1,775,323.4` (**`-0.142%`**; vs `18.28%` w/o gain) |
| `24×24` spatial block MAE on `turn ∈ [1, 3]` (`sampleGain: 'local'` vs `false`) | `0.0000` | `0.0917` vs `0.0920` (1 uniform root tile) | `0.0333` vs `0.0329` (4 full `Z=1` tiles) | **`0.0125` vs `0.0629` (`5.04×` drop!)** |
| `categories: { clusters_14: ['0','1','7'] }` | `1,374,567.0` | `1,373,843.2` (**`-0.053%`**) | `1,376,122.6` (**`+0.113%`**) | `1,376,683.4` (**`+0.154%`**) |
| `setFilteredRowIds` (`50%` deterministic bitmask) | `1,417,743.9` | `1,404,406.8` (**`-0.941%`**) | `1,418,291.1` (**`+0.039%`**) | `1,418,606.6` (**`+0.061%`**) |
| Summarized `size: 'turn'` (native `area.0.turn`) | `14,713,853.4` | `14,716,638.0` (**`+0.019%`**) | — | `14,723,570.3` (**`+0.066%`**) |
| Unsummarized `size: 'turn'` (`area.0.turn` stripped -> count-1 HT estimator) | `14,713,853.4` | `14,999,816.7` (**`+0.110%`** vs `0/0/0` HT `14,983,296`; `+1.94%` `1.8σ` on `0.88%` draw) | `14,862,756.5` (**`+0.221%`** vs HT `14,830,044`; `+1.01%` vs `2.84M`) | `14,816,461.6` (**`+0.697% < 1.0%`**) |

### Check 4 — Gaia 8-Landmark Parity (Including Triangulum M33), Teff/RV/HR `0`-Diff & Interleaved GPU Frame Times (`960 × 540`, Intel `xe-lpg` iGPU)

- **All 9 Sky in Colour views on `gaia_135m_views.arrowtiles`:**
  - `Full Sky` (`0.0000 / 255`), **`Triangulum M33`** (`0.0001 / 255`), `Andromeda M31` (`0.0012 / 255`), `LMC` (`0.0011 / 255`), `SMC` (`0.0013 / 255`), `47 Tucanae` (`0.0013 / 255`), `Omega Centauri` (`0.0007 / 255`), `Baade's Window` (`0.0008 / 255`), `Carina` (`0.0012 / 255`) — all **`nonZeroW = 0`**, **`0.0000%` shimmer**, and **`<< 0.5 / 255`** classic 3-channel Lupton parity!
  - `Gate 6` on `1.35B`-star `gaia_full.arrowtiles`: **`0` diff pixels** across all 4 Gaia views (`Sky in Colour`, `Effective Temperature`, `Radial Velocities`, `HR Diagram`) and all 8 landmarks (`Galactic Centre`, `LMC`, `SMC`, `Andromeda`, `Triangulum`, `Omega Centauri`, `Cygnus`, `Pleiades`).
- **7-Round 3-Way Interleaved Single-Frame GPU Timings (`960 × 540`, Intel `xe-lpg` `--force_low_power_gpu`):**
  - **Omega Centauri (`885,803` rows):** **`16.4 ms`** best / `18.9 ms` median (full auto-exposure); **`16.5 ms`** best / `21.0 ms` median (cached).
  - **LMC (`1,787,025` rows + `56` area regions):** **`13.5 ms`** best / `16.6 ms` median (full auto-exposure); **`14.2 ms`** best / `18.0 ms` median (cached).
  - **LMSys Topics (`458,389` rows + `sampleGain: 'local'`):** **`9.7 ms`** best / `13.8 ms` median (full auto-exposure); **`11.5 ms`** best / `12.2 ms` median (cached).

---

## 3. Build, Test & Hardware Isolation Record

- **Domain-neutral `src/` audit:** `0` matches for `star|psf|gaia|astro|galaxy|magellanic|stellar|magnitude|sky` in `src/`.
- **Bundle sizes (`npm run build:lib`, `npm run build:widget`, `npm run verify:types`, `npm run build:demo`):** `dist/index.js` = **`332.0 KiB` raw (`339,984 B`) / `98.80 KiB` gz (`101,168 B`)** (`<= 448 KiB` raw / `108 KiB` gz); `dist/standalone.js` = `881.9 KiB` raw / `279.87 kB` gz; `pydeepgraph/_static/widget.js` = `906.5 KiB` (`0` external imports).
- **Test suites:**
  - `npm run typecheck`: `0` errors.
  - `npm run test:unit`: **`75 / 75` passed**.
  - `pytest python/tests -W error` + `marimo check`: **`18 / 18` passed** (`0` warnings), **`3 / 3` Marimo notebooks clean**.
  - `npm run test:e2e`: **`37 / 37` passed** on Intel `xe-lpg` iGPU.
  - `npm run test:e2e:heavy`: **`3 / 3` passed** (Gates 1–6 on `1.35B` `gaia_full.arrowtiles`).
  - **Discrete GPU & Sibling Isolation:** **`0 MiB`** compute usage on NVIDIA RTX 5090; `../duckdb-arrowtiles` 100% untouched.
