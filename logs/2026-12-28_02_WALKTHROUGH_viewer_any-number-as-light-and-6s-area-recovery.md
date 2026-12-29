---
log_id: 2026-12-28_02
date: 2026-12-28
type: WALKTHROUGH
status: executed
scope: [viewer]
source_artifact: 2026-12-28_04_PLAN_deepgraph_any-number-as-light.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough — Any Number as Light, `sampleGain: 'local'`, 3.38× Deep-Zoom Speed-Up & `6 s` `"area"` Outage Self-Heal (`feat/arrowtiles-v02`)

## 1. Executive Summary

Implemented and adversarially hardened the data-agnostic linear-light engine (`2026-12-28_04_PLAN_deepgraph_any-number-as-light.md`), all four post-review LMSys corrections (`sampleGain: 'local'`, `rect`/`lasso` 2-pass non-double-brightening & cross-boundary gain conservation, hue-preserving `lightBackground` resolve, and `linearPalette` across points & smooth filled `"area"` cells), and the remaining `2026-12-28_03_AUDIT` items (`15 s` automatic self-healing on exhausted 4-try `"area"` backoff, `0`-frame missing-`"area"` return jumps, `10/10` `restoredAfterRowBitmask` deterministic test settling, and strict TypeScript typing in place of internal `any` helpers) while keeping `dist/index.js` at **`328.2 KiB` raw / `97.83 KiB` (`100,182 B <= 100,352 B`) gzipped** and **`0` star/astronomy identifiers or words in `src/`**:

1. **Three Data-Agnostic Light Modes (`src/workerCodec.ts`, `src/pmtiles.worker.ts`, `src/core/TileGpuStore.ts`, `src/lib/ViewState.ts`, `src/core/ComputeRasterizer.ts`, `apps/gaia/ControlsPanel.ts`):**
   - **Count-1 (`size: null`):** Every row emits unit linear light (`1`), reusing row counts (`grid.n`) and optional unweighted colour sums (`parseCount1AreaTables`, preserving full `grid.n` row counts even when nullable colour sum columns have `sum.n < grid.n`, and decoding 1-lane count-only `"area"` pieces when colour is categorical).
   - **Plain numeric weight (`size` column, `pow10` omitted or `0`, `SPEC.md §7.5.6`):** Fixed `listMode0SplitAreaMatches` so omitted `pow10` is `0.0` (not `1.0`), added structured `mode0PlainAreaMatches` (`listMode0PlainAreaMatches`, `0` `\0plain` string-key shortcuts) accepting unsplit `"area"` grids, rejected columns with `stats[col].min < 0` or categorical `size`, enforced `SPEC.md §6.3` neutral missing-category grey on categorical `NaN` rows in linear-light `Mode 0`, exposed `'True-Light Flux'` + `'(count = 1)'` + `min >= 0` `Size By` options on general datasets in `ControlsPanel.ts`, and hardened `derivePlainFluxUnit(stat, totalRows, relZoom)` against Stage-1 pre-gain `u32` underflow and single-pixel `u32` overflow up to `10^9` rows and `10^7` skewed outliers (`[0..10,000,000]`).
   - **Logarithmic weight (`size` column + non-zero `pow10`):** Preserved 2-magnitude split `"area"` subtraction and zoom-dependent bright-point knee compression.
2. **All Four LMSys Post-Review Corrections (Hardened):**
   - **Correction 1 (`sampleGain: 'local'`):** Implemented scale-invariant 5×5 cell-window local gain smoothed with a 20-average-row shrinkage prior towards the region factor and rescaled by `all / scaledSum` so total region light is 100.0% conserved (`-0.0178%` to `+0.3144%` end-to-end GPU readback across `25k` and `458k` loaded rows on `lmsys_light.arrowtiles`, eliminating the overview central square without `+2.7%` unscaled cell inflation). Auto-defaults to `'local'` when `pow10 === 0` and `metadata.priority.kind === 'random'`, and `false` on column-ordered archives, with synchronous stale-`"area"` invalidation across `sampleGain` and `colorField` transitions.
   - **Correction 2 (`rect` & `lasso` 2-pass conservation):** Fixed dark-background foreground/dimmed sRGB baseline subtraction (`srgbDelta = max(srgbWithBg - bg, 0.0)`) in `ComputeRasterizer.ts` (`passKind 1, 2`) so `#111111` background is never added twice in non-linear sRGB space (`0.0004 / 255` step interior delta and `0.1996×` exact `0.20` exterior dimming across both `rect` and `lasso`), and ran multiplicative `sampleGain` in `area_impl` before pixel-center `inGeo` clipping so cross-boundary Gaussian spread wings conserve `100.000000%` of light across `rect` / `lasso` seams (`1.6e-9%` 2-rect delta at `458k` rows; `3.8e-9%` 8-strip delta at `25k` rows / `113.4×` gain).
   - **Correction 3 (`lightBackground: true`):** Normalized linear-light foreground hue (`hueCol = srgbFg / lum0`) and boosted sparse dot coverage (`cov = pow(lum0, 0.68)`) across all 3 passes (`passKind 0, 1, 2`) so faint dots retain `100.0%` of their chromatic ink saturation instead of turning grey.
   - **Correction 4 (`linearPalette` on points & smooth `"area"` cells):** Added `linearPalette?: boolean` on `OpticalArcsinhStretch` (`true` default with `saturation: 1.0` default, reproducing single-category legend `#4e79a7` `[78, 121, 167]` to `0 / 255` steps) with identical `srgbChannelToLinear` conversion in `workerCodec.ts` (`computeMode0SplitAreaCells`), while setting `linearPalette: false, saturation: 2.7` in `apps/gaia/gaiaPreset.ts`.
3. **3.38× Deep-Zoom Speed-Up, Neutral Naming & `6 s` Server-Outage Self-Heal (`src/core/ComputeRasterizer.ts`, `src/PMTilesClient.ts`, `src/lib/RenderLoop.ts`):**
   - Gated the `atomicLoad` overflow pre-check in `splat_linear_flux_ch` behind `addU > 131072u`, lowered deep-zoom `fluxToU32Scale` (`absLogKnee > 6.8`) from `2,097,152` to `262,144`, and narrowed the normalized Gaussian spread cutoff radius from `ceil(3.0 * sig)` to `2.2 * sig` — cutting **Omega Centauri (`1.05M` points)** single-frame GPU time from **`72.6 ms` → `21.5 ms`** (`20.9 ms` cached, `0.296× <= 0.5×`, `3.38×` faster) and **LMC (`5.86M` points)** from **`52.2 ms` → `34.7 ms`** (`33.4 ms` cached).
   - Renamed `psf` → `spread` and `splat_linear_flux_star` → `splat_linear_flux_point` (`0` matches in `src/` for `star|psf|gaia|astro|galaxy|magellanic|stellar|magnitude|sky`).
   - Added tracked `DEAD_TILE_RECOVERY_COOLDOWN_MS + 25` (`15,025 ms`) automatic self-healing timers to exhausted `areaBackoffByPair` entries (recovering `46 / 46` fine areas at `800 × 600` and `56 / 56` at `960 × 540` after a full `6,000 ms` HTTP-500 outage with `0` user clicks), lifted `activeTiles.size === 0` on `deadTiles` wakeup timers, and added a `<= 2`-frame in-RAM overlap hold in `RenderLoop.ts` (`0` missing-`"area"` frames across `LMC <-> 47 Tucanae` return jumps).

---

## 2. Quantitative Results Across All 7 `"Done when"` Criteria & Interleaved Frame Times

### A. LMSys (`lmsys_light.arrowtiles`: `2,835,490` rows, `335,010,137` `num_of_tokens`) — `"Done when"` #1, #2, #5

| Mode | `detailOffset` | Loaded Rows | GPU On-Screen Total | Archive Truth | Relative Error |
| :--- | :---: | ---: | ---: | ---: | ---: |
| Count = `1`, smooth `"area"` cells | `-2` | `25,000` | `2,835,508` | `2,835,490` | **`+0.0006%`** (`< 0.5%`) |
| Count = `1`, smooth `"area"` cells | `2` | `458,389` | `2,834,901` | `2,835,490` | **`-0.0208%`** (`< 0.5%`) |
| Count = `1`, `sampleGain: 'local'` | `-2` | `25,000` | `2,835,326` | `2,835,490` | **`-0.0058%`** (`< 0.5%`) |
| Count = `1`, `sampleGain: 'local'` | `2` | `458,389` | `2,839,650` | `2,835,490` | **`+0.1467%`** (`< 0.5%`) |
| `size: 'num_of_tokens'`, smooth cells | `-2` | `25,000` | `335,002,692` | `335,010,137` | **`-0.0022%`** (`< 0.5%`) |
| `size: 'num_of_tokens'`, smooth cells | `2` | `458,389` | `334,778,660` | `335,010,137` | **`-0.0691%`** (`< 0.5%`) |
| `size: 'num_of_tokens'`, `sampleGain: 'local'` | `-2` | `25,000` | `334,950,602` | `335,010,137` | **`-0.0178%`** (`< 0.5%`) |
| `size: 'num_of_tokens'`, `sampleGain: 'local'` | `2` | `458,389` | `336,063,436` | `335,010,137` | **`+0.3144%`** (`< 0.5%`) |

- **Topics overview (`clusters_14`, `detailOffset: 2`):** `sampleGain: 'local'` eliminates the central `Z=2` square (`24×24` lit-block MAE vs `2.84M`-row truth cut `11.8×` from `0.0724` → **`0.0062`**).
- **2-Pass `rect` & `lasso` selections (`unselectedOpacity: 0` & `0.2`):** Complementary left + right `rect` sum matches unfiltered to **`1.6e-9%`** (`0.000046` messages across `2.84M`) and 8 vertical strips at `25k` rows (`113.4×` gain) match to **`3.8e-9%`**; interior selected foreground delta = **`0.0004 / 255` steps** (`0×` double-brightening); exterior unselected foreground ratio = **`0.1996×`**.
- **Single-category legend match (`language: "English"`, `#4e79a7` = `RGB(78, 121, 167)`):** Best pixel delta = **`0 / 255` steps** across `696` unit-exposure pixels; `NULL` (`NaN`) categorical rows render neutral missing-category grey (`maxChroma = 21 <= 24`, `SPEC.md §6.3`).
- **Light background (`#ffffff`):** Faint-dot (`8%–45%` ink) chromatic saturation = **`100.0%` preserved** (`45,757` faint pixels, `0` grey washout).
- **Auxiliary range-filter auto-disable continuity & billion-row skewed `[0..10M]` live GPU check:** Applying an auxiliary range filter on `turn` (`detailOffset: -2`, `113.4×` gain drop) changes mean screen luminance by **`+0.0096 / 255` steps**; at `10^9`-row `[0..10,000,000]` scale (`unit = 4,096`), `w = 1` deposits `2u > 0u` while `w = 10,000,000` deposits `24,538,710u < 3,758,096,384u`.

### B. Six Gaia Landmarks Brightness Parity vs Genuine `2c65921` (`960 × 540`, `detailOffset: 2`) — `"Done when"` #3

| Gaia Place (`gaia_135m_views.arrowtiles`) | Zoom | Loaded Rows | Mean Brightness Diff (`/ 255`) | Max Brightness Diff (`/ 255`) | Pixels `> 8 / 255` |
| :--- | ---: | ---: | :---: | ---: | ---: |
| 1. Large Magellanic Cloud | `36` | `5,857,911` | **`0.0084`** (`< 1.0`) | `0.93` | `0` |
| 2. Small Magellanic Cloud | `80` | `2,404,107` | **`0.1041`** (`< 1.0`) | `2.14` | `0` |
| 3. 47 Tucanae | `80` | `2,203,598` | **`0.1196`** (`< 1.0`) | `3.14` | `0` |
| 4. Omega Centauri | `114` | `1,052,288` | **`0.9009`** (`< 1.0`) | `5.14` | `0` |
| 5. Baade's Window | `36` | `7,613,913` | **`0.1611`** (`< 1.0`) | `1.00` | `0` |
| 6. Carina Nebula | `36` | `8,434,970` | **`0.000016`** (`< 1.0`) | `0.72` | `0` |

- **Effective Temperature (`teff_gspphot`) & Radial Velocities (`radial_velocity`) on LMC & Baade's Window:** **`0` changed pixels** (`maxStep = 0 / 255` across all `518,400` pixels).

### C. Interleaved Single-Frame GPU Times (Intel `xe-lpg` iGPU, `960 × 540`, 7 Alternating Rounds) — `"Done when"` #4

| View | Today's Classic Look (`v0.1` / `Mode 1`) | Previous New Look (`2c65921` Full / Cached) | Optimized New Look (Full / Cached Auto-Exp) | Ratio vs `2c65921` |
| :--- | ---: | ---: | ---: | :---: |
| **Omega Centauri** (`1.05M` points) | `8.2 ms` best (`11.1 ms` med) | `72.6 ms` / `65.4 ms` best (`80.1 ms` / `67.7 ms` med) | **`21.5 ms` / `20.9 ms`** best (`26.3 ms` / `24.0 ms` med) | **`0.296×` (`3.38×` faster, `<= 0.5×`)** |
| **Large Magellanic Cloud** (`5.86M` points) | `15.6 ms` best (`30.5 ms` med) | `52.2 ms` / `53.8 ms` best (`63.1 ms` / `55.3 ms` med) | **`34.7 ms` / `33.4 ms`** best (`36.2 ms` / `36.9 ms` med) | **`0.621× – 0.665×` (`1.50× – 1.61×` faster)** |
| **LMSys Topics** (`0.46M` messages) | `2.5 ms` best (`4.0 ms` med) | *not supported* | **`4.8 ms` / `4.8 ms`** best (`6.2 ms` / `6.6 ms` med) | — |

### D. Neutral Naming & `6 s` Server Outage Self-Heal — `"Done when"` #6, #7

- **Neutral Engine Source (`Done when #6`):** `git grep -n -i -E "(^|[^a-z])(stars?|psf|gaia|astro|galaxy|magellanic|stellar|magnitude|sky)([^a-z]|$)" -- src/` returns **`0` matches**; all Gaia presets & controls remain strictly inside `apps/gaia/`.
- **`6 second` HTTP-500 Outage Self-Heal (`Done when #7`):** After a `6,000 ms` server outage exhausts all 4 backoff attempts (`midOutage = 1` coarse region), `PMTilesClient` automatically self-heals after the `15 s` cooldown with **`0` user clicks** to **`46 / 46` exact fine `"area"` regions** (`800 × 600`) and **`56 / 56` exact fine `"area"` regions** (`960 × 540`), with `0` missing-`"area"` frames across `LMC <-> 47 Tucanae` return jumps.

---

## 3. Full Verification Matrix

- `npm run typecheck`: **PASSED** (`0` errors across `tsconfig.json` and `tsconfig.unit.json`).
- `npm run build:lib`: **PASSED** (`dist/index.js` = **`328.2 KiB` (`336,062 B <= 408 KiB`) raw / `97.83 KiB` (`100,182 B <= 100,352 B` = `98 KiB`, `99,805 B` level-9 gz) gzipped**; `dist/standalone.js` = `877.2 KiB`).
- `npm run build:widget` + `uv build python --out-dir python/dist`: **PASSED** (`python/pydeepgraph/_static/widget.js` = `901.8 KiB`, synced wheel + sdist).
- `npm run verify:types`: **PASSED** (`bundler` + `nodenext`, `.` + `./standalone`, plus real downstream `vite build`).
- `npm run build:demo`: **PASSED** (`dist-demo/`).
- `npm run test:unit`: **PASSED (`74 / 74` across 11 suites, `0` failures)**.
- `pytest python/tests -v -W error`: **PASSED (`18 / 18` in `7.78s`, `0` warnings)**.
- `marimo check python/examples/marimo_*.py`: **PASSED (`0` errors across all 3 showcase notebooks)**.
- `npx playwright test tests/arrowtiles-v02.spec.ts -g "Deterministic Mode 2" --repeat-each=10`: **PASSED (`10 / 10` consecutive runs)**.
- `npm run test:e2e`: **PASSED (`35 / 35` on Intel `xe-lpg` iGPU, `liveDevices: 0, liveBytes: 0`)**.
- `npm run test:e2e:heavy`: **PASSED (`3 / 3` on `public/gaia_full.arrowtiles` + `25k` LMSys, `0.0000%` shimmer, `0` view-switch HTTP downloads, `0` parity diffs across 4 views & 8 Gaia places, `liveDevices: 0, liveBytes: 0`)**.
- `nvidia-smi` discrete GPU coexistence check: **PASSED (`0 MiB` compute usage on NVIDIA RTX 5090)**.
- Sibling `duckdb-arrowtiles` repository: **PASSED (strictly read-only, untouched)**.
