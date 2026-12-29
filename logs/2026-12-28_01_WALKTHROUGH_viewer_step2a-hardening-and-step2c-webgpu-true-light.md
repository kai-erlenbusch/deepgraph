---
log_id: 2026-12-28_01
date: 2026-12-28
type: WALKTHROUGH
status: executed
scope: [viewer]
source_artifact: 2026-12-27_01_PLAN_viewer_arrowtiles-v02-loader-and-area-grids.md
conversation_id: 738095cc-989c-41ba-a902-fe0aaf3ba954
---

# Walkthrough — Step 2A.1 `"area"` Hardening & Step 2C WebGPU `Mode 0` True-Light Linear-Flux Engine (`feat/arrowtiles-v02`)

## 1. Executive Summary

Completed all items of the Step 2A forensic audit (`2026-12-28_01_AUDIT`) and landed Step 2C (`Mode 0` True-Light linear-flux + live self-computed GPU `arcsinh` auto-exposure + `32 × 32` 2-magnitude split `"area"` reconstruction + Gaia `Column C` defaults & menu controls) on `feat/arrowtiles-v02` across three local commits (`ef5504d`..`fb08292`), while keeping `src/` 100% data-agnostic (`0` Gaia/astronomy column names or domain thresholds) and keeping the sibling `duckdb-arrowtiles` repository untouched:

1. **Step 0 — Rescued Multi-GB `v0.2` Test Archives Into Gitignored `logs/assets/v02_test_files/`:**
   - Rescued `gaia_135m_views.arrowtiles` (`2.93 GB`, `134,884,266` stars across all 8 zoomed landmarks, `maxZoom = 9`, 14 lanes including `area.0` `teff_gspphot` and split `area.1` `flux_g` + `flux_g*bp_rp`), `p_lmc.arrowtiles` (`350 MB`, `16,375,286` stars), and `p_gaia_sample.arrowtiles` (`5.9 MB`, `149,942` stars) into gitignored `logs/assets/v02_test_files/`.
2. **Step 2A.1 Hardening (`ef5504d`):**
   - Evicted rejected PMTiles header/leaf-directory Promises from `pmtiles`'s `SharedPromiseCache` + `pendingFetches` on network failure, replaced permanent single-strike `areaFailedByPair` with 4-try `500 / 1000 / 2000 ms` exponential `areaBackoffByPair` + column-reselection resets + `15 s` `deadTiles` recovery (`0` pixel diffs after a `0.4 s` HTTP-500 outage hitting leaf directories & `"area"` pieces on `gaia_135m_views.arrowtiles`).
   - Removed the `areaFetchInflight.size === 0` recount spin-loop, raised `tier1` `"area"` fetch priority (`450 / max(260, 380 - 12*z)`) above leaf point tiles (`240`) with `45 ms` / `8`-tile progressive coalescing, published `onAreaDataUpdated` live during continuous wheel zoom, and routed point-tile Zstd/IPC decodes preferentially to non-`0` idle workers (`19 <= 20` recounts on `20 Mbit/s` Baade's Window jump, first finer `Z >= 4` update in `5–9 ms`).
   - Unclamped `Mode 2` dynamic-range encoding to archive `[stats.min, stats.max]` (`MODE2_MAX_TU = 4095u` 12-bit, `MODE2_W_UNIT = 8u`, `MODE2_MAX_WSUM = 1,048,576u` 20-bit, preserving `18,724` stars/px Galactic Bulge capacity while cutting LMC `teff_gspphot` error from `~874 K` to `-1.03 K` global mean / `13.17 K` P95), implemented atomic single-frame `subtractedTileKeys` handover (`0` double-counted frames across `3,849` checked frames), added a `16 MiB` decoded `"area"` cache cap, and updated only the 3 `Mode 2` reference PNGs (`0` diffs on `Mode 0` & `Mode 1`).
3. **Step 2C.1 — Data-Agnostic `Mode 0` Linear-Flux + Live GPU Auto-Exposure + Split `"area"` Pass (`356c214`):**
   - Added declarative, domain-agnostic `OpticalFluxModel` & `OpticalArcsinhStretch` options on `OpticalToneMapping` (`src/lib/types.ts`, `src/index.ts`, `docs/API.md`). When unset, `ComputeRasterizer` executes the legacy `v0.1` `2 × u32` `Mode 0` shader with `0` pixel diffs across all `v0.1` reference & `31.81 GiB` `gaia_full` tests.
   - Added declarative split `"area"` grid matching (`listMode0SplitAreaMatches`), **Trap M-2** nullable `range: Int16` validity-bitmap protection + `SPEC.md §7.5.5` omitted-weight fallback, and CSR-by-cell `Float64` `SPEC.md §7.5.3` Worker-0 residual subtraction (`computeMode0SplitAreaCells`, `0 B` in `dist/index.js`).
   - Implemented `3 × atomic<u32>` (`12 B/px`) linear RGB accumulation in `ComputeRasterizer.ts` (`0` `zoomReveal` / Russian-roulette faint-star dropping, `fadeAlpha = 1.0` on `"area"` promotion), `<= 3`-storage-buffer `area_main` split-cell bilinear splatting with `@binding(4)` 2D `rect`/`lasso` masking & 5-case synchronous auto-disable, and a single-encoder 4-dispatch GPU screen-percentile auto-exposure pass (`ae_box4 -> ae_blur7 -> ae_hist -> ae_solve`, `[4%, 50%, 99.7%]` `(lo, k, w)` with `5%` stationary camera hysteresis, `0` borrowed ground-truth exposure, `0` `mapAsync` stall, `0` arrival flicker).
4. **Step 2C.2 — Gaia App `Column C` Defaults, Transparent User Controls & Full Live WebGPU Verification (`fb08292`):**
   - Updated `apps/gaia/gaiaPreset.ts` (`GAIA_TRUE_LIGHT_OPTICAL_TONE`, `GAIA_V02_DEMO_PRESET`, `hasGaiaV02SplitFluxArea`) to activate the approved `Column C` defaults (`gamma = 2.1`, `saturation = 2.7`, `autoExposure = true`, `brightCompression = true`, `sizeZoomReveal = null`) automatically on `v0.2` Gaia archives with split-flux `"area"` grids while keeping `v0.1` Gaia archives on legacy `GAIA_OPTICAL_TONE`.
   - Exposed `True-Light Flux`, `Contrast Gamma`, `Color Saturation`, and `Bright-Star Compression` alongside `Auto Exposure` & `Manual Exposure` in `apps/gaia/ControlsPanel.ts` (preserving custom `savedTrueLightTone` across `True-Light Flux` OFF → ON toggles), added synchronous stale-`"area"` eviction across mode/column switches in `ViewerLayer.ts` & `RenderLoop.ts`, and hardened cross-file WGSL identifier scoping in `scripts/viteWgslPlugin.ts`.
5. **Adversarial Review Hardening (Two-Pass Spatial Dimming, Auto/Manual Exposure Parity & Split-Bin PSF Energy Conservation):**
   - **3-Pass `"area"` Dimming & Full-Scene Exposure (`src/core/ComputeRasterizer.ts`):** Split `area_main` into `area_main` / `area_unselected` / `area_selected` entry points so dimmed 2D spatial `rect`/`lasso` selections (`unselectedOpacity > 0`, `useTwoPassDim`) keep `"area"` grids seamless across both dimmed background and bright foreground (and never drop `"area"` after `clearSelection()`), and accumulated full-scene `unselected + selected` linear flux before `encodeAutoExposurePass` under `useTwoPassDim` (eliminating `615,000×` dark-background auto-exposure blowout when brushing bright cores or full viewports).
   - **Zoom-Normalized `Manual Exposure` & `pointOpacity` Split-Area Parity (`src/core/ComputeRasterizer.ts`, `src/core/PickingLayer.ts`, `src/core/TileGpuStore.ts`):** Kept `autoExpStateBuffer` tracking zoom-normalized `invKneeFlux` when `exposure !== 'auto'` (so `Manual Exposure` gain `0.05..16.0` never freezes at a stale zoom's `invKneeFlux`), scaled split `"area"` linear flux by manual `pointOpacity` (`opMul`, `0.20000000×` exact parity with loaded stars), and unified `resolveEncodingFlags` / `packSlotDomainRangeUniforms` across `ComputeRasterizer` and `PickingLayer` (fixing `PickingLayer` `zoomReveal` parity under `isLinearFluxMode0` while shrinking `dist/index.js` to `97.77 KiB` gz).
   - **Deep-Zoom Split-Bin PSF Energy Conservation & `deadTiles` Idle Wakeup (`src/workerCodec.ts`, `src/pmtiles.worker.ts`, `src/PMTilesClient.ts`):** Added per-bin `brightGrow` & `maxSigma` PSF energy scaling in `computeMode0SplitAreaCells` (`Omega Centauri` `detailOffset = 0` P99 luma error cut from `5.75%` → `3.14%`) and scheduled a tracked `15 s` `deadTiles` wakeup timer when `activeTiles.size === 0` after an initial 4-attempt outage.

---

## 2. Real Intel `xe-lpg` WebGPU Engine Quantitative Accuracy Table (`960 × 540`, `Column C`, Live Self-Computed GPU Auto-Exposure)

Every WebGPU panel below was rendered live by `deepgraph`'s real WebGPU engine on integrated Intel `xe-lpg` (`--force_low_power_gpu`, `0 MiB` on RTX 5090, `0` borrowed ground-truth exposure parameters), comparing **Col A (`Points-Only`)** and **Col C (`v0.2 Loaded + 32×32 Split Area`)** against **Col D (`100%-Stars Ground Truth`, `maxTileCache: 1500`)** over `16 × 16 px` screen blocks:

| Target (`gaia_135m_views.arrowtiles` / `p_gaia_sample.arrowtiles`) | `detailOffset` | Loaded Stars / Total (`%`) | Luma Err Med (P99): `Points-Only` → `v0.2 + Area` | Chroma Err Med (P99): `Points-Only` → `v0.2 + Area` |
| :--- | :---: | ---: | :---: | :---: |
| 1. Andromeda M31 (`zoom 48`) | `2` (`Z <= 7`) | `1,219,893 / 1,219,893` (`100.0%`) | `0.00% (0.00%)` → **`0.00% (0.00%)`** | `0.000 (0.000)` → **`0.000 (0.000)`** |
| 2. Triangulum M33 (`zoom 150`) | `2` (`Z <= 7`) | `95,032 / 95,032` (`100.0%`) | `0.00% (0.00%)` → **`0.00% (0.00%)`** | `0.000 (0.000)` → **`0.000 (0.000)`** |
| 3. Large Magellanic Cloud (`zoom 36`) | `2` (`Z <= 7`) | `5,857,911 / 17,509,290` (`33.5%`) | `7.76% (28.78%)` → **`0.12% (1.29%)`** | `0.014 (0.067)` → **`0.003 (0.009)`** |
| 4. Small Magellanic Cloud (`zoom 80`) | `2` (`Z <= 8`) | `2,404,107 / 2,998,121` (`80.2%`) | `2.74% (12.02%)` → **`0.00% (0.89%)`** | `0.003 (0.018)` → **`0.000 (0.006)`** |
| 5. Omega Centauri (`zoom 114`) | `2` (`Z <= 8`) | `1,052,288 / 1,052,288` (`100.0%`) | `0.00% (0.00%)` → **`0.00% (0.00%)`** | `0.000 (0.000)` → **`0.000 (0.000)`** |
| 6. 47 Tucanae (`zoom 80`) | `2` (`Z <= 8`) | `2,203,598 / 2,779,715` (`79.3%`) | `1.53% (9.45%)` → **`0.08% (0.43%)`** | `0.002 (0.018)` → **`0.000 (0.006)`** |
| 7. Baade's Window (`zoom 36`) | `2` (`Z <= 7`) | `7,613,913 / 64,347,649` (`11.8%`) | `4.19% (25.84%)` → **`0.31% (1.30%)`** | `0.022 (0.076)` → **`0.003 (0.013)`** |
| 8. Carina Nebula (`zoom 36`) | `2` (`Z <= 7`) | `9,234,970 / 36,880,575` (`25.0%`) | `6.33% (22.73%)` → **`0.22% (1.04%)`** | `0.025 (0.055)` → **`0.003 (0.011)`** |
| Sparse: Andromeda M31 (`zoom 48`, `2 fewer levels`) | `0` (`Z <= 5`) | `286,804 / 1,219,893` (`23.5%`) | `2.97% (13.72%)` → **`2.15% (7.47%)`** | `0.024 (0.037)` → **`0.004 (0.015)`** |
| Sparse: Triangulum M33 (`zoom 150`) | `0` (`Z <= 7`) | `95,032 / 95,032` (`100.0%`) | `0.00% (0.00%)` → **`0.00% (0.00%)`** | `0.000 (0.000)` → **`0.000 (0.000)`** |
| Sparse: Triangulum M33 (`zoom 150`, `2 fewer than Z=7`) | `-2` (`Z <= 5`) | `47,190 / 95,032` (`49.7%`) | `0.86% (29.20%)` → **`0.69% (14.42%)`** | `0.010 (0.050)` → **`0.007 (0.043)`** |
| Sparse: Omega Centauri (`zoom 114`, `2 fewer levels`) | `0` (`Z <= 6`) | `217,261 / 1,052,288` (`20.6%`) | `8.08% (26.94%)` → **`1.01% (3.14%)`** | `0.028 (0.044)` → **`0.004 (0.014)`** |
| Full Sky `v0.2` (`p_gaia_sample`, `zoom 1.61`) | `0` (`Z <= 0`) | `19,477 / 149,942` (`13.0%`) | `6.80% (25.65%)` → **`3.21% (21.06%)`** | `0.016 (0.067)` → **`0.020 (0.054)`** |

- **20 Mbit/s LMC Jump Arrival Stability (`tests/arrowtiles-v02.spec.ts` Test 7):** `0` double-counted frames across `229–274` checked animation frames, `firstL = 0.2141 → finalL = 0.2112` (`maxRelSwing = 0.0000–0.0022 < 0.08`).

---

## 3. Bundle Size & Full Verification Matrix Record

- **Bundle Sizes (`npm run build:lib` & `npm run build:widget`):**
  - `dist/index.js`: **`335.1 KiB` raw (`343,165 B <= 417,792 B` [`408 KiB`]) / `97.77 KiB` gzipped (`100,115 B <= 100,352 B` [`98 KiB`])**, externals `["pmtiles", "p-queue", "fflate"]`, `0 B` main-thread Arrow parser weight.
  - `dist/standalone.js`: **`880.6 KiB` raw (`277.84 kB` gz)** self-contained ESM + Blob worker.
  - `dist/mosaic.js`: **`16.30 kB` raw (`4.87 kB` gz)**.
  - `python/pydeepgraph/_static/widget.js`: **`905.2 KiB` raw (`284.97 kB` gz)**, `0` external imports, packaged into `pydeepgraph-0.2.0-py3-none-any.whl` and `pydeepgraph-0.2.0.tar.gz`.
- **Verification Matrix (100% PASS):**
  - `npm run typecheck`: **PASS** (`0` errors across library, demo, and unit configs)
  - `npm run build:lib`: **PASS** (`335.1 KiB` raw / `97.77 KiB` gz)
  - `npm run build:widget` + `uv build python --out-dir python/dist`: **PASS**
  - `npm run verify:types`: **PASS** (`bundler` + `nodenext` + real downstream `vite build`)
  - `npm run build:demo`: **PASS**
  - `npm run test:unit`: **`68 / 68` PASS** (`10` suites)
  - `pytest python/tests -v -W error`: **`18 / 18` PASS** (`0` warnings, including wheel/sdist SHA-256 parity)
  - `marimo check` (all 3 showcase notebooks): **`3 / 3` PASS**
  - `npm run test:e2e`: **`34 / 34` PASS** on Intel `xe-lpg` WebGPU (`0` uncaptured WebGPU errors, `liveDevices: 0, liveBytes: 0`)
  - `npm run test:e2e:heavy`: **`3 / 3` PASS** on `31.81 GiB` `public/gaia_full.arrowtiles` `v0.1` (`0` pixel diffs across all 4 views + 8 landmarks, `512 MiB` / `100 MiB` GPU byte caps honored, `liveDevices: 0, liveBytes: 0`)
  - Hygiene & GPU Coexistence: **`0` Gaia/astronomy or demo strings in `src/`**, `git diff --check main` clean, sibling `duckdb-arrowtiles` untouched, **`0 MiB` on NVIDIA RTX 5090** (`nvidia-smi`).
