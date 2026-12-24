---
log_id: 2026-12-23_02
date: 2026-12-23
type: WALKTHROUGH
status: executed
scope: [engine]
source_artifact: priority1_pure_engine_split_walkthrough.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Priority 1 + 1.1 Walkthrough — Closed, 100% Data-Agnostic `deepgraph` (`0.2.0`) Engine Split & Honest `apps/gaia/`

## 1. Outcome Summary

Executed the 4-commit EGM-hardened Priority 1 engine/application split plus the Priority 1.1 post-audit polish pass (`8efda8f`..`c94b252`) on branch `engine-app-split`, transforming `src/` into a closed, 100% data-agnostic WebGPU visualization engine (`0.2.0`) while restricting `apps/gaia/` and `python/examples/marimo_gaia_1_35b.py` strictly to real measured columns present in `.arrowtiles` archives:

- **Bundle Footprint Reduction:** Externalized bundler entry `dist/index.js` shrank from **`366.84 kB` (`90.01 kB` gzipped)** down to **`320.68 kB` (`77.12 kB` gzipped)** (`-14.3%` gzipped) after removing `LightField.ts`, `Mode 3`/`Mode 4`, Hammer/ICRS projections, `esa_*` ramps, `slotMagBins`, and `shaderExtension`.
- **Expanded Zero-Leakage Gate on `src/`:** `0` matches across `src/` (code and comments) for any astronomy/LMSys column name, projection, colormap, threshold (`rawSize > 30`), landmark (`M31`, `M33`, `LMC`, `SMC`, `bulge`, `Milky Way`, `Galactic`, `Andromeda`, `Doppler`, `HEALPix`), `LightField`, `shaderExtension`, `slotMagBins`, `magnitudeField`, `metricType`, or `auxField`.
- **100% Dataset-Neutral Default `'optical'` Mode + Declarative `OpticalToneMapping` / `ZoomRevealConfig`:**
  - By default (when `opticalTone` is omitted), `'optical'` mode uses pure linear sizing, unit opacity weight, and flat unit `'auto'` exposure (`1.0`), so a `zoomReveal` threshold below `[0..1]` (`[-1, -1]`) changes brightness by **`0.000%`**.
  - `GAIA_DEMO_PRESET` supplies `GAIA_OPTICAL_TONE` + `GAIA_ZOOM_REVEAL` in `apps/gaia/gaiaPreset.ts`, producing **`0 / 129,600` changed pixels** on `Sky in Colour (G, BP-RP)` compared to `c06089e` (`13 / 129,600` single-ULP pixels vs pre-light `f49c87e`, `corr = 0.999999996`), while `Apparent Color-Magnitude Diagram (BP-RP vs G)` matches `f49c87e` at **`0 / 129,600` changed pixels (`corr = 1.000000000`)**.
- **Idempotent `setEncoding(getEncoding())` & Persistent Extra-Column GPU Filters:**
  - Added `pipeline?: 'cartesian' | 'optical'` and `opticalTone?: OpticalToneMapping | null` to `DeepgraphEncoding` so `plot.setEncoding(plot.getEncoding())` stays in `'optical'` mode with `0` visual drift.
  - Removed `!ctx.isTransitioning` from `FilterGpuResources.planGpuFilterExecution` so unmapped extra-column GPU filters remain active both mid-transition and after 2-second axis flips (`31,685` lit pixels before flip -> `31,519` mid-flip -> `31,684` after flip vs `121,928` unfiltered).

---

## 2. Commit Log (`engine-app-split`)

1. **`8efda8f` — `test: add LMSys reference baselines, straddling-30 guard, and GPUTexture stats`**
   - Recorded 3 Intel `xe-lpg` reference snapshots on `/samples/lmsys_sample.arrowtiles`, added an in-memory `.arrowtiles` `v0.1` straddling-`30` (`10, 25, 30, 35, 80` in `[1..100]`) monotonicity guard, and added format-aware `GPUTexture` byte accounting (`liveTextures`, `totalCreatedTextures`, `totalDestroyedTextures`, folded into `liveBytes`) in `tests/helpers/gpuStats.ts`.
2. **`9a659c4` — `refactor: remove companion LightField subsystem while preserving async shader startup`** (`-1,520` lines)
   - Surgically removed `src/core/LightField.ts`, `LoadDatasetOptions.light`, `keepAllRows`, `drewFineLevel`, and dead `RenderLoop.ts` timing fields while keeping `ComputeRasterizer.prepareFilterPipelines()` background compilation intact.
3. **`cc53dcc` — `fix: redraw cleared selection/hover overlays and reconfigure WebGPU swapchain on DPI change`**
   - Added missing `markDirty()` triggers in `ViewerLayer.ts` across brush/lasso commit ring/arc clearing, short-lasso preview clearing, `handleCanvasClick` `hadHoverEdges`, and `handleCanvasHover` null-decode/error `pendingDecode` cleanup, plus `devicePixelRatio` swapchain reconfiguration in `Renderer.ts` / `RenderLoop.ts`.
4. **`c06089e` — `refactor: complete closed data-agnostic WebGPU engine split and honest Gaia app`**
   - Deleted `apps/gaia/gaiaShaders.ts`, `Mode 3`, `Mode 4`, Hammer/ICRS WGSL, `esa_*` branches, `shaderExtension`, `slotMagBins`, `magnitudeField`, `isTokens = rawSize > 30.0`, and all `isOptical` axis/`flipY`/transition/scale-demotion hijacks; added signed `domain -> range`, `'turbo'`, `CustomColorStops`, and `options.encoding > preset.defaultEncoding > metadata.view > stats` precedence.
5. **`c94b252` — `fix: preserve extra-column filters on axis flips, neutralize optical defaults, and add 25k cluster baseline`** (Priority 1.1 Polish Pass)
   - Fixed extra-column GPU filter persistence across 2-second axis flips (`FilterGpuResources.ts`), made `setEncoding(getEncoding())` idempotent in `'optical'` mode, moved all remaining Gaia dynamic-range & zoom-step constants into declarative `OpticalToneMapping` / `ZoomRevealConfig` (`GAIA_OPTICAL_TONE` / `GAIA_ZOOM_REVEAL` in `apps/gaia/gaiaPreset.ts`), renamed `"Not in This Archive Yet"` with exact ESA DR3/DR4 table/column names and `"Mean Field (Per-Pixel Mean)"`, restored ESA Band #7 `'magma'` dark-BG on `Radial Velocities`, bumped version to `0.2.0`, and added a real-cluster `lmsys_d7_proportional_25k` reference snapshot.

---

## 3. Verification Gates Passed (`0 MiB` on RTX 5090)

- **Expanded Zero-Leakage Grep Gate (`src/`):** `0` matches.
- **`npm run typecheck` / `build:lib` / `build:widget` / `build:demo` / `verify:types`:** PASS (`deepgraph@0.2.0`, `3` sealed `.d.ts` files forbidding retired symbols, external `bundler` + `NodeNext` `tsc` + downstream `vite build`).
- **`npm run test:unit`:** `29/29` PASS (`6` suites).
- **`pytest python/tests -v -W error` & `marimo check`:** `15/15` PASS (`0` warnings) & both Marimo apps clean.
- **`npm run test:e2e` (Intel `xe-lpg` iGPU):** `12/12` PASS across all 8 specs (`brush-mosaic` [incl. `4g` filter-across-flip], `ego-edges`, `idle-redraw`, `library-embed`, `marimo-anywidget`, `phase8b-hdr-density`, `picking-layer`, `reference-images` [incl. `lmsys-25k-real-clusters-points`, no-op `zoomReveal` invariance, and `setEncoding(getEncoding())` idempotency]), `liveDevices === 0`, `liveBuffers === 0`, `liveTextures === 0`, `liveBytes === 0`.
- **`node scripts/verify_phase5b.mjs` (Live `1.35B` `gaia_full.arrowtiles` + `2.84M` `lmsys_d7_proportional_25k.arrowtiles`):** PASS (`484,293` lit pixels in Mode 0, `0` WebGPU validation errors in Mode 0 & Mode 2 `CustomColorStops`, `138.6 ms` LMSys cold boot, `0` retained CPU column arrays across `21` uploaded LMSys tiles).
