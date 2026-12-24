---
log_id: 2026-12-23_02
date: 2026-12-23
type: WALKTHROUGH
status: executed
scope: [engine]
source_artifact: priority1_pure_engine_split_walkthrough.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Priority 1 Walkthrough — Closed, 100% Data-Agnostic `deepgraph` Engine Split & Honest `apps/gaia/`

## 1. Outcome Summary

Executed the 4-commit EGM-hardened Priority 1 engine/application split on branch `engine-app-split`, transforming `src/` into a closed, 100% data-agnostic WebGPU visualization engine (`cosmos.gl` layer) while restricting `apps/gaia/` and `python/examples/marimo_gaia_1_35b.py` strictly to real measured columns present in `.arrowtiles` archives:

- **Bundle Footprint Reduction:** Externalized bundler entry `dist/index.js` shrank from **`366.84 kB` (`90.01 kB` gzipped)** down to **`316.50 kB` (`76.07 kB` gzipped)** (`-15.5%` gzipped) after removing `LightField.ts`, `Mode 3`/`Mode 4`, Hammer/ICRS projections, `esa_*` ramps, `slotMagBins`, and `shaderExtension`.
- **Exhaustive Zero-Leakage Gate on `src/`:** `0` matches across `src/` for any astronomy/LMSys column name, projection, colormap, threshold (`rawSize > 30`), `LightField`, `shaderExtension`, `slotMagBins`, `magnitudeField`, `metricType`, or `auxField`.
- **Pre-Light `f49c87e` Reference Image Parity (Intel `xe-lpg` iGPU, `480×270`):**
  - `Apparent Color-Magnitude Diagram (BP-RP vs G)` vs `f49c87e` HR diagram: **`0 / 129,600` changed pixels (`100%` git blob SHA-1 identity, `corr = 1.000000000`)**.
  - `Sky in Colour (G, BP-RP)` vs `f49c87e` optical sky: **`13 / 129,600` single-ULP (`1/255`) pixels (`mean_abs_delta = 0.000033 / 255`, `corr = 0.999999996`)**.
  - `Effective Temperature (GSP-Phot Teff)` vs `f49c87e` Teff mean-field: **`max_delta = 1/255` (`mean_abs_delta = 0.069614 / 255`, `corr = 0.999993379`)** via `CustomColorStops` (`GAIA_TEFF_STOPS`).
  - `Radial Velocities (Mean km/s)`: Pure unweighted per-pixel mean of measured `radial_velocity` (`rdbu` over `[-42, 42] km/s`, synthetic `5×` `farPlx` weight removed).

---

## 2. Commit Log (`engine-app-split`)

1. **`8efda8f` — `test: add LMSys reference baselines, straddling-30 guard, and GPUTexture stats`**
   - Recorded 3 Intel `xe-lpg` reference snapshots on `/samples/lmsys_sample.arrowtiles` (`lmsys-categorical-model-points`, `lmsys-numeric-tokens-points`, `lmsys-numeric-tokens-mean-field`), added an in-memory `.arrowtiles` `v0.1` straddling-`30` (`10, 25, 30, 35, 80` in `[1..100]`) monotonicity guard, and added format/mip/MSAA-aware `GPUTexture` byte accounting (`liveTextures`, `totalCreatedTextures`, `totalDestroyedTextures`, folded into `liveBytes`) in `tests/helpers/gpuStats.ts`.
2. **`9a659c4` — `refactor: remove companion LightField subsystem while preserving async shader startup`** (`-1,520` lines)
   - Surgically removed `src/core/LightField.ts`, `LoadDatasetOptions.light`, `keepAllRows`, `drewFineLevel`, and dead `RenderLoop.ts` timing fields while keeping `ComputeRasterizer.prepareFilterPipelines()` background compilation intact.
3. **`cc53dcc` — `fix: redraw cleared selection/hover overlays and reconfigure WebGPU swapchain on DPI change`**
   - Added missing `markDirty()` triggers in `ViewerLayer.ts` across brush/lasso commit ring/arc clearing, short-lasso preview clearing, `handleCanvasClick` `hadHoverEdges`, and `handleCanvasHover` null-decode/error `pendingDecode` cleanup, plus `devicePixelRatio` swapchain reconfiguration in `Renderer.ts` / `RenderLoop.ts`.
4. **`c06089e` — `refactor: complete closed data-agnostic WebGPU engine split and honest Gaia app`**
   - Deleted `apps/gaia/gaiaShaders.ts`, `Mode 3`, `Mode 4`, `inverse_hammer`, `forward_hammer_vec`, `icrs_pm_to_gal_vel`, `esa_*` WGSL branches, `shaderExtension`, `slotMagBins`, `magnitudeField`, `isTokens = rawSize > 30.0`, and all `isOptical` axis/`flipY`/transition/scale-demotion hijacks.
   - Added signed `domain -> range` spans across all modes, `'turbo'` (`scaleId == 7u`, Mikhailov Apache-2.0 polynomial) + `CustomColorStops` (`scaleId == 8u`, `2..16` `0xRRGGBB` stops packed into the `336 B` uniform `paletteBuffer` bound in `ComputeBGL` `@binding(6)` & `ResolveBGL` `@binding(3)`, `0` extra storage buffers), opt-in `SizeChannelEncoding.zoomReveal?: [number, number] | null`, and `options.encoding > preset.defaultEncoding > metadata.view > stats` precedence.
   - Restricted `apps/gaia/` (`gaiaPreset.ts`, `ControlsPanel.ts`, `main.ts`) and `python/examples/marimo_gaia_1_35b.py` strictly to real measured columns, added a closed read-only `Awaiting Gaia DR4 Columns` info folder in `ControlsPanel.ts`, pruned all 11 obsolete old-slug/fake-view reference PNGs, and wired `tests/reference-images.spec.ts` into `npm run test:e2e`.

---

## 3. Verification Gates Passed (`0 MiB` on RTX 5090)

- **Zero-Leakage Grep Gate (`src/`):** `0` matches.
- **`npm run typecheck`:** PASS (`tsc --noEmit` + `tsconfig.unit.json`).
- **`npm run build:lib` / `build:widget` / `build:demo` / `verify:types`:** PASS (`3` sealed `.d.ts` files forbidding retired symbols, external `bundler` + `NodeNext` `tsc` + downstream `vite build`).
- **`npm run test:unit`:** `29/29` PASS (`6` suites).
- **`pytest python/tests -v -W error` & `marimo check`:** `15/15` PASS (`0` warnings) & both Marimo apps clean.
- **`npm run test:e2e` (Intel `xe-lpg` iGPU):** `11/11` PASS across all 8 specs (`brush-mosaic`, `ego-edges`, `idle-redraw`, `library-embed`, `marimo-anywidget`, `phase8b-hdr-density`, `picking-layer`, `reference-images`), `liveDevices === 0`, `liveBuffers === 0`, `liveTextures === 0`, `liveBytes === 0`.
- **`node scripts/verify_phase5b.mjs` (Live `1.35B` `gaia_full.arrowtiles` + `2.84M` `lmsys_d7_proportional_25k.arrowtiles`):** PASS (`484,289` lit pixels in Mode 0, `0` WebGPU validation errors in Mode 0 & Mode 2 `CustomColorStops`, `0` retained CPU column arrays across `21` uploaded LMSys tiles).
