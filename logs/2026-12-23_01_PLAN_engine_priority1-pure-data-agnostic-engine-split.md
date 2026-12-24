---
log_id: 2026-12-23_01
date: 2026-12-23
type: PLAN
status: executed
scope: [engine]
source_artifact: priority1_pure_engine_split_plan.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Priority 1 Implementation Plan (v2, EGM-Hardened) — Pure `deepgraph` (`cosmos.gl`-Style) Engine Split & Cleanup

## Goal Description

Transform `deepgraph` (`src/`) on branch `engine-app-split` into a **closed, 100% data-agnostic WebGPU visualization engine** (the `cosmos.gl` layer), completely free of astronomy projections, Gaia/LMSys column names or `rawSize > 30` thresholds, astronomy colormap names, raw-WGSL string-splicing hooks (`shaderExtension`), and companion `.light.pmtiles` files (`LightField.ts`), while preserving async shader startup speedups, fixing the draw-only-on-change stale-frame & DPI bugs, and restricting `apps/gaia/` strictly to real measured columns present in the archive.

---

## Clean `0.2.0` Public TypeScript API (`src/lib/types.ts` & `src/index.ts`)

- **Removed from public types:** `ExperimentalColorScaleName` (`'esa_age' | 'esa_dust' | 'esa_extinction'`), `ExperimentalOptions`, `ShaderExtension`, `DeepgraphOptions.shaderExtension`, `LoadDatasetOptions.light`, `TelemetrySnapshot.trailTimeKyr`, and `DatasetMetadataSummary.magnitudeField`.
- **Added to public types:** `'turbo'` (Mikhailov's Apache-2.0 6-term polynomial), `CustomColorStops = ReadonlyArray<number>` (`2..16` `0xRRGGBB` stops packed into the uniform `paletteBuffer` bound in both compute and fragment resolve passes, `0` extra storage buffers), signed/reversed `domain: [start, end]` across all modes, and optional `SizeChannelEncoding.zoomReveal?: [number, number] | null` (`[overviewMinT, deepMinT]` in normalized `domain` units) so general `'optical'` datasets render 100% of `size.domain` monotonically with zero hidden `1/3` cutoff while `GAIA_DEMO_PRESET` opts into `[1 / 3, -1 / 21]` faint-star reveal explicitly.

---

## Execution Sequence (4 Atomic, Isolated, Test-Gated Commits)

1. **Commit 1 — Baseline LMSys & Data-Agnostic Guards + Safe `GPUTexture` Lifecycle Tracking**
   - `tests/reference-images.spec.ts`: Add 3 deterministic `480×270` reference snapshots on `/samples/lmsys_sample.arrowtiles` (`lmsys-categorical-model-points.png`, `lmsys-numeric-tokens-points.png`, `lmsys-numeric-tokens-mean-field.png`) plus an in-memory `.arrowtiles` straddling-`30` monotonicity E2E test (`size` values `10, 25, 30, 35, 80` across `domain: [1, 100]`) in `'cartesian'` (`points`) (extended to `'optical'` in Commit 4).
   - `tests/helpers/gpuStats.ts`: Hook `GPUDevice.prototype.createTexture` and `GPUTexture.prototype.destroy` with format-aware `WeakMap` byte accounting (`liveTextures`, `totalCreatedTextures`, `totalDestroyedTextures`, folded into `liveBytes`).
2. **Commit 2 — Surgical Removal of `LightField` (Preserving Async Shader Startup)**
   - Delete `src/core/LightField.ts`, `tests/light-field.spec.ts`, and `tests/unit/lightField.test.ts`.
   - Restore uniform `2 × u32` (`8 B/px`) commutative accumulation in `ComputeRasterizer.ts` while keeping `prepareFilterPipelines()` async compilation.
   - Clean `LoadDatasetOptions.light`, `keepAllRows`, `drewFineLevel`, dead `RenderLoop.ts` timing fields (`SLOW_FRAME_MS`, `STILL_AFTER_MS`, `lastMoveTime`, `fineFrameMs`, `lastGpuDoneTime`), `package.json` `"test:e2e"`, `vite.config.ts`, `docs/API.md`, and `AGENTS.md`.
3. **Commit 3 — Fix Draw-Only-On-Change (`RenderLoop` / `ViewerLayer` / `Renderer`) Stale-Frame & DPI Bugs**
   - `ViewerLayer.ts`: Call `markDirty()` on brush/lasso commit ring/arc clearing, short-lasso preview clearing, `handleCanvasClick` `hadHoverEdges` clearing, and `handleCanvasHover` null-decode / error `pendingDecode` hover-ring reset.
   - `Renderer.ts` & `RenderLoop.ts`: Detect `nextDpr !== this.dpr`, call `syncCanvasDimensions` + `configureContext()`, and sync `lastViewKey`.
   - Rebuild `widget.js` (`npm run build:widget`) and verify new unit + Playwright regression tests.
4. **Commit 4 — Complete Closed `cosmos.gl`-Style Engine Split & Honest `apps/gaia/`**
   - Delete `apps/gaia/gaiaShaders.ts`, `Mode 3`, `Mode 4`, Hammer/ICRS WGSL, `esa_*` ramps, `shaderExtension`, `slotMagBins`, `magnitudeField`, `isTokens = rawSize > 30.0`, and all `isOptical` axis/`flipY`/transition/scale-demotion hijacks.
   - Implement signed domain spans across all modes, `'turbo'` + `CustomColorStops` (`336 B` uniform `paletteBuffer` bound in `ComputeBGL` & `ResolveBGL`), opt-in `SizeChannelEncoding.zoomReveal`, and `preset.defaultEncoding` precedence over `metadata.view`.
   - Prune `apps/gaia/` and `marimo_gaia_1_35b.py` to real measured columns only (`Sky in Colour (G, BP-RP)`, `Effective Temperature (GSP-Phot Teff)`, `Radial Velocities (Mean km/s)`, `Apparent Color–Magnitude Diagram (BP-RP vs G)`, `Custom Chart Mode`, plus closed read-only `Awaiting Gaia DR4 Columns` info folder), update unit/E2E/`.d.ts` suites & snapshots, and enforce the zero-leakage `git grep` gate on `src/`.
