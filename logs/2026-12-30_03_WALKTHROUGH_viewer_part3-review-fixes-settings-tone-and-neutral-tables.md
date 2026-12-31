---
log_id: 2026-12-30_03
date: 2026-12-30
type: WALKTHROUGH
status: executed
scope: [viewer]
source_artifact: 2026-12-30_07_AUDIT_deepgraph_part3-default-look-review.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough — Part 3 Review Fixes (`2026-12-30_07_AUDIT`): Section 3 Encoding Settings, `opticalTone` Round-Trip Preservation, High-Contrast Neutral Single-Colour Tables & Zero-Config Quick Start (`feat/arrowtiles-v02`)

## 1. Executive Summary

Addressed all three pre-Part-4 fixes and example updates from `2026-12-30_07_AUDIT_deepgraph_part3-default-look-review.md` on `feat/arrowtiles-v02` (on top of `b3c379f`), keeping `../duckdb-arrowtiles` 100% read-only and maintaining `0` pixel diffs across all Gaia and LMSys reference baselines:

1. **Fix 1 — Every `docs/API.md` Section 3 Setting Either Works in the Default Look or Switches to the Classic Cartesian Look (`src/lib/ViewState.ts`, `docs/API.md`):**
   - `size: null` explicitly **keeps** the density-accurate default look (`pipeline: 'optical'`, `opticalTone: { fluxModel: {} }`, `getDensityInfo().kind === 'exact'`).
   - Settings supported directly by the density-accurate default look (`x`, `y`, `color` `{ field, scale, domain, invert }` / `null`, `size: null`, `pointSize`, `backgroundColor`, `lightBackground`, `flipY`, `exposure`, and explicit `pipeline: 'optical'` / `opticalTone`) stay in the density-accurate view and visibly update the picture.
   - Classic Cartesian / multiscale settings (`pipeline: 'cartesian'`, `aggregation`, non-null `size` / `sizeField`, `pointShape: 'disc'`, `maxDiscPixels`, numeric `pointOpacity`, `smoothingKernel`, and `zoomBalance`) keep or switch to `'cartesian'` (selecting `'mean_field'` for `smoothingKernel` and `'points'` for `pointShape: 'disc'`, `maxDiscPixels`, numeric `pointOpacity`, non-null `size`, and `zoomBalance` when `aggregation` is omitted so each setting visibly takes effect on both numeric and categorical archives).
   - Follow-up (`2026-12-30_08_AUDIT` #2): `hasUserModeOverride` in `ViewState.initFromSession` counts only `encodingOverride?.opticalTone === null` (not non-null `opticalTone`), so passing custom `opticalTone` at `Deepgraph.create(...)` opens directly in the density-accurate look with that tone while `opticalTone: null` opts out cleanly.
2. **Fix 2 — Preserving `opticalTone` Across `optical -> cartesian -> optical` (`src/lib/ViewState.ts`):**
   - Removed the `this.opticalTone = null` deletion when switching from `'optical'` to `'cartesian'`. Switching away to `'cartesian'` (via `{ pipeline: 'cartesian' }`, `{ aggregation: ... }`, `{ pointShape: 'disc' }`, etc.) and back via `{ pipeline: 'optical' }` restores the exact `opticalTone`, `1%–99%` numeric colour range, and `getDensityInfo().kind === 'exact'` with **`0` changed pixels** on both `.arrowtiles 0.1` and `.arrowtiles 0.2` archives (`opticalTone: null` remains available to clear custom tone settings explicitly).
3. **Fix 3 — High-Contrast Neutral Colour on `(x, y)`-Only, Single-Value Numeric & `color: null` Tables (`src/core/areaDensityPlan.ts`, `src/core/TileGpuStore.ts`, `src/core/ComputeRasterizer.ts`, `src/core/EdgeOverlay.ts`, `src/core/LabelOverlay.ts`, `src/lib/ViewState.ts`, `src/lib/RenderLoop.ts`, `src/lib/ViewerLayer.ts`, `apps/gaia/ControlsPanel.ts`):**
   - Added `isNeutralSingleColorConfig` and WGSL `eval_neutral_rgb(isLightBg)` (`extraFlags` bit `256`): renders `(x, y)`-only tables (`0` payload columns, automatically ignoring `arrowtiles build_generic`'s synthetic `view.colorField: 'x_u16'` / `sizeField: 'x_u16'` fallback), `color: null`, and constant numeric columns (`|colorMax - colorMin| < 1e-12`) in one high-contrast light neutral colour (`#d1d6db`) on dark backgrounds and one dark neutral colour (`#383d42`) on light backgrounds (`0` dark-purple `Viridis(0)` pixels), while keeping missing/null values in multi-value numeric columns (`gU == 0u` when `!useNeutralColor`, `2026-12-30_08_AUDIT` #1) at quiet mid-grey `vec3<f32>(0.42, 0.42, 0.46)` and preserving explicit constant custom `colorScale` arrays (`[0xffffff, 0xffffff]`), categorical palette swatches, and un-statted non-zero-span numeric columns (`talk.arrowtiles` `link_count`).
   - Treated `neutralSingleColor` as constant colour in `areaDensityPlan.ts` (`mode0ColorField = ''`) so `"area"` count grids remain `'exact'` without requiring a colour sum lane, and fell back from `Mode 2` (`mean_field`) to `Mode 1` in `ViewState.syncToTileStore` when `!colorField` or `numericStats[colorField]` is absent.
4. **Zero-Config First `README.md` Example & `examples/embed.html` (`README.md`, `examples/embed.html`):**
   - Updated the first `README.md` Quick Start snippet to zero-config `Deepgraph.create(container, { url, fallbackImage })` (removing the pre-`create()` `if (!Deepgraph.isSupported()) throw` guard so `fallbackImage` renders when WebGPU is unavailable, and removing `size` + `aggregation: 'points'` so copy-pasted embeds get the new default density-accurate look).
   - Removed `aggregation: 'points'` from `examples/embed.html` and added `?file=` query support for live `v0.2` verification.

---

## 2. Saved PNG Visual Proofs & Bundle / Test Verification Matrix

- **Saved Live WebGPU PNG Proofs (written directly via `fs.writeFileSync`, zero base64 in logs):**
  - `C:/Users/erlen/.gemini/antigravity/brain/08f564f2-95c1-4b5f-b446-5fb13d4d48ab/part3_fix3_300towns_xy_only_dark.png` (`300` small towns, `(x, y)`-only archive on dark `#111111` -> light neutral `#d1d6db`, `0` purple pixels)
  - `C:/Users/erlen/.gemini/antigravity/brain/08f564f2-95c1-4b5f-b446-5fb13d4d48ab/part3_fix3_300towns_xy_only_white.png` (`300` small towns, `(x, y)`-only archive on white `#ffffff` -> dark neutral `#383d42`, `0` purple pixels)
  - `C:/Users/erlen/.gemini/antigravity/brain/08f564f2-95c1-4b5f-b446-5fb13d4d48ab/part3_fix3_300towns_const_num_dark.png` (`300` small towns, constant numeric column `250.0` on dark `#111111` -> light neutral `#d1d6db`, `0` purple pixels)
  - `C:/Users/erlen/.gemini/antigravity/brain/08f564f2-95c1-4b5f-b446-5fb13d4d48ab/part3_fix3_300towns_color_null_white.png` (`300` small towns, `color: null` on white `#ffffff` -> dark neutral `#383d42`, `0` purple pixels)
- **Bundle Sizes (`npm run build:lib` & `npm run build:widget`):**
  - `dist/index.js`: **`361.2 KiB` raw (`369,867 B`) / `106.84 KiB` gzip (`109,406 B`)** (`<= 448 KiB` raw / `<= 110 KiB` gz budget; `0 B` main-thread Arrow parser).
  - `dist/standalone.js`: `920.7 KiB` raw (`290.15 kB` gz).
  - `python/pydeepgraph/_static/widget.js`: `945.3 KiB` raw (`0` external imports) + rebuilt `pydeepgraph-0.2.0` wheel & sdist.
- **Automated Test Matrix (Intel `xe-lpg` iGPU, `0 MiB` Deepgraph VRAM on NVIDIA RTX 5090):**
  - `npm run typecheck`: **PASSED** (`0` errors).
  - `npm run verify:types`: **PASSED** (`bundler` + `nodenext` external `tsc --noEmit` + downstream `vite build`).
  - `npm run build:demo`: **PASSED**.
  - `npm run test:unit`: **PASSED (`83 / 83` tests across `12` suites)**.
  - `pytest python/tests -W error`: **PASSED (`18 / 18` tests, `0` warnings)**.
  - `marimo check python/examples/*.py`: **PASSED (`3 / 3` notebooks)**.
  - `npm run test:e2e`: **PASSED (`41 / 41` Playwright WebGPU E2E tests, `0` pixel diffs across `.arrowtiles 0.1` & all Gaia/LMSys reference baselines, `21.44 ms < 40 ms` on Commit 4 disc budget, `liveDevices: 0, liveBytes: 0`)**.
  - `npm run test:e2e:heavy`: **PASSED (`3 / 3` heavy `1.35B` `gaia_full.arrowtiles` VRAM/LRU tests, `0` changed pixels, `liveDevices: 0, liveBuffers: 0, liveBytes: 0`)**.
