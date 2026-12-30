---
log_id: 2026-12-30_02
date: 2026-12-30
type: WALKTHROUGH
status: executed
scope: [viewer]
source_artifact: 2026-12-30_04_AUDIT_deepgraph_part1-cleared-review.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough — Part 3: Zero-Config Density-Accurate Defaults, Top-Tile `1%–99%` Numeric Colour Range (All 5 Rules), `fallbackImage` & Simplified `docs/API.md` (`feat/arrowtiles-v02`)

## 1. Executive Summary

Executed **Part 3** of `2026-12-29_03_PLAN_all_trustworthy-and-good-by-default.md` on `feat/arrowtiles-v02` (on top of `c398932`), implementing all 5 rules for the default `1%` to `99%` numeric colour range from `2026-12-30_04_AUDIT_deepgraph_part1-cleared-review.md` while keeping `../duckdb-arrowtiles` 100% read-only (`0` `.arrowtiles` wire-format changes), preserving `0` pixel diffs across `.arrowtiles 0.1` and all 9 Gaia `v0.2` views + `1.35B` `gaia_full.arrowtiles` landmarks, and maintaining `0 MiB` on NVIDIA RTX 5090:

1. **Automatic Density-Accurate Default Look on Eligible `.arrowtiles v0.2` Archives (`src/lib/ViewState.ts`):**
   - When opening an archive where `session.hasAnyAreaGrids === true` AND `rawMetadata.priority?.kind === 'random'` (`isRandomPriority === true`), with no preset overriding `renderPipeline` / `defaultEncoding.{pipeline, aggregation, size, opticalTone}` and no caller `encodingOverride` setting `pipeline`, `aggregation`, or `size` (explicitly ignoring `session.embeddedView.sizeField` written by `arrowtiles build_generic`), `ViewState.initFromSession` enables `autoDefaultDensityLook = true` and starts in `pipeline: 'optical'`, `sizeField: ''` (`size: null`, count = `1` per row), and `opticalTone: { fluxModel: {} }` (`sampleGain: 'local'`, `linearPalette: true`, GPU auto-exposure active).
   - `.arrowtiles 0.1` archives, `.arrowtiles 0.2 --area none` archives, column-ordered archives (`priority.kind === 'column'`, e.g. Gaia), preset-configured views, and explicit `pipeline` / `aggregation` / `size` overrides remain 100% unchanged.
   - `ViewState.applyEncoding` clears `this.opticalTone = null` when switching from `'optical'` back to `'cartesian'` via `encoding.aggregation` (without an explicit `encoding.opticalTone`), and preserves `plot.setEncoding(plot.getEncoding())` idempotency.
2. **Default `1%` to `99%` Numeric Colour Range From Top Tile `0/0/0` — All 5 Rules (`src/workerCodec.ts`, `src/pmtiles.worker.ts`, `src/PMTilesClient.ts`, `src/lib/DatasetSession.ts`, `src/lib/ViewState.ts`, `src/core/TileGpuStore.ts`, `src/lib/RenderLoop.ts`, `src/lib/ViewerLayer.ts`, `src/core/areaDensityPlan.ts`, `src/lib/types.ts`, `apps/gaia/ControlsPanel.ts`):**
   - **Rule 1 (`0/0/0` `Float64` `quantile_cont` `[0.01, 0.99]`, `0` Frame-1 flash & `0` duplicate downloads):** Implemented `computeColumnPercentileDomain` (`pos = p * (N - 1)` over finite values with `1D RTO` `colOrigin` restored; clean integer rounding when all finite values are integers). During `ViewerLayer.load()`, when `autoDefaultDensityLook === true` and the initial `colorField` is numeric without an explicit user `domain`, `0/0/0`'s `[p01, p99]` is computed before `load()` resolves while populating `PMTilesClient`'s `pickCache` (`retainInPickCache = true`) so `getVisibleTiles()` makes `0` duplicate HTTP Range requests. On lazy categorical-to-numeric switches (`setEncoding({ color: 'turn' })`), `decode` / `decode_append` extracts `0/0/0` quantiles in the worker and `updateResolvedColorDomain` applies `[p01, p99]` before `onPendingLanesPromoted` draws Frame 1.
   - **Rule 2 (Random-order + `autoDefaultDensityLook` + linear-flux `sampleGain !== false` only):** Active strictly when `autoDefaultDensityLook === true` and the view uses linear-flux `Mode 0` with effective `sampleGain !== false`. Treats `embeddedView.colorMin/colorMax` matching `[stats.min, stats.max]` within `1e-6` as archive min/max stats rather than a user domain override.
   - **Rule 3 (Degenerate / sparse fallback, e.g. `99.5%` zeros):** When `N < 2` or `p99 - p01 <= 1e-12 * max(1, |p01|, |p99|)`, `computeColumnPercentileDomain` returns `null` (`'stats_fallback'`) and `ViewState` falls back cleanly to `[stats.min, stats.max]` so rare `0.5%` non-zero values render clearly.
   - **Rule 4 (Cached once per column from `0/0/0`; user domain always wins; continuous numeric legend):** Cached immutably per column on `DatasetSession` (`0` domain delta across zoom, pan, and filters); `hasUserColorDomain` locks any explicit `color.domain` or `setViewOptions({ colorMin, colorMax })`. Added `colorMinClamped`, `colorMaxClamped`, and `formatColorDomainBounds: [string, string]` to `ViewStateSnapshot`, updated `apps/gaia/ControlsPanel.ts` to render a continuous CSS gradient colour bar (`"<lo> or less"` .. **`"<hi> and more"`**) for numeric columns, and guarded `userEditedColorDomain` so unrelated GUI controls never echo auto `[p01, p99]` back as a manual user override.
   - **Rule 5 (`sampleGain: false` & `Mode 2` `mean_field` integrity):** When `!hasUserColorDomain`, switching to `sampleGain: false` or `mean_field` / `'cartesian'` auto-switches `[colorMin, colorMax]` to `[stats.min, stats.max]` and restores cached `[p01, p99]` upon returning to `sampleGain: 'local'`. When a caller *explicitly* clips `domain` narrower than `[stats.min, stats.max]` in either `Mode 0` smooth (`sampleGain: false`) or `Mode 2` (`mean_field`), `areaDensityPlan.ts` reports `{ kind: 'estimate', reason: 'clipped_color_domain', message: 'Estimated colours: stored area sums include values outside the clipped colour range.' }` (see Section 3 empirical measurement).
3. **`fallbackImage` Without WebGPU (`src/lib/types.ts`, `src/lib/ViewerLayer.ts`):**
   - Added `fallbackImage?: string | { src: string; alt?: string; message?: string }` to `DeepgraphOptions`. Whenever `!ViewerLayer.isSupported()` or `rendererWrapper.init()` / `device` acquisition fails, `ViewerLayer.create` disposes `rendererWrapper` (removing any blank `<canvas>`), validates `src` against an explicit safe-scheme allowlist (blocking `javascript:`, `vbscript:`, and `data:text/html`), renders `.dg-webgpu-fallback` strictly inside `container` using `document.createElement` + `.textContent` (`0` `innerHTML`, `0` `container.style` mutations), and rejects with the WebGPU error as before.
4. **Simplified `docs/API.md` (`exposure` Primary Knob + Section 8 `Advanced`):**
   - Streamlined Quick Start and Section 3 around zero-config `Deepgraph.create(container, { url, fallbackImage })`, automatic `1%–99%` numeric colour scaling, `getDensityInfo()` / `'density'`, and `exposure` (`'auto' | number`), relocating ~20 low-level tone-mapping and multiscale shader options (`opticalTone`, `OpticalToneMapping`, `OpticalFluxModel`, `OpticalArcsinhStretch`, `zoomReveal`, `ZoomRevealConfig`, `smoothingKernel`, `zoomBalance`, `pointOpacity`, `maxDiscPixels`) into `## 8. Advanced: Custom Tone Mapping & Shader Controls`.

---

## 2. Measured Top-Tile `0/0/0` vs Exact Full-Table `1%` & `99%` Quantiles

| Archive & Column | Total Rows | Archive `[min, max]` | Exact 100%-Table `[1%, 99%]` (`quantile_cont`) | Top-Tile `0/0/0` `[p01, p99]` | Relative Error (`1%` / `99%`) | Legend Bounds (`formatColorDomainBounds`) | Upper-Half Viridis Pixel Share (`Before` -> `After`) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **`lmsys_light.arrowtiles`** — `num_of_tokens` | `2,835,490` | `[1, 8113]` | **`[1, 606]`** | **`[1, 608]`** | **`0.00%` / `0.33%`** (`<= 10%`) | `["1", "608 and more"]` | `0.00%` -> **`3.08%`** |
| **`lmsys_light.arrowtiles`** — `turn` *(lazy switch from `clusters_14`)* | `2,835,490` | `[1, 211]` | **`[1, 45]`** | **`[1, 48]`** | **`0.00%` / `6.67%`** (`<= 10%`) | `["1", "48 and more"]` | Instant lazy switch (`0` Frame-1 min/max flash) |
| **`shop_sales`** (`v0.2` random + `"area"`) — `revenue` | `180,000` | `[14.0, 17968.0]` | **`[16.66, 789.17]`** | **`[16.61, 791.04]`** | **`0.30%` / `0.24%`** (`<= 10%`) | `["16.61 or less", "791.04 and more"]` | `0.00%` -> **`4.96%`** (`1` `0/0/0` piece fetch, `0` nav delta) |
| **`shop_sales`** — `rare_rebate` (`99.5%` zeros, `0.5%` in `10..500`) | `180,000` | `[0, 500]` | `[0, 0]` *(empty)* | **Fallback `[0, 500]`** | Exact `[min, max]` fallback | `["0", "500"]` | Non-zero `0.5%` dots vivid green (`G = 138, G - B = 108`) |

---

## 3. Empirical `Mode 2` (`mean_field`) Clipped-Domain Parity Analysis (`2026-12-30_04_AUDIT` Rule 5)

Evaluated live WebGPU `32 × 32` cell-block RGB step difference (`meanStepDiff` and `p95StepDiff` in `/ 255` units) between coarse `Z = 0 + "area"` summaries and `100%`-loaded points in `Mode 2` (`pipeline: 'cartesian', aggregation: 'mean_field'`):

- **Unclipped `[stats.min, stats.max]` (`[14.0, 17968.0]` on `shop_sales` `revenue`, `49` active blocks):**
  - **`meanStepDiff = 1.57 / 255`** (`p95StepDiff = 3.51 / 255`) — exact within 12-bit quantization tolerance (`kind: 'exact', reason: 'area_counts_and_sums'`).
- **Manually clipped `domain: [p01, p99]` (`[16.61, 791.04]` on `shop_sales` `revenue`; `[1, 608]` on `lmsys_light` `num_of_tokens`):**
  - Even with unclamped `mode2EncBounds = [stat.min, stat.max]`, `shop_sales` shifts by **`meanStepDiff = 6.65 / 255`** (`p95StepDiff = 13.63 / 255`) and `lmsys_light` shifts by **`meanStepDiff = 7.88 / 255`** (`p95StepDiff = 16.51 / 255`) because a `32 × 32` `"area"` cell averages a `$18,000` / `8,113`-token outlier across every pixel covered by that cell *before* resolve-pass clamping (`clamp(E_cell[X]) > E_pixel[clamp(X)]`), whereas loaded points confine the outlier to a single pixel.
  - Accordingly, Rule 5 automatically switches `!hasUserColorDomain` views to `[stats.min, stats.max]` (`1.57 / 255` exact) in `Mode 2` (`mean_field`) and `sampleGain: false`, and `areaDensityPlan.ts` reports `{ kind: 'estimate', reason: 'clipped_color_domain' }` whenever a user manually clips `colorDomain` narrower than `colorStatBounds` in either `sampleGain: false` or `Mode 2` (`mean_field`).

---

## 4. Bundle Size & Verification Matrix

- **Visual Proof (6-Panel Live WebGPU Comparison Sheet):** `C:/Users/erlen/.gemini/antigravity/brain/08f564f2-95c1-4b5f-b446-5fb13d4d48ab/part3_defaults_before_after_webgpu.png` (`1A`/`1B` `lmsys_light` `num_of_tokens`, `2A`/`2B` `shop_sales` `revenue`, `3A` `99.5%`-zeros `rare_rebate` fallback, `3B` `fallbackImage` static preview without WebGPU).
- **Zero Domain/Astronomy Words in `src/`:** `0` matches across `src/**/*.ts`.
- **Sibling `../duckdb-arrowtiles` Read-Only Check:** `0` modified tracked files (`spec/0.2` untouched).
- **Bundle Sizes (`npm run build:lib` & `npm run build:widget`):**
  - `dist/index.js`: **`358.0 KiB` raw (`366,557 B`) / `105.93 KiB` gzip (`108,470 B`)** (`<= 448 KiB` raw / `<= 110 KiB` gz budget; `0 B` main-thread Arrow parser).
  - `dist/standalone.js`: `916.9 KiB` raw (`289.18 kB` gz).
  - `python/pydeepgraph/_static/widget.js`: `941.5 KiB` raw (`964,080 B`, `0` external imports) + freshly rebuilt `pydeepgraph-0.2.0-py3-none-any.whl` (`344,443 B`) & `pydeepgraph-0.2.0.tar.gz` (`362,006 B`).
- **Automated Test Matrix (Intel `xe-lpg` iGPU, `0 MiB` on NVIDIA RTX 5090):**
  - `npm run typecheck`: **PASSED** (`0` errors).
  - `npm run verify:types`: **PASSED** (`bundler` + `nodenext` external `tsc --noEmit` + downstream `vite build`).
  - `npm run build:demo`: **PASSED**.
  - `npm run test:unit`: **PASSED (`82 / 82` tests across `12` suites)**.
  - `pytest python/tests -W error`: **PASSED (`18 / 18` tests, `0` warnings)**.
  - `marimo check python/examples/*.py`: **PASSED (`3 / 3` notebooks)**.
  - `npm run test:e2e`: **PASSED (`40 / 40` Playwright WebGPU E2E tests in `7.9m`, `0` pixel diffs across `.arrowtiles 0.1` & all Gaia views, `liveDevices: 0, liveBytes: 0`)**.
  - `npm run test:e2e:heavy`: **PASSED (`3 / 3` heavy `1.35B` `gaia_full.arrowtiles` VRAM/LRU tests in `1.7m`, `0` changed pixels across all 4 Gaia views + 8 landmarks, `liveDevices: 0, liveBuffers: 0, liveBytes: 0`)**.
