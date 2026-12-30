---
log_id: 2026-12-30_01
date: 2026-12-30
type: WALKTHROUGH
status: executed
scope: [viewer]
source_artifact: 2026-12-30_01_AUDIT_deepgraph_part1-detail-and-density-info-review.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough — Final Part 1 Pass: Runtime-Truth `plot.getDensityInfo()`, `'all_rows_loaded'` & AC-Power Interleaved GPU Timings (`feat/arrowtiles-v02`)

## 1. Executive Summary

Resolved all three items from `2026-12-30_01_AUDIT_deepgraph_part1-detail-and-density-info-review.md` (`0` pixel diffs vs `0ec17e7`) and executed the complete plugged-in AC-power (`BatteryStatus = 2`) benchmark, full `1.35B` Gaia heavy VRAM lifecycle suite, and live `marimo` E2E verification on Intel `xe-lpg` iGPU (`0 MiB` on NVIDIA RTX 5090):

1. **Runtime-Truth Gating for `"area"` Summary Counts (`'area_loading'` & `'area_failed'` in `src/lib/types.ts`, `src/core/areaDensityPlan.ts`, `src/workerCodec.ts`, `src/pmtiles.worker.ts`, `src/PMTilesClient.ts`, `src/core/ComputeRasterizer.ts`, `src/lib/ViewerLayer.ts`, `src/lib/RenderLoop.ts`, `docs/API.md`):**
   - Added `'area_loading'` (`kind: 'loaded_only'`, `'Loaded rows only: area summary counts are still loading.'`) and `'area_failed'` (`kind: 'loaded_only'`, `'Loaded rows only: area summary counts could not be loaded.'`) to `DensityReason`.
   - Hardened `selectDisjointAreaRegions` (`src/workerCodec.ts`) to track `rootUncoveredFallback` when `0/0/0` is not ready at `z === 0` while a subset of `Z >= 1` descendants are ready (preserving partial `childRegions` for rendering while reporting `fullyCovered = false` and `hasFailedUncovered = !fullyCovered && neededTiles.length === 0 && failedAreaKeys.size > 0`), forwarded onto `ResolvedMode2AreaData` alongside `hasGain` and `colorColumn` (skipping redundant colour sum downloads on constant monochrome ramps).
   - Preserved non-null `activeAreaData` metadata in `ComputeRasterizer.setAreaGridData` when `regions.length === 0` (both deep-zoom `'nothing_hidden'` and root-failure states, while releasing `0 B` GPU cell buffers) and gated `buildDensityInfo` so `'exact'` / `'estimate'` from `"area"` counts are reported **only** when `matchedArea !== null && matchedArea.fullyCovered !== false && (hasGpuAreaBuffer || (matchedArea.regions.length === 0 && !isAreaBoundsStale))` and `!hasPendingLanesState` (also syncing `areaLastBoundsSig` on `fullSig === areaLastResolvedSig` round-trips).
   - Kept `'area_failed'` sticky (`areaStickyFailedPairs`) across `15 s` background auto-retry sweeps so a permanently dead server emits `0` `'area_failed -> area_loading -> area_failed'` oscillation events, while disarming `areaStickyFailedPairs` immediately once `fullyCovered === true` and transitioning automatically to `'exact'` / `'estimate'` (and emitting `'density'`) with `0` user interaction the moment a retry succeeds.
2. **`'exact'` (`reason: 'all_rows_loaded'`) Whenever Every Dataset Row Is Loaded and Drawn (`src/core/TileGpuStore.ts`, `src/PMTilesClient.ts`, `src/lib/DatasetSession.ts`, `src/core/areaDensityPlan.ts`, `src/lib/ViewerLayer.ts`):**
   - Added `'all_rows_loaded'` (`kind: 'exact'`, `'Exact: every row of the dataset is loaded and drawn.'`) evaluated first after `'no_dataset'` via `TileGpuStore.areAllArchiveRowsDrawn(...)`.
   - Verified `readyRows >= totalRows` (`totalRows > 0`, `!hasPendingLanesState`, `!isRowIdFilterInFlight`, no active `zoomReveal` cutoff, every `inView` non-empty slot `visible === true`, bounded synchronously by `maxTileZoom: targetMaxZ` + synchronous `emitDensityIfChanged()` on `setViewOptions({ detailOffset })`, and off-screen ready slots counted only when `isViewportDepthComplete && targetMaxZ >= archiveMaxZoom` holds without depth truncation), answering `{ kind: 'exact', reason: 'all_rows_loaded' }` across `.arrowtiles 0.1`, `.arrowtiles 0.2` `--area none` (including `3,009`-row `small_plain.arrowtiles` once all 80 tiles load, while dropping out synchronously in `0 ms` on cached non-spatial chart axes or `detailOffset: 0`), filtered `v0.2` (`ranges`, `categories`, `setFilteredRowIds`), unsummarized `size`, custom non-spatial chart axes, `'points'` mode (including zoomed in `3×` on spatial axes), and `'mean_field'` mode.
3. **Deduplicated Default `sampleGain` Resolution (`src/core/TileGpuStore.ts`):**
   - Extracted pure `resolveEffectiveSampleGain(pow10, configured, isRandomPriority)` and called it at both `getEffectiveDensityTargetState()` and `evaluateLinearFluxZoomParams()`.

---

## 2. Plugged-In AC-Power 7-Round Interleaved GPU Benchmark (`960 × 600`, Intel `xe-lpg` iGPU)

Executed 7 rotating interleaved rounds (`2130c30` vs `b9434ff` vs `HEAD`) inside a single `960 × 600` (`dpr = 1`) Chromium WebGPU context on Intel `xe-lpg` iGPU plugged into AC power (`BatteryStatus = 2`, `0` pixel diffs between `0ec17e7` and `HEAD` across all 5 checked LMSys & Gaia views):

| Scene (`960 × 600`, `device.queue.onSubmittedWorkDone()`) | Loaded Rows / Area Regions | `2130c30` Best / Median Full (`ms`) | `b9434ff` Best / Median Full (`ms`) | `HEAD` Best / Median Full (`ms`) | `HEAD` Best / Median Cached (`ms`) | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **LMSys Topic map — Overview (`1×`)** (`clusters_14`) | `458,389` / `24` | `7.5` / `8.7` | `9.4` / `9.8` | **`8.7` / `9.2`** | `8.9` / `10.1` | `+0.5 ms` (`+5.7%`) vs 3-ch `2130c30`; `-0.6 ms` vs `b9434ff` |
| **LMSys Topic map — Zoomed `3.6×`** (`clusters_14`) | `1,578,957` / `23` | `12.0` / `12.7` | `14.6` / `15.1` | **`13.9` / `15.3`** | `14.3` / `15.5` | `1.58M` points splatted (`4`-ch `[R, G, B, W]`) |
| **LMSys Topic map — Zoomed `8×`** (`clusters_14`) | `1,416,356` / `8` | `10.8` / `11.9` | `12.0` / `13.7` | **`12.2` / `13.2`** | `12.0` / `13.8` | `+1.3 ms` (`+10.9%`) vs 3-ch `2130c30`; `-0.5 ms` vs `b9434ff` |
| **LMSys Topic map — Filtered** (`turn in [1, 3]`, `1×`) | `458,389` / `24` *(0 in `2130c30`)* | `7.1` / `7.4` | `7.8` / `8.3` | **`7.7` / `8.1`** | `8.3` / `8.8` | Includes active 24-region count-1 `"area"` gain |
| **LMSys Numeric colour** (`turn`, `'viridis'`, `1×`) | `458,389` / `24` | `7.7` / `8.6` | `8.4` / `8.9` | **`6.8` / `7.8`** | `7.0` / `8.2` | **`-12.4%` faster than `b9434ff`** (`3` atomics `[t*w_c, w_c, 0, w]`, ramp in resolve) |
| **LMSys Numeric colour** (`num_of_tokens`, `'viridis'`, `1×`) | `458,389` / `24` | `7.2` / `8.0` | `8.6` / `9.4` | **`7.4` / `8.0`** | `8.0` / `8.4` | **`-14.9%` faster than `b9434ff`**, matches `2130c30` `8.0 ms` median |
| **Gaia — Omega Centauri (`114×`)** (`gaia_135m_views`) | `885,803` / `3` | `15.6` / `16.2` | `15.5` / `17.4` | **`15.4` / `16.9`** | `15.4` / `17.6` | **`15.4 ms < 40 ms` speed gate** (`47 ms` on Claude's empty battery was battery throttling) |
| **Gaia — Large Magellanic Cloud (`36×`)** (`gaia_135m_views`) | `1,578,529` / `46` | `12.1` / `13.5` | `11.7` / `13.3` | **`12.4` / `13.7`** | `11.9` / `13.0` | **`12.4 ms < 55 ms` speed gate** (`0` pixel diffs vs `0ec17e7`) |

---

## 3. Full Verification Record

- **Pixel Parity vs `0ec17e7`:** `0` diff pixels (`maxDelta = 0`) across `lmsys_topics_overview`, `lmsys_topics_filtered`, `lmsys_numeric_turn`, `gaia_omega_centauri`, and `gaia_lmc`.
- **Domain-Neutral `src/` Audit:** `0` star/astronomy word matches in `src/`.
- **Deterministic Bundle Sizes (`npm run build:lib`, `npm run build:widget`, `npm run verify:types`, `npm run build:demo`):**
  - `dist/index.js`: **`344.5 KiB` raw (`352,766 B`) / `102.33 KiB` gz (`104,787 B`)** (`<= 448 KiB` raw / `110 KiB` gz; `3` clean `.d.ts` files, external consumer `bundler` + `nodenext` `tsc --noEmit` + downstream `vite build` clean).
  - `dist/standalone.js`: `897.7 KiB` raw; `python/pydeepgraph/_static/widget.js`: `922.3 KiB` (`0` external imports, identical SHA-256 across repeated builds, rebuilt `python/dist/pydeepgraph-0.2.0-py3-none-any.whl` & `.tar.gz`).
- **Unit & Python Suites:**
  - `npm run typecheck`: `0` errors.
  - `npm run test:unit`: **`80 / 80` passed** (`12` suites, all `12 / 12` `DensityReason` enum values, partial root quadrant `fullyCovered === false` & `hasFailedUncovered === true`, sticky `'area_failed'` + self-heal, `isAreaBoundsStale` `'nothing_hidden'` zoom-out guard, `maxTileZoom` `'all_rows_loaded'` synchronous cap, and `resolveEffectiveSampleGain`).
  - `pytest python/tests -W error` + `marimo check`: **`18 / 18` passed** (`0` skipped, `0` warnings), **`3 / 3` Marimo notebooks clean**.
- **Playwright WebGPU E2E Suites (Intel `xe-lpg` iGPU, AC Power):**
  - `npm run test:e2e`: **`38 / 38` passed** (including live `marimo-anywidget.spec.ts`, `250 ms` slow-link `'area_loading'` check while points are drawn, per-lane HTTP-500 rapid `setEncoding` A -> B -> A switching, HTTP-500 `'area_failed'` + `15 s` automatic self-heal with `0` user clicks across all 4 Claude modes + sticky dead-server `0`-oscillation check, and `~3,000`-row `'all_rows_loaded'` across `v0.1`, `v0.2 --area none`, `3,009`-row `small_plain.arrowtiles` + `0 ms` synchronous cached chart-axis & `detailOffset: 0` drop-out, filtered `v0.2`, unsummarized `size`, custom chart axes, and `'points'` mode + `3×` zoom).
  - `npm run test:e2e:heavy`: **`3 / 3` passed** (`gpu-vram-lifecycle.spec.ts` Gates 1–6 on full `1.35B` `gaia_full.arrowtiles`, `0` view/landmark parity diffs, `liveDevices: 0, liveBuffers: 0, liveBytes: 0`).
  - **Discrete GPU & Sibling Isolation:** **`0 MiB`** on NVIDIA RTX 5090 (`nvidia-smi`); `../duckdb-arrowtiles` 100% untouched & read-only.
