---
log_id: 2026-12-26_01
date: 2026-12-26
type: WALKTHROUGH
status: executed
scope: [all]
source_artifact: null
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough — Local `main` Merge + Pre-`0.2.0` Smooth Mid-Flight View Transitions & `keepColumns` / `512 MiB` GPU Byte Budget (`deepgraph@0.2.0` + `pydeepgraph==0.2.0`)

## 1. Executive Summary

Completed Step 1 (fast-forwarding local `main` to `engine-app-split` at `a390bdb`) and Step 2 (the two zero-format-change pre-`0.2.0` view-switching commits + `README.md:7` `~97 kB` badge alignment and fresh `0.2.0` npm/PyPI build artifacts), pausing cleanly at the `AGENTS.md` §5 Release Gate prior to `git push`, `npm publish`, or PyPI upload:

1. **Local Fast-Forward Merge (`engine-app-split` -> `main` at `a390bdb`):** Banked all 30 verified Priority 1, Priority 2, Priority 2.1, and Priority 2.1.1 commits onto local `main` without touching the sibling `duckdb-arrowtiles` repository.
2. **Commit 1 (`05d4837` — `2026-12-25_11_PLAN`: Smooth Mid-Flight View Changes):** Eliminated mid-animation dot, `EdgeOverlay` ribbon, `LabelOverlay` pill, and `HighlightOverlay` ring jumps in `TileGpuStore`, `ViewerLayer`, and `RenderLoop` (`<= 8` storage buffers/stage preserved). Returning to the origin view reverses `(previousConfig, currentConfig)` in place with `1 - p` symmetric smoothstep continuity (`0.000000` instant jump, normal `2,000 ms` pace); switching to a third view queues `queuedAxes`, settles to the nearer endpoint in `<= 250 ms`, promotes `queuedAxes` *before* `getVisibleTiles` / `updateVisibleTiles` on the handover frame, aligns interactive 2D `brush`/`lasso` clauses, spatial `row_id` queries, `pickAt` `dataX/dataY`, and `canApplyFilterOnGpu` against drawn/queued axes during the settle window, collapses `0`-progress same-tick double switches without requesting unused intermediate columns, and launches the `2,000 ms` transition (`0` jumps across `871` random stepped-clock switches, `1.38%` max 4 ms step, `24 / 24` mid-flight `pickAt` parity, `0` filtered-dot flashes across handover, and clean `resetTransition()` on `load()`).
3. **Commit 2 (`HEAD` — `2026-12-25_05_PLAN`: `keepColumns` + `512 MiB` GPU Tile Byte Budget + `~97 kB` Badge):** Added schema-validated `keepColumns` (`DeepgraphPreset`, `DeepgraphOptions`, `LoadDatasetOptions`, and `pydeepgraph` `keep_columns`, including explicit empty-list `keepColumns: []` reload override) applied prior to the initial tile fetch plus `maxTileCacheBytes` (`512 MiB` default alongside `maxTileCache = 250`, whichever hits first, enforced both in `getVisibleTiles` and post-upload in `RenderLoop` while strictly protecting on-screen and `Z = 0..2` foundation tiles), bounded recycled worker CPU column pools to `16 MiB` (`36.39 MiB` total pooled CPU RAM across 396 deep-zoom Gaia tiles with all 7 columns kept), configured `keepColumns` across `GAIA_DEMO_PRESET` and the 3 Marimo showcases (`Gaia 1.35B`, `LMSys 2.84M`, `arXiv 16.7k`), and updated `README.md:7`'s `~88 kB` -> `~97 kB` gzip badge.

---

## 2. Two-Commit Chain on `main` (on top of `a390bdb`)

| Seq | Commit | Plan Brief | Summary | Key Files |
| :---: | :---: | :---: | :--- | :--- |
| 1 | `05d4837` | `2026-12-25_11` | Smooth mid-flight axis reversal (`1 - p`) and `<= 250 ms` third-view settle (`queuedAxes`), pre-cull handover promotion, pre-handover column prefetch, drawn-axis `getDrawnAxesState()` alignment across projection/culling/picking/brush/lasso/spatial-query & `canApplyFilterOnGpu`, `0`-progress synchronous collapse, `syncFilterExtraColumns` slot guard on handover, and `resetTransition()` on `load()`. | `src/core/TileGpuStore.ts`, `src/lib/ViewerLayer.ts`, `src/lib/RenderLoop.ts`, `tests/unit/renderLoop.test.ts`, `tests/unit/viewState.test.ts`, `tests/view-transitions.spec.ts`, `package.json` |
| 2 | `HEAD` | `2026-12-25_05` | Schema-filtered `keepColumns` + `512 MiB` live GPU tile byte budget (`maxTileCacheBytes`), post-upload `enforceCacheLimits()`, `16 MiB`-capped CPU column pool, `GAIA_DEMO_PRESET` + `pydeepgraph`/Marimo `keep_columns` (incl. `keepColumns: []` reload override), off-screen Playwright window placement, `README.md:7` `~97 kB` badge, `docs/API.md`, and real `gaia_full` 8-landmark & `100 MiB` verification. | `src/lib/types.ts`, `src/PMTilesClient.ts`, `src/lib/DatasetSession.ts`, `src/core/TileGpuStore.ts`, `src/lib/ViewerLayer.ts`, `src/lib/RenderLoop.ts`, `src/widget/widget_entry.ts`, `apps/gaia/gaiaPreset.ts`, `python/pydeepgraph/widget.py`, `python/examples/marimo_*.py`, `playwright.config.ts`, `tests/unit/viewState.test.ts`, `tests/view-transitions.spec.ts`, `tests/gpu-vram-lifecycle.spec.ts`, `python/tests/test_pydeepgraph.py`, `README.md`, `docs/API.md`, `logs/` |

---

## 3. Measured Acceptance Record (`2026-12-25_11_PLAN` & `2026-12-25_05_PLAN`)

### A. Smooth Mid-Flight View Transitions (`2026-12-25_11_PLAN`)

- **Stepped-Clock Random Multi-View Stress (`200` sequences / `871` view switches, `4 ms` ticks on `lmsys_sample.arrowtiles`):**
  - Jumps (`> 5%` map width in one `4 ms` step): **`0`**
  - Largest single `4 ms` step: **`1.38%`** of map width
  - Wrong final view: **`0`**
  - Longest time from final click to rest: **`2,232 ms`** (`<= 2,300 ms`)
- **Instant-of-Change Picture Continuity (`25%` / `500 ms`, `45%` / `900 ms`, `65%` / `1,300 ms`):**
  - LMSys (`800×520`, `'disc'` dots + `LabelOverlay` pills + `EdgeOverlay` lines + `HighlightOverlay` selected ring): **`<= 13` rounding pixels** (`0.0031%`) across all 6 reversal & third-view checks; **`0` diff pixels** at rest after interrupted third-view arrival.
  - Real `31.81 GiB` `gaia_full.arrowtiles` (`960×540` optical sky <-> CMD @ `900 ms`): **`97` sub-step rounding pixels (`0.0187%`) with `0` pixels differing by `> 8 / 255`** on both `back` and `third`.
- **Mid-Flight Picking & Active Axis-Column Filter Continuity:**
  - `pickAt` across `24` screen coordinates immediately before vs. after mid-flight reversal & third-view switch: **`24 / 24` exact same `rowId`** (`back` & `third`).
  - Active `num_of_tokens: [0, 15]` filter across `1,200 ms` mid-flight switch to `third` (`dt = 0..2,260 ms`, handover @ `250 ms`): lit pixels across `[240, 252, 260] ms` = **`72 -> 48 -> 48`** (`0` hidden-dot flashes; `filterExtraField2 === 'num_of_tokens'`).
  - Colour change while third view waits preserves `queuedAxes` (`true -> arrives at model/y_u16`); `plot.load(...)` while third view waits clears `queuedAxes === null` and `isTransitioning === false`.

### B. `keepColumns` & `512 MiB` GPU Byte Budget on `31.81 GiB` `public/gaia_full.arrowtiles` (`2026-12-25_05_PLAN`)

- **Initial Whole-Sky Open:** **`21` active tiles, `21` tile downloads** (downloaded once, not twice; `50.38 MiB` live tile VRAM).
- **View & Filter Switching (`Sky in Colour` -> `Effective Temperature` -> `Radial Velocities` -> `Apparent CMD` -> `parallax` -> `pmra` -> `pmdec` -> `Sky` + add/remove `parallax: [2, 20]` filter):**
  - Extra tile downloads: **`0`** (`0` HTTP Range requests)
  - Minimum loaded tile count throughout all switches: **`21`** (never drops)
- **Unknown Column Guard (`nonexistent_column_xyz`):** Filtered against `schemaFields` before first tile request (`0` worker requests, `0` `NaN` `GPUBuffer`s allocated); `tests/brush-mosaic.spec.ts` (`lmsys_sample` with no `keepColumns`) passes untouched.
- **8-Landmark Tour (`512 MiB` default budget):**
  - `Galactic Centre (16×)`: `81` tiles (`69` visible, `0` missing), `233.07 MiB`
  - `LMC (32×)`: `132` tiles (`54` visible, `0` missing), `374.12 MiB`
  - `SMC (32×)`: `185` tiles (`56` visible, `0` missing), `444.08 MiB`
  - `Andromeda (32×)`: `230` tiles (`48` visible, `0` missing), **`490.71 MiB`** (`<= 512.00 MiB`, byte cap evicting oldest off-screen `Z3+` before `250` count cap)
  - `Triangulum (32×)`: `250` tiles (`48` visible, `0` missing), `441.23 MiB`
  - `Omega Centauri (32×)`: `250` tiles (`51` visible, `0` missing), `436.00 MiB`
  - `Cygnus l=80, b=1 (32×)`: `250` tiles (`64` visible, `0` missing), `451.76 MiB`
  - `Pleiades (32×)`: `250` tiles (`54` visible, `0` missing), `433.98 MiB`
- **Exact Resting Picture Parity (`keepColumns` vs. `keepColumns: []`):** **`0` differing pixels** across all `4 / 4` whole-sky Gaia views AND all `8 / 8` deep-sky landmarks (`12 / 12` exact bit-identical renders).
- **Small `100 MiB` GPU Byte Cap Tour:** Sparse fields (`Andromeda` `99.79 MiB`, `Triangulum` `99.71 MiB`, `Pleiades` `97.62 MiB`) stay `< 100.00 MiB`; dense fields where on-screen + `Z0..Z2` tiles alone exceed `100 MiB` evict `100%` of off-screen `Z3+` tiles (`evictableOffscreenZ3Plus === 0`), drop **`0` on-screen tiles**, and perform **`0` stationary downloads** over `500 ms`.

---

## 4. Full Verification Matrix (`deepgraph@0.2.0` + `pydeepgraph==0.2.0`)

- **TypeScript & Consumer `.d.ts`:** `npm run typecheck` + `npm run verify:types` (`bundler` + `nodenext` + downstream `vite build`) + `npm run build:demo` — **PASS**.
- **Bundle & Package Sizes (`408 KiB` raw / `98 KiB` gzip ceiling):**
  - `dist/index.js`: `410,070 B` (`400.46 KiB` < `408 KiB` raw ceiling) / **`98,220 B` (`95.92 KiB` gzip-9 / `~97 kB`)** (`< 98 KiB` / `100,352 B` gzip ceiling; `0 B` Arrow/Mosaic/DuckDB/`DGE1` weight).
  - `dist/standalone.js`: `849,751 B` (`829.83 KiB`) raw / `247,082 B` (`241.29 KiB`) gzip-9.
  - `dist/mosaic.js`: `16,309 B` (`15.93 KiB`) raw / `4,827 B` (`4.71 KiB`) gzip-9.
  - `python/pydeepgraph/_static/widget.js`: `874,939 B` (`854.43 KiB`, `0` external imports) / `254,277 B` (`248.32 KiB`) gzip-9.
  - `python/dist/`: `pydeepgraph-0.2.0-py3-none-any.whl` (`306,900 B`) + `pydeepgraph-0.2.0.tar.gz` (`324,590 B`), exact `widget.js` SHA-256 parity verified.
- **Node.js Unit Suites (`npm run test:unit`):** **44 / 44 PASS** across 7 suites.
- **Python & Marimo (`pytest python/tests -v -W error` + `marimo check`):** **18 / 18 PASS** (`0` warnings) + **3 / 3** `marimo_*.py` notebooks clean.
- **Playwright WebGPU Suites (Intel `xe-lpg`, `--force_low_power_gpu`, `0 MiB` on NVIDIA RTX 5090):**
  - `npm run test:e2e`: **26 / 26 PASS** across all 10 fast specs (including mid-settle 2D brush/spatial-query/Mosaic `canApplyFilterOnGpu` & rapid `load()` swap tests).
  - `npm run test:e2e:heavy`: **3 / 3 PASS** across Gates 1–6 on `31.81 GiB` `public/gaia_full.arrowtiles` + `lmsys_d7_proportional_25k.arrowtiles` (`liveDevices === 0, liveBuffers === 0, liveTextures === 0, liveBytes === 0`).
  - Discrete GPU coexistence (`nvidia-smi`): **`0 MiB`** on NVIDIA GeForce RTX 5090 Laptop GPU throughout.
