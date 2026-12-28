---
log_id: 2026-12-27_03
date: 2026-12-27
type: WALKTHROUGH
status: executed
scope: [viewer, shaders]
source_artifact: arrowtiles_v02_loader_and_area_grids_plan.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough: Step 2A (`Mode 2` Mean-Field `"area"` Grids) & Step 2B (`Mode 0` 9-Target Visual Sign-Off Stills)

Branch: `feat/arrowtiles-v02` (`946ffc9`..`HEAD`, following approved Step 1 commit `63fc79b`).
**Stop Gate Status:** `Mode 0` (`Sky in Colour` optical pipeline) in `src/` remains **100% untouched** (`0` pixel diffs across all `v0.1` Gaia & LMSys reference images), paused at the mandatory owner visual sign-off gate on the 9-target true-light comparison stills and Median/P99 error table below.

---

## 1. Summary of Changes (`Step 2A` Production Code)

1. **Plan Expansion Prior to Code (`946ffc9`):**
   - Expanded Step 2 in [`logs/2026-12-27_01_PLAN_viewer_arrowtiles-v02-loader-and-area-grids.md`](2026-12-27_01_PLAN_viewer_arrowtiles-v02-loader-and-area-grids.md) into an explicit commit, file, WGSL shader, buffer-layout, and Step 2B 9-target visual sign-off specification covering all 6 mandatory invariants before writing any Step 2 implementation code.
2. **Off-Main-Thread `SPEC.md §7.5` `"area"` Codec, Mixed-Quadrant Selector & Worker-0 Subtraction (`e633d94`):**
   - [`src/workerCodec.ts`](../src/workerCodec.ts) (`0 B` in `dist/index.js`):
     - `listMode2AreaMatches` & `matchMode2AreaGrid`: 100% data-agnostic declarative matching (`!grid.split && sum.column === activeColorField && !sum.weight`; `0` hardcoded domain or Gaia column names in `src/`).
     - `extractTileColumnsFromTables`: Retains compact raw `u16`-packed `xy_u16` (`4 B/row`) and pre-`colOrigins` `Float32` / `Float64` arrays strictly for `Mode 2`-summarized columns while `TileGpuStore` continues releasing main-thread `tile.columns` immediately after GPU upload (`0 MB` main-thread CPU duplicate).
     - `parseAreaGridAndSumTables`: Unpacks `"area"` grid (`delta-shuffle`) and sum (`shuffle`) pieces with Zstd checksum enforcement, honoring nullable sum-lane `sumTable.n ?? gridTable.n`.
     - `projectRowToAreaCell64`: Exact 64-bit (`Float64` / `BigInt`) `SPEC.md §7.5.3` cell projection (`min(2^e - 1, floor((u * 2^e) / 65535))` with `65535` denominator for `e = a + q - z >= 0`, and `floor(tx / 2^(-e))` for `e < 0`).
     - `selectDisjointAreaRegions`: 3-state (`nothing_hidden` | `covered` | `fallback`) recursive quadtree selector stepping into a child quadrant's deeper `"area"` grid **only** when that child has an `"area"` piece in the PMTiles directory, keeping parent quadrants active while deeper `"area"` pieces are in flight or experience transport/decode faults (`failedAreaKeys` separated from PMTiles directory `absentAreaKeys`, `0` zoom or HTTP-500 holes, `0` retry storms) and masking parent tiles to disjoint fallback sub-quadrants once partial children arrive (`0` double-counting).
     - `computeAreaResidualCells`: Subtracts **all currently rendered (`slot.visible`) overlapping tiles** (both coarser ancestors `z < a`, `e > 5`, and finer descendants `z >= a`) without `0.3 s` `fadeAlpha` scaling, excludes `NaN`/null rows from both `n` and `sum`, clamps residual sums to `0` whenever `n_rem <= 0` (while preserving signed negative sums when `n_rem > 0`), and shifts `(remMean64 - colOrigin) * remN` in `Float64` before `Float32` packing.
   - [`src/pmtiles.worker.ts`](../src/pmtiles.worker.ts), [`src/PMTilesClient.ts`](../src/PMTilesClient.ts), & [`src/lib/DatasetSession.ts`](../src/lib/DatasetSession.ts):
     - Dedicated Worker-0 `cachedTileAreaRows` + bounded 128-entry (`<= 8 MiB`) `cachedDecodedAreaGrids` LRU, with exact byte accounting inside `PMTilesClient.getCpuMemoryStats()` (`workerAreaRetainedBytes` -> `totalRetainedCpuBytes` -> `cpuPoolMB`), dedicated `drop_row_index` separation so multi-worker `row_id` indexing never drops Worker-0's `cachedTileAreaRows`, `areaActivePairKey` + `areaLatestSpec` column-switch generation invalidation (aborting obsolete `"area"` fetches and preventing stale `tier1` closure re-queues), and immediate eviction on `drop_tile`, `drop_tile_column`, dataset reload, and `destroy()`.
3. **3-Storage-Buffer WebGPU `Mode 2` `"area"` Compute Pass, `2,097,152u` `wSum` Ceiling & Spatial Filter Masking (`ccc802c`):**
   - [`src/core/ComputeRasterizer.ts`](../src/core/ComputeRasterizer.ts), [`src/core/FilterGpuResources.ts`](../src/core/FilterGpuResources.ts), [`src/lib/RenderLoop.ts`](../src/lib/RenderLoop.ts), & [`src/lib/ViewerLayer.ts`](../src/lib/ViewerLayer.ts):
     - Separate `area_main` `@workgroup_size(16, 16, 1)` compute pipeline binding **2 uniform buffers + 3 storage buffers** (`areaDispatch`, `areaCells`, `accumBuf` — well within WebGPU's baseline `<= 8` storage buffers/stage limit).
     - Raised `MODE2_MAX_WSUM` from `65,536u` to `2,097,152u` (`2,097,152 * 1,023 = 2,145,386,496 < 2^31`) with exact power-of-two `MODE2_W_UNIT = 16u` (`0.0625` inverse in `fs_main` / `fs_fg_overlay`, giving `0` ULP / `0` pixel diff on loaded-only `v0.1` `Mode 2` frames while preserving `1/16`th sub-unit density weights `(n_rem / max(1.0, cellAreaPx)) * W_kernel` across `W_kernel ∈ {3, 7, 11, 15}` without truncating sparse cells to `0` or saturating dense Galactic Bulge cells).
     - Intra-tile and intra-subquadrant `[qx0 * C + 0.5, qx1 * C - 0.5] × [qy0 * C + 0.5, qy1 * C - 0.5]` clamped bilinear interpolation over `(remCount, remShiftedSum)` (`val = bilerpShiftedSum / bilerpCount`, never crossing tile or refined-quadrant borders and never pulling cells adjacent to `n_rem == 0` cells toward `0`), with watertight `Float64` `edgePx(s) = clamp(ceil(s - 0.5), 0, limit)` region bounds.
     - Evaluates active 2D spatial `rect` and 64-vertex `lasso` predicates identically to loaded `Mode 2` points (including swapped `x_u16`/`y_u16` axes + `flipY`), and synchronously auto-disables + `.destroy()`s `"area"` GPU buffers on unsummarized columns (`radial_velocity`), non-spatial chart axes (`HR Diagram`), mid-flight `2s` axis transitions (`isTransitioning`), attribute `ranges`/`categories` filters, and `row_id`/ego slot bitmasks.
     - Deduplicated `eval_mode1_lit_and_cov` across `fs_main` / `fs_dim_bg` / `fs_fg_overlay` and added pre-transform `/* wgsl */` comment & horizontal-indent compaction in [`vite.lib.config.ts`](../vite.lib.config.ts), bringing externalized `dist/index.js` down to **`351.7 KiB` raw (`360,104 B <= 408 KiB`) / `95.48 KiB` (`97,772 B`) gzipped (`<= 98 KiB` = `100,352 B`, `2,580 B` headroom)**.

---

## 2. Step 2B Read-Only `Mode 0` 9-Target Error Table (`1,348,176,623` Gaia DR3 Stars)

Computed strictly read-only from `public/gaia_full.arrowtiles` (`1,348,176,623` stars, `max_zoom = 9`) and cross-checked against `ArrowTilesReader.read_area(4, 9, 14, grid=1)` on `gaia_30m_part_of_sky.arrowtiles` (`586,091` stars, **`wrong_n = 0`**, **`max_rel_f32_diff = 0.000e+00`**).
Error definitions match `skycheck.py` (`960 × 540`, `32 × 32` 2-mag split `Float32`-rounded `flux_g` & `flux_g*bp_rp` sums, FFT Gaussian `σ = 10 px` relative light error `%` and `σ = 3 px` `bp_rp` colour error in `mag`, evaluated `20 px` inside the viewport / Hammer sky limb):

| # | Target (`zoom`) | Loaded Levels | Loaded / Total Stars (`%`) | Light Error Median (`P99`): `v0.1` Loaded-Only | Light Error Median (`P99`): `v0.2` Loaded + `area` | Colour Error Median (`P99`) [mag]: `v0.1` Loaded-Only | Colour Error Median (`P99`) [mag]: `v0.2` Loaded + `area` | Wrong Cell Counts |
| :-: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :-: |
| 1 | **Full sky (`zoom 1.61`)** | `Z = 0..2` | `1.65M / 1,348.18M` (`0.1%`) | `44.65%` (`84.27%`) | **`0.07%` (`0.98%`)** | `0.031` (`0.582`) | **`0.002` (`0.031`)** | `0` |
| 2 | **Andromeda M31 (`zoom 48`)** | `Z = 0..7` | `0.92M / 0.92M` (`100.0%`) | `0.00%` (`0.00%`) | **`0.00%` (`0.00%`)** | `0.000` (`0.000`) | **`0.000` (`0.000`)** | `0` |
| 3 | **Triangulum M33 (`zoom 150`)** | `Z = 0..9` | `0.06M / 0.06M` (`100.0%`) | `0.00%` (`0.00%`) | **`0.00%` (`0.00%`)** | `0.000` (`0.000`) | **`0.000` (`0.000`)** | `0` |
| 4 | **Large Magellanic Cloud (`zoom 36`)** | `Z = 0..7` | `4.99M / 16.60M` (`30.1%`) | `17.40%` (`79.49%`) | **`0.04%` (`1.30%`)** | `0.068` (`0.391`) | **`0.001` (`0.008`)** | `0` |
| 5 | **Small Magellanic Cloud (`zoom 80`)** | `Z = 0..8` | `2.16M / 2.76M` (`78.4%`) | `0.00%` (`51.24%`) | **`0.00%` (`1.51%`)** | `0.000` (`0.194`) | **`0.000` (`0.007`)** | `0` |
| 6 | **Omega Centauri (`zoom 114`)** | `Z = 0..8` | `0.81M / 0.81M` (`100.0%`) | `0.00%` (`0.00%`) | **`0.00%` (`0.00%`)** | `0.000` (`0.000`) | **`0.000` (`0.000`)** | `0` |
| 7 | **47 Tucanae (`zoom 80`)** | `Z = 0..8` | `1.66M / 2.21M` (`75.1%`) | `0.00%` (`51.23%`) | **`0.00%` (`1.47%`)** | `0.000` (`0.194`) | **`0.000` (`0.007`)** | `0` |
| 8 | **Baade's Window (`zoom 36`)** | `Z = 0..7` | `6.07M / 58.09M` (`10.5%`) | `80.92%` (`87.43%`) | **`1.55%` (`2.44%`)** | `0.236` (`0.570`) | **`0.005` (`0.028`)** | `0` |
| 9 | **Carina Nebula (`zoom 36`)** | `Z = 0..7` | `6.14M / 29.86M` (`20.6%`) | `50.92%` (`70.10%`) | **`0.51%` (`1.43%`)** | `0.110` (`0.304`) | **`0.002` (`0.012`)** | `0` |

### Sparse Targets Tested With 2 Fewer Pyramid Levels Loaded (`LESS = 2`)

| Target (`zoom`) | Loaded Levels | Loaded / Total Stars (`%`) | Light Error Median (`P99`): `v0.1` Loaded-Only | Light Error Median (`P99`): `v0.2` Loaded + `area` | Colour Error Median (`P99`) [mag]: `v0.1` Loaded-Only | Colour Error Median (`P99`) [mag]: `v0.2` Loaded + `area` | Wrong Cell Counts |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :-: |
| **Andromeda M31 (`zoom 48`)** | `Z = 0..5` | `0.22M / 0.96M` (`23.1%`) | `60.86%` (`74.71%`) | **`4.87%` (`11.13%`)** | `0.211` (`0.328`) | **`0.021` (`0.087`)** | `0` |
| **Triangulum M33 (`zoom 150`)** | `Z = 0..7` | `0.06M / 0.06M` (`100.0%`) | `0.00%` (`0.00%`) | **`0.00%` (`0.00%`)** | `0.000` (`0.000`) | **`0.000` (`0.000`)** | `0` |
| **Omega Centauri (`zoom 114`)** | `Z = 0..6` | `0.16M / 0.84M` (`18.8%`) | `66.83%` (`94.54%`) | **`2.13%` (`16.97%`)** | `0.121` (`0.257`) | **`0.020` (`0.083`)** | `0` |

---

## 3. Verification Matrix & GPU Coexistence Gates

- `npm run typecheck`: **PASS** (`0` errors across `tsconfig.json` + `tsconfig.unit.json`).
- `npm run build:lib`: **PASS** (`dist/index.js`: **`351.7 KiB` [`360,104 B`] raw `<= 408 KiB`**, **`95.48 KiB` [`97,772 B`] gzipped `<= 98 KiB` [`100,352 B`]**; `0 B` main-thread Arrow/Flechette/Mosaic/DuckDB weight; self-contained worker `436.83 kB`).
- `npm run build:widget`: **PASS** (`python/pydeepgraph/_static/widget.js` `926.9 KiB`, `0` external imports) + rebuilt `pydeepgraph-0.2.0` wheel & sdist SHA-256 verified.
- `npm run verify:types`: **PASS** (`bundler` + `nodenext`, `.` + `./standalone`, + real downstream Vite consumer build).
- `npm run build:demo`: **PASS** (`dist-demo/`).
- `npm run test:unit`: **PASS** (**`64 / 64` passed**, including 6 Step 2A `SPEC.md §7.5` unit tests covering declarative matching, exhaustive `65,536`-value `e = 28` `BigInt` cell projection, 3-state mixed child quadrant refinement, `failedAreaKeys` vs `absentAreaKeys` parent fallback, signed negative residual sums + `n_rem <= 0` clamping, and exact `0`-row leftover + `Z = 0..2 -> Z = 4` `e = 9 > 5` accuracy across all `149,942` stars of `gaia_sample.arrowtiles`).
- `pytest python/tests -v -W error`: **PASS** (**`18 / 18` passed**, `0` warnings).
- `marimo check python/examples/marimo_*.py`: **PASS** (all 3 notebooks clean).
- `npm run test:e2e`: **PASS** (**`32 / 32` passed** on Intel `xe-lpg` iGPU, including expanded Step 2A WebGPU specs testing `100%`-loaded `0`-pixel-diff `v0.1` vs `v0.2` parity, `e > 5` subtraction, multi-worker `getSelectedRowIds`/`setFilteredRowIds` Worker-0 subtraction preservation, mid-flight `tier1` column-switch race isolation, HTTP-500 `"area"` piece parent fallback, swapped `x: 'y_u16', y: 'x_u16'` + `flipY: true` + concave `lasso` masking, extreme deep zoom `z > archiveMaxZoom + 6`, in-flight deeper `"area"` parent hold, all 5 auto-disable disqualifiers, `0.0000%` stationary shimmer, `0` stationary worker jobs/s, `0` `Mode 0` `area.1` Range reads, all 4 Gaia lenses, `30M`-star `gaia_30m_part_of_sky.arrowtiles` `Z = 4` `Mode 2` `teff_gspphot` grids, and `liveDevices === 0, liveBuffers === 0, liveBytes === 0`).
- `npm run test:e2e:heavy`: **PASS** (**`3 / 3` passed** on Intel `xe-lpg` iGPU, including `0`-pixel parity across all 4 Gaia views and 8 deep-sky landmarks on `31.81 GiB` `public/gaia_full.arrowtiles`).
- Sibling Repo & Discrete GPU Coexistence: `git -C ..\duckdb-arrowtiles status -sb` clean (`0` edits, `0` untracked/bytecode files); `nvidia-smi` confirmed **`0 MiB` compute/browser usage on NVIDIA RTX 5090**.
