---
log_id: 2026-12-27_01
date: 2026-12-27
type: PLAN
status: approved
scope: [viewer]
source_artifact: arrowtiles_v02_loader_and_area_grids_plan.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Implementation Plan — `deepgraph` `.arrowtiles v0.2` Loader & Seamless `32 × 32` `"area"` Grids

## Goal & Scope

Add native **`.arrowtiles v0.2`** (`SPEC.md` §7) streaming and seamless hidden-row summary rendering to **`deepgraph`** on feature branch **`feat/arrowtiles-v02`** (branched from `main` @ `dfce659`) in two verified stages with a **mandatory live check-in stop gate after Step 1**, while keeping the sibling `duckdb-arrowtiles` repository 100% read-only:

1. **Step 1 (4 Commits — Lanes, 6-Mode Lossless Unpacking, Unknown-Lane Skipping, Two-Tier `Z=0..2` First `<= 8 MiB` Range Coalescer & Blink-Free Column Append):**
   - Open `v0.2` `"quadtree-2d"` archives produced by `duckdb-arrowtiles`'s real `0.2` builder, skip unknown `v0.2` lane `kind`s in place without shifting subsequent lane positions (`piece_id = g * 2^41 + tile_id`) or fetching their bytes, unpack all 6 `(w ∈ {2, 4, 8} × {shuffle, delta-shuffle})` encodings in Web Workers (`0 B` added to `dist/index.js`), skip upfront bulk multi-lane leaf-directory prefetch on `v0.2`, dispatch `Z = 0..2` coarse overview pieces in their own higher-priority batch isolated from `Z >= 3` deep-tile Range coalescing (`gap <= 16 KiB`, `span <= 8 MiB`), stream only active columns on Frame 1 while appending newly requested columns onto resident GPU slots with `0` canvas clears or `300 ms` fade blinks, and expose `plot.getCategoryCounts(field)` (`0` category tile-skipping).
   - **STOP GATE AFTER STEP 1:** Pause after Step 1 verification so Step 1 can be tested live before any Step 2 implementation begins.
2. **Step 2 (Gated — `32 × 32` `"area"` Residual Subtraction, Seamless `Mode 2` Mean-Field & Sign-Off-Gated `Mode 0` Linear Physical-Flux Resolve):**
   - **`Mode 2` Temperature Mean-Field:** Cleared to build after the Step 1 live check-in.
   - **`Mode 0` Sky View Engine Changes:** **Held until visual sign-off** against `logs/2026-12-23_08_RESEARCH_all_gaia-true-light.md` and 9 comparison stills (full sky, Andromeda, Triangulum, LMC, SMC, Omega Centauri, 47 Tucanae, Baade's Window, Carina) vs. November's reference pictures and a `100%`-stars ground truth, reporting both median and **P99 (worst 1%) error** and checking all Gaia views for regressions, subject to the four mandatory `Mode 0` physics rules recorded below.

---

## Approved Step-1 Adjustments & Spec Amendments

1. **Adjustment 1 — Real `0.2` Builder Testing (Read-Only Sibling Boundary):**
   - Test against real `.arrowtiles 0.2` archives produced by `duckdb-arrowtiles`'s `0.2` Rust/Python builder (including multi-lane `"columns"` with `w = 2, 4, 8` `shuffle` & `delta-shuffle`, `"groups"`, `"area"` split/unsplit grids, and files with unknown lane `kind`s such as `small_unknown_{first,middle,last}.arrowtiles`, `arxiv.arrowtiles`, `lmsys.arrowtiles`, and `talk.arrowtiles`), in addition to synthetic unit-test fixtures, while keeping `duckdb-arrowtiles` strictly read-only.
2. **Adjustment 2 — `plot.getCategoryCounts(field)` Only (Drop `"groups"` Category Tile-Skipping):**
   - Expose `plot.getCategoryCounts(field)` returning whole-table `stats[field].counts` plus off-main-thread decoded per-loaded-tile own-row counts from `groups[field].lane` (`piece_id = g * 2^41 + 0`), and **do not skip tiles** during category filtering so skipped tiles cannot interfere with Step 2's `"area"` quadtree walker.
3. **Adjustment 3 — No Upfront Multi-Lane Leaf Directory Prefetch on `v0.2`:**
   - Do not prefetch the entire multi-lane leaf directory up front before Frame 1 on `v0.2` archives (`~1.1 MB` on Full Gaia adds `~0.15 s` before Frame 1 on a `50 Mbit/s` link). Skip upfront bulk leaf prefetch on `v0.2` (both HTTP `FetchSource` and `CustomRangeSource`) so `Z = 0..2` loads only the directory leaves needed for its requested `(laneIndex, tileId)` pieces, while caching fetched leaf directories across zooms and view switches in `SharedPromiseCache(2048)`. Preserve existing `v0.1` behavior.
4. **Adjustment 4 — `Z = 0..2` Coarse Overview Priority Batch Isolation:**
   - Partition piece requests strictly into **Tier 0 (`z <= 2` coarse overview)** and **Tier 1 (`z >= 3` deep tiles)**. Dispatch Tier 0 first at higher priority, and **never coalesce** any `z <= 2` piece into an `<= 8 MiB` Range request with `z >= 3` deep tiles.
5. **Spec Amendment (`SPEC.md` §7.2(4) & §7.7) — Skip Unknown `v0.2` Lane `kind`s In Place:**
   - Viewers MUST skip any `v0.2` lane whose `kind` is not in `('columns', 'area', 'groups')` without rejecting the archive, inspecting `schema` or `packing`, or removing the lane from the indexed lane array (preserving `piece_id = laneIndex * 2^41 + tileId` for normal `"columns"` lanes positioned after unknown lanes). Widen TypeScript `kind` types without casts, emit a single `console.warn` per archive naming skipped lanes, and never fetch or decode pieces of an unknown lane on load, hover, click, or prefetch.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Archive[".arrowtiles v0.2 (PMTiles v3)"]
      DIR["Directory (piece_id = g * 2^41 + tile_id)"]
      COL["Column Lanes (place, row_id, cols...)"]
      GRP["Groups Lanes (g * 2^41 + 0)"]
      UNK["Unknown Future Lanes (skipped in place, 0 B fetched)"]
      AREA["Area & Sum Lanes (32x32 + 2-mag split, Step 2)"]
    end

    subgraph Client["PMTilesClient (Main Thread)"]
      T0["Tier 0 (Z = 0..2) Priority Batch (<= 8 MiB, gap <= 16 KiB)"]
      T1["Tier 1 (Z >= 3) Deep Batch (<= 8 MiB, never coalesced with Z <= 2)"]
      PCACHE["(tileKey, laneIndex) Pick Cache (Active Hover vs All-Columns Click)"]
    end

    subgraph Worker["pmtiles.worker.ts + workerCodec.ts (0 B in dist/index.js)"]
      ZSTD["@bokuweb/zstd-wasm (4B XXH64 required on v0.2)"]
      UNPACK["Fused In-Place Unpack (w=2,4,8 x shuffle / delta-shuffle)"]
    end

    subgraph GPU["Plain WebGPU (<= 8 Storage Buffers/Stage)"]
      SLOT["TileGpuStore (VRAM-only keepColumns, blink-free column append + pendingLanes hold)"]
      COMP["ComputeRasterizer (Step 1: 0 lines changed; Step 2: gated Mode 2 & Mode 0)"]
    end

    DIR --> T0 & T1
    COL --> T0 & T1 --> ZSTD --> UNPACK --> SLOT --> COMP
    GRP --> T0 --> ZSTD --> UNPACK
    PCACHE --> ZSTD
```

---

## Step 1 — Per-Column Lanes, 6-Mode Unpacking, Unknown-Lane Skipping, Two-Tier Coalescer & Blink-Free Column Append

### Commit 1.1 — `DatasetSession` `v0.2` Negotiation, Per-Lane Worker Schemas & All 6 Lossless Unpackers
- **Files:** `src/lib/DatasetSession.ts`, `src/lib/types.ts`, `src/workerCodec.ts`, `src/pmtiles.worker.ts`, `tests/unit/workerCodec.test.ts`, `tests/fixtures/real_builder_v0{1,2}.arrowtiles`
- **Changes:**
  1. **Strict `SPEC.md` §7.1–7.6 metadata validation:** Accept `version: "0.0" | "0.1" | "0.2"` (reject `>= 0.3` or major `!== 0`; reject `"lanes"` on `0.0`/`0.1`; require `"lanes"` in `required_features` and forbid top-level `arrow_schema` on `0.2`; reject unknown `required_features`; reject `"tiling": "rows"` with a clear unsupported-feature error). Validate known `metadata.lanes` (`1..2048`, unique non-empty `name`, `kind: "columns" | "area" | "groups"`, `packing?: "shuffle" | "delta-shuffle"`, base64 `arrow_schema` 8B-aligned without EOS marker), `metadata.area`, `metadata.groups`, and `stats[col].counts` (`counts?: number[]` on `ColumnStat`). Synthesize the logical dataset column catalog from `"columns"` lanes.
  2. **Per-lane worker schema & mandatory XXH64 checksum check:** Register per-lane worker descriptors, enforce `fhd & 0x04` (Zstd 4-byte XXH64 content-checksum bit) in `validateZstdFrameHeader` when `requireChecksum` is true (`version === "0.2"`), and guard `byteOffset % 8 !== 0` on subarrays before `tableFromIPC`.
  3. **All 6 `(w ∈ {2, 4, 8} × {shuffle, delta-shuffle})` fused in-place unpackers (`0 B` in `dist/index.js`):** Match the explicit `SPEC.md` §7.2.6 16-type Arrow `Type` allowlist (`Int` `16/32/64`, `Float` `16/32/64`, `Date` `32/64`, `Time` `32/64`, `Timestamp` `64`, `Duration` `64` — never `BYTES_PER_ELEMENT`, leaving `Decimal*`, `Interval*`, `FixedSizeBinary`, `Bool`, `Int8/UInt8`, `Utf8`, `Binary`, and validity bitmaps untouched), mask `w = 2` deltas with `& 0xffff`, use 32-bit wrap-around for `w = 4`, use allocation-free `2 × 32-bit` carry limb addition for `w = 8` `delta-shuffle`, and guard cached `Table` instances via `WeakSet` against double unpacking.
  4. **Fix `Trap M-1`:** Gate `extractTileRowIndexFromTables`'s sequential `0..numRows-1` fallback strictly on `isLegacyV00`, returning `null` if `row_id` is absent on `v0.1`/`v0.2`.

### Commit 1.2 — Direct `piece_id` Directory Lookup, Two-Tier (`Z=0..2` First) `<= 8 MiB` Range Coalescer, Deferred Leaf Prefetch & `(tileKey, laneIndex)` Pick Cache
- **Files:** `src/PMTilesClient.ts`, `src/lib/DatasetSession.ts`, `src/lib/ViewerLayer.ts`, `src/pmtiles.worker.ts`, `src/workerCodec.ts`, `tests/unit/pmtilesV02Client.test.ts`
- **Changes:**
  1. **Direct `pieceId = laneIndex * 2199023255552 + tileId` lookup & Adjustment 3:** Resolve `(offset, length)` via `pmtiles`'s `findTile` + `cache.getDirectory` (`SharedPromiseCache(2048)`), handle `EtagMismatch` invalidation + single retry, and skip upfront bulk multi-lane leaf-directory prefetch on `v0.2` while preserving `v0.1` leaf prefetch.
  2. **Two-tier (`Z = 0..2` vs. `Z >= 3`) per-lane Range batcher (Adjustment 4):** Partition piece requests into Tier 0 (`z <= 2`) and Tier 1 (`z >= 3`), dispatch Tier 0 first at higher priority, never coalesce `z <= 2` with `z >= 3`, deduplicate identical `(offset, length)` slices (`runLength > 1`), coalesce per-lane adjacent ranges within `gap <= 16 KiB` (`16_384`) and `span <= 8 MiB` (`8_388_608`), and ref-count per-tile `AbortSignal`s across shared Range reads.
  3. **`Trap M-4` (`(tileKey, laneIndex)` pick cache):** Key `pickCache` by `${tileKey}:${laneIndex}` and include the lane-set signature in `workerCacheKey`. On **hover**, fetch only `row_id` + active visual/filter lanes + `LabelOverlay.currentLabelField` (reusing GPU-readback `winner.xU16`/`yU16` or cached `place` lane, `0` cold unused-column fetches). On **click / `pickAt()`**, fetch all `"columns"` lanes without hover-cache poisoning.

### Commit 1.2b — Forward-Compatible Unknown `v0.2` Lane Skipping (`SPEC.md` §7.2(4) & §7.7)
- **Files:** `src/workerCodec.ts`, `src/pmtiles.worker.ts`, `src/PMTilesClient.ts`, `src/lib/DatasetSession.ts`, `tests/unit/workerCodec.test.ts`, `tests/unit/pmtilesV02Client.test.ts`, `tests/fixtures/small_{plain,unknown_first,unknown_middle,unknown_last}.arrowtiles`
- **Changes:**
  1. Require non-empty unique `name` and non-empty string `kind` on every `v0.2` lane, keep all checks on known kinds `('columns', 'area', 'groups')`, ignore `schema` and `packing` on unknown kinds, scope unreferenced summary-lane rejection strictly to `'area'` and `'groups'`, preserve unknown lanes at their original array index so subsequent `"columns"` lanes keep exact `pieceId = laneIndex * 2^41 + tileId`, widen `V02LaneKind` types without casts, emit one `console.warn` per archive naming skipped lanes, and reject/prevent any fetch or decode of an unknown lane.

### Commit 1.3 — VRAM-Only `keepColumns`, Blink-Free `GpuTileSlot` Column Append, `plot.getCategoryCounts(field)`, E2E Suite & CI Check
- **Files:** `src/core/TileGpuStore.ts`, `src/PMTilesClient.ts`, `src/lib/DatasetSession.ts`, `src/lib/ViewState.ts`, `src/lib/RenderLoop.ts`, `src/lib/ViewerLayer.ts`, `src/lib/types.ts`, `src/index.ts`, `src/pmtiles.worker.ts`, `src/workerCodec.ts`, `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `package.json`, `tests/unit/viewState.test.ts`, `tests/unit/pmtilesV02Client.test.ts`, `tests/arrowtiles-v02.spec.ts`
- **Changes:**
  1. **VRAM-only `keepColumns` on `v0.2` `"lanes"`:** Preserve `v0.1` behavior unchanged; on `v0.2` `"lanes"` exclude `keepColumns` from Frame-1 network downloads while retaining already-uploaded `keepColumns` `GPUBuffer`s in `GpuTileSlot.buffers` across view switches (up to `maxTileCacheBytes = 512 MiB`) and `.destroy()`ing unkept inactive column `GPUBuffer`s once transitions settle.
  2. **Blink-free incremental column append (`decode_append` + `pendingLanes` hold):** Keep resident `activeTiles` on screen when adding a column on `v0.2`, fetch only missing column lane(s) (`0` `place` re-downloads, `Z <= 2` Tier 0 before `Z >= 3` Tier 1), hold drawn `TileGpuStore` config (`pendingLanes`) until visible slots receive the new `GPUBuffer`s (`0` blank/garbage frames while in flight), upload without resetting `slot.spawnTime` or `slot.sXY` (`0` `300 ms` `fadeAlpha` blink), and lazily fetch/index the `row_id` lane on demand for `setFilteredRowIds` / Mosaic / brush / `'isolate'` ego focus.
  3. **`plot.getCategoryCounts(field)` (Adjustment 2 — `0` category tile-skipping):** Export `CategoryCountsSummary` and `LoadedTileCategoryCounts` from `src/lib/types.ts` and `src/index.ts`, returning whole-table `stats[field].counts` plus worker-decoded per-loaded-tile own-row counts from `groups[field].lane` (`piece_id = g * 2^41 + 0`), without skipping tiles under category filters.
  4. **CI Housekeeping & Bundle Budget:** Append `python/examples/marimo_research_network.py` to `marimo check` in `.github/workflows/ci.yml` and `.github/workflows/release.yml`, and keep `dist/index.js <= 408 KiB` raw and `<= 98 KiB` gzipped (`src/core/ComputeRasterizer.ts` untouched in Step 1).

---

## Step 2 (After Step-1 Live Check-In) — `32 × 32` `"area"` Hidden-Row Grids, `Mode 2` Mean-Field & Sign-Off-Gated `Mode 0` True-Light Resolve

> [!WARNING]
> **Mandatory Step-2 Execution Gates & Pre-Recorded Physics Constraints**
> 1. **Step 1 Live Check-In Gate:** Stop completely after Step 1 so the user can test Step 1 live before any Step 2 code is written.
> 2. **`Mode 2` Temperature Mean-Field:** Cleared to build after Step 1 check-in (`Commit 2.1` disjoint `"area"` quadtree walker + off-main-thread pre-`colOrigins` `Float64` subtraction of all currently rendered overlapping tiles + intra-tile clamped `[0.5, C - 0.5]` `Mode 2` `(valSum, wSum)` stitching).
> 3. **`Mode 0` Sky View Hold & Visual Sign-Off Gate:** Hold all `Mode 0` sky view engine changes until visual sign-off:
>    - First read `D:\exploratory\duckdb-extension\duckdb-arrowtiles\logs\2026-12-23_08_RESEARCH_all_gaia-true-light.md`.
>    - Generate 9 comparison stills — **full sky, Andromeda, Triangulum, LMC, SMC, Omega Centauri, 47 Tucanae, Baade's Window, and Carina** — comparing against November's pictures and a `100%`-stars ground-truth reference.
>    - Report **P99 (worst 1%) error** as well as median error, and check **all Gaia views** for regressions before landing `Mode 0` engine changes.
> 4. **Four Mandatory `Mode 0` Physics Invariants (When Prototyping):**
>    - **(a) `3 × atomic<u32>` (`12 B/px`) 32-bit Linear RGB Accumulation:** Do **not** accumulate linear physical Pogson flux into 16-bit `R16 | (G16 << 16)` (`0..61,440` underflows faint stars to `0` across a `400,000:1` magnitude span). Use 32-bit `u32` per RGB channel (`3 × atomic<u32>`, `12 B/px`) whenever linear-flux mode is active.
>    - **(b) Zoom-Dependent Magnitude Knee + Adaptive Screen Exposure:** Include the zoom-dependent magnitude knee and adaptive screen exposure from `2026-12-23_08_RESEARCH_all_gaia-true-light.md` so faint extended structures (Andromeda, Triangulum) remain clearly visible at deep zoom without blowing out bright cores.
>    - **(c) Zero Dropping/Hiding of Subtracted Faint Loaded Stars:** Never Russian-roulette-drop or `zoomReveal`-hide faint loaded stars whose flux has already been subtracted from the `"area"` residual grid (which would create a negative-flux dark hole).
>    - **(d) Lockstep `0.3 s` `fadeAlpha` Cross-Fade on `"area"` Subtraction:** Weight each newly loaded tile's `"area"` subtraction by `TileGpuStore`'s exact `0.3 s` `fadeAlpha` ramp in lockstep with its rendered star fade-in so newly arriving tiles never flash dark during streaming.
