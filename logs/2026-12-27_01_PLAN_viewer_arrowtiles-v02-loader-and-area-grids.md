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

## Step 2 (Post Step-1 Approval @ `63fc79b`) — Explicit Step 2A (`Mode 2` Mean-Field `"area"` Grids) & Step 2B (Read-Only `Mode 0` 9-Target Visual Sign-Off Stills) Plan

> [!IMPORTANT]
> **Step 1 Gate Cleared (`63fc79b` — `0` Blockers, `0` Majors):**
> - **Step 2A (`Mode 2` Mean-Field `"area"` Grids):** Cleared for production implementation on `feat/arrowtiles-v02` (`0` `Mode 0` engine changes in `src/`).
> - **Step 2B (`Mode 0` True-Light 9-Target Visual Sign-Off Stills):** Strictly read-only offline comparison stills + median & P99 (worst 1%) light/colour error metrics + live WebGPU Step 2A `Mode 2` & 4-lens regression check. **Hold all `Mode 0` production shader/engine changes until owner visual sign-off on Step 2B.**

### Mandatory Step-2 Invariants (1–6)

1. **Invariant 1 — Post-Upload `tile.columns` Retention & Off-Main-Thread Subtraction (`0 B` in `dist/index.js`):**
   - `TileGpuStore` continues releasing main-thread `tile.columns` immediately after GPU upload (`0 MB` main-thread duplicate).
   - For `v0.2` archives declaring `Mode 2`-eligible `"area"` grids, workers extract compact pre-`colOrigins` stored buffers (`xy_u16: Uint32Array`, `areaCol: Float32Array | Float64Array` preserving exact `SPEC.md §7.3` stored values and `NaN` nulls) during `decode` / `decode_append`, and `PMTilesClient` transfers them zero-copy on commit (`commitLoadedTile` / `attachDecodedAppendColumns`) to **`Worker 0`** (`cachedTileAreaRows`), avoiding aborted-request leaks and preserving full multi-worker decode concurrency.
   - Every retained byte in `Worker 0` (`cachedTileAreaRows` + bounded `cachedDecodedAreaGrids` LRU) is tracked deterministically in `PMTilesClient.getCpuMemoryStats().totalRetainedCpuBytes` (`cpuPoolMB`) and evicted immediately on `dropTile` (`drop_tile`), `dropEvictedTileColumn` (`drop_tile_column`), `clearRawPickTileCache`, and `destroy()`, while single-owner `row_id` index cleanup uses a dedicated `drop_row_index` worker message so indexing `row_id` on another worker never wipes `Worker 0`'s `cachedTileAreaRows`. Archives without `Mode 2` `"area"` grids allocate `0 B`.
2. **Invariant 2 — WebGPU `<= 8` Storage-Buffer Limit, Separate `"area"` Compute Pipeline (`<= 3` Storage Buffers) & `wSum` Ceiling `2,097,152u`:**
   - `ComputeRasterizer`'s point splat bind group stays at `8 / 8` storage buffers. `"area"` regions dispatch in a separate compute pipeline (`area_main`, `@workgroup_size(16, 16, 1)`) binding **`3` storage buffers + `2` uniform buffers**:
     - `@binding(0) var<uniform> u: SlotUniforms` (offset `0` global view/color/kernel state)
     - `@binding(1) var<storage, read> areaDispatch: array<u32>` (16 B header + 48 B per disjoint region [including packed sub-quadrant cell bounds `(minCellX, maxCellX, minCellY, maxCellY)` in words `10..11`] + 8 B per `16 × 16` active screen worktile; 3D/2D `wid.x + wid.y * 4096u` workgroup indexing so `dispatchWorkgroups` never exceeds `65,535` up to 8K displays)
     - `@binding(2) var<storage, read> areaCells: array<vec2<f32>>` (`C × C` `(remCount, remShiftedSum)` pairs per distinct active `"area"` tile, where `remShiftedSum = (remSum64 / remN - colOrigin) * remN` is shifted in `Float64` on `Worker 0` to preserve `1D RTO` narrow-span precision)
     - `@binding(3) var<storage, read_write> accumBuf: array<atomic<u32>>` (shared `2 × u32` `Mode 2` accumulation buffer)
     - `@binding(4) var<uniform> filterU: GlobalFilterUniforms` (`1 KiB` shared spatial filter uniform buffer)
   - Scale per-pixel cell weight by `(bilerpCount / max(1.0, cellAreaPx)) * W_kernel` where `W_kernel ∈ {3, 7, 11, 15}` matches `u.kernelRadius` (`< 0.5 -> 3`, `< 1.5 -> 7`, `< 2.5 -> 11`, `>= 2.5 -> 15`).
   - Perform intra-tile / intra-subquadrant `[qx0 * C + 0.5, qx1 * C - 0.5] × [qy0 * C + 0.5, qy1 * C - 0.5]` clamped bilinear interpolation strictly over `(remCount, remShiftedSum)` (dividing `bilerpShiftedSum / bilerpCount` when `bilerpCount > 0`, **never** interpolating `cellMean` with `0` across `n_rem == 0` cells and **never** interpolating across tile or refined-quadrant borders), using exact CPU `Float64` half-open pixel bounds `edgePx(norm) = Math.ceil(screenCoord64(norm) - 0.5)` so adjacent tiles and quadrants partition screen pixels with `0` 1-px gaps and `0` double-counted seam pixels.
   - Raise `splat_mean_pixel`'s `wSum` ceiling from `65,536u` to **`2,097,152u`** (`2,097,152 * 1,023 = 2,145,386,496 < 2^31 < 2^32`) with power-of-two `MODE2_W_UNIT = 16u` (`0.0625` inverse) sub-unit scaling and dispatch loaded `Mode 2` points **before** `area_main` so sparse cells are not truncated to `0` and dense Galactic Bulge cells never saturate `wSum` or lock out loaded stars.
3. **Invariant 3 — Exact `SPEC.md §7.5` Rules, Mixed Child Quadrants & Zero `fadeAlpha` in `Mode 2`:**
   - Project every rendered (`slot.visible`) overlapping tile's valid (`Number.isFinite(v)`) rows into target `"area"` level `a` (`C = 2^q`, `e = a + q - z`) in exact `Float64` safe integers (`65535 * 2^28 < 2^44 < Number.MAX_SAFE_INTEGER`, verified against exact `BigInt` across `0..65535`):
     - `e >= 0`: `gx = tx * 2^e + Math.min(2^e - 1, Math.floor((u * 2^e) / 65535))` (`cell = (gy % C) * C + (gx % C)` in tile `(Math.floor(gx / C), Math.floor(gy / C))`).
     - `e < 0` (finer loaded descendants `z > a + q`): `gx = Math.floor(tx / 2^(-e))`, `gy = Math.floor(ty / 2^(-e))`.
   - Subtract **all currently rendered (`slot.visible`) overlapping tiles** (ancestors, self, and finer descendants) at **100% weight without `0.3 s` `fadeAlpha`** (`Mode 2` point splatting does not multiply by `fadeAlpha`).
   - Honor optional sum-lane `n: UInt32` (`sumTable.n ?? gridTable.n`), exclude `NaN`/null loaded rows from both `subN` and `subSum`, and clamp `remCount = 0, remShiftedSum = 0` whenever `remN <= 0` (while keeping signed `remShiftedSum` when `remN > 0` for negative-valued columns).
   - **Mixed Child Quadrant 3-State Refinement (`'nothing_hidden' | 'covered' | 'fallback'`) & Transport Fault Separation:** Step into child quadrant `Q = (z+1, 2*tx+qx, 2*ty+qy)` only when `Q` has a ready `"area"` piece (`'covered'`), or mark `Q` `'nothing_hidden'` when all ancestors `0..z` and `Q` itself are point-complete (`slot.visible` or `knownEmptyTiles`) AND `Q` is genuinely absent from the PMTiles directory (`absentAreaKeys`, strictly `!gridBuf && !sumBuf` or `z+1 >= archiveMaxZoom`). Transport or checksum decode errors are recorded separately in `failedAreaKeys` (preventing retry storms without marking directory-absent) so failed `"area"` pieces fall back cleanly to parent `P`'s `[0..0.5]` / `[0.5..1.0]` quadrant alongside in-flight deeper pieces (`0` double-counted quadrants, `0` empty zoom or HTTP-500 holes).
4. **Invariant 4 — 100% Data-Agnostic Matching, Clean Synchronous Auto-Disable & 2D Spatial Filter Masking:**
   - Match `Mode 2` `"area"` grids declaratively in `workerCodec.ts`: `!grid.split && sum.column === activeColorField && !sum.weight` (`0` hardcoded Gaia column names in `src/`).
   - Auto-disable `"area"` dispatch synchronously (`0`-frame lag, destroying GPU `"area"` buffers) whenever:
     1. `computeMode !== 2` (`Mode 0` optical or `Mode 1` categorical / points),
     2. `colorField` has no matching unsplit unweighted `"area"` sum (e.g. Gaia `radial_velocity`),
     3. axes are not orthogonal 2D spatial (`!((x === 'x_u16' && y === 'y_u16') || (x === 'y_u16' && y === 'x_u16'))`, e.g. `HR Diagram`),
     4. a 2-second axis transition or pending lane hold is active (`isTransitioning || queuedAxes || hasPendingLanesState`), or
     5. any non-geometric filter is active (`filter.ranges` with finite bounds, `filter.categories`, `hasUserSlotBitmask`, or `hasEgoSlotBitmask`).
   - When only 2D geometric `filter.rect` and/or `filter.lasso` is active, keep `"area"` enabled and cull `"area"` pixels via `@binding(4) filterU` (`rectRelBounds` + 64-vertex `eval_lasso_contains`) identically to `Mode 2` points.
5. **Invariant 5 — Step 2B Read-Only `Mode 0` 9-Target Visual Sign-Off Stills (Hold All `Mode 0` Production Changes):**
   - Keep `Mode 0` in `src/` 100% untouched (`0` pixel diff on `v0.1` Gaia & LMSys `Mode 0` / `Mode 1`).
   - Using isolated CPU-only scratch scripts in `C:/Users/erlen/.gemini/antigravity/brain/08f564f2-95c1-4b5f-b446-5fb13d4d48ab/scratch/` (`PYTHONDONTWRITEBYTECODE=1`, `0` files modified in `duckdb-arrowtiles`, `0` large files staged/committed in `deepgraph`, `0 MiB` on RTX 5090), read `public/gaia_full.arrowtiles` (`1,348,176,623` stars across the entire sky — noting empirically that `gaia_30m_part_of_sky.arrowtiles` was built from `batch_000.parquet` and covers only a southern-sky slice rather than all 8 zoomed-in landmarks, whereas `public/gaia_full.arrowtiles` covers `Full sky` + all 8 landmarks at 100% star completeness, while cross-checking `SPEC.md §7.5` `Float32` 2-mag split `area` sums against `ArrowTilesReader.read_area(..., grid=1)` on `gaia_30m_part_of_sky.arrowtiles`).
   - Render labeled 4-column comparison sheets (**November Reference** | **Current `v0.1` Loaded-Only** | **`v0.2` Loaded + `area` Sums Prototype** | **`100%`-Stars Ground Truth**) across all **9 targets** (`Full sky`, `Andromeda`, `Triangulum`, `LMC`, `SMC`, `Omega Centauri`, `47 Tucanae`, `Baade's Window`, `Carina`) honoring all 4 pre-recorded `Mode 0` physics rules (`32-bit` linear RGB flux before tone curve, zoom-dependent magnitude knee + adaptive screen exposure from `2026-12-23_08_RESEARCH` / `rule4.py`, zero dropping/hiding of subtracted faint loaded stars, and intra-tile `[0.5, C - 0.5]` clamped bilinear `"area"` addition).
   - Report an exact 9-target table of **Median AND P99 (worst 1%) light error (%) & colour error (mag)** (`skycheck.py` methodology, plus `level - 2` rows for sparse targets where `0..level` already loads 100% of stars), capture live WebGPU Step 2A `Mode 2` Effective Temperature before/after stills (`gaia_30m_part_of_sky.arrowtiles` & `gaia_sample.arrowtiles`) + all 4 Gaia lenses (`Sky in Colour`, `Effective Temperature`, `Radial Velocities`, `HR Diagram`), save comparison PNGs to top-level brain artifacts, and stop for owner sign-off before touching `Mode 0` in `src/`.
6. **Invariant 6 — Bundle Budget, GPU Coexistence & Full Verification Matrix:**
   - Keep `dist/index.js <= 408 KiB` raw / `<= 98 KiB` gzipped (`0 B` worker codec leakage; pre-transform WGSL comment & horizontal-indent compaction in `vite.lib.config.ts` preserving comfortable gzip headroom for Step 2C).
   - Maintain `0 MiB` on NVIDIA RTX 5090 (Intel `xe-lpg` iGPU only via `powerPreference: 'low-power'`).
   - Pass `npm run typecheck`, `npm run build:lib`, `npm run build:widget`, `npm run verify:types`, `npm run build:demo`, `npm run test:unit`, `pytest python/tests -v -W error`, `marimo check` (all 3 notebooks), `npm run test:e2e`, `npm run test:e2e:heavy`, and `git diff --check main`.

---

### Step 2A Explicit Commit & File Breakdown (`feat/arrowtiles-v02`)

#### Commit 2A.1 — Expand Step 2 Implementation & Visual Sign-Off Plan
- **Files:**
  - `logs/2026-12-27_01_PLAN_viewer_arrowtiles-v02-loader-and-area-grids.md`
  - Brain artifact `arrowtiles_v02_loader_and_area_grids_plan.md`

#### Commit 2A.2 — Worker `"area"` Codec, Pre-`colOrigins` Worker-0 Retention & `SPEC.md §7.5` `Float64` Quadtree Subtraction
- **Files:**
  - `src/workerCodec.ts` (`0 B` in `dist/index.js`)
  - `src/pmtiles.worker.ts` (`0 B` in `dist/index.js`)
  - `src/PMTilesClient.ts`
  - `src/lib/DatasetSession.ts`
  - `tests/unit/workerCodec.test.ts`
- **Changes:**
  1. **`workerCodec.ts`:**
     - Add `Mode2AreaGridMatch` (`{ cells: number; gridLane: number; sumLane: number; column: string }`), `listMode2AreaColumns(areaMeta)`, and `matchMode2AreaGrid(areaMeta, colorField)` (`!grid.split && sum.column === colorField && !sum.weight`).
     - Extend `extractTileColumnsFromTables` with optional `areaColumns?: ReadonlySet<string>` and `retainAreaXY?: boolean` so `decode` / `decode_append` emit compact pre-`colOrigins` stored typed arrays (`areaXyBuffer`, `areaColBuffers`) with `NaN` for nulls/non-finites in a single pass over the unpacked Arrow `Table`.
     - Implement `parseAreaGridAndSumTables(gridPayload, sumPayload, gridLane, sumLane, cells, laneConfigs, decompressFn)` honoring `sumTable.n ?? gridTable.n` (`UInt32`) and `Float32`/`Float64` `sum`.
     - Implement `selectDisjointAreaRegions(...)` (3-state `'nothing_hidden' | 'covered_by_deeper' | 'needs_ancestor_fallback'` quadtree walker emitting disjoint `(z, tx, ty, qx0, qx1, qy0, qy1)` regions) and `computeAreaResidualCells(...)` (`SPEC.md §7.5.3` `Float64` integer cell projection for `e >= 0` & `e < 0`, `NaN` exclusion, `remN <= 0` zero-clamp, `colOrigin`-shifted `(remCount, remShiftedSum)` `Float32Array` output).
  2. **`pmtiles.worker.ts` & `PMTilesClient.ts` & `DatasetSession.ts`:**
     - Maintain `cachedTileAreaRows` and bounded `cachedDecodedAreaGrids` (`<= 128` grids) on `Worker 0`, wired to `store_area_tile_cols`, `drop_tile` (distinct from `drop_row_index`), `drop_tile_column`, `clear_row_cache`, `init_lanes`, and `init_schema`, with exact byte accounting in `PMTilesClient.getCpuMemoryStats()` (`cpuPoolMB`).
     - Add `PMTilesClient.syncMode2AreaGrids(...)` / `clearMode2AreaState()` using `fetchSingleV02Piece(..., usePickCache=false, seedPickCache=false)` (preserving Tier-0 `Z <= 2` vs Tier-1 `Z >= 3` Range batch isolation), `areaActivePairKey` + `areaLatestSpec` column-switch invalidation (aborting obsolete `"area"` fetches and preventing stale `tier1` closure re-queues), separate `areaFailedByPair` vs `areaAbsentByPair`, and single-flight `resolve_area_grids` RPCs (`0` stationary worker jobs/s once settled).
  3. **`tests/unit/workerCodec.test.ts`:**
     - Unit-test `Float64` vs exact `BigInt` cell projection across `u ∈ [0, 65535]` at `e = 28` (`a = 20, C = 256, z = 0`), `u = 0` & `u = 65535` edge clamping, `e < 0` finer-descendant subtraction, nullable `sum.n` with `NaN` rows, negative-valued columns (`remN > 0` signed sum vs `remN <= 0` zero-clamp), `1D RTO` high-offset `colOrigin` accuracy, and mixed 4-child quadrant refinement (2 children with `"area"` pieces + 1 rendered leaf without `"area"` + 1 unloaded leaf falling back to parent quadrant).

#### Commit 2A.3 — `ComputeRasterizer` `2,097,152u` `wSum` Ceiling, 3-Storage-Buffer `area_main` WGSL Pipeline, `RenderLoop` Sync & Playwright WebGPU E2E Suite
- **Files:**
  - `src/core/ComputeRasterizer.ts`
  - `src/lib/RenderLoop.ts`
  - `src/lib/ViewerLayer.ts`
  - `tests/arrowtiles-v02.spec.ts`
- **Changes:**
  1. **`ComputeRasterizer.ts`:**
     - Raise `splat_mean_pixel`'s `wSum` saturation ceiling from `65536u` to `2097152u` (clamping per-call `weight` to `<= 2097152u`).
     - Add lazily-created `areaPipeline` (`area_main`, `@workgroup_size(16, 16, 1)`, `3` storage buffers + `2` uniform buffers), `setAreaGridData(data | null)`, and `clearAreaGridData()` (destroying `areaCellsBuffer` & `areaDispatchBuffer` on disable/reload/dispose and reporting exact sizes in `getLiveGpuBytes()`).
     - In `render(...)`, when `Mode 2` `"area"` is eligible, dispatch `Mode 2` loaded point slots first, then pack exact `Float64` `edgePx` watertight `[pxStart, pxEnd) × [pyStart, pyEnd)` regions + `16 × 16` worktiles + `rtcX`/`rtcY` + `W_kernel / max(1.0, cellAreaPx)` into `areaDispatchBuffer` and dispatch `area_main` before the `Mode 2` resolve pass. Keep `Mode 0` and `Mode 1` 100% untouched.
  2. **`RenderLoop.ts` & `ViewerLayer.ts`:**
     - Evaluate synchronous `"area"` eligibility each frame (`Mode 2`, orthogonal 2D spatial axes, `!isTransitioning && !queuedAxes && !hasPendingLanesState`, `!hasUserSlotBitmask && !hasEgoSlotBitmask`, no non-geometric `ranges`/`categories` filter, matching `v02Catalog.area` sum column). Immediately clear GPU `"area"` buffers on auto-disable or `load()` / `destroy()`, and synchronize `RenderedPointTiles` (`slot.visible` slot keys) with `session.syncMode2AreaGrids(...)`, calling `markDirty()` when async worker residuals resolve.
  3. **`tests/arrowtiles-v02.spec.ts`:**
     - Add comprehensive Step 2A live Intel `xe-lpg` WebGPU E2E tests covering:
       - Seamless `Mode 2` `"area"` stitching vs loaded-only seams & convergence toward `100%`-loaded ground truth on real `gaia_sample.arrowtiles`, `gaia_30m_part_of_sky.arrowtiles`, and deterministic synthetic `v0.2` fixtures (including `e > 5` `Z = 0` subtraction from deep `Z = a` grids and nullable `teff_gspphot` `sum.n`).
       - Mixed child quadrant refinement (parent quadrant hold while child is in flight; partial leaf child without `"area"` piece).
       - 2D spatial `rect` and freehand `lasso` filter masking on `"area"` pixels matching loaded points.
       - Clean synchronous auto-disable on unsummarized columns (`radial_velocity`), non-spatial chart axes (`HR Diagram`), mid-flight `2s` axis transitions, attribute `ranges`/`categories` filters, and `setFilteredRowIds` masks.
       - `0.0000%` stationary pixel shimmer, `0` stationary worker jobs/s at rest, `cpuPoolMB` accounting + eviction on `dropTile`, and `liveDevices === 0, liveBuffers === 0, liveBytes === 0` after `plot.destroy()`.

#### Step 2B & Commit 2A.4 — Read-Only `Mode 0` 9-Target Sign-Off Stills, Live `Mode 2` / 4-Lens Visual Proofs & Institutional Walkthrough
- **Artifacts & Log Files:**
  - Isolated scratch scripts (not in Git): `C:/Users/erlen/.gemini/antigravity/brain/08f564f2-95c1-4b5f-b446-5fb13d4d48ab/scratch/`
  - Top-level user-facing visual sign-off PNGs:
    - `step2b_mode0_9targets_grid_1.png` & `step2b_mode0_9targets_grid_2.png` (all 9 targets × 4 columns)
    - `step2a_mode2_teff_before_after.png` (live WebGPU Step 2A `Mode 2` Effective Temperature loaded-only vs `v0.2` `"area"` seamless stitching)
    - `step2a_gaia_4lenses_regression_check.png` (live WebGPU 4 Gaia lenses regression check)
  - Institutional walkthrough log: `logs/2026-12-27_03_WALKTHROUGH_viewer_step2a-mode2-area-grids-and-step2b-true-light-stills.md` + `logs/README.md` index row.
- **Stop Gate Cleared (`2026-12-28`):** Owner approved proceeding after forensic audit `2026-12-28_01_AUDIT_deepgraph_v02-area-grids-and-sky-pictures.md`, subject to landing Step 2A.1 hardening first and rendering all targets live in Step 2C with the real WebGPU engine (`0` borrowed ground-truth exposure, `0` tile-arrival brightness flicker, and `detailOffset = 0` [`2 fewer levels`] checks on Andromeda, Triangulum, and Omega Centauri).

---

## Step 2A.1 (Post-Audit Hardening) & Step 2C (`Mode 0` WebGPU True-Light Linear-Flux + Lupton `arcsinh` + 2-Mag Split `"area"` Grids)

### Phase A — Commit 2A.5 (`Step 2A.1` Hardening — All 5 Audit Findings Resolved Before Step 2C)
- **Files:** `scripts/viteWgslPlugin.ts`, `vite.lib.config.ts`, `vite.standalone.config.ts`, `vite.widget.config.ts`, `src/PMTilesClient.ts`, `src/pmtiles.worker.ts`, `src/workerCodec.ts`, `src/core/TileGpuStore.ts`, `src/core/ComputeRasterizer.ts`, `src/lib/ViewState.ts`, `src/lib/RenderLoop.ts`, `src/lib/ViewerLayer.ts`, `tests/unit/pmtilesV02Client.test.ts`, `tests/arrowtiles-v02.spec.ts`, `tests/reference-images.spec.ts-snapshots/*`
- **Changes:**
  1. **Fix 1 (& §5a) — `pmtiles` `SharedPromiseCache` Rejected-Directory Eviction + 4-Try `"area"` Exponential Backoff & `deadTiles` Recovery:**
     - Evict rejected directory (`${source.getKey()}|${header.etag || ''}|${dirOff}|${dirLen}`) and header (`source.getKey()`) entries from `SharedPromiseCache.cache` and `pendingFetches` on error in `locatePieceInDir` / `execPieceTier` so exponential-backoff retries re-request leaf directories (`leafDirectoryLength > 0`) over the network instead of hitting permanently cached rejected Promises.
     - Replace `areaFailedByPair` with `areaBackoffByPair` (`MAX_TILE_FAILURE_ATTEMPTS = 4`, `500 / 1000 / 2000 ms` exponential timers in `retryTimers`, passing only exhausted `attempts >= 4` keys in `failedAreaKeys` so in-backoff pieces fall back to coarse parent `"area"` grids while staying in `neededTiles`). Clear exhausted `areaBackoffByPair` entries on column/view re-selection (`pruneInactiveColumnState`, `resetFailedColumns`, and `areaActivePairKey` re-entry), and allow `deadTiles` to recover on `resetFailedColumns` / explicit column re-selection or after a `15 s` cooldown on frustum re-entry.
  2. **Fix 2 (& §5b) — Zero Spin-Loop, Priority-Inversion Fix, Coalesced Progressive Sharpening & Continuous-Zoom Live Updates:**
     - Remove `&& this.areaFetchInflight.size === 0` from the early-return guard in `syncMode2AreaGrids` so `resolve_area_grids` only dispatches when viewport bounds, ready point tiles, or arrived/exhausted `"area"` pieces actually changed.
     - Raise `"area"` piece fetch priority above leaf point tiles (`prio >= maxCacheSize + 20`, monotonically decreasing with `z` so `Z = 3 -> 4 -> 5 -> 6 -> 7` arrive top-down first), replace the `Promise.all(tier1)` barrier with coalesced progressive wakeups (`<= 20` recounts across a `20 Mbit/s` jump to Baade's Window), publish `onAreaDataUpdated` whenever `job.pairKey === this.areaActivePairKey` during continuous wheel zoom, and prefer non-`0` idle workers for point-tile decodes when `allWorkers.length > 1`.
  3. **Fix 3 — Unclamped `Mode 2` Dynamic-Range Encoding (`~900 K -> < 15 K` LMC `teff_gspphot` & `radial_velocity`):**
     - Derive `Float64` `[mode2EncMin, mode2EncMin + mode2EncSpan]` in `ViewState.syncToTileStore` from `session.summary.stats[colorField]` `[min, max]` (clamped within `[lo - 32 * absSpan, hi + 32 * absSpan]`, falling back to `[lo - absSpan, hi + absSpan]`), packed into `SlotUniforms` words `[32]` and `[33]` (`256 B` stride preserved).
     - Upgrade `ComputeRasterizer.ts` `Mode 2` accumulation to `MODE2_MAX_TU = 4095u` (`12-bit`), `MODE2_W_UNIT = 8u` (`0.125` exact inverse), and `MODE2_MAX_WSUM = 1,048,576u` (`4,095 × 1,048,576 = 4,293,918,720 < 2^32`, preserving `18,724` stars/px Galactic Bulge capacity at `9.5 K` quantization step), and refresh the 3 `Mode 2` reference PNGs that previously baked in `[colorMin - cSpan, colorMax + cSpan]` hot-star clamping (`0` pixel diffs on all `Mode 0` and `Mode 1` `v0.1` snapshots).
  4. **Fix 4 (& §5c, §5d) — Atomic Single-Frame Point/`"area"` Handover + `16 MiB` Grid Cache Cap + Build-Time WGSL Compaction & Restored Comments:**
     - Tag `ResolvedAreaData` with `subtractedTileKeys: ReadonlySet<string>` and gate `slot.visible` atomically via `TileGpuStore.applyAreaHandoverVisibility` (`0` double-counted arrival frames, `1`-frame zoom-out hold protected from `enforceCacheLimits()` eviction, `slot.spawnTime = -1e9` [`fadeAlpha = 1.0`] on `"area"` promotion, keeping `PickingLayer` and `getActivePointsCount()` synchronized).
     - Enforce `MAX_CACHED_DECODED_AREA_GRIDS = 256` and `MAX_CACHED_DECODED_AREA_BYTES = 16 MiB` in `pmtiles.worker.ts`, share `compactWgslTemplates()` across `vite.lib.config.ts`, `vite.standalone.config.ts`, and `vite.widget.config.ts`, and restore explanatory WGSL comments in `ComputeRasterizer.ts`.

### Phase B — Step 2C Commits (`Mode 0` WebGPU True-Light Engine Split + Gaia App Preset & Menu + Real WebGPU 9-Target Verification)
1. **Commit 2C.1 — Data-Agnostic `Mode 0` Linear-Flux (`3 × atomic<u32>`), Single-Encoder GPU Screen Auto-Exposure + Lupton `arcsinh` & Worker-0 2-Mag Split `"area"` Subtraction:**
   - **Files:** `src/lib/types.ts`, `src/index.ts`, `src/lib/ViewState.ts`, `src/lib/RenderLoop.ts`, `src/lib/DatasetSession.ts`, `src/workerCodec.ts`, `src/pmtiles.worker.ts`, `src/PMTilesClient.ts`, `src/core/TileGpuStore.ts`, `src/core/ComputeRasterizer.ts`, `docs/API.md`, `tests/unit/workerCodec.test.ts`
   - **Design (`0` Gaia column names or astronomy constants in `src/`):**
     - Extend `OpticalToneMapping` with optional `fluxModel` (`pow10`, `refValue`, `brightCompression`, `brightKnee`, `psf`) and `arcsinhStretch` (`gamma`, `saturation`, `blackPoint`, `whiteRange`, `peakWeight`, `stretchK`, `maxK`, `topScale`, `highlightKnee`). When `fluxModel` / `arcsinhStretch` is absent, run the exact legacy `v0.1` `2 × u32` `Mode 0` shader (`0` pixel diffs across all `v0.1` snapshots).
     - Match `Mode 0` split `"area"` grids declaratively (`grid.split.column === sizeField`, pure-weight sum `{ !column, weight: { column: sizeField, pow10 } }`, optional color-weighted sum `{ column: colorField, weight: { column: sizeField, pow10 } }`), check Arrow validity bitmaps on nullable `range: Int16` (`Trap M-2`), honor optional `colorFluxSum.weight ?? fluxSum.sum`, subtract all rendered overlapping tiles in `Float64` (`SPEC.md §7.5.3`, clamping bins to `0` when `remN <= 0`), and emit `C × C × vec4<f32>` (`linearR, linearG, linearB, remCount`) cells.
     - Accumulate loaded points (`100%` finite rows drawn, `zoomReveal` & `rand255` skipping disabled, `fadeAlpha = 1.0` on `"area"` handover, separable pixel-integrated Gaussian PSF) and `"area"` `[minCell + 0.5, maxCell - 0.5]` clamped bilinear cells (`@binding(4)` spatial `rect`/`lasso` masking) into a `3 × atomic<u32>` (`12 B/px`) linear RGB buffer scaled by a zoom-adaptive power-of-two `fluxToU32Scale`.
     - Inside the **same `GPUCommandEncoder`** before `fs_main`, run a 3-storage-buffer GPU auto-exposure compute pass (`4×4` downsample + `sigma = 5 px` Gaussian blur + 1024-bin log2 histograms solving `[4%, 50%, 99.7%]` `(lo, k, w)` on GPU with stationary deadband hysteresis so arriving tiles exhibit `0` brightness flicker while panning/zooming adapts immediately, locking baseline `(lo, k, w)` when manual `exposure` is selected), followed by Lupton `arcsinh` + `gamma` + luminance-preserving `saturation` + soft `> 0.8` highlight knee + `sRGB` resolve.
2. **Commit 2C.2 — Gaia App `Column C` Defaults (`gamma = 2.1`, `saturation = 2.7`), Transparent Menu Controls & Real WebGPU Comparison Suite:**
   - **Files:** `apps/gaia/gaiaPreset.ts`, `apps/gaia/ControlsPanel.ts`, `tests/arrowtiles-v02.spec.ts`, `logs/2026-12-28_01_WALKTHROUGH_viewer_step2a-hardening-and-step2c-webgpu-true-light.md`, `logs/README.md`
   - **Design:**
     - Automatically enable True-Light `Column C` defaults (`gamma = 2.1`, `saturation = 2.7`, `autoExposure = true`, `brightStarCompression = true`) in `resolveDemoPreset` / `buildScienceLensPatch` when opening `v0.2` Gaia archives with split-flux `"area"` grids while preserving legacy `GAIA_OPTICAL_TONE` on `v0.1` Gaia archives (`0` `v0.1` pixel diffs), and expose `True-Light Flux`, `Auto Exposure`, `Manual Exposure`, `Contrast Gamma`, `Color Saturation`, and `Bright-Star Knee` in `ControlsPanel.ts`.
     - Render all 8 zoomed landmarks on `135M`-star `gaia_135m_views.arrowtiles` (including both `detailOffset = 2` and `detailOffset = 0` [`2 fewer levels`] on Andromeda, Triangulum, and Omega Centauri) + Full Sky `v0.2` on `p_gaia_sample.arrowtiles` **100% live in the real WebGPU engine** against `100%`-stars WebGPU ground truth and Step 2B prototype, save top-level comparison PNG sheets (`step2c_real_webgpu_landmarks_1.png`, `step2c_real_webgpu_landmarks_2.png`, `step2c_real_webgpu_less2_and_fullsky.png`), and pass the complete build / bundle-size (`<= 408 KiB` raw, `<= 98 KiB` gzipped) / unit / pytest / marimo / E2E / heavy verification matrix (`0 MiB` on RTX 5090).
