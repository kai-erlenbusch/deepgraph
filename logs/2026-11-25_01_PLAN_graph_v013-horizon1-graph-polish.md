---
log_id: 2026-11-25_01
date: 2026-11-25
type: PLAN
status: executed
scope: [graph]
source_artifact: v013_horizon1_graph_polish_plan.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Horizon 1 Implementation Plan (Amended): Tier-1 Graph Engine Polish, Out-of-Core Parquet CSR & LMSYS Manifold-Tear Showcase (`deepgraph@0.1.3` + `pydeepgraph==0.1.0`)

## 1. Goal & Scope

Upgrade Deepgraph's graph and ego-network stack (`src/` + `python/`) prior to cutting `deepgraph@0.1.3` (npm) and `pydeepgraph==0.1.0` (PyPI)—without breaking `.arrowtiles v0.1` wire compatibility—incorporating all 12 Round 2 Goldfish review fixes and 4 repository/data verification amendments:

1. **Truthful Public Positioning & Edge Telemetry:**
   - Position Deepgraph as a **Pure-WebGPU billion-point spatial pyramid, embedding, and ego-network visualization engine** (explicitly scoping out browser-resident $O(V + E)$ spring/force simulation such as `@cosmograph/cosmos` or `d3-force`).
   - Extend `TelemetrySnapshot` with `activeStaticEdges`, `activeEgoEdges`, `edgeGpuMB`, and `edgesTruncated`, and fold `edgeOverlay.getRetainedCpuBytes()` into `cpuPoolMB`.
   - Extend `PointHitEvent` with `spatialX` and `spatialY` (archive spatial coordinates invariant under non-spatial chart `xField`/`yField`).
2. **Core WebGPU Graph & Overlay Upgrades (`0` Storage Buffers):**
   - **3-Slot Lazy `EdgeOverlay` (`static` + `pinnedEgo` + `hoverEgo`, `3 × 256 B = 768 B`):** Hovering candidate nodes previews 1-hop arcs (`slot 2`) without clobbering click-pinned arcs (`slot 1`); clicking aborts both `hoverAbortController` and `egoHoverAbortController`; `EdgeOverlay.init()` stays lazy (`0 B` idle GPU/CPU bytes when no edges are active).
   - **34-Vertex `triangle-strip` Ribbon Geometry (`0 B` Index Buffer):** Replaces `96`-vertex `triangle-list` (`2.82×` fewer vertex-shader invocations), eliminates `validCount === 0` per-frame allocation churn, frees CPU buffers immediately when empty/culled, and separates uniform-only `setStyle` tweaks (`width`, `opacity`, `animatePulse`) from instance repacks (`staticStyle.width` default preserved at `1.35`).
   - **180 FPS Cross-Filter-Aware Edges (`@binding(1)` `GlobalFilterUniforms`, `0` Storage Buffers, `0` Main-Thread `Set<bigint>`):** Factors `buildGlobalFilterUniformsAndLassoWGSL(filterBinding)` in `FilterGpuResources.ts`, evaluates 2D brush and 64-vertex lasso in target camera-relative space *before* 2-second transition `mix(...)` (hard-culling in compute modes `2`/`3`/`4`), packs per-edge filter mode + non-geometric endpoint flags into `u32[base + 11]`, and probes `setFilteredRowIds` endpoints off-main-thread via `pmtiles.worker.ts` (`probeIds.slice().buffer`, flat per-layer `Uint8Array` mask on `EdgeOverlay`, `Map<bigint, boolean>` only for `<= 64` highlight markers, guarded by `rowIdFilterSeq` + `isRowIdFilterInFlight`).
   - **64-Slot Neighbor Rings + Symmetric Distance-Aware Click-to-Hop:** Extends `HighlightOverlay` (`kind: 'neighbor'`, `pendingDecode?: boolean` for undecoded hover markers so negative `int64` `row_id`s never collide, optional `projCtx?`/`prevProjCtx?` trailing parameters preserving `tests/picking-layer.spec.ts:1319` compatibility, `dpr`-normalized `findNearestNeighborMarkerCss`, and swapped `x_u16`/`y_u16` coordinate selection).
3. **Out-of-Core Co-Sorted Parquet CSR (`< 15 ms` Multi-RG Zonemap Read) + `DGE1` Aligned Binary `static_edges`:**
   - Enforces `ORDER BY row_id ASC` (`ROW_GROUP_SIZE 32768`, `SET parquet_metadata_cache = true`) and multi-path open-Parquet LRU protection (`_register_open_parquet_path`, `protect: Path | Iterable[Path] | None`, skipping `*.tmp.parquet`) in `_ingest.py` and `_edges.py`.
   - Adds `build_canonical_edges_parquet(..., inline_node_cols=None, row_group_size=8_192)` inlining hot scalar/categorical node columns (`src_<col>`, `dst_<col>`) with `KV_METADATA` (`dg_canonical_csr`, `dg_bidirectional_expanded`, `dg_inline_node_cols`, decoded from `BLOB`).
   - Reads matching `[lo_rg .. hi_rg]` row-group intervals via `pyarrow.parquet.ParquetFile.read_row_groups(...)` (handling hubs straddling row-group seams without dropping neighbors, with DuckDB fallback when column statistics are absent), avoiding `70.6 ms` DuckDB `MARK`-join scans on `45 ms` hover while routing click-time `query_neighbors_arrow` through `SidecarStore.query_where` explicit `OR` predicates.
   - Keeps `edges=` strictly for `DuckDbEdgeResolver` (`"2d_euclidean_knn"` canonical; `"spatial_knn"` retained with `DeprecationWarning`) and adds `static_edges=` / `pinned_edge_style=` on `DeepgraphWidget` / `dg.plot`, streaming `> 256` static edges (capped at `100_001` rows / `<= 32 MiB`) via `<= 512 KiB` `DGE1` chunks (`flagsEnd = 32 + 61 * N`, `jsonStart = (flagsEnd + 7) & ~7`, `totalBytes = (jsonStart + attrJsonByteLen + 7) & ~7`, `src/edgeBinaryCodec.ts` kept out of `src/index.ts` so `dist/index.js` pays `0 B`, buffered via `deferredStaticEdges` before plot mount).
4. **Flagship LMSYS Multi-Turn Trajectory & `UMAP <-> NCVis` Manifold-Tear Showcase (`marimo_lmsys_mosaic.py`):**
   - Validates optional `../lmsys.parquet` (`pq_rows == archive_total_rows` + `file_row_number=true` + sample `(row_id, model)` parity): when present, builds `lmsys_nodes_<hash>.parquet` directly in one zero-sort streaming pass over `read_parquet(..., file_row_number=true)` (`~1.5s` cold build with exact `Float64` `x_umap`/`y_umap` and sanitized 240-char `record_summary`), falling back to `iter_tiles` when `lmsys.parquet` is absent (`100k` CI sample).
   - Builds `lmsys_edges_<hash>.parquet` via pure-DuckDB `UBIGINT` `morton2d` (`[0, 65535]`-clamped dual-pass window scan) combining top-8 cross-manifold `UMAP <-> NCVis` tear bridges (`directed = FALSE`) with bidirectional multi-turn `conversation_id` links (`LEAD` `1.0` + `LAG` `0.95`, `directed = TRUE`), paired with a 2-second `UMAP <-> NCVis` GPU layout toggle (`Z <= 2` overview morph + `2.84M` out-of-core ego index) and NCVis-aware `_on_zoom_ego`.

---

## 2. Phased Execution Order & File Write Allowlist

1. **Phase 1 — Public Types, Bundle Gate, Worker Row-ID Probing, `edgeBinaryCodec.ts` & Core WebGPU Graph Engine:**
   - Modify: `package.json`, `package-lock.json`, `scripts/emit_dts.mjs`, `scripts/verify_consumer_dts.mjs`, `src/index.ts`, `src/lib/types.ts`, `src/lib/DatasetSession.ts`, `src/lib/RenderLoop.ts`, `src/lib/ViewerLayer.ts`, `src/PMTilesClient.ts`, `src/pmtiles.worker.ts`, `src/core/FilterGpuResources.ts`, `src/core/EdgeOverlay.ts`, `src/core/HighlightOverlay.ts`, `src/demo/ControlsPanel.ts`, `tests/ego-edges.spec.ts`.
   - Create: `src/edgeBinaryCodec.ts`, `tests/unit/graphPolish.test.ts`.
   - Checkpoint: `npm run typecheck && npm run build:lib && npm run verify:types && npm run test:unit && npx playwright test tests/ego-edges.spec.ts`
2. **Phase 2 — Out-of-Core Parquet CSR, Multi-RG `ParquetFile` Reader & `DGE1` Binary `static_edges`:**
   - Modify: `python/pyproject.toml`, `python/pydeepgraph/__init__.py`, `python/pydeepgraph/_ingest.py`, `python/pydeepgraph/_edges.py`, `python/pydeepgraph/widget.py`, `src/widget/widget_entry.ts`, `python/tests/test_pydeepgraph.py` (+ generated `python/pydeepgraph/_static/widget.js`).
   - Checkpoint: `npm run build:widget && python -m build --no-isolation ./python && pytest python/tests -v -W error::UserWarning -W "error::DeprecationWarning:pydeepgraph.*" -W error::SyntaxWarning`
3. **Phase 3 — Flagship LMSYS Multi-Turn & `UMAP <-> NCVis` Manifold-Tear Showcase:**
   - Modify: `python/examples/marimo_lmsys_mosaic.py`, `tests/marimo-anywidget.spec.ts`.
   - Checkpoint: `python -m marimo check python/examples/marimo_lmsys_mosaic.py python/examples/marimo_gaia_1_35b.py && npm run test:e2e`
4. **Phase 4 — Documentation, Demo Build, Zero-Context Goldfish Diff Audit & Walkthrough Log:**
   - Modify: `README.md`, `docs/API.md`, `python/README.md`, `logs/README.md`.
   - Create: `logs/2026-11-25_01_PLAN_graph_v013-horizon1-graph-polish.md`, `logs/2026-11-25_02_WALKTHROUGH_graph_v013-horizon1-graph-polish.md`.
   - Checkpoint: `npm run build:demo && npm pack --dry-run` + full test matrix + fresh-context `egm-codebase-details` & `egm-design` review over `git diff 31a48c1`.
