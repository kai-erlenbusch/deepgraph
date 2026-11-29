---
log_id: 2026-11-25_02
date: 2026-11-25
type: WALKTHROUGH
status: executed
scope: [graph]
source_artifact: v013_horizon1_walkthrough.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Horizon 1 Walkthrough: Graph Engine Polish, Out-of-Core Parquet CSR & LMSYS Manifold-Tear Showcase (`deepgraph@0.1.3` + `pydeepgraph==0.1.0`)

## 1. Execution Summary

Executed Phases 1–4 of [`2026-11-25_01_PLAN_graph_v013-horizon1-graph-polish.md`](2026-11-25_01_PLAN_graph_v013-horizon1-graph-polish.md) and resolved all findings from the parallel zero-context Goldfish pre-release review (`egm-codebase-details` + `egm-design`), pausing cleanly at the Release Gate prior to `git push` or package publishing:

1. **Core WebGPU Graph Engine (`deepgraph@0.1.3`):**
   - Extended `src/lib/types.ts`, `src/lib/ViewerLayer.ts`, and `src/lib/RenderLoop.ts` with `EdgeFilterMode` (`'auto' | 'both' | 'either' | 'ignore'`), `ColumnarEdgeBatch`, `EdgeSpec` `number | bigint | string` `rowId`s (preserving signed negative `bigint`s and `> 2^53 - 1` strings across neighbor rings, click-to-hop, and worker bitmask probes), `pinnedEdgeStyle` / `setPinnedEdgeStyle()`, `PointHitEvent.spatialX` / `spatialY`, and `TelemetrySnapshot` edge metrics (`activeStaticEdges`, `activeEgoEdges`, `edgeGpuMB`, `edgesTruncated`, plus retained `EdgeOverlay` CPU bytes in `cpuPoolMB`).
   - Upgraded `src/core/EdgeOverlay.ts` to 3 lazy dynamic-uniform slots (`static`, `pinnedEgo`, `hoverEgo` — `3 × 256 B = 768 B`, `0` storage buffers, `0 B` index buffer, `0 B` idle GPU/CPU bytes) using 34-vertex `triangle-strip` ribbons (`2.82×` fewer vertex invocations) and `@binding(1)` `GlobalFilterUniforms` (`src/core/FilterGpuResources.ts`) for `180 FPS` target-space 2D brush and 64-vertex lasso cross-filtering, plus worker-side `probe_rowids` (`src/PMTilesClient.ts`, `src/pmtiles.worker.ts`) with `0` main-thread `Set<bigint>` allocations.
   - Upgraded `src/core/HighlightOverlay.ts` to 64 budgeted marker slots (`selected` -> `hover` -> `neighbors`) with `pendingDecode` hover disambiguation and `dpr`-normalized `findNearestNeighborMarkerCss` for click-to-hop onto unloaded deep-pyramid neighbors.
   - Added `src/edgeBinaryCodec.ts` (`DGE1` aligned binary codec with float64-safe `align8`, non-integer offset checks, and prototype-pollution guards, excluded from `src/index.ts` so `dist/index.js` pays `0 B`).
2. **Out-of-Core Parquet CSR & Chunked `DGE1` Binary `static_edges` (`pydeepgraph==0.1.0`):**
   - Updated `python/pydeepgraph/_ingest.py` (`ORDER BY row_id ASC`, `ROW_GROUP_SIZE 32768`, `SET parquet_metadata_cache = true`, zero-RAM `file_row_number=true` subquery + `parquet_scan_sql()` for `row_id`-less Parquet sidecars, multi-path `_OPEN_PARQUET_PATHS` + `*.tmp.parquet` LRU protection, `is_numeric_or_temporal_column` / `is_scalar_display_column`).
   - Added `build_canonical_edges_parquet` and seam-safe multi-row-group `ParquetFile.read_row_groups(...)` CSR resolution in `python/pydeepgraph/_edges.py` (`0.86–1.18 ms` hover lookups across `2,835,490` LMSYS nodes, `16.08 ms` 1:1 `None`-preserving balanced-tree `OR` click enrichment, `TRY_CAST` ID-sign & join guards, `OverflowError` handling, `"2d_euclidean_knn"` canonical mode with `"spatial_knn"` `DeprecationWarning`, and `try ... finally` Windows `ParquetFile.close()`).
   - Added `static_edges=` and `pinned_edge_style=` in `python/pydeepgraph/widget.py` and `src/widget/widget_entry.ts`, streaming `> 256` static edges (up to `100,000` rows / `<= 32 MiB`) via `<= 512 KiB` deduplicated `DGE1` binary chunks (`seenParts: Uint8Array`, `completedEdgeSeq`, and `supersede_json` race guards).
3. **LMSYS Multi-Turn & `UMAP <-> NCVis` Manifold-Tear Showcase (`python/examples/marimo_lmsys_mosaic.py`):**
   - Validated zero-sort `lmsys.parquet` streaming (`iter_tiles` fallback on `100k` CI sample), symmetric dual-manifold `UBIGINT` `morton2d` tear detection (`1,750` NCVis-local / UMAP-distant @ `89.5%` median UMAP span + `1,750` UMAP-local / NCVis-distant @ `88.1%` median NCVis span = `3,500` `DGE1` static bridges + bidirectional CSR tear edges + multi-turn `conversation_id` trajectories), 2-second `UMAP <-> NCVis <-> Tokens` GPU morphs, and NCVis-aware `_on_zoom_ego`.
   - Extended `tests/marimo-anywidget.spec.ts` with `Tokens × Spatial Y` chart verification and Part C (`12,000`-edge multi-chunk `DGE1` rendering + `gpuBuffer === null` teardown).
4. **Documentation (`README.md`, `docs/API.md`, `AGENTS.md`, `python/pyproject.toml`, `python/README.md`):**
   - Documented `deepgraph@0.1.3` and `pydeepgraph==0.1.0` graph/CSR APIs, truthful non-force-simulation scope, and normalized LF line endings (`git diff --check` clean).

---

## 2. Verification Results

- `npm run typecheck` & `git diff --check`: PASS (`0` errors, `0` whitespace/CRLF warnings)
- `npm run build:lib`: PASS (`dist/index.js` `341.01 kB` / `81.43 kB` gz; `dist/standalone.js` `776.36 kB` / `231.67 kB` gz; `dist/mosaic.js` `16.23 kB` / `4.86 kB` gz)
- `npm run build:widget`: PASS (`python/pydeepgraph/_static/widget.js` `798.74 kB` / `238.05 kB` gz, `0` external imports)
- `npm run verify:types`: PASS (`bundler` + `nodenext` + downstream `vite build`)
- `npm run build:demo` & `npm pack --dry-run`: PASS (`deepgraph-0.1.3.tgz`, `480.0 kB`, `12` files)
- `npm run test:unit`: PASS (`24/24` tests across `6` suites)
- `pytest python/tests -v -W error`: PASS (`15/15` tests in `7.67s`, `0` warnings)
- `python -m build --no-isolation ./python`: PASS (`pydeepgraph-0.1.0.tar.gz` + `pydeepgraph-0.1.0-py3-none-any.whl`)
- `marimo check python/examples/marimo_lmsys_mosaic.py python/examples/marimo_gaia_1_35b.py`: PASS (`0` warnings)
- `npm run test:e2e`: PASS (`7/7` Playwright WebGPU tests in `1.6m` on Intel `xe-lpg` iGPU, `0.0000%` shimmer, `liveDevices === 0`, `liveBytes === 0`, `0 MiB` on RTX 5090)
