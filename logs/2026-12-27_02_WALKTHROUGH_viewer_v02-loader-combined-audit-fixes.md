---
log_id: 2026-12-27_02
date: 2026-12-27
type: WALKTHROUGH
status: executed
scope: [viewer]
source_artifact: ../duckdb-arrowtiles/logs/2026-12-27_02_AUDIT_deepgraph_v02-loader-combined-fix-list.md
conversation_id: 49de4c75-46aa-4bd3-9bb4-281d1411aafb
---

# Step 1 Combined Audit Fix List Walkthrough (`.arrowtiles v0.2` Loader)

Executed all 8 pre-Step-2 items from `duckdb-arrowtiles/logs/2026-12-27_02_AUDIT_deepgraph_v02-loader-combined-fix-list.md` on branch `feat/arrowtiles-v02` while keeping sibling `duckdb-arrowtiles` strictly read-only.

## Summary of Fixes & Verification

| # | Fix Item | Core Changes | Verification |
| --- | --- | --- | --- |
| 1 | **Request list** | Synced `DatasetSession.setRequestedColumns` via `TileGpuStore.onRequestedColumnsChanged` across all 4 promotion/completion sites (`updateVisibleTiles` `pendingLanes` promotion, `setFilterExtraColumns` synchronous promotion/clear, `advanceCompletedTransitions` `queuedAxes` handover, and `advanceCompletedTransitions` 2s completion), plus stale `colPool` / off-screen `appendCtrls` pruning in `PMTilesClient.setRequestedColumns`. | `0` worker jobs/s at rest after colour change, axis change, and filter ON/OFF followed by zoom (`tests/unit/viewState.test.ts`, `tests/arrowtiles-v02.spec.ts`). |
| 2 | **A column that fails to load** | Per-`(tile, column)` retry state (`colBackoff`, `<= 4` attempts with `500/1000/2000 ms` pauses; `deadTiles` untouched), warnings naming tile and column, corrupt piece eviction from `pickCache`, `inView` vs `visible` slot separation so healthy tiles promote and failed tiles reappear in other colours, `error` event + `ViewState` rollback when `0` tiles load, and retry reset when re-picked later. | Unit & live Intel `xe-lpg` WebGPU E2E covering HTTP `500`, HTTP `404`, and single-tile damaged Zstd XXH64 piece (`tests/unit/pmtilesV02Client.test.ts`, `tests/arrowtiles-v02.spec.ts`). |
| 3 | **Categories after a row filter** | Skipped Frame-1 `row_id` lane fetches on `v0.2` even when `enableRowIdIndex: true`; tracked `indexedCatTileKeys` separately from `indexedRowIdTileKeys` and re-indexed `row_id`-only tiles with all categorical lanes on `setFilteredRowIds`. | `0` `row_id` bytes on Frame 1 and exact `300`-row `0.1` vs `0.2` category parity whether `enableRowIdIndex` starts on or is switched on later (`tests/unit/pmtilesV02Client.test.ts`, `tests/arrowtiles-v02.spec.ts`). |
| 4 | **Rows counted twice** | Per-tile `inflightTileIndex` deduplication Map in `PMTilesClient` + synchronous cross-worker `drop_tile` eviction on `index_tile_rowids`. | Exact counts for concurrent `Promise.all([getSelectedRowIds(), getSelectedRowIds()])` and subsequent calls in `0.1` and `0.2` (`tests/unit/pmtilesV02Client.test.ts`, `tests/arrowtiles-v02.spec.ts`). |
| 5 | **Filter check during an axis change** | Checked `currentConfig`, `pendingTargetConfig`, and `queuedAxes` in `ViewerLayer.canApplyFilterOnGpu`. | Matches `v0.1` (`false` for 2-extra-column spatial filter while pending chart axes load) in `tests/arrowtiles-v02.spec.ts`. |
| 6 | **Missing piece** | Rejected `entry.length <= 0` in `locatePieceInDir`, rejected partial missing `v0.2` pieces in `loadTile` / `ensureTileColumns` with warnings, and validated non-empty `"columns"` tables in `workerCodec.parseLaneTablesFromPayloads`. | Verified missing `place` and missing attribute pieces warn and fail cleanly (`tests/unit/pmtilesV02Client.test.ts`). |
| 7 | **Library size & readable names** | Enabled `build.rollupOptions.output.minify: true` in `vite.lib.config.ts`, updated `scripts/emit_dts.mjs` minified bare-import check, and restored readable names across `TileGpuStore.ts`, `PMTilesClient.ts`, and `ViewerLayer.ts` (including removing `return hasVisible ? false : false`). | `dist/index.js`: `354,671 B` raw (`346.4 KiB` / `408 KiB`) and `94,764 B` gzipped (`92.54 KiB` / `98 KiB`, `5,588 B` headroom); downstream Vite consumer WebGPU E2E in `tests/library-embed.spec.ts`. |
| 8 | **Hover fields** | Documented `v0.1` vs `v0.2` hover payload fields in `docs/API.md` and added `hoverFields: ReadonlyArray<string> \| 'all' \| null` + `plot.setHoverFields` / `plot.getHoverFields`. | Verified in `scripts/verify_consumer_dts.mjs` and live pointer-hover WebGPU E2E (`null`, named array, `'all'`) in `tests/arrowtiles-v02.spec.ts`. |

## Full Test Matrix Results

- `npm run typecheck`: PASS (`0` errors)
- `npm run build:lib` / `npm run build:widget` / `npm run verify:types` / `npm run build:demo`: PASS (`dist/index.js` = `354,671 B` raw / `94,764 B` gzipped)
- `npm run test:unit`: `58/58` passed
- `pytest python/tests -v -W error` + `marimo check` (3 showcase notebooks): `18/18` passed, `0` warnings
- `npm run test:e2e` (Intel `xe-lpg` iGPU): `30/30` passed across 11 specs (`0` pixel diffs across all reference images)
- `npm run test:e2e:heavy` (Intel `xe-lpg` iGPU): `3/3` passed (`0` pixel diffs across all 4 Gaia views + 8 deep-sky landmarks)
- `nvidia-smi`: `0 MiB` on NVIDIA GeForce RTX 5090
