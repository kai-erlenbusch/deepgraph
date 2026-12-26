---
log_id: 2026-12-25_03
date: 2026-12-25
type: WALKTHROUGH
status: executed
scope: [graph, shaders, filters, labels, picking, pydeepgraph]
source_artifact: priority2_1_merged_brief.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough — Priority 2.1: Filter/Focus Mask Separation, Smooth Disc Budget & Network Polish (`deepgraph@0.2.0` + `pydeepgraph==0.2.0`)

## 1. Executive Summary

Executed the 8-commit Priority 2.1 stabilization and visual-performance polish plan on branch `engine-app-split` (`2af4cf0`..`bd63f58`), resolving all interactive filter/focus, concurrent worker queue, peripheral atlas ring-packing, crowded `'disc'` painted-pixel overdraw, dimmed-disc outer-radius picking, `LabelOverlay` filter visibility (including 100% off-main-thread worker-compiled `64 B`/tile `512-bit` active-category presence bitsets with multi-tile `Type.Dictionary` global dictionary remapping, column-reload zero-flash retention, in-flight `retainRowIds` decode reconciliation, `0` main-thread $O(N)$ per-row loops, and full `cpuPoolMB` / `INTERNAL_DIAGNOSTICS` byte accounting), `hoverEdgeStyle` & static-only `set_edges(..., style=...)` decoupling + LMSys `ego_focus_mode="isolate"` / `focus_radio` alignment, and opt-in static-edge `lengthFade` items while preserving `100%` data-agnostic library boundaries (`0` domain leaks, `0` host `container.style` mutations), `<= 8` storage buffers per shader stage, `0.0000%` stationary pixel shimmer, `392.0 KiB` (`401,350 B` < `392 KiB` ceiling; `97.23 kB` gzip) `dist/index.js`, `23 / 23` byte-for-byte Gaia DR3 views, and `0 MiB` VRAM usage on the discrete NVIDIA RTX 5090.

---

## 2. Atomic Commit Chain (`engine-app-split`)

| Seq | Commit SHA | Summary | Key Files |
| :---: | :---: | :--- | :--- |
| 1 | `2af4cf0` | Separate user-filter (`styleParams.y`) vs. click-focus (`styleParams.x = 0.12`) opacities and independent `32 KiB`/slot `userRowMaskU` + `egoRowMaskU` dynamic uniform channels (`0` extra storage buffers) so `0%`-hidden points and edges never reappear as ghosts on click while `userFilter`-passing nodes remain 1-click hoppable. | `src/core/FilterGpuResources.ts`, `src/core/ComputeRasterizer.ts`, `src/core/EdgeOverlay.ts`, `src/core/PickingLayer.ts`, `src/core/TileGpuStore.ts`, `src/pmtiles.worker.ts`, `src/PMTilesClient.ts`, `src/lib/ViewerLayer.ts`, `tests/unit/filterAndMosaic.test.ts`, `tests/network-aesthetics.spec.ts` |
| 2 | `b710348` | Independent `userRowIdFilterGen` and `egoRowIdFilterGen` generation counters serialized through a single coalescing `rowIdFilterQueue` with post-await & incoming-tile mask clear guards (`11 / 11` concurrent set/clear orderings pass with exact visible row counts). | `src/PMTilesClient.ts`, `src/lib/ViewerLayer.ts`, `tests/network-aesthetics.spec.ts` |
| 3 | `f3aaeb5` | Cohesive peripheral connected-component packing (`1,187` whole groups across 5 non-overlapping outer rings; `0` overlapping group discs; median peripheral link length reduced from `67.6%` to `0.350%` of map width; `cache_tag = p2_arxiv_net_v3`) and `"24 computed groups"` wording in `marimo_research_network.py`. | `python/examples/marimo_research_network.py`, `python/tests/test_pydeepgraph.py` |
| 4 | `8bd83e9` | Smooth painted-pixel budget (`maxDiscPixels = 12_000_000` default, `null` disables) for `computeMode === 1 && pointShape === 'disc'` using a deterministic `<= 256`-row per-tile CPU sample (excluding `0%`-hidden filtered rows, invalidating on `maskContentGeneration` and `colorField`) and unified proportional factor across `ComputeRasterizer`, `HighlightOverlay`, and `PickingLayer` (`79.85 ms` -> `25.93 ms/frame` at `domain: [0, 999]` on Intel `xe-lpg`). | `src/core/TileGpuStore.ts`, `src/core/FilterGpuResources.ts`, `src/core/ComputeRasterizer.ts`, `src/core/HighlightOverlay.ts`, `src/core/PickingLayer.ts`, `src/lib/ViewState.ts`, `src/lib/types.ts`, `tests/unit/viewState.test.ts`, `tests/network-aesthetics.spec.ts` |
| 5 | `c986736` | Full rendered `'disc'` radius (`max(u.halfWindowCssPx, rowRadiusCss + 0.5)`, incorporating Commit 4's disc scale factor) for dimmed `'disc'` focus candidates (`5 / 5` clicks at `78–80%` radius on `20 CSS px` faded hubs hop in 1 click). | `src/core/PickingLayer.ts`, `tests/network-aesthetics.spec.ts` |
| 6 | `b8e7d0b` | Active `DeepgraphFilter` (`evaluatePointMatchesFilterCpu`), worker-probed `row_id` membership (`probedLabelRowIdAllowed`), and worker-compiled `64 B`/tile (`512-bit`) active-category presence bitsets (`compileTileCategoryBitsets` + `isUserMaskCategoryPresent`, `0` main-thread $O(N)$ loops, multi-tile `Type.Dictionary` global code remapping, zero-flash column-reload retention, in-flight decode mask reconciliation, and full `cpuPoolMB` + `getCpuMemoryStats()` byte accounting) in `LabelOverlay.updateFrame`. | `src/workerCodec.ts`, `src/pmtiles.worker.ts`, `src/PMTilesClient.ts`, `src/lib/DatasetSession.ts`, `src/core/FilterGpuResources.ts`, `src/core/TileGpuStore.ts`, `src/core/LabelOverlay.ts`, `src/lib/RenderLoop.ts`, `src/lib/ViewerLayer.ts`, `tests/unit/workerCodec.test.ts`, `tests/unit/filterAndMosaic.test.ts`, `tests/unit/labelCuller.test.ts`, `tests/network-aesthetics.spec.ts` |
| 7 | `69c8b1a` | Neighbor pill node-color swatches (`invertColorScale` parity + bold `tier === 2` hub width measurement), decoupled `hoverStyle` (`hoverEdgeStyle` / `setHoverEdgeStyle` / `hover_edge_style`) + static-only `set_edges(..., style=...)` + `max_disc_pixels` Python kwarg + LMSys `ego_focus_mode="isolate"` / `focus_radio` & `clear_selection()` on reset, flat DataFrame/Arrow/DuckDB column folding into `LabelSpec.attributes`, live `setEgoFocusMode('arcs' <-> 'isolate')` re-resolution, failed-hop stale `egoFilter` cleanup, and pre-init `rawBg` hex sanitization. | `src/core/LabelOverlay.ts`, `src/core/EdgeOverlay.ts`, `src/lib/ViewerLayer.ts`, `src/lib/types.ts`, `src/widget/widget_entry.ts`, `python/pydeepgraph/widget.py`, `python/examples/marimo_lmsys_mosaic.py`, `python/tests/test_pydeepgraph.py`, `tests/network-aesthetics.spec.ts` |
| 8 | `bd63f58` | Calmer default static-edge styling (`colorHex: 0x8a94a6, opacity: 0.40`), opt-in screen-space CSS-pixel `lengthFade` (`[40, 240]` on `marimo_research_network.py`, default `null`, safe zero-width threshold clamp, never applied to hover/pinned ego arcs), and `0.2.0` docs/housekeeping alignment (`docs/API.md`, `python/README.md`, `AGENTS.md`, `.gitignore`, `_edges.py` `v1.0.0` deprecation target). | `src/core/EdgeOverlay.ts`, `src/lib/types.ts`, `python/examples/marimo_research_network.py`, `python/pydeepgraph/_edges.py`, `docs/API.md`, `python/README.md`, `AGENTS.md`, `.gitignore`, `logs/2026-12-25_02_WALKTHROUGH_graph_priority2-network-and-scatter-aesthetics.md`, `tests/network-aesthetics.spec.ts` |

---

## 3. Verification Matrix

- **TypeScript & Consumer `.d.ts`:** `npm run typecheck` + `npm run verify:types` (`bundler` + `nodenext` + downstream `vite build`) — **PASS**.
- **Bundle Sizes:**
  - `dist/index.js`: `392.0 KiB` (`401,350 B` < `392 KiB` / `401,408 B` ceiling) / **`97.23 kB` gzip** (`< 98 KiB` ceiling; `0 B` Arrow/Mosaic/DuckDB/`DGE1` weight).
  - `dist/standalone.js`: `821.3 KiB` raw / `248.42 kB` gzip.
  - `dist/mosaic.js`: `16.30 kB` raw / `4.87 kB` gzip.
  - `python/pydeepgraph/_static/widget.js`: `845.5 KiB` raw / `255.50 kB` gzip (`0` external imports).
- **Node.js Unit Suites (`npm run test:unit`):** **38 / 38 PASS** across 7 suites.
- **Python & Marimo (`pytest python/tests -v -W error` + `marimo check`):** **18 / 18 PASS** (`0` warnings) + all 3 `marimo_*.py` notebooks clean.
- **Playwright WebGPU Suites & Full `31.81 GiB` Gaia DR3 Parity (Intel `xe-lpg`, `0 MiB` on RTX 5090):**
  - `npm run test:e2e`: **20 / 20 PASS** across all 9 fast specs (`0` Gaia/LMSys reference pixel diffs).
  - `npm run test:e2e:heavy`: **2 / 2 PASS** (`liveDevices === 0, liveBuffers === 0, liveTextures === 0, liveBytes === 0`).
  - `23 / 23` Gaia DR3 views (`full sky`, `Andromeda`, `Triangulum`, `LMC`, `SMC`, `Omega Centauri`, `bulge` across 3 sky modes + 2 CMD views) byte-for-byte SHA-256 identical vs. `0efddc7`.
  - Crowded Fix 4 visual review screenshots (`25k`-capacity full LMSys pyramid `lmsys_d7_proportional_25k.arrowtiles` @ `1x` DPR, `1200 × 800`) archived locally at `logs/assets/2026-12-25_fix4_crowded_disc_before.png` and `logs/assets/2026-12-25_fix4_crowded_disc_after.png`.
