---
log_id: 2026-12-25_02
date: 2026-12-25
type: WALKTHROUGH
status: executed
scope: [graph, shaders, viewer, pydeepgraph]
source_artifact: priority2_network_and_scatter_aesthetics_walkthrough.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough — Priority 2: Network & Scatterplot Visual Aesthetics (`deepgraph@0.2.0` + `pydeepgraph==0.2.0`)

## 1. Executive Summary

Executed the EGM-audited Priority 2 architecture and visual aesthetics upgrade on branch `engine-app-split` across 6 atomic commits (`4998920`..`1ab015d`), elevating `deepgraph@0.2.0` and `pydeepgraph==0.2.0` into a first-class WebGPU network-graph and embedding-atlas engine while keeping `src/` `100%` data-agnostic (`0` domain leaks), `0.0000%` stationary pixel shimmer, `<= 8` storage buffers per shader stage, `0 B` extra full-screen `GPUTexture` allocations, and `0 MiB` VRAM footprint on the discrete RTX 5090 during automated testing.

---

## 2. Atomic Commit Chain (`engine-app-split`)

| Seq | Commit SHA | Summary | Key Files |
| :---: | :---: | :--- | :--- |
| 1 | `4998920` | Center-dominant `1 px` SDF `'disc'` nodes (`<= 20 CSS px` cap), `400 B` `PaletteUniforms.bgColor` (`backgroundColor` + sRGB luminance `> 0.42` auto-derivation), and containment-aware `PickingLayer` hit scoring. | `src/core/ComputeRasterizer.ts`, `src/core/TileGpuStore.ts`, `src/core/PickingLayer.ts`, `src/lib/ViewState.ts`, `src/lib/ViewerLayer.ts`, `src/lib/types.ts` |
| 2 | `45a0aca` | Zero-extra-texture `'auto' \| 'below' \| 'above'` edge layering (`beforeForegroundPass` + `u.mode == 2u` `fs_fg_overlay`) and `48 B` endpoint-inherited / gradient Bézier packing (`colorMode: 'uniform' \| 'source' \| 'target' \| 'gradient'`) with 1D-RTO `colOrigins` parity. | `src/core/EdgeOverlay.ts`, `src/core/ComputeRasterizer.ts`, `src/lib/ViewerLayer.ts`, `src/lib/types.ts` |
| 3 | `57638a1` | Cosmograph-style 1-hop `'isolate'` subgraph focus (`egoFocusMode: 'arcs' \| 'isolate'`), worker dual-filter slots (`userFilter` + `egoFilter` in `pmtiles.worker.ts`), $O(1)$ uniform `staticLayer` dimming (no 2-hop clique bleed), two-tier `+2048u` 1-click focus hopping, white-gap halo hub ring, and 4-path `max_neighbors_override` (`max_click_neighbors=2048` default in `'isolate'` mode) in `pydeepgraph`. | `src/pmtiles.worker.ts`, `src/PMTilesClient.ts`, `src/core/HighlightOverlay.ts`, `src/core/PickingLayer.ts`, `src/core/EdgeOverlay.ts`, `src/lib/ViewerLayer.ts`, `python/pydeepgraph/_edges.py`, `python/pydeepgraph/widget.py` |
| 4 | `5e4b75b` | Zero-mutation `0×0`-anchored collision-culled dark-pill `LabelOverlay` (`LabelSpec`, `LabelStyleOptions`, `plot.setLabels`, `plot.setLabelStyle`, pre-clamp greedy AABB culler, off-screen frustum culling, non-spatial missing-attribute culling, and `pydeepgraph` `labels` / `label_style` / `set_labels`). | `src/core/LabelOverlay.ts`, `src/lib/ViewerLayer.ts`, `src/widget/widget_entry.ts`, `python/pydeepgraph/widget.py`, `tests/unit/labelCuller.test.ts` |
| 5 | `06a6f39` | Real named arXiv Condensed-Matter Physics co-authorship showcase (`16,726` named physicists, `47,594` weighted links from M. E. J. Newman, *PNAS* 2001, `302.6 KiB` offline Parquet fixture + `marimo_research_network.py`), upgraded `marimo_lmsys_mosaic.py`, `tests/network-aesthetics.spec.ts` WebGPU pixel proofs, and `0.2.0` version/docs alignment. | `python/examples/data/arxiv_coauthorship.parquet`, `python/examples/marimo_research_network.py`, `python/examples/marimo_lmsys_mosaic.py`, `tests/network-aesthetics.spec.ts`, `package.json`, `python/pyproject.toml`, `docs/API.md`, `README.md` |
| 6 | `1ab015d` | Live visual polish: unclipped `g`/`y`/`p`/`q` pill descenders (`line-height: 1.28` + `20 px` minimum pill height), selection clear on `"Reset Full View"`, and `0.25 s` empirical DuckDB `c-TF-IDF` cluster terms (`#<id> · <term1> / <term2>`) on `2.84M` LMSys messages (`0` hardcoded or invented topic labels). | `src/core/LabelOverlay.ts`, `python/examples/marimo_research_network.py`, `python/examples/marimo_lmsys_mosaic.py` |

---

## 3. Bundle Sizes & Architectural Invariants

- **Library Bundles (`npm run build:lib` & `npm run build:widget`):**
  - `dist/index.js`: `363.6 KiB` raw / **`90.03 kB` gzipped** (`externals=["pmtiles","p-queue","fflate"]`, `0 B` main-thread Arrow IPC / Zstd parser weight, `0 B` `edgeBinaryCodec.ts` leakage).
  - `dist/standalone.js`: `789.8 KiB` raw / `240.33 kB` gzipped (self-contained single-file ESM + inline Blob worker).
  - `dist/mosaic.js`: `16.30 kB` raw / `4.87 kB` gzipped.
  - `python/pydeepgraph/_static/widget.js`: `813.6 KiB` raw / `247.17 kB` gzipped (`0` external imports).
- **Invariants Verified:**
  - `0` domain column leaks, `0` `lil-gui`, `0` `window.location`, and `0` host `container.style` mutations across `src/` (`inlinePositionStyle === ""`, `computedStagePos === "static"` verified in Playwright).
  - `0.0000%` stationary shimmer (`shimmerDiffPixels === 0` on overlapping `'disc'` nodes and `25,000` curved Bézier arcs).
  - `<= 8` storage buffers per shader stage (`ComputeRasterizer` `8`, `PickingLayer` `8`, `EdgeOverlay` `0`, `HighlightOverlay` `0`).
  - `0` extra `GPUTexture` allocations (`totalCreatedTextures === 0` in `tests/network-aesthetics.spec.ts`) and deterministic GPU memory teardown (`liveDevices === 0, liveBuffers === 0, liveTextures === 0, liveBytes === 0`).
  - `0 MiB` discrete RTX 5090 compute/WebGPU usage (`nvidia-smi` clean; all Playwright and preview daemons bound to Intel `xe-lpg` low-power iGPU).

---

## 4. Verification Matrix

| Gate | Command | Result |
| :--- | :--- | :--- |
| TypeScript Strict Check | `npm run typecheck` | **PASS** |
| Dual Library, Widget & Demo Builds | `npm run build:lib` / `build:widget` / `build:demo` | **PASS** |
| Consumer `.d.ts` (`bundler` + `nodenext` + `vite build`) | `npm run verify:types` | **PASS** |
| Node.js Unit Suites (`node:test`) | `npm run test:unit` | **34 / 34 PASS** (7 suites) |
| Python Protocol, CSR, `DGE1` & Packaging (`-W error`) | `pytest python/tests -v -W error` | **16 / 16 PASS** (`0` warnings) |
| Marimo Notebook Static Graph Validation | `marimo check python/examples/marimo_*.py` | **PASS** (all 3 notebooks) |
| Full WebGPU Playwright E2E Suite (Intel `xe-lpg`) | `npm run test:e2e` | **13 / 13 PASS** (`0` pixel diffs across all Gaia & LMSys baselines) |
| Live Browser Showcase Inspection | `http://127.0.0.1:2720` & `http://127.0.0.1:2719` | **PASS** (`0` console errors; Slate Dark `#121621` & Paper Light `#f8f9fb`, 1-hop isolate focus, unclipped descenders, empirical `c-TF-IDF` pills verified) |
