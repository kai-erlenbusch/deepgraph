---
log_id: 2026-12-25_04
date: 2026-12-25
type: WALKTHROUGH
status: executed
scope: [graph, shaders, filters, labels, packaging, pydeepgraph]
source_artifact: priority2_1_1_final_brief.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough — Priority 2.1.1: Exact-Target Disc Scale Settling, Cluster Label Filter/ID Guards & `0.2.0` Release Hygiene (`deepgraph@0.2.0` + `pydeepgraph==0.2.0`)

## 1. Executive Summary

Executed the two-commit Priority 2.1.1 pre-release cleanup pass on branch `engine-app-split` following independent review concurrence between Claude Code (`2026-12-25_12`, `2026-12-25_13`) and the Antigravity Reviewer (`priority2_1_independent_audit.md`):

1. **Commit 1 (`34eec98`):** Added wall-clock cubic ease-out settling (`280 ms`, FPS-independent, `0%` residual stop band) on `TileGpuStore.resolveDiscScaleFactor` paired with `TileGpuStore.isDiscScaleSettled` in `RenderLoop.needsFrame()`, non-advancing side-effect-free `PickingLayer` reads (`advance: false`), empty-viewport (`visSlotCount === 0`) `lastDiscBudgetKey` cache invalidation (so jumping back from empty space to a cached crowded viewport recomputes `targetScale`), full chart-axis `transform`/`domain`/`range` `hardSnapKey` invalidation, and empty-string (`""`) filter-key guards in `resolveDiscScaleFactor` and `packGlobalFilterUniforms`, so crowded `'disc'` views always converge to `currentDiscScaleFactor === lastTargetDiscScaleFactor` (`0.583125 === 0.583125` across all 5 entry paths + empty-space direct jump-back + mid-settle `pointShape` / 2s transition switches, `0` pixel diffs vs. cold async jump) and draw **`0` idle frames over 3+ seconds** once settled; guarded `resolveDiscScaleFactor`'s CPU sample predicate against unbound filter columns matching `packGlobalFilterUniforms`; and raised the raw unminified `dist/index.js` ceiling in `scripts/emit_dts.mjs` from `392 KiB` to `408 KiB` while keeping the `98 KiB` compressed gzip download ceiling strictly unchanged.
2. **Commit 2:** Pruned missing non-spatial `ranges` / `categories` columns on `spec.kind === 'cluster'` in `LabelOverlay.matchesUserFilter` (`9 -> 9 -> 9 -> 1` group names on author-network filters while keeping `kind: 'node'`, spatial `rect`/`lasso`, and carried cluster columns intact); guarded `parseOptionalRowId64(spec.id)` behind `spec.kind !== 'cluster'` across `collectProbedRowIds`, `assignUserSpecs`, and `updateFrame` (plus distinct `cluster:${id}` keys in `cullScreenSpaceLabels`) so integer cluster IDs (`id: 10`) route through worker `512-bit` category-presence bitsets and never collide with or hijack node `row_id = 10` focus callouts; clamped mild-fade `filter.unselectedOpacity` (`0.45`) with `Math.min(userUnselectedOpacity, egoOp)` (`0.12`) across `FilterGpuResources.ts` and `EdgeOverlay.ts` (`postClick` luma `56 === 56` points, `28 === 28` static edges); eliminated the 11-ordering post-update frame race (`5/5` consecutive passes), `picking-layer.spec.ts` `< 250 ms` occluded `RenderLoop` wait race (`3/3` consecutive passes), hardcoded `:5179` port, `logs/assets/` test writes (`testInfo.outputPath(...)`), and headed-cursor hover risk (`page.mouse.move(0, 0)` in `ego-edges.spec.ts`); rebuilt `python/dist/` exclusively for `pydeepgraph==0.2.0` with SHA-256 `widget.js` parity assertions; and documented the two `v0.2.0` behavior notes in `docs/API.md` + clarified the `25k`-capacity full LMSys `@ 1x` DPR caption in `2026-12-25_03_WALKTHROUGH`.

---

## 2. Two-Commit Chain (`engine-app-split`)

| Seq | Commit | Summary | Key Files |
| :---: | :---: | :--- | :--- |
| 1 | `34eec98` | Exact-target `280 ms` wall-clock `'disc'` scale settling (`0%` stop band, `isDiscScaleSettled` in `RenderLoop.needsFrame()`, pure `advance: false` in `PickingLayer`, empty-region & axis-domain cache invalidation), unbound & empty-key filter-column guards in `resolveDiscScaleFactor` / `packGlobalFilterUniforms`, `408 KiB` raw / `98 KiB` gzip guard in `scripts/emit_dts.mjs`, and 5-entry-path + empty jump-back + mid-settle + 3s zero-idle-draw E2E proof. | `src/core/TileGpuStore.ts`, `src/core/FilterGpuResources.ts`, `src/core/PickingLayer.ts`, `src/lib/RenderLoop.ts`, `scripts/emit_dts.mjs`, `tests/unit/renderLoop.test.ts`, `tests/unit/filterAndMosaic.test.ts`, `tests/network-aesthetics.spec.ts` |
| 2 | `HEAD` | `LabelOverlay` `kind: 'cluster'` missing-column filter skip, `spec.kind !== 'cluster'` numeric-ID guard & distinct `cluster:${id}` pill keys, `Math.min` mild-fade focus opacity clamp in `FilterGpuResources` & `EdgeOverlay`, E2E stability/occlusion/port/clean-tree fixes, fresh `python/dist/pydeepgraph-0.2.0*` build + SHA-256 `widget.js` test, and `v0.2.0` `docs/API.md` behavior notes. | `src/core/LabelOverlay.ts`, `src/core/FilterGpuResources.ts`, `src/core/EdgeOverlay.ts`, `tests/unit/filterAndMosaic.test.ts`, `tests/unit/labelCuller.test.ts`, `tests/network-aesthetics.spec.ts`, `tests/ego-edges.spec.ts`, `tests/picking-layer.spec.ts`, `python/tests/test_pydeepgraph.py`, `docs/API.md`, `logs/2026-12-25_03_WALKTHROUGH_graph_priority2-1-polish-and-disc-budget.md`, `logs/README.md` |

---

## 3. `v0.2.0` Behavior Notes

- **`setFilter` `unselectedOpacity` Default:** Calling `setFilter(...)` without specifying `unselectedOpacity` resets unselected points and static edges to the documented `0` (hard-hide) default rather than inheriting a prior filter's fade opacity.
- **`setEdges(edges, style)` vs. `setEdgeStyle(style)`:** Passing `style` to `setEdges(edges, style)` (and Python `w.set_edges(edges, style=...)`) applies `style` strictly to static background edges (`slot 0`), whereas `setEdgeStyle(style)` updates static edges and propagates shared geometric/layer defaults (`width`, `weightDomain`, `curvature`, `directed`, `animatePulse`, `filterMode`, `layer`, `colorMode`) to hover and click-pinned ego arcs not explicitly overridden via `hoverEdgeStyle`/`setHoverEdgeStyle` or `pinnedEdgeStyle`/`setPinnedEdgeStyle`.

---

## 4. Measured Verification Matrix

- **TypeScript & Consumer `.d.ts`:** `npm run typecheck` + `npm run verify:types` (`bundler` + `nodenext` + downstream `vite build`) + `npm run build:demo` — **PASS**.
- **Bundle & Package Sizes (`408 KiB` raw / `98 KiB` gzip ceiling):**
  - `dist/index.js`: `404.01 kB` (`394.5 KiB` < `408 KiB` raw ceiling) / **`97.92 kB` (`95.62 KiB`) gzip** (`< 98 KiB` / `100.35 kB` gzip ceiling; `0 B` Arrow/Mosaic/DuckDB/`DGE1` weight).
  - `dist/standalone.js`: `843.71 kB` (`823.9 KiB`) raw / `249.09 kB` gzip.
  - `dist/mosaic.js`: `16.30 kB` raw / `4.87 kB` gzip.
  - `python/pydeepgraph/_static/widget.js`: `868.41 kB` (`848.1 KiB`, `0` external imports) / `256.21 kB` gzip.
  - `python/dist/`: `pydeepgraph-0.2.0-py3-none-any.whl` (`305,158 B`) + `pydeepgraph-0.2.0.tar.gz` (`322,767 B`), `0` stale `0.1.0` files, exact `widget.js` byte & SHA-256 parity verified.
- **Node.js Unit Suites (`npm run test:unit`):** **41 / 41 PASS** across 7 suites (`0.61 s`).
- **Python & Marimo (`pytest python/tests -v -W error` + `marimo check`):** **18 / 18 PASS** (`0` skipped, `0` warnings, `7.12 s`) + **3 / 3** `marimo_*.py` notebooks clean.
- **Playwright WebGPU Suites (Intel `xe-lpg`, `--force_low_power_gpu`, `0 MiB` on NVIDIA RTX 5090):**
  - `npm run test:e2e`: **22 / 22 PASS** across all 9 fast specs (`0` Gaia & LMSys reference pixel diffs; `79.21 ms -> 17.28 ms/frame` crowded LMSys zoom-6 discs; `0.583125 === 0.583125` exact disc convergence across all 5 entry paths + empty-space direct jump-back + mid-settle `pointShape`/2s-transition switches with `0` pixel diffs and `0` idle draws over `3,050 ms`; `5 / 5` consecutive 11-ordering repeat passes; `3 / 3` consecutive `picking-layer` occluded passes; `9 -> 9 -> 9 -> 1` cluster pill filter matrix; `postClick` mild-fade clamp `56 === 56` points & `28 === 28` edges).
  - `npm run test:e2e:heavy`: **2 / 2 PASS** on `31.81 GiB` `public/gaia_full.arrowtiles` + `lmsys_d7_proportional_25k.arrowtiles` (`2,018,647` stars rendered, `990,195` lit pixels w/ `0` changed, `396` unique `Z3+` tiles @ `44.02 MiB` VRAM plateau, `6,044,468 === 6,044,468 B` across `5×` swaps, `3,315 === 3,315` buffers & `23 === 23` devices destroyed, `liveDevices === 0, liveBuffers === 0, liveTextures === 0, liveBytes === 0`).
  - Discrete GPU coexistence (`nvidia-smi`): **`0 MiB`** on NVIDIA GeForce RTX 5090 Laptop GPU throughout.
