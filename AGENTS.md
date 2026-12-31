# AGENTS.md — Deepgraph (`deepgraph`)

Engineering context, architectural invariants, and verification commands for AI coding agents working in **Deepgraph**.

---

## 1. Repository Scope & Sibling Boundary

- **This repository (`deepgraph`):** Pure-WebGPU billion-point and graph visualization library (`npm install deepgraph`), optional Mosaic cross-filter adapter (`deepgraph/mosaic`), Python `anywidget` package (`python/` -> `pip install pydeepgraph`), and standalone demo application.
  - Target GitHub repository: `https://github.com/kai-erlenbusch/deepgraph`
- **Sibling repository (`arrowtiles`):** Python + Rust (`PyO3`) `.arrowtiles` `v0.1` spatial pyramid builder, reference reader, validator, and wire-format specification (`docs/SPEC.md`).
  - Located locally at `../arrowtiles` (or `../duckdb-arrowtiles` prior to local folder rename).
  - Target GitHub repository: `https://github.com/kai-erlenbusch/arrowtiles`
- If a task modifies `.arrowtiles` archive generation, schema/metadata encoding, or `SPEC.md`, work in the sibling `arrowtiles` repository.

---

## 2. Clean-Room & Dual-Licensing Rule (`CC-BY-NC-4.0` + Commercial)

- Deepgraph is copyrighted by **Kai Erlenbusch** (`NOTICE`) and distributed under **CC BY-NC 4.0** (`LICENSE`) for non-commercial use, with separate commercial licensing via `erlenbusch@uchicago.edu`.
- **NEVER** read, inspect, port, or copy code from third-party `CC BY-NC-SA 4.0` or copyleft repositories (`deepscatter`, `deepscatter-source`, `Quadfeather`, `gaia-deepscatter-study`). All shaders, picking algorithms, and streaming structures must remain 100% original clean-room implementations (using only permissive `MIT` / `Apache-2.0` / `BSD`-compatible runtime dependencies) so Kai Erlenbusch retains sole copyright ownership and unrestricted commercial licensing rights.
- Do **not** prepend custom headers inside `LICENSE` (which must remain verbatim `CC BY-NC 4.0` text) and do **not** add per-file license headers unless explicitly requested; root `LICENSE` and `NOTICE` are sufficient.

---

## 3. Source Layout & Strict Library Isolation

```text
src/
├── index.ts                 # Public library entry (`export { Deepgraph }` + public TS types ONLY)
├── mosaic.ts                # Optional `deepgraph/mosaic` Vega-Lite / Mosaic coordinator client
├── PMTilesClient.ts         # HTTP Range / File / CustomRangeSource PMTiles v3 client & worker pool
├── pmtiles/
│   ├── rangeTransport.ts    # Two-tier (`Z<=2` / `Z>=3`) Range coalescer, `FastFetchSource` & `AbortSignal` ref-counting
│   ├── areaGridSync.ts      # Progressive `.arrowtiles v0.2` `"area"` grid streaming, backoff/self-heal & subtraction sync
│   └── rowQueryAndFilter.ts # Off-main-thread `row_id` indexing, bitmask filters, `"groups"` counts, quantiles & row picks
├── pmtiles.worker.ts        # Off-main-thread Zstd WASM (`@bokuweb/zstd-wasm`) + `@uwdata/flechette` worker
├── workerCodec.ts           # Explicit barrel re-exporting pure worker IPC, catalog, selection & `"area"` codecs
├── worker/
│   ├── ipcUnpack.ts         # Zstd frame-header/checksum guard, `(2,4,8) × (shuffle, delta-shuffle)` unpack & IPC parsing
│   ├── archiveCatalog.ts    # `.arrowtiles` `v0.1`/`v0.2` metadata & lane catalog validation (skipping unknown lane kinds)
│   ├── tileColumns.ts       # Arrow IPC column/row extraction, 1D RTO `Float32` shifts & top-tile `1%–99%` quantiles
│   ├── rowSelection.ts      # `u32`/`u64` `row_id` indexing, `32 KiB` slot bitmasks, `"groups"` counts & spatial brush/lasso query
│   └── areaGrids.ts         # `32×32` `"area"` quadtree region walker & `Float64` loaded-row subtraction (`Mode 2` & `Mode 0`)
├── edgeBinaryCodec.ts       # 8B-aligned `DGE1` binary static-edge codec (`widget_entry.ts`, `0 B` in `dist/index.js`)
├── core/
│   ├── Renderer.ts          # Plain-WebGPU adapter/device/swapchain, Camera2D & pointer/wheel input
│   ├── TileGpuStore.ts      # Bounded LRU GPU storage-buffer slots + Float64 RTC coordinate uniforms
│   ├── ComputeRasterizer.ts # Commutative 2×u32 / 4×u32 atomic WGSL compute rasterizer + 2-subpass context dimming
│   ├── rasterizerShaders.ts # Point-splat, `"area"`-splat & full-screen resolve WGSL shaders (`Mode 0`/`1`/`2`)
│   ├── rasterizerAutoExposureShader.ts # 4-pass GPU log-luminance histogram & `arcsinh` auto-exposure WGSL compute shader
│   ├── areaDensityPlan.ts   # Shared `"area"` summary eligibility, neutral-colour detection & `DensityInfo` classifier
│   ├── FilterGpuResources.ts# GPU brush/64-vertex lasso uniforms & 32 KiB per-slot `row_id` bitmasks
│   ├── SelectionOverlay.ts  # Plain-WebGPU interactive 2D brush & freehand lasso overlay
│   ├── EdgeOverlay.ts       # Instanced quadratic Bézier graph & 1-hop ego-arc WebGPU pass
│   ├── PickingLayer.ts      # 9×9 CSS px GPU compute hit-testing (<= 8 storage buffers/stage)
│   ├── HighlightOverlay.ts  # Plain-WebGPU hover & selection ring pass
│   └── LabelOverlay.ts      # Zero-mutation 0×0-anchored collision-culled pill label overlay
├── lib/
│   ├── ViewerLayer.ts       # Public `Deepgraph` facade (`create`, `isSupported`, plot lifecycle)
│   ├── viewerHelpers.ts     # Interactive brush/lasso drag, filter/label probing & async hit/ego-edge helpers
│   ├── DatasetSession.ts    # `.arrowtiles` `v0.1`/`v0.2` session lifecycle, lane streaming & top-tile quantiles
│   ├── ViewState.ts         # Declarative channel encoding, default `v0.2` density look, presets & 2s axis transitions
│   ├── RenderLoop.ts        # rAF frame loop (draws only on change; state changes outside it must call `markDirty()`) & library-owned GPU/CPU byte telemetry
│   ├── diagnostics.ts       # `@internal` symbol hook for Playwright tests (stripped from `.d.ts`)
│   └── types.ts             # Public TypeScript interfaces
└── widget/
    └── widget_entry.ts      # Self-contained `anywidget` ESM entry bundled into `pydeepgraph/_static/widget.js`
apps/gaia/                   # Gaia demo app (`index.html`): `main.ts`, `ControlsPanel.ts`, `gaiaPreset.ts` (real measured columns only)
python/
├── pydeepgraph/             # `pydeepgraph` Python package (`widget.py`, `_http_range.py`, `_ingest.py`, `_edges.py`)
├── examples/                # Reactive Marimo showcases (`marimo_lmsys_mosaic.py`, `marimo_research_network.py`, `marimo_gaia_1_35b.py`)
└── tests/                   # `pytest` protocol, ingest, HTTP 206 & RDP lasso parity tests
```

### Mandatory Library Boundaries
1. **Zero Demo Leakage in Library Code:** Files under `src/index.ts`, `src/lib/*`, `src/core/*`, `src/PMTilesClient.ts`, `src/pmtiles/*`, `src/pmtiles.worker.ts`, `src/workerCodec.ts`, `src/worker/*`, and `src/edgeBinaryCodec.ts` **MUST NOT** import `lil-gui`, `apps/*` or `tests/*`, read `window.location`, mutate DOM elements outside the host `container` passed to `Deepgraph.create(...)`, or monkey-patch WebGPU prototypes (`window.__gpuStats`).
2. **Zero Three.js / WebGL:** All rendering runs through plain WebGPU (`ComputeRasterizer` + `HighlightOverlay`). Do not introduce Three.js or WebGL dependencies.
3. **No Main-Thread $O(N)$ Data Loops:** Tile decompression, Arrow IPC column extraction, and per-row pick decoding happen inside `pmtiles.worker.ts` or WGSL compute shaders.

---

## 4. WebGPU, Shader & Packaging Invariants

1. **Zero-Shimmer Commutative Accumulation (`ComputeRasterizer.ts`):**
   - Optical (`Mode 0`), Categorical/Numeric Points (`Mode 1`), and Mean-Field Aggregation (`Mode 2`) accumulate into `2 × u32` per-pixel storage buffers using order-independent `atomicAdd` operations so stationary frames exhibit `0.0000%` pixel shimmer.
2. **Universal WebGPU Storage-Buffer Limit (`PickingLayer.ts`):**
   - Keep `PickingLayer` compute pipelines at **`<= 8` storage buffers per shader stage** (`1` dynamic uniform buffer + `8` storage buffers) so picking works on baseline WebGPU adapters without elevated limits.
3. **Deterministic GPU Memory Teardown:**
   - Every `GPUBuffer` allocated by `TileGpuStore`, `ComputeRasterizer`, `PickingLayer`, and `HighlightOverlay` must be explicitly `.destroy()`ed upon LRU eviction and `plot.destroy()`, followed by `context.unconfigure()` and `device.destroy()` (`liveDevices === 0`, `liveBytes === 0`).
4. **Dual Library Build & Self-Contained Worker (`npm run build:lib`):**
   - `dist/index.js` (`"."` export) externalizes runtime packages (`pmtiles`, `p-queue`, `fflate`, `@uwdata/flechette`, `@bokuweb/zstd-wasm`) with `0 B` main-thread Arrow parser weight, and emits a self-contained `dist/assets/pmtiles.worker-*.js` (`0` bare specifiers, inlined `data:application/wasm;base64,...` `zstd.wasm`).
   - `dist/standalone.js` (`"./standalone"` export) bundles all runtime dependencies AND inlines the worker as a cached `Blob` URL (`URL.createObjectURL`) for single-file `<script type="module">`, `blob:`, and `anywidget` embeds (`examples/embed.html`). Always run `npm run verify:types` after build changes.

---

## 5. Build, Verification & GPU Coexistence Commands

```bash
npm run typecheck        # Strict TypeScript check (`tsc --noEmit` + `tsconfig.unit.json`)
npm run build:lib        # Build `dist/index.js`, `dist/standalone.js`, `dist/mosaic.js`, worker & `.d.ts`
npm run build:widget     # Build self-contained `python/pydeepgraph/_static/widget.js` & sync license files
npm run verify:types     # External `tsc` (`bundler` + `nodenext`) + real downstream `vite build`
npm run test:unit        # Node.js (`node:test`) worker IPC codec, filter/Mosaic & ViewState unit tests
npm run build:demo       # Build standalone demo app into `dist-demo/`
npm run test:e2e         # Fast Playwright E2E suite (< 5 MiB samples + live Marimo WebGPU spec)
npm run test:e2e:heavy   # Heavy 5-gate VRAM/LRU suite (requires local `public/gaia_full.arrowtiles` + `25k` sample)
```

- **Sample Archives for Local `test:e2e`:** Vite's range server (`vite.config.ts`) resolves `/samples/*.arrowtiles` from `../arrowtiles/samples/` (falling back to `../duckdb-arrowtiles/samples/`). Generate them from the sibling `arrowtiles` repo via `python scripts/build_samples.py` if missing.
- **Discrete GPU Coexistence:** Playwright uses `--force_low_power_gpu` (`playwright.config.ts`) and `powerPreference: 'low-power'` so automated browser tests run on the integrated GPU without contending with discrete CUDA/ML workloads.
- **Prove-It-Works Runtime Gate:** Static checks (`tsc`, `marimo check`, `pytest` mocks) are never sufficient on their own for WebGPU shaders, `ViewState` transitions, or `anywidget` UI paths; verify every rendering, picking, or widget behavior live in Playwright (`npm run test:e2e`) on real `.arrowtiles` fixtures before sign-off.
- **Zero-Context Goldfish Pre-Release Audit:** Prior to cutting release tags (`v*` / `pydeepgraph-v*`), run an isolated fresh-context `research` subagent review over `git diff` against `AGENTS.md` invariants and untrusted-input boundaries.
- **Release Gate:** Do **not** run `git push` or `npm publish` unless explicitly instructed by the repository owner.

---

## 6. Engineering, Research & Audit Logs (`logs/`)

Persist substantive `RESEARCH`, read-only `AUDIT`, approved `PLAN`, locked `ADR`, and post-execution `WALKTHROUGH` documents in `logs/` following [`logs/README.md`](logs/README.md) (`YYYY-MM-DD_<seq>_<TYPE>_<scope>_<topic-slug>.md` with YAML frontmatter, indexed chronologically in `logs/README.md`). Never commit credentials, `.env` values, or raw binary drill artifacts (`logs/assets/`, `logs/old/`, `logs/oct/` remain gitignored).
