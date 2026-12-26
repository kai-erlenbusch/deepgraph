# Deepgraph (`deepgraph`)

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/deed.en)

**Deepgraph** is an embeddable, pure-WebGPU billion-point spatial pyramid, embedding, and ego-network visualization engine for streaming out-of-core **`.arrowtiles` (`v0.1`)** archives over HTTP Range requests, local `File` handles, or custom `CustomRangeSource` transports.

Built directly on plain WebGPU compute and instanced ribbon shaders (`0` Three.js / WebGL dependencies, `0 B` main-thread Arrow parser weight, `~97 kB` gzipped bundler entry), Deepgraph renders multi-million to billion-row datasets—verified end-to-end on **`1,348,176,623` ESA Gaia DR3 stars** (`31.81 GiB` archive; `~0.69–0.73s` cold TTFF over `50 ms / 50 Mbps` WAN, `174.8–178.9 FPS` up to `7.22M` active stars on RTX 5090 / `67.4–179.6 FPS` on Intel `xe-lpg` iGPU), **`2,835,490` LMSys UMAP/NCVis chat embeddings**, and **`16,726`-author / `47,594`-edge arXiv physics co-authorship networks**—with `0.0000%` stationary shimmer, crisp flat-opaque `'disc'` & `'soft'` density kernels, zero-extra-texture `'below'`-node gradient Bézier connectors, 1-hop `'isolate'` subgraph focus, collision-culled `LabelOverlay` pills, smooth 2-second WGSL axis transitions, and deterministic GPU memory teardown.

> **Scope Note (Out-of-Core Coordinates vs. Force Simulation):** Deepgraph renders node positions from `.arrowtiles` spatial pyramids, precomputed 2D embeddings (UMAP, NCVis, t-SNE, PCA), or declarative chart columns, paired with static overview edges (`<= 100,000` instanced Bézier arcs) and out-of-core 1-hop ego neighborhoods. Browser-resident $O(V + E)$ spring/force-directed layout simulation is intentionally out of scope.

The companion Python + Rust builder, reader, validator, and [`1.35B` hardware crucible benchmark](https://github.com/kai-erlenbusch/arrowtiles/blob/main/docs/BENCHMARK_v011_crucible.md) live in the sibling **[arrowtiles](https://github.com/kai-erlenbusch/arrowtiles)** repository (`pip install arrowtiles`).

---

## Installation & Quick Start

```bash
npm install deepgraph
```

```ts
import { Deepgraph } from 'deepgraph';

if (!Deepgraph.isSupported()) {
  throw new Error('WebGPU is required');
}

const container = document.getElementById('plot')!;
const plot = await Deepgraph.create(container, {
  url: 'https://cdn.example.com/embeddings.arrowtiles',
  encoding: {
    color: { field: 'model', scale: 'viridis' },
    size: { field: 'num_of_tokens', domain: [0, 4096], range: [0.5, 3.0] },
    aggregation: 'points',
  },
});

plot.on('click', (hit) => {
  if (hit) console.log('Selected row:', hit.rowId, hit.attributes);
});
```

For zero-build `<script type="module">` HTML pages, import `deepgraph/standalone` (see [`examples/embed.html`](examples/embed.html)). For linked DuckDB / Mosaic cross-filtering, import `deepgraph/mosaic` (full reference in [`docs/API.md`](docs/API.md)).

### Python (`pydeepgraph`) for Marimo & Jupyter

```bash
pip install pydeepgraph
```

```python
import marimo as mo
import pydeepgraph as dg

# Optional one-time co-sorted Parquet CSR build (`ROW_GROUP_SIZE=8,192`, `< 5 ms` hover reads)
dg.build_canonical_edges_parquet(
    "raw_edges.parquet",
    "csr_edges.parquet",
    nodes="conversations.parquet",
    x_column="x",
    y_column="y",
)

scatter = mo.ui.anywidget(
    dg.plot(
        "embeddings.arrowtiles",
        x="x",
        y="y",
        color="model",
        sidecar="conversations.parquet",
        edges="csr_edges.parquet",      # or "2d_euclidean_knn"
        static_edges="bridges.parquet", # optional <= 100k `DGE1` binary overview arcs
    )
)
```

Launch the reactive Marimo showcases locally (arXiv physics co-authorship network & LMSys `UMAP ↔ NCVis` embedding atlas):

```bash
marimo run python/examples/marimo_research_network.py
marimo run python/examples/marimo_lmsys_mosaic.py
```

---

## Local Development & Demo App

### Prerequisites
- Node.js 22.6+ (Node.js 20+ for library/demo builds; Node.js 22.6+ for `npm run test:unit` native TypeScript stripping)
- A WebGPU-capable browser (Chrome 113+, Edge 113+, Safari 18+, or Firefox Nightly)

```bash
git clone https://github.com/kai-erlenbusch/deepgraph.git
cd deepgraph
npm install

# Launch interactive demo app on http://127.0.0.1:5173
npm run dev

# Build library bundles (dist/index.js + dist/standalone.js + .d.ts) and verify consumer types
npm run build:lib
npm run verify:types

# Run Node.js unit tests (worker IPC codec, 1D RTO & ViewState) + fast WebGPU Playwright E2E suite
npm run test:unit
npm run test:e2e
```

> **Note on Sample Archives for Local E2E Tests:** `npm run test:e2e` streams `< 5 MiB` `.arrowtiles` fixtures from the sibling `../arrowtiles/samples/` directory (generated via `python scripts/build_samples.py` in `arrowtiles`). The heavy 5-gate VRAM & LRU stress suite (`npm run test:e2e:heavy`) additionally expects local `public/gaia_full.arrowtiles` and `../arrowtiles/samples/lmsys_d7_proportional_25k.arrowtiles`.

For contributor architecture rules and WebGPU/packaging invariants, see [`AGENTS.md`](AGENTS.md) and [`docs/API.md`](docs/API.md).

---

## Dataset Showcases

### ESA Gaia DR3 Sky Catalogue
- **Scale:** `1,348,176,623` local Gaia DR3 stars (`31.81 GiB` `.arrowtiles` `v0.1` archive; designed for the full `1.8B` survey) streamed via HTTP Range requests
- **Visual Channels:** Galactic Hammer coordinates, reversed `[21.0, 0.0]` `phot_g_mean_mag` magnitude sizing with opt-in `zoomReveal`, additive `R16 / G16 / B16` custom-stop optical colour synthesis, GSP-Phot `teff_gspphot` & `radial_velocity` mean-field maps, and 2-second Apparent Color–Magnitude Diagram transitions

![Gaia Performance 1](assets/performance_1.png)
![Gaia Performance 2](assets/performance_2.png)
![Gaia Performance 3](assets/performance_3.png)

### LMSys Chat Conversations (UMAP & NCVis Embeddings + Ego-Graph)
- **Scale:** 2,835,490 conversations across 38 source columns
- **Visual Channels:** UMAP `(x_umap, y_umap)` <-> NCVis `(x_ncvis, y_ncvis)` 2-second GPU layout morphs, multi-turn `conversation_id` trajectories, `3,500` cross-manifold tear bridges (`DGE1` binary stream), categorical `model` / `clusters_28` dictionaries, and `< 1.2 ms` out-of-core Parquet CSR hover lookups

![LMSys Performance](assets/performance_4.png)

---

## Architecture Overview

```mermaid
flowchart LR
    A[".arrowtiles Archive (HTTP Range / File)"] --> B["PMTilesClient + Worker Pool (Zstd WASM + Arrow IPC)"]
    B --> C["TileGpuStore (Bounded LRU Slot GPUBuffers)"]
    C --> D["ComputeRasterizer (WGSL Atomic Accum + Resolve)"]
    C --> E["PickingLayer (9x9 CSS px GPU Compute Pick)"]
    D --> F["WebGPU Swapchain + HighlightOverlay"]
    E --> F
```

1. **`DatasetSession` & `PMTilesClient`:** Validates `.arrowtiles` `v0.1` headers (`0.x` minor-version & `required_features` gates), prefetches PMTiles leaf directories, and decodes Zstd-compressed Arrow IPC tiles off-main-thread across a Web Worker pool (`@bokuweb/zstd-wasm` + `@uwdata/flechette`, with `256 MiB` Zstd bomb protection and `1D RTO` `BigInt` precision).
2. **`TileGpuStore`:** Manages bounded GPU storage-buffer slots with LRU eviction (`GPUBuffer.destroy()` on eviction and `plot.destroy()`) and Float64 relative-to-center (RTC) coordinate uniforms.
3. **`ComputeRasterizer`:** Commutative, zero-shimmer `2 × u32` atomic WGSL compute splatting across Optical (`Mode 0`, `R16/G16/B16`), Categorical/Numeric Points (`Mode 1`, `1,024` levels), and Per-Pixel Mean-Field Aggregation (`Mode 2`), with `'turbo'` and `CustomColorStops` (`2..16` `0xRRGGBB` stops) and 2-second WGSL axis transitions.
4. **`PickingLayer`, `EdgeOverlay` & `HighlightOverlay`:** Sub-millisecond `9×9 CSS px` GPU compute hit-testing with priority-aware tie-breaking, 3-slot (`static`, `pinnedEgo`, `hoverEgo`) 34-vertex `triangle-strip` quadratic Bézier ribbons with `@binding(1)` 180 FPS brush/lasso cross-filtering (`0` storage buffers), 64-slot neighbor rings with click-to-hop navigation, compressed-tile LRU row decoding (`decode_row`), and opt-in async `resolveRowAttributes` sidecar enrichment.

---

## Sibling & Ecosystem Projects

- **[arrowtiles](https://github.com/kai-erlenbusch/arrowtiles)** (`pip install arrowtiles`): DuckDB + Rust (`PyO3`) `.arrowtiles` `v0.1` spatial pyramid builder, reader, validator, and format specification (`docs/SPEC.md`).
- **Python / Marimo & Jupyter Widget ([`python/`](python/)):** `pydeepgraph` (`pip install pydeepgraph`) — zero-copy `mmap` HTTP `206` / `<= 512 KiB` `CommRangeSource` `anywidget` with `row_id`-sorted Parquet sidecar enrichment, SQL `row_id` bitmasks, `DGE1` binary `static_edges`, and `< 5 ms` co-sorted Parquet CSR 1-hop ego-network arcs.

---

## Citing

If you use Deepgraph in academic or scientific work, please cite:

> Erlenbusch, K. (2026). *Deepgraph: WebGPU Billion-Point Spatial Pyramid, Embedding, and Ego-Network Visualization Engine* [Computer software]. https://github.com/kai-erlenbusch/deepgraph

## Licensing

Deepgraph is available free of charge for non-commercial use under the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.en) public license (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

If you're planning to use Deepgraph commercially (including SaaS products, paid applications, consulting deliverables, or internal business tools at for-profit organizations), reach out to [erlenbusch@uchicago.edu](mailto:erlenbusch@uchicago.edu) for a commercial license.

### Data Attribution
- **ESA Gaia DR3:** Gaia data © ESA/Gaia/DPAC (attribution required).
- **LMSys-Chat-1M:** Subject to its upstream dataset terms and is not redistributed in this repository.
- **arXiv Condensed-Matter Collaboration Network (`cond-mat-1999`):** Compiled by M. E. J. Newman, *Proc. Natl. Acad. Sci. USA* **98**(2), 404–409 (2001), `arXiv:cond-mat/0007214`.
