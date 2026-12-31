# Deepgraph (`deepgraph`)

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/deed.en)

**Deepgraph** is an embeddable, pure-WebGPU billion-point spatial pyramid, embedding, and ego-network visualization engine for streaming out-of-core **`.arrowtiles` (`v0.1` and `v0.2`)** archives over HTTP Range requests, local `File` handles, or custom `CustomRangeSource` transports.

Built directly on plain WebGPU compute and instanced ribbon shaders (`0` Three.js / WebGL dependencies, `0 B` main-thread Arrow parser weight, `~108 kB` gzipped bundler entry), Deepgraph renders multi-million to billion-row datasets—verified end-to-end on **`1,348,176,623` ESA Gaia DR3 stars** (`31.81 GiB` archive; `~0.61–0.73s` cold TTFF over `50 ms / 50 Mbps` WAN, `174.8–178.9 FPS` up to `7.22M` active stars on RTX 5090 / `67.4–179.6 FPS` on Intel `xe-lpg` iGPU), **`2,835,490` LMSys UMAP/NCVis chat embeddings**, and **`16,726`-author / `47,594`-edge arXiv physics co-authorship networks**—with `0.0000%` stationary shimmer, exact sub-tile `32×32` unloaded-row density & colour summaries (`plot.getDensityInfo()`), crisp flat-opaque `'disc'` & `'soft'` density kernels, zero-extra-texture `'below'`-node gradient Bézier connectors, 1-hop `'isolate'` subgraph focus, collision-culled `LabelOverlay` pills, smooth 2-second WGSL axis transitions, and deterministic GPU memory teardown.

> **Scope Note (Out-of-Core Coordinates vs. Force Simulation):** Deepgraph renders node positions from `.arrowtiles` spatial pyramids, precomputed 2D embeddings (UMAP, NCVis, t-SNE, PCA), or declarative chart columns, paired with static overview edges (`<= 100,000` instanced Bézier arcs) and out-of-core 1-hop ego neighborhoods. Browser-resident $O(V + E)$ spring/force-directed layout simulation is intentionally out of scope.

The companion Python + Rust builder, reader, validator, and [`1.35B` hardware crucible benchmark](https://github.com/kai-erlenbusch/arrowtiles/blob/main/docs/BENCHMARK_v011_crucible.md) live in the sibling **[arrowtiles](https://github.com/kai-erlenbusch/arrowtiles)** repository (`pip install arrowtiles`).

---

## Installation & Quick Start

```bash
npm install deepgraph
```

```ts
import { Deepgraph } from 'deepgraph';

const container = document.getElementById('plot')!;
const plot = await Deepgraph.create(container, {
  url: 'https://cdn.example.com/embeddings.arrowtiles',
  fallbackImage: 'https://cdn.example.com/embeddings-preview.png',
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

## Version Compatibility & Format Comparison

### Version Compatibility

| Package | Version | Reads `.arrowtiles` | Writes `.arrowtiles` | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`deepgraph`** (npm) | `0.3.x` | **`0.1` and `0.2`** | — | Density-accurate default look on `0.2` archives with `area` counts, `plot.getDensityInfo()`, `fallbackImage`, and forward-compatible unknown-lane skipping |
| **`deepgraph`** (npm) | `0.1.x` – `0.2.x` | `0.1` only | — | Rejects `0.2` (`required_features: ["lanes"]`) |
| **`pydeepgraph`** (PyPI) | `0.3.x` | **`0.1` and `0.2`** | **`0.2` (default)** or `0.1` | Requires `arrowtiles >= 0.2.0`; auto-builds `0.2` archives with `32×32` `area` counts & sums (isolated cache key from `0.1`) |
| **`pydeepgraph`** (PyPI) | `0.1.x` – `0.2.x` | `0.1` only | `0.1` | Requires `arrowtiles >= 0.1.1` |
| **`arrowtiles`** (PyPI) | `0.2.x` | **`0.1` and `0.2`** | **`0.2` (default)** or `0.1` | Per-column lanes, lossless byte-shuffle / delta-shuffle packing, `groups` counts, and default `32×32` `area` counts & sums |
| **`arrowtiles`** (PyPI) | `0.1.x` | `0.1` only | `0.1` | All columns packed together per tile |

### `.arrowtiles 0.2` Compared With Well-Ordered Parquet

We benchmarked `.arrowtiles 0.2` head-to-head against tuned single-file Parquet layouts ([Cloud-Optimized GeoParquet](https://github.com/Kanahiro/cloud-optimized-geoparquet) coarse-to-fine Hilbert order and whole-tile spatial order, Zstd level 3, `16 kB` Range coalescing, identical worker count and `@uwdata/flechette` / typed-array decoders) over a throttled **`50 ms` RTT, `50 Mbit/s` HTTP/2** link:

| Workload (`50 ms`, `50 Mbit/s` HTTP/2) | `.arrowtiles 0.2` | Tuned Parquet | Time Ratio (`Parquet / 0.2`) | File Size (`0.2` vs Parquet) |
| :--- | ---: | ---: | :---: | :---: |
| **LMSys (`2.84M` rows, `38` columns)** — first picture | `501–505 ms` | **`415 ms`** | `0.93–0.95×` overall | `165.9 MB` vs **`159.0–159.1 MB`** |
| LMSys — switch colour column / median zoom | **`78 ms`** / `272 ms` | `82 ms` / **`269 ms`** | (close; Parquet slightly faster overall) | (includes `0.2` `area` & `groups` summaries) |
| **Gaia (`135M` stars, 9 dense regions)** — first picture | **`207 ms`** | `263 ms` | **`1.15×`** (indexes pre-read) / **`1.42×`** (all index reads counted) | **`2,926 MB`** vs `2,962–2,976 MB` |
| Gaia (`135M` stars) — median deep zoom across 9 landmarks | **`3.00 s`** | `3.69 s` | ~`20%` fewer bytes downloaded per zoom | (includes `32×32` `0.2` light & colour grids) |
| **Full Gaia (`1.35B` stars, `36,931` tiles)** — cold first picture | **`0.61 s`** (`33 kB` root index) | `0.77 s` (`4M`-row groups, `213 kB`) – `1.53 s` (`262k` COGP default, `3.39 MB`) | **`1.27–1.42×`** | — |

**Summary of trade-offs:**
- **Raw streaming speed and file size are close on multi-million-row tables:** On `2.84M`-row wide embedding tables (LMSys), well-ordered Parquet is ~`5–7%` faster overall and opens directly in DuckDB, PyArrow, Polars, and pandas without a dedicated reader.
- **Why Deepgraph uses `.arrowtiles 0.2`:** On `100M–1.35B`-row priority-ordered datasets (such as Gaia), `0.2`'s within-tile `16-bit` coordinates, delta-shuffled priority column, and `33 kB` PMTiles directory hierarchy cut cold startup and deep-zoom transfers by ~`20–30%`. More importantly, `.arrowtiles 0.2` natively stores **per-tile `32×32` unloaded row counts and column sums (`"area"`) plus exact per-tile category counts (`"groups"`)** in the same single file—preventing dark/biassed overview patches when <`1%` of rows are loaded, without losing those summaries whenever a standard Parquet tool rewrites the file.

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

1. **`DatasetSession` & `PMTilesClient`:** Validates `.arrowtiles` `v0.1` and `v0.2` headers (`required_features: ["lanes"]`, forward-compatible unknown-lane skipping), prioritizes `Z = 0..2` Tier-0 Range coalescing ahead of `Z >= 3` deep tiles, appends newly requested column lanes onto resident GPU slots without blinking, and unpacks `(2, 4, 8)`-byte `shuffle` / `delta-shuffle` Zstd Arrow IPC pieces off-main-thread across a Web Worker pool (`@bokuweb/zstd-wasm` + `@uwdata/flechette`, with `256 MiB` Zstd bomb protection and `1D RTO` `BigInt` precision).
2. **`TileGpuStore`:** Manages bounded GPU storage-buffer slots (`512 MiB` default byte cap + `keepColumns` view-switch retention) with LRU eviction (`GPUBuffer.destroy()` on eviction and `plot.destroy()`), Float64 relative-to-center (RTC) coordinate uniforms, and atomic `"area"` subtraction handover.
3. **`ComputeRasterizer`:** Commutative, zero-shimmer `2 × u32` and `4 × u32` (`[R, G, B, W]` linear-flux) atomic WGSL compute splatting across Optical / Default Density (`Mode 0`, live 4-pass GPU `arcsinh` auto-exposure + `32×32` `"area"` unloaded counts/sums + top-tile `1%–99%` numeric colour domains), Categorical/Numeric Points (`Mode 1`, `1,024` levels & 1px SDF `'disc'` glyphs), and Per-Pixel Mean-Field Aggregation (`Mode 2` + `"area"` residual averages), with `plot.getDensityInfo()` runtime accuracy reporting and 2-second WGSL axis transitions.
4. **`PickingLayer`, `EdgeOverlay`, `HighlightOverlay` & `LabelOverlay`:** Sub-millisecond `9×9 CSS px` GPU compute hit-testing, 3-slot (`static`, `pinnedEgo`, `hoverEgo`) 34-vertex `triangle-strip` quadratic Bézier ribbons (`'below'`/`'above'` zero-texture node layering, 48B endpoint gradients, `'isolate'` 1-hop subgraph focus), collision-culled `LabelOverlay` pills, compressed-tile LRU row decoding (`decode_row`), and opt-in async `resolveRowAttributes` sidecar enrichment.

---

## Sibling & Ecosystem Projects

- **[arrowtiles](https://github.com/kai-erlenbusch/arrowtiles)** (`pip install arrowtiles`): DuckDB + Rust (`PyO3`) `.arrowtiles` (`v0.1` & `v0.2`) spatial pyramid builder, reader, validator, and format specification (`docs/SPEC.md`).
- **Python / Marimo & Jupyter Widget ([`python/`](python/)):** `pydeepgraph` (`pip install pydeepgraph`) — zero-copy `mmap` HTTP `206` / `<= 512 KiB` `CommRangeSource` `anywidget` that auto-builds `.arrowtiles 0.2` archives with `32×32` `area` counts & sums from DataFrames/Parquet, paired with `row_id`-sorted Parquet sidecar enrichment, SQL `row_id` bitmasks, `DGE1` binary `static_edges`, and `< 5 ms` co-sorted Parquet CSR 1-hop ego-network arcs.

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
