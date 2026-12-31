# `pydeepgraph` — WebGPU Billion-Point Pyramid, Embedding & Ego-Network Widget for Python, DuckDB & Marimo

`pydeepgraph` brings [`deepgraph`](https://github.com/kai-erlenbusch/deepgraph)'s pure-WebGPU `.arrowtiles` spatial pyramid, embedding, and ego-network engine into **Marimo**, **JupyterLab**, **VS Code Notebooks**, and **Google Colab** via [`anywidget`](https://anywidget.dev/).

> **Scope Note:** `pydeepgraph` renders coordinates from `.arrowtiles` spatial pyramids, precomputed 2D embeddings (UMAP, NCVis, t-SNE, PCA), or chart axes, paired with static overview edges (`<= 100,000` `DGE1` binary Bézier arcs) and `< 5 ms` out-of-core Parquet CSR 1-hop ego neighborhoods. Browser-resident $O(V + E)$ force-directed spring simulation is intentionally out of scope.

## Quick Start

```python
import pydeepgraph as dg

# 1. Stream an existing .arrowtiles (0.1 or 0.2) archive directly from NVMe or HTTPS (0 B copied into RAM)
w = dg.plot("lmsys.arrowtiles", color="model")

# 2. Or pass any Polars / Pandas / PyArrow / DuckDB relation (auto-built as .arrowtiles 0.2 with 32x32 area counts & sums)
w = dg.plot(df, x="umap_x", y="umap_y", color="cluster", edges="2d_euclidean_knn")

# 3. Pre-index multi-million-edge graphs into co-sorted Parquet CSR (`ROW_GROUP_SIZE=8,192`)
#    for `< 5 ms` row-group zonemap hover lookups (`0` RAM-resident graph, `0` nodes.parquet hover reads):
dg.build_canonical_edges_parquet(
    raw_edges_df,
    "edges_csr.parquet",
    nodes="nodes_sorted.parquet",
    x_column="x",
    y_column="y",
)
```

### Reactive Marimo Integration (`mo.ui.anywidget`)

```python
import marimo as mo
import pydeepgraph as dg

view = mo.ui.anywidget(
    dg.plot(
        "lmsys_full_v01.arrowtiles",
        x="x",
        y="y",
        point_shape="disc",
        max_disc_pixels=12_000_000,
        background_color="#121621",
        sidecar="nodes_sorted.parquet",
        edges="edges_csr.parquet",
        static_edges="overview_bridges.parquet",  # chunked <= 512 KiB `DGE1` binary stream
        edge_style={"layer": "below", "colorMode": "gradient", "lengthFade": [40, 240]},
        hover_edge_style={"opacity": 0.85, "animatePulse": True},
        pinned_edge_style={"width": [1.5, 3.2], "colorHex": 0xFBBF24},
        ego_focus_mode="isolate",
        labels=cluster_labels_df,
        label_style={"maxVisible": 26, "labelField": "name"},
        interaction_mode="brush",
    )
)
view
```

Downstream cells react strictly on committed selections (`click`, `brush-end`, `lasso-end`, `clear`) via server-validated `view.value["selection_sql"]`, `view.widget.query_selected()`, `view.widget.query_clicked_neighbors()`, `view.value["selected_row_ids"]`, and `view.value["clicked_row"]`.

## Version Compatibility

| `pydeepgraph` | `arrowtiles` | `deepgraph` (bundled widget) | Reads `.arrowtiles` | Auto-builds `.arrowtiles` |
| :---: | :---: | :---: | :---: | :---: |
| **`0.3.x`** | `>= 0.2.0` | `0.3.x` | **`0.1` and `0.2`** | **`0.2` with `32×32` `area` counts & sums** (separate cache key from `0.1`) |
| `0.1.x` – `0.2.x` | `>= 0.1.1` | `0.1.x` – `0.2.x` | `0.1` only | `0.1` |

## License

Copyright (c) 2026 Kai Erlenbusch. Licensed under **CC BY-NC 4.0** (`LICENSE`) for non-commercial use; commercial licensing inquiries: `erlenbusch@uchicago.edu`.
