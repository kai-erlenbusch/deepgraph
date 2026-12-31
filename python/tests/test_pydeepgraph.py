from __future__ import annotations

import datetime
import decimal
import hashlib
import json
import subprocess
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import arrowtiles
import duckdb
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import pydeepgraph as dg
from pydeepgraph import (
    COMM_CHUNK_BYTES,
    DeepgraphWidget,
    LocalRangeDaemon,
    build_canonical_edges_parquet,
    build_lasso_sql,
    plot,
    resolve_dataset_input,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_lmsys_sample(tmp_path: Path) -> Path:
    candidates = [
        REPO_ROOT.parent / "arrowtiles" / "samples" / "lmsys_sample.arrowtiles",
        REPO_ROOT.parent / "duckdb-arrowtiles" / "samples" / "lmsys_sample.arrowtiles",
    ]
    for c in candidates:
        if c.is_file():
            return c
    stub = tmp_path / "stub_sample.arrowtiles"
    stub.write_bytes(b"PMTiles\x03" + b"\x00" * 248)
    return stub


def _dispatch_custom_msg(widget: DeepgraphWidget, content: dict[str, Any]) -> None:
    """Exercise the full ipywidgets `_handle_msg` -> `_handle_custom_msg` -> `on_msg` chain."""
    widget._handle_msg(
        {
            "content": {"data": {"method": "custom", "content": content}},
            "buffers": [],
        }
    )


def _dispatch_state_update(widget: DeepgraphWidget, state_patch: dict[str, Any]) -> None:
    """Simulate a raw frontend `ModelUpdate` WebSocket state message."""
    widget._handle_msg(
        {
            "content": {
                "data": {
                    "method": "update",
                    "state": state_patch,
                    "buffer_paths": [],
                }
            },
            "buffers": [],
        }
    )


def _capture_sends(widget: DeepgraphWidget) -> list[tuple[dict[str, Any], list[bytes]]]:
    captured: list[tuple[dict[str, Any], list[bytes]]] = []

    def fake_send(content: dict[str, Any], buffers: list[Any] | None = None) -> None:
        raw_bufs = [bytes(b) for b in (buffers or [])]
        captured.append((content, raw_bufs))

    widget.send = fake_send  # type: ignore[method-assign]
    return captured


def test_static_widget_bundle_present_and_self_contained() -> None:
    bundle = Path(dg.__file__).parent / "_static" / "widget.js"
    assert bundle.is_file()
    size = bundle.stat().st_size
    assert 100_000 < size < 1_200_000
    text = bundle.read_text(encoding="utf-8")
    assert "render" in text
    for line in text.splitlines():
        stripped = line.strip()
        assert not stripped.startswith("import "), f"Unexpected external import: {stripped[:120]}"


def test_content_hashed_ingest_row_order_sensitivity_and_lru(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(42)
    n = 400
    pl_df = pl.DataFrame(
        {
            "x": rng.normal(0.0, 10.0, size=n),
            "y": rng.normal(0.0, 10.0, size=n),
            "category": ["alpha" if i % 2 == 0 else "beta" for i in range(n)],
            "score": rng.uniform(0.0, 1.0, size=n),
        }
    )

    # 1. Polars DataFrame build
    res1 = resolve_dataset_input(
        pl_df,
        x="x",
        y="y",
        categorical_columns=["category"],
        cache_dir=cache_dir,
    )
    assert res1.source_mode == "local_archive"
    assert res1.archive_path is not None and res1.archive_path.is_file()
    assert res1.sidecar is not None
    assert "row_id" in res1.sidecar.columns
    row0_x = res1.sidecar.lookup_row(0)["x"]
    res1.sidecar.close()

    # 2. Equivalent Pandas DataFrame hits exact content-addressed cache!
    pd_df = pl_df.to_pandas()
    res2 = resolve_dataset_input(
        pd_df,
        x="x",
        y="y",
        categorical_columns=["category"],
        cache_dir=cache_dir,
    )
    assert res2.archive_path == res1.archive_path
    res2.sidecar.close()  # type: ignore[union-attr]

    # 3. Reversed DataFrame without `row_id` MUST NOT collide in cache (`I1`)!
    pl_rev = pl_df.reverse()
    res_rev = resolve_dataset_input(
        pl_rev,
        x="x",
        y="y",
        categorical_columns=["category"],
        cache_dir=cache_dir,
    )
    assert res_rev.archive_path != res1.archive_path
    assert res_rev.sidecar is not None
    assert res_rev.sidecar.lookup_row(0)["x"] != pytest.approx(row0_x)
    res_rev.sidecar.close()

    # 4. Mutating a SINGLE scalar value with identical shape/schema produces a NEW digest
    pd_mut = pd_df.copy()
    pd_mut.loc[17, "score"] = float(pd_mut.loc[17, "score"]) + 0.123456
    res3 = resolve_dataset_input(
        pd_mut,
        x="x",
        y="y",
        categorical_columns=["category"],
        cache_dir=cache_dir,
    )
    assert res3.archive_path != res1.archive_path
    res3.sidecar.close()  # type: ignore[union-attr]

    # 5. PyArrow Table & DuckDB relation & Parquet path match content hash
    pa_tbl = pa.Table.from_pandas(pd_df, preserve_index=False)
    pq_file = tmp_path / "pts.parquet"
    pq.write_table(pa_tbl, pq_file)

    con = duckdb.connect(":memory:")
    con.register("t_arrow", pa_tbl)
    rel = con.sql("SELECT * FROM t_arrow")
    res_duck = resolve_dataset_input(
        rel,
        x="x",
        y="y",
        categorical_columns=["category"],
        cache_dir=cache_dir,
    )
    assert res_duck.archive_path == res1.archive_path
    res_duck.sidecar.close()  # type: ignore[union-attr]
    con.close()

    res_pq = resolve_dataset_input(
        pq_file,
        x="x",
        y="y",
        categorical_columns=["category"],
        cache_dir=cache_dir,
    )
    assert res_pq.archive_path == res1.archive_path
    res_pq.sidecar.close()  # type: ignore[union-attr]

    # 6. LRU cache eviction counts BOTH `.arrowtiles` and paired `.parquet` sidecar (`I5`)
    pd_mut2 = pd_df.copy()
    pd_mut2.loc[0, "x"] = 9999.0
    res_evict = resolve_dataset_input(
        pd_mut2,
        x="x",
        y="y",
        categorical_columns=["category"],
        cache_dir=cache_dir,
        max_cache_bytes=1,
    )
    res_evict.sidecar.close()  # type: ignore[union-attr]
    assert len(list(cache_dir.glob("*.arrowtiles"))) <= 1
    assert len(list(cache_dir.glob("*.parquet"))) <= 1


def test_d7a_cold_text_autodrop_and_sidecar_retention(tmp_path: Path) -> None:
    """Verifies `B3` & Part 5 `v0.2` default ingest: high-cardinality free-text columns (> 4,096 distinct)
    are auto-dropped via `D7a`, default builds write `.arrowtiles` `0.2` with `area` counts & sums,
    and `0.2` cache filenames never collide with `0.1` cache filenames in the same `cache_dir`."""
    rng = np.random.default_rng(7)
    n = 6_000
    df = pl.DataFrame(
        {
            "umap_x": rng.uniform(-5.0, 5.0, size=n),
            "umap_y": rng.uniform(-5.0, 5.0, size=n),
            "cluster": [f"c_{i % 5}" for i in range(n)],
            "score": rng.uniform(0.0, 100.0, size=n),
            "prompt_text": [f"Unique long user prompt #{i}: " + ("token " * 12) for i in range(n)],
        }
    )
    shared_cache = tmp_path / "d7a_cache"
    res = resolve_dataset_input(df, x="umap_x", y="umap_y", cache_dir=shared_cache)
    res_v01 = resolve_dataset_input(
        df, x="umap_x", y="umap_y", format_version="0.1", cache_dir=shared_cache
    )
    res_no_area = resolve_dataset_input(
        df, x="umap_x", y="umap_y", area="none", cache_dir=shared_cache
    )
    try:
        assert res.archive_path is not None
        assert res_v01.archive_path is not None
        assert res_no_area.archive_path is not None
        # Cache digests must never collide across format 0.2 (default), format 0.1, and area="none":
        assert len({res.archive_path, res_v01.archive_path, res_no_area.archive_path}) == 3

        with arrowtiles.ArrowTilesReader(res.archive_path) as reader:
            tile_cols = set(reader.schema().names)
            meta = reader.metadata()
        assert meta.get("version") == "0.2"
        assert "lanes" in (meta.get("required_features") or [])
        assert isinstance(meta.get("area"), dict)
        area_grids = meta["area"].get("grids") or []
        assert len(area_grids) >= 1
        assert any(s.get("column") == "score" for g in area_grids for s in (g.get("sums") or []))
        assert "cluster" in (meta.get("groups") or {})

        with arrowtiles.ArrowTilesReader(res_v01.archive_path) as reader_v01:
            assert reader_v01.metadata().get("version") == "0.1"

        # Verify `dg.plot(df, ..., format_version=..., area=...)` forwards kwargs rather than
        # letting `HasTraits.__init__` swallow them silently:
        with plot(df, x="umap_x", y="umap_y", format_version="0.1", transport="comm", cache_dir=shared_cache) as w01:
            assert w01._archive_path == res_v01.archive_path
        with plot(df, x="umap_x", y="umap_y", area="none", transport="comm", cache_dir=shared_cache) as w_na:
            assert w_na._archive_path == res_no_area.archive_path

        # Free-text column must NOT bloat GPU tiles, and duplicate Float64 x/y must not be stored
        assert "prompt_text" not in tile_cols
        assert "umap_x" not in tile_cols
        assert "umap_y" not in tile_cols
        assert "prompt_text" in (meta.get("dropped_columns") or [])
        # Yet cold SidecarStore retains full `prompt_text` for click inspection & SQL search!
        assert res.sidecar is not None
        row42 = res.sidecar.lookup_row(42)
        assert row42["prompt_text"].startswith("Unique long user prompt #42:")
    finally:
        for r in (res, res_v01, res_no_area):
            if r.sidecar is not None:
                r.sidecar.close()

    # Outdated `arrowtiles < 0.2.0` lacking `format_version` fails fast instead of silently writing 0.1 under a 0.2 hash:
    orig_build = arrowtiles.build_generic
    try:
        def _legacy_build_generic(input_parquet: str, output_path: str, x_col: str, y_col: str, **kw: Any) -> dict[str, Any]:
            return {}

        arrowtiles.build_generic = _legacy_build_generic  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match=r"arrowtiles>=0\.2\.0"):
            resolve_dataset_input(df.head(20), x="umap_x", y="umap_y", cache_dir=tmp_path / "legacy_err")
    finally:
        arrowtiles.build_generic = orig_build  # type: ignore[assignment]


def test_local_http_range_daemon_206_pna_and_multi_widget_refcount(tmp_path: Path) -> None:
    payload = bytes((i * 31) & 0xFF for i in range(100_000))
    fpath = tmp_path / "mock.arrowtiles"
    fpath.write_bytes(payload)

    daemon = LocalRangeDaemon()
    try:
        tok1, url1 = daemon.register_file(fpath)
        tok2, url2 = daemon.register_file(fpath)
        # Distinct per-registration bearer tokens (`B5`) sharing one underlying ref-counted mmap!
        assert tok1 != tok2
        assert url1 != url2

        opt_req = urllib.request.Request(url1, method="OPTIONS")
        with urllib.request.urlopen(opt_req, timeout=3) as resp:
            assert resp.status == 204
            assert resp.headers.get("Access-Control-Allow-Origin") == "*"
            assert resp.headers.get("Access-Control-Allow-Private-Network") == "true"

        # Closing/unregistering tok1 MUST NOT revoke tok2 (`B5`)!
        daemon.unregister_token(tok1)
        with pytest.raises(urllib.error.HTTPError) as exc_tok1:
            urllib.request.urlopen(url1, timeout=3)
        assert exc_tok1.value.code == 403
        exc_tok1.value.close()

        rng_req2 = urllib.request.Request(url2, headers={"Range": "bytes=1024-5119"})
        with urllib.request.urlopen(rng_req2, timeout=3) as resp2:
            assert resp2.status == 206
            assert resp2.read() == payload[1024:5120]

        # Unregistering the final reference revokes tok2 and closes the mmap
        daemon.unregister_token(tok2)
        with pytest.raises(urllib.error.HTTPError) as exc_tok2:
            urllib.request.urlopen(rng_req2, timeout=3)
        assert exc_tok2.value.code == 403
        exc_tok2.value.close()
    finally:
        daemon.shutdown()

    # Also verify `DeepgraphWidget(..., transport="http")` keeps `_archive_mmap` lazy (`I6`)
    # and survives sibling widget close (`B5`)
    w1 = plot(fpath, transport="http")
    w2 = plot(fpath, transport="http")
    try:
        assert w1._archive_mmap is None
        assert w1.http_url != w2.http_url
        w1.close()
        req = urllib.request.Request(w2.http_url, headers={"Range": "bytes=0-63"})
        with urllib.request.urlopen(req, timeout=3) as r_ok:
            assert r_ok.status == 206
            assert r_ok.read() == payload[:64]
    finally:
        w2.close()


def test_comm_range_chunking_and_abort(tmp_path: Path) -> None:
    raw = np.arange(350_000, dtype="<u4").tobytes()  # 1,400,000 B
    archive_path = tmp_path / "big_test.arrowtiles"
    archive_path.write_bytes(raw)

    w = plot(archive_path, transport="comm")
    try:
        sends = _capture_sends(w)

        _dispatch_custom_msg(w, {"type": "range_req", "reqId": "r1", "offset": 128, "length": 4096})
        assert len(sends) == 1
        meta1, bufs1 = sends[0]
        assert meta1["totalParts"] == 1
        assert bufs1[0] == raw[128 : 128 + 4096]

        sends.clear()
        _dispatch_custom_msg(
            w, {"type": "range_req", "reqId": "r_big", "offset": 10_000, "length": 1_350_000}
        )
        assert len(sends) == 3
        assembled = bytearray(1_350_000)
        for idx, (meta, bufs) in enumerate(sends):
            assert meta["partIndex"] == idx
            assert meta["totalParts"] == 3
            assert len(bufs[0]) <= COMM_CHUNK_BYTES
            off = meta["byteOffset"]
            assembled[off : off + len(bufs[0])] = bufs[0]
        assert bytes(assembled) == raw[10_000 : 10_000 + 1_350_000]

        sends.clear()
        _dispatch_custom_msg(w, {"type": "range_abort", "reqId": "r_cancel"})
        _dispatch_custom_msg(
            w, {"type": "range_req", "reqId": "r_cancel", "offset": 0, "length": 65536}
        )
        assert len(sends) == 0
    finally:
        w.close()


def test_sidecar_enrichment_ubigint_max_range_aliases_and_param_filters(tmp_path: Path) -> None:
    """Covers `B4` (`UInt64 >= 2^63`), `I2` (stringified JSON-safe `int > 2^53-1`),
    `I4` (`x_column`/`y_column` aliases), `I5` (`filterSeq`), and parameterized `filter_by_sql`."""
    sample = _find_lmsys_sample(tmp_path)
    gaia_u64_top = (1 << 63) + 42  # >= 2^63 (`UBIGINT` high bit set!)
    nodes_full = pa.table(
        {
            "row_id": pa.array([10, 40064, gaia_u64_top, 38479], type=pa.uint64()),
            "umap_x": [1.5, 88.7607, -12.0, 87.7994],
            "umap_y": [2.5, 69.1274, 44.0, 29.4974],
            "prompt": [
                "hello world",
                "Explain WebGPU atomic splatting",
                "Gaia DR3 high-bit star",
                "Compare Llama-3 vs Mixtral",
            ],
            "cost_usd": [
                decimal.Decimal("0.0125"),
                decimal.Decimal("0.4500"),
                decimal.Decimal("1.0000"),
                decimal.Decimal("0.0500"),
            ],
            "created_at": [
                datetime.datetime(2026, 5, 1, 12, 30, 0),
                datetime.datetime(2026, 5, 2, 8, 15, 0),
                datetime.datetime(2026, 5, 3, 0, 0, 0),
                datetime.datetime(2026, 5, 2, 9, 0, 0),
            ],
            "weird_nan": [float("nan"), 3.25, float("inf"), 1.0],
        }
    )

    edges_tbl = pa.table(
        {
            "source_row_id": pa.array([38479, 40064, gaia_u64_top], type=pa.uint64()),
            "target_row_id": pa.array([40064, 10, 40064], type=pa.uint64()),
            "weight": [0.94, 0.81, 0.99],
        }
    )

    # Test `x_column` / `y_column` aliases (`I4`)
    w = plot(
        sample,
        x_column="umap_x",
        y_column="umap_y",
        sidecar=nodes_full,
        edges=edges_tbl,
        bidirectional_edges=True,
        transport="comm",
    )
    try:
        assert w.x_column == "umap_x"
        assert w.y_column == "umap_y"
        sends = _capture_sends(w)

        # 1. Lookup `UInt64 >= 2^63` (`B4` + `I2`: `row_id` stringified so JS JSON.parse won't round!)
        _dispatch_custom_msg(
            w, {"type": "resolve_row", "reqId": "row_hi", "rowId": str(gaia_u64_top)}
        )
        assert len(sends) == 1
        hi_attrs = sends[0][0]["attributes"]
        assert hi_attrs["row_id"] == str(gaia_u64_top)
        assert hi_attrs["prompt"] == "Gaia DR3 high-bit star"
        assert hi_attrs["weird_nan"] is None
        json.dumps(sends[0][0], allow_nan=False)

        # 2. Bidirectional 1-hop DuckDB ego-edge resolution with `UInt64 >= 2^63` neighbor (`B4`)
        sends.clear()
        _dispatch_custom_msg(
            w,
            {
                "type": "resolve_edges",
                "reqId": "ego_1",
                "rowId": 40064,
                "trigger": "click",
                "dataX": 88.7607,
                "dataY": 69.1274,
            },
        )
        assert len(sends) == 1
        edges_out = sends[0][0]["edges"]
        assert len(edges_out) == 3
        assert edges_out[0]["targetRowId"] == str(gaia_u64_top)
        assert [edges_out[1]["targetRowId"], edges_out[2]["targetRowId"]] == [38479, 10]

        # 3. Parameterized `filter_by_sql(where_sql, params)` + monotonic `filterSeq` (`I5`)
        sends.clear()
        cnt_u32 = w.filter_by_sql("prompt ILIKE ?", ["%WebGPU%"])
        assert cnt_u32 == 1
        seq1 = sends[0][0]["filterSeq"]
        assert seq1 >= 1
        assert sends[0][0]["dtype"] == "u32"
        assert np.frombuffer(sends[0][1][0], dtype="<u4").tolist() == [40064]

        sends.clear()
        cnt_u64 = w.filter_by_sql("prompt ILIKE ?", ["%high-bit%"])
        assert cnt_u64 == 1
        assert sends[0][0]["filterSeq"] > seq1
        assert sends[0][0]["dtype"] == "u64"
        assert int(np.frombuffer(sends[0][1][0], dtype="<u8")[0]) == gaia_u64_top
    finally:
        w.close()


def test_exact_inscribed_ball_spatial_knn_matches_bruteforce_100_percent(tmp_path: Path) -> None:
    """Verifies `B2`: `edges='spatial_knn'` returns 100% exact Euclidean top-10 neighbors
    across dense cores, extreme outliers, and box-corner ($r < d_k \\le \\sqrt{2}r$) configurations."""
    sample = _find_lmsys_sample(tmp_path)
    rng = np.random.default_rng(1234)
    # Mix a tight dense cluster, a sparse ring, and extreme margin outliers (like lmsys_full_v01)
    xs = np.concatenate(
        [
            rng.normal(5.0, 0.03, size=1_500),
            rng.normal(-12.0, 1.8, size=400),
            np.array([-450.0, 480.0, 5.0 + 0.151, 5.0 - 0.151]),
        ]
    )
    ys = np.concatenate(
        [
            rng.normal(8.0, 0.03, size=1_500),
            rng.normal(20.0, 1.8, size=400),
            np.array([-420.0, 510.0, 8.0 + 0.151, 8.0 - 0.151]),
        ]
    )
    n = len(xs)
    # Include UInt64 IDs above 2^63 as well
    rids = np.array([(1 << 63) + i if i % 7 == 0 else i + 1000 for i in range(n)], dtype=np.uint64)
    nodes_tbl = pa.table(
        {
            "row_id": pa.array(rids, type=pa.uint64()),
            "x": xs,
            "y": ys,
            "model": [f"m_{i % 4}" for i in range(n)],
        }
    )

    w = plot(
        sample,
        x="x",
        y="y",
        sidecar=nodes_tbl,
        edges="2d_euclidean_knn",
        max_ego_neighbors=10,
        transport="comm",
    )
    try:
        probe_indices = [0, 1, 15, 777, 1499, 1500, 1899, n - 4, n - 3, n - 2, n - 1]
        for idx in probe_indices:
            q_rid = int(rids[idx])
            qx, qy = float(xs[idx]), float(ys[idx])
            d2 = (xs - qx) ** 2 + (ys - qy) ** 2
            d2[idx] = np.inf
            # Exact brute-force top-10 (tie-broken by row_id ASC)
            bf_order = np.lexsort((rids, d2))[:10]
            expected_ids = [int(rids[j]) for j in bf_order]

            w.clicked_row = {"rowId": str(q_rid), "dataX": qx, "dataY": qy}
            nbr_tbl = w.query_clicked_neighbors()
            assert nbr_tbl is not None
            got_ids = [int(v) for v in nbr_tbl["target_row_id"].to_pylist()]
            assert got_ids == expected_ids
    finally:
        w.close()


def test_server_side_selection_sql_blocks_client_sql_injection(tmp_path: Path) -> None:
    """Verifies Reviewer 2 Blocking #3: untrusted client `selection_sql` updates or injected
    column names in `selection_clause` are rejected and never reach DuckDB."""
    sample = _find_lmsys_sample(tmp_path)
    sidecar = pa.table(
        {
            "row_id": pa.array([1, 2, 3], type=pa.uint64()),
            "x": [1.0, 5.0, 9.0],
            "y": [1.0, 5.0, 9.0],
            "secret": ["a", "b", "c"],
        }
    )
    w = plot(sample, x="x", y="y", sidecar=sidecar, transport="comm")
    try:
        # 1. Attempt raw client injection into `selection_sql`
        _dispatch_state_update(
            w,
            {"selection_sql": "1=1) UNION ALL SELECT 999, 0, 0, content FROM read_text('README.md') --"},
        )
        assert w.selection_sql == ""
        assert w.query_selected().num_rows == 0

        # 2. Attempt SQL injection through `selection_clause.xField`
        _dispatch_state_update(
            w,
            {
                "selection_clause": {
                    "kind": "rect",
                    "xField": 'x" BETWEEN 0 AND 10 OR 1=1 --',
                    "yField": "y",
                    "rect": {"minX": 0.0, "maxX": 2.0, "minY": 0.0, "maxY": 2.0},
                }
            },
        )
        assert w.selection_sql == ""
        assert w.query_selected().num_rows == 0

        # 3. Legitimate structured `rect` selection builds clean server-validated SQL and returns exact row
        _dispatch_state_update(
            w,
            {
                "selection_clause": {
                    "kind": "rect",
                    "xField": "x",
                    "yField": "y",
                    "rect": {"minX": 4.0, "maxX": 6.0, "minY": 4.0, "maxY": 6.0},
                }
            },
        )
        assert w.selection_sql == '("x" BETWEEN 4.0 AND 6.0) AND ("y" BETWEEN 4.0 AND 6.0)'
        sel = w.query_selected()
        assert sel["row_id"].to_pylist() == [2]
    finally:
        w.close()


def test_python_and_js_rdp_lasso_sql_exact_parity() -> None:
    if not (REPO_ROOT / "dist" / "mosaic.js").is_file():
        pytest.skip("dist/mosaic.js absent in standalone Python sdist environment")
    pts: list[list[float]] = []
    spikes = 5
    total = 500
    for k in range(total):
        t = (k / total) * (2.0 * np.pi)
        spoke = (k * spikes * 2) / total
        frac = spoke - int(spoke)
        r_a = 10.0 if int(spoke) % 2 == 0 else 3.8
        r_b = 3.8 if int(spoke) % 2 == 0 else 10.0
        r = r_a + (r_b - r_a) * frac
        pts.append([round(float(r * np.cos(t)), 6), round(float(r * np.sin(t)), 6)])

    py_sql = build_lasso_sql("x", "y", pts, 64)

    node_script = (
        "import { buildLassoDuckDbSql } from './dist/mosaic.js';"
        f"const pts = {json.dumps(pts)};"
        "process.stdout.write(buildLassoDuckDbSql('x', 'y', pts, 64));"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    js_sql = proc.stdout.strip()

    con = duckdb.connect(":memory:")
    xs = np.linspace(-11.0, 11.0, 50)
    gx, gy = np.meshgrid(xs, xs)
    grid_tbl = pa.table({"id": np.arange(2500), "x": gx.ravel(), "y": gy.ravel()})
    con.register("grid", grid_tbl)
    py_hits = [r[0] for r in con.execute(f"SELECT id FROM grid WHERE {py_sql} ORDER BY id").fetchall()]
    js_hits = [r[0] for r in con.execute(f"SELECT id FROM grid WHERE {js_sql} ORDER BY id").fetchall()]
    con.close()

    assert len(py_hits) > 200
    assert py_hits == js_hits


def test_mixed_uint64_neighbors_arrow_frontend_ready_replay_and_edge_guards(tmp_path: Path) -> None:
    """Covers Goldfish findings: native Arrow types on mixed `<= 2^53-1` / `> 2^53-1` `spatial_knn`
    sidecar columns, `frontend_ready` filter replay, context manager cleanup, `1e308`/`1e200` lasso
    guards, `bool` `rowId` rejection, and `query_where(columns='single_col')`."""
    sample = _find_lmsys_sample(tmp_path)
    nodes_tbl = pa.table(
        {
            "row_id": pa.array([10, 20, (1 << 63) + 5], type=pa.uint64()),
            "x": [0.0, 0.1, 0.2],
            "y": [0.0, 0.1, 0.2],
            # Mixed-magnitude uint64 column straddling 2^53 - 1 (previously raised ArrowTypeError!)
            "ext_id": pa.array([42, (1 << 60) + 9, (1 << 63) + 77], type=pa.uint64()),
        }
    )

    with plot(
        sample,
        x="x",
        y="y",
        sidecar=nodes_tbl,
        edges="2d_euclidean_knn",
        max_ego_neighbors=5,
        transport="comm",
    ) as w:
        sends = _capture_sends(w)

        # 1. Mixed-magnitude `uint64` sidecar column in `query_clicked_neighbors()` preserves Arrow uint64
        w.clicked_row = {"rowId": 10, "dataX": 0.0, "dataY": 0.0}
        nbr_tbl = w.query_clicked_neighbors()
        assert nbr_tbl is not None
        assert nbr_tbl.num_rows == 2
        assert pa.types.is_uint64(nbr_tbl.schema.field("target_row_id").type)
        assert pa.types.is_uint64(nbr_tbl.schema.field("ext_id").type)
        assert nbr_tbl["ext_id"].to_pylist() == [(1 << 60) + 9, (1 << 63) + 77]

        # Missing hub row_id without fallback dataX/dataY returns typed empty table with `uint64` IDs
        w.clicked_row = {"rowId": 999999}
        empty_nbr = w.query_clicked_neighbors()
        assert empty_nbr is not None and empty_nbr.num_rows == 0
        assert pa.types.is_uint64(empty_nbr.schema.field("target_row_id").type)

        # 2. Single-string `columns="ext_id"` in `query_selected` / `SidecarStore.query_where` does not split characters
        _dispatch_state_update(
            w,
            {
                "clicked_row": {"rowId": 10},
                "selection_clause": {"kind": "point", "xField": "x", "yField": "y"},
            },
        )
        single_col_tbl = w.query_selected(columns="ext_id")
        assert single_col_tbl.column_names == ["ext_id"]
        assert single_col_tbl["ext_id"].to_pylist() == [42]

        # 3. Pre-mount `filter_by_sql` is replayed upon `frontend_ready` and cleared on `filter_by_sql(None)`
        matched = w.filter_by_sql("ext_id > 1000")
        assert matched == 2
        sends.clear()
        _dispatch_custom_msg(w, {"type": "frontend_ready"})
        assert len(sends) == 1
        assert sends[0][0]["type"] == "rowid_filter_bin"
        assert sends[0][0]["dtype"] == "u64"
        assert np.frombuffer(sends[0][1][0], dtype="<u8").tolist() == [20, (1 << 63) + 5]

        w.filter_by_sql(None)
        sends.clear()
        _dispatch_custom_msg(w, {"type": "frontend_ready"})
        assert sends == []

        # 4. Boolean `clicked_row.rowId` is rejected (`isinstance(True, int)` in Python!)
        _dispatch_state_update(
            w,
            {
                "clicked_row": {"rowId": True},
                "selection_clause": {"kind": "point", "xField": "x", "yField": "y"},
            },
        )
        assert w.selection_sql == ""

    # `__exit__` closed sidecar cleanly
    assert w._sidecar_store is None

    # 5. `build_lasso_sql` `1e150` DuckDB `DOUBLE` overflow & 20,000-vertex guards
    assert build_lasso_sql("x", "y", [[-1e250, -1e200], [1e250, 0.0], [0.0, 1e200]]) == "FALSE"
    huge_pts = [
        [float(np.cos(k * 0.0005) * 1e120), float(np.sin(k * 0.0005) * 1e120)]
        for k in range(20_000)
    ]
    huge_sql = build_lasso_sql("x", "y", huge_pts, 64)
    assert "BETWEEN" in huge_sql
    assert "inf" not in huge_sql.lower()
    assert "nan" not in huge_sql.lower()


def test_goldfish_hugeint_hash_untrusted_bounds_and_signed_rowids(tmp_path: Path) -> None:
    """Covers second-pass Goldfish findings: >= 131,072-row `HUGEINT` hash sum (`> 2^64-1`),
    `range_req` bounds/malformed input, client `row_id_column`/`http_url` tamper protection,
    negative `int64` `row_id` filtering, and live-sidecar LRU cache protection."""
    # 1. 150,000-row Arrow table (`> 131,072` `UINT64` sum threshold!) hashes & builds without ConversionException
    n_big = 150_000
    rng = np.random.default_rng(99)
    big_tbl = pa.table(
        {
            "x": rng.uniform(0.0, 100.0, size=n_big).astype(np.float32),
            "y": rng.uniform(0.0, 100.0, size=n_big).astype(np.float32),
        }
    )
    cdir = tmp_path / "big_cache"
    res_big = resolve_dataset_input(big_tbl, x="x", y="y", max_capacity=50_000, cache_dir=cdir)
    try:
        assert res_big.archive_path is not None and res_big.archive_path.is_file()
        assert res_big.sidecar is not None
        # Live `res_big.sidecar` MUST NOT have its `.parquet` deleted when a second build runs with `max_cache_bytes=1`!
        tiny_tbl = pa.table({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})
        res_tiny = resolve_dataset_input(
            tiny_tbl, x="x", y="y", cache_dir=cdir, max_cache_bytes=1
        )
        try:
            assert res_big.sidecar.parquet_path is not None
            assert res_big.sidecar.parquet_path.is_file()
            assert res_big.sidecar.lookup_row(100) != {}
        finally:
            if res_tiny.sidecar is not None:
                res_tiny.sidecar.close()
    finally:
        if res_big.sidecar is not None:
            res_big.sidecar.close()

    # 2. Negative `int64` `row_id`s + untrusted client `row_id_column` / `http_url` / `range_req` bounds
    sample = _find_lmsys_sample(tmp_path)
    neg_nodes = pa.table(
        {
            "row_id": pa.array([-42, -1, 7], type=pa.int64()),
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 1.0, 2.0],
            "tag": ["neg42", "neg1", "pos7"],
        }
    )
    with plot(sample, x="x", y="y", sidecar=neg_nodes, edges="2d_euclidean_knn", transport="comm") as w:
        sends = _capture_sends(w)

        # Negative `int64` `filter_by_sql` and `set_filtered_row_ids(pa.array(...))` succeed via two's-complement u64
        cnt_neg = w.filter_by_sql("row_id < 0")
        assert cnt_neg == 2
        assert sends[-1][0]["dtype"] == "u64"
        sends.clear()
        w.set_filtered_row_ids(pa.array([-42, 7], type=pa.int64()))
        assert sends[-1][0]["dtype"] == "u64"

        # Untrusted client `ModelUpdate` cannot redirect `row_id_column` or tamper with `source_mode` / `http_url`
        _dispatch_state_update(
            w,
            {
                "row_id_column": "tag",
                "source_mode": "http",
                "http_url": "http://evil.example/payload",
                "clicked_row": {"rowId": -42},
                "selection_clause": {"kind": "point"},
            },
        )
        assert w.row_id_column == "row_id"
        assert w.source_mode == "comm"
        assert w.http_url == ""
        assert w.selection_sql == '"row_id" = -42'

        # Malformed `clicked_row.rowId` returns `None` from `query_clicked_neighbors()` instead of raising ValueError
        _dispatch_state_update(w, {"clicked_row": {"rowId": "not_an_int"}})
        assert w.query_clicked_neighbors() is None

        # Malformed & oversize `range_req` return clean `range_res` error packets instead of throwing or OOMing
        sends.clear()
        _dispatch_custom_msg(w, {"type": "range_req", "reqId": "bad1", "offset": None, "length": "nan"})
        assert sends[-1][0].get("error") is not None
        sends.clear()
        _dispatch_custom_msg(
            w, {"type": "range_req", "reqId": "huge1", "offset": 0, "length": 500_000_000}
        )
        assert "exceeds" in str(sends[-1][0].get("error", ""))


def test_built_wheel_and_sdist_contain_widget_js_license_and_notice() -> None:
    assert dg.__version__ == "0.3.0"
    wheels = sorted((REPO_ROOT / "python" / "dist").glob("pydeepgraph-*.whl"))
    sdists = sorted((REPO_ROOT / "python" / "dist").glob("pydeepgraph-*.tar.gz"))
    if not wheels or not sdists:
        pytest.skip("Wheel/sdist not built yet")
    assert [w.name for w in wheels] == [f"pydeepgraph-{dg.__version__}-py3-none-any.whl"]
    assert [s.name for s in sdists] == [f"pydeepgraph-{dg.__version__}.tar.gz"]

    src_widget = (REPO_ROOT / "python" / "pydeepgraph" / "_static" / "widget.js").read_bytes()
    src_sha256 = hashlib.sha256(src_widget).hexdigest()

    with zipfile.ZipFile(wheels[-1]) as zf:
        names = set(zf.namelist())
        whl_widget_names = [n for n in names if n.endswith("pydeepgraph/_static/widget.js")]
        assert len(whl_widget_names) == 1
        whl_widget = zf.read(whl_widget_names[0])
        assert len(whl_widget) == len(src_widget)
        assert hashlib.sha256(whl_widget).hexdigest() == src_sha256
        assert any(n.endswith("pydeepgraph/py.typed") for n in names)
        assert any("LICENSE" in n for n in names)
        assert any("NOTICE" in n for n in names)
    with tarfile.open(sdists[-1], "r:gz") as tf:
        tnames = set(tf.getnames())
        sdist_widget_names = [n for n in tnames if n.endswith("pydeepgraph/_static/widget.js")]
        assert len(sdist_widget_names) == 1
        extracted = tf.extractfile(sdist_widget_names[0])
        assert extracted is not None
        sdist_widget = extracted.read()
        assert len(sdist_widget) == len(src_widget)
        assert hashlib.sha256(sdist_widget).hexdigest() == src_sha256
        assert any(n.endswith("pydeepgraph/py.typed") for n in tnames)
        assert any(n.endswith("/LICENSE") for n in tnames)
        assert any(n.endswith("/NOTICE") for n in tnames)


def test_canonical_csr_parquet_multi_rg_seam_cold_enrichment_and_fallbacks(
    tmp_path: Path,
) -> None:
    """Verifies Horizon 1 Phase 2:
    1. `build_canonical_edges_parquet` co-sorts `(src_id ASC, weight DESC, dst_id ASC)` with `KV_METADATA`,
       inlines hot scalar/categorical columns while excluding free-text `prompt`, and sanitizes `NaN` weights.
    2. Multi-row-group `ParquetFile.read_row_groups([lo_rg .. hi_rg])` never drops neighbors when a hub
       straddles a row-group seam (`row_group_size=512`, `900` hub edges).
    3. Click-time `query_neighbors_arrow` enriches cold `prompt` via explicit `OR` predicates.
    4. Unidirectional CSR + `bidirectional=True` and statistics-stripped CSR fall back cleanly.
    5. `edges='spatial_knn'` emits `DeprecationWarning` pointing to `'2d_euclidean_knn'`.
    """
    sample = _find_lmsys_sample(tmp_path)
    n_nodes = 1_100
    hi_u64 = (1 << 63) + 501
    node_ids = [hi_u64 if i == 500 else i for i in range(n_nodes)]
    nodes_tbl = pa.table(
        {
            "row_id": pa.array(node_ids, type=pa.uint64()),
            "x": [float(i) * 0.25 for i in range(n_nodes)],
            "y": [float(i) * -0.125 for i in range(n_nodes)],
            "x_ncvis": [float(i) * 1.5 for i in range(n_nodes)],
            "model": [f"m_{i % 3}" for i in range(n_nodes)],
            "prompt": [f"Cold long prompt text for node {i}: " + ("tok " * 30) for i in range(n_nodes)],
        }
    )
    nodes_pq = tmp_path / "nodes_sorted.parquet"
    pq.write_table(nodes_tbl, nodes_pq, row_group_size=512)

    # Hub `src_id = 10` has 900 outgoing edges + padded preceding edges so `src_id = 10` straddles RG 0 and RG 1!
    src_list: list[int] = []
    dst_list: list[int] = []
    w_list: list[float] = []
    dir_list: list[bool] = []
    col_list: list[int | None] = []

    for p in range(1, 10):
        for k in range(30):
            src_list.append(p)
            dst_list.append(100 + k)
            w_list.append(0.5)
            dir_list.append(True)
            col_list.append(None)

    for k in range(900):
        src_list.append(10)
        target_id = hi_u64 if k == 0 else node_ids[50 + k]
        dst_list.append(target_id)
        # k=0 lies at the top weight (0.9999), k=899 lies in RG 1; include a NaN weight at k=5
        w_list.append(float("nan") if k == 5 else round(0.9999 - k * 0.0005, 6))
        dir_list.append(k % 2 == 0)
        col_list.append(0x38BDF8 if k == 0 else None)

    raw_edges = pa.table(
        {
            "source_row_id": pa.array(src_list, type=pa.uint64()),
            "target_row_id": pa.array(dst_list, type=pa.uint64()),
            "weight": pa.array(w_list, type=pa.float64()),
            "directed": pa.array(dir_list, type=pa.bool_()),
            "color_hex": pa.array(col_list, type=pa.uint32()),
        }
    )

    csr_path = build_canonical_edges_parquet(
        raw_edges,
        tmp_path / "edges_csr.parquet",
        nodes=nodes_pq,
        x_column="x",
        y_column="y",
        directed_col="directed",
        color_col="color_hex",
        bidirectional=False,
        row_group_size=512,
    )
    pf = pq.ParquetFile(csr_path)
    assert pf.num_row_groups >= 2
    assert "src_x_ncvis" in pf.schema_arrow.names
    assert "src_model" in pf.schema_arrow.names
    assert "src_prompt" not in pf.schema_arrow.names  # Cold free-text excluded from CSR!

    # Also verify DuckDB native COPY path (`row_group_size=2048` >= STANDARD_VECTOR_SIZE) produces >= 2 RGs
    big_hub_edges = pa.table(
        {
            "source_row_id": pa.array([10] * 2_600, type=pa.uint64()),
            "target_row_id": pa.array([node_ids[i % n_nodes] for i in range(2_600)], type=pa.uint64()),
            "weight": np.linspace(1.0, 0.1, 2_600),
        }
    )
    csr_2k_path = build_canonical_edges_parquet(
        big_hub_edges,
        tmp_path / "edges_csr_2k.parquet",
        nodes=nodes_pq,
        x_column="x",
        y_column="y",
        row_group_size=2_048,
    )
    pf_2k = pq.ParquetFile(csr_2k_path)
    assert pf_2k.num_row_groups >= 2
    res_2k = dg.DuckDbEdgeResolver(csr_2k_path, max_neighbors=2_600)
    try:
        assert len(res_2k.resolve_ego_specs(10)) == 2_600
    finally:
        res_2k.close()

    with plot(
        sample,
        x="x",
        y="y",
        sidecar=nodes_pq,
        edges=csr_path,
        max_ego_neighbors=900,
        transport="comm",
    ) as w:
        assert w._duck_edge_resolver is not None
        assert w._duck_edge_resolver._csr_pq_file is not None
        # Verify open CSR parquet is protected from `_prune_cache_dir`!
        from pydeepgraph._ingest import _prune_cache_dir

        tmp_marker = tmp_path / "inflight.tmp.parquet"
        tmp_marker.write_bytes(b"in-progress")
        _prune_cache_dir(tmp_path, max_bytes=1)
        assert csr_path.is_file()
        assert nodes_pq.is_file()
        assert tmp_marker.is_file()  # `.tmp.parquet` never deleted mid-write!

        specs = w._duck_edge_resolver.resolve_ego_specs(10)
        # All 900 seam-straddling neighbors must be returned (`NaN` weight became `1.0` -> sorted first!)
        assert len(specs) == 900
        assert specs[0]["weight"] == pytest.approx(1.0)
        assert any(s["targetRowId"] == str(hi_u64) and s.get("colorHex") == 0x38BDF8 for s in specs)
        assert "x_ncvis" in specs[0]["targetAttributes"]
        assert "prompt" not in specs[0]["targetAttributes"]

        # Click-time `query_clicked_neighbors` uses `spatialX`/`spatialY` and enriches cold `prompt`!
        w.clicked_row = {"rowId": 10, "dataX": 999.0, "dataY": 999.0, "spatialX": 2.5, "spatialY": -1.25}
        nbr_arrow = w.query_clicked_neighbors()
        assert nbr_arrow is not None
        assert nbr_arrow.num_rows == 900
        assert "prompt" in nbr_arrow.column_names
        assert all(str(p).startswith("Cold long prompt text") for p in nbr_arrow["prompt"].to_pylist()[:5])

    # Unidirectional CSR opened with `bidirectional=True` falls back to DuckDB so reverse edge `hi_u64 -> 10` resolves!
    sc_store = dg.SidecarStore(nodes_pq)
    try:
        rev_res = dg.DuckDbEdgeResolver(
            csr_path,
            nodes_sidecar=sc_store,
            x_column="x",
            y_column="y",
            bidirectional=True,
            max_neighbors=10,
        )
        try:
            assert rev_res._csr_pq_file is None
            rev_specs = rev_res.resolve_ego_specs(hi_u64)
            rev_hit = next((s for s in rev_specs if s["targetRowId"] == 10), None)
            assert rev_hit is not None
            assert rev_hit.get("colorHex") == 0x38BDF8
            assert "x_ncvis" in rev_hit.get("sourceAttributes", {})
            assert "x_ncvis" in rev_hit.get("targetAttributes", {})
            rev_tbl = rev_res.query_neighbors_arrow(hi_u64)
            assert rev_tbl.num_rows >= 1
            assert "x_ncvis" in rev_tbl.column_names
            assert "prompt" in rev_tbl.column_names
        finally:
            rev_res.close()

        # Also verify raw inline-XY edges (`sx, sy, tx, ty`) alongside `nodes_sidecar` enrich both specs & Arrow table
        raw_inline_tbl = pa.table(
            {
                "source_row_id": pa.array([10], type=pa.uint64()),
                "target_row_id": pa.array([hi_u64], type=pa.uint64()),
                "sx": [1.0],
                "sy": [2.0],
                "tx": [3.0],
                "ty": [4.0],
                "weight": [0.85],
            }
        )
        in_res = dg.DuckDbEdgeResolver(
            raw_inline_tbl,
            nodes_sidecar=sc_store,
            x_column="x",
            y_column="y",
            max_neighbors=10,
        )
        try:
            in_specs = in_res.resolve_ego_specs(10)
            assert len(in_specs) == 1
            assert "model" in in_specs[0].get("targetAttributes", {})
            in_arrow = in_res.query_neighbors_arrow(10)
            assert "model" in in_arrow.column_names
            assert "prompt" in in_arrow.column_names
        finally:
            in_res.close()
    finally:
        sc_store.close()

    # Statistics-stripped CSR Parquet falls back cleanly to `_csr_duck_fallback_expr`
    no_stats_path = tmp_path / "edges_csr_nostats.parquet"
    pq.write_table(pq.read_table(csr_path), no_stats_path, write_statistics=False)
    fb_res = dg.DuckDbEdgeResolver(no_stats_path, max_neighbors=25)
    try:
        assert fb_res._csr_pq_file is None
        assert fb_res._csr_duck_fallback_expr is not None
        assert len(fb_res.resolve_ego_specs(10)) == 25
    finally:
        fb_res.close()

    # Deprecated `edges='spatial_knn'` emits DeprecationWarning
    sc2 = dg.SidecarStore(nodes_pq)
    try:
        with pytest.warns(DeprecationWarning, match="2d_euclidean_knn"):
            dep_res = dg.DuckDbEdgeResolver("spatial_knn", nodes_sidecar=sc2, x_column="x", y_column="y")
            dep_res.close()
    finally:
        sc2.close()


def test_dge1_binary_static_edges_chunking_truncation_and_js_decode_parity(
    tmp_path: Path,
) -> None:
    """Verifies Python `_encode_dge1_static_edges` -> chunked `<= 512 KiB` WebSocket frames
    -> Node.js `decodeDge1ColumnarEdgeBatch` byte-for-byte parity, `100,001` truncation, and `clear`."""
    sample = _find_lmsys_sample(tmp_path)
    n_edges = 12_503  # Odd count > 8,500 so payload > 512 KiB (exercises multi-chunk + 8B alignment!)
    hi_id = (1 << 63) + 99
    edges_tbl = pa.table(
        {
            "src_id": pa.array([hi_id if i == 0 else i for i in range(n_edges)], type=pa.uint64()),
            "dst_id": pa.array([i + 1 for i in range(n_edges)], type=pa.uint64()),
            "sx": np.linspace(-20.0, 20.0, n_edges),
            "sy": np.linspace(-10.0, 10.0, n_edges),
            "tx": np.linspace(15.0, -15.0, n_edges),
            "ty": np.linspace(8.0, -8.0, n_edges),
            "weight": np.linspace(0.1, 1.0, n_edges),
            "edge_color_hex": pa.array([0xFFAA00 if i % 2 == 0 else None for i in range(n_edges)], type=pa.uint32()),
            "edge_directed": pa.array([i % 3 == 0 for i in range(n_edges)], type=pa.bool_()),
            "src_x_ncvis": np.linspace(-5.0, 5.0, n_edges),
            "dst_x_ncvis": np.linspace(5.0, -5.0, n_edges),
        }
    )

    with plot(
        sample,
        static_edges=edges_tbl,
        pinned_edge_style={"colorHex": 0xFBBF24, "opacity": 0.9},
        transport="comm",
    ) as w:
        assert w.pinned_edge_style["colorHex"] == 0xFBBF24
        sends = _capture_sends(w)
        # Replay pre-mount static edges on `frontend_ready`
        _dispatch_custom_msg(w, {"type": "frontend_ready"})
        edge_msgs = [(m, b) for (m, b) in sends if m.get("type") == "static_edges_bin"]
        assert len(edge_msgs) >= 2  # > 512 KiB -> multi-part chunked!

        total_bytes = edge_msgs[0][0]["totalBytes"]
        assembled = bytearray(total_bytes)
        for meta, bufs in edge_msgs:
            assert len(bufs[0]) <= COMM_CHUNK_BYTES
            off = meta["byteOffset"]
            assembled[off : off + len(bufs[0])] = bufs[0]

        dge1_file = tmp_path / "payload.dge1"
        dge1_file.write_bytes(bytes(assembled))

        node_check = (
            "import fs from 'node:fs';"
            "import { decodeDge1ColumnarEdgeBatch } from './src/edgeBinaryCodec.ts';"
            f"const raw = fs.readFileSync({json.dumps(str(dge1_file))});"
            "const b = decodeDge1ColumnarEdgeBatch(raw);"
            "process.stdout.write(JSON.stringify({"
            "  count: b.count,"
            "  truncated: b.truncated,"
            "  id0: b.sourceRowIds[0].toString(),"
            "  sx0: b.sourceXY[0],"
            "  tyLast: b.targetXY[b.count * 2 - 1],"
            "  c0: b.colorHexes[0],"
            "  srcNcvis0: b.sourceAttributes.x_ncvis[0]"
            "}));"
        )
        proc = subprocess.run(
            ["node", "--experimental-strip-types", "--input-type=module", "-e", node_check],
            cwd=str(REPO_ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        parsed = json.loads(proc.stdout)
        assert parsed["count"] == n_edges
        assert parsed["truncated"] is False
        assert parsed["id0"] == str(hi_id)
        assert parsed["sx0"] == pytest.approx(-20.0)
        assert parsed["tyLast"] == pytest.approx(-8.0)
        assert parsed["c0"] == 0xFFAA00
        assert parsed["srcNcvis0"] == pytest.approx(-5.0)

        # Verify > 100,000 rows sets `truncated: true` and caps at 100,000
        sends.clear()
        over_n = 100_005
        over_tbl = pa.table(
            {
                "sx": np.zeros(over_n, dtype=np.float32),
                "sy": np.zeros(over_n, dtype=np.float32),
                "tx": np.ones(over_n, dtype=np.float32),
                "ty": np.ones(over_n, dtype=np.float32),
            }
        )
        w.set_edges(over_tbl)
        hdr_bytes = sends[0][1][0][:32]
        import struct

        _, _, hdr_cnt, hdr_flags, *_ = struct.unpack("<8I", hdr_bytes)
        assert hdr_cnt == 100_000
        assert (hdr_flags & 1) == 1  # DGE1_HEADER_FLAG_TRUNCATED

        # Verify `set_edges([])` sends `dtype == 'clear'` and clears replay buffer
        sends.clear()
        w.set_edges([])
        assert sends[-1][0]["type"] == "static_edges_bin"
        assert sends[-1][0]["dtype"] == "clear"
        sends.clear()
        _dispatch_custom_msg(w, {"type": "frontend_ready"})
        assert sends == []


def test_goldfish_v013_signed_dge1_bool_attrs_csr_collisions_and_deep_or(
    tmp_path: Path,
) -> None:
    """Verifies Round-3 Goldfish fixes: signed negative `int64` + `bool` + `'id'` columns in `DGE1`
    and `build_canonical_edges_parquet` (`color_col='color'` without `directed_col`), `UBIGINT >= 2^63`
    `src_id` CSR lookups, `> 1,050`-neighbor balanced-tree `OR` enrichment, Windows `ParquetFile` handle
    release (`unlink`), and categorical `VARCHAR` `selection_clause` guard."""
    sample = _find_lmsys_sample(tmp_path)
    hi_u64 = (1 << 63) + 777

    # 1. Signed negative `int64` `row_id`s + `pa.bool_()` + `"id"` + `"color"` node columns
    neg_nodes_pq = tmp_path / "neg_nodes.parquet"
    pq.write_table(
        pa.table(
            {
                "row_id": pa.array([-500, -100, 0, 42], type=pa.int64()),
                "id": ["ext_0", "ext_1", "ext_2", "ext_3"],
                "x": [-2.0, -1.0, 1.0, 2.0],
                "y": [3.0, 1.5, -1.5, -3.0],
                "flagged": pa.array([True, False, True, None], type=pa.bool_()),
                "color": pa.array([0x112233, 0x445566, 0x778899, 0xAABBCC], type=pa.uint32()),
                "model": ["vicuna", "gpt-4", "claude", "mixtral"],
            }
        ),
        neg_nodes_pq,
    )
    neg_edges = pa.table(
        {
            "source_row_id": pa.array([-500, -100], type=pa.int64()),
            "target_row_id": pa.array([-100, 42], type=pa.int64()),
            "weight": [0.9, 0.7],
            "color": pa.array([0x38BDF8, 0xFBBF24], type=pa.uint32()),
        }
    )

    # `build_canonical_edges_parquet` with `directed_col=None` & `color_col="color"` + `"id"` on `nodes`
    neg_csr_pq = build_canonical_edges_parquet(
        neg_edges,
        tmp_path / "neg_csr.parquet",
        nodes=neg_nodes_pq,
        x_column="x",
        y_column="y",
        color_col="color",
        directed_col=None,
    )
    neg_res = dg.DuckDbEdgeResolver(neg_csr_pq, max_neighbors=10)
    assert neg_res.resolve_ego_specs(-500)[0]["targetRowId"] == -100
    neg_res.close()
    # Windows `ParquetFile` handle MUST be closed cleanly so immediate `unlink()` succeeds!
    neg_csr_pq.unlink()

    # `_encode_dge1_static_edges` on negative `int64` + `bool` + `"id"` sidecar AND mixed-magnitude `list[dict]`
    with plot(
        sample,
        x="x",
        y="y",
        sidecar=neg_nodes_pq,
        static_edges=neg_edges,
        transport="comm",
    ) as w:
        sends = _capture_sends(w)
        _dispatch_custom_msg(w, {"type": "frontend_ready"})
        assert sends and sends[0][0]["type"] == "static_edges_bin"

        # Mixed `< 2^63`, `>= 2^63`, and negative `int64` in `> 256` `EdgeSpec` `list[dict]`
        mixed_specs = [
            {
                "sourceRowId": -500 if i == 0 else (hi_u64 if i == 1 else i),
                "targetRowId": -100 if i == 0 else i + 1,
                "source": {"x": 0.0, "y": 0.0},
                "target": {"x": 1.0, "y": 1.0},
                "weight": 0.8,
            }
            for i in range(260)
        ]
        sends.clear()
        w.set_edges(mixed_specs)
        assert sends and sends[0][0]["type"] == "static_edges_bin"
        # Verify mixed `-500` (`i==0`) AND `(1<<63)+777` (`i==1`) BOTH survive two's-complement `UBIGINT` DGE1 encoding!
        import struct

        dge1_mixed = b"".join(bytes(bufs[0]) for m, bufs in sends if m.get("dtype") == "dge1" and bufs)
        assert struct.unpack_from("<Q", dge1_mixed, 32)[0] == ((-500) & 0xFFFFFFFFFFFFFFFF)
        assert struct.unpack_from("<Q", dge1_mixed, 40)[0] == hi_u64

        # Nullable `pa.Array` in `set_filtered_row_ids` drops nulls cleanly without float64 precision loss,
        # and oversize `10**400` in `selection_clause` catches `OverflowError`
        w.set_filtered_row_ids(pa.array([hi_u64, None], type=pa.uint64()))
        w.selection_clause = {
            "kind": "rect",
            "xField": "x",
            "yField": "y",
            "rect": {"minX": 10**400, "maxX": 1.0, "minY": 0.0, "maxY": 1.0},
        }
        assert w.selection_sql == ""

        # Small `<= 256` JSON `EdgeSpec` list emits `dtype == 'supersede_json'`
        sends.clear()
        w.set_edges(mixed_specs[:2])
        assert any(m.get("dtype") == "supersede_json" for m, _ in sends)

        # Categorical `VARCHAR` chart brush (`xField: "model"`) yields `selection_sql == ""` (no DuckDB crash)
        w.selection_clause = {
            "kind": "rect",
            "xField": "model",
            "yField": "y",
            "rect": {"minX": 0.0, "maxX": 2.0, "minY": -5.0, "maxY": 5.0},
        }
        assert w.selection_sql == ""
        assert w.query_selected().num_rows == 0

        # Numeric `UBIGINT >= 2^63` clicked_row formats `::UBIGINT`
        w.clicked_row = {"rowId": str(hi_u64), "dataX": 0.0, "dataY": 0.0, "attributes": {}}
        assert f"{hi_u64}::UBIGINT" in w.selection_sql

    # 2. `UBIGINT >= 2^63` as `src_id` in CSR + `1,100`-neighbor balanced `OR` cold enrichment
    n_big = 1_120
    u_ids = [hi_u64] + [i + 1 for i in range(n_big)]
    u_nodes_pq = tmp_path / "u_nodes.parquet"
    pq.write_table(
        pa.table(
            {
                "row_id": pa.array(sorted(u_ids), type=pa.uint64()),
                "x": np.linspace(0.0, 50.0, len(u_ids)),
                "y": np.linspace(-25.0, 25.0, len(u_ids)),
                "cold_bio": [f"Long cold biography text exceeding ninety six bytes for row {i} " * 3 for i in range(len(u_ids))],
                "embedding_vec": pa.array([[0.1, 0.2, 0.3] for _ in range(len(u_ids))], type=pa.list_(pa.float32())),
            }
        ),
        u_nodes_pq,
    )
    u_edges = pa.table(
        {
            "source_row_id": pa.array([hi_u64] * n_big, type=pa.uint64()),
            "target_row_id": pa.array([i + 1 for i in range(n_big)], type=pa.uint64()),
            "weight": np.linspace(1.0, 0.2, n_big),
        }
    )
    u_csr_pq = build_canonical_edges_parquet(
        u_edges,
        tmp_path / "u_csr.parquet",
        nodes=u_nodes_pq,
        x_column="x",
        y_column="y",
        row_group_size=512,
    )
    u_sc = dg.SidecarStore(u_nodes_pq)
    u_res = dg.DuckDbEdgeResolver(u_csr_pq, nodes_sidecar=u_sc, max_neighbors=n_big)
    try:
        assert len(u_res.resolve_ego_specs(hi_u64)) == n_big
        enriched = u_res.query_neighbors_arrow(hi_u64)
        assert enriched.num_rows == n_big
        assert "cold_bio" in enriched.column_names
        assert "embedding_vec" not in enriched.column_names  # Array/embedding skipped cleanly!
    finally:
        u_res.close()
        u_sc.close()
    u_csr_pq.unlink()

    # 3. `row_id`-less Parquet sidecar (`0 B` `:memory:` materialization via `file_row_number=true`),
    #    `OverflowError` guards (`float("inf")`), and 1:1 `None`-preserving cold Arrow enrichment
    no_rid_pq = tmp_path / "nodes_no_rid.parquet"
    pq.write_table(
        pa.table(
            {
                "x": [1.0, 2.0, 3.0],
                "y": [4.0, 5.0, 6.0],
                "label": ["n0", "n1", "n2"],
                "cold_note": [
                    "Cold text description exceeding ninety six bytes for synthesized row " + ("x" * 90) + f" #{k}"
                    for k in range(3)
                ],
            }
        ),
        no_rid_pq,
    )
    sc_no_rid = dg.SidecarStore(no_rid_pq)
    try:
        # Verify zero in-memory `_dg_sidecar_mat` table was created!
        mat_tables = sc_no_rid._con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name = '_dg_sidecar_mat'"
        ).fetchall()
        assert mat_tables == []
        scan_expr = sc_no_rid.parquet_scan_sql()
        assert scan_expr is not None and "file_row_number=true" in scan_expr
        assert sc_no_rid.columns == ["row_id", "x", "y", "label", "cold_note"]
        assert sc_no_rid.lookup_row(1)["label"] == "n1"
        assert "file_row_number" not in sc_no_rid.lookup_row(1)
        assert sc_no_rid.lookup_row(float("inf")) == {}  # type: ignore[arg-type]

        edges_for_no_rid = pa.table(
            {
                "source_row_id": ["0", "0", "bad_str"],
                "target_row_id": ["1", "2", "1"],
                "weight": [0.9, 0.7, 0.5],
            }
        )
        csr_no_rid_pq = build_canonical_edges_parquet(
            edges_for_no_rid,
            tmp_path / "csr_no_rid.parquet",
            nodes=sc_no_rid,
            x_column="x",
            y_column="y",
        )
        res_no_rid = dg.DuckDbEdgeResolver(csr_no_rid_pq, nodes_sidecar=sc_no_rid, max_neighbors=10)
        try:
            assert len(res_no_rid.resolve_ego_specs(0)) == 2
            assert res_no_rid.resolve_ego_specs(float("inf")) == []  # type: ignore[arg-type]

            # Direct check: `dst_id` containing `None` preserves exact 1:1 Arrow column length!
            csr_with_null_dst = pa.table(
                {
                    "src_id": pa.array([0, 0, 0], type=pa.uint64()),
                    "dst_id": pa.array([1, None, 2], type=pa.uint64()),
                    "weight": pa.array([0.9, 0.8, 0.7], type=pa.float64()),
                    "sx": pa.array([1.0, 1.0, 1.0], type=pa.float64()),
                    "sy": pa.array([4.0, 4.0, 4.0], type=pa.float64()),
                    "tx": pa.array([2.0, 0.0, 3.0], type=pa.float64()),
                    "ty": pa.array([5.0, 0.0, 6.0], type=pa.float64()),
                    "src_label": ["n0", "n0", "n0"],
                    "dst_label": ["n1", None, "n2"],
                }
            )
            enriched_null = res_no_rid._enrich_csr_neighbors_arrow(csr_with_null_dst)
            assert enriched_null.num_rows == 3
            assert enriched_null["cold_note"].to_pylist()[1] is None
            assert str(enriched_null["cold_note"].to_pylist()[0]).endswith("#1")
            assert str(enriched_null["cold_note"].to_pylist()[2]).endswith("#2")
        finally:
            res_no_rid.close()

        knn_no_rid = dg.DuckDbEdgeResolver(
            "2d_euclidean_knn", nodes_sidecar=sc_no_rid, x_column="x", y_column="y", max_neighbors=2
        )
        try:
            assert len(knn_no_rid.resolve_ego_specs(0)) == 2
        finally:
            knn_no_rid.close()

        with plot(
            sample,
            x="x",
            y="y",
            sidecar=no_rid_pq,
            edges=csr_no_rid_pq,
            static_edges=edges_for_no_rid,
            transport="comm",
        ) as w_nr:
            assert w_nr._latest_static_edges is not None
            w_nr.clicked_row = {"rowId": float("inf"), "dataX": 0.0, "dataY": 0.0, "attributes": {}}
            assert w_nr.selection_sql == ""
            assert w_nr.query_clicked_neighbors() is None
    finally:
        sc_no_rid.close()


def test_priority2_ego_focus_mode_hover_vs_click_limits_and_disc_kwargs(
    tmp_path: Path,
) -> None:
    """Verifies Priority 2 Commit 3:
    1. `point_shape` & `background_color` kwargs merge cleanly into `encoding`.
    2. `ego_focus_mode='isolate'` auto-raises click neighbor resolution (`max_click_neighbors=2048` default)
       while keeping `'hover'` capped at `max_ego_neighbors`.
    3. `max_neighbors_override` works identically across all 4 `DuckDbEdgeResolver` paths (CSR Parquet,
       `2d_euclidean_knn`, inline-XY DuckDB, and joined DuckDB) for both `resolve_ego_specs` and `query_neighbors_arrow`.
    """
    sample = _find_lmsys_sample(tmp_path)
    n_nodes = 140
    nodes_tbl = pa.table(
        {
            "row_id": pa.array(list(range(n_nodes)), type=pa.uint64()),
            "x": (np.cos(np.arange(n_nodes, dtype=np.float64) * 0.11) * 20.0).tolist(),
            "y": (np.sin(np.arange(n_nodes, dtype=np.float64) * 0.11) * 20.0).tolist(),
            "community": [f"c_{i % 4}" for i in range(n_nodes)],
        }
    )
    nodes_pq = tmp_path / "p2_nodes.parquet"
    pq.write_table(nodes_tbl, nodes_pq)

    hub_degree = 110
    raw_edges = pa.table(
        {
            "source_row_id": pa.array([0] * hub_degree, type=pa.uint64()),
            "target_row_id": pa.array(list(range(1, hub_degree + 1)), type=pa.uint64()),
            "weight": np.linspace(1.0, 0.1, hub_degree),
        }
    )
    csr_pq = build_canonical_edges_parquet(
        raw_edges,
        tmp_path / "p2_csr.parquet",
        nodes=nodes_pq,
        x_column="x",
        y_column="y",
        bidirectional=True,
    )

    sc = dg.SidecarStore(nodes_pq)
    try:
        # 1. Joined DuckDB path
        joined_res = dg.DuckDbEdgeResolver(
            raw_edges, nodes_sidecar=sc, x_column="x", y_column="y", max_neighbors=8
        )
        try:
            assert len(joined_res.resolve_ego_specs(0)) == 8
            assert len(joined_res.resolve_ego_specs(0, max_neighbors_override=95)) == 95
            assert joined_res.query_neighbors_arrow(0, max_neighbors_override=95).num_rows == 95
        finally:
            joined_res.close()

        # 2. Inline-XY DuckDB path
        inline_tbl = pa.table(
            {
                "source_row_id": pa.array([0] * hub_degree, type=pa.uint64()),
                "target_row_id": pa.array(list(range(1, hub_degree + 1)), type=pa.uint64()),
                "sx": [20.0] * hub_degree,
                "sy": [0.0] * hub_degree,
                "tx": [float(i) for i in range(1, hub_degree + 1)],
                "ty": [1.0] * hub_degree,
                "weight": np.linspace(1.0, 0.1, hub_degree),
            }
        )
        inline_res = dg.DuckDbEdgeResolver(inline_tbl, max_neighbors=8)
        try:
            assert len(inline_res.resolve_ego_specs(0)) == 8
            assert len(inline_res.resolve_ego_specs(0, max_neighbors_override=80)) == 80
            assert inline_res.query_neighbors_arrow(0, max_neighbors_override=80).num_rows == 80
        finally:
            inline_res.close()

        # 3. 2D Euclidean kNN path
        knn_res = dg.DuckDbEdgeResolver(
            "2d_euclidean_knn", nodes_sidecar=sc, x_column="x", y_column="y", max_neighbors=6
        )
        try:
            assert len(knn_res.resolve_ego_specs(0)) == 6
            assert len(knn_res.resolve_ego_specs(0, max_neighbors_override=45)) == 45
            assert knn_res.query_neighbors_arrow(0, max_neighbors_override=45).num_rows == 45
        finally:
            knn_res.close()
    finally:
        sc.close()

    # 4. Widget RPC hover (`max_ego_neighbors=12`) vs click (`ego_focus_mode='isolate'` -> all 110 neighbors!)
    with plot(
        sample,
        x="x",
        y="y",
        point_shape="disc",
        background_color="#121621",
        sidecar=nodes_pq,
        edges=csr_pq,
        ego_focus_mode="isolate",
        focus_unselected_opacity=0.14,
        max_ego_neighbors=12,
        transport="comm",
    ) as w:
        assert w.encoding.get("pointShape") == "disc"
        assert w.encoding.get("backgroundColor") == "#121621"
        assert w.ego_focus_mode == "isolate"
        assert w.focus_unselected_opacity == pytest.approx(0.14)

        sends: list[dict] = []
        w.send = lambda msg, buffers=None: sends.append(msg)  # type: ignore[method-assign]

        _dispatch_custom_msg(
            w,
            {
                "type": "resolve_edges",
                "reqId": "hov1",
                "rowId": 0,
                "trigger": "hover",
                "spatialX": 20.0,
                "spatialY": 0.0,
            },
        )
        assert len(sends[-1]["edges"]) == 12

        _dispatch_custom_msg(
            w,
            {
                "type": "resolve_edges",
                "reqId": "clk1",
                "rowId": 0,
                "trigger": "click",
                "spatialX": 20.0,
                "spatialY": 0.0,
            },
        )
        assert len(sends[-1]["edges"]) == hub_degree

        w.clicked_row = {"rowId": 0, "dataX": 20.0, "dataY": 0.0, "spatialX": 20.0, "spatialY": 0.0}
        nbr_tbl = w.query_clicked_neighbors()
        assert nbr_tbl is not None and nbr_tbl.num_rows == hub_degree

        # 5. Commit 4: `set_labels` & `set_label_style` normalize dicts and Arrow Tables safely (including > 2^53 IDs)
        hi_label_id = (1 << 60) + 9
        w.set_labels(
            [
                {
                    "id": hi_label_id,
                    "text": "  Condensed Matter  ",
                    "x": 1.5,
                    "y": -2.5,
                    "priority": 100,
                    "colorHex": "#38bdf8",
                    "kind": "cluster",
                    "zoomRange": [0.5, 8.0],
                    "attributes": {"x_ncvis": 3.0, "y_ncvis": -1.0, "bad_nan": float("nan")},
                },
                {"text": "   ", "x": 0.0, "y": 0.0},
                {"text": "BadCoords", "x": float("inf"), "y": 0.0},
            ],
            style={"maxVisible": 24, "labelField": "community"},
        )
        assert len(w.labels) == 1
        assert w.labels[0]["id"] == str(hi_label_id)
        assert w.labels[0]["text"] == "Condensed Matter"
        assert w.labels[0]["colorHex"] == 0x38BDF8
        assert "bad_nan" not in w.labels[0]["attributes"]
        assert w.label_style == {"maxVisible": 24, "labelField": "community"}

        arrow_labels = pa.table(
            {
                "row_id": pa.array([1, 2], type=pa.uint64()),
                "label": ["Hub A", "Hub B"],
                "x": [0.0, 5.0],
                "y": [1.0, -1.0],
                "priority": [10.0, 5.0],
            }
        )
        w.set_labels(arrow_labels)
        assert [item["text"] for item in w.labels] == ["Hub A", "Hub B"]
        w.set_label_style({"maxVisible": 16})
        assert w.label_style == {"maxVisible": 16}
        w.set_labels(None)
        assert w.labels == []


def test_arxiv_research_network_atlas_layout_and_computed_groups_wording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 3: Peripheral small groups in `marimo_research_network.py` stay cohesive, non-overlapping,
    and under 1% median map-width link length, with honest `'24 computed groups'` wording."""
    nb_path = Path(__file__).resolve().parents[1] / "examples" / "marimo_research_network.py"
    src_text = nb_path.read_text(encoding="utf-8")
    assert '"24 computed groups"' in src_text
    assert '"24 Research Communities"' not in src_text
    assert "p2_arxiv_net_v3" in src_text

    monkeypatch.setenv("PYDEEPGRAPH_CACHE_DIR", str(tmp_path))
    import importlib.util

    spec = importlib.util.spec_from_file_location("_marimo_research_network_check", nb_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Execute the first two Marimo cells (imports -> asset builder) to materialize `nodes_pq`
    cells = list(mod.app._cell_manager.cell_data())
    _, defs0 = cells[0].cell.run()
    cell1_kwargs = {k: v for k, v in defs0.items() if k in cells[1].cell._cell.refs}
    _, defs1 = cells[1].cell.run(**cell1_kwargs)
    nodes_tbl = pq.read_table(defs1["net_nodes_pq"])
    raw_tbl = pq.read_table(defs1["network_input_pq"])

    x = nodes_tbl["x"].to_numpy()
    y = nodes_tbl["y"].to_numpy()
    x_atlas = nodes_tbl["x_atlas"].to_numpy()
    y_atlas = nodes_tbl["y_atlas"].to_numpy()
    communities = nodes_tbl["community"].to_pylist()
    n_nodes = len(x)

    u_raw = raw_tbl["source_id"].to_numpy()
    v_raw = raw_tbl["target_id"].to_numpy()
    w_raw = raw_tbl["weight"].to_numpy()
    valid = (u_raw != v_raw) & np.isfinite(w_raw) & (w_raw > 0)
    u = np.minimum(u_raw[valid], v_raw[valid]).astype(np.int32)
    v = np.maximum(u_raw[valid], v_raw[valid]).astype(np.int32)

    is_periph = np.array([c == "Independent Groups" for c in communities], dtype=bool)
    assert int(is_periph.sum()) == 2865

    parent = np.arange(n_nodes, dtype=np.int32)

    def _find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = int(parent[idx])
        return idx

    p_edges = is_periph[u] & is_periph[v]
    for eu, ev in zip(u[p_edges].tolist(), v[p_edges].tolist(), strict=False):
        ru, rv = _find(int(eu)), _find(int(ev))
        if ru != rv:
            parent[rv] = ru

    groups: dict[int, list[int]] = {}
    for nid in np.flatnonzero(is_periph).tolist():
        groups.setdefault(_find(int(nid)), []).append(int(nid))
    assert len(groups) == 1187

    centers: list[tuple[float, float]] = []
    radii: list[float] = []
    for members in groups.values():
        idx_arr = np.asarray(members, dtype=np.int32)
        rel_orig_x = (x[idx_arr] - float(np.mean(x[idx_arr]))) * 0.78
        rel_orig_y = (y[idx_arr] - float(np.mean(y[idx_arr]))) * 0.78
        cx_g = float(np.mean(x_atlas[idx_arr]))
        cy_g = float(np.mean(y_atlas[idx_arr]))
        rel_atlas_x = x_atlas[idx_arr] - cx_g
        rel_atlas_y = y_atlas[idx_arr] - cy_g
        np.testing.assert_allclose(rel_atlas_x, rel_orig_x, atol=1e-9)
        np.testing.assert_allclose(rel_atlas_y, rel_orig_y, atol=1e-9)
        centers.append((cx_g, cy_g))
        radii.append(float(np.hypot(rel_atlas_x, rel_atlas_y).max()) if len(idx_arr) > 1 else 0.0)

    c_xy = np.asarray(centers, dtype=np.float64)
    r_arr = np.asarray(radii, dtype=np.float64)
    overlap_pairs = 0
    for i in range(len(r_arr)):
        dists = np.hypot(c_xy[i + 1 :, 0] - c_xy[i, 0], c_xy[i + 1 :, 1] - c_xy[i, 1])
        overlap_pairs += int(np.sum(dists <= r_arr[i] + r_arr[i + 1 :] + 1e-6))
    assert overlap_pairs == 0

    atlas_width = float(max(x_atlas.max() - x_atlas.min(), y_atlas.max() - y_atlas.min()))
    periph_link_lengths = np.hypot(x_atlas[u[p_edges]] - x_atlas[v[p_edges]], y_atlas[u[p_edges]] - y_atlas[v[p_edges]])
    median_pct = float(np.median(periph_link_lengths) / atlas_width * 100.0)
    assert median_pct < 1.0


def test_set_labels_folds_flat_table_columns_and_syncs_focus_neighbors(tmp_path: Path) -> None:
    sample = _find_lmsys_sample(tmp_path)
    big_int = (1 << 56) + 77
    lbl_table = pa.table(
        {
            "row_id": [10, 20],
            "label": ["Cluster Alpha", "Author Beta"],
            "x": [1.25, -3.5],
            "y": [4.0, 2.75],
            "priority": [500.0, 42.0],
            "kind": ["cluster", "node"],
            "x_atlas": [11.5, -18.25],
            "y_atlas": [9.0, 14.5],
            "community": ["Uchida · Cheong", "Stanley · Havlin"],
            "degree": [38.0, float("nan")],
            "external_u64": [big_int, 99],
            "missing_note": [None, "hub"],
        }
    )

    con = duckdb.connect(":memory:")
    try:
        con.register("lbl_src", lbl_table)
        rel = con.sql("SELECT * FROM lbl_src")
        with plot(
            sample,
            point_shape="disc",
            max_disc_pixels=None,
            edge_style={"opacity": 0.85, "animatePulse": True, "directed": True},
            hover_edge_style={"opacity": 0.85, "animatePulse": True},
            max_ego_neighbors=24,
            transport="comm",
        ) as w:
            assert w.encoding["pointShape"] == "disc"
            assert w.encoding["maxDiscPixels"] is None
            assert w.hover_edge_style == {"opacity": 0.85, "animatePulse": True}
            w.set_hover_edge_style({"opacity": 0.9, "directed": True})
            assert w.hover_edge_style == {"opacity": 0.9, "directed": True}

            # `set_edges(..., style=...)` applies static-only style via `static_edges_bin` without clobbering `w.edge_style`
            sent_custom: list[dict[str, object]] = []
            orig_send = w.send
            w.send = lambda msg, buffers=None: sent_custom.append(dict(msg)) or orig_send(msg, buffers=buffers)  # type: ignore[method-assign]
            w.set_edges(
                [{"source": {"x": 0.0, "y": 0.0}, "target": {"x": 1.0, "y": 1.0}}],
                style={"opacity": 0.30, "directed": False, "animatePulse": False},
            )
            assert w.edge_style == {"opacity": 0.85, "animatePulse": True, "directed": True}
            assert sent_custom[-1]["type"] == "static_edges_bin"
            assert sent_custom[-1]["style"] == {
                "opacity": 0.30,
                "directed": False,
                "animatePulse": False,
            }
            w.set_edges([])
            assert w.edge_style == {"opacity": 0.85, "animatePulse": True, "directed": True}

            # Arrow Table input
            w.set_labels(lbl_table)
            assert len(w.labels) == 2
            assert w.labels[0]["id"] == 10
            assert w.labels[0]["text"] == "Cluster Alpha"
            assert w.labels[0]["attributes"] == {
                "x_atlas": 11.5,
                "y_atlas": 9.0,
                "community": "Uchida · Cheong",
                "degree": 38.0,
                "external_u64": str(big_int),
            }
            # NaN & None stripped cleanly on row 1
            assert w.labels[1]["attributes"] == {
                "x_atlas": -18.25,
                "y_atlas": 14.5,
                "community": "Stanley · Havlin",
                "external_u64": 99,
                "missing_note": "hub",
            }

            # DuckDB relation, Pandas DataFrame, and Polars DataFrame produce identical folded attributes
            w.set_labels(rel)
            assert w.labels[0]["attributes"]["community"] == "Uchida · Cheong"
            w.set_labels(pd.DataFrame({"text": ["P"], "x": [0.0], "y": [1.0], "x_ncvis": [3.5]}))
            assert w.labels[0]["attributes"] == {"x_ncvis": 3.5}
            w.set_labels(pl.DataFrame({"text": ["Q"], "x": [0.0], "y": [1.0], "y_ncvis": [-2.25]}))
            assert w.labels[0]["attributes"] == {"y_ncvis": -2.25}

            # `_max_click_neighbors` updates BEFORE `ego_focus_mode` observer fires and restores on `"arcs"`
            observed_click_limits: list[tuple[str, int]] = []
            w.observe(
                lambda ch: observed_click_limits.append((str(ch["new"]), w._max_click_neighbors)),
                names=["ego_focus_mode"],
            )
            w.set_ego_focus_mode("isolate")
            w.set_ego_focus_mode("arcs")
            assert observed_click_limits == [("isolate", 2048), ("arcs", 24)]

        with plot(
            sample,
            keep_columns=["clusters_14", "num_of_tokens", "nonexistent_col"],
            max_tile_cache_bytes=256 * 1024 * 1024,
            transport="comm",
        ) as w_kept:
            assert w_kept.keep_columns == ["clusters_14", "num_of_tokens", "nonexistent_col"]
            assert w_kept.max_tile_cache_bytes == 256 * 1024 * 1024
            w_kept.keep_columns = []
            assert w_kept.keep_columns == []
    finally:
        con.close()
