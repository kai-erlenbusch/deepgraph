from __future__ import annotations

import json
import math
import os
import threading
import uuid
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import duckdb
import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ._ingest import (
    MAX_JS_SAFE_INT,
    SidecarStore,
    _json_safe_value,
    _register_open_parquet_path,
    _to_arrow_table,
    _unregister_open_parquet_path,
    quote_sql_ident,
)

EUCLIDEAN_KNN_MODES = frozenset({"2d_euclidean_knn", "euclidean_knn", "knn"})
DEPRECATED_SPATIAL_KNN_MODES = frozenset({"spatial_knn"})

_COLD_ATTR_DENYLIST = frozenset(
    {
        "content",
        "prompt",
        "response",
        "text",
        "summary",
        "record_summary",
        "raw_text",
        "body",
        "transcript",
        "description",
        "embedding",
        "vector",
    }
)


def _format_js_row_id(val: int) -> int | str:
    return val if abs(val) <= MAX_JS_SAFE_INT else str(val)


def _sql_escape_str(val: str) -> str:
    return val.replace("'", "''")


def _decode_pq_kv_metadata(meta: dict[bytes, bytes] | None) -> dict[str, str]:
    if not meta:
        return {}
    out: dict[str, str] = {}
    for k, v in meta.items():
        ks = k.decode("utf-8", errors="replace") if isinstance(k, (bytes, bytearray)) else str(k)
        vs = v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else str(v)
        out[ks] = vs
    return out


def _select_hot_node_attr_cols(
    con: duckdb.DuckDBPyConnection,
    nodes_expr: str,
    node_cols: list[str],
    excluded_cols: set[str],
) -> list[str]:
    """Selects compact numeric/categorical node columns (`VARCHAR <= 96 B` over a 64-row sample)
    while excluding free-text/blob/nested columns so hover CSR reads never pull multi-KB strings."""
    schema_rel = con.sql(f"SELECT * FROM {nodes_expr} LIMIT 0")
    col_types = {
        c: str(t).upper() for c, t in zip(schema_rel.columns, schema_rel.types, strict=False)
    }
    selected: list[str] = []
    for col in node_cols:
        if col in excluded_cols or col.lower() in _COLD_ATTR_DENYLIST:
            continue
        t_up = col_types.get(col, "")
        if "[" in t_up or any(
            bad in t_up
            for bad in ("BLOB", "BYTEA", "BINARY", "STRUCT", "MAP", "ARRAY", "LIST", "JSON")
        ):
            continue
        if "CHAR" in t_up or t_up in ("STRING", "TEXT", "UTF8"):
            q_col = quote_sql_ident(col)
            rows = con.execute(
                f"SELECT coalesce(max(strlen({q_col})), 0) "
                f"FROM (SELECT {q_col} FROM {nodes_expr} WHERE {q_col} IS NOT NULL LIMIT 64) _dg_samp"
            ).fetchall()
            max_len = int(rows[0][0]) if rows and rows[0][0] is not None else 0
            if max_len > 96:
                continue
        selected.append(col)
    return selected


def _build_balanced_or_eq(col_sql: str, cast_t: str, count: int) -> str:
    """Builds a balanced binary-tree parenthesized `OR` predicate (`depth <= ceil(log2(count))`)
    so even `count > 1000` never triggers DuckDB's `max_expression_depth = 1000` while preserving
    row-group zonemap pruning without `InClauseRewriter`'s `MARK`-join full-table scan."""
    leaves = [f"{col_sql} = CAST(? AS {cast_t})" for _ in range(count)]
    while len(leaves) > 1:
        next_level: list[str] = []
        for i in range(0, len(leaves), 2):
            if i + 1 < len(leaves):
                next_level.append(f"({leaves[i]} OR {leaves[i + 1]})")
            else:
                next_level.append(leaves[i])
        leaves = next_level
    return leaves[0] if leaves else "FALSE"


def _resolve_edge_endpoints(
    edge_cols: set[str],
    source_col: str,
    target_col: str,
) -> tuple[str, str]:
    if source_col in edge_cols and target_col in edge_cols:
        return (source_col, target_col)
    for sc, tc in [
        ("source_row_id", "target_row_id"),
        ("src_id", "dst_id"),
        ("source", "target"),
        ("src", "dst"),
        ("u", "v"),
    ]:
        if sc in edge_cols and tc in edge_cols:
            return (sc, tc)
    raise ValueError(
        f"Edge table missing ({source_col}, {target_col}); found {sorted(edge_cols)}"
    )


def build_canonical_edges_parquet(
    edges: Any,
    output_path: str | os.PathLike[str],
    *,
    nodes: Any | None = None,
    x_column: str = "x",
    y_column: str = "y",
    row_id_column: str = "row_id",
    source_col: str = "source_row_id",
    target_col: str = "target_row_id",
    weight_col: str | None = "weight",
    directed_col: str | None = None,
    color_col: str | None = None,
    bidirectional: bool = False,
    inline_node_cols: list[str] | None = None,
    row_group_size: int = 8_192,
) -> Path:
    """
    Writes a co-sorted out-of-core CSR Parquet edge table (`ORDER BY src_id ASC, weight DESC, dst_id ASC`)
    with `ROW_GROUP_SIZE = 8,192`, tight `src_id` zonemaps, and inlined hot endpoint attributes
    (`src_<col>`, `dst_<col>`) so `DuckDbEdgeResolver` resolves 1-hop ego neighborhoods in `< 5 ms`
    via `ParquetFile.read_row_groups(...)` with `0` `nodes.parquet` reads on hover.
    """
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rg_size = max(512, int(row_group_size))

    con = duckdb.connect(":memory:")
    con.execute("SET parquet_metadata_cache = true;")
    try:
        if isinstance(edges, (str, os.PathLike)):
            ep = _sql_escape_str(str(Path(edges).resolve()))
            raw_edges_expr = f"read_parquet('{ep}')"
        elif isinstance(edges, duckdb.DuckDBPyRelation):
            con.register("_dg_csr_edges_in", _to_arrow_table(edges))
            raw_edges_expr = "_dg_csr_edges_in"
        elif isinstance(edges, pa.Table):
            con.register("_dg_csr_edges_in", edges)
            raw_edges_expr = "_dg_csr_edges_in"
        elif isinstance(edges, list):
            con.register("_dg_csr_edges_in", pa.Table.from_pylist(edges))
            raw_edges_expr = "_dg_csr_edges_in"
        else:
            nw_df = nw.from_native(edges, pass_through=False)
            if isinstance(nw_df, nw.LazyFrame):
                nw_df = nw_df.collect()
            con.register("_dg_csr_edges_in", nw_df.to_arrow())
            raw_edges_expr = "_dg_csr_edges_in"

        edge_rel = con.sql(f"SELECT * FROM {raw_edges_expr} LIMIT 0")
        edge_cols = set(edge_rel.columns)
        sc_name, tc_name = _resolve_edge_endpoints(edge_cols, source_col, target_col)
        q_src = quote_sql_ident(sc_name)
        q_dst = quote_sql_ident(tc_name)

        if weight_col and weight_col in edge_cols:
            qw = quote_sql_ident(weight_col)
            w_expr = (
                f"CASE WHEN isfinite(TRY_CAST({qw} AS DOUBLE)) "
                f"THEN CAST({qw} AS DOUBLE) ELSE 1.0 END"
            )
        else:
            w_expr = "1.0::DOUBLE"

        has_dir_col = bool(directed_col and directed_col in edge_cols)
        has_color_col = bool(color_col and color_col in edge_cols)
        dir_expr = (
            f"COALESCE(TRY_CAST({quote_sql_ident(directed_col)} AS BOOLEAN), {str(not bidirectional).upper()})"  # type: ignore[arg-type]
            if has_dir_col
            else None
        )
        color_expr = (
            f"TRY_CAST({quote_sql_ident(color_col)} AS UINTEGER)"  # type: ignore[arg-type]
            if has_color_col
            else None
        )

        use_short_xy = {"sx", "sy", "tx", "ty"}.issubset(edge_cols)
        has_long_xy = {"source_x", "source_y", "target_x", "target_y"}.issubset(edge_cols)
        has_inline_xy = use_short_xy or has_long_xy

        nodes_expr: str | None = None
        node_cols: list[str] = []
        if nodes is not None:
            if isinstance(nodes, SidecarStore):
                scan_sql = nodes.parquet_scan_sql()
                if scan_sql is not None:
                    nodes_expr = scan_sql
                    node_cols = nodes.columns
                else:
                    ntbl = nodes.query_where(None, limit=None)
                    con.register("_dg_csr_nodes_in", ntbl)
                    nodes_expr = "_dg_csr_nodes_in"
                    node_cols = list(ntbl.column_names)
            elif isinstance(nodes, (str, os.PathLike)):
                npq = _sql_escape_str(str(Path(nodes).resolve()))
                nodes_expr = f"read_parquet('{npq}')"
                node_cols = list(con.sql(f"SELECT * FROM {nodes_expr} LIMIT 0").columns)
                if row_id_column not in node_cols:
                    q_nrid_syn = quote_sql_ident(row_id_column)
                    if all(c.lower() != "file_row_number" for c in node_cols):
                        nodes_expr = (
                            f"(SELECT CAST(file_row_number AS UBIGINT) AS {q_nrid_syn}, "
                            f"* EXCLUDE (file_row_number) "
                            f"FROM read_parquet('{npq}', file_row_number=true))"
                        )
                    else:
                        nodes_expr = (
                            f"(SELECT (row_number() OVER () - 1)::UBIGINT AS {q_nrid_syn}, * "
                            f"FROM read_parquet('{npq}'))"
                        )
                    node_cols = [row_id_column, *node_cols]
            elif isinstance(nodes, duckdb.DuckDBPyRelation):
                ntbl = _to_arrow_table(nodes)
                con.register("_dg_csr_nodes_in", ntbl)
                nodes_expr = "_dg_csr_nodes_in"
                node_cols = list(ntbl.column_names)
            elif isinstance(nodes, pa.Table):
                con.register("_dg_csr_nodes_in", nodes)
                nodes_expr = "_dg_csr_nodes_in"
                node_cols = list(nodes.column_names)
            else:
                nw_n = nw.from_native(nodes, pass_through=False)
                if isinstance(nw_n, nw.LazyFrame):
                    nw_n = nw_n.collect()
                ntbl = nw_n.to_arrow()
                con.register("_dg_csr_nodes_in", ntbl)
                nodes_expr = "_dg_csr_nodes_in"
                node_cols = list(ntbl.column_names)

        if not has_inline_xy and nodes_expr is None:
            raise ValueError(
                "build_canonical_edges_parquet requires either inline (source_x, source_y, target_x, target_y) "
                "columns or nodes=<nodes_table_or_parquet>."
            )

        # Determine UBIGINT vs BIGINT ID type
        src_t = str(con.sql(f"SELECT {q_src} FROM {raw_edges_expr} LIMIT 0").types[0]).upper()
        dst_t = str(con.sql(f"SELECT {q_dst} FROM {raw_edges_expr} LIMIT 0").types[0]).upper()
        if src_t.startswith("U") and dst_t.startswith("U"):
            id_sql_type = "UBIGINT"
        else:
            probe_rows = con.execute(
                f"SELECT "
                f"least(min(TRY_CAST({q_src} AS BIGINT)), min(TRY_CAST({q_dst} AS BIGINT))), "
                f"greatest(max(TRY_CAST({q_src} AS UBIGINT)), max(TRY_CAST({q_dst} AS UBIGINT))) "
                f"FROM {raw_edges_expr}"
            ).fetchall()
            min_signed = probe_rows[0][0] if probe_rows else None
            max_unsigned = probe_rows[0][1] if probe_rows else None
            has_neg = min_signed is not None and int(min_signed) < 0
            has_hi_u64 = max_unsigned is not None and int(max_unsigned) >= (1 << 63)
            if has_neg and has_hi_u64:
                raise ValueError(
                    "Cannot mix negative signed int64 IDs and unsigned uint64 IDs >= 2^63 in a single sorted CSR edge table."
                )
            id_sql_type = "BIGINT" if has_neg else "UBIGINT"

        chosen_inline_cols: list[str] = []
        if nodes_expr is not None:
            if row_id_column not in node_cols:
                raise ValueError(
                    f"Nodes table missing row_id_column='{row_id_column}'; found {node_cols}"
                )
            if not has_inline_xy and (x_column not in node_cols or y_column not in node_cols):
                raise ValueError(
                    f"Nodes table missing ({x_column}, {y_column}); found {node_cols}"
                )
            excluded = {row_id_column, x_column, y_column, "id"}
            if inline_node_cols is not None:
                chosen_inline_cols = [
                    c for c in inline_node_cols if c in node_cols and c not in excluded
                ]
            else:
                chosen_inline_cols = _select_hot_node_attr_cols(
                    con, nodes_expr, node_cols, excluded
                )

        extra_edge_proj: list[str] = []
        extra_edge_cols: list[str] = []
        if dir_expr is not None:
            extra_edge_proj.append(f"{dir_expr} AS edge_directed")
            extra_edge_cols.append("edge_directed")
        if color_expr is not None:
            extra_edge_proj.append(f"{color_expr} AS edge_color_hex")
            extra_edge_cols.append("edge_color_hex")

        if nodes_expr is not None and (not has_inline_xy or chosen_inline_cols):
            q_nrid = quote_sql_ident(row_id_column)
            if has_inline_xy:
                sx_col = "sx" if use_short_xy else "source_x"
                sy_col = "sy" if use_short_xy else "source_y"
                tx_col = "tx" if use_short_xy else "target_x"
                ty_col = "ty" if use_short_xy else "target_y"
                xy_sel = (
                    f"CAST(e.{quote_sql_ident(sx_col)} AS DOUBLE) AS sx, "
                    f"CAST(e.{quote_sql_ident(sy_col)} AS DOUBLE) AS sy, "
                    f"CAST(e.{quote_sql_ident(tx_col)} AS DOUBLE) AS tx, "
                    f"CAST(e.{quote_sql_ident(ty_col)} AS DOUBLE) AS ty"
                )
            else:
                qx = quote_sql_ident(x_column)
                qy = quote_sql_ident(y_column)
                xy_sel = (
                    f"CAST(s.{qx} AS DOUBLE) AS sx, CAST(s.{qy} AS DOUBLE) AS sy, "
                    f"CAST(t.{qx} AS DOUBLE) AS tx, CAST(t.{qy} AS DOUBLE) AS ty"
                )

            inline_sel_parts: list[str] = []
            for c in chosen_inline_cols:
                qc = quote_sql_ident(c)
                inline_sel_parts.append(f"s.{qc} AS {quote_sql_ident('src_' + c)}")
                inline_sel_parts.append(f"t.{qc} AS {quote_sql_ident('dst_' + c)}")

            e_extra_cols = [
                *(["sx", "sy", "tx", "ty"] if use_short_xy else []),
                *(["source_x", "source_y", "target_x", "target_y"] if has_long_xy else []),
                *([directed_col] if has_dir_col and directed_col else []),
                *([color_col] if has_color_col and color_col else []),
            ]
            # Deduplicate while preserving order in case e.g. `color_col == "sx"`
            e_extra_unique = [
                c for c in dict.fromkeys(e_extra_cols) if c not in {"src_id", "dst_id", "weight"}
            ]
            e_extra_sql = (
                ", " + ", ".join(quote_sql_ident(c) for c in e_extra_unique)
                if e_extra_unique
                else ""
            )

            base_joined_sql = (
                f"SELECT * FROM ("
                f"  SELECT e.src_id, e.dst_id, e.weight, {xy_sel}"
                + (
                    f", COALESCE(TRY_CAST(e.{quote_sql_ident(directed_col)} AS BOOLEAN), {str(not bidirectional).upper()}) AS edge_directed"  # type: ignore[arg-type]
                    if has_dir_col and directed_col
                    else ""
                )
                + (
                    f", TRY_CAST(e.{quote_sql_ident(color_col)} AS UINTEGER) AS edge_color_hex"  # type: ignore[arg-type]
                    if has_color_col and color_col
                    else ""
                )
                + (", " + ", ".join(inline_sel_parts) if inline_sel_parts else "")
                + f"  FROM ("
                f"    SELECT TRY_CAST({q_src} AS {id_sql_type}) AS src_id, "
                f"    TRY_CAST({q_dst} AS {id_sql_type}) AS dst_id, "
                f"    {w_expr} AS weight{e_extra_sql} "
                f"    FROM {raw_edges_expr}"
                f"  ) e "
                f"  JOIN {nodes_expr} s ON TRY_CAST(s.{q_nrid} AS {id_sql_type}) = e.src_id "
                f"  JOIN {nodes_expr} t ON TRY_CAST(t.{q_nrid} AS {id_sql_type}) = e.dst_id "
                f"  WHERE e.src_id IS NOT NULL AND e.dst_id IS NOT NULL"
                f") _dg_joined_csr "
                f"WHERE isfinite(sx) AND isfinite(sy) AND isfinite(tx) AND isfinite(ty)"
            )
        else:
            sx_col = "sx" if use_short_xy else "source_x"
            sy_col = "sy" if use_short_xy else "source_y"
            tx_col = "tx" if use_short_xy else "target_x"
            ty_col = "ty" if use_short_xy else "target_y"
            tail_sql = (", " + ", ".join(extra_edge_proj)) if extra_edge_proj else ""
            base_joined_sql = (
                f"SELECT * FROM ("
                f"  SELECT TRY_CAST({q_src} AS {id_sql_type}) AS src_id, "
                f"  TRY_CAST({q_dst} AS {id_sql_type}) AS dst_id, "
                f"  {w_expr} AS weight, "
                f"  CAST({quote_sql_ident(sx_col)} AS DOUBLE) AS sx, "
                f"  CAST({quote_sql_ident(sy_col)} AS DOUBLE) AS sy, "
                f"  CAST({quote_sql_ident(tx_col)} AS DOUBLE) AS tx, "
                f"  CAST({quote_sql_ident(ty_col)} AS DOUBLE) AS ty"
                f"{tail_sql} "
                f"  FROM {raw_edges_expr}"
                f") _dg_inline WHERE src_id IS NOT NULL AND dst_id IS NOT NULL "
                f"AND isfinite(sx) AND isfinite(sy) AND isfinite(tx) AND isfinite(ty)"
            )

        con.execute(f"CREATE TEMP VIEW _dg_csr_fwd AS {base_joined_sql}")

        if bidirectional:
            rev_extra_parts = [quote_sql_ident(ec) for ec in extra_edge_cols]
            rev_inline_parts: list[str] = []
            for c in chosen_inline_cols:
                rev_inline_parts.append(
                    f"{quote_sql_ident('dst_' + c)} AS {quote_sql_ident('src_' + c)}"
                )
                rev_inline_parts.append(
                    f"{quote_sql_ident('src_' + c)} AS {quote_sql_ident('dst_' + c)}"
                )
            rev_tail = [*rev_extra_parts, *rev_inline_parts]
            rev_tail_sql = (", " + ", ".join(rev_tail)) if rev_tail else ""
            union_sql = (
                f"SELECT * FROM _dg_csr_fwd "
                f"UNION ALL "
                f"SELECT dst_id AS src_id, src_id AS dst_id, weight, "
                f"tx AS sx, ty AS sy, sx AS tx, sy AS ty{rev_tail_sql} "
                f"FROM _dg_csr_fwd WHERE src_id <> dst_id"
            )
        else:
            union_sql = "SELECT * FROM _dg_csr_fwd"

        kv_inline_json_raw = json.dumps(chosen_inline_cols)
        kv_inline_json = _sql_escape_str(kv_inline_json_raw)
        bidir_flag = "1" if bidirectional else "0"
        tmp_out = out_path.with_name(f"{out_path.stem}_{uuid.uuid4().hex[:8]}.tmp.parquet")
        tmp_esc = _sql_escape_str(str(tmp_out))
        sorted_query_sql = (
            f"SELECT * FROM ({union_sql}) _dg_all "
            f"ORDER BY src_id ASC, weight DESC, dst_id ASC"
        )
        try:
            if rg_size >= 2048:
                con.execute(
                    f"COPY ({sorted_query_sql}) TO '{tmp_esc}' ("
                    f"  FORMAT PARQUET, "
                    f"  ROW_GROUP_SIZE {rg_size}, "
                    f"  KV_METADATA {{"
                    f"    dg_canonical_csr: '1', "
                    f"    dg_bidirectional_expanded: '{bidir_flag}', "
                    f"    dg_inline_node_cols: '{kv_inline_json}', "
                    f"    dg_id_type: '{id_sql_type}'"
                    f"  }}"
                    f")"
                )
            else:
                # DuckDB's minimum Parquet flush quantum is STANDARD_VECTOR_SIZE (2,048);
                # stream RecordBatches through ParquetWriter when caller requests < 2,048 rows/RG.
                rel = con.sql(sorted_query_sql)
                reader = (
                    rel.to_arrow_reader(batch_size=rg_size)
                    if hasattr(rel, "to_arrow_reader")
                    else rel.fetch_arrow_reader(batch_size=rg_size)
                )
                kv_bytes = {
                    b"dg_canonical_csr": b"1",
                    b"dg_bidirectional_expanded": bidir_flag.encode("utf-8"),
                    b"dg_inline_node_cols": kv_inline_json_raw.encode("utf-8"),
                    b"dg_id_type": id_sql_type.encode("utf-8"),
                }
                merged_meta = dict(reader.schema.metadata or {})
                merged_meta.update(kv_bytes)
                target_schema = reader.schema.with_metadata(merged_meta)
                with pq.ParquetWriter(tmp_out, target_schema, compression="zstd") as writer:
                    for batch in reader:
                        if batch.num_rows > 0:
                            writer.write_batch(
                                pa.RecordBatch.from_arrays(batch.columns, schema=target_schema),
                                row_group_size=rg_size,
                            )
            tmp_out.replace(out_path)
        finally:
            tmp_out.unlink(missing_ok=True)
        return out_path
    finally:
        con.close()


class DuckDbEdgeResolver:
    """
    Indexed DuckDB / Out-of-Core Parquet CSR 1-hop ego-network & exact 2D Euclidean kNN resolver.

    Supports four backing modes:
    1. Canonical CSR Parquet (`build_canonical_edges_parquet`): zero-materialization out-of-core
       multi-row-group `pyarrow.parquet.ParquetFile.read_row_groups(...)` (`< 5 ms` per hover/click,
       `0` `nodes.parquet` reads on hover).
    2. `edges="2d_euclidean_knn"` (or `"knn"`): provably exact inscribed-ball 2D Euclidean kNN over
       `(x, y)`-sorted `_dg_nodes` (`"spatial_knn"` retained with `DeprecationWarning`).
    3. Pre-joined coordinate columns (`source_x`, `source_y`, `target_x`, `target_y`) on an edge table.
    4. Joining `(source_col, target_col)` against a node `SidecarStore` carrying `(row_id, x, y, ...)`.
    """

    def __init__(
        self,
        edges: Any,
        *,
        nodes_sidecar: SidecarStore | None = None,
        x_column: str = "x",
        y_column: str = "y",
        row_id_column: str = "row_id",
        source_col: str = "source_row_id",
        target_col: str = "target_row_id",
        weight_col: str | None = "weight",
        bidirectional: bool = False,
        max_neighbors: int = 64,
    ) -> None:
        self.source_col = source_col
        self.target_col = target_col
        self.weight_col = weight_col
        self.bidirectional = bidirectional
        self.max_neighbors = max(1, int(max_neighbors))
        self.x_column = x_column
        self.y_column = y_column
        self.row_id_column = row_id_column

        self._lock = threading.Lock()
        self._con = duckdb.connect(":memory:")
        self._con.execute("SET parquet_metadata_cache = true;")

        mode_str = edges.strip().lower() if isinstance(edges, str) else ""
        if mode_str in DEPRECATED_SPATIAL_KNN_MODES:
            warnings.warn(
                "edges='spatial_knn' is deprecated and will be removed in v1.0.0; "
                "use edges='2d_euclidean_knn' (exact 2D coordinates, not high-dimensional cosine kNN).",
                DeprecationWarning,
                stacklevel=2,
            )
            self._is_spatial_knn = True
        else:
            self._is_spatial_knn = mode_str in EUCLIDEAN_KNN_MODES

        self._has_inline_xy = False
        self._inline_attr_cols: list[str] = []
        self._inline_has_color = False
        self._has_node_table = False
        self._id_sql_type = "UBIGINT"
        self._node_attr_cols: list[str] = []
        self._nodes_sidecar: SidecarStore | None = nodes_sidecar
        self._spatial_diag = 100.0

        # Out-of-core Parquet CSR state
        self._registered_parquet_path: Path | None = None
        self._csr_pq_file: pq.ParquetFile | None = None
        self._csr_rg_bounds: list[tuple[int, int, int]] = []
        self._csr_inline_cols: list[str] = []
        self._csr_has_dir_col: bool = False
        self._csr_has_color_col: bool = False
        self._csr_read_cols: list[str] = []
        self._csr_id_pa_type: pa.DataType = pa.uint64()
        self._csr_duck_fallback_expr: str | None = None
        self._closed = False

        try:
            self._setup_tables(edges, nodes_sidecar)
        except Exception:
            self.close()
            raise

    def _bind_id_param(self, rid: int) -> Any:
        if isinstance(rid, bool):
            return None
        if self._id_sql_type == "UBIGINT":
            if rid < 0 or rid > 0xFFFFFFFFFFFFFFFF:
                return None
            return str(rid)
        if rid < -(1 << 63) or rid >= (1 << 63):
            return None
        return rid

    def _id_placeholder(self) -> str:
        return f"CAST(? AS {self._id_sql_type})"

    def _try_open_canonical_csr_parquet(self, pq_path: Path) -> bool:
        try:
            pf = pq.ParquetFile(pq_path)
        except Exception:
            return False

        retained = False
        try:
            kv = _decode_pq_kv_metadata(pf.schema_arrow.metadata)
            if kv.get("dg_canonical_csr") != "1":
                return False

            schema_names = set(pf.schema_arrow.names)
            required = {"src_id", "dst_id", "weight", "sx", "sy", "tx", "ty"}
            if not required.issubset(schema_names):
                return False

            # If caller requested `bidirectional=True` on a unidirectional CSR file, fall back to
            # DuckDB indexed mode so reverse `(dst_id = ?)` edges are never dropped!
            if self.bidirectional and kv.get("dg_bidirectional_expanded") != "1":
                return False

            id_type_meta = kv.get("dg_id_type", "").upper()
            src_field = pf.schema_arrow.field("src_id")
            if id_type_meta == "BIGINT" or pa.types.is_signed_integer(src_field.type):
                self._id_sql_type = "BIGINT"
                self._csr_id_pa_type = pa.int64()
            else:
                self._id_sql_type = "UBIGINT"
                self._csr_id_pa_type = pa.uint64()

            inline_cols_raw = kv.get("dg_inline_node_cols", "[]")
            try:
                parsed_inline = json.loads(inline_cols_raw)
                inline_cols = [
                    str(c)
                    for c in parsed_inline
                    if isinstance(c, str)
                    and f"src_{c}" in schema_names
                    and f"dst_{c}" in schema_names
                ]
            except Exception:
                inline_cols = []

            self._csr_inline_cols = inline_cols
            self._csr_has_dir_col = "edge_directed" in schema_names
            self._csr_has_color_col = "edge_color_hex" in schema_names

            read_cols = ["src_id", "dst_id", "weight", "sx", "sy", "tx", "ty"]
            if self._csr_has_dir_col:
                read_cols.append("edge_directed")
            if self._csr_has_color_col:
                read_cols.append("edge_color_hex")
            for c in inline_cols:
                read_cols.append(f"src_{c}")
                read_cols.append(f"dst_{c}")
            self._csr_read_cols = read_cols

            # Extract per-row-group `[min, max]` statistics on `src_id`
            src_col_idx = pf.schema_arrow.get_field_index("src_id")
            rg_bounds: list[tuple[int, int, int]] = []
            stats_complete = True
            meta = pf.metadata
            for rg_i in range(pf.num_row_groups):
                rg_meta = meta.row_group(rg_i)
                if rg_meta.num_rows == 0:
                    continue
                col_meta = rg_meta.column(src_col_idx)
                st = col_meta.statistics
                if st is None or not col_meta.is_stats_set or not st.has_min_max:
                    stats_complete = False
                    break
                lo = int(st.min)
                hi = int(st.max)
                if self._id_sql_type == "UBIGINT":
                    lo &= 0xFFFFFFFFFFFFFFFF
                    hi &= 0xFFFFFFFFFFFFFFFF
                if lo > hi:
                    stats_complete = False
                    break
                rg_bounds.append((rg_i, lo, hi))

            if stats_complete:
                self._csr_pq_file = pf
                self._csr_rg_bounds = rg_bounds
                retained = True
            else:
                # Out-of-core DuckDB `read_parquet` fallback when column statistics were stripped
                ep = _sql_escape_str(str(pq_path))
                self._csr_duck_fallback_expr = f"read_parquet('{ep}')"
            return True
        finally:
            if not retained:
                pf.close()

    def _materialize_nodes_table(
        self,
        nodes_sidecar: SidecarStore,
        *,
        sort_by_xy: bool,
    ) -> None:
        registered_arrow = False
        scan_sql = nodes_sidecar.parquet_scan_sql()
        if scan_sql is not None:
            nodes_src_expr = scan_sql
            node_cols = nodes_sidecar.columns
        else:
            nodes_tbl = nodes_sidecar.query_where(None, limit=None)
            self._con.register("_dg_nodes_arrow", nodes_tbl)
            registered_arrow = True
            nodes_src_expr = "_dg_nodes_arrow"
            node_cols = list(nodes_tbl.column_names)

        try:
            if self.x_column not in node_cols or self.y_column not in node_cols:
                raise ValueError(
                    f"Node sidecar missing coordinates ({self.x_column}, {self.y_column}); found {node_cols}"
                )
            all_attr_cols = [
                c for c in node_cols if c not in {self.row_id_column, self.x_column, self.y_column}
            ]
            if sort_by_xy:
                # Retain full columns for `2d_euclidean_knn` `query_neighbors_arrow` parity
                self._node_attr_cols = all_attr_cols
            else:
                self._node_attr_cols = _select_hot_node_attr_cols(
                    self._con,
                    nodes_src_expr,
                    node_cols,
                    {self.row_id_column, self.x_column, self.y_column},
                )
            q_rid = quote_sql_ident(self.row_id_column)
            q_x = quote_sql_ident(self.x_column)
            q_y = quote_sql_ident(self.y_column)

            rid_type_row = self._con.sql(f"SELECT {q_rid} FROM {nodes_src_expr} LIMIT 0").types[0]
            if str(rid_type_row).upper().startswith("U"):
                self._id_sql_type = "UBIGINT"
            else:
                probe_rows = self._con.execute(
                    f"SELECT min(TRY_CAST({q_rid} AS BIGINT)), max(TRY_CAST({q_rid} AS UBIGINT)) "
                    f"FROM {nodes_src_expr}"
                ).fetchall()
                min_signed = probe_rows[0][0] if probe_rows else None
                max_unsigned = probe_rows[0][1] if probe_rows else None
                has_neg = min_signed is not None and int(min_signed) < 0
                has_hi_u64 = max_unsigned is not None and int(max_unsigned) >= (1 << 63)
                if has_neg and has_hi_u64:
                    raise ValueError(
                        "Cannot mix negative signed int64 IDs and unsigned uint64 IDs >= 2^63 in node sidecar."
                    )
                self._id_sql_type = "BIGINT" if has_neg else "UBIGINT"

            extra_sel = (
                ", " + ", ".join(quote_sql_ident(c) for c in self._node_attr_cols)
                if self._node_attr_cols
                else ""
            )
            order_sql = " ORDER BY nx, ny" if sort_by_xy else ""
            self._con.execute(
                f"CREATE TABLE _dg_nodes AS "
                f"SELECT * FROM ("
                f"  SELECT TRY_CAST({q_rid} AS {self._id_sql_type}) AS node_id, "
                f"  CAST({q_x} AS DOUBLE) AS nx, "
                f"  CAST({q_y} AS DOUBLE) AS ny"
                f"  {extra_sel} FROM {nodes_src_expr}"
                f") _dg_n WHERE node_id IS NOT NULL{order_sql}"
            )
        finally:
            if registered_arrow:
                self._con.unregister("_dg_nodes_arrow")

        self._con.execute("CREATE INDEX idx_dg_nodes_id ON _dg_nodes (node_id)")
        if sort_by_xy:
            self._con.execute("CREATE INDEX idx_dg_nodes_nx ON _dg_nodes (nx)")
        self._has_node_table = True

        if sort_by_xy:
            b_rows = self._con.execute(
                "SELECT min(nx), max(nx), min(ny), max(ny) FROM _dg_nodes WHERE isfinite(nx) AND isfinite(ny)"
            ).fetchall()
            b_row = b_rows[0] if b_rows else None
            if b_row and all(v is not None for v in b_row):
                span_x = max(1e-6, float(b_row[1]) - float(b_row[0]))
                span_y = max(1e-6, float(b_row[3]) - float(b_row[2]))
                self._spatial_diag = math.hypot(span_x, span_y)

    def _setup_tables(self, edges: Any, nodes_sidecar: SidecarStore | None) -> None:
        if self._is_spatial_knn:
            if nodes_sidecar is None:
                raise ValueError(
                    "edges='2d_euclidean_knn' requires sidecar=<nodes_table_or_parquet> with (row_id, x, y)."
                )
            self._materialize_nodes_table(nodes_sidecar, sort_by_xy=True)
            return

        if isinstance(edges, (str, os.PathLike)):
            resolved_pq = Path(edges).resolve()
            if resolved_pq.is_file():
                _register_open_parquet_path(resolved_pq)
                self._registered_parquet_path = resolved_pq
                if self._try_open_canonical_csr_parquet(resolved_pq):
                    return
            ep = _sql_escape_str(str(resolved_pq))
            raw_edges_expr = f"read_parquet('{ep}')"
        elif isinstance(edges, duckdb.DuckDBPyRelation):
            self._con.register("_dg_edges_in", _to_arrow_table(edges))
            raw_edges_expr = "_dg_edges_in"
        elif isinstance(edges, pa.Table):
            self._con.register("_dg_edges_in", edges)
            raw_edges_expr = "_dg_edges_in"
        elif isinstance(edges, list):
            self._con.register("_dg_edges_in", pa.Table.from_pylist(edges))
            raw_edges_expr = "_dg_edges_in"
        else:
            nw_df = nw.from_native(edges, pass_through=False)
            if isinstance(nw_df, nw.LazyFrame):
                nw_df = nw_df.collect()
            self._con.register("_dg_edges_in", nw_df.to_arrow())
            raw_edges_expr = "_dg_edges_in"

        edge_rel = self._con.sql(f"SELECT * FROM {raw_edges_expr} LIMIT 0")
        edge_cols = set(edge_rel.columns)
        self.source_col, self.target_col = _resolve_edge_endpoints(
            edge_cols, self.source_col, self.target_col
        )

        q_src = quote_sql_ident(self.source_col)
        q_dst = quote_sql_ident(self.target_col)
        if self.weight_col and self.weight_col in edge_cols:
            qw = quote_sql_ident(self.weight_col)
            w_expr = (
                f"CASE WHEN isfinite(TRY_CAST({qw} AS DOUBLE)) "
                f"THEN CAST({qw} AS DOUBLE) ELSE 1.0 END"
            )
        else:
            w_expr = "1.0::DOUBLE"

        use_short_xy = {"sx", "sy", "tx", "ty"}.issubset(edge_cols)
        has_long_xy = {"source_x", "source_y", "target_x", "target_y"}.issubset(edge_cols)
        has_inline_xy = use_short_xy or has_long_xy

        if has_inline_xy:
            inline_attr_cols = [
                c[4:]
                for c in edge_rel.columns
                if c.startswith("src_")
                and c not in {"src_id", "dst_id"}
                and f"dst_{c[4:]}" in edge_cols
            ]
            color_col_in = (
                "edge_color_hex"
                if "edge_color_hex" in edge_cols
                else (
                    "color_hex"
                    if "color_hex" in edge_cols
                    else ("colorHex" if "colorHex" in edge_cols else None)
                )
            )
            if nodes_sidecar is not None and not inline_attr_cols:
                self._materialize_nodes_table(nodes_sidecar, sort_by_xy=False)
            else:
                src_t = str(
                    self._con.sql(f"SELECT {q_src} FROM {raw_edges_expr} LIMIT 0").types[0]
                ).upper()
                dst_t = str(
                    self._con.sql(f"SELECT {q_dst} FROM {raw_edges_expr} LIMIT 0").types[0]
                ).upper()
                if src_t.startswith("U") and dst_t.startswith("U"):
                    self._id_sql_type = "UBIGINT"
                else:
                    probe_rows = self._con.execute(
                        f"SELECT "
                        f"least(min(TRY_CAST({q_src} AS BIGINT)), min(TRY_CAST({q_dst} AS BIGINT))), "
                        f"greatest(max(TRY_CAST({q_src} AS UBIGINT)), max(TRY_CAST({q_dst} AS UBIGINT))) "
                        f"FROM {raw_edges_expr}"
                    ).fetchall()
                    min_signed = probe_rows[0][0] if probe_rows else None
                    max_unsigned = probe_rows[0][1] if probe_rows else None
                    has_neg = min_signed is not None and int(min_signed) < 0
                    has_hi_u64 = max_unsigned is not None and int(max_unsigned) >= (1 << 63)
                    if has_neg and has_hi_u64:
                        raise ValueError(
                            "Cannot mix negative signed int64 IDs and unsigned uint64 IDs >= 2^63 in a single edge table."
                        )
                    self._id_sql_type = "BIGINT" if has_neg else "UBIGINT"

            self._inline_attr_cols = inline_attr_cols
            self._inline_has_color = color_col_in is not None

            sx_c = "sx" if use_short_xy else "source_x"
            sy_c = "sy" if use_short_xy else "source_y"
            tx_c = "tx" if use_short_xy else "target_x"
            ty_c = "ty" if use_short_xy else "target_y"
            extra_inline_parts: list[str] = []
            if color_col_in is not None:
                extra_inline_parts.append(
                    f"TRY_CAST({quote_sql_ident(color_col_in)} AS UINTEGER) AS edge_color_hex"
                )
            for c in inline_attr_cols:
                extra_inline_parts.append(quote_sql_ident(f"src_{c}"))
                extra_inline_parts.append(quote_sql_ident(f"dst_{c}"))
            extra_inline_sql = (
                ", " + ", ".join(extra_inline_parts) if extra_inline_parts else ""
            )

            self._con.execute(
                f"CREATE TABLE _dg_edges AS "
                f"SELECT * FROM ("
                f"  SELECT TRY_CAST({q_src} AS {self._id_sql_type}) AS src_id, "
                f"  TRY_CAST({q_dst} AS {self._id_sql_type}) AS dst_id, "
                f"  {w_expr} AS weight, "
                f"  CAST({quote_sql_ident(sx_c)} AS DOUBLE) AS sx, "
                f"  CAST({quote_sql_ident(sy_c)} AS DOUBLE) AS sy, "
                f"  CAST({quote_sql_ident(tx_c)} AS DOUBLE) AS tx, "
                f"  CAST({quote_sql_ident(ty_c)} AS DOUBLE) AS ty"
                f"  {extra_inline_sql} "
                f"  FROM {raw_edges_expr}"
                f") sub WHERE src_id IS NOT NULL AND dst_id IS NOT NULL"
            )
            self._has_inline_xy = True
        else:
            if nodes_sidecar is None:
                raise ValueError(
                    "When edge table omits (source_x, source_y, target_x, target_y), "
                    "pass sidecar=<nodes_table_or_parquet> with x_column and y_column."
                )
            self._materialize_nodes_table(nodes_sidecar, sort_by_xy=False)

            self._con.execute(
                f"CREATE TABLE _dg_edges AS "
                f"SELECT src_id, dst_id, weight FROM ("
                f"  SELECT TRY_CAST({q_src} AS {self._id_sql_type}) AS src_id, "
                f"  TRY_CAST({q_dst} AS {self._id_sql_type}) AS dst_id, "
                f"  {w_expr} AS weight "
                f"  FROM {raw_edges_expr}"
                f") sub WHERE src_id IS NOT NULL AND dst_id IS NOT NULL"
            )

        self._con.execute("CREATE INDEX idx_dg_edges_src ON _dg_edges (src_id)")
        if self.bidirectional:
            self._con.execute("CREATE INDEX idx_dg_edges_dst ON _dg_edges (dst_id)")

    def _read_csr_matching_table_locked(
        self,
        rid: int,
        *,
        limit: int | None = None,
    ) -> pa.Table | None:
        eff_limit = max(1, int(limit)) if limit is not None else self.max_neighbors
        if self._id_sql_type == "UBIGINT":
            if rid < 0 or rid > 0xFFFFFFFFFFFFFFFF:
                return None
        elif rid < -(1 << 63) or rid >= (1 << 63):
            return None

        if self._csr_pq_file is not None:
            matching_rgs = [
                rg_i for rg_i, lo, hi in self._csr_rg_bounds if lo <= rid <= hi
            ]
            if not matching_rgs:
                return None
            rg_tbl = self._csr_pq_file.read_row_groups(matching_rgs, columns=self._csr_read_cols)
            mask = pc.equal(rg_tbl["src_id"], pa.scalar(rid, type=self._csr_id_pa_type))
            filtered = rg_tbl.filter(mask)
            if filtered.num_rows == 0:
                return None
            if len(matching_rgs) > 1 and filtered.num_rows > 1:
                # Re-merge seam-straddling row groups strictly by (weight DESC, dst_id ASC)
                sort_idx = pc.sort_indices(
                    filtered,
                    sort_keys=[("weight", "descending"), ("dst_id", "ascending")],
                )
                filtered = filtered.take(sort_idx)
            if filtered.num_rows > eff_limit:
                filtered = filtered.slice(0, eff_limit)
            return filtered

        if self._csr_duck_fallback_expr is not None:
            bound_id = self._bind_id_param(rid)
            if bound_id is None:
                return None
            cols_sql = ", ".join(quote_sql_ident(c) for c in self._csr_read_cols)
            ph = self._id_placeholder()
            sql = (
                f"SELECT {cols_sql} FROM {self._csr_duck_fallback_expr} "
                f"WHERE src_id = {ph} "
                f"ORDER BY weight DESC, dst_id ASC LIMIT {eff_limit}"
            )
            tbl = _to_arrow_table(self._con.sql(sql, params=[bound_id]))
            return tbl if tbl.num_rows > 0 else None

        return None

    def _query_spatial_knn_locked(
        self,
        rid: int,
        *,
        data_x: float | None = None,
        data_y: float | None = None,
        limit: int | None = None,
    ) -> tuple[float, float, dict[str, Any], list[tuple[Any, ...]], float] | None:
        bound_id = self._bind_id_param(rid)
        if bound_id is None:
            return None
        ph = self._id_placeholder()
        attr_sel = (
            ", " + ", ".join(quote_sql_ident(c) for c in self._node_attr_cols)
            if self._node_attr_cols
            else ""
        )

        hub_rows = self._con.execute(
            f"SELECT nx, ny{attr_sel} FROM _dg_nodes WHERE node_id = {ph} LIMIT 1",
            [bound_id],
        ).fetchall()
        src_attrs: dict[str, Any] = {}
        if hub_rows:
            hr = hub_rows[0]
            qx = float(hr[0]) if hr[0] is not None else float(data_x or 0.0)
            qy = float(hr[1]) if hr[1] is not None else float(data_y or 0.0)
            for idx, cname in enumerate(self._node_attr_cols):
                src_attrs[cname] = _json_safe_value(hr[2 + idx])
        else:
            if data_x is None or data_y is None:
                return None
            qx = float(data_x)
            qy = float(data_y)

        if not (math.isfinite(qx) and math.isfinite(qy)):
            return None

        k = max(1, int(limit)) if limit is not None else self.max_neighbors
        box_sql = (
            f"SELECT node_id, nx, ny, "
            f"(nx - ?) * (nx - ?) + (ny - ?) * (ny - ?) AS d2{attr_sel} "
            f"FROM _dg_nodes "
            f"WHERE nx BETWEEN ? AND ? AND ny BETWEEN ? AND ? "
            f"AND node_id <> {ph} AND isfinite(nx) AND isfinite(ny) "
            f"ORDER BY d2 ASC, node_id ASC LIMIT {k}"
        )

        diag = max(1e-6, self._spatial_diag)
        radii = (
            diag * 0.00015,
            diag * 0.0015,
            diag * 0.006,
            diag * 0.025,
            diag * 0.12,
            diag * 2.5,
        )
        cand: list[tuple[Any, ...]] = []
        used_r = radii[-1]
        for r in radii:
            used_r = r
            cand = self._con.execute(
                box_sql,
                [qx, qx, qy, qy, qx - r, qx + r, qy - r, qy + r, bound_id],
            ).fetchall()
            if len(cand) >= k:
                break

        if cand:
            max_d2 = float(cand[-1][3])
            if max_d2 > used_r * used_r and used_r < diag * 2.0:
                r_exact = math.sqrt(max_d2) * 1.000001
                used_r = r_exact
                cand = self._con.execute(
                    box_sql,
                    [
                        qx,
                        qx,
                        qy,
                        qy,
                        qx - r_exact,
                        qx + r_exact,
                        qy - r_exact,
                        qy + r_exact,
                        bound_id,
                    ],
                ).fetchall()

        return (qx, qy, src_attrs, cand, used_r)

    def resolve_ego_specs(
        self,
        row_id: int | str,
        *,
        data_x: float | None = None,
        data_y: float | None = None,
        max_neighbors_override: int | None = None,
    ) -> list[dict[str, Any]]:
        if isinstance(row_id, bool):
            return []
        try:
            rid = int(row_id)
        except (TypeError, ValueError, OverflowError):
            return []
        eff_limit = (
            max(1, int(max_neighbors_override))
            if max_neighbors_override is not None
            else self.max_neighbors
        )

        def _compact_ego_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
            return {
                k: v for k, v in attrs.items() if not (isinstance(v, str) and len(v) > 128)
            }

        # Fast Path 0: Out-of-core Canonical CSR Parquet (`ParquetFile.read_row_groups`)
        if self._csr_pq_file is not None or self._csr_duck_fallback_expr is not None:
            with self._lock:
                csr_tbl = self._read_csr_matching_table_locked(rid, limit=eff_limit)
            if csr_tbl is None or csr_tbl.num_rows == 0:
                return []

            cols_py = {name: csr_tbl[name].to_pylist() for name in csr_tbl.column_names}
            n = csr_tbl.num_rows
            csr_specs: list[dict[str, Any]] = []
            default_dir = not self.bidirectional

            for i in range(n):
                if cols_py["src_id"][i] is None or cols_py["dst_id"][i] is None:
                    continue
                sx_raw, sy_raw = cols_py["sx"][i], cols_py["sy"][i]
                tx_raw, ty_raw = cols_py["tx"][i], cols_py["ty"][i]
                if sx_raw is None or sy_raw is None or tx_raw is None or ty_raw is None:
                    continue
                sx, sy, tx, ty = float(sx_raw), float(sy_raw), float(tx_raw), float(ty_raw)
                if not all(math.isfinite(v) for v in (sx, sy, tx, ty)):
                    continue
                w_raw = cols_py["weight"][i]
                w_f = float(w_raw) if w_raw is not None else 1.0
                w_safe = w_f if math.isfinite(w_f) else 1.0

                s_attrs: dict[str, Any] = {}
                t_attrs: dict[str, Any] = {}
                for c in self._csr_inline_cols:
                    sv = _json_safe_value(cols_py[f"src_{c}"][i])
                    tv = _json_safe_value(cols_py[f"dst_{c}"][i])
                    if not (isinstance(sv, str) and len(sv) > 128):
                        s_attrs[c] = sv
                    if not (isinstance(tv, str) and len(tv) > 128):
                        t_attrs[c] = tv

                is_dir = (
                    bool(cols_py["edge_directed"][i])
                    if self._csr_has_dir_col and cols_py["edge_directed"][i] is not None
                    else default_dir
                )
                spec: dict[str, Any] = {
                    "sourceRowId": _format_js_row_id(int(cols_py["src_id"][i])),
                    "targetRowId": _format_js_row_id(int(cols_py["dst_id"][i])),
                    "weight": w_safe,
                    "source": {"x": sx, "y": sy},
                    "target": {"x": tx, "y": ty},
                    "sourceAttributes": s_attrs,
                    "targetAttributes": t_attrs,
                    "directed": is_dir,
                }
                if self._csr_has_color_col and cols_py["edge_color_hex"][i] is not None:
                    spec["colorHex"] = int(cols_py["edge_color_hex"][i])
                csr_specs.append(spec)
            return csr_specs

        if self._is_spatial_knn:
            with self._lock:
                res = self._query_spatial_knn_locked(
                    rid, data_x=data_x, data_y=data_y, limit=eff_limit
                )
            if res is None:
                return []
            qx, qy, src_attrs, cand, _ = res
            compact_src = _compact_ego_attrs(src_attrs)
            src_id_js = _format_js_row_id(rid)
            out_specs: list[dict[str, Any]] = []
            for r in cand:
                tid = int(r[0])
                tx = float(r[1])
                ty = float(r[2])
                if not (math.isfinite(tx) and math.isfinite(ty)):
                    continue
                dist = math.sqrt(max(0.0, float(r[3])))
                weight = 1.0 / (1.0 + dist) if math.isfinite(dist) else 1.0
                t_attrs = _compact_ego_attrs(
                    {
                        cname: _json_safe_value(r[4 + idx])
                        for idx, cname in enumerate(self._node_attr_cols)
                    }
                )
                out_specs.append(
                    {
                        "sourceRowId": src_id_js,
                        "targetRowId": _format_js_row_id(tid),
                        "weight": weight,
                        "source": {"x": qx, "y": qy},
                        "target": {"x": tx, "y": ty},
                        "sourceAttributes": dict(compact_src),
                        "targetAttributes": t_attrs,
                        "directed": True,
                    }
                )
            return out_specs

        bound_id = self._bind_id_param(rid)
        if bound_id is None:
            return []
        ph = self._id_placeholder()

        if self._has_inline_xy:
            color_fwd = ", edge_color_hex" if self._inline_has_color else ""
            color_outer = ", e.edge_color_hex" if self._inline_has_color else ""
            if self._inline_attr_cols:
                fwd_attrs = (
                    ", "
                    + ", ".join(quote_sql_ident(f"src_{c}") for c in self._inline_attr_cols)
                    + ", "
                    + ", ".join(quote_sql_ident(f"dst_{c}") for c in self._inline_attr_cols)
                )
                rev_attrs = (
                    ", "
                    + ", ".join(
                        f"{quote_sql_ident('dst_' + c)} AS {quote_sql_ident('src_' + c)}"
                        for c in self._inline_attr_cols
                    )
                    + ", "
                    + ", ".join(
                        f"{quote_sql_ident('src_' + c)} AS {quote_sql_ident('dst_' + c)}"
                        for c in self._inline_attr_cols
                    )
                )
                attr_names = self._inline_attr_cols
                if not self.bidirectional:
                    sql = (
                        f"SELECT src_id, dst_id, weight, sx, sy, tx, ty{color_fwd}{fwd_attrs} "
                        f"FROM _dg_edges WHERE src_id = {ph} ORDER BY weight DESC LIMIT {eff_limit}"
                    )
                    params = [bound_id]
                else:
                    sql = (
                        f"SELECT src_id, dst_id, weight, sx, sy, tx, ty{color_fwd}{fwd_attrs} FROM ("
                        f"  SELECT src_id, dst_id, weight, sx, sy, tx, ty{color_fwd}{fwd_attrs} FROM _dg_edges WHERE src_id = {ph} "
                        f"  UNION ALL "
                        f"  SELECT dst_id AS src_id, src_id AS dst_id, weight, tx AS sx, ty AS sy, sx AS tx, sy AS ty{color_fwd}{rev_attrs} "
                        f"  FROM _dg_edges WHERE dst_id = {ph} AND src_id <> {ph}"
                        f") ORDER BY weight DESC LIMIT {eff_limit}"
                    )
                    params = [bound_id, bound_id, bound_id]
            elif self._has_node_table and self._node_attr_cols:
                attr_names = self._node_attr_cols
                extra_s = ", ".join(f"s.{quote_sql_ident(c)}" for c in attr_names)
                extra_t = ", ".join(f"t.{quote_sql_ident(c)}" for c in attr_names)
                if not self.bidirectional:
                    ego_sub = f"SELECT src_id, dst_id, weight, sx, sy, tx, ty{color_fwd} FROM _dg_edges WHERE src_id = {ph}"
                    params = [bound_id]
                else:
                    ego_sub = (
                        f"SELECT src_id, dst_id, weight, sx, sy, tx, ty{color_fwd} FROM _dg_edges WHERE src_id = {ph} "
                        f"UNION ALL "
                        f"SELECT dst_id AS src_id, src_id AS dst_id, weight, tx AS sx, ty AS sy, sx AS tx, sy AS ty{color_fwd} "
                        f"FROM _dg_edges WHERE dst_id = {ph} AND src_id <> {ph}"
                    )
                    params = [bound_id, bound_id, bound_id]
                sql = (
                    f"SELECT e.src_id, e.dst_id, e.weight, e.sx, e.sy, e.tx, e.ty{color_outer}, {extra_s}, {extra_t} "
                    f"FROM ({ego_sub}) e "
                    f"LEFT JOIN _dg_nodes s ON s.node_id = e.src_id "
                    f"LEFT JOIN _dg_nodes t ON t.node_id = e.dst_id "
                    f"ORDER BY e.weight DESC LIMIT {eff_limit}"
                )
            else:
                attr_names = []
                if not self.bidirectional:
                    sql = (
                        f"SELECT src_id, dst_id, weight, sx, sy, tx, ty{color_fwd} "
                        f"FROM _dg_edges WHERE src_id = {ph} ORDER BY weight DESC LIMIT {eff_limit}"
                    )
                    params = [bound_id]
                else:
                    sql = (
                        f"SELECT src_id, dst_id, weight, sx, sy, tx, ty{color_fwd} FROM ("
                        f"  SELECT src_id, dst_id, weight, sx, sy, tx, ty{color_fwd} FROM _dg_edges WHERE src_id = {ph} "
                        f"  UNION ALL "
                        f"  SELECT dst_id AS src_id, src_id AS dst_id, weight, tx AS sx, ty AS sy, sx AS tx, sy AS ty{color_fwd} "
                        f"  FROM _dg_edges WHERE dst_id = {ph} AND src_id <> {ph}"
                        f") ORDER BY weight DESC LIMIT {eff_limit}"
                    )
                    params = [bound_id, bound_id, bound_id]

            with self._lock:
                rows = self._con.execute(sql, params).fetchall()
            c_off = 1 if self._inline_has_color else 0
            k_in = len(attr_names)
            inline_specs: list[dict[str, Any]] = []
            for r in rows:
                if r[3] is None or r[4] is None or r[5] is None or r[6] is None:
                    continue
                sx, sy, tx, ty = float(r[3]), float(r[4]), float(r[5]), float(r[6])
                if not all(math.isfinite(v) for v in (sx, sy, tx, ty)):
                    continue
                w_raw = float(r[2]) if r[2] is not None else 1.0
                w_safe = w_raw if math.isfinite(w_raw) else 1.0
                spec: dict[str, Any] = {
                    "sourceRowId": _format_js_row_id(int(r[0])),
                    "targetRowId": _format_js_row_id(int(r[1])),
                    "weight": w_safe,
                    "source": {"x": sx, "y": sy},
                    "target": {"x": tx, "y": ty},
                    "directed": not self.bidirectional,
                }
                if self._inline_has_color and r[7] is not None:
                    spec["colorHex"] = int(r[7])
                if k_in > 0:
                    s_attrs: dict[str, Any] = {}
                    t_attrs: dict[str, Any] = {}
                    base_i = 7 + c_off
                    for idx, cname in enumerate(attr_names):
                        s_val = _json_safe_value(r[base_i + idx])
                        t_val = _json_safe_value(r[base_i + k_in + idx])
                        if not (isinstance(s_val, str) and len(s_val) > 128):
                            s_attrs[cname] = s_val
                        if not (isinstance(t_val, str) and len(t_val) > 128):
                            t_attrs[cname] = t_val
                    spec["sourceAttributes"] = s_attrs
                    spec["targetAttributes"] = t_attrs
                inline_specs.append(spec)
            return inline_specs

        extra_src = ", ".join(f"s.{quote_sql_ident(c)}" for c in self._node_attr_cols)
        extra_dst = ", ".join(f"t.{quote_sql_ident(c)}" for c in self._node_attr_cols)
        attr_select = f", {extra_src}, {extra_dst}" if self._node_attr_cols else ""

        if not self.bidirectional:
            ego_rel = f"SELECT src_id, dst_id, weight FROM _dg_edges WHERE src_id = {ph}"
            params = [bound_id]
        else:
            ego_rel = (
                f"SELECT src_id, dst_id, weight FROM _dg_edges WHERE src_id = {ph} "
                f"UNION ALL "
                f"SELECT dst_id AS src_id, src_id AS dst_id, weight FROM _dg_edges WHERE dst_id = {ph} AND src_id <> {ph}"
            )
            params = [bound_id, bound_id, bound_id]

        sql = (
            f"SELECT e.src_id, e.dst_id, e.weight, s.nx, s.ny, t.nx, t.ny{attr_select} "
            f"FROM ({ego_rel}) e "
            f"JOIN _dg_nodes s ON s.node_id = e.src_id "
            f"JOIN _dg_nodes t ON t.node_id = e.dst_id "
            f"ORDER BY e.weight DESC LIMIT {eff_limit}"
        )

        with self._lock:
            rows = self._con.execute(sql, params).fetchall()
        k = len(self._node_attr_cols)
        specs: list[dict[str, Any]] = []
        for r in rows:
            if r[5] is None or r[6] is None:
                continue
            sx = float(r[3]) if r[3] is not None else float(data_x if data_x is not None else 0.0)
            sy = float(r[4]) if r[4] is not None else float(data_y if data_y is not None else 0.0)
            tx = float(r[5])
            ty = float(r[6])
            if not all(math.isfinite(v) for v in (sx, sy, tx, ty)):
                continue
            w_raw = float(r[2]) if r[2] is not None else 1.0
            w_safe = w_raw if math.isfinite(w_raw) else 1.0
            s_attrs = {}
            t_attrs = {}
            if k > 0:
                for idx, cname in enumerate(self._node_attr_cols):
                    s_val = _json_safe_value(r[7 + idx])
                    t_val = _json_safe_value(r[7 + k + idx])
                    if not (isinstance(s_val, str) and len(s_val) > 128):
                        s_attrs[cname] = s_val
                    if not (isinstance(t_val, str) and len(t_val) > 128):
                        t_attrs[cname] = t_val
            specs.append(
                {
                    "sourceRowId": _format_js_row_id(int(r[0])),
                    "targetRowId": _format_js_row_id(int(r[1])),
                    "weight": w_safe,
                    "source": {"x": sx, "y": sy},
                    "target": {"x": tx, "y": ty},
                    "sourceAttributes": s_attrs,
                    "targetAttributes": t_attrs,
                    "directed": not self.bidirectional,
                }
            )
        return specs

    def _lookup_cold_sidecar_columns(
        self,
        target_ids_col: pa.Array | pa.ChunkedArray,
        already_present: set[str],
    ) -> list[tuple[str, pa.Array | pa.ChunkedArray]]:
        sc = self._nodes_sidecar
        if sc is None:
            return []
        rid_col = sc.row_id_column
        cold_cols = [
            c
            for c in sc.columns
            if c not in already_present
            and c not in {rid_col, self.x_column, self.y_column}
            and sc.is_scalar_display_column(c)
        ]
        if not cold_cols:
            return []

        raw_tids: list[int | None] = [
            None if v is None else int(v) for v in target_ids_col.to_pylist()
        ]
        cast_t = "UBIGINT" if sc._rid_is_unsigned else "BIGINT"
        valid_tids = [
            tid
            for tid in dict.fromkeys(t for t in raw_tids if t is not None)
            if (
                0 <= tid <= 0xFFFFFFFFFFFFFFFF
                if cast_t == "UBIGINT"
                else -(1 << 63) <= tid < (1 << 63)
            )
        ]
        if valid_tids:
            q_rid = quote_sql_ident(rid_col)
            or_sql = _build_balanced_or_eq(q_rid, cast_t, len(valid_tids))
            or_params = [str(tid) if cast_t == "UBIGINT" else tid for tid in valid_tids]
            cold_tbl = sc.query_where(
                or_sql,
                params=or_params,
                columns=[rid_col, *cold_cols],
                limit=len(valid_tids),
            )
        else:
            cold_tbl = sc.query_where("FALSE", columns=[rid_col, *cold_cols], limit=0)

        id_to_idx = (
            {
                int(v): idx
                for idx, v in enumerate(cold_tbl[rid_col].to_pylist())
                if v is not None
            }
            if cold_tbl.num_rows > 0
            else {}
        )
        take_indices = [None if tid is None else id_to_idx.get(tid) for tid in raw_tids]
        idx_arr = pa.array(take_indices, type=pa.int64())
        return [(cc, cold_tbl[cc].take(idx_arr)) for cc in cold_cols]

    def _enrich_csr_neighbors_arrow(self, csr_tbl: pa.Table) -> pa.Table:
        out_cols: dict[str, pa.Array | pa.ChunkedArray] = {
            "source_row_id": csr_tbl["src_id"],
            "target_row_id": csr_tbl["dst_id"],
            "weight": pc.round(csr_tbl["weight"], ndigits=4),
            "target_x": csr_tbl["tx"],
            "target_y": csr_tbl["ty"],
        }
        inlined_set: set[str] = set()
        for c in self._csr_inline_cols:
            out_cols[c] = csr_tbl[f"dst_{c}"]
            inlined_set.add(c)

        for cc, arr in self._lookup_cold_sidecar_columns(csr_tbl["dst_id"], inlined_set):
            out_cols[cc] = arr

        return pa.table(out_cols)

    def query_neighbors_arrow(
        self,
        row_id: int | str,
        *,
        data_x: float | None = None,
        data_y: float | None = None,
        max_neighbors_override: int | None = None,
    ) -> pa.Table:
        """Returns a PyArrow Table of 1-hop neighbors + node attributes for live Marimo table verification."""
        eff_limit = (
            max(1, int(max_neighbors_override))
            if max_neighbors_override is not None
            else self.max_neighbors
        )
        id_pa_type = pa.uint64() if self._id_sql_type == "UBIGINT" else pa.int64()
        if isinstance(row_id, bool):
            bound_id = None
            rid = -1
        else:
            rid = int(row_id)
            bound_id = self._bind_id_param(rid)
        ph = self._id_placeholder()

        if self._csr_pq_file is not None or self._csr_duck_fallback_expr is not None:
            if bound_id is None:
                return pa.table(
                    {
                        "source_row_id": pa.array([], type=id_pa_type),
                        "target_row_id": pa.array([], type=id_pa_type),
                        "weight": pa.array([], type=pa.float64()),
                        "target_x": pa.array([], type=pa.float64()),
                        "target_y": pa.array([], type=pa.float64()),
                    }
                )
            with self._lock:
                csr_tbl = self._read_csr_matching_table_locked(rid, limit=eff_limit)
            if csr_tbl is None or csr_tbl.num_rows == 0:
                return pa.table(
                    {
                        "source_row_id": pa.array([], type=id_pa_type),
                        "target_row_id": pa.array([], type=id_pa_type),
                        "weight": pa.array([], type=pa.float64()),
                        "target_x": pa.array([], type=pa.float64()),
                        "target_y": pa.array([], type=pa.float64()),
                    }
                )
            return self._enrich_csr_neighbors_arrow(csr_tbl)

        if self._is_spatial_knn:
            if bound_id is None:
                return pa.table(
                    {
                        "source_row_id": pa.array([], type=id_pa_type),
                        "target_row_id": pa.array([], type=id_pa_type),
                        "distance": pa.array([], type=pa.float64()),
                        "weight": pa.array([], type=pa.float64()),
                        "target_x": pa.array([], type=pa.float64()),
                        "target_y": pa.array([], type=pa.float64()),
                    }
                )
            extra_cols = (
                ", " + ", ".join(quote_sql_ident(c) for c in self._node_attr_cols)
                if self._node_attr_cols
                else ""
            )
            with self._lock:
                res = self._query_spatial_knn_locked(
                    rid, data_x=data_x, data_y=data_y, limit=eff_limit
                )
                if res is None or not res[3]:
                    return pa.table(
                        {
                            "source_row_id": pa.array([], type=id_pa_type),
                            "target_row_id": pa.array([], type=id_pa_type),
                            "distance": pa.array([], type=pa.float64()),
                            "weight": pa.array([], type=pa.float64()),
                            "target_x": pa.array([], type=pa.float64()),
                            "target_y": pa.array([], type=pa.float64()),
                        }
                    )
                qx, qy, _, _, final_r = res
                arrow_sql = (
                    f"SELECT "
                    f"{ph} AS source_row_id, "
                    f"node_id AS target_row_id, "
                    f"ROUND(sqrt(greatest(0.0, d2)), 5) AS distance, "
                    f"ROUND(1.0 / (1.0 + sqrt(greatest(0.0, d2))), 4) AS weight, "
                    f"nx AS target_x, "
                    f"ny AS target_y"
                    f"{extra_cols} "
                    f"FROM ("
                    f"  SELECT node_id, nx, ny, "
                    f"  (nx - ?) * (nx - ?) + (ny - ?) * (ny - ?) AS d2{extra_cols} "
                    f"  FROM _dg_nodes "
                    f"  WHERE nx BETWEEN ? AND ? AND ny BETWEEN ? AND ? "
                    f"  AND node_id <> {ph} AND isfinite(nx) AND isfinite(ny) "
                    f"  ORDER BY d2 ASC, node_id ASC LIMIT {eff_limit}"
                    f") sub"
                )
                return _to_arrow_table(
                    self._con.sql(
                        arrow_sql,
                        params=[
                            bound_id,
                            qx,
                            qx,
                            qy,
                            qy,
                            qx - final_r,
                            qx + final_r,
                            qy - final_r,
                            qy + final_r,
                            bound_id,
                        ],
                    )
                )

        if bound_id is None:
            return pa.table(
                {
                    "source_row_id": pa.array([], type=id_pa_type),
                    "target_row_id": pa.array([], type=id_pa_type),
                    "weight": pa.array([], type=pa.float64()),
                    "target_x": pa.array([], type=pa.float64()),
                    "target_y": pa.array([], type=pa.float64()),
                }
            )

        if self._has_inline_xy or not self._has_node_table:
            if self._inline_attr_cols:
                fwd_dst = ", " + ", ".join(
                    f"{quote_sql_ident('dst_' + c)} AS {quote_sql_ident(c)}"
                    for c in self._inline_attr_cols
                )
                rev_dst = ", " + ", ".join(
                    f"{quote_sql_ident('src_' + c)} AS {quote_sql_ident(c)}"
                    for c in self._inline_attr_cols
                )
                outer_dst = ", " + ", ".join(quote_sql_ident(c) for c in self._inline_attr_cols)
                if not self.bidirectional:
                    sql = (
                        f"SELECT src_id AS source_row_id, dst_id AS target_row_id, weight, tx AS target_x, ty AS target_y{fwd_dst} "
                        f"FROM _dg_edges WHERE src_id = {ph} ORDER BY weight DESC LIMIT {eff_limit}"
                    )
                    params = [bound_id]
                else:
                    sql = (
                        f"SELECT src_id AS source_row_id, dst_id AS target_row_id, weight, tx AS target_x, ty AS target_y{outer_dst} FROM ("
                        f"  SELECT src_id, dst_id, weight, tx, ty{fwd_dst} FROM _dg_edges WHERE src_id = {ph} "
                        f"  UNION ALL "
                        f"  SELECT dst_id AS src_id, src_id AS dst_id, weight, sx AS tx, sy AS ty{rev_dst} "
                        f"  FROM _dg_edges WHERE dst_id = {ph} AND src_id <> {ph}"
                        f") ORDER BY weight DESC LIMIT {eff_limit}"
                    )
                    params = [bound_id, bound_id, bound_id]
            elif self._has_node_table and self._node_attr_cols:
                extra_dst = ", " + ", ".join(
                    f"t.{quote_sql_ident(c)}" for c in self._node_attr_cols
                )
                if not self.bidirectional:
                    ego_rel = f"SELECT src_id, dst_id, weight, tx, ty FROM _dg_edges WHERE src_id = {ph}"
                    params = [bound_id]
                else:
                    ego_rel = (
                        f"SELECT src_id, dst_id, weight, tx, ty FROM _dg_edges WHERE src_id = {ph} "
                        f"UNION ALL "
                        f"SELECT dst_id AS src_id, src_id AS dst_id, weight, sx AS tx, sy AS ty "
                        f"FROM _dg_edges WHERE dst_id = {ph} AND src_id <> {ph}"
                    )
                    params = [bound_id, bound_id, bound_id]
                sql = (
                    f"SELECT e.src_id AS source_row_id, e.dst_id AS target_row_id, e.weight, "
                    f"e.tx AS target_x, e.ty AS target_y{extra_dst} "
                    f"FROM ({ego_rel}) e "
                    f"LEFT JOIN _dg_nodes t ON t.node_id = e.dst_id "
                    f"ORDER BY e.weight DESC LIMIT {eff_limit}"
                )
            else:
                if not self.bidirectional:
                    sql = (
                        f"SELECT src_id AS source_row_id, dst_id AS target_row_id, weight, tx AS target_x, ty AS target_y "
                        f"FROM _dg_edges WHERE src_id = {ph} ORDER BY weight DESC LIMIT {eff_limit}"
                    )
                    params = [bound_id]
                else:
                    sql = (
                        f"SELECT src_id AS source_row_id, dst_id AS target_row_id, weight, tx AS target_x, ty AS target_y FROM ("
                        f"  SELECT src_id, dst_id, weight, tx, ty FROM _dg_edges WHERE src_id = {ph} "
                        f"  UNION ALL "
                        f"  SELECT dst_id AS src_id, src_id AS dst_id, weight, sx AS tx, sy AS ty "
                        f"  FROM _dg_edges WHERE dst_id = {ph} AND src_id <> {ph}"
                        f") ORDER BY weight DESC LIMIT {eff_limit}"
                    )
                    params = [bound_id, bound_id, bound_id]
            with self._lock:
                edge_tbl = _to_arrow_table(self._con.sql(sql, params=params))
        else:
            extra_dst = (
                ", " + ", ".join(f"t.{quote_sql_ident(c)}" for c in self._node_attr_cols)
                if self._node_attr_cols
                else ""
            )
            if not self.bidirectional:
                ego_rel = f"SELECT src_id, dst_id, weight FROM _dg_edges WHERE src_id = {ph}"
                params = [bound_id]
            else:
                ego_rel = (
                    f"SELECT src_id, dst_id, weight FROM _dg_edges WHERE src_id = {ph} "
                    f"UNION ALL "
                    f"SELECT dst_id AS src_id, src_id AS dst_id, weight FROM _dg_edges WHERE dst_id = {ph} AND src_id <> {ph}"
                )
                params = [bound_id, bound_id, bound_id]

            with self._lock:
                edge_tbl = _to_arrow_table(
                    self._con.sql(
                        f"SELECT e.src_id AS source_row_id, e.dst_id AS target_row_id, "
                        f"ROUND(e.weight, 4) AS weight, t.nx AS target_x, t.ny AS target_y{extra_dst} "
                        f"FROM ({ego_rel}) e "
                        f"JOIN _dg_nodes t ON t.node_id = e.dst_id "
                        f"ORDER BY e.weight DESC LIMIT {eff_limit}",
                        params=params,
                    )
                )

        # Also enrich any cold sidecar columns (e.g. `prompt`) omitted from hot `_dg_nodes`
        if self._nodes_sidecar is not None and edge_tbl.num_rows > 0:
            existing = set(edge_tbl.column_names)
            for cc, arr in self._lookup_cold_sidecar_columns(edge_tbl["target_row_id"], existing):
                edge_tbl = edge_tbl.append_column(cc, arr)
        return edge_tbl

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            reg_pq = self._registered_parquet_path
            self._registered_parquet_path = None
            csr_pf = self._csr_pq_file
            self._csr_pq_file = None
            if csr_pf is not None:
                try:
                    csr_pf.close()
                except Exception:
                    pass
            try:
                self._con.close()
            except Exception:
                pass
        if reg_pq is not None:
            _unregister_open_parquet_path(reg_pq)


EdgeResolverCallable = Callable[[int | str, str, float, float], list[dict[str, Any]]]
