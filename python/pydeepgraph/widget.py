from __future__ import annotations

import json
import math
import mmap
import os
import re
import struct
from pathlib import Path
from typing import Any

import anywidget
import duckdb
import narwhals as nw
import numpy as np
import pyarrow as pa
import traitlets

from ._edges import DuckDbEdgeResolver, EdgeResolverCallable, _select_hot_node_attr_cols
from ._http_range import EXPLICIT_RANGE_MAX_BYTES, get_shared_range_daemon
from ._ingest import (
    DEFAULT_MAX_CACHE_BYTES,
    DEFAULT_MAX_FILTERED_ROW_IDS,
    SidecarStore,
    _to_arrow_table,
    quote_sql_ident,
    resolve_dataset_input,
)

# Strictly <= 512 KiB per WebSocket binary frame so Marimo / `websockets` (1 MiB cap)
# and Jupyter Tornado (10 MiB cap) never drop large tile or directory reads!
COMM_CHUNK_BYTES = 512 * 1024
MAX_STATIC_EDGES = 100_000
MAX_DGE1_PAYLOAD_BYTES = 32 * 1024 * 1024  # 32 MiB binary static-edge ceiling
DGE1_MAGIC = 0x31454744
DGE1_VERSION = 1
MAX_LASSO_COORD_ABS = 1e150  # Prevents DuckDB SIMD `DOUBLE` multiplication overflow (`< 1.79e308`)
_STATIC_WIDGET_JS = Path(__file__).parent / "_static" / "widget.js"
_SAFE_FALLBACK_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_./:-]{0,127}$")


def _rdp_simplify_py(
    points: list[tuple[float, float]] | list[list[float]],
    max_vertices: int = 64,
) -> list[tuple[float, float]]:
    n_in = len(points)
    iter_pts = (
        (points[(k * n_in) // 16384] for k in range(16384))
        if n_in > 16384
        else points
    )
    cleaned: list[tuple[float, float]] = []
    for pt in iter_pts:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        x = float(pt[0])
        y = float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if cleaned and cleaned[-1] == (x, y):
            continue
        cleaned.append((x, y))
    if len(cleaned) > 3 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    if len(cleaned) <= max_vertices:
        return cleaned
    capped = (
        [cleaned[(k * len(cleaned)) // 4096] for k in range(4096)]
        if len(cleaned) > 4096
        else cleaned
    )

    def sq_seg_dist(
        px: float, py: float, x1: float, y1: float, x2: float, y2: float
    ) -> float:
        try:
            dx = x2 - x1
            dy = y2 - y1
            x, y = x1, y1
            denom = dx * dx + dy * dy
            if math.isfinite(denom) and denom > 0.0:
                t = ((px - x1) * dx + (py - y1) * dy) / denom
                if t > 1.0:
                    x, y = x2, y2
                elif t > 0.0:
                    x += dx * t
                    y += dy * t
            return (px - x) ** 2 + (py - y) ** 2
        except OverflowError:
            return math.inf

    def rdp_pass(pts: list[tuple[float, float]], sq_tol: float) -> list[tuple[float, float]]:
        n = len(pts)
        if n <= 2:
            return list(pts)
        keep = bytearray(n)
        keep[0] = 1
        keep[n - 1] = 1
        stack = [(0, n - 1)]
        while stack:
            first, last = stack.pop()
            max_sq = 0.0
            idx = -1
            x1, y1 = pts[first]
            x2, y2 = pts[last]
            for i in range(first + 1, last):
                d_sq = sq_seg_dist(pts[i][0], pts[i][1], x1, y1, x2, y2)
                if d_sq > max_sq:
                    max_sq = d_sq
                    idx = i
            if max_sq > sq_tol and idx != -1:
                keep[idx] = 1
                stack.append((first, idx))
                stack.append((idx, last))
        return [pts[i] for i in range(n) if keep[i]]

    xs = [p[0] for p in capped]
    ys = [p[1] for p in capped]
    try:
        raw_diag_sq = (max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2
    except OverflowError:
        raw_diag_sq = math.inf

    if math.isfinite(raw_diag_sq):
        diag_sq = max(1e-24, raw_diag_sq)
        closed_in = [*capped, capped[0]]
        lo = 0.0
        hi = diag_sq * 0.25
        best: list[tuple[float, float]] | None = None
        for it in range(24):
            mid = diag_sq * 1e-8 if it == 0 else 0.5 * (lo + hi)
            cand = rdp_pass(closed_in, mid)
            open_cand = cand[:-1] if len(cand) > 1 else cand
            if len(open_cand) <= max_vertices:
                if len(open_cand) >= 3:
                    best = open_cand
                hi = mid
            else:
                lo = mid
        if best and 3 <= len(best) <= max_vertices:
            return best
    target = max(3, max_vertices)
    return [capped[min(len(capped) - 1, (k * len(capped)) // target)] for k in range(target)]


def build_lasso_sql(
    x_column: str,
    y_column: str,
    points: list[tuple[float, float]] | list[list[float]],
    max_vertices: int = 64,
) -> str:
    """Generates a division-free DuckDB `WHERE` predicate matching WebGPU RDP lasso evaluation."""
    verts = _rdp_simplify_py(points, max_vertices)
    if len(verts) < 3:
        return "FALSE"
    qx = quote_sql_ident(x_column)
    qy = quote_sql_ident(y_column)
    min_x = min(v[0] for v in verts)
    max_x = max(v[0] for v in verts)
    min_y = min(v[1] for v in verts)
    max_y = max(v[1] for v in verts)
    if not all(
        math.isfinite(v) and abs(v) <= MAX_LASSO_COORD_ABS
        for v in (min_x, max_x, min_y, max_y)
    ):
        return "FALSE"

    terms: list[str] = []
    n = len(verts)
    j = n - 1
    for i in range(n):
        xi, yi = verts[i]
        xj, yj = verts[j]
        dy = yj - yi
        if math.isfinite(dy) and abs(dy) >= 1e-15:
            try:
                slope = (xj - xi) / dy
            except OverflowError:
                return "FALSE"
            if not math.isfinite(slope) or abs(slope) > MAX_LASSO_COORD_ABS:
                return "FALSE"
            terms.append(
                f"CASE WHEN (({yi} > {qy}) <> ({yj} > {qy})) "
                f"AND ({qx} < (({qy} - {yi}) * {slope} + {xi})) THEN 1 ELSE 0 END"
            )
        j = i
    if not terms:
        return "FALSE"
    aabb = f"({qx} BETWEEN {min_x} AND {max_x}) AND ({qy} BETWEEN {min_y} AND {max_y})"
    parity = f"(({' + '.join(terms)}) % 2) = 1"
    return f"({aabb} AND {parity})"


def _align8(n: int) -> int:
    return (n + 7) & ~7


_MAX_JS_SAFE_INT = (1 << 53) - 1
_MAX_LABEL_SPECS = 4096
_UNSET = object()


_RESERVED_LABEL_KEYS = frozenset(
    {
        "id",
        "row_id",
        "text",
        "label",
        "x",
        "y",
        "attributes",
        "priority",
        "colorHex",
        "color_hex",
        "kind",
        "zoomRange",
        "zoom_range",
    }
)


def _sanitize_label_attr_value(av: Any) -> tuple[bool, Any]:
    if av is None:
        return False, None
    if isinstance(av, bool):
        return True, av
    if isinstance(av, float):
        return (True, av) if math.isfinite(av) else (False, None)
    if isinstance(av, int):
        return True, (str(av) if abs(av) > _MAX_JS_SAFE_INT else av)
    if isinstance(av, str):
        return True, av
    return True, str(av)


def _normalize_label_specs(labels_input: Any | None) -> list[dict[str, Any]]:
    """Normalizes `list[dict]`, Arrow Tables, or DataFrames into JSON-safe `LabelSpec` dicts."""
    if labels_input is None:
        return []
    if isinstance(labels_input, list):
        raw_list = labels_input[:_MAX_LABEL_SPECS]
    elif isinstance(labels_input, pa.Table):
        raw_list = labels_input.slice(0, _MAX_LABEL_SPECS).to_pylist()
    elif isinstance(labels_input, duckdb.DuckDBPyRelation):
        raw_list = _to_arrow_table(labels_input.limit(_MAX_LABEL_SPECS)).to_pylist()
    else:
        nw_df = nw.from_native(labels_input, pass_through=False)
        if isinstance(nw_df, nw.LazyFrame):
            nw_df = nw_df.head(_MAX_LABEL_SPECS).collect()
        else:
            nw_df = nw_df.head(_MAX_LABEL_SPECS)
        raw_list = nw_df.to_arrow().to_pylist()

    out: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        raw_text = item.get("text", item.get("label"))
        if raw_text is None:
            continue
        text = str(raw_text).strip()
        if not text:
            continue
        try:
            fx = float(item["x"])
            fy = float(item["y"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not (math.isfinite(fx) and math.isfinite(fy)):
            continue
        spec: dict[str, Any] = {"text": text, "x": fx, "y": fy}

        raw_id = item.get("id", item.get("row_id"))
        if raw_id is not None and not isinstance(raw_id, bool):
            if isinstance(raw_id, int):
                spec["id"] = raw_id if abs(raw_id) <= _MAX_JS_SAFE_INT else str(raw_id)
            else:
                spec["id"] = str(raw_id)

        clean_attrs: dict[str, Any] = {}
        for fk, fv in item.items():
            s_fk = str(fk)
            if s_fk in _RESERVED_LABEL_KEYS:
                continue
            keep, norm_v = _sanitize_label_attr_value(fv)
            if keep:
                clean_attrs[s_fk] = norm_v
        if isinstance(item.get("attributes"), dict):
            for ak, av in item["attributes"].items():
                keep, norm_v = _sanitize_label_attr_value(av)
                if keep:
                    clean_attrs[str(ak)] = norm_v
        if clean_attrs:
            spec["attributes"] = clean_attrs

        if item.get("priority") is not None and not isinstance(item.get("priority"), bool):
            try:
                fp = float(item["priority"])
                if math.isfinite(fp):
                    spec["priority"] = fp
            except (TypeError, ValueError, OverflowError):
                pass

        raw_color = item.get("colorHex", item.get("color_hex"))
        if raw_color is not None and not isinstance(raw_color, bool):
            if isinstance(raw_color, str):
                s_col = raw_color.strip().lstrip("#")
                if s_col.lower().startswith("0x"):
                    s_col = s_col[2:]
                try:
                    spec["colorHex"] = int(s_col, 16) & 0xFFFFFF
                except ValueError:
                    pass
            else:
                try:
                    spec["colorHex"] = int(raw_color) & 0xFFFFFF
                except (TypeError, ValueError, OverflowError):
                    pass

        raw_kind = item.get("kind")
        if raw_kind in ("cluster", "node"):
            spec["kind"] = raw_kind

        raw_zr = item.get("zoomRange", item.get("zoom_range"))
        if isinstance(raw_zr, (list, tuple)) and len(raw_zr) >= 2:
            try:
                z0 = float(raw_zr[0])
                z1 = float(raw_zr[1])
                if math.isfinite(z0) and math.isfinite(z1):
                    spec["zoomRange"] = [z0, z1]
            except (TypeError, ValueError, OverflowError):
                pass

        out.append(spec)
    return out


def _encode_dge1_static_edges(
    edges_input: Any,
    *,
    sidecar: SidecarStore | None = None,
    x_column: str = "x",
    y_column: str = "y",
    row_id_column: str = "row_id",
) -> bytes:
    """
    Normalizes up to `100,000` static edges (`LIMIT 100001` truncation probe) from a Parquet path,
    DuckDB relation, Arrow Table, Polars/Pandas DataFrame, or dict list into an 8-byte-aligned
    `DGE1` binary payload matching `src/edgeBinaryCodec.ts` byte-for-byte.
    """
    con = duckdb.connect(":memory:")
    con.execute("SET parquet_metadata_cache = true;")
    try:
        if isinstance(edges_input, (str, os.PathLike)):
            ep = str(Path(edges_input).resolve()).replace("'", "''")
            raw_expr = f"read_parquet('{ep}')"
        elif isinstance(edges_input, duckdb.DuckDBPyRelation):
            # Slice relation in DuckDB before Arrow conversion so multi-million-row relations stay bounded
            sliced_tbl = _to_arrow_table(edges_input.limit(MAX_STATIC_EDGES + 1))
            con.register("_dg_stat_in", sliced_tbl)
            raw_expr = "_dg_stat_in"
        elif isinstance(edges_input, pa.Table):
            con.register("_dg_stat_in", edges_input.slice(0, MAX_STATIC_EDGES + 1))
            raw_expr = "_dg_stat_in"
        elif isinstance(edges_input, list):
            sliced_list = edges_input[: MAX_STATIC_EDGES + 1]
            if not sliced_list:
                return struct.pack("<8I", DGE1_MAGIC, DGE1_VERSION, 0, 0, 0, 0, 0, 0)
            # Support JS-style `EdgeSpec` dicts (`source: {x, y}`, `target: {x, y}`) as well as tabular dicts
            first = sliced_list[0]
            if isinstance(first, dict) and isinstance(first.get("source"), dict):
                norm_rows: list[dict[str, Any]] = []
                for item in sliced_list:
                    s_pt = item.get("source") or {}
                    t_pt = item.get("target") or {}
                    row_d: dict[str, Any] = {
                        "sx": float(s_pt.get("x", float("nan"))),
                        "sy": float(s_pt.get("y", float("nan"))),
                        "tx": float(t_pt.get("x", float("nan"))),
                        "ty": float(t_pt.get("y", float("nan"))),
                    }
                    if item.get("sourceRowId") is not None:
                        row_d["src_id"] = str(int(item["sourceRowId"]))
                    if item.get("targetRowId") is not None:
                        row_d["dst_id"] = str(int(item["targetRowId"]))
                    if item.get("weight") is not None:
                        row_d["weight"] = float(item["weight"])
                    if item.get("curvature") is not None:
                        row_d["curvature"] = float(item["curvature"])
                    if item.get("colorHex") is not None:
                        row_d["edge_color_hex"] = int(item["colorHex"]) & 0xFFFFFFFF
                    if item.get("directed") is not None:
                        row_d["edge_directed"] = bool(item["directed"])
                    for k_a, v_a in (item.get("sourceAttributes") or {}).items():
                        row_d[f"src_{k_a}"] = v_a
                    for k_a, v_a in (item.get("targetAttributes") or {}).items():
                        row_d[f"dst_{k_a}"] = v_a
                    norm_rows.append(row_d)
                con.register("_dg_stat_in", pa.Table.from_pylist(norm_rows))
            else:
                con.register("_dg_stat_in", pa.Table.from_pylist(sliced_list))
            raw_expr = "_dg_stat_in"
        else:
            nw_df = nw.from_native(edges_input, pass_through=False)
            if isinstance(nw_df, nw.LazyFrame):
                nw_df = nw_df.head(MAX_STATIC_EDGES + 1).collect()
            else:
                nw_df = nw_df.head(MAX_STATIC_EDGES + 1)
            con.register("_dg_stat_in", nw_df.to_arrow())
            raw_expr = "_dg_stat_in"

        schema_rel = con.sql(f"SELECT * FROM {raw_expr} LIMIT 0")
        cols = list(schema_rel.columns)
        col_set = set(cols)

        src_id_col: str | None = None
        dst_id_col: str | None = None
        for sc, tc in [
            ("source_row_id", "target_row_id"),
            ("src_id", "dst_id"),
            ("sourceRowId", "targetRowId"),
            ("source", "target"),
            ("src", "dst"),
            ("u", "v"),
        ]:
            if sc in col_set and tc in col_set:
                src_id_col, dst_id_col = sc, tc
                break

        use_short_xy = {"sx", "sy", "tx", "ty"}.issubset(col_set)
        has_xy = use_short_xy or {
            "source_x",
            "source_y",
            "target_x",
            "target_y",
        }.issubset(col_set)

        lim_n = MAX_STATIC_EDGES + 1

        def _sql_twos_comp_u64(col_expr: str) -> str:
            return (
                f"COALESCE("
                f"TRY_CAST({col_expr} AS UBIGINT), "
                f"TRY_CAST(CAST(TRY_CAST({col_expr} AS BIGINT) AS HUGEINT) + 18446744073709551616::HUGEINT AS UBIGINT)"
                f")"
            )

        if not has_xy:
            if sidecar is None or src_id_col is None or dst_id_col is None:
                raise ValueError(
                    "static_edges missing (source_x, source_y, target_x, target_y) and no matching sidecar provided."
                )
            scan_sql = sidecar.parquet_scan_sql()
            if scan_sql is not None:
                nodes_expr = scan_sql
                node_cols = sidecar.columns
            else:
                ntbl = sidecar.query_where(None, limit=None)
                con.register("_dg_stat_nodes", ntbl)
                nodes_expr = "_dg_stat_nodes"
                node_cols = list(ntbl.column_names)

            hot_cols = _select_hot_node_attr_cols(
                con, nodes_expr, node_cols, {row_id_column, x_column, y_column, "id"}
            )
            q_nrid = quote_sql_ident(row_id_column)
            qx = quote_sql_ident(x_column)
            qy = quote_sql_ident(y_column)
            q_s = quote_sql_ident(src_id_col)
            q_d = quote_sql_ident(dst_id_col)
            w_sel = (
                f"TRY_CAST(e.{quote_sql_ident('weight')} AS DOUBLE) AS weight"
                if "weight" in col_set
                else "NULL::DOUBLE AS weight"
            )
            curv_sel = (
                f"TRY_CAST(e.{quote_sql_ident('curvature')} AS DOUBLE) AS curvature"
                if "curvature" in col_set
                else "NULL::DOUBLE AS curvature"
            )
            col_c = (
                "edge_color_hex"
                if "edge_color_hex" in col_set
                else ("color_hex" if "color_hex" in col_set else ("colorHex" if "colorHex" in col_set else None))
            )
            color_sel = (
                f"TRY_CAST(e.{quote_sql_ident(col_c)} AS UINTEGER) AS edge_color_hex"
                if col_c
                else "NULL::UINTEGER AS edge_color_hex"
            )
            dir_c = (
                "edge_directed"
                if "edge_directed" in col_set
                else ("directed" if "directed" in col_set else None)
            )
            dir_sel = (
                f"TRY_CAST(e.{quote_sql_ident(dir_c)} AS BOOLEAN) AS edge_directed"
                if dir_c
                else "NULL::BOOLEAN AS edge_directed"
            )
            inline_parts: list[str] = []
            for hc in hot_cols:
                qhc = quote_sql_ident(hc)
                inline_parts.append(f"s.{qhc} AS {quote_sql_ident('src_' + hc)}")
                inline_parts.append(f"t.{qhc} AS {quote_sql_ident('dst_' + hc)}")
            inline_sql = (", " + ", ".join(inline_parts)) if inline_parts else ""

            e_src_u64 = _sql_twos_comp_u64(f"e.{q_s}")
            e_dst_u64 = _sql_twos_comp_u64(f"e.{q_d}")
            s_rid_u64 = _sql_twos_comp_u64(f"s.{q_nrid}")
            t_rid_u64 = _sql_twos_comp_u64(f"t.{q_nrid}")

            sql = (
                f"SELECT "
                f"{e_src_u64} AS _dg_src_id, "
                f"{e_dst_u64} AS _dg_dst_id, "
                f"CAST(s.{qx} AS DOUBLE) AS _dg_sx, "
                f"CAST(s.{qy} AS DOUBLE) AS _dg_sy, "
                f"CAST(t.{qx} AS DOUBLE) AS _dg_tx, "
                f"CAST(t.{qy} AS DOUBLE) AS _dg_ty, "
                f"{w_sel}, {curv_sel}, {color_sel}, {dir_sel}{inline_sql} "
                f"FROM (SELECT * FROM {raw_expr} LIMIT {lim_n}) e "
                f"JOIN {nodes_expr} s ON {s_rid_u64} = {e_src_u64} "
                f"JOIN {nodes_expr} t ON {t_rid_u64} = {e_dst_u64}"
            )
            tbl = _to_arrow_table(con.sql(sql))
        else:
            sx_c = "sx" if use_short_xy else "source_x"
            sy_c = "sy" if use_short_xy else "source_y"
            tx_c = "tx" if use_short_xy else "target_x"
            ty_c = "ty" if use_short_xy else "target_y"
            s_id_sel = (
                f"{_sql_twos_comp_u64(quote_sql_ident(src_id_col))} AS _dg_src_id"
                if src_id_col
                else "NULL::UBIGINT AS _dg_src_id"
            )
            d_id_sel = (
                f"{_sql_twos_comp_u64(quote_sql_ident(dst_id_col))} AS _dg_dst_id"
                if dst_id_col
                else "NULL::UBIGINT AS _dg_dst_id"
            )
            w_sel = (
                f"TRY_CAST({quote_sql_ident('weight')} AS DOUBLE) AS weight"
                if "weight" in col_set
                else "NULL::DOUBLE AS weight"
            )
            curv_sel = (
                f"TRY_CAST({quote_sql_ident('curvature')} AS DOUBLE) AS curvature"
                if "curvature" in col_set
                else "NULL::DOUBLE AS curvature"
            )
            col_c = (
                "edge_color_hex"
                if "edge_color_hex" in col_set
                else ("color_hex" if "color_hex" in col_set else ("colorHex" if "colorHex" in col_set else None))
            )
            color_sel = (
                f"TRY_CAST({quote_sql_ident(col_c)} AS UINTEGER) AS edge_color_hex"
                if col_c
                else "NULL::UINTEGER AS edge_color_hex"
            )
            dir_c = (
                "edge_directed"
                if "edge_directed" in col_set
                else ("directed" if "directed" in col_set else None)
            )
            dir_sel = (
                f"TRY_CAST({quote_sql_ident(dir_c)} AS BOOLEAN) AS edge_directed"
                if dir_c
                else "NULL::BOOLEAN AS edge_directed"
            )
            inline_existing = [
                c for c in cols if (c.startswith("src_") or c.startswith("dst_")) and c not in {"src_id", "dst_id"}
            ]
            inline_sql = (
                ", " + ", ".join(quote_sql_ident(c) for c in inline_existing)
                if inline_existing
                else ""
            )
            sql = (
                f"SELECT {s_id_sel}, {d_id_sel}, "
                f"CAST({quote_sql_ident(sx_c)} AS DOUBLE) AS _dg_sx, "
                f"CAST({quote_sql_ident(sy_c)} AS DOUBLE) AS _dg_sy, "
                f"CAST({quote_sql_ident(tx_c)} AS DOUBLE) AS _dg_tx, "
                f"CAST({quote_sql_ident(ty_c)} AS DOUBLE) AS _dg_ty, "
                f"{w_sel}, {curv_sel}, {color_sel}, {dir_sel}{inline_sql} "
                f"FROM {raw_expr} LIMIT {lim_n}"
            )
            tbl = _to_arrow_table(con.sql(sql))
    finally:
        con.close()

    truncated = tbl.num_rows > MAX_STATIC_EDGES
    if truncated:
        tbl = tbl.slice(0, MAX_STATIC_EDGES)
    N = tbl.num_rows
    if N == 0:
        hdr_flags = 1 if truncated else 0
        return struct.pack("<8I", DGE1_MAGIC, DGE1_VERSION, 0, hdr_flags, 0, 0, 0, 0)

    ep_flags = np.zeros(N, dtype=np.uint8)

    s_id_col_arr = tbl["_dg_src_id"]
    has_any_src_id = s_id_col_arr.null_count < N
    src_ids_u64 = np.zeros(N, dtype="<u8")
    if has_any_src_id:
        valid_s = ~np.asarray(s_id_col_arr.is_null().to_numpy(zero_copy_only=False), dtype=bool)
        filled_s = pa.compute.fill_null(s_id_col_arr, 0)
        if pa.types.is_signed_integer(filled_s.type):
            src_ids_u64[:] = np.asarray(
                filled_s.to_numpy(zero_copy_only=False), dtype="<i8"
            ).view("<u8")
        else:
            src_ids_u64[:] = np.asarray(filled_s.to_numpy(zero_copy_only=False), dtype="<u8")
        ep_flags |= valid_s.astype(np.uint8) * 1

    d_id_col_arr = tbl["_dg_dst_id"]
    has_any_dst_id = d_id_col_arr.null_count < N
    dst_ids_u64 = np.zeros(N, dtype="<u8")
    if has_any_dst_id:
        valid_d = ~np.asarray(d_id_col_arr.is_null().to_numpy(zero_copy_only=False), dtype=bool)
        filled_d = pa.compute.fill_null(d_id_col_arr, 0)
        if pa.types.is_signed_integer(filled_d.type):
            dst_ids_u64[:] = np.asarray(
                filled_d.to_numpy(zero_copy_only=False), dtype="<i8"
            ).view("<u8")
        else:
            dst_ids_u64[:] = np.asarray(filled_d.to_numpy(zero_copy_only=False), dtype="<u8")
        ep_flags |= valid_d.astype(np.uint8) * 2

    src_xy = np.empty(2 * N, dtype="<f8")
    src_xy[0::2] = np.asarray(
        pa.compute.fill_null(tbl["_dg_sx"], float("nan")).to_numpy(zero_copy_only=False),
        dtype="<f8",
    )
    src_xy[1::2] = np.asarray(
        pa.compute.fill_null(tbl["_dg_sy"], float("nan")).to_numpy(zero_copy_only=False),
        dtype="<f8",
    )

    dst_xy = np.empty(2 * N, dtype="<f8")
    dst_xy[0::2] = np.asarray(
        pa.compute.fill_null(tbl["_dg_tx"], float("nan")).to_numpy(zero_copy_only=False),
        dtype="<f8",
    )
    dst_xy[1::2] = np.asarray(
        pa.compute.fill_null(tbl["_dg_ty"], float("nan")).to_numpy(zero_copy_only=False),
        dtype="<f8",
    )

    w_arr = tbl["weight"]
    has_weights = w_arr.null_count < N
    weights_f32 = (
        np.asarray(
            pa.compute.fill_null(w_arr, float("nan")).to_numpy(zero_copy_only=False),
            dtype="<f4",
        )
        if has_weights
        else np.full(N, np.nan, dtype="<f4")
    )

    c_arr = tbl["curvature"]
    has_curv = c_arr.null_count < N
    curv_f32 = (
        np.asarray(
            pa.compute.fill_null(c_arr, float("nan")).to_numpy(zero_copy_only=False),
            dtype="<f4",
        )
        if has_curv
        else np.full(N, np.nan, dtype="<f4")
    )

    col_arr = tbl["edge_color_hex"]
    has_colors = col_arr.null_count < N
    colors_u32 = np.zeros(N, dtype="<u4")
    if has_colors:
        valid_c = ~np.asarray(col_arr.is_null().to_numpy(zero_copy_only=False), dtype=bool)
        colors_u32[:] = np.asarray(
            pa.compute.fill_null(col_arr, 0).to_numpy(zero_copy_only=False), dtype="<u4"
        )
        ep_flags |= valid_c.astype(np.uint8) * 16

    dir_arr = tbl["edge_directed"]
    if dir_arr.null_count < N:
        valid_dir = ~np.asarray(dir_arr.is_null().to_numpy(zero_copy_only=False), dtype=bool)
        dir_vals = np.asarray(
            pa.compute.fill_null(dir_arr, False).to_numpy(zero_copy_only=False), dtype=bool
        )
        ep_flags |= valid_dir.astype(np.uint8) * 4
        ep_flags |= (valid_dir & dir_vals).astype(np.uint8) * 8

    # Optional inlined `src_<col>` / `dst_<col>` attributes
    descriptors: list[dict[str, Any]] = []
    f64_blobs: list[bytes] = []
    attr_bin_len = 0
    for col_name in tbl.column_names:
        if col_name in {"src_id", "dst_id"}:
            continue
        if col_name.startswith("src_"):
            side = "source"
            attr_name = col_name[4:]
        elif col_name.startswith("dst_"):
            side = "target"
            attr_name = col_name[4:]
        else:
            continue
        pa_col = tbl[col_name]
        t_pa = pa_col.type
        if pa.types.is_integer(t_pa) or pa.types.is_floating(t_pa) or pa.types.is_boolean(t_pa):
            src_for_f64 = (
                pa.compute.cast(pa_col, pa.uint8(), safe=False)
                if pa.types.is_boolean(t_pa)
                else pa_col
            )
            casted = pa.compute.cast(src_for_f64, pa.float64(), safe=False)
            arr_f64 = np.asarray(
                pa.compute.fill_null(casted, float("nan")).to_numpy(zero_copy_only=False),
                dtype="<f8",
            )
            descriptors.append(
                {
                    "side": side,
                    "name": attr_name,
                    "kind": "f64",
                    "byteOffset": attr_bin_len,
                }
            )
            raw_b = arr_f64.tobytes()
            f64_blobs.append(raw_b)
            attr_bin_len += len(raw_b)
        else:
            vals = [None if v is None else str(v) for v in pa_col.to_pylist()]
            descriptors.append(
                {
                    "side": side,
                    "name": attr_name,
                    "kind": "json",
                    "values": vals,
                }
            )

    has_attrs = len(descriptors) > 0
    json_bytes = (
        json.dumps(descriptors, separators=(",", ":")).encode("utf-8") if has_attrs else b""
    )
    attr_json_len = len(json_bytes)

    flags_offset = 32 + 60 * N
    flags_end = 32 + 61 * N
    json_start = _align8(flags_end)
    attr_bin_start = _align8(json_start + attr_json_len)
    total_bytes = _align8(attr_bin_start + attr_bin_len)

    if total_bytes > MAX_DGE1_PAYLOAD_BYTES:
        raise ValueError(
            f"Encoded DGE1 static_edges payload ({total_bytes:,} B) exceeds {MAX_DGE1_PAYLOAD_BYTES:,} B cap; "
            f"drop wide string attributes or reduce static edge count."
        )

    header_flags = 2  # DGE1_HEADER_FLAG_HAS_ENDPOINT_FLAGS
    if truncated:
        header_flags |= 1
    if has_weights:
        header_flags |= 4
    if has_curv:
        header_flags |= 8
    if has_colors:
        header_flags |= 16
    if has_any_src_id:
        header_flags |= 32
    if has_any_dst_id:
        header_flags |= 64
    if has_attrs:
        header_flags |= 128

    out = bytearray(total_bytes)
    struct.pack_into(
        "<8I",
        out,
        0,
        DGE1_MAGIC,
        DGE1_VERSION,
        N,
        header_flags,
        attr_json_len,
        attr_bin_len,
        0,
        0,
    )
    out[32 : 32 + 8 * N] = src_ids_u64.tobytes()
    out[32 + 8 * N : 32 + 16 * N] = dst_ids_u64.tobytes()
    out[32 + 16 * N : 32 + 32 * N] = src_xy.tobytes()
    out[32 + 32 * N : 32 + 48 * N] = dst_xy.tobytes()
    out[32 + 48 * N : 32 + 52 * N] = weights_f32.tobytes()
    out[32 + 52 * N : 32 + 56 * N] = curv_f32.tobytes()
    out[32 + 56 * N : 32 + 60 * N] = colors_u32.tobytes()
    out[flags_offset:flags_end] = ep_flags.tobytes()

    if attr_json_len > 0:
        out[json_start : json_start + attr_json_len] = json_bytes
    cursor = attr_bin_start
    for b_chunk in f64_blobs:
        out[cursor : cursor + len(b_chunk)] = b_chunk
        cursor += len(b_chunk)

    return bytes(out)


class DeepgraphWidget(anywidget.AnyWidget):
    """
    Pure-WebGPU `.arrowtiles` scatterplot & ego-network `anywidget` for Marimo and Jupyter.

    - Streams `.arrowtiles` pyramids via zero-copy `mmap` over either a localhost HTTP 206 fast
      path (`transport="auto"`) or `<= 512 KiB`-chunked `CommRangeSource` binary WebSocket frames.
    - Updates reactive traitlets (`selected_row_ids`, `clicked_row`, `selection_clause`,
      `selection_sql`) **strictly on committed selections** (`click`, `brush-end`, `lasso-end`,
      `clear`) so Marimo notebooks never experience `pointermove` cell re-execution storms.
    - Reconstructs and column-validates `selection_sql` **server-side in Python** so untrusted
      client WebSocket payloads can never inject arbitrary SQL into `query_selected()`.
    """

    _esm = _STATIC_WIDGET_JS

    # Server-owned configuration traitlets (Python -> JS; client tampering reverted in Python)
    source_mode = traitlets.Unicode("auto").tag(sync=True)
    http_url = traitlets.Unicode("").tag(sync=True)
    archive_key = traitlets.Unicode("default").tag(sync=True)
    width = traitlets.Unicode("100%").tag(sync=True)
    height = traitlets.Int(560).tag(sync=True)
    power_preference = traitlets.Unicode("high-performance").tag(sync=True)
    show_toolbar = traitlets.Bool(True).tag(sync=True)
    # Python-only SQL schema traitlets (NOT synced over WebSocket so clients cannot redirect columns!)
    x_column = traitlets.Unicode("x")
    y_column = traitlets.Unicode("y")
    row_id_column = traitlets.Unicode("row_id")
    max_selected_row_ids = traitlets.Int(10_000).tag(sync=True)
    keep_columns = traitlets.List(traitlets.Unicode(), default_value=[]).tag(sync=True)
    max_tile_cache_bytes = traitlets.Int(
        allow_none=True, default_value=512 * 1024 * 1024
    ).tag(sync=True)

    encoding = traitlets.Dict(default_value={}).tag(sync=True)
    view_options = traitlets.Dict(default_value={}).tag(sync=True)
    interaction_mode = traitlets.Unicode("pan").tag(sync=True)
    filter_spec = traitlets.Dict(allow_none=True, default_value=None).tag(sync=True)
    static_edges = traitlets.List(traitlets.Dict(), default_value=[]).tag(sync=True)
    edge_style = traitlets.Dict(default_value={}).tag(sync=True)
    hover_edge_style = traitlets.Dict(default_value={}).tag(sync=True)
    pinned_edge_style = traitlets.Dict(default_value={}).tag(sync=True)
    ego_focus_mode = traitlets.Unicode("arcs").tag(sync=True)
    focus_unselected_opacity = traitlets.Float(0.12).tag(sync=True)
    labels = traitlets.List(traitlets.Dict(), default_value=[]).tag(sync=True)
    label_style = traitlets.Dict(default_value={}).tag(sync=True)

    has_sidecar = traitlets.Bool(False).tag(sync=True)
    has_edge_resolver = traitlets.Bool(False).tag(sync=True)
    resolve_edges_on_hover = traitlets.Bool(True).tag(sync=True)

    # Committed reactive output traitlets
    selected_row_ids = traitlets.List(
        traitlets.Union([traitlets.Int(), traitlets.Unicode()]),
        default_value=[],
    ).tag(sync=True)
    selected_row_ids_count = traitlets.Int(0).tag(sync=True)
    selected_row_ids_truncated = traitlets.Bool(False).tag(sync=True)
    clicked_row = traitlets.Dict(allow_none=True, default_value=None).tag(sync=True)
    selection_clause = traitlets.Dict(allow_none=True, default_value=None).tag(sync=True)
    selection_sql = traitlets.Unicode("").tag(sync=True)

    def __init__(
        self,
        data: Any = None,
        *,
        x: str | None = None,
        y: str | None = None,
        color: str | dict[str, Any] | None = None,
        size: str | dict[str, Any] | None = None,
        row_id: str = "row_id",
        columns: list[str] | None = None,
        keep_columns: list[str] | tuple[str, ...] | None = None,
        max_tile_cache_bytes: Any = _UNSET,
        categorical_columns: list[str] | None = None,
        sort_col: str | None = None,
        max_capacity: int = 25_000,
        format_version: str = "0.2",
        area: str | dict[str, Any] | None = "auto",
        point_shape: str | None = None,
        max_disc_pixels: Any = _UNSET,
        background_color: str | int | None = None,
        encoding: dict[str, Any] | None = None,
        view_options: dict[str, Any] | None = None,
        interaction_mode: str = "pan",
        filter_spec: dict[str, Any] | None = None,
        sidecar: Any | None = None,
        edges: Any | None = None,
        static_edges: Any | None = None,
        edge_style: dict[str, Any] | None = None,
        hover_edge_style: dict[str, Any] | None = None,
        pinned_edge_style: dict[str, Any] | None = None,
        ego_focus_mode: str = "arcs",
        focus_unselected_opacity: float = 0.12,
        labels: Any | None = None,
        label_style: dict[str, Any] | None = None,
        resolve_edges: EdgeResolverCallable | None = None,
        resolve_edges_on_hover: bool = True,
        bidirectional_edges: bool = False,
        max_ego_neighbors: int = 48,
        max_click_neighbors: int | None = None,
        max_selected_row_ids: int = 10_000,
        max_filtered_row_ids: int = DEFAULT_MAX_FILTERED_ROW_IDS,
        transport: str = "auto",  # "auto" | "http" | "comm"
        width: str = "100%",
        height: int = 560,
        power_preference: str = "high-performance",
        show_toolbar: bool = True,
        cache_dir: str | os.PathLike[str] | None = None,
        max_cache_bytes: int = DEFAULT_MAX_CACHE_BYTES,
        **kwargs: Any,
    ) -> None:
        if not _STATIC_WIDGET_JS.is_file():
            raise RuntimeError(
                f"Missing built widget asset {_STATIC_WIDGET_JS}. Run `npm run build:widget` first."
            )

        # Accept `x_column` / `y_column` / `row_id_column` keyword aliases (`I4`)
        x = x or kwargs.pop("x_column", None)
        y = y or kwargs.pop("y_column", None)
        if "row_id_column" in kwargs:
            row_id = str(kwargs.pop("row_id_column"))

        self._archive_path: Path | None = None
        self._archive_file: Any = None
        self._archive_mmap: mmap.mmap | None = None
        self._archive_size: int = 0
        self._http_token: str | None = None
        self._sidecar_store: SidecarStore | None = None
        self._duck_edge_resolver: DuckDbEdgeResolver | None = None
        self._custom_edge_callable: EdgeResolverCallable | None = resolve_edges
        self._aborted_req_ids: set[str] = set()
        self._filter_seq: int = 0
        self._latest_row_filter: tuple[int, str, bytes] | None = None
        self._edge_seq: int = 0
        self._latest_static_edges: tuple[int, bytes] | None = None
        self._latest_static_edge_style: dict[str, Any] | None = None
        self.max_filtered_row_ids: int = max(0, int(max_filtered_row_ids))
        self._validated_selection_sql: str = ""
        self._updating_selection_sql: bool = False
        self._updating_server_traits: bool = False
        self._server_sync_values: dict[str, Any] = {
            "source_mode": "auto",
            "http_url": "",
            "archive_key": "default",
            "has_sidecar": False,
            "has_edge_resolver": False,
        }

        norm_focus_mode = "isolate" if str(ego_focus_mode).strip().lower() == "isolate" else "arcs"
        safe_focus_op = max(0.0, min(1.0, float(focus_unselected_opacity)))
        self._max_hover_neighbors: int = max(1, int(max_ego_neighbors))
        self._explicit_max_click_neighbors: bool = max_click_neighbors is not None
        self._max_click_neighbors: int = (
            max(1, int(max_click_neighbors))
            if max_click_neighbors is not None
            else (
                max(2048, self._max_hover_neighbors)
                if norm_focus_mode == "isolate"
                else self._max_hover_neighbors
            )
        )

        merged_enc: dict[str, Any] = dict(encoding or {})
        if color is not None and "color" not in merged_enc:
            merged_enc["color"] = {"field": color} if isinstance(color, str) else color
        if size is not None and "size" not in merged_enc:
            merged_enc["size"] = {"field": size} if isinstance(size, str) else size
        if point_shape is not None and "pointShape" not in merged_enc:
            merged_enc["pointShape"] = str(point_shape)
        if max_disc_pixels is not _UNSET and "maxDiscPixels" not in merged_enc:
            merged_enc["maxDiscPixels"] = (
                None if max_disc_pixels is None else float(max_disc_pixels)
            )
        if background_color is not None and "backgroundColor" not in merged_enc:
            merged_enc["backgroundColor"] = background_color

        norm_keep_cols = (
            [str(c) for c in keep_columns if isinstance(c, str) and len(c) > 0]
            if keep_columns is not None
            else []
        )
        tile_cache_bytes_kw: dict[str, Any] = {}
        if max_tile_cache_bytes is not _UNSET:
            tile_cache_bytes_kw["max_tile_cache_bytes"] = (
                None if max_tile_cache_bytes is None else int(max_tile_cache_bytes)
            )

        super().__init__(
            width=width,
            height=height,
            power_preference=power_preference,
            show_toolbar=show_toolbar,
            interaction_mode=interaction_mode,
            encoding=merged_enc,
            view_options=dict(view_options or {}),
            filter_spec=filter_spec,
            edge_style=dict(edge_style or {}),
            hover_edge_style=dict(hover_edge_style or {}),
            pinned_edge_style=dict(pinned_edge_style or {}),
            ego_focus_mode=norm_focus_mode,
            focus_unselected_opacity=safe_focus_op,
            labels=_normalize_label_specs(labels),
            label_style=dict(label_style or {}),
            resolve_edges_on_hover=resolve_edges_on_hover,
            max_selected_row_ids=max(0, int(max_selected_row_ids)),
            keep_columns=norm_keep_cols,
            **tile_cache_bytes_kw,
            **kwargs,
        )

        self.on_msg(self._on_frontend_msg)

        if data is not None:
            try:
                self._bind_data(
                    data,
                    x=x,
                    y=y,
                    row_id=row_id,
                    columns=columns,
                    categorical_columns=categorical_columns,
                    sort_col=sort_col,
                    max_capacity=max_capacity,
                    format_version=format_version,
                    area=area,
                    sidecar=sidecar,
                    edges=edges,
                    bidirectional_edges=bidirectional_edges,
                    max_ego_neighbors=max_ego_neighbors,
                    transport=transport,
                    cache_dir=cache_dir,
                    max_cache_bytes=max_cache_bytes,
                )
                if static_edges is not None:
                    self.set_edges(static_edges)
            except Exception:
                self.close()
                raise
        elif static_edges is not None:
            self.set_edges(static_edges)

    def _is_valid_sql_column(self, col: str) -> bool:
        if not col or not isinstance(col, str):
            return False
        if self._sidecar_store is not None:
            return col in self._sidecar_store.columns
        allowed_defaults = {self.x_column, self.y_column, self.row_id_column}
        return col in allowed_defaults or bool(_SAFE_FALLBACK_IDENT_RE.match(col))

    def _compute_validated_selection_sql(self) -> str:
        clicked = self.clicked_row
        if isinstance(clicked, dict) and clicked.get("rowId") is not None:
            raw_rid = clicked["rowId"]
            if isinstance(raw_rid, bool):
                return ""
            rid_col = self.row_id_column or "row_id"
            if not self._is_valid_sql_column(rid_col):
                return ""
            try:
                rid_int = int(raw_rid)
            except (TypeError, ValueError, OverflowError):
                return ""
            if rid_int < -(1 << 63) or rid_int >= (1 << 64):
                return ""
            lit = f"{rid_int}::UBIGINT" if rid_int >= (1 << 63) else str(rid_int)
            return f"{quote_sql_ident(rid_col)} = {lit}"

        clause = self.selection_clause
        if not isinstance(clause, dict):
            return ""
        kind = clause.get("kind")
        if not kind or kind == "none":
            return ""

        raw_x = clause.get("xField")
        raw_y = clause.get("yField")
        x_col = str(raw_x) if isinstance(raw_x, str) and raw_x else (self.x_column or "x")
        y_col = str(raw_y) if isinstance(raw_y, str) and raw_y else (self.y_column or "y")
        if not (self._is_valid_sql_column(x_col) and self._is_valid_sql_column(y_col)):
            return ""
        if self._sidecar_store is not None and not (
            self._sidecar_store.is_numeric_or_temporal_column(x_col)
            and self._sidecar_store.is_numeric_or_temporal_column(y_col)
        ):
            return ""

        if kind == "rect":
            rect = clause.get("rect")
            if not isinstance(rect, dict):
                return ""
            try:
                x0 = float(rect["minX"])
                x1 = float(rect["maxX"])
                y0 = float(rect["minY"])
                y1 = float(rect["maxY"])
            except (KeyError, TypeError, ValueError, OverflowError):
                return ""
            if not all(math.isfinite(v) for v in (x0, x1, y0, y1)):
                return ""
            lo_x, hi_x = min(x0, x1), max(x0, x1)
            lo_y, hi_y = min(y0, y1), max(y0, y1)
            qx = quote_sql_ident(x_col)
            qy = quote_sql_ident(y_col)
            return f"({qx} BETWEEN {lo_x} AND {hi_x}) AND ({qy} BETWEEN {lo_y} AND {hi_y})"

        if kind == "lasso":
            lasso = clause.get("lasso")
            pts = lasso.get("points") if isinstance(lasso, dict) else None
            if not isinstance(pts, list) or len(pts) < 3:
                return ""
            try:
                sql = build_lasso_sql(x_col, y_col, pts, 64)
            except (TypeError, ValueError, OverflowError):
                return ""
            return "" if sql == "FALSE" else sql

        return ""

    def _sync_validated_selection_sql(self) -> None:
        sql = self._compute_validated_selection_sql()
        self._validated_selection_sql = sql
        if self.selection_sql != sql:
            self._updating_selection_sql = True
            try:
                self.selection_sql = sql
            finally:
                self._updating_selection_sql = False

    @traitlets.observe(
        "selection_clause",
        "clicked_row",
        "x_column",
        "y_column",
        "row_id_column",
    )
    def _on_selection_inputs_changed(self, _change: Any) -> None:
        self._sync_validated_selection_sql()

    @traitlets.observe("selection_sql")
    def _guard_untrusted_selection_sql(self, change: Any) -> None:
        if self._updating_selection_sql:
            return
        if change["new"] != self._validated_selection_sql:
            self._updating_selection_sql = True
            try:
                self.selection_sql = self._validated_selection_sql
            finally:
                self._updating_selection_sql = False

    def _set_server_trait(self, name: str, val: Any) -> None:
        self._server_sync_values[name] = val
        self._updating_server_traits = True
        try:
            setattr(self, name, val)
        finally:
            self._updating_server_traits = False

    @traitlets.observe(
        "source_mode",
        "http_url",
        "archive_key",
        "has_sidecar",
        "has_edge_resolver",
    )
    def _guard_server_owned_traits(self, change: Any) -> None:
        if self._updating_server_traits:
            return
        name = str(change["name"])
        expected = self._server_sync_values.get(name)
        if change["new"] != expected:
            self._updating_server_traits = True
            try:
                setattr(self, name, expected)
            finally:
                self._updating_server_traits = False

    def _ensure_archive_mmap(self) -> mmap.mmap | None:
        """Lazily maps the local `.arrowtiles` archive only if `CommRangeSource` requests bytes (`I6`)."""
        if self._archive_mmap is not None:
            return self._archive_mmap
        if self._archive_path is None or self._archive_size <= 0:
            return None
        self._archive_file = self._archive_path.open("rb")
        self._archive_mmap = mmap.mmap(self._archive_file.fileno(), 0, access=mmap.ACCESS_READ)
        return self._archive_mmap

    def _bind_data(
        self,
        data: Any,
        *,
        x: str | None,
        y: str | None,
        row_id: str,
        columns: list[str] | None,
        categorical_columns: list[str] | None,
        sort_col: str | None,
        max_capacity: int,
        format_version: str,
        area: str | dict[str, Any] | None,
        sidecar: Any | None,
        edges: Any | None,
        bidirectional_edges: bool,
        max_ego_neighbors: int,
        transport: str,
        cache_dir: str | os.PathLike[str] | None,
        max_cache_bytes: int,
    ) -> None:
        self._release_resources()

        resolved = resolve_dataset_input(
            data,
            x=x,
            y=y,
            row_id=row_id,
            columns=columns,
            categorical_columns=categorical_columns,
            sort_col=sort_col,
            max_capacity=max_capacity,
            format_version=format_version,
            area=area,
            sidecar=sidecar,
            cache_dir=cache_dir,
            max_cache_bytes=max_cache_bytes,
        )
        self._sidecar_store = resolved.sidecar
        self._set_server_trait("has_sidecar", self._sidecar_store is not None)
        self.x_column = resolved.x_column
        self.y_column = resolved.y_column
        self.row_id_column = resolved.row_id_column

        if edges is not None:
            self._duck_edge_resolver = DuckDbEdgeResolver(
                edges,
                nodes_sidecar=self._sidecar_store,
                x_column=self.x_column,
                y_column=self.y_column,
                row_id_column=self.row_id_column,
                bidirectional=bidirectional_edges,
                max_neighbors=max_ego_neighbors,
            )
        self._set_server_trait(
            "has_edge_resolver",
            self._duck_edge_resolver is not None or self._custom_edge_callable is not None,
        )

        if resolved.source_mode == "remote_url":
            rem_url = resolved.remote_url or ""
            self._set_server_trait("http_url", rem_url)
            self._set_server_trait("source_mode", "remote_url")
            self._set_server_trait("archive_key", f"remote:{rem_url}")
            return

        assert resolved.archive_path is not None
        apath = resolved.archive_path
        st = apath.stat()
        self._archive_path = apath
        self._archive_size = st.st_size

        if transport in ("auto", "http"):
            daemon = get_shared_range_daemon()
            tok, url = daemon.register_file(apath)
            self._http_token = tok
            self._set_server_trait("http_url", url)
            self._set_server_trait("source_mode", transport)
        elif transport == "comm":
            self._ensure_archive_mmap()
            self._set_server_trait("http_url", "")
            self._set_server_trait("source_mode", "comm")
        else:
            raise ValueError(
                f"Unsupported transport='{transport}'; expected 'auto', 'http', or 'comm'."
            )

        self._set_server_trait(
            "archive_key", f"{apath.name}:{self._archive_size}:{int(st.st_mtime_ns)}"
        )

    def _on_frontend_msg(
        self,
        _widget: Any,
        content: dict[str, Any],
        _buffers: list[Any] | None = None,
    ) -> None:
        if not isinstance(content, dict):
            return
        mtype = content.get("type")

        if mtype == "frontend_ready":
            if self._latest_row_filter is not None:
                seq, dtype, raw_bytes = self._latest_row_filter
                self._send_binary_row_filter(seq, dtype, raw_bytes)
            if self._latest_static_edges is not None:
                eseq, edge_bytes = self._latest_static_edges
                self._send_binary_static_edges(
                    eseq, edge_bytes, style=self._latest_static_edge_style
                )
            elif self._latest_static_edge_style is not None:
                self.send(
                    {
                        "type": "static_edges_bin",
                        "edgeSeq": self._edge_seq,
                        "dtype": "supersede_json",
                        "style": self._latest_static_edge_style,
                    }
                )
            return

        if mtype in ("range_abort", "rpc_abort"):
            req_id = content.get("reqId")
            if isinstance(req_id, str):
                self._aborted_req_ids.add(req_id)
                if len(self._aborted_req_ids) > 512:
                    self._aborted_req_ids.clear()
            return

        if mtype == "range_req":
            req_id = str(content.get("reqId", ""))
            if req_id in self._aborted_req_ids:
                self._aborted_req_ids.discard(req_id)
                return
            raw_off = content.get("offset", 0)
            raw_len = content.get("length", 0)
            if isinstance(raw_off, bool) or isinstance(raw_len, bool):
                self.send(
                    {"type": "range_res", "reqId": req_id, "error": "Invalid range offset/length"}
                )
                return
            try:
                offset = max(0, int(raw_off))
                length = max(0, int(raw_len))
            except (TypeError, ValueError, OverflowError):
                self.send(
                    {"type": "range_res", "reqId": req_id, "error": "Invalid range offset/length"}
                )
                return
            if length > EXPLICIT_RANGE_MAX_BYTES:
                self.send(
                    {
                        "type": "range_res",
                        "reqId": req_id,
                        "error": f"Range length {length} exceeds {EXPLICIT_RANGE_MAX_BYTES} B limit",
                    }
                )
                return

            mm = self._ensure_archive_mmap()
            if mm is None:
                if self._archive_path is not None and self._archive_size == 0:
                    self.send(
                        {
                            "type": "range_res",
                            "reqId": req_id,
                            "partIndex": 0,
                            "totalParts": 1,
                            "byteOffset": 0,
                            "totalLength": 0,
                        },
                        buffers=[memoryview(b"")],
                    )
                else:
                    self.send(
                        {"type": "range_res", "reqId": req_id, "error": "No local archive mapped"}
                    )
                return

            offset = min(offset, self._archive_size)
            end = min(self._archive_size, offset + length)
            actual_len = max(0, end - offset)

            if actual_len <= COMM_CHUNK_BYTES:
                mv = memoryview(mm)[offset:end]
                try:
                    self.send(
                        {
                            "type": "range_res",
                            "reqId": req_id,
                            "partIndex": 0,
                            "totalParts": 1,
                            "byteOffset": 0,
                            "totalLength": actual_len,
                        },
                        buffers=[mv],
                    )
                finally:
                    mv.release()
                return

            total_parts = math.ceil(actual_len / COMM_CHUNK_BYTES)
            for part_idx in range(total_parts):
                if req_id in self._aborted_req_ids:
                    self._aborted_req_ids.discard(req_id)
                    return
                rel_off = part_idx * COMM_CHUNK_BYTES
                c_start = offset + rel_off
                c_end = min(end, c_start + COMM_CHUNK_BYTES)
                mv = memoryview(mm)[c_start:c_end]
                try:
                    self.send(
                        {
                            "type": "range_res",
                            "reqId": req_id,
                            "partIndex": part_idx,
                            "totalParts": total_parts,
                            "byteOffset": rel_off,
                            "totalLength": actual_len,
                        },
                        buffers=[mv],
                    )
                finally:
                    mv.release()
            return

        if mtype == "resolve_row":
            req_id = str(content.get("reqId", ""))
            if req_id in self._aborted_req_ids:
                self._aborted_req_ids.discard(req_id)
                return
            try:
                attrs = (
                    self._sidecar_store.lookup_row(content["rowId"])
                    if self._sidecar_store is not None
                    else {}
                )
                self.send({"type": "resolve_row_res", "reqId": req_id, "attributes": attrs})
            except Exception as exc:
                self.send({"type": "resolve_row_res", "reqId": req_id, "error": str(exc)})
            return

        if mtype == "resolve_edges":
            req_id = str(content.get("reqId", ""))
            if req_id in self._aborted_req_ids:
                self._aborted_req_ids.discard(req_id)
                return
            try:
                row_id = content["rowId"]
                trigger = str(content.get("trigger", "click"))
                raw_sx = content.get("spatialX", content.get("dataX", 0.0))
                raw_sy = content.get("spatialY", content.get("dataY", 0.0))
                dx = float(raw_sx if raw_sx is not None else 0.0)
                dy = float(raw_sy if raw_sy is not None else 0.0)
                if self._custom_edge_callable is not None:
                    edges_out = self._custom_edge_callable(row_id, trigger, dx, dy)
                elif self._duck_edge_resolver is not None:
                    lim = (
                        self._max_click_neighbors
                        if trigger == "click"
                        else self._max_hover_neighbors
                    )
                    edges_out = self._duck_edge_resolver.resolve_ego_specs(
                        row_id,
                        data_x=dx,
                        data_y=dy,
                        max_neighbors_override=lim,
                    )
                else:
                    edges_out = []
                self.send({"type": "resolve_edges_res", "reqId": req_id, "edges": edges_out})
            except Exception as exc:
                self.send({"type": "resolve_edges_res", "reqId": req_id, "error": str(exc)})

    # ------------------------------------------------------------------
    # Public Python Convenience API
    # ------------------------------------------------------------------

    def set_filter(
        self,
        *,
        rect: dict[str, float] | None = None,
        lasso: list[tuple[float, float]] | list[list[float]] | None = None,
        ranges: dict[str, tuple[float, float] | list[float]] | None = None,
        categories: dict[str, list[str | int]] | None = None,
        unselected_opacity: float = 0.0,
    ) -> None:
        """Applies a zero-SQL GPU uniform cross-filter (`Path A`). Pass all `None` to clear."""
        if (
            rect is None
            and lasso is None
            and not ranges
            and not categories
            and unselected_opacity <= 0.0
        ):
            self.filter_spec = None
            return
        spec: dict[str, Any] = {}
        if rect is not None:
            spec["rect"] = dict(rect)
        if lasso is not None:
            spec["lasso"] = {"points": [[float(p[0]), float(p[1])] for p in lasso]}
        if ranges:
            spec["ranges"] = {k: [float(v[0]), float(v[1])] for k, v in ranges.items()}
        if categories:
            spec["categories"] = {k: list(v) for k, v in categories.items()}
        if unselected_opacity > 0.0:
            spec["unselectedOpacity"] = float(unselected_opacity)
        self.filter_spec = spec

    def set_filtered_row_ids(self, ids: Any | None) -> None:
        """Streams a binary `u32`/`u64` `row_id` visibility filter (`<= 512 KiB` chunks) to WebGPU."""
        if ids is None:
            self._filter_seq += 1
            self._latest_row_filter = None
            self.send({"type": "rowid_filter_bin", "filterSeq": self._filter_seq, "dtype": "clear"})
            return

        if isinstance(ids, np.ndarray):
            if np.issubdtype(ids.dtype, np.signedinteger):
                arr_u64 = np.asarray(ids, dtype=np.int64).view(np.uint64)
            else:
                arr_u64 = np.asarray(ids, dtype=np.uint64)
        elif isinstance(ids, (pa.Array, pa.ChunkedArray)):
            clean_ids = ids.drop_null()
            if pa.types.is_signed_integer(clean_ids.type):
                arr_u64 = np.asarray(
                    clean_ids.to_numpy(zero_copy_only=False), dtype=np.int64
                ).view(np.uint64)
            else:
                arr_u64 = np.asarray(
                    pa.compute.cast(clean_ids, pa.uint64()).to_numpy(zero_copy_only=False),
                    dtype=np.uint64,
                )
        else:
            items: list[int] = []
            for v in ids:
                if v is None or isinstance(v, bool):
                    continue
                iv = int(v)
                if iv < -(1 << 63) or iv >= (1 << 64):
                    raise ValueError(f"row_id out of 64-bit bounds: {iv}")
                items.append(iv & 0xFFFFFFFFFFFFFFFF)
            arr_u64 = np.array(items, dtype=np.uint64)

        if self.max_filtered_row_ids > 0 and arr_u64.size > self.max_filtered_row_ids:
            raise ValueError(
                f"set_filtered_row_ids count ({arr_u64.size:,}) exceeds max_filtered_row_ids "
                f"({self.max_filtered_row_ids:,}); narrow the filter or use set_filter() GPU Path A."
            )

        self._filter_seq += 1
        seq = self._filter_seq

        if arr_u64.size == 0:
            self._latest_row_filter = (seq, "u32", b"")
            self._send_binary_row_filter(seq, "u32", b"")
            return
        if int(arr_u64.max()) <= 0xFFFFFFFF:
            raw_u32 = arr_u64.astype("<u4", copy=False).tobytes()
            self._latest_row_filter = (seq, "u32", raw_u32)
            self._send_binary_row_filter(seq, "u32", raw_u32)
        else:
            raw_u64 = arr_u64.astype("<u8", copy=False).tobytes()
            self._latest_row_filter = (seq, "u64", raw_u64)
            self._send_binary_row_filter(seq, "u64", raw_u64)

    def filter_by_sql(self, where_sql: str | None, params: Any = None) -> int:
        """Executes `SELECT row_id FROM sidecar WHERE <where_sql>` in DuckDB and pushes binary masks to WebGPU."""
        self._filter_seq += 1
        seq = self._filter_seq
        if not where_sql or not where_sql.strip():
            self._latest_row_filter = None
            self.send({"type": "rowid_filter_bin", "filterSeq": seq, "dtype": "clear"})
            return -1
        if self._sidecar_store is None:
            raise RuntimeError(
                "filter_by_sql requires a sidecar DataFrame, Arrow Table, or Parquet source."
            )
        dtype, raw_bytes = self._sidecar_store.query_row_ids_binary(
            where_sql, params=params, max_rows=self.max_filtered_row_ids
        )
        if dtype == "clear":
            self._latest_row_filter = None
            self.send({"type": "rowid_filter_bin", "filterSeq": seq, "dtype": "clear"})
            return -1
        elem_size = 8 if dtype == "u64" else 4
        count = len(raw_bytes) // elem_size
        self._latest_row_filter = (seq, dtype, raw_bytes)
        self._send_binary_row_filter(seq, dtype, raw_bytes)
        return count

    def _send_binary_row_filter(self, seq: int, dtype: str, raw_bytes: bytes) -> None:
        total_bytes = len(raw_bytes)
        if total_bytes <= COMM_CHUNK_BYTES:
            self.send(
                {
                    "type": "rowid_filter_bin",
                    "filterSeq": seq,
                    "dtype": dtype,
                    "partIndex": 0,
                    "totalParts": 1,
                    "byteOffset": 0,
                    "totalBytes": total_bytes,
                },
                buffers=[memoryview(raw_bytes)],
            )
            return
        total_parts = math.ceil(total_bytes / COMM_CHUNK_BYTES)
        mv_all = memoryview(raw_bytes)
        try:
            for part_idx in range(total_parts):
                off = part_idx * COMM_CHUNK_BYTES
                end = min(total_bytes, off + COMM_CHUNK_BYTES)
                self.send(
                    {
                        "type": "rowid_filter_bin",
                        "filterSeq": seq,
                        "dtype": dtype,
                        "partIndex": part_idx,
                        "totalParts": total_parts,
                        "byteOffset": off,
                        "totalBytes": total_bytes,
                    },
                    buffers=[mv_all[off:end]],
                )
        finally:
            mv_all.release()

    def query_selected(
        self,
        *,
        columns: str | list[str] = "*",
        limit: int | None = 1000,
    ) -> pa.Table:
        """Queries the backing DuckDB/Parquet sidecar using the server-validated `_validated_selection_sql`."""
        if self._sidecar_store is None:
            raise RuntimeError(
                "query_selected requires a sidecar DataFrame, Arrow Table, or Parquet source."
            )
        sql = self._validated_selection_sql
        if not sql:
            return self._sidecar_store.query_where("FALSE", columns=columns, limit=0)
        return self._sidecar_store.query_where(sql, columns=columns, limit=limit)

    def query_clicked_neighbors(self) -> pa.Table | None:
        """Returns the exact 1-hop DuckDB neighbor rows + attributes for the currently clicked node."""
        if self._duck_edge_resolver is None or not isinstance(self.clicked_row, dict):
            return None
        rid = self.clicked_row.get("rowId")
        if rid is None or isinstance(rid, bool):
            return None
        dx = self.clicked_row.get("spatialX", self.clicked_row.get("dataX"))
        dy = self.clicked_row.get("spatialY", self.clicked_row.get("dataY"))
        try:
            fx = float(dx) if dx is not None and not isinstance(dx, bool) else None
            fy = float(dy) if dy is not None and not isinstance(dy, bool) else None
            return self._duck_edge_resolver.query_neighbors_arrow(
                rid,
                data_x=fx,
                data_y=fy,
                max_neighbors_override=self._max_click_neighbors,
            )
        except (TypeError, ValueError, OverflowError):
            return None

    def _send_binary_static_edges(
        self,
        seq: int,
        raw_bytes: bytes,
        *,
        style: dict[str, Any] | None = None,
    ) -> None:
        total_bytes = len(raw_bytes)
        style_extra = {"style": style} if style is not None else {}
        if total_bytes <= COMM_CHUNK_BYTES:
            self.send(
                {
                    "type": "static_edges_bin",
                    "edgeSeq": seq,
                    "dtype": "dge1",
                    "partIndex": 0,
                    "totalParts": 1,
                    "byteOffset": 0,
                    "totalBytes": total_bytes,
                    **style_extra,
                },
                buffers=[memoryview(raw_bytes)],
            )
            return
        total_parts = math.ceil(total_bytes / COMM_CHUNK_BYTES)
        mv_all = memoryview(raw_bytes)
        try:
            for part_idx in range(total_parts):
                off = part_idx * COMM_CHUNK_BYTES
                end = min(total_bytes, off + COMM_CHUNK_BYTES)
                part_extra = style_extra if part_idx == 0 else {}
                self.send(
                    {
                        "type": "static_edges_bin",
                        "edgeSeq": seq,
                        "dtype": "dge1",
                        "partIndex": part_idx,
                        "totalParts": total_parts,
                        "byteOffset": off,
                        "totalBytes": total_bytes,
                        **part_extra,
                    },
                    buffers=[mv_all[off:end]],
                )
        finally:
            mv_all.release()

    def set_edges(
        self,
        edges: Any | None,
        style: dict[str, Any] | None = None,
    ) -> None:
        """Sets static curved Bézier arcs (`<= 100,000`). Small `<= 256`-item `EdgeSpec` lists sync
        via JSON traitlet; larger lists, DataFrames, Arrow Tables, DuckDB relations, and Parquet paths
        stream via `<= 512 KiB` `DGE1` binary WebSocket chunks."""
        if style is not None:
            self._latest_static_edge_style = dict(style)
        style_extra = (
            {"style": self._latest_static_edge_style}
            if style is not None and self._latest_static_edge_style is not None
            else {}
        )

        self._edge_seq += 1
        seq = self._edge_seq

        if edges is None or (isinstance(edges, list) and len(edges) == 0):
            self._latest_static_edges = None
            self.static_edges = []
            self.send(
                {"type": "static_edges_bin", "edgeSeq": seq, "dtype": "clear", **style_extra}
            )
            return

        if (
            isinstance(edges, list)
            and len(edges) <= 256
            and isinstance(edges[0], dict)
            and isinstance(edges[0].get("source"), dict)
            and isinstance(edges[0].get("target"), dict)
        ):
            self._latest_static_edges = None
            self.send(
                {
                    "type": "static_edges_bin",
                    "edgeSeq": seq,
                    "dtype": "supersede_json",
                    **style_extra,
                }
            )
            if self.static_edges:
                self.static_edges = []
            self.static_edges = list(edges)
            return

        dge1_bytes = _encode_dge1_static_edges(
            edges,
            sidecar=self._sidecar_store,
            x_column=self.x_column,
            y_column=self.y_column,
            row_id_column=self.row_id_column,
        )
        # Check whether the table resolved to 0 rows
        hdr_count = struct.unpack_from("<I", dge1_bytes, 8)[0] if len(dge1_bytes) >= 32 else 0
        if hdr_count == 0:
            self._latest_static_edges = None
            self.static_edges = []
            self.send(
                {"type": "static_edges_bin", "edgeSeq": seq, "dtype": "clear", **style_extra}
            )
            return

        if self.static_edges:
            self.static_edges = []
        self._latest_static_edges = (seq, dge1_bytes)
        self._send_binary_static_edges(
            seq, dge1_bytes, style=self._latest_static_edge_style
        )

    def set_edge_style(self, style: dict[str, Any]) -> None:
        self._latest_static_edge_style = None
        self.edge_style = dict(style)

    def set_hover_edge_style(self, style: dict[str, Any]) -> None:
        self.hover_edge_style = dict(style)

    def set_pinned_edge_style(self, style: dict[str, Any]) -> None:
        self.pinned_edge_style = dict(style)

    def set_ego_focus_mode(
        self,
        mode: str,
        *,
        unselected_opacity: float | None = None,
    ) -> None:
        norm = "isolate" if str(mode).strip().lower() == "isolate" else "arcs"
        if not self._explicit_max_click_neighbors:
            self._max_click_neighbors = (
                max(2048, self._max_hover_neighbors)
                if norm == "isolate"
                else self._max_hover_neighbors
            )
        if unselected_opacity is not None:
            self.focus_unselected_opacity = max(0.0, min(1.0, float(unselected_opacity)))
        self.ego_focus_mode = norm

    def set_labels(
        self,
        labels: Any | None,
        style: dict[str, Any] | None = None,
    ) -> None:
        """Sets collision-culled screen-space pill labels (`list[dict]`, Arrow Table, or DataFrame)."""
        if style is not None:
            self.label_style = dict(style)
        self.labels = _normalize_label_specs(labels)

    def set_label_style(self, style: dict[str, Any]) -> None:
        """Updates `LabelOverlay` visual and collision-culling options."""
        self.label_style = dict(style)

    def set_encoding(self, encoding: dict[str, Any]) -> None:
        self.encoding = dict(encoding)

    def fit_view(self) -> None:
        self.send({"type": "fit_view"})

    def set_viewport(
        self,
        *,
        x: float | None = None,
        y: float | None = None,
        zoom: float | None = None,
    ) -> None:
        vp: dict[str, float] = {}
        if x is not None:
            vp["x"] = float(x)
        if y is not None:
            vp["y"] = float(y)
        if zoom is not None:
            vp["zoom"] = float(zoom)
        if vp:
            self.send({"type": "set_viewport", "viewport": vp})

    def clear_selection(self) -> None:
        self.selected_row_ids = []
        self.selected_row_ids_count = 0
        self.selected_row_ids_truncated = False
        self.clicked_row = None
        self.selection_clause = {"kind": "none", "xField": None, "yField": None}
        self._sync_validated_selection_sql()
        self.send({"type": "clear_selection"})

    def _release_resources(self) -> None:
        if self._http_token is not None:
            try:
                get_shared_range_daemon().unregister_token(self._http_token)
            except Exception:
                pass
            self._http_token = None
        if self._archive_mmap is not None:
            try:
                self._archive_mmap.close()
            except BufferError:
                pass
            self._archive_mmap = None
        if self._archive_file is not None:
            try:
                self._archive_file.close()
            except Exception:
                pass
            self._archive_file = None
        self._archive_path = None
        self._latest_row_filter = None
        self._latest_static_edges = None
        self._latest_static_edge_style = None
        if self._duck_edge_resolver is not None:
            self._duck_edge_resolver.close()
            self._duck_edge_resolver = None
        if self._sidecar_store is not None:
            self._sidecar_store.close()
            self._sidecar_store = None

    def close(self) -> None:
        self._release_resources()
        super().close()

    def __enter__(self) -> DeepgraphWidget:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self._release_resources()
        except Exception:
            pass


def plot(data: Any = None, **kwargs: Any) -> DeepgraphWidget:
    """Create and configure a WebGPU `DeepgraphWidget` from an `.arrowtiles` path, URL, Parquet file, or DataFrame."""
    return DeepgraphWidget(data, **kwargs)
