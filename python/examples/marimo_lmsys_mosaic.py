import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def _():
    import hashlib
    import os
    import uuid
    from pathlib import Path

    import arrowtiles
    import duckdb
    import marimo as mo
    import pyarrow as pa
    import pyarrow.parquet as pq

    import pydeepgraph as dg
    from pydeepgraph import get_cache_dir

    return (
        Path,
        arrowtiles,
        dg,
        duckdb,
        get_cache_dir,
        hashlib,
        mo,
        os,
        pa,
        pq,
        uuid,
    )


@app.cell
def _(Path, arrowtiles, dg, duckdb, get_cache_dir, hashlib, os, pa, pq, uuid):
    _MORTON_MACROS_SQL = """
    CREATE TEMP MACRO _dg_spread16(v) AS (
        SELECT (
            ((((((((x0 | (x0 << 16)) & 281470681808895::UBIGINT)
            | (((x0 | (x0 << 16)) & 281470681808895::UBIGINT) << 8)) & 71777214294589695::UBIGINT)
            | (((((x0 | (x0 << 16)) & 281470681808895::UBIGINT)
            | (((x0 | (x0 << 16)) & 281470681808895::UBIGINT) << 8)) & 71777214294589695::UBIGINT) << 4)) & 1085102592571150095::UBIGINT)
            | (((((((x0 | (x0 << 16)) & 281470681808895::UBIGINT)
            | (((x0 | (x0 << 16)) & 281470681808895::UBIGINT) << 8)) & 71777214294589695::UBIGINT)
            | (((((x0 | (x0 << 16)) & 281470681808895::UBIGINT)
            | (((x0 | (x0 << 16)) & 281470681808895::UBIGINT) << 8)) & 71777214294589695::UBIGINT) << 4)) & 1085102592571150095::UBIGINT) << 2)) & 3689348814741910323::UBIGINT)
            | (((((((((x0 | (x0 << 16)) & 281470681808895::UBIGINT)
            | (((x0 | (x0 << 16)) & 281470681808895::UBIGINT) << 8)) & 71777214294589695::UBIGINT)
            | (((((x0 | (x0 << 16)) & 281470681808895::UBIGINT)
            | (((x0 | (x0 << 16)) & 281470681808895::UBIGINT) << 8)) & 71777214294589695::UBIGINT) << 4)) & 1085102592571150095::UBIGINT)
            | (((((((x0 | (x0 << 16)) & 281470681808895::UBIGINT)
            | (((x0 | (x0 << 16)) & 281470681808895::UBIGINT) << 8)) & 71777214294589695::UBIGINT)
            | (((((x0 | (x0 << 16)) & 281470681808895::UBIGINT)
            | (((x0 | (x0 << 16)) & 281470681808895::UBIGINT) << 8)) & 71777214294589695::UBIGINT) << 4)) & 1085102592571150095::UBIGINT) << 2)) & 3689348814741910323::UBIGINT) << 1)
        ) & 6148914691236517205::UBIGINT
        FROM (SELECT (least(65535::BIGINT, greatest(0::BIGINT, CAST(round(v) AS BIGINT))))::UBIGINT AS x0)
    );
    CREATE TEMP MACRO _dg_morton2d(ix, iy) AS (_dg_spread16(ix) | (_dg_spread16(iy) << 1));
    """

    def _discover_lmsys_archive() -> Path:
        env_override = os.environ.get("PYDEEPGRAPH_LMSYS_ARCHIVE")
        if env_override:
            p = Path(env_override).expanduser().resolve()
            if p.is_file():
                return p
            raise FileNotFoundError(f"PYDEEPGRAPH_LMSYS_ARCHIVE not found: {p}")

        repo_root = Path(__file__).resolve().parents[2]
        candidates = [
            repo_root / "public" / "lmsys_full_v01.arrowtiles",
            repo_root.parent / "arrowtiles" / "samples" / "lmsys_full_v01.arrowtiles",
            repo_root.parent / "duckdb-arrowtiles" / "samples" / "lmsys_full_v01.arrowtiles",
            repo_root / "public" / "lmsys_sample.arrowtiles",
            repo_root.parent / "arrowtiles" / "samples" / "lmsys_sample.arrowtiles",
            repo_root.parent / "duckdb-arrowtiles" / "samples" / "lmsys_sample.arrowtiles",
        ]
        for cand in candidates:
            if cand.is_file():
                return cand.resolve()
        raise FileNotFoundError(
            "No LMSys .arrowtiles archive found. Generate samples in ../arrowtiles or set PYDEEPGRAPH_LMSYS_ARCHIVE."
        )

    def _discover_validated_lmsys_parquet(
        total_rows: int,
        sample_tile: pa.Table | None,
    ) -> Path | None:
        env_pq = os.environ.get("PYDEEPGRAPH_LMSYS_PARQUET")
        repo_root = Path(__file__).resolve().parents[2]
        candidates: list[Path] = []
        if env_pq:
            candidates.append(Path(env_pq).expanduser().resolve())
        else:
            candidates.extend(
                [
                    repo_root / "public" / "lmsys.parquet",
                    repo_root.parent / "lmsys.parquet",
                    repo_root.parent / "arrowtiles" / "lmsys.parquet",
                    repo_root.parent / "duckdb-arrowtiles" / "lmsys.parquet",
                ]
            )

        required_cols = {"x_umap", "y_umap", "model", "num_of_tokens"}
        for cand in candidates:
            if not cand.is_file():
                continue
            try:
                pq_meta = pq.read_metadata(cand)
                if total_rows > 0 and pq_meta.num_rows != total_rows:
                    continue
                pq_cols = set(pq.read_schema(cand).names)
                if not required_cols.issubset(pq_cols):
                    continue
                if sample_tile is not None and sample_tile.num_rows > 0:
                    take_n = min(5, sample_tile.num_rows)
                    sub = sample_tile.slice(0, take_n)
                    rids = [int(v) for v in sub["row_id"].to_pylist()]
                    models = [str(v) for v in sub["model"].to_pylist()]
                    xs = [float(v) for v in sub["x_decoded"].to_pylist()]
                    ys = [float(v) for v in sub["y_decoded"].to_pylist()]
                    if max(rids) >= pq_meta.num_rows:
                        continue
                    c_esc = str(cand.resolve()).replace("'", "''")
                    rid_list = ", ".join(str(r) for r in rids)
                    con = duckdb.connect(":memory:")
                    try:
                        rows = con.execute(
                            f"""
                            SELECT
                                CAST(file_row_number AS BIGINT) AS rid,
                                CAST(model AS VARCHAR) AS model,
                                CAST(x_umap AS DOUBLE) AS xu,
                                CAST(y_umap AS DOUBLE) AS yu
                            FROM read_parquet('{c_esc}', file_row_number=true)
                            WHERE file_row_number IN ({rid_list})
                            """
                        ).fetchall()
                    finally:
                        con.close()
                    by_id = {int(r[0]): (str(r[1]), float(r[2]), float(r[3])) for r in rows}
                    if len(by_id) != len(set(rids)):
                        continue
                    ok = True
                    for rid, mod, xd, yd in zip(rids, models, xs, ys, strict=False):
                        got = by_id.get(rid)
                        if (
                            got is None
                            or got[0] != mod
                            or abs(got[1] - xd) > 0.15
                            or abs(got[2] - yd) > 0.15
                        ):
                            ok = False
                            break
                    if not ok:
                        continue
                return cand.resolve()
            except Exception:
                continue
        return None

    def _load_or_build_lmsys_graph_assets(
        archive_path: Path,
    ) -> tuple[
        Path,
        Path,
        Path | None,
        int,
        float,
        float,
        bool,
        bool,
        bool,
        bool,
        list[dict[str, object]],
    ]:
        st = archive_path.stat()
        with arrowtiles.ArrowTilesReader(archive_path) as reader:
            meta = reader.metadata()
            bounds = meta.get("bounds") or {}
            span_x = float(bounds.get("max_x", 100.0)) - float(bounds.get("min_x", 0.0))
            span_y = float(bounds.get("max_y", 100.0)) - float(bounds.get("min_y", 0.0))
            archive_span = max(1e-6, span_x, span_y)
            total_rows = int(meta.get("total_rows") or 0)

            sample_tile: pa.Table | None = None
            for (_z, _tx, _ty), tbl in reader.iter_tiles(
                decode_coords=True, decode_categories=True
            ):
                if tbl.num_rows > 0:
                    sample_tile = tbl
                    break

            tile_cols = set(sample_tile.schema.names) if sample_tile is not None else set()
            has_ncvis_tiles = {"x_ncvis", "y_ncvis"}.issubset(tile_cols)
            has_turn_tiles = "turn" in tile_cols
            has_clusters_28 = "clusters_28" in tile_cols
            has_role_tiles = "role" in tile_cols
            validated_pq = _discover_validated_lmsys_parquet(total_rows, sample_tile)

            pq_sig = "tiles_only"
            if validated_pq is not None:
                pst = validated_pq.stat()
                pq_sig = f"{validated_pq.name}:{pst.st_size}:{pst.st_mtime_ns}"

            nodes_cache_key = hashlib.sha256(
                f"{archive_path.name}:{st.st_size}:{st.st_mtime_ns}:{pq_sig}:p2_csr_v4".encode()
            ).hexdigest()[:20]
            edges_cache_key = hashlib.sha256(
                f"{archive_path.name}:{st.st_size}:{st.st_mtime_ns}:{pq_sig}:p2_conv_v5".encode()
            ).hexdigest()[:20]
            cdir = get_cache_dir()
            nodes_pq = cdir / f"lmsys_nodes_{nodes_cache_key}.parquet"
            edges_pq = cdir / f"lmsys_edges_{edges_cache_key}.parquet"
            tears_pq = cdir / f"lmsys_tears_{nodes_cache_key}.parquet"

            if not nodes_pq.is_file():
                tmp_nodes = cdir / f"lmsys_nodes_{nodes_cache_key}_{uuid.uuid4().hex[:8]}.tmp.parquet"
                raw_tmp = cdir / f"lmsys_raw_{nodes_cache_key}_{uuid.uuid4().hex[:8]}.tmp.parquet"
                writer: pq.ParquetWriter | None = None
                try:
                    if validated_pq is not None:
                        vpq_cols = set(pq.read_schema(validated_pq).names)
                        vpq_esc = str(validated_pq).replace("'", "''")
                        tmp_esc = str(tmp_nodes).replace("'", "''")
                        nx_expr = (
                            "CAST(x_ncvis AS DOUBLE)"
                            if "x_ncvis" in vpq_cols
                            else "CAST(x_umap AS DOUBLE)"
                        )
                        ny_expr = (
                            "CAST(y_ncvis AS DOUBLE)"
                            if "y_ncvis" in vpq_cols
                            else "CAST(y_umap AS DOUBLE)"
                        )
                        conv_expr = (
                            "CAST(conversation_id AS VARCHAR)"
                            if "conversation_id" in vpq_cols
                            else "NULL::VARCHAR"
                        )
                        turn_expr = (
                            "TRY_CAST(turn AS INTEGER)"
                            if "turn" in vpq_cols
                            else "1::INTEGER"
                        )
                        lang_expr = (
                            "COALESCE(CAST(language AS VARCHAR), 'english')"
                            if "language" in vpq_cols
                            else "'english'"
                        )
                        role_expr = (
                            "COALESCE(CAST(role AS VARCHAR), 'user')"
                            if "role" in vpq_cols
                            else "'user'"
                        )
                        cluster_expr = (
                            "COALESCE(CAST(clusters_28 AS VARCHAR), 'umap')"
                            if "clusters_28" in vpq_cols
                            else "'umap'"
                        )
                        snippet_expr = (
                            "left(regexp_replace(coalesce(CAST(content AS VARCHAR), ''), '[\\r\\n\\t]+', ' ', 'g'), 160)"
                            if "content" in vpq_cols
                            else "concat('umap=(', CAST(round(x_umap, 2) AS VARCHAR), ', ', CAST(round(y_umap, 2) AS VARCHAR), ')')"
                        )
                        con = duckdb.connect(":memory:")
                        try:
                            con.execute(
                                f"""
                                COPY (
                                    SELECT
                                        CAST(file_row_number AS UBIGINT) AS row_id,
                                        CAST(x_umap AS DOUBLE) AS x,
                                        CAST(y_umap AS DOUBLE) AS y,
                                        {nx_expr} AS x_ncvis,
                                        {ny_expr} AS y_ncvis,
                                        {conv_expr} AS conversation_id,
                                        {turn_expr} AS turn,
                                        CAST(model AS VARCHAR) AS model,
                                        CAST(num_of_tokens AS DOUBLE) AS num_of_tokens,
                                        {lang_expr} AS language,
                                        {role_expr} AS role,
                                        {cluster_expr} AS clusters_28,
                                        {cluster_expr} AS topic_cluster,
                                        concat(
                                            'model=', coalesce(CAST(model AS VARCHAR), 'unknown'),
                                            ' | turn=', coalesce(CAST({turn_expr} AS VARCHAR), '1'),
                                            ' | lang=', {lang_expr},
                                            ' | tokens=', coalesce(CAST(TRY_CAST(round(num_of_tokens) AS BIGINT) AS VARCHAR), '0'),
                                            ' | ', {snippet_expr}
                                        ) AS record_summary
                                    FROM read_parquet('{vpq_esc}', file_row_number=true)
                                ) TO '{tmp_esc}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 32768)
                                """
                            )
                        finally:
                            con.close()
                    else:
                        want_cols = [
                            "row_id",
                            "x_decoded",
                            "y_decoded",
                            "x_ncvis",
                            "y_ncvis",
                            "turn",
                            "model",
                            "num_of_tokens",
                            "language",
                            "role",
                            "clusters_28",
                        ]
                        avail: set[str] = set()
                        for (_z, _tx, _ty), tbl in reader.iter_tiles(
                            decode_coords=True, decode_categories=True
                        ):
                            if tbl.num_rows > 0:
                                present = [c for c in want_cols if c in tbl.schema.names]
                                sub = tbl.select(present)
                                if writer is None:
                                    avail = set(sub.schema.names)
                                    writer = pq.ParquetWriter(raw_tmp, sub.schema)
                                writer.write_table(sub)
                        if writer is not None:
                            writer.close()
                            writer = None

                        nx_sel = (
                            "CAST(x_ncvis AS DOUBLE) AS x_ncvis,"
                            if "x_ncvis" in avail
                            else ""
                        )
                        ny_sel = (
                            "CAST(y_ncvis AS DOUBLE) AS y_ncvis,"
                            if "y_ncvis" in avail
                            else ""
                        )
                        turn_expr = (
                            "TRY_CAST(turn AS INTEGER)"
                            if "turn" in avail
                            else "1::INTEGER"
                        )
                        lang_expr = (
                            "CAST(language AS VARCHAR)" if "language" in avail else "'english'"
                        )
                        role_expr = "CAST(role AS VARCHAR)" if "role" in avail else "'user'"
                        cluster_expr = (
                            "CAST(clusters_28 AS VARCHAR)"
                            if "clusters_28" in avail
                            else "'umap'"
                        )
                        raw_esc = str(raw_tmp).replace("'", "''")
                        tmp_esc = str(tmp_nodes).replace("'", "''")

                        con = duckdb.connect(":memory:")
                        try:
                            con.execute(
                                f"""
                                COPY (
                                    SELECT
                                        CAST(row_id AS UBIGINT) AS row_id,
                                        CAST(x_decoded AS DOUBLE) AS x,
                                        CAST(y_decoded AS DOUBLE) AS y,
                                        {nx_sel}
                                        {ny_sel}
                                        NULL::VARCHAR AS conversation_id,
                                        {turn_expr} AS turn,
                                        CAST(model AS VARCHAR) AS model,
                                        CAST(num_of_tokens AS DOUBLE) AS num_of_tokens,
                                        {lang_expr} AS language,
                                        {role_expr} AS role,
                                        {cluster_expr} AS clusters_28,
                                        {cluster_expr} AS topic_cluster,
                                        concat(
                                            'model=', CAST(model AS VARCHAR),
                                            ' | lang=', {lang_expr},
                                            ' | tokens=', coalesce(CAST(TRY_CAST(round(num_of_tokens) AS BIGINT) AS VARCHAR), '0'),
                                            ' | umap=(', CAST(round(x_decoded, 2) AS VARCHAR), ', ', CAST(round(y_decoded, 2) AS VARCHAR), ')'
                                        ) AS record_summary
                                    FROM read_parquet('{raw_esc}')
                                    ORDER BY row_id ASC
                                ) TO '{tmp_esc}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 32768)
                                """
                            )
                        finally:
                            con.close()

                    tmp_nodes.replace(nodes_pq)
                finally:
                    if writer is not None:
                        writer.close()
                    raw_tmp.unlink(missing_ok=True)
                    tmp_nodes.unlink(missing_ok=True)

        node_schema = set(pq.read_schema(nodes_pq).names)
        has_ncvis = has_ncvis_tiles and {"x_ncvis", "y_ncvis"}.issubset(node_schema)
        has_turn = has_turn_tiles and "turn" in node_schema
        has_conv_flag = False
        if "conversation_id" in node_schema:
            con_chk = duckdb.connect(":memory:")
            try:
                n_esc_chk = str(nodes_pq).replace("'", "''")
                c_rows = con_chk.execute(
                    f"SELECT count(conversation_id) FROM (SELECT conversation_id FROM read_parquet('{n_esc_chk}') LIMIT 256)"
                ).fetchall()
                has_conv_flag = bool(c_rows and int(c_rows[0][0] or 0) > 0)
            finally:
                con_chk.close()

        # Build out-of-core Parquet CSR (`lmsys_edges_<key>.parquet`) + optional manifold-tear diagnostic bridges
        need_edges = not edges_pq.is_file()
        need_tears = has_ncvis and not tears_pq.is_file()
        if need_edges or need_tears:
            raw_edges_tmp = cdir / f"lmsys_raw_edges_{edges_cache_key}_{uuid.uuid4().hex[:8]}.tmp.parquet"
            tmp_edges = cdir / f"lmsys_edges_{edges_cache_key}_{uuid.uuid4().hex[:8]}.tmp.parquet"
            tmp_tears = cdir / f"lmsys_tears_{nodes_cache_key}_{uuid.uuid4().hex[:8]}.tmp.parquet"
            n_esc = str(nodes_pq).replace("'", "''")
            re_esc = str(raw_edges_tmp).replace("'", "''")
            tt_esc = str(tmp_tears).replace("'", "''")
            try:
                con = duckdb.connect(":memory:")
                try:
                    con.execute("SET parquet_metadata_cache = true;")
                    con.execute(_MORTON_MACROS_SQL)
                    if need_tears:
                        b_rows = con.execute(
                            f"""
                            SELECT
                                min(x), max(x), min(y), max(y),
                                min(x_ncvis), max(x_ncvis), min(y_ncvis), max(y_ncvis)
                            FROM read_parquet('{n_esc}')
                            """
                        ).fetchall()
                        b_row = b_rows[0]
                        min_x, max_x, min_y, max_y = (
                            float(b_row[0]),
                            float(b_row[1]),
                            float(b_row[2]),
                            float(b_row[3]),
                        )
                        min_nx, max_nx, min_ny, max_ny = (
                            float(b_row[4]),
                            float(b_row[5]),
                            float(b_row[6]),
                            float(b_row[7]),
                        )
                        sx_s = max(1e-6, max_x - min_x)
                        sy_s = max(1e-6, max_y - min_y)
                        nx_s = max(1e-6, max_nx - min_nx)
                        ny_s = max(1e-6, max_ny - min_ny)

                        con.execute(
                            f"""
                            CREATE TEMP TABLE _dg_coords AS
                            SELECT
                                row_id,
                                (x - {min_x}) / {sx_s} AS ux,
                                (y - {min_y}) / {sy_s} AS uy,
                                (x_ncvis - {min_nx}) / {nx_s} AS nx,
                                (y_ncvis - {min_ny}) / {ny_s} AS ny,
                                _dg_morton2d(
                                    65535.0 * (x - {min_x}) / {sx_s},
                                    65535.0 * (y - {min_y}) / {sy_s}
                                ) AS um1,
                                _dg_morton2d(
                                    128.0 + 65279.0 * (x - {min_x}) / {sx_s},
                                    128.0 + 65279.0 * (y - {min_y}) / {sy_s}
                                ) AS um2,
                                _dg_morton2d(
                                    65535.0 * (x_ncvis - {min_nx}) / {nx_s},
                                    65535.0 * (y_ncvis - {min_ny}) / {ny_s}
                                ) AS nm1,
                                _dg_morton2d(
                                    128.0 + 65279.0 * (x_ncvis - {min_nx}) / {nx_s},
                                    128.0 + 65279.0 * (y_ncvis - {min_ny}) / {ny_s}
                                ) AS nm2
                            FROM read_parquet('{n_esc}');
                            """
                        )

                        con.execute(
                            """
                            CREATE TEMP TABLE _dg_tears_umap_local AS
                            WITH um1_w AS (
                                SELECT
                                    row_id AS u, ux, uy, nx, ny,
                                    LEAD(row_id, 1) OVER w1 AS v1, LEAD(ux, 1) OVER w1 AS ux1, LEAD(uy, 1) OVER w1 AS uy1,
                                    LEAD(nx, 1) OVER w1 AS nx1, LEAD(ny, 1) OVER w1 AS ny1,
                                    LEAD(row_id, 2) OVER w1 AS v2, LEAD(ux, 2) OVER w1 AS ux2, LEAD(uy, 2) OVER w1 AS uy2,
                                    LEAD(nx, 2) OVER w1 AS nx2, LEAD(ny, 2) OVER w1 AS ny2
                                FROM _dg_coords
                                WINDOW w1 AS (ORDER BY um1 ASC, row_id ASC)
                            ),
                            um2_w AS (
                                SELECT
                                    row_id AS u, ux, uy, nx, ny,
                                    LEAD(row_id, 1) OVER w2 AS v1, LEAD(ux, 1) OVER w2 AS ux1, LEAD(uy, 1) OVER w2 AS uy1,
                                    LEAD(nx, 1) OVER w2 AS nx1, LEAD(ny, 1) OVER w2 AS ny1
                                FROM _dg_coords
                                WINDOW w2 AS (ORDER BY um2 ASC, row_id ASC)
                            ),
                            raw_ut AS (
                                SELECT least(u, v1) AS a, greatest(u, v1) AS b, sqrt((nx - nx1)*(nx - nx1) + (ny - ny1)*(ny - ny1)) AS score
                                FROM um1_w
                                WHERE v1 IS NOT NULL AND u <> v1
                                  AND ((ux - ux1)*(ux - ux1) + (uy - uy1)*(uy - uy1)) <= 0.0004
                                  AND ((nx - nx1)*(nx - nx1) + (ny - ny1)*(ny - ny1)) >= 0.1024
                                UNION ALL
                                SELECT least(u, v2) AS a, greatest(u, v2) AS b, sqrt((nx - nx2)*(nx - nx2) + (ny - ny2)*(ny - ny2)) AS score
                                FROM um1_w
                                WHERE v2 IS NOT NULL AND u <> v2
                                  AND ((ux - ux2)*(ux - ux2) + (uy - uy2)*(uy - uy2)) <= 0.0004
                                  AND ((nx - nx2)*(nx - nx2) + (ny - ny2)*(ny - ny2)) >= 0.1024
                                UNION ALL
                                SELECT least(u, v1) AS a, greatest(u, v1) AS b, sqrt((nx - nx1)*(nx - nx1) + (ny - ny1)*(ny - ny1)) AS score
                                FROM um2_w
                                WHERE v1 IS NOT NULL AND u <> v1
                                  AND ((ux - ux1)*(ux - ux1) + (uy - uy1)*(uy - uy1)) <= 0.0004
                                  AND ((nx - nx1)*(nx - nx1) + (ny - ny1)*(ny - ny1)) >= 0.1024
                            )
                            SELECT a AS u, b AS v, max(score) AS score
                            FROM raw_ut
                            GROUP BY a, b;

                            CREATE TEMP TABLE _dg_tears_ncvis_local AS
                            WITH nm1_w AS (
                                SELECT
                                    row_id AS u, ux, uy, nx, ny,
                                    LEAD(row_id, 1) OVER w1 AS v1, LEAD(ux, 1) OVER w1 AS ux1, LEAD(uy, 1) OVER w1 AS uy1,
                                    LEAD(nx, 1) OVER w1 AS nx1, LEAD(ny, 1) OVER w1 AS ny1,
                                    LEAD(row_id, 2) OVER w1 AS v2, LEAD(ux, 2) OVER w1 AS ux2, LEAD(uy, 2) OVER w1 AS uy2,
                                    LEAD(nx, 2) OVER w1 AS nx2, LEAD(ny, 2) OVER w1 AS ny2
                                FROM _dg_coords
                                WINDOW w1 AS (ORDER BY nm1 ASC, row_id ASC)
                            ),
                            nm2_w AS (
                                SELECT
                                    row_id AS u, ux, uy, nx, ny,
                                    LEAD(row_id, 1) OVER w2 AS v1, LEAD(ux, 1) OVER w2 AS ux1, LEAD(uy, 1) OVER w2 AS uy1,
                                    LEAD(nx, 1) OVER w2 AS nx1, LEAD(ny, 1) OVER w2 AS ny1
                                FROM _dg_coords
                                WINDOW w2 AS (ORDER BY nm2 ASC, row_id ASC)
                            ),
                            raw_nt AS (
                                SELECT least(u, v1) AS a, greatest(u, v1) AS b, sqrt((ux - ux1)*(ux - ux1) + (uy - uy1)*(uy - uy1)) AS score
                                FROM nm1_w
                                WHERE v1 IS NOT NULL AND u <> v1
                                  AND ((nx - nx1)*(nx - nx1) + (ny - ny1)*(ny - ny1)) <= 0.0004
                                  AND ((ux - ux1)*(ux - ux1) + (uy - uy1)*(uy - uy1)) >= 0.1024
                                UNION ALL
                                SELECT least(u, v2) AS a, greatest(u, v2) AS b, sqrt((ux - ux2)*(ux - ux2) + (uy - uy2)*(uy - uy2)) AS score
                                FROM nm1_w
                                WHERE v2 IS NOT NULL AND u <> v2
                                  AND ((nx - nx2)*(nx - nx2) + (ny - ny2)*(ny - ny2)) <= 0.0004
                                  AND ((ux - ux2)*(ux - ux2) + (uy - uy2)*(uy - uy2)) >= 0.1024
                                UNION ALL
                                SELECT least(u, v1) AS a, greatest(u, v1) AS b, sqrt((ux - ux1)*(ux - ux1) + (uy - uy1)*(uy - uy1)) AS score
                                FROM nm2_w
                                WHERE v1 IS NOT NULL AND u <> v1
                                  AND ((nx - nx1)*(nx - nx1) + (ny - ny1)*(ny - ny1)) <= 0.0004
                                  AND ((ux - ux1)*(ux - ux1) + (uy - uy1)*(uy - uy1)) >= 0.1024
                            )
                            SELECT a AS u, b AS v, max(score) AS score
                            FROM raw_nt
                            GROUP BY a, b;
                            """
                        )

                        con.execute(
                            f"""
                            COPY (
                                WITH sym_tears AS (
                                    SELECT * FROM (
                                        SELECT u, v, score
                                        FROM _dg_tears_ncvis_local
                                        ORDER BY score DESC, u ASC
                                        LIMIT 1750
                                    )
                                    UNION ALL
                                    SELECT * FROM (
                                        SELECT u, v, score
                                        FROM _dg_tears_umap_local
                                        ORDER BY score DESC, u ASC
                                        LIMIT 1750
                                    )
                                )
                                SELECT
                                    t.u AS source_row_id,
                                    t.v AS target_row_id,
                                    s.x AS sx,
                                    s.y AS sy,
                                    d.x AS tx,
                                    d.y AS ty,
                                    least(0.95, t.score) AS weight,
                                    FALSE AS directed,
                                    s.x_ncvis AS src_x_ncvis,
                                    s.y_ncvis AS src_y_ncvis,
                                    d.x_ncvis AS dst_x_ncvis,
                                    d.y_ncvis AS dst_y_ncvis,
                                    s.clusters_28 AS src_clusters_28,
                                    d.clusters_28 AS dst_clusters_28,
                                    s.role AS src_role,
                                    d.role AS dst_role,
                                    s.model AS src_model,
                                    d.model AS dst_model,
                                    s.num_of_tokens AS src_num_of_tokens,
                                    d.num_of_tokens AS dst_num_of_tokens,
                                    s.turn AS src_turn,
                                    d.turn AS dst_turn
                                FROM sym_tears t
                                JOIN read_parquet('{n_esc}') s ON s.row_id = t.u
                                JOIN read_parquet('{n_esc}') d ON d.row_id = t.v
                            ) TO '{tt_esc}' (FORMAT PARQUET, COMPRESSION ZSTD)
                            """
                        )
                        tmp_tears.replace(tears_pq)

                    if need_edges:
                        if has_conv_flag:
                            # Genuine multi-turn dialogue links within each `conversation_id` (`color_hex` omitted so `colorMode='gradient'` inherits active endpoint palette!)
                            con.execute(
                                f"""
                                COPY (
                                    WITH conv_steps AS (
                                        SELECT
                                            row_id,
                                            conversation_id,
                                            row_number() OVER (PARTITION BY conversation_id ORDER BY row_id ASC) AS msg_idx
                                        FROM read_parquet('{n_esc}')
                                        WHERE conversation_id IS NOT NULL
                                    ),
                                    capped AS (
                                        SELECT row_id, conversation_id, msg_idx
                                        FROM conv_steps
                                        WHERE msg_idx <= 24
                                    )
                                    SELECT
                                        a.row_id AS source_row_id,
                                        b.row_id AS target_row_id,
                                        greatest(0.5, 1.0 - 0.03 * abs(CAST(b.msg_idx AS DOUBLE) - CAST(a.msg_idx AS DOUBLE))) AS weight,
                                        TRUE AS directed
                                    FROM capped a
                                    JOIN capped b
                                      ON a.conversation_id = b.conversation_id
                                     AND a.row_id <> b.row_id
                                ) TO '{re_esc}' (FORMAT PARQUET, COMPRESSION ZSTD)
                                """
                            )
                        else:
                            b_rows = con.execute(
                                f"SELECT min(x), max(x), min(y), max(y) FROM read_parquet('{n_esc}')"
                            ).fetchall()
                            b_row = b_rows[0]
                            min_x, max_x, min_y, max_y = (
                                float(b_row[0]),
                                float(b_row[1]),
                                float(b_row[2]),
                                float(b_row[3]),
                            )
                            sx_s = max(1e-6, max_x - min_x)
                            sy_s = max(1e-6, max_y - min_y)

                            con.execute(
                                f"""
                                COPY (
                                    WITH mc AS (
                                        SELECT
                                            row_id,
                                            _dg_morton2d(
                                                65535.0 * (x - {min_x}) / {sx_s},
                                                65535.0 * (y - {min_y}) / {sy_s}
                                            ) AS m1,
                                            _dg_morton2d(
                                                128.0 + 65279.0 * (x - {min_x}) / {sx_s},
                                                128.0 + 65279.0 * (y - {min_y}) / {sy_s}
                                            ) AS m2
                                        FROM read_parquet('{n_esc}')
                                    ),
                                    w AS (
                                        SELECT
                                            row_id AS u,
                                            LEAD(row_id, 1) OVER (ORDER BY m1 ASC, row_id ASC) AS a1,
                                            LEAD(row_id, 2) OVER (ORDER BY m1 ASC, row_id ASC) AS a2,
                                            LAG(row_id, 1) OVER (ORDER BY m1 ASC, row_id ASC) AS a3,
                                            LAG(row_id, 2) OVER (ORDER BY m1 ASC, row_id ASC) AS a4,
                                            LEAD(row_id, 1) OVER (ORDER BY m2 ASC, row_id ASC) AS b1,
                                            LAG(row_id, 1) OVER (ORDER BY m2 ASC, row_id ASC) AS b2
                                        FROM mc
                                    ),
                                    u_all AS (
                                        SELECT u AS source_row_id, a1 AS target_row_id, 0.94::DOUBLE AS weight, TRUE AS directed FROM w WHERE a1 IS NOT NULL
                                        UNION ALL
                                        SELECT u AS source_row_id, a3 AS target_row_id, 0.91::DOUBLE AS weight, TRUE AS directed FROM w WHERE a3 IS NOT NULL
                                        UNION ALL
                                        SELECT u AS source_row_id, b1 AS target_row_id, 0.88::DOUBLE AS weight, TRUE AS directed FROM w WHERE b1 IS NOT NULL
                                        UNION ALL
                                        SELECT u AS source_row_id, b2 AS target_row_id, 0.85::DOUBLE AS weight, TRUE AS directed FROM w WHERE b2 IS NOT NULL
                                        UNION ALL
                                        SELECT u AS source_row_id, a2 AS target_row_id, 0.80::DOUBLE AS weight, TRUE AS directed FROM w WHERE a2 IS NOT NULL
                                        UNION ALL
                                        SELECT u AS source_row_id, a4 AS target_row_id, 0.77::DOUBLE AS weight, TRUE AS directed FROM w WHERE a4 IS NOT NULL
                                    )
                                    SELECT
                                        source_row_id,
                                        target_row_id,
                                        max(weight) AS weight,
                                        bool_or(directed) AS directed
                                    FROM u_all
                                    WHERE target_row_id IS NOT NULL AND source_row_id <> target_row_id
                                    GROUP BY source_row_id, target_row_id
                                ) TO '{re_esc}' (FORMAT PARQUET, COMPRESSION ZSTD)
                                """
                            )
                finally:
                    con.close()

                if need_edges:
                    inline_cols = [
                        c
                        for c in (
                            "x_ncvis",
                            "y_ncvis",
                            "clusters_28",
                            "model",
                            "num_of_tokens",
                            "turn",
                            "language",
                            "role",
                            "topic_cluster",
                        )
                        if c in node_schema
                    ]
                    dg.build_canonical_edges_parquet(
                        raw_edges_tmp,
                        tmp_edges,
                        nodes=nodes_pq,
                        x_column="x",
                        y_column="y",
                        row_id_column="row_id",
                        directed_col="directed",
                        color_col=None,
                        inline_node_cols=inline_cols,
                        row_group_size=8_192,
                    )
                    tmp_edges.replace(edges_pq)
            finally:
                raw_edges_tmp.unlink(missing_ok=True)
                tmp_edges.unlink(missing_ok=True)
                tmp_tears.unlink(missing_ok=True)

        n_nodes = pq.read_metadata(nodes_pq).num_rows
        ncvis_span = archive_span
        if has_ncvis:
            con = duckdb.connect(":memory:")
            try:
                n_esc = str(nodes_pq).replace("'", "''")
                nbs = con.execute(
                    f"SELECT max(x_ncvis) - min(x_ncvis), max(y_ncvis) - min(y_ncvis) FROM read_parquet('{n_esc}')"
                ).fetchall()
                nb = nbs[0] if nbs else None
                if nb is not None and nb[0] is not None and nb[1] is not None:
                    ncvis_span = max(1e-6, float(nb[0]), float(nb[1]))
            finally:
                con.close()

        cluster_labels: list[dict[str, object]] = []
        if has_clusters_28:
            import json as _json

            labels_cache_json = cdir / f"lmsys_labels_{nodes_cache_key}_v2.json"
            if labels_cache_json.is_file():
                try:
                    cluster_labels = _json.loads(labels_cache_json.read_text(encoding="utf-8"))
                except Exception:
                    cluster_labels = []

            if not cluster_labels:
                con_lbl = duckdb.connect(":memory:")
                try:
                    n_esc = str(nodes_pq).replace("'", "''")
                    c_col = "clusters_28" if "clusters_28" in node_schema else "topic_cluster"
                    nx_med = (
                        ", median(x_ncvis) AS mnx, median(y_ncvis) AS mny"
                        if has_ncvis
                        else ""
                    )
                    rows_lbl = con_lbl.execute(
                        f"""
                        SELECT
                            CAST({c_col} AS VARCHAR) AS cname,
                            count(*) AS cnt,
                            median(x) AS mx,
                            median(y) AS my{nx_med}
                        FROM read_parquet('{n_esc}')
                        WHERE {c_col} IS NOT NULL AND CAST({c_col} AS VARCHAR) <> 'umap'
                        GROUP BY 1
                        ORDER BY cnt DESC
                        """
                    ).fetchall()

                    # When raw cluster values are integer IDs ("0".."27"), derive empirical
                    # top-2 distinguishing terms (`c-TF-IDF`) directly from real dataset rows.
                    all_numeric_ids = bool(rows_lbl) and all(
                        str(r[0]).strip().lstrip("-").isdigit() for r in rows_lbl if str(r[0]).strip()
                    )
                    empirical_terms: dict[str, str] = {}
                    if all_numeric_ids and "record_summary" in node_schema:
                        _stopwords_sql = (
                            "('the','and','for','that','this','with','you','are','from','your','have',"
                            "'can','will','not','what','how','but','all','about','would','there','their',"
                            "'which','when','make','like','just','into','more','some','than','them','then',"
                            "'only','also','other','could','one','two','use','using','used','here','please',"
                            "'write','give','provide','help','sure','know','need','want','does','should',"
                            "'each','most','very','well','such','based','following','example','examples',"
                            "'between','where','who','why','were','been','has','had','was','they','its',"
                            "'may','any','new','first','time','way','good','many','much','out','see','get',"
                            "'take','even','over','after','before','same','different','without','through',"
                            "'being','those','these','while','both','must','let','say','said','tell','told',"
                            "'ask','asked','answer','question','questions','response','information','text',"
                            "'list','create','explain','describe','include','including','below','above',"
                            "'given','name','number','data','world','hello','thank','thanks','sorry',"
                            "'apologize','cannot','able','however','therefore','important','note','umap')"
                        )
                        n_clusters_tot = max(2.0, float(len(rows_lbl)))
                        max_df_cap = max(2, int(round(0.68 * n_clusters_tot)))
                        sample_stride = 16 if n_nodes >= 250_000 else 1
                        term_rows = con_lbl.execute(
                            f"""
                            WITH sampled AS (
                                SELECT
                                    CAST({c_col} AS VARCHAR) AS cid,
                                    lower(split_part(record_summary, ' | ', 5)) AS body
                                FROM read_parquet('{n_esc}')
                                WHERE row_id % {sample_stride} = 0
                                  AND {c_col} IS NOT NULL
                                  AND CAST({c_col} AS VARCHAR) <> 'umap'
                            ),
                            toks AS (
                                SELECT cid, unnest(regexp_extract_all(body, '[a-z]{{4,15}}')) AS tok
                                FROM sampled
                                WHERE body <> '' AND NOT starts_with(body, 'umap=(')
                            ),
                            filtered AS (
                                SELECT cid, tok, count(*) AS tf
                                FROM toks
                                WHERE tok NOT IN {_stopwords_sql}
                                  AND tok NOT LIKE 'name%'
                                GROUP BY cid, tok
                                HAVING count(*) >= 6
                            ),
                            totals AS (
                                SELECT cid, sum(tf) AS cid_total FROM filtered GROUP BY cid
                            ),
                            df AS (
                                SELECT tok, count(DISTINCT cid) AS n_c, sum(tf) AS global_tf
                                FROM filtered GROUP BY tok
                            ),
                            scored AS (
                                SELECT
                                    f.cid,
                                    f.tok,
                                    row_number() OVER (
                                        PARTITION BY f.cid
                                        ORDER BY
                                            (CAST(f.tf AS DOUBLE) / greatest(1.0, t.cid_total))
                                            * ln(1.0 + {n_clusters_tot} / greatest(1.0, CAST(d.n_c AS DOUBLE)))
                                            * ln(1.0 + CAST(f.tf AS DOUBLE) / (1.0 + 0.08 * d.global_tf)) DESC,
                                            f.tf DESC,
                                            f.tok ASC
                                    ) AS rk
                                FROM filtered f
                                JOIN totals t USING (cid)
                                JOIN df d USING (tok)
                                WHERE d.n_c <= {max_df_cap}
                            )
                            SELECT cid, string_agg(tok, ' / ' ORDER BY rk) AS terms
                            FROM scored
                            WHERE rk <= 2
                            GROUP BY cid
                            """
                        ).fetchall()
                        for tr in term_rows:
                            if tr[0] is not None and tr[1]:
                                empirical_terms[str(tr[0]).strip()] = str(tr[1]).strip()

                    for r_lbl in rows_lbl:
                        raw_c = str(r_lbl[0]).strip()
                        if not raw_c:
                            continue
                        cnt_c = int(r_lbl[1] or 0)
                        mx_c = float(r_lbl[2])
                        my_c = float(r_lbl[3])
                        if all_numeric_ids:
                            emp = empirical_terms.get(raw_c)
                            pretty_c = f"#{raw_c} · {emp}" if emp else f"Cluster #{raw_c}"
                        else:
                            pretty_c = raw_c.replace("_", " ").strip()
                        attrs_c: dict[str, object] = {"clusters_28": raw_c}
                        if (
                            has_ncvis
                            and len(r_lbl) >= 6
                            and r_lbl[4] is not None
                            and r_lbl[5] is not None
                        ):
                            attrs_c["x_ncvis"] = round(float(r_lbl[4]), 4)
                            attrs_c["y_ncvis"] = round(float(r_lbl[5]), 4)
                        cluster_labels.append(
                            {
                                "id": f"topic_{raw_c}",
                                "text": pretty_c,
                                "x": round(mx_c, 4),
                                "y": round(my_c, 4),
                                "priority": float(cnt_c),
                                "kind": "cluster",
                                "zoomRange": [0.35, 6.5],
                                "attributes": attrs_c,
                            }
                        )
                    try:
                        labels_cache_json.write_text(
                            _json.dumps(cluster_labels, ensure_ascii=False), encoding="utf-8"
                        )
                    except Exception:
                        pass
                finally:
                    con_lbl.close()

        return (
            nodes_pq,
            edges_pq,
            tears_pq if (has_ncvis and tears_pq.is_file()) else None,
            n_nodes,
            archive_span,
            ncvis_span,
            has_ncvis,
            has_turn,
            has_clusters_28,
            has_conv_flag,
            cluster_labels,
        )

    lmsys_archive = _discover_lmsys_archive()
    (
        lmsys_nodes_pq,
        lmsys_edges_pq,
        lmsys_tears_pq,
        indexed_nodes,
        archive_span,
        ncvis_span,
        has_ncvis,
        has_turn,
        has_clusters_28,
        has_conv,
        lmsys_cluster_labels,
    ) = _load_or_build_lmsys_graph_assets(lmsys_archive)
    transport_pref = os.environ.get("PYDEEPGRAPH_TRANSPORT", "auto")
    power_pref = os.environ.get("PYDEEPGRAPH_POWER_PREFERENCE", "high-performance")
    return (
        archive_span,
        has_clusters_28,
        has_conv,
        has_ncvis,
        has_turn,
        indexed_nodes,
        lmsys_archive,
        lmsys_cluster_labels,
        lmsys_edges_pq,
        lmsys_nodes_pq,
        lmsys_tears_pq,
        ncvis_span,
        power_pref,
        transport_pref,
    )


@app.cell
def _(
    archive_span,
    dg,
    has_clusters_28,
    has_ncvis,
    has_turn,
    lmsys_archive,
    lmsys_cluster_labels,
    lmsys_edges_pq,
    lmsys_nodes_pq,
    lmsys_tears_pq,
    mo,
    ncvis_span,
    power_pref,
    transport_pref,
):
    _color_specs = (
        {
            "clusters": {"field": "clusters_28", "scale": "turbo"},
            "model": {"field": "model", "scale": "viridis"},
            "role": {"field": "role", "scale": "viridis"},
            "tokens": {"field": "num_of_tokens", "scale": "magma"},
        }
        if has_clusters_28
        else {
            "model": {"field": "model", "scale": "viridis"},
            "tokens": {"field": "num_of_tokens", "scale": "magma"},
        }
    )
    _default_color_key = "clusters" if has_clusters_28 else "model"
    _active_state = {
        "mode": "umap",
        "color": _default_color_key,
        "bg": "#111111",
        "shape": "soft",
        "focus": "isolate",
    }

    _plot_widget = dg.plot(
        lmsys_archive,
        x="x",
        y="y",
        keep_columns=[
            "clusters_28",
            "model",
            "role",
            "num_of_tokens",
            "turn",
            "x_ncvis",
            "y_ncvis",
        ],
        color=_color_specs[_default_color_key],
        size={"field": "num_of_tokens"},
        sidecar=lmsys_nodes_pq,
        edges=lmsys_edges_pq,
        static_edges=None,
        edge_style={
            "layer": "auto",
            "colorMode": "gradient",
            "width": [1.0, 2.4],
            "curvature": 0.22,
            "opacity": 0.85,
            "animatePulse": True,
        },
        hover_edge_style={
            "layer": "auto",
            "colorMode": "gradient",
            "width": [1.0, 2.4],
            "curvature": 0.22,
            "opacity": 0.85,
            "directed": True,
            "animatePulse": True,
        },
        pinned_edge_style={
            "layer": "auto",
            "colorMode": "gradient",
            "width": [1.6, 3.2],
            "curvature": 0.22,
            "opacity": 0.94,
            "animatePulse": True,
        },
        labels=lmsys_cluster_labels if has_clusters_28 else None,
        label_style={
            "maxVisible": 24,
            "collisionPaddingPx": 7,
            "fontSizePx": 11.5,
            "autoFocusLabels": False,
        }
        if has_clusters_28
        else None,
        ego_focus_mode="isolate",
        focus_unselected_opacity=0.12,
        resolve_edges_on_hover=True,
        max_ego_neighbors=24,
        transport=transport_pref,
        power_preference=power_pref,
        height=580,
    )
    # Keep non-matching background visible as a subtle 7% ghost map during search / brush / lasso
    _plot_widget.set_filter(unselected_opacity=0.07)
    scatter = mo.ui.anywidget(_plot_widget)

    def _apply_active_encoding(reset_camera: bool) -> None:
        mode = _active_state["mode"]
        col_cfg = _color_specs[_active_state["color"]]
        base_enc = {
            "color": col_cfg,
            "size": {"field": "num_of_tokens"},
            "pointShape": _active_state["shape"],
            "backgroundColor": _active_state["bg"],
        }
        if mode == "ncvis":
            scatter.widget.set_encoding(
                {
                    **base_enc,
                    "x": {"field": "x_ncvis", "transform": "linear"},
                    "y": {"field": "y_ncvis", "transform": "linear"},
                }
            )
        elif mode == "tokens":
            scatter.widget.set_encoding(
                {
                    **base_enc,
                    "x": {"field": "num_of_tokens", "transform": "linear"},
                    "y": {"field": "turn", "transform": "linear"} if has_turn else None,
                }
            )
        else:
            scatter.widget.set_encoding(
                {
                    **base_enc,
                    "x": None,
                    "y": None,
                }
            )
        if reset_camera:
            scatter.widget.fit_view()

    def _on_layout_change(mode: str) -> None:
        _active_state["mode"] = mode
        scatter.widget.clear_selection()
        _apply_active_encoding(reset_camera=True)

    def _on_color_change(ckey: str) -> None:
        _active_state["color"] = ckey
        _apply_active_encoding(reset_camera=False)

    def _on_tears_toggle(enabled: bool) -> None:
        if lmsys_tears_pq is None:
            return
        scatter.widget.set_edges(
            lmsys_tears_pq if enabled else [],
            style={
                "layer": "auto",
                "colorMode": "gradient",
                "width": [0.75, 1.7],
                "curvature": 0.22,
                "opacity": 0.30,
                "directed": False,
                "animatePulse": False,
            }
            if enabled
            else None,
        )

    def _on_theme_change(bg_val: str) -> None:
        _active_state["bg"] = bg_val
        _apply_active_encoding(reset_camera=False)

    def _on_shape_change(sh_val: str) -> None:
        _active_state["shape"] = sh_val
        _apply_active_encoding(reset_camera=False)

    def _on_focus_change(focus_val: str) -> None:
        _active_state["focus"] = focus_val
        scatter.widget.set_ego_focus_mode(focus_val, unselected_opacity=0.12)

    layout_options = (
        {
            "UMAP Manifold (Spatial Pyramid)": "umap",
            "NCVis Manifold (2s GPU Morph)": "ncvis",
            "Tokens × Turn Chart" if has_turn else "Tokens × Spatial Y Chart": "tokens",
        }
        if has_ncvis
        else {
            "UMAP Spatial Pyramid": "umap",
            "Tokens × Spatial Y Chart": "tokens",
        }
    )
    layout_radio = mo.ui.radio(
        options=layout_options,
        value=next(iter(layout_options.keys())),
        label="Layout:",
        inline=True,
        on_change=_on_layout_change,
    )

    color_options = (
        {
            "28 Topic Clusters": "clusters",
            "Model (25 LLMs)": "model",
            "Role (User / Assistant)": "role",
            "Token Length": "tokens",
        }
        if has_clusters_28
        else {
            "Model": "model",
            "Token Length": "tokens",
        }
    )
    color_radio = mo.ui.radio(
        options=color_options,
        value=next(iter(color_options.keys())),
        label="Color By:",
        inline=True,
        on_change=_on_color_change,
    )

    tears_checkbox = (
        mo.ui.checkbox(
            value=False,
            label="Overlay UMAP↔NCVis Projection Tears (Diagnostic)",
            on_change=_on_tears_toggle,
        )
        if lmsys_tears_pq is not None
        else None
    )

    theme_radio = mo.ui.radio(
        options={
            "Midnight (#111111)": "#111111",
            "Slate Dark (#121621)": "#121621",
            "Paper Light (#f8f9fb)": "#f8f9fb",
        },
        value="Midnight (#111111)",
        label="Theme:",
        inline=True,
        on_change=_on_theme_change,
    )
    shape_radio = mo.ui.radio(
        options={
            "Soft Density": "soft",
            "Crisp Discs": "disc",
        },
        value="Soft Density",
        label="Glyphs:",
        inline=True,
        on_change=_on_shape_change,
    )
    focus_radio = mo.ui.radio(
        options={
            "1-Hop Isolate": "isolate",
            "1-Hop Arcs": "arcs",
        },
        value="1-Hop Isolate",
        label="Click Focus:",
        inline=True,
        on_change=_on_focus_change,
    )

    def _on_zoom_ego(_: object) -> None:
        clicked = scatter.widget.clicked_row
        if not clicked:
            return
        mode = _active_state["mode"]
        cx = float(clicked.get("dataX", 0.0))
        cy = float(clicked.get("dataY", 0.0))
        nbrs = scatter.widget.query_clicked_neighbors()
        max_delta = 0.0
        span = archive_span
        if mode == "ncvis" and nbrs is not None and {"x_ncvis", "y_ncvis"}.issubset(
            set(nbrs.column_names)
        ):
            span = ncvis_span
            for tx, ty in zip(
                nbrs["x_ncvis"].to_pylist(),
                nbrs["y_ncvis"].to_pylist(),
                strict=False,
            ):
                if tx is not None and ty is not None:
                    max_delta = max(max_delta, abs(float(tx) - cx), abs(float(ty) - cy))
        elif mode == "umap":
            cx = float(clicked.get("spatialX", cx))
            cy = float(clicked.get("spatialY", cy))
            if nbrs is not None and nbrs.num_rows > 0:
                for tx, ty in zip(
                    nbrs["target_x"].to_pylist(),
                    nbrs["target_y"].to_pylist(),
                    strict=False,
                ):
                    max_delta = max(max_delta, abs(float(tx) - cx), abs(float(ty) - cy))
        if max_delta > 1e-6:
            target_zoom = min(2000.0, max(8.0, 0.32 * span / max_delta))
        else:
            target_zoom = 16.0 if mode == "tokens" else 24.0
        scatter.widget.set_viewport(x=cx, y=cy, zoom=target_zoom)

    def _on_reset_view(_: object) -> None:
        scatter.widget.clear_selection()
        scatter.widget.fit_view()

    _search_placeholder = (
        "e.g. vicuna, claude, gpt-4, llama-2, koala, python, sql..."
        if has_ncvis
        else "e.g. gpt-4, claude, llama-3, mixtral..."
    )
    sql_search = mo.ui.text(
        value="",
        placeholder=_search_placeholder,
        label="Search Prompts & Models (`record_summary ILIKE`):",
        full_width=True,
    )
    zoom_ego_btn = mo.ui.button(
        label="Zoom to Conversation / Neighbors",
        kind="neutral",
        on_click=_on_zoom_ego,
    )
    reset_view_btn = mo.ui.button(
        label="Reset Full View",
        kind="neutral",
        on_click=_on_reset_view,
    )
    return (
        color_radio,
        focus_radio,
        layout_radio,
        reset_view_btn,
        scatter,
        shape_radio,
        sql_search,
        tears_checkbox,
        theme_radio,
        zoom_ego_btn,
    )


@app.cell
def _(has_ncvis, mo, scatter, sql_search):
    _q = sql_search.value.strip()
    if _q:
        _sc = scatter.widget._sidecar_store
        _has_any = (
            _sc is not None
            and _sc.query_where(
                "record_summary ILIKE ?",
                params=[f"%{_q}%"],
                columns=["row_id"],
                limit=1,
            ).num_rows
            > 0
        )
        if _has_any:
            _matched = scatter.widget.filter_by_sql(
                "record_summary ILIKE ?",
                [f"%{_q}%"],
            )
            sql_filter_badge = mo.md(
                f"**Active DuckDB `row_id` Bitmask Filter:** `{_matched:,}` matching prompts for `{_q}` *(background dimmed to 7%)*"
            )
        else:
            scatter.widget.filter_by_sql(None)
            _hint = (
                "`vicuna`, `claude`, `gpt-4`, `llama-2`, `koala`, `python`, `sql`"
                if has_ncvis
                else "`gpt-4`, `claude-3`, `llama-3`, `mixtral`"
            )
            sql_filter_badge = mo.callout(
                mo.md(
                    f"**0 prompts matched `{_q}`** in this dataset — keeping full map visible. *(Try: {_hint})*"
                ),
                kind="warn",
            )
    else:
        scatter.widget.filter_by_sql(None)
        sql_filter_badge = mo.md(
            "*Search any model or topic keyword above to highlight matching prompts across all pyramid levels while keeping a dimmed background map.*"
        )
    return (sql_filter_badge,)


@app.cell
def _(
    color_radio,
    focus_radio,
    has_conv,
    has_ncvis,
    indexed_nodes,
    layout_radio,
    lmsys_archive,
    mo,
    reset_view_btn,
    scatter,
    shape_radio,
    sql_filter_badge,
    sql_search,
    tears_checkbox,
    theme_radio,
    zoom_ego_btn,
):
    _state = scatter.value
    _sel_sql = _state.get("selection_sql") or ""
    _clicked = _state.get("clicked_row")

    if _clicked:
        _rid_raw = _clicked.get("rowId")
        _sc_panel = scatter.widget._sidecar_store
        _thread_rows: list[dict[str, object]] = []
        _hub_info: dict[str, object] = {}
        if has_conv and _sc_panel is not None and _rid_raw is not None:
            try:
                _rid_int = int(_rid_raw)
                _hub_info = _sc_panel.lookup_row(_rid_int)
                _cid = _hub_info.get("conversation_id")
                if _cid:
                    _lo = max(0, _rid_int - 60)
                    _hi = _rid_int + 60
                    _conv_tbl = _sc_panel.query_where(
                        "row_id BETWEEN CAST(? AS UBIGINT) AND CAST(? AS UBIGINT) AND conversation_id = ?",
                        params=[str(_lo), str(_hi), str(_cid)],
                        columns=[
                            "row_id",
                            "role",
                            "model",
                            "language",
                            "num_of_tokens",
                            "topic_cluster",
                            "x",
                            "y",
                            "record_summary",
                        ],
                        limit=48,
                    )
                    _raw_conv = sorted(_conv_tbl.to_pylist(), key=lambda r: int(r["row_id"]))
                    for _idx, _r in enumerate(_raw_conv):
                        _r_id = int(_r["row_id"])
                        _parts = str(_r.get("record_summary") or "").split(" | ", 4)
                        _msg_txt = _parts[4] if len(_parts) >= 5 else str(_r.get("record_summary") or "")
                        _thread_rows.append(
                            {
                                "step": f"▶ #{_idx + 1}" if _r_id == _rid_int else f"#{_idx + 1}",
                                "role": _r.get("role", ""),
                                "tokens": int(round(float(_r.get("num_of_tokens") or 0))),
                                "message": _msg_txt,
                                "row_id": _r_id,
                                "umap": f"({float(_r.get('x') or 0.0):.2f}, {float(_r.get('y') or 0.0):.2f})",
                            }
                        )
            except Exception:
                _thread_rows = []

        if _thread_rows:
            _mod_lbl = _hub_info.get("model", _clicked.get("attributes", {}).get("model", "n/a"))
            _cls_lbl = _hub_info.get("topic_cluster", "n/a")
            ego_panel = mo.vstack(
                [
                    mo.md(
                        f"### Conversation Thread for `row_id={_rid_raw}` (`{len(_thread_rows)}` messages)\n"
                        f"**Model:** `{_mod_lbl}` · **Topic Cluster:** `{_cls_lbl}` · "
                        f"**Coordinates:** `({float(_clicked.get('dataX', 0.0)):.2f}, {float(_clicked.get('dataY', 0.0)):.2f})`"
                    ),
                    mo.ui.table(_thread_rows, pagination=True, page_size=10),
                ]
            )
        else:
            _nbr_arrow = scatter.widget.query_clicked_neighbors()
            _nbr_rows = _nbr_arrow.to_pylist() if _nbr_arrow is not None else []
            ego_panel = mo.vstack(
                [
                    mo.md(
                        f"### Ground-Truth 1-Hop Ego Neighbors for `row_id={_rid_raw}`\n"
                        f"**Hub Coordinates:** `({float(_clicked.get('dataX', 0.0)):.3f}, {float(_clicked.get('dataY', 0.0)):.3f})` · "
                        f"**Summary:** `{_clicked.get('attributes', {}).get('record_summary', 'n/a')}`"
                    ),
                    mo.ui.table(_nbr_rows, pagination=True, page_size=10),
                ]
            )
    else:
        ego_panel = mo.md(
            "### Conversation & Prompt Inspector\n"
            "*Click any dot on the map to read its full chronological `User ↔ Assistant` conversation thread and trace where each reply lands in semantic space (or hover to preview conversation arcs).*"
            if has_conv
            else "### Prompt & Neighbor Inspector\n"
            "*Hover any dot to preview its 1-hop arcs; click any dot to inspect its metadata and neighbors.*"
        )

    if _sel_sql:
        _sel_cols = ["row_id", "model", "num_of_tokens", "language", "x", "y", "record_summary"]
        _sel_arrow = scatter.widget.query_selected(
            columns=_sel_cols,
            limit=250,
        )
        selection_panel = mo.vstack(
            [
                mo.md(
                    f"### Committed Brush / Lasso / Click Selection (`{_sel_arrow.num_rows}` preview rows)\n"
                    f"**Server-Validated DuckDB SQL:** `{_sel_sql}`"
                ),
                mo.ui.table(_sel_arrow.to_pylist(), pagination=True, page_size=8),
            ]
        )
    else:
        selection_panel = mo.md(
            "### Spatial Brush & Lasso Selection\n"
            "*Switch the canvas toolbar to **Brush** or **Lasso** and drag over any topic island — points cross-filter at 180 FPS on WebGPU with 7% context dimming, and DuckDB fetches the matching rows on release.*"
        )

    _subtitle = (
        f"Explore **`{indexed_nodes:,}`** user–assistant messages across 28 semantic topic islands at 180 FPS — with instant DuckDB search, 2-second `UMAP ↔ NCVis` GPU morphing, and click-to-read conversation threads."
        if has_ncvis
        else f"Explore **`{indexed_nodes:,}`** LMSYS prompts at 180 FPS with DuckDB search, brush/lasso cross-filtering, and 1-hop inspection."
    )
    header = mo.md(
        f"## Deepgraph — LMSYS Prompt & Conversation Explorer (`{lmsys_archive.name}`)\n"
        f"{_subtitle}"
    )
    top_selectors = mo.vstack(
        [
            mo.hstack([layout_radio, tears_checkbox], justify="space-between", align="center")
            if tears_checkbox is not None
            else layout_radio,
            color_radio,
            mo.hstack(
                [theme_radio, shape_radio, focus_radio],
                justify="start",
                gap=1.5,
                wrap=True,
            ),
        ]
    )
    controls_row = mo.hstack(
        [sql_search, zoom_ego_btn, reset_view_btn],
        widths=[3, 1.25, 0.85],
        align="end",
    )
    main_layout = mo.vstack(
        [
            header,
            top_selectors,
            controls_row,
            sql_filter_badge,
            mo.hstack([scatter, ego_panel], widths=[1.3, 1.05], align="start"),
            selection_panel,
        ]
    )
    main_layout
    return ego_panel, header, main_layout, selection_panel, top_selectors


if __name__ == "__main__":
    app.run()
