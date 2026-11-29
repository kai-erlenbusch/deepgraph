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
    ) -> tuple[Path, Path, Path | None, int, float, float, bool, bool]:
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
            validated_pq = _discover_validated_lmsys_parquet(total_rows, sample_tile)

            pq_sig = "tiles_only"
            if validated_pq is not None:
                pst = validated_pq.stat()
                pq_sig = f"{validated_pq.name}:{pst.st_size}:{pst.st_mtime_ns}"

            _lmsys_graph_cache_tag = "horizon1_csr_v3"
            cache_key = hashlib.sha256(
                f"{archive_path.name}:{st.st_size}:{st.st_mtime_ns}:{pq_sig}:{_lmsys_graph_cache_tag}".encode()
            ).hexdigest()[:20]
            cdir = get_cache_dir()
            nodes_pq = cdir / f"lmsys_nodes_{cache_key}.parquet"
            edges_pq = cdir / f"lmsys_edges_{cache_key}.parquet"
            tears_pq = cdir / f"lmsys_tears_{cache_key}.parquet"

            if not nodes_pq.is_file():
                tmp_nodes = cdir / f"lmsys_nodes_{cache_key}_{uuid.uuid4().hex[:8]}.tmp.parquet"
                raw_tmp = cdir / f"lmsys_raw_{cache_key}_{uuid.uuid4().hex[:8]}.tmp.parquet"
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

        # Build out-of-core Parquet CSR (`lmsys_edges_<key>.parquet`) + static manifold-tear bridges
        if not edges_pq.is_file() or (has_ncvis and not tears_pq.is_file()):
            raw_edges_tmp = cdir / f"lmsys_raw_edges_{cache_key}_{uuid.uuid4().hex[:8]}.tmp.parquet"
            tmp_edges = cdir / f"lmsys_edges_{cache_key}_{uuid.uuid4().hex[:8]}.tmp.parquet"
            tmp_tears = cdir / f"lmsys_tears_{cache_key}_{uuid.uuid4().hex[:8]}.tmp.parquet"
            n_esc = str(nodes_pq).replace("'", "''")
            re_esc = str(raw_edges_tmp).replace("'", "''")
            tt_esc = str(tmp_tears).replace("'", "''")
            try:
                con = duckdb.connect(":memory:")
                try:
                    con.execute("SET parquet_metadata_cache = true;")
                    con.execute(_MORTON_MACROS_SQL)
                    if has_ncvis:
                        b_rows = con.execute(
                            f"""
                            SELECT
                                min(x), max(x), min(y), max(y),
                                min(x_ncvis), max(x_ncvis), min(y_ncvis), max(y_ncvis),
                                count(conversation_id)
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
                        has_conv = int(b_row[8] or 0) > 0
                        sx_s = max(1e-6, max_x - min_x)
                        sy_s = max(1e-6, max_y - min_y)
                        nx_s = max(1e-6, max_nx - min_nx)
                        ny_s = max(1e-6, max_ny - min_ny)

                        con.execute(
                            f"""
                            CREATE TEMP TABLE _dg_coords AS
                            SELECT
                                row_id,
                                conversation_id,
                                turn,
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

                        # Symmetric 50/50 split (1,750 NCVis-local / UMAP-distant + 1,750 UMAP-local / NCVis-distant)
                        # so long cross-cluster bridges are immediately visible on default UMAP 1x view AND morph
                        # symmetrically during the 2-second NCVis transition!
                        con.execute(
                            f"""
                            COPY (
                                WITH sym_tears AS (
                                    SELECT * FROM (
                                        SELECT u, v, score, {int(0xF472B6)}::UINTEGER AS color_hex
                                        FROM _dg_tears_ncvis_local
                                        ORDER BY score DESC, u ASC
                                        LIMIT 1750
                                    )
                                    UNION ALL
                                    SELECT * FROM (
                                        SELECT u, v, score, {int(0xC084FC)}::UINTEGER AS color_hex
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
                                    t.color_hex AS color_hex,
                                    s.x_ncvis AS src_x_ncvis,
                                    s.y_ncvis AS src_y_ncvis,
                                    d.x_ncvis AS dst_x_ncvis,
                                    d.y_ncvis AS dst_y_ncvis,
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

                        conv_union = (
                            f"""
                            SELECT
                                row_id AS source_row_id,
                                LEAD(row_id) OVER (PARTITION BY conversation_id ORDER BY turn ASC, row_id ASC) AS target_row_id,
                                1.0::DOUBLE AS weight,
                                TRUE AS directed,
                                {int(0x38BDF8)}::UINTEGER AS color_hex
                            FROM _dg_coords
                            WHERE conversation_id IS NOT NULL
                            UNION ALL
                            SELECT
                                row_id AS source_row_id,
                                LAG(row_id) OVER (PARTITION BY conversation_id ORDER BY turn ASC, row_id ASC) AS target_row_id,
                                0.95::DOUBLE AS weight,
                                TRUE AS directed,
                                {int(0xFBBF24)}::UINTEGER AS color_hex
                            FROM _dg_coords
                            WHERE conversation_id IS NOT NULL
                            UNION ALL
                            """
                            if has_conv
                            else ""
                        )

                        con.execute(
                            f"""
                            COPY (
                                WITH local_m AS (
                                    SELECT
                                        row_id AS u,
                                        LEAD(row_id, 1) OVER (ORDER BY um1 ASC, row_id ASC) AS v1,
                                        LAG(row_id, 1) OVER (ORDER BY um1 ASC, row_id ASC) AS p1
                                    FROM _dg_coords
                                ),
                                all_e AS (
                                    {conv_union}
                                    SELECT u AS source_row_id, v AS target_row_id, least(0.93, score) AS weight, FALSE AS directed, {int(0xF472B6)}::UINTEGER AS color_hex FROM _dg_tears_ncvis_local
                                    UNION ALL
                                    SELECT v AS source_row_id, u AS target_row_id, least(0.93, score) AS weight, FALSE AS directed, {int(0xF472B6)}::UINTEGER AS color_hex FROM _dg_tears_ncvis_local
                                    UNION ALL
                                    SELECT u AS source_row_id, v AS target_row_id, least(0.92, score) AS weight, FALSE AS directed, {int(0xC084FC)}::UINTEGER AS color_hex FROM _dg_tears_umap_local
                                    UNION ALL
                                    SELECT v AS source_row_id, u AS target_row_id, least(0.92, score) AS weight, FALSE AS directed, {int(0xC084FC)}::UINTEGER AS color_hex FROM _dg_tears_umap_local
                                    UNION ALL
                                    SELECT u AS source_row_id, v1 AS target_row_id, 0.78::DOUBLE AS weight, TRUE AS directed, {int(0x7DD3FC)}::UINTEGER AS color_hex FROM local_m WHERE v1 IS NOT NULL
                                    UNION ALL
                                    SELECT u AS source_row_id, p1 AS target_row_id, 0.76::DOUBLE AS weight, TRUE AS directed, {int(0x7DD3FC)}::UINTEGER AS color_hex FROM local_m WHERE p1 IS NOT NULL
                                )
                                SELECT
                                    source_row_id,
                                    target_row_id,
                                    max(weight) AS weight,
                                    bool_or(directed) AS directed,
                                    arg_max(color_hex, weight) AS color_hex
                                FROM all_e
                                WHERE target_row_id IS NOT NULL AND source_row_id <> target_row_id
                                GROUP BY source_row_id, target_row_id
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
                                    SELECT u AS source_row_id, a1 AS target_row_id, 0.94::DOUBLE AS weight, TRUE AS directed, {int(0x38BDF8)}::UINTEGER AS color_hex FROM w WHERE a1 IS NOT NULL
                                    UNION ALL
                                    SELECT u AS source_row_id, a3 AS target_row_id, 0.91::DOUBLE AS weight, TRUE AS directed, {int(0x38BDF8)}::UINTEGER AS color_hex FROM w WHERE a3 IS NOT NULL
                                    UNION ALL
                                    SELECT u AS source_row_id, b1 AS target_row_id, 0.88::DOUBLE AS weight, TRUE AS directed, {int(0x7DD3FC)}::UINTEGER AS color_hex FROM w WHERE b1 IS NOT NULL
                                    UNION ALL
                                    SELECT u AS source_row_id, b2 AS target_row_id, 0.85::DOUBLE AS weight, TRUE AS directed, {int(0x7DD3FC)}::UINTEGER AS color_hex FROM w WHERE b2 IS NOT NULL
                                    UNION ALL
                                    SELECT u AS source_row_id, a2 AS target_row_id, 0.80::DOUBLE AS weight, TRUE AS directed, {int(0x7DD3FC)}::UINTEGER AS color_hex FROM w WHERE a2 IS NOT NULL
                                    UNION ALL
                                    SELECT u AS source_row_id, a4 AS target_row_id, 0.77::DOUBLE AS weight, TRUE AS directed, {int(0x7DD3FC)}::UINTEGER AS color_hex FROM w WHERE a4 IS NOT NULL
                                )
                                SELECT
                                    source_row_id,
                                    target_row_id,
                                    max(weight) AS weight,
                                    bool_or(directed) AS directed,
                                    arg_max(color_hex, weight) AS color_hex
                                FROM u_all
                                WHERE target_row_id IS NOT NULL AND source_row_id <> target_row_id
                                GROUP BY source_row_id, target_row_id
                            ) TO '{re_esc}' (FORMAT PARQUET, COMPRESSION ZSTD)
                            """
                        )
                finally:
                    con.close()

                inline_cols = [
                    c
                    for c in (
                        "x_ncvis",
                        "y_ncvis",
                        "model",
                        "num_of_tokens",
                        "turn",
                        "language",
                        "role",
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
                    color_col="color_hex",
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

        return (
            nodes_pq,
            edges_pq,
            tears_pq if (has_ncvis and tears_pq.is_file()) else None,
            n_nodes,
            archive_span,
            ncvis_span,
            has_ncvis,
            has_turn,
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
    ) = _load_or_build_lmsys_graph_assets(lmsys_archive)
    transport_pref = os.environ.get("PYDEEPGRAPH_TRANSPORT", "auto")
    power_pref = os.environ.get("PYDEEPGRAPH_POWER_PREFERENCE", "high-performance")
    return (
        archive_span,
        has_ncvis,
        has_turn,
        indexed_nodes,
        lmsys_archive,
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
    has_ncvis,
    has_turn,
    lmsys_archive,
    lmsys_edges_pq,
    lmsys_nodes_pq,
    lmsys_tears_pq,
    mo,
    ncvis_span,
    power_pref,
    transport_pref,
):
    scatter = mo.ui.anywidget(
        dg.plot(
            lmsys_archive,
            x="x",
            y="y",
            color={"field": "model", "scale": "viridis"},
            size={"field": "num_of_tokens"},
            sidecar=lmsys_nodes_pq,
            edges=lmsys_edges_pq,
            static_edges=lmsys_tears_pq,
            edge_style={
                "width": [1.0, 2.5],
                "curvature": 0.22,
                "opacity": 0.55 if lmsys_tears_pq is not None else 0.88,
                "animatePulse": True,
            },
            pinned_edge_style={
                "width": [1.5, 3.2],
                "curvature": 0.22,
                "colorHex": 0xFBBF24,
                "opacity": 0.94,
                "animatePulse": True,
            },
            resolve_edges_on_hover=True,
            max_ego_neighbors=10,
            transport=transport_pref,
            power_preference=power_pref,
            height=560,
        )
    )

    _active_layout = {"mode": "umap"}

    def _on_layout_change(mode: str) -> None:
        _active_layout["mode"] = mode
        scatter.widget.clear_selection()
        if mode == "ncvis":
            scatter.widget.set_encoding(
                {
                    "x": {"field": "x_ncvis", "transform": "linear"},
                    "y": {"field": "y_ncvis", "transform": "linear"},
                    "color": {"field": "model", "scale": "viridis"},
                    "size": {"field": "num_of_tokens"},
                }
            )
        elif mode == "tokens":
            scatter.widget.set_encoding(
                {
                    "x": {"field": "num_of_tokens", "transform": "linear"},
                    "y": {"field": "turn", "transform": "linear"} if has_turn else None,
                    "color": {"field": "model", "scale": "viridis"},
                    "size": {"field": "num_of_tokens"},
                }
            )
        else:
            scatter.widget.set_encoding(
                {
                    "x": None,
                    "y": None,
                    "color": {"field": "model", "scale": "viridis"},
                    "size": {"field": "num_of_tokens"},
                }
            )
        scatter.widget.fit_view()

    def _on_tears_toggle(enabled: bool) -> None:
        if lmsys_tears_pq is None:
            return
        scatter.widget.set_edges(lmsys_tears_pq if enabled else [])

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
        label="Embedding / Axis Layout:",
        inline=True,
        on_change=_on_layout_change,
    )
    tears_checkbox = (
        mo.ui.checkbox(
            value=True,
            label="Show 3,500 UMAP↔NCVis Manifold-Tear Bridges (`DGE1` Static Layer)",
            on_change=_on_tears_toggle,
        )
        if lmsys_tears_pq is not None
        else None
    )

    def _on_zoom_ego(_: object) -> None:
        clicked = scatter.widget.clicked_row
        if not clicked:
            return
        mode = _active_layout["mode"]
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
        scatter.widget.fit_view()

    sql_search = mo.ui.text(
        value="",
        placeholder="e.g. mixtral, llama, english, tokens=4...",
        label="DuckDB Sidecar Filter (`record_summary ILIKE`):",
        full_width=True,
    )
    zoom_ego_btn = mo.ui.button(
        label="Zoom to Clicked Ego-Neighborhood",
        kind="neutral",
        on_click=_on_zoom_ego,
    )
    reset_view_btn = mo.ui.button(
        label="Reset Full View",
        kind="neutral",
        on_click=_on_reset_view,
    )
    return (
        layout_radio,
        reset_view_btn,
        scatter,
        sql_search,
        tears_checkbox,
        zoom_ego_btn,
    )


@app.cell
def _(mo, scatter, sql_search):
    _q = sql_search.value.strip()
    if _q:
        _matched = scatter.widget.filter_by_sql(
            "record_summary ILIKE ?",
            [f"%{_q}%"],
        )
        sql_filter_badge = mo.md(
            f"**Active DuckDB `row_id` Bitmask Filter:** `{_matched:,}` matching nodes for `{_q}`"
        )
    else:
        scatter.widget.filter_by_sql(None)
        sql_filter_badge = mo.md(
            "*Type in the search box above to push a binary `u32` DuckDB `row_id` bitmask filter across all pyramid levels and edges.*"
        )
    return (sql_filter_badge,)


@app.cell
def _(
    has_ncvis,
    indexed_nodes,
    layout_radio,
    lmsys_archive,
    mo,
    reset_view_btn,
    scatter,
    sql_filter_badge,
    sql_search,
    tears_checkbox,
    zoom_ego_btn,
):
    _state = scatter.value
    _sel_sql = _state.get("selection_sql") or ""
    _clicked = _state.get("clicked_row")

    if _clicked:
        _nbr_arrow = scatter.widget.query_clicked_neighbors()
        _nbr_rows = _nbr_arrow.to_pylist() if _nbr_arrow is not None else []
        ego_panel = mo.vstack(
            [
                mo.md(
                    f"### Ground-Truth 1-Hop Ego Neighbors for `row_id={_clicked.get('rowId')}`\n"
                    f"**Hub Coordinates:** `({float(_clicked.get('dataX', 0.0)):.3f}, {float(_clicked.get('dataY', 0.0)):.3f})` · "
                    f"**Summary:** `{_clicked.get('attributes', {}).get('record_summary', 'n/a')}`"
                ),
                mo.ui.table(_nbr_rows, pagination=True, page_size=10),
            ]
        )
    else:
        ego_panel = mo.md(
            "### Ground-Truth 1-Hop Ego-Graph Verification\n"
            "*Hover any dot to preview its 1-hop CSR arcs without unpinning a clicked hub; click any dot (or click a highlighted neighbor ring to hop!) to pin its multi-turn conversation trajectory & manifold-tear neighbors.*"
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
            "### Committed Selection SQL (`Brush` / `Lasso`)\n"
            "*Switch toolbar to **Brush** or **Lasso** and drag across any cluster — points and static/ego Bézier edges cross-filter at 180 FPS on WebGPU, while DuckDB queries run once on `pointerup`.*"
        )

    _subtitle = (
        f"Indexed **`{indexed_nodes:,}`** prompts into out-of-core Parquet CSR (`ROW_GROUP_SIZE=8,192`) with multi-turn `conversation_id` trajectories, `UMAP ↔ NCVis` manifold-tear bridges (`DGE1` binary stream), and `< 5 ms` row-group zonemap hover lookups."
        if has_ncvis
        else f"Indexed **`{indexed_nodes:,}`** UMAP nodes into out-of-core Parquet CSR (`ROW_GROUP_SIZE=8,192`) with `< 5 ms` row-group zonemap 1-hop lookups."
    )
    header = mo.md(
        f"## Deepgraph Out-of-Core CSR Ego-Graph & Manifold-Tear Explorer (`{lmsys_archive.name}`)\n"
        f"{_subtitle}"
    )
    layout_bar = (
        mo.hstack([layout_radio, tears_checkbox], justify="space-between", align="center")
        if tears_checkbox is not None
        else layout_radio
    )
    controls_row = mo.hstack(
        [sql_search, zoom_ego_btn, reset_view_btn],
        widths=[3, 1.15, 0.85],
        align="end",
    )
    main_layout = mo.vstack(
        [
            header,
            layout_bar,
            controls_row,
            sql_filter_badge,
            mo.hstack([scatter, ego_panel], widths=[1.35, 1.0], align="start"),
            selection_panel,
        ]
    )
    main_layout
    return ego_panel, header, layout_bar, main_layout, selection_panel


if __name__ == "__main__":
    app.run()
