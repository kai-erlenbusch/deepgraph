import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def _():
    import hashlib
    import json
    import math
    import os
    import uuid
    from pathlib import Path

    import duckdb
    import marimo as mo
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    import pydeepgraph as dg
    from pydeepgraph import get_cache_dir

    return (
        Path,
        dg,
        duckdb,
        get_cache_dir,
        hashlib,
        json,
        math,
        mo,
        np,
        os,
        pa,
        pq,
        uuid,
    )


@app.cell
def _(Path, dg, duckdb, get_cache_dir, hashlib, json, math, np, os, pa, pq, uuid):
    _LOWER_PARTICLES = {"de", "del", "della", "van", "von", "der", "den", "da", "di", "la", "le"}

    def _format_physicist_name(raw: str) -> str:
        """Formats arXiv GML `'SURNAME, AB'` records cleanly as `'A. B. Surname'` without inventing names."""
        s = str(raw or "").strip()
        if not s:
            return "Unknown"
        if "," not in s:
            return s.title() if s.isupper() else s
        surname_raw, init_raw = [p.strip() for p in s.split(",", 1)]
        surname_tokens: list[str] = []
        for idx, tok in enumerate(surname_raw.split()):
            low = tok.lower()
            if idx > 0 and low in _LOWER_PARTICLES:
                surname_tokens.append(low)
            elif "-" in tok:
                surname_tokens.append("-".join(part.capitalize() for part in tok.split("-")))
            elif low.startswith("mc") and len(low) > 2:
                surname_tokens.append("Mc" + low[2:].capitalize())
            elif low.startswith("mac") and low == "macdonald":
                surname_tokens.append("MacDonald")
            else:
                surname_tokens.append(tok.capitalize())
        formatted_surname = " ".join(surname_tokens)
        clean_inits = "".join(ch for ch in init_raw if ch.isalpha())
        if not clean_inits:
            return formatted_surname
        dotted_inits = " ".join(f"{ch.upper()}." for ch in clean_inits)
        return f"{dotted_inits} {formatted_surname}"

    def _short_surname(raw: str) -> str:
        s = str(raw or "").strip()
        if "," in s:
            s = s.split(",", 1)[0].strip()
        tokens = []
        for idx, tok in enumerate(s.split()):
            low = tok.lower()
            if idx > 0 and low in _LOWER_PARTICLES:
                tokens.append(low)
            elif low == "macdonald":
                tokens.append("MacDonald")
            elif "-" in tok:
                tokens.append("-".join(p.capitalize() for p in tok.split("-")))
            else:
                tokens.append(tok.capitalize())
        return " ".join(tokens) if tokens else "Cluster"

    def _compute_fast_force_layout_2d(
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        n_nodes: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Pure-NumPy O((E + G^2) * T) float32 sparse spectral + 2D grid-binned ForceAtlas2 layout
        with golden-angle component shell packing (< 1.2 s on 16k nodes / 48k edges).
        Used automatically for custom `PYDEEPGRAPH_NETWORK_PARQUET` edge lists lacking coordinates.
        """
        parent = list(range(n_nodes))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a_i, b_i in zip(u.tolist(), v.tolist(), strict=False):
            ra, rb = find(int(a_i)), find(int(b_i))
            if ra != rb:
                parent[ra] = rb
        roots = np.array([find(i) for i in range(n_nodes)], dtype=np.int32)
        uniq_roots, comp_counts = np.unique(roots, return_counts=True)
        giant_root = int(uniq_roots[int(np.argmax(comp_counts))])
        in_giant = roots == giant_root

        src_all = np.concatenate([u, v])
        dst_all = np.concatenate([v, u])
        w_all = np.concatenate([w, w]).astype(np.float32)
        order = np.argsort(src_all, kind="mergesort")
        src_s = src_all[order]
        dst_s = dst_all[order]
        w_s = w_all[order]
        deg = np.bincount(src_s, minlength=n_nodes).astype(np.float32)
        wdeg = np.bincount(src_s, weights=w_s, minlength=n_nodes).astype(np.float32)
        active = np.flatnonzero(deg > 0)
        row_starts = np.zeros(len(active), dtype=np.int32)
        if len(active) > 1:
            row_starts[1:] = np.cumsum(deg[active[:-1]].astype(np.int32))

        rng = np.random.default_rng(42)
        coords = rng.standard_normal((n_nodes, 2)).astype(np.float32)
        inv_wdeg = np.where(wdeg > 0, 1.0 / np.maximum(1e-6, wdeg), 0.0).astype(np.float32)

        # 24 steps of degree-normalized spectral smoothing with Gram-Schmidt orthogonalization
        for _ in range(24):
            msg = coords[dst_s] * (w_s * inv_wdeg[src_s])[:, None]
            nxt = coords.copy()
            if len(active) > 0:
                nxt[active] = 0.15 * coords[active] + 0.85 * np.add.reduceat(msg, row_starts, axis=0)
            g_pts = nxt[in_giant]
            if len(g_pts) > 2:
                g_pts = g_pts - g_pts.mean(axis=0, keepdims=True)
                n0 = float(np.linalg.norm(g_pts[:, 0]))
                if n0 > 1e-6:
                    g_pts[:, 0] /= n0
                proj = float(np.dot(g_pts[:, 1], g_pts[:, 0]))
                g_pts[:, 1] -= proj * g_pts[:, 0]
                n1 = float(np.linalg.norm(g_pts[:, 1]))
                if n1 > 1e-6:
                    g_pts[:, 1] /= n1
                nxt[in_giant] = g_pts * 28.0
            coords = nxt

        # 48 iterations of 2D grid-binned repulsive field + LinLog edge attraction + gravity
        grid_n = 36
        mass = (1.0 + deg).astype(np.float32)
        for it in range(48):
            step = np.float32(0.45 * (1.0 - 0.65 * (it / 48.0)))
            gx = coords[:, 0]
            gy = coords[:, 1]
            min_gx, max_gx = float(gx[in_giant].min()) - 1.0, float(gx[in_giant].max()) + 1.0
            min_gy, max_gy = float(gy[in_giant].min()) - 1.0, float(gy[in_giant].max()) + 1.0
            span_gx = max(1e-3, max_gx - min_gx)
            span_gy = max(1e-3, max_gy - min_gy)

            ix = np.clip(((gx - min_gx) / span_gx * (grid_n - 1)).astype(np.int32), 0, grid_n - 1)
            iy = np.clip(((gy - min_gy) / span_gy * (grid_n - 1)).astype(np.int32), 0, grid_n - 1)
            cell_idx = iy * grid_n + ix
            cell_mass = np.bincount(cell_idx, weights=mass, minlength=grid_n * grid_n).astype(
                np.float32
            )
            cell_cx = np.bincount(cell_idx, weights=mass * gx, minlength=grid_n * grid_n).astype(
                np.float32
            )
            cell_cy = np.bincount(cell_idx, weights=mass * gy, minlength=grid_n * grid_n).astype(
                np.float32
            )
            non_empty = np.flatnonzero(cell_mass > 0)
            cm = cell_mass[non_empty]
            ccx = cell_cx[non_empty] / cm
            ccy = cell_cy[non_empty] / cm

            fx = np.zeros(n_nodes, dtype=np.float32)
            fy = np.zeros(n_nodes, dtype=np.float32)
            for c_m, c_x, c_y in zip(cm.tolist(), ccx.tolist(), ccy.tolist(), strict=False):
                dx_c = gx - np.float32(c_x)
                dy_c = gy - np.float32(c_y)
                inv_d2 = np.float32(c_m * 0.032) / (dx_c * dx_c + dy_c * dy_c + np.float32(2.2))
                fx += dx_c * inv_d2
                fy += dy_c * inv_d2

            # Attractive spring forces along CSR edges
            edx = coords[dst_s, 0] - coords[src_s, 0]
            edy = coords[dst_s, 1] - coords[src_s, 1]
            edist = np.sqrt(edx * edx + edy * edy + np.float32(1e-4))
            att = np.log1p(edist) / edist * np.minimum(np.float32(4.0), np.sqrt(w_s))
            if len(active) > 0:
                fx[active] += np.add.reduceat(edx * att, row_starts) * np.float32(0.24)
                fy[active] += np.add.reduceat(edy * att, row_starts) * np.float32(0.24)

            # Gentle central gravity
            fx -= gx * np.float32(0.018)
            fy -= gy * np.float32(0.018)

            f_mag = np.sqrt(fx * fx + fy * fy + np.float32(1e-6))
            cap = np.minimum(np.float32(2.4), f_mag) / f_mag
            coords[in_giant, 0] += step * fx[in_giant] * cap[in_giant]
            coords[in_giant, 1] += step * fy[in_giant] * cap[in_giant]

        # Center giant component and pack smaller disconnected components in a golden-angle outer ring
        gc = coords[in_giant]
        g_med = np.median(gc, axis=0)
        coords[in_giant] = gc - g_med
        g_rad = float(np.percentile(np.hypot(coords[in_giant, 0], coords[in_giant, 1]), 98))
        ring_base = max(12.0, g_rad * 1.14)

        other_roots = [int(r) for r in uniq_roots[np.argsort(-comp_counts)] if int(r) != giant_root]
        root_to_members: dict[int, list[int]] = {}
        for node_i, r_i in enumerate(roots.tolist()):
            if r_i != giant_root:
                root_to_members.setdefault(int(r_i), []).append(node_i)

        golden = math.pi * (3.0 - math.sqrt(5.0))
        for k_idx, r_id in enumerate(other_roots):
            members = root_to_members.get(r_id, [])
            theta = k_idx * golden
            rad = ring_base + 0.16 * math.sqrt(k_idx + 1) * (ring_base * 0.04)
            cx_i = rad * math.cos(theta)
            cy_i = rad * math.sin(theta)
            m_len = len(members)
            for j_m, nid in enumerate(members):
                ang = (2.0 * math.pi * j_m) / max(1, m_len)
                local_r = 0.0 if m_len == 1 else min(1.1, 0.22 * math.sqrt(m_len))
                coords[nid, 0] = np.float32(cx_i + local_r * math.cos(ang))
                coords[nid, 1] = np.float32(cy_i + local_r * math.sin(ang))

        return coords[:, 0].astype(np.float64), coords[:, 1].astype(np.float64)

    def _discover_network_parquet() -> Path:
        env_pq = os.environ.get("PYDEEPGRAPH_NETWORK_PARQUET")
        if env_pq:
            p = Path(env_pq).expanduser().resolve()
            if p.is_file():
                return p
            raise FileNotFoundError(f"PYDEEPGRAPH_NETWORK_PARQUET not found: {p}")
        bundled = Path(__file__).resolve().parent / "data" / "arxiv_coauthorship.parquet"
        if bundled.is_file():
            return bundled
        raise FileNotFoundError(f"Bundled arXiv collaboration fixture missing: {bundled}")

    def _load_or_build_research_network_assets(input_pq: Path):
        st = input_pq.stat()
        cache_tag = hashlib.sha256(
            f"{input_pq.name}:{st.st_size}:{st.st_mtime_ns}:p2_arxiv_net_v3".encode()
        ).hexdigest()[:20]
        cdir = get_cache_dir()
        nodes_pq = cdir / f"net_nodes_{cache_tag}.parquet"
        csr_edges_pq = cdir / f"net_csr_edges_{cache_tag}.parquet"
        static_edges_pq = cdir / f"net_static_edges_{cache_tag}.parquet"
        meta_json_path = cdir / f"net_meta_{cache_tag}.json"

        if not (
            nodes_pq.is_file()
            and csr_edges_pq.is_file()
            and static_edges_pq.is_file()
            and meta_json_path.is_file()
        ):
            pf = pq.ParquetFile(input_pq)
            raw_meta = pf.schema_arrow.metadata or {}
            net_meta = (
                json.loads(raw_meta[b"deepgraph_network_meta"])
                if b"deepgraph_network_meta" in raw_meta
                else {}
            )
            tbl = pf.read()
            cols = set(tbl.column_names)

            src_col = next(
                c
                for c in ("source_id", "source_row_id", "src_id", "source", "src", "u")
                if c in cols
            )
            dst_col = next(
                c
                for c in ("target_id", "target_row_id", "dst_id", "target", "dst", "v")
                if c in cols
            )
            u_raw = np.asarray(tbl[src_col].to_numpy(zero_copy_only=False), dtype=np.int32)
            v_raw = np.asarray(tbl[dst_col].to_numpy(zero_copy_only=False), dtype=np.int32)
            w_raw = (
                np.asarray(tbl["weight"].to_numpy(zero_copy_only=False), dtype=np.float32)
                if "weight" in cols
                else np.ones(len(u_raw), dtype=np.float32)
            )
            valid_e = (u_raw != v_raw) & np.isfinite(w_raw) & (w_raw > 0)
            u = np.minimum(u_raw[valid_e], v_raw[valid_e])
            v = np.maximum(u_raw[valid_e], v_raw[valid_e])
            w = w_raw[valid_e]

            n_nodes = int(net_meta.get("num_nodes") or (max(int(u.max()), int(v.max())) + 1))

            if "author_name" in cols:
                raw_names_col = tbl["author_name"].slice(0, n_nodes).to_pylist()
                raw_names = [
                    str(nm).strip() if nm is not None else f"Author #{i}"
                    for i, nm in enumerate(raw_names_col)
                ]
                if len(raw_names) < n_nodes:
                    raw_names.extend(f"Author #{i}" for i in range(len(raw_names), n_nodes))
            else:
                raw_names = [f"Researcher #{i}" for i in range(n_nodes)]

            display_names = [_format_physicist_name(nm) for nm in raw_names]
            surnames = [_short_surname(nm) for nm in raw_names]

            if {"sfdp_qx", "sfdp_qy"}.issubset(cols) and "sfdp_bounds" in net_meta:
                sb = net_meta["sfdp_bounds"]
                qx = np.asarray(
                    tbl["sfdp_qx"].slice(0, n_nodes).to_numpy(zero_copy_only=False),
                    dtype=np.float64,
                )
                qy = np.asarray(
                    tbl["sfdp_qy"].slice(0, n_nodes).to_numpy(zero_copy_only=False),
                    dtype=np.float64,
                )
                x_pos = sb["min_x"] + (qx / 65535.0) * (sb["max_x"] - sb["min_x"])
                y_pos = sb["min_y"] + (qy / 65535.0) * (sb["max_y"] - sb["min_y"])
            elif {"x", "y"}.issubset(cols) and tbl.num_rows >= n_nodes:
                x_pos = np.asarray(
                    tbl["x"].slice(0, n_nodes).to_numpy(zero_copy_only=False), dtype=np.float64
                )
                y_pos = np.asarray(
                    tbl["y"].slice(0, n_nodes).to_numpy(zero_copy_only=False), dtype=np.float64
                )
            else:
                x_pos, y_pos = _compute_fast_force_layout_2d(u, v, w, n_nodes)

            # Build CSR adjacency for degree, collaboration strength, and 24-community PPR diffusion
            src_all = np.concatenate([u, v])
            dst_all = np.concatenate([v, u])
            w_all = np.concatenate([w, w])
            order = np.argsort(src_all, kind="mergesort")
            src_s = src_all[order]
            dst_s = dst_all[order]
            w_s = w_all[order]

            deg = np.bincount(src_s, minlength=n_nodes).astype(np.int32)
            strength = np.bincount(src_s, weights=w_s, minlength=n_nodes).astype(np.float64)
            active_nodes = np.flatnonzero(deg > 0)
            row_starts = np.zeros(len(active_nodes), dtype=np.int32)
            if len(active_nodes) > 1:
                row_starts[1:] = np.cumsum(deg[active_nodes[:-1]])

            # Select 24 spatially well-separated high-impact research hubs as community anchors
            k_comms = 24
            span_xy = max(1e-6, float(x_pos.max() - x_pos.min()), float(y_pos.max() - y_pos.min()))
            min_sep_sq = (span_xy * 0.062) ** 2
            hub_score = deg.astype(np.float64) * np.sqrt(np.maximum(1.0, strength))
            cand_hubs = np.argsort(-hub_score)
            seeds: list[int] = []
            for idx_h in cand_hubs.tolist():
                if len(seeds) >= k_comms:
                    break
                if deg[idx_h] <= 1:
                    break
                if any(
                    (x_pos[idx_h] - x_pos[s]) ** 2 + (y_pos[idx_h] - y_pos[s]) ** 2 < min_sep_sq
                    for s in seeds
                ):
                    continue
                seeds.append(int(idx_h))
            if not seeds:
                seeds = [0]

            k_eff = len(seeds)
            h0 = np.zeros((n_nodes, k_eff), dtype=np.float32)
            for k_i, s_i in enumerate(seeds):
                h0[s_i, k_i] = 1.0
            h_mat = h0.copy()
            inv_sqrt_w = np.where(
                strength > 0, 1.0 / np.sqrt(np.maximum(1e-6, strength)), 0.0
            ).astype(np.float32)
            norm_ew = (w_s * inv_sqrt_w[src_s] * inv_sqrt_w[dst_s]).astype(np.float32)

            for _ in range(28):
                msg = h_mat[dst_s] * norm_ew[:, None]
                h_next = 0.08 * h0
                if len(active_nodes) > 0:
                    h_next[active_nodes] += 0.92 * np.add.reduceat(msg, row_starts, axis=0)
                col_sums = np.maximum(1e-8, h_next.sum(axis=0, keepdims=True))
                h_mat = h_next / col_sums

            best_k = np.argmax(h_mat, axis=1)
            max_h = h_mat.max(axis=1)
            comm_idx = np.where(max_h > 1e-7, best_k, k_eff)

            # Name each community strictly from its actual top-2 highest-degree lead physicists
            comm_names_by_k: dict[int, str] = {}
            used_comm_names: set[str] = set()
            for k_i in range(k_eff):
                members = np.flatnonzero(comm_idx == k_i)
                if len(members) == 0:
                    comm_names_by_k[k_i] = f"Community {k_i + 1}"
                    continue
                top_m = members[np.argsort(-deg[members])[:2]]
                base_lbl = " · ".join(surnames[int(m)] for m in top_m)
                lbl = base_lbl
                suffix = 2
                while lbl in used_comm_names:
                    lbl = f"{base_lbl} ({suffix})"
                    suffix += 1
                used_comm_names.add(lbl)
                comm_names_by_k[k_i] = lbl
            peripheral_label = "Independent Groups"
            comm_names_by_k[k_eff] = peripheral_label

            node_communities = [comm_names_by_k[int(c)] for c in comm_idx.tolist()]

            # Build Community-Expanded Atlas coordinates `(x_atlas, y_atlas)` for 2-second GPU layout morphing:
            # gently expands inter-community spacing around community centroids while packing peripheral groups
            # into a clean outer orbital ring.
            giant_mask = comm_idx < k_eff
            cx_global = float(np.median(x_pos[giant_mask])) if np.any(giant_mask) else 0.0
            cy_global = float(np.median(y_pos[giant_mask])) if np.any(giant_mask) else 0.0
            x_atlas = x_pos.copy()
            y_atlas = y_pos.copy()

            comm_centroids: dict[int, tuple[float, float, float, float, int]] = {}
            for k_i in range(k_eff):
                m = np.flatnonzero(comm_idx == k_i)
                if len(m) == 0:
                    continue
                mx = float(np.median(x_pos[m]))
                my = float(np.median(y_pos[m]))
                # Expand community center outward by 1.38x and tighten intra-community scatter to 0.78x
                ax_c = cx_global + (mx - cx_global) * 1.38
                ay_c = cy_global + (my - cy_global) * 1.38
                x_atlas[m] = ax_c + (x_pos[m] - mx) * 0.78
                y_atlas[m] = ay_c + (y_pos[m] - my) * 0.78
                comm_centroids[k_i] = (mx, my, ax_c, ay_c, int(len(m)))

            periph_nodes = np.flatnonzero(~giant_mask)
            if len(periph_nodes) > 0:
                giant_radii = (
                    np.hypot(x_atlas[giant_mask] - cx_global, y_atlas[giant_mask] - cy_global)
                    if np.any(giant_mask)
                    else np.asarray([30.0], dtype=np.float64)
                )
                g_rad_p985 = float(np.percentile(giant_radii, 98.5))
                g_rad_max = float(np.max(giant_radii))

                # Group peripheral nodes into connected co-authorship components so every small group
                # moves onto the outer rings as one cohesive piece with its internal sfdp geometry intact.
                uf_parent = np.arange(n_nodes, dtype=np.int32)

                def _uf_find(node_idx: int) -> int:
                    cur = node_idx
                    while uf_parent[cur] != cur:
                        uf_parent[cur] = uf_parent[uf_parent[cur]]
                        cur = int(uf_parent[cur])
                    return cur

                periph_edge_mask = (~giant_mask[u]) & (~giant_mask[v])
                for eu, ev in zip(
                    u[periph_edge_mask].tolist(), v[periph_edge_mask].tolist(), strict=False
                ):
                    ru = _uf_find(int(eu))
                    rv = _uf_find(int(ev))
                    if ru != rv:
                        uf_parent[rv] = ru

                comp_members: dict[int, list[int]] = {}
                for nid in periph_nodes.tolist():
                    comp_members.setdefault(_uf_find(int(nid)), []).append(int(nid))

                intra_scale = 0.78
                min_clear = max(1e-3, g_rad_p985 * 0.0045)
                periph_groups: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, float]] = []
                for members_list in comp_members.values():
                    m_arr = np.asarray(members_list, dtype=np.int32)
                    gx0 = float(np.mean(x_pos[m_arr]))
                    gy0 = float(np.mean(y_pos[m_arr]))
                    rel_dx = (x_pos[m_arr] - gx0) * intra_scale
                    rel_dy = (y_pos[m_arr] - gy0) * intra_scale
                    int_rad = float(np.hypot(rel_dx, rel_dy).max()) if len(m_arr) > 1 else 0.0
                    orig_ang = math.atan2(gy0 - cy_global, gx0 - cx_global)
                    periph_groups.append((orig_ang, m_arr, rel_dx, rel_dy, int_rad + min_clear))

                periph_groups.sort(key=lambda item: item[0])
                num_rings = min(5, max(1, len(periph_groups)))
                cur_ring_r = g_rad_p985 * 1.12
                prev_ring_pad_r = 0.0

                for ring_idx in range(num_rings):
                    ring_groups = periph_groups[ring_idx::num_rings]
                    if not ring_groups:
                        continue
                    max_pad_r = max(g[4] for g in ring_groups)
                    if ring_idx == 0:
                        min_ring_r = max(cur_ring_r, g_rad_max + max_pad_r + min_clear)
                    else:
                        min_ring_r = cur_ring_r + prev_ring_pad_r + max_pad_r + min_clear
                    ring_r = max(min_ring_r, sum(g[4] for g in ring_groups) * 1.06 / math.pi)
                    while (
                        sum(2.0 * math.asin(min(0.95, g[4] / ring_r)) for g in ring_groups)
                        >= 2.0 * math.pi * 0.985
                    ):
                        ring_r *= 1.03

                    alphas = [math.asin(g[4] / ring_r) for g in ring_groups]
                    slack = (2.0 * math.pi - sum(2.0 * a for a in alphas)) / len(ring_groups)
                    theta = ring_groups[0][0] - alphas[0]
                    for (_ang0, m_arr, rel_dx, rel_dy, _pad_r), alpha in zip(
                        ring_groups, alphas, strict=False
                    ):
                        center_ang = theta + alpha
                        cx_g = cx_global + ring_r * math.cos(center_ang)
                        cy_g = cy_global + ring_r * math.sin(center_ang)
                        x_atlas[m_arr] = cx_g + rel_dx
                        y_atlas[m_arr] = cy_g + rel_dy
                        theta += 2.0 * alpha + slack

                    cur_ring_r = ring_r
                    prev_ring_pad_r = max_pad_r

            # Negative degree sort key (`neg_degree`) so `arrowtiles` places high-degree research hubs in root Z=0 tiles
            neg_deg = (-deg).astype(np.int32)
            summaries = [
                f"{display_names[i]} ({raw_names[i]}) | co-authors={int(deg[i])} | strength={strength[i]:.2f} | community={node_communities[i]}"
                for i in range(n_nodes)
            ]

            nodes_tbl = pa.table(
                {
                    "row_id": pa.array(np.arange(n_nodes, dtype=np.uint64)),
                    "x": pa.array(x_pos, type=pa.float64()),
                    "y": pa.array(y_pos, type=pa.float64()),
                    "x_atlas": pa.array(x_atlas, type=pa.float64()),
                    "y_atlas": pa.array(y_atlas, type=pa.float64()),
                    "author_name": pa.array(display_names, type=pa.string()),
                    "arxiv_key": pa.array(raw_names, type=pa.string()),
                    "community": pa.array(node_communities, type=pa.string()),
                    "degree": pa.array(deg.astype(np.float32), type=pa.float32()),
                    "collab_strength": pa.array(
                        np.round(strength, 3).astype(np.float32), type=pa.float32()
                    ),
                    "neg_degree": pa.array(neg_deg, type=pa.int32()),
                    "record_summary": pa.array(summaries, type=pa.string()),
                }
            )

            tmp_nodes = cdir / f"net_nodes_{cache_tag}_{uuid.uuid4().hex[:8]}.tmp.parquet"
            tmp_raw_edges = cdir / f"net_raw_e_{cache_tag}_{uuid.uuid4().hex[:8]}.tmp.parquet"
            tmp_csr = cdir / f"net_csr_{cache_tag}_{uuid.uuid4().hex[:8]}.tmp.parquet"
            tmp_static = cdir / f"net_static_{cache_tag}_{uuid.uuid4().hex[:8]}.tmp.parquet"
            tmp_meta = cdir / f"net_meta_{cache_tag}_{uuid.uuid4().hex[:8]}.tmp.json"

            try:
                pq.write_table(nodes_tbl, tmp_nodes, compression="zstd", row_group_size=16384)
                tmp_nodes.replace(nodes_pq)

                raw_edges_tbl = pa.table(
                    {
                        "source_row_id": pa.array(u.astype(np.uint64)),
                        "target_row_id": pa.array(v.astype(np.uint64)),
                        "weight": pa.array(w, type=pa.float32()),
                    }
                )
                pq.write_table(raw_edges_tbl, tmp_raw_edges, compression="zstd")

                # 1. Bidirectional CSR Parquet for < 2 ms 1-hop hover & click-isolate queries
                dg.build_canonical_edges_parquet(
                    tmp_raw_edges,
                    tmp_csr,
                    nodes=nodes_pq,
                    x_column="x",
                    y_column="y",
                    row_id_column="row_id",
                    bidirectional=True,
                    inline_node_cols=[
                        "author_name",
                        "community",
                        "degree",
                        "collab_strength",
                        "x_atlas",
                        "y_atlas",
                    ],
                    row_group_size=8_192,
                )
                tmp_csr.replace(csr_edges_pq)

                # 2. Canonical UNDIRECTED `u < v` static edge table (`directed = FALSE`, `color_hex = NULL`)
                #    so curved ribbons never draw duplicate reverse bows and `colorMode='gradient'`
                #    interpolates live endpoint community/degree colors!
                con = duckdb.connect(":memory:")
                try:
                    n_esc = str(nodes_pq).replace("'", "''")
                    e_esc = str(tmp_raw_edges).replace("'", "''")
                    s_esc = str(tmp_static).replace("'", "''")
                    con.execute(
                        f"""
                        COPY (
                            SELECT
                                e.source_row_id AS src_id,
                                e.target_row_id AS dst_id,
                                s.x AS sx,
                                s.y AS sy,
                                t.x AS tx,
                                t.y AS ty,
                                e.weight AS weight,
                                FALSE AS edge_directed,
                                s.community AS src_community,
                                t.community AS dst_community,
                                s.degree AS src_degree,
                                t.degree AS dst_degree,
                                s.collab_strength AS src_collab_strength,
                                t.collab_strength AS dst_collab_strength,
                                s.x_atlas AS src_x_atlas,
                                s.y_atlas AS src_y_atlas,
                                t.x_atlas AS dst_x_atlas,
                                t.y_atlas AS dst_y_atlas
                            FROM read_parquet('{e_esc}') e
                            JOIN read_parquet('{n_esc}') s ON s.row_id = e.source_row_id
                            JOIN read_parquet('{n_esc}') t ON t.row_id = e.target_row_id
                            ORDER BY e.weight DESC, e.source_row_id ASC
                        ) TO '{s_esc}' (FORMAT PARQUET, COMPRESSION ZSTD)
                        """
                    )
                finally:
                    con.close()
                tmp_static.replace(static_edges_pq)

                # Build overview community pills + zoom-progressive top-90 physicist node pills
                label_specs: list[dict[str, object]] = []
                for k_i, (mx, my, ax_c, ay_c, c_cnt) in sorted(
                    comm_centroids.items(), key=lambda kv: -kv[1][4]
                ):
                    cname = comm_names_by_k[k_i]
                    label_specs.append(
                        {
                            "id": f"comm_{k_i}",
                            "text": cname,
                            "x": round(mx, 4),
                            "y": round(my, 4),
                            "priority": float(500 + c_cnt),
                            "kind": "cluster",
                            "zoomRange": [0.35, 5.2],
                            "attributes": {
                                "community": cname,
                                "x_atlas": round(ax_c, 4),
                                "y_atlas": round(ay_c, 4),
                            },
                        }
                    )

                top_author_ids = np.argsort(-hub_score)[:96]
                for aid in top_author_ids.tolist():
                    if deg[aid] < 8:
                        continue
                    label_specs.append(
                        {
                            "id": int(aid),
                            "text": display_names[aid],
                            "x": round(float(x_pos[aid]), 4),
                            "y": round(float(y_pos[aid]), 4),
                            "priority": float(deg[aid]),
                            "kind": "node",
                            "zoomRange": [1.85, 5000.0],
                            "attributes": {
                                "community": node_communities[aid],
                                "degree": float(deg[aid]),
                                "collab_strength": round(float(strength[aid]), 3),
                                "x_atlas": round(float(x_atlas[aid]), 4),
                                "y_atlas": round(float(y_atlas[aid]), 4),
                            },
                        }
                    )

                summary_meta = {
                    "title": net_meta.get(
                        "title",
                        "arXiv Condensed-Matter Physics Co-Authorship Network (1995–1999)",
                    ),
                    "citation": net_meta.get(
                        "citation",
                        "M. E. J. Newman, Proc. Natl. Acad. Sci. USA 98(2), 404–409 (2001)",
                    ),
                    "num_nodes": int(n_nodes),
                    "num_edges": int(len(u)),
                    "num_communities": int(k_eff),
                    "max_degree": float(deg.max()) if len(deg) > 0 else 1.0,
                    "max_strength": float(np.ceil(strength.max())) if len(strength) > 0 else 1.0,
                    "span_sfdp": float(
                        max(1e-6, x_pos.max() - x_pos.min(), y_pos.max() - y_pos.min())
                    ),
                    "span_atlas": float(
                        max(1e-6, x_atlas.max() - x_atlas.min(), y_atlas.max() - y_atlas.min())
                    ),
                    "labels": label_specs,
                }
                tmp_meta.write_text(json.dumps(summary_meta), encoding="utf-8")
                tmp_meta.replace(meta_json_path)
            finally:
                tmp_nodes.unlink(missing_ok=True)
                tmp_raw_edges.unlink(missing_ok=True)
                tmp_csr.unlink(missing_ok=True)
                tmp_static.unlink(missing_ok=True)
                tmp_meta.unlink(missing_ok=True)

        summary_meta = json.loads(meta_json_path.read_text(encoding="utf-8"))
        return nodes_pq, csr_edges_pq, static_edges_pq, summary_meta

    network_input_pq = _discover_network_parquet()
    net_nodes_pq, net_csr_edges_pq, net_static_edges_pq, net_summary = (
        _load_or_build_research_network_assets(network_input_pq)
    )
    transport_pref = os.environ.get("PYDEEPGRAPH_TRANSPORT", "auto")
    power_pref = os.environ.get("PYDEEPGRAPH_POWER_PREFERENCE", "high-performance")
    return (
        net_csr_edges_pq,
        net_nodes_pq,
        net_static_edges_pq,
        net_summary,
        network_input_pq,
        power_pref,
        transport_pref,
    )


@app.cell
def _(
    dg,
    mo,
    net_csr_edges_pq,
    net_nodes_pq,
    net_static_edges_pq,
    net_summary,
    power_pref,
    transport_pref,
):
    _max_deg = max(10.0, float(net_summary["max_degree"]))
    _max_str = max(10.0, float(net_summary["max_strength"]))

    _color_specs = {
        "community": {"field": "community", "scale": "turbo"},
        "degree": {"field": "degree", "scale": "plasma", "domain": [0.0, _max_deg * 0.65]},
        "strength": {
            "field": "collab_strength",
            "scale": "viridis",
            "domain": [0.0, _max_str * 0.55],
        },
    }
    _size_spec = {"field": "degree", "domain": [0.0, _max_deg], "range": [2.4, 16.5]}
    _ui_state = {
        "layout": "sfdp",
        "color": "community",
        "bg": "#121621",
        "shape": "disc",
        "focus": "isolate",
        "links": True,
    }

    _widget = dg.plot(
        net_nodes_pq,
        x="x",
        y="y",
        row_id="row_id",
        columns=["community", "degree", "collab_strength", "x_atlas", "y_atlas"],
        keep_columns=["community", "degree", "collab_strength", "x_atlas", "y_atlas"],
        categorical_columns=["community"],
        sort_col="neg_degree",
        max_capacity=25_000,
        color=_color_specs["community"],
        size=_size_spec,
        point_shape="disc",
        background_color="#121621",
        sidecar=net_nodes_pq,
        edges=net_csr_edges_pq,
        static_edges=net_static_edges_pq,
        edge_style={
            "layer": "below",
            "colorMode": "gradient",
            "curvature": 0.16,
            "width": [0.45, 1.45],
            "opacity": 0.28,
            "directed": False,
            "animatePulse": False,
            "lengthFade": [40, 240],
        },
        pinned_edge_style={
            "layer": "below",
            "colorMode": "gradient",
            "curvature": 0.16,
            "width": [1.35, 3.0],
            "opacity": 0.92,
            "directed": False,
            "animatePulse": False,
        },
        ego_focus_mode="isolate",
        focus_unselected_opacity=0.12,
        labels=net_summary["labels"],
        label_style={
            "maxVisible": 26,
            "collisionPaddingPx": 7,
            "fontSizePx": 11.5,
            "autoFocusLabels": True,
            "labelField": "author_name",
            "maxFocusNeighbors": 18,
        },
        resolve_edges_on_hover=True,
        max_ego_neighbors=32,
        max_click_neighbors=2048,
        transport=transport_pref,
        power_preference=power_pref,
        height=640,
    )
    _widget.set_filter(unselected_opacity=0.10)
    network = mo.ui.anywidget(_widget)

    def _sync_encoding(reset_camera: bool) -> None:
        lay = _ui_state["layout"]
        enc: dict[str, object] = {
            "color": _color_specs[_ui_state["color"]],
            "size": _size_spec,
            "pointShape": _ui_state["shape"],
            "backgroundColor": _ui_state["bg"],
            "aggregation": "points",
        }
        if lay == "atlas":
            enc["x"] = {"field": "x_atlas", "transform": "linear"}
            enc["y"] = {"field": "y_atlas", "transform": "linear"}
        elif lay == "chart":
            enc["x"] = {"field": "degree", "transform": "linear"}
            enc["y"] = {"field": "collab_strength", "transform": "linear"}
        else:
            enc["x"] = None
            enc["y"] = None
        network.widget.set_encoding(enc)
        is_light = _ui_state["bg"] == "#f8f9fb"
        network.widget.set_edge_style(
            {
                "layer": "below" if _ui_state["shape"] == "disc" else "auto",
                "colorMode": "gradient",
                "curvature": 0.16,
                "width": [0.45, 1.45],
                "opacity": 0.22 if is_light else 0.28,
                "directed": False,
                "animatePulse": False,
                "lengthFade": [40, 240],
            }
        )
        if reset_camera:
            network.widget.fit_view()

    def _on_layout(val: str) -> None:
        _ui_state["layout"] = val
        network.widget.clear_selection()
        _sync_encoding(reset_camera=True)

    def _on_color(val: str) -> None:
        _ui_state["color"] = val
        _sync_encoding(reset_camera=False)

    def _on_theme(val: str) -> None:
        _ui_state["bg"] = val
        _sync_encoding(reset_camera=False)

    def _on_shape(val: str) -> None:
        _ui_state["shape"] = val
        _sync_encoding(reset_camera=False)

    def _on_focus(val: str) -> None:
        _ui_state["focus"] = val
        network.widget.set_ego_focus_mode(val, unselected_opacity=0.12)

    def _on_links(enabled: bool) -> None:
        _ui_state["links"] = enabled
        is_light = _ui_state["bg"] == "#f8f9fb"
        network.widget.set_edges(
            net_static_edges_pq if enabled else [],
            style={
                "layer": "below" if _ui_state["shape"] == "disc" else "auto",
                "colorMode": "gradient",
                "curvature": 0.16,
                "width": [0.45, 1.45],
                "opacity": 0.22 if is_light else 0.28,
                "directed": False,
                "animatePulse": False,
                "lengthFade": [40, 240],
            }
            if enabled
            else None,
        )

    layout_radio = mo.ui.radio(
        options={
            "Spring-Electrical Galaxy (sfdp)": "sfdp",
            "Community-Expanded Atlas (2s GPU Morph)": "atlas",
            "Degree × Collaboration Strength Chart": "chart",
        },
        value="Spring-Electrical Galaxy (sfdp)",
        label="Layout:",
        inline=True,
        on_change=_on_layout,
    )
    color_radio = mo.ui.radio(
        options={
            "24 computed groups": "community",
            "Co-Author Degree": "degree",
            "Collaboration Strength": "strength",
        },
        value="24 computed groups",
        label="Color By:",
        inline=True,
        on_change=_on_color,
    )
    theme_radio = mo.ui.radio(
        options={
            "Slate Dark (#121621)": "#121621",
            "Paper Light (#f8f9fb)": "#f8f9fb",
            "Obsidian (#0b0e14)": "#0b0e14",
        },
        value="Slate Dark (#121621)",
        label="Theme:",
        inline=True,
        on_change=_on_theme,
    )
    shape_radio = mo.ui.radio(
        options={
            "Crisp Discs": "disc",
            "Soft Density": "soft",
        },
        value="Crisp Discs",
        label="Nodes:",
        inline=True,
        on_change=_on_shape,
    )
    focus_radio = mo.ui.radio(
        options={
            "1-Hop Subgraph Isolate": "isolate",
            "1-Hop Arcs Overlay": "arcs",
        },
        value="1-Hop Subgraph Isolate",
        label="Click Focus:",
        inline=True,
        on_change=_on_focus,
    )
    links_checkbox = mo.ui.checkbox(
        value=True,
        label=f"Show {int(net_summary['num_edges']):,} Co-Authorship Links (Below-Node Gradients)",
        on_change=_on_links,
    )

    def _on_zoom_ego(_: object) -> None:
        clicked = network.widget.clicked_row
        if not clicked:
            return
        lay = _ui_state["layout"]
        cx = float(clicked.get("dataX", 0.0))
        cy = float(clicked.get("dataY", 0.0))
        nbrs = network.widget.query_clicked_neighbors()
        max_delta = 0.0
        span = (
            float(net_summary["span_atlas"])
            if lay == "atlas"
            else float(net_summary["span_sfdp"])
        )
        if lay == "atlas" and nbrs is not None and {"x_atlas", "y_atlas"}.issubset(
            set(nbrs.column_names)
        ):
            for tx, ty in zip(
                nbrs["x_atlas"].to_pylist(), nbrs["y_atlas"].to_pylist(), strict=False
            ):
                if tx is not None and ty is not None:
                    max_delta = max(max_delta, abs(float(tx) - cx), abs(float(ty) - cy))
        elif lay == "sfdp":
            cx = float(clicked.get("spatialX", cx))
            cy = float(clicked.get("spatialY", cy))
            if nbrs is not None and nbrs.num_rows > 0:
                for tx, ty in zip(
                    nbrs["target_x"].to_pylist(), nbrs["target_y"].to_pylist(), strict=False
                ):
                    if tx is not None and ty is not None:
                        max_delta = max(max_delta, abs(float(tx) - cx), abs(float(ty) - cy))
        if max_delta > 1e-6:
            target_zoom = min(400.0, max(4.5, 0.36 * span / max_delta))
        else:
            target_zoom = 14.0
        network.widget.set_viewport(x=cx, y=cy, zoom=target_zoom)

    def _on_reset(_: object) -> None:
        network.widget.clear_selection()
        network.widget.fit_view()

    search_box = mo.ui.text(
        value="",
        placeholder="e.g. Uchida, Stanley, MacDonald, Parisi, Sachdev, Beenakker, Tokura...",
        label="Search Physicists or Communities (`record_summary ILIKE`):",
        full_width=True,
    )
    zoom_ego_btn = mo.ui.button(
        label="Zoom to Co-Author Ego Network",
        kind="neutral",
        on_click=_on_zoom_ego,
    )
    reset_btn = mo.ui.button(
        label="Reset Full View",
        kind="neutral",
        on_click=_on_reset,
    )
    return (
        color_radio,
        focus_radio,
        layout_radio,
        links_checkbox,
        network,
        reset_btn,
        search_box,
        shape_radio,
        theme_radio,
        zoom_ego_btn,
    )


@app.cell
def _(mo, network, search_box):
    _q = search_box.value.strip()
    if _q:
        _sc = network.widget._sidecar_store
        _has = (
            _sc is not None
            and _sc.query_where(
                "record_summary ILIKE ?",
                params=[f"%{_q}%"],
                columns=["row_id"],
                limit=1,
            ).num_rows
            > 0
        )
        if _has:
            _cnt = network.widget.filter_by_sql("record_summary ILIKE ?", [f"%{_q}%"])
            search_status = mo.md(
                f"**Active DuckDB `row_id` Filter:** `{_cnt:,}` matching physicists for `{_q}` *(unmatched context dimmed to 10%)*"
            )
        else:
            network.widget.filter_by_sql(None)
            search_status = mo.callout(
                mo.md(
                    f"**0 physicists matched `{_q}`** — try `Uchida`, `Stanley`, `MacDonald`, `Parisi`, `Sachdev`, `Scheffler`, or `Beenakker`."
                ),
                kind="warn",
            )
    else:
        network.widget.filter_by_sql(None)
        search_status = mo.md(
            "*Click any physicist disc to isolate their complete 1-hop collaboration network at 180 FPS (click another dimmed hub to hop in 1 click, or click empty space to restore).*"
        )
    return (search_status,)


@app.cell
def _(
    color_radio,
    focus_radio,
    layout_radio,
    links_checkbox,
    mo,
    net_summary,
    network,
    reset_btn,
    search_box,
    search_status,
    shape_radio,
    theme_radio,
    zoom_ego_btn,
):
    _val = network.value
    _clicked = _val.get("clicked_row")
    _sel_sql = _val.get("selection_sql") or ""

    if _clicked:
        _rid = _clicked.get("rowId")
        _sc = network.widget._sidecar_store
        _hub = _sc.lookup_row(int(_rid)) if (_sc is not None and _rid is not None) else {}
        _nbr_tbl = network.widget.query_clicked_neighbors()
        _nbr_rows: list[dict[str, object]] = []
        if _nbr_tbl is not None and _nbr_tbl.num_rows > 0:
            for _r in _nbr_tbl.to_pylist():
                _nbr_rows.append(
                    {
                        "co_author": _r.get("author_name", ""),
                        "collab_weight": round(float(_r.get("weight") or 0.0), 3),
                        "degree": int(round(float(_r.get("degree") or 0.0))),
                        "strength": round(float(_r.get("collab_strength") or 0.0), 2),
                        "community": _r.get("community", ""),
                        "row_id": _r.get("target_row_id"),
                    }
                )
        _author_title = _hub.get(
            "author_name", _clicked.get("attributes", {}).get("author_name", f"#{_rid}")
        )
        _comm_title = _hub.get(
            "community", _clicked.get("attributes", {}).get("community", "n/a")
        )
        _deg_val = int(round(float(_hub.get("degree") or len(_nbr_rows))))
        _str_val = float(_hub.get("collab_strength") or 0.0)
        inspector_panel = mo.vstack(
            [
                mo.md(
                    f"### `{_author_title}` — `{len(_nbr_rows)}` Direct arXiv Co-Authors\n"
                    f"**Community:** `{_comm_title}` · **Degree:** `{_deg_val}` · "
                    f"**Harmonic Strength:** `{_str_val:.2f}`"
                ),
                mo.ui.table(_nbr_rows, pagination=True, page_size=12),
            ]
        )
    else:
        inspector_panel = mo.md(
            "### 1-Hop Collaboration Subgraph Inspector\n"
            "*Click any physicist node on the network to isolate their 1-hop co-authorship neighborhood, pop collaborator callout pills, and list their exact harmonic collaboration weights (`M. E. J. Newman, PNAS 2001`).*"
        )

    if _sel_sql and not _clicked:
        _sel_tbl = network.widget.query_selected(
            columns=[
                "row_id",
                "author_name",
                "degree",
                "collab_strength",
                "community",
            ],
            limit=250,
        )
        selection_panel = mo.vstack(
            [
                mo.md(
                    f"### Brush / Lasso Community Selection (`{_sel_tbl.num_rows}` preview authors)\n"
                    f"**Server-Validated DuckDB SQL:** `{_sel_sql}`"
                ),
                mo.ui.table(_sel_tbl.to_pylist(), pagination=True, page_size=8),
            ]
        )
    else:
        selection_panel = mo.md(
            f"**Dataset Citation:** *{net_summary['citation']}* — `{int(net_summary['num_nodes']):,}` named condensed-matter physicists, `{int(net_summary['num_edges']):,}` weighted co-authorship links."
        )

    header = mo.md(
        f"## Deepgraph — {net_summary['title']}\n"
        f"Rendering **`{int(net_summary['num_nodes']):,}`** named physicists and **`{int(net_summary['num_edges']):,}`** curved gradient co-authorship links (`layer='below'`, `pointShape='disc'`, `egoFocusMode='isolate'`, collision-culled `LabelOverlay`) on pure WebGPU. "
        f"*The 24 groups are computed from who co-authored papers together (named after each group's two most-connected authors), not official arXiv subject fields.*"
    )
    style_bar = mo.hstack(
        [theme_radio, shape_radio, focus_radio],
        justify="start",
        gap=1.5,
        wrap=True,
    )
    top_controls = mo.vstack(
        [
            mo.hstack([layout_radio, links_checkbox], justify="space-between", align="center"),
            color_radio,
            style_bar,
        ]
    )
    search_row = mo.hstack(
        [search_box, zoom_ego_btn, reset_btn],
        widths=[3.0, 1.35, 0.85],
        align="end",
    )
    page_view = mo.vstack(
        [
            header,
            top_controls,
            search_row,
            search_status,
            mo.hstack([network, inspector_panel], widths=[1.38, 1.0], align="start"),
            selection_panel,
        ]
    )
    page_view
    return header, inspector_panel, page_view, search_row, selection_panel, top_controls


if __name__ == "__main__":
    app.run()
