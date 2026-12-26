# Deepgraph Engineering, Research & Audit Logs (`logs/`)

Institutional context, architecture decisions, read-only audits, implementation plans, and post-execution walkthroughs for **Deepgraph (`deepgraph`)** are tracked here in Git while binary/runtime drill artifacts and pre-revival raw transcripts (`logs/old/`, `logs/oct/`, `logs/assets/`) stay gitignored.

Cross-repository revival logs covering both `arrowtiles` and `deepgraph` (`2026-11-19_01` through `2026-11-21_08`) are archived in the sibling [`arrowtiles/logs/`](https://github.com/kai-erlenbusch/arrowtiles/tree/main/logs) index; standalone `deepgraph` logs are indexed chronologically below.

---

## 1. File Naming Convention

```text
YYYY-MM-DD_<seq>_<TYPE>_<scope>_<topic-slug>.md
```

- `YYYY-MM-DD`: ISO-8601 date.
- `<seq>`: Two-digit daily sequence (`01`, `02`, ...) ordered chronologically within that date.
- `<TYPE>`: Controlled uppercase enum: `RESEARCH` | `AUDIT` | `PLAN` | `ADR` | `WALKTHROUGH`.
- `<scope>`: Lowercase target slice (e.g., `all`, `viewer`, `shaders`, `picking`, `packaging`, `graph`).
- `<topic-slug>`: Concise 3–6 word `kebab-case` summary (no spaces).

---

## 2. Mandatory YAML Frontmatter Header

Prepend every `logs/YYYY-MM-DD_*.md` file with:

```yaml
---
log_id: YYYY-MM-DD_01
date: YYYY-MM-DD
type: RESEARCH | AUDIT | PLAN | ADR | WALKTHROUGH
status: draft | pending-approval | approved | executed | superseded
scope: [all]
source_artifact: <original_artifact_filename_if_exported>
conversation_id: <agent_conversation_uuid_if_applicable>
---
```

---

## 3. Chronological Log Index

| Date & Seq | Type | Scope | File | Summary |
| :--- | :---: | :---: | :--- | :--- |
| `2026-11-22_01` | `PLAN` | `all` | [`2026-11-22_01_PLAN_all_repo-cleanup-and-documentation.md`](2026-11-22_01_PLAN_all_repo-cleanup-and-documentation.md) | Two-phase pre-release plan covering dead-file & disk cleanup, chronological `logs/` bootstrap, CI alignment, `AGENTS.md`, and `v0.1.0` documentation overhaul across `deepgraph` and `arrowtiles`. |
| `2026-11-22_02` | `WALKTHROUGH` | `all` | [`2026-11-22_02_WALKTHROUGH_all_repo-cleanup-and-documentation.md`](2026-11-22_02_WALKTHROUGH_all_repo-cleanup-and-documentation.md) | Executed Phase A & B repo cleanup (~32.5 GB disk reclaimed, `logs/` & CI aligned) and `v0.1.0` `AGENTS.md` + `README.md` overhaul (`53 passed` pytest, `3 passed` Intel-iGPU E2E). |
| `2026-11-22_03` | `WALKTHROUGH` | `all` | [`2026-11-22_03_WALKTHROUGH_all_stage-2a-github-renames-ci-and-duckdb2.md`](2026-11-22_03_WALKTHROUGH_all_stage-2a-github-renames-ci-and-duckdb2.md) | Completed `D12c` Stage 2a GitHub renames (`arrowtiles` + `deepgraph`), 5-OS `abi3` wheel/sdist dry-run, `pmtiles` crate pruning, and DuckDB `2.0.1` canonical `NULL`-slot IPC determinism fix (`53 passed`, `0` warnings). |
| `2026-11-22_04` | `ADR` | `all` | [`2026-11-22_04_ADR_all_d12b-split-licensing-cc-by-nc-and-apache2.md`](2026-11-22_04_ADR_all_d12b-split-licensing-cc-by-nc-and-apache2.md) | Amended `D12b` to split ecosystem licensing (`arrowtiles` = `Apache-2.0`, `deepgraph` = `CC-BY-NC-4.0` + commercial license via `erlenbusch@uchicago.edu`, copyright Kai Erlenbusch). |
| `2026-11-22_05` | `WALKTHROUGH` | `all` | [`2026-11-22_05_WALKTHROUGH_all_stage-2b-v0-1-0-public-release.md`](2026-11-22_05_WALKTHROUGH_all_stage-2b-v0-1-0-public-release.md) | Published `arrowtiles` `0.1.0` (`Apache-2.0`, 5 `cp39-abi3` wheels + `sdist`) to PyPI and `deepgraph` `0.1.0` (`CC-BY-NC-4.0`, `10` files) to npm alongside tagged GitHub Releases (`v0.1.0`). |
| `2026-11-23_01` | `RESEARCH` | `all` | [`2026-11-23_01_RESEARCH_all_apple-embedding-atlas-architectural-review.md`](2026-11-23_01_RESEARCH_all_apple-embedding-atlas-architectural-review.md) | Deep architectural review of `apple/embedding-atlas` (`arXiv:2505.06386`, `2504.07285`, `2607.08746`): confirmed `deepgraph`'s `300×` scale & GPU-edge moat and extracted 8 clean-room `v0.2` takeaways (offline watershed/`c-TF-IDF` `metadata.labels`, Deriche IIR KDE + Sobel contours, `in_degree_kcore`, `narwhals`/`anywidget`). |
| `2026-11-23_02` | `AUDIT` | `all` | [`2026-11-23_02_AUDIT_all_post-v0-1-0-audit-verification-and-mosaic-roadmap.md`](2026-11-23_02_AUDIT_all_post-v0-1-0-audit-verification-and-mosaic-roadmap.md) | Live empirical verification of the 25-finding post-`v0.1.0` audit (`23/25` reproduced, `2` corrected on `65 KB` PyPI `sdist` & native PMTiles `2^41` round-trip, narrow-span `Float64` promoted to `P1`) + unified `v0.1.1 → 1.35B Stress Test → pydeepgraph/Marimo/Mosaic → v0.2` roadmap. |
| `2026-11-23_03` | `PLAN` | `all` | [`2026-11-23_03_PLAN_all_step1-v011-and-step2-crucible.md`](2026-11-23_03_PLAN_all_step1-v011-and-step2-crucible.md) | Approved amended Step 1 (`v0.1.1` hardening incorporating all 16 technical review fixes) & Step 2 (`1.35B` Gaia hardware crucible & dual-GPU/WAN benchmark) execution plan. |
| `2026-11-23_04` | `WALKTHROUGH` | `all` | [`2026-11-23_04_WALKTHROUGH_all_v011-hardening-and-1-35b-crucible.md`](2026-11-23_04_WALKTHROUGH_all_v011-hardening-and-1-35b-crucible.md) | Completed `v0.1.1` hardening (`67 passed` pytest, `10 passed` Node unit, Flechette `51.00 kB` gz + Blob `standalone.js`, `3,840`-ticket optical flux gate) and `1,348,176,623`-star Gaia DR3 crucible (`31.81 GiB`, `485.95s` validate, `0.69–0.73s` WAN TTFF, `174.8–178.9 FPS` up to `7.22M` stars, `0.0000%` shimmer on Intel `xe-lpg` & RTX 5090). |
| `2026-11-24_01` | `PLAN` | `all` | [`2026-11-24_01_PLAN_all_step3-pydeepgraph-mosaic-and-ego-arcs.md`](2026-11-24_01_PLAN_all_step3-pydeepgraph-mosaic-and-ego-arcs.md) | Approved gated Step 3A (`deepgraph@0.1.2`: `@binding(10,11)` GPU brush/lasso/cross-filter, 2-pass `unselectedOpacity`, `100k` instanced Bézier `EdgeOverlay`, optional `deepgraph/mosaic` subpath) & Step 3B (`pydeepgraph==0.1.0` + Marimo reactive workflows) implementation plan. |
| `2026-11-24_02` | `WALKTHROUGH` | `all` | [`2026-11-24_02_WALKTHROUGH_all_step3a-v012-filter-mosaic-and-ego-arcs.md`](2026-11-24_02_WALKTHROUGH_all_step3a-v012-filter-mosaic-and-ego-arcs.md) | Completed Step 3A (`deepgraph@0.1.2`) and paused at Review Gate: `0`-storage-buffer `@binding(10,11)` GPU filter/brush/spotlight/lasso, 2-pass context dim, `100k` Bézier `EdgeOverlay`, and `deepgraph/mosaic` (`19/19` unit, `6/6` Intel `xe-lpg` E2E, `0.0000%` shimmer, `0 B` leaked). |
| `2026-11-24_03` | `WALKTHROUGH` | `all` | [`2026-11-24_03_WALKTHROUGH_all_step3b-pydeepgraph-and-marimo-showcase.md`](2026-11-24_03_WALKTHROUGH_all_step3b-pydeepgraph-and-marimo-showcase.md) | Completed & Goldfish-hardened Step 3B (`pydeepgraph==0.1.0` + `deepgraph@0.1.2`): `228.60 kB` gz `widget.js` ESM, reader-refcounted `mmap` HTTP `206` + `<= 512 KiB` `CommRangeSource`, server-validated `selection_sql`, `HUGEINT` hash sum, and `2.84M` LMSys 10-NN + Gaia `1.35B` Marimo showcases (`20/20` Node unit, `12/12` pytest, `7/7` Intel `xe-lpg` WebGPU E2E). |
| `2026-11-25_01` | `PLAN` | `graph` | [`2026-11-25_01_PLAN_graph_v013-horizon1-graph-polish.md`](2026-11-25_01_PLAN_graph_v013-horizon1-graph-polish.md) | Approved amended Horizon 1 (`deepgraph@0.1.3` + `pydeepgraph==0.1.0`) plan: 3-slot 34-vert `EdgeOverlay`, `@binding(1)` filter uniforms, 64-slot neighbor rings + click-to-hop, multi-RG Parquet CSR + `DGE1` binary `static_edges`, and LMSYS multi-turn + `UMAP <-> NCVis` tear showcase. |
| `2026-11-25_02` | `WALKTHROUGH` | `graph` | [`2026-11-25_02_WALKTHROUGH_graph_v013-horizon1-graph-polish.md`](2026-11-25_02_WALKTHROUGH_graph_v013-horizon1-graph-polish.md) | Completed & Goldfish-hardened Horizon 1 (`deepgraph@0.1.3` + `pydeepgraph==0.1.0`): 3-slot 34-vert `EdgeOverlay`, `@binding(1)` 180 FPS edge cross-filtering, `0.86–1.18 ms` `2.84M`-row Parquet CSR hover reads, chunked `DGE1` `static_edges`, and LMSYS multi-turn + `UMAP <-> NCVis` showcase (`24/24` Node unit, `15/15` pytest, `7/7` Intel `xe-lpg` WebGPU E2E, `0 MiB` on RTX 5090). |
| `2026-12-23_01` | `PLAN` | `engine` | [`2026-12-23_01_PLAN_engine_priority1-pure-data-agnostic-engine-split.md`](2026-12-23_01_PLAN_engine_priority1-pure-data-agnostic-engine-split.md) | Approved EGM-hardened Priority 1 4-commit plan (`0.2.0` API): LMSys/straddling-`30` guards + `GPUTexture` tracking, surgical `LightField` removal, `RenderLoop`/DPI stale-frame fixes, and 100% data-agnostic engine split + real-columns-only `apps/gaia/`. |
| `2026-12-23_02` | `WALKTHROUGH` | `engine` | [`2026-12-23_02_WALKTHROUGH_engine_priority1-pure-data-agnostic-engine-split.md`](2026-12-23_02_WALKTHROUGH_engine_priority1-pure-data-agnostic-engine-split.md) | Executed Priority 1 + 1.1 pure data-agnostic `0.2.0` engine split (`8efda8f`..`c94b252`): `0` domain/numeric leaks in `src/`, `dist/index.js` at `77.12 kB` gz, neutral `'optical'` defaults + `OpticalToneMapping`/`ZoomRevealConfig`, persistent extra-column filters on axis flips, idempotent `setEncoding(getEncoding())`, real-columns `apps/gaia/`, and `25k` real-cluster LMSys baseline (`29/29` unit, `15/15` pytest, `12/12` Intel `xe-lpg` E2E + live `1.35B` Gaia/`2.84M` LMSys). |
| `2026-12-25_01` | `PLAN` | `graph` | [`2026-12-25_01_PLAN_graph_priority2-network-and-scatter-aesthetics.md`](2026-12-25_01_PLAN_graph_priority2-network-and-scatter-aesthetics.md) | Approved EGM-hardened Priority 2 5-commit plan (`0.2.0` network & scatter aesthetics): center-dominant 1px SDF `'disc'` nodes + `backgroundColor` themes, `'auto' \| 'below' \| 'above'` 0-texture edge layering + 48B gradient packing, worker dual-filter 1-hop `'isolate'` focus + $O(1)$ clique dimming, 0-mutation `LabelOverlay`, and real named arXiv co-authorship showcase. |
| `2026-12-25_02` | `WALKTHROUGH` | `graph` | [`2026-12-25_02_WALKTHROUGH_graph_priority2-network-and-scatter-aesthetics.md`](2026-12-25_02_WALKTHROUGH_graph_priority2-network-and-scatter-aesthetics.md) | Executed Priority 2 (`4998920`..`1ab015d`, `deepgraph@0.2.0` + `pydeepgraph==0.2.0`): 1px SDF `'disc'` nodes + `backgroundColor` themes, 0-texture `'below'` edge layering + 48B endpoint gradients, worker dual-filter 1-hop `'isolate'` focus + $O(1)$ clique dimming + 1-click hop, 0-mutation `LabelOverlay`, and named `16,726`-physicist arXiv network + empirical `c-TF-IDF` LMSys showcases (`34/34` unit, `16/16` pytest, `13/13` Intel `xe-lpg` E2E, `0 MiB` on RTX 5090). |
| `2026-12-25_03` | `WALKTHROUGH` | `graph` | [`2026-12-25_03_WALKTHROUGH_graph_priority2-1-polish-and-disc-budget.md`](2026-12-25_03_WALKTHROUGH_graph_priority2-1-polish-and-disc-budget.md) | Executed 8-commit Priority 2.1 polish (`2af4cf0`..`bd63f58`): separate user/focus `32 KiB` row masks, serialized 2-counter worker filter queue (`11/11` orderings), cohesive `1,187`-group arXiv outer rings (`0.35%` median link length), `12M`-pixel smooth `'disc'` budget (`25.9 ms/frame` on Intel `xe-lpg`), full-radius dimmed-disc click hops, worker-compiled `64 B`/tile active-category bitset & multi-tile `Type.Dictionary` remapping in filter-aware `LabelOverlay`, decoupled `hoverEdgeStyle` + LMSys `'isolate'` focus toggle, flat-table `set_labels` attributes, and calmer `0x8a94a6`/`0.40` static edges + opt-in `lengthFade` (`38/38` unit, `18/18` pytest, `20/20` E2E, `2/2` heavy VRAM, `23/23` Gaia SHA-256 identical). |
| `2026-12-25_04` | `WALKTHROUGH` | `graph` | [`2026-12-25_04_WALKTHROUGH_graph_priority2-1-1-final-pre-release-fixes.md`](2026-12-25_04_WALKTHROUGH_graph_priority2-1-1-final-pre-release-fixes.md) | Executed 2-commit Priority 2.1.1 final pre-release pass (`34eec98`..`a390bdb`): `280 ms` wall-clock exact-target `'disc'` settling (`0%` stop band, `0` idle draws over 3s, empty-region & axis-domain cache invalidation) + unbound/empty-key filter-column guards + `408 KiB` raw / `98 KiB` gzip ceiling, `LabelOverlay` `kind: 'cluster'` missing-column skip & `spec.kind !== 'cluster'` numeric-ID guard, `Math.min` mild-fade focus clamp, fresh `pydeepgraph==0.2.0` dist + SHA-256 parity test, and `v0.2.0` API notes (`41/41` unit, `18/18` pytest, `22/22` E2E, `2/2` heavy VRAM, `0 MiB` on RTX 5090). |
| `2026-12-26_01` | `WALKTHROUGH` | `all` | [`2026-12-26_01_WALKTHROUGH_all_v020-main-merge-smooth-views-and-keep-columns.md`](2026-12-26_01_WALKTHROUGH_all_v020-main-merge-smooth-views-and-keep-columns.md) | Fast-forwarded local `main` to `engine-app-split` (`a390bdb`) and landed the 2 pre-`0.2.0` view-switching commits (`05d4837`..`HEAD`): smooth mid-flight axis reversal / `<= 250 ms` third-view settle (`0` jumps across `871` stepped switches, `24/24` `pickAt` parity, pre-cull handover & drawn-axis brush/Mosaic alignment) + schema-validated `keepColumns` & `512 MiB` GPU byte budget (`0` downloads across Gaia views/filters, `12/12` `0`-pixel parity across 4 views + 8 deep-sky landmarks, `~97 kB` badge, `44/44` unit, `18/18` pytest, `26/26` E2E, `3/3` heavy VRAM, `0 MiB` on RTX 5090; paused at Release Gate). |
