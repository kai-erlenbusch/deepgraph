---
log_id: 2026-12-31_01
date: 2026-12-31
type: WALKTHROUGH
status: executed
scope: [all]
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough — Part 5 Release Preparation (`deepgraph@0.3.0` & `pydeepgraph==0.3.0`) and Goldfish Pre-Release Audit

Completes local Part 5 release preparation (`arrowtiles/logs/2026-12-29_03_PLAN_all_trustworthy-and-good-by-default.md` §Part 5) for **`deepgraph@0.3.0`** (npm) and **`pydeepgraph==0.3.0`** (PyPI) on branch `feat/arrowtiles-v02`, paused at the Release Gate before any merge, tag, push, or publish while sibling `arrowtiles` prepares `0.2.0`.

---

## 1. Release Preparation Changes

1. **`pydeepgraph` Default `.arrowtiles 0.2` Ingest & Cache Isolation (`python/pydeepgraph/_ingest.py`, `python/pydeepgraph/widget.py`):**
   - Updated `resolve_dataset_input(...)` and `DeepgraphWidget` / `dg.plot(...)` to build `.arrowtiles` **`"0.2"`** archives with **`area="auto"`** (`32×32` row counts + up to 16 numeric column sums and `"groups"` category counts) by default when ingesting DataFrames, Arrow Tables, DuckDB relations, or Parquet files.
   - Keyed the 24-hex SHA-256 `pydeepgraph_cache` filename (`dg_<digest>.arrowtiles`) on `"spec": format_version` and `"area": resolved_area` (for `!= "0.1"`), ensuring `0.2` cache files never collide with existing `0.1` cache files or `area="none"` builds.
   - Added a fast `RuntimeError` guard if `format_version="0.2"` is requested in an environment with an outdated `arrowtiles < 0.2.0` package lacking `format_version`.
   - Verified in `test_d7a_cold_text_autodrop_and_sidecar_retention` (`python/tests/test_pydeepgraph.py`) across `resolve_dataset_input` and `dg.plot(...)`.

2. **Version Bumps (`0.3.0`) & Rebuilt Bundles:**
   - Bumped `package.json` and `package-lock.json` to **`0.3.0`** (`deepgraph-0.3.0.tgz`: `601.6 kB` packed, `12` files; `dist/index.js`: **`364.1 KiB` raw / `108.04 KiB` gz [`107.48 KiB` level-9 gz] `< 110.0 KiB`**).
   - Bumped `python/pyproject.toml` (`version = "0.3.0"`, `"arrowtiles>=0.2.0"`) and `python/pydeepgraph/__init__.py` (`__version__ = "0.3.0"`), rebuilt self-contained `python/pydeepgraph/_static/widget.js` (`949.2 KiB`, `0` external imports), and built `pydeepgraph-0.3.0-py3-none-any.whl` + `pydeepgraph-0.3.0.tar.gz`.

3. **Documentation (`README.md`, `python/README.md`, `docs/API.md`):**
   - Added the **Version Compatibility** table (`deepgraph`, `pydeepgraph`, `arrowtiles` vs `.arrowtiles 0.1` & `0.2`) and the **`.arrowtiles 0.2` Compared With Well-Ordered Parquet** section using measured `50 ms / 50 Mbit/s` HTTP/2 numbers from `arrowtiles/logs/2026-12-26_07_RESEARCH_arrowtiles_v02-against-parquet.md`.
   - Updated `docs/API.md` to `v0.3.0` (`15` fast Playwright E2E specs) and extended `scripts/verify_consumer_dts.mjs` to typecheck external consumer usage of `DensityInfo`, `DensityAccuracy`, `DensityReason`, `plot.getDensityInfo()`, and `plot.on('density', ...)`.

4. **`logs/` Privacy Scrub & Zero-Context Goldfish Pre-Release Audit (`AGENTS.md §5`):**
   - Scrubbed all 8 local workstation artifact paths from `logs/2026-12-27_01`, `2026-12-29_02`, `2026-12-30_02`, and `2026-12-30_03`, and replaced the cross-repo relative link in `logs/2026-12-30_05` (`0` local filesystem paths, usernames, tokens, or `.env` secrets anywhere in tracked files).
   - Ran an isolated fresh-context `research` subagent audit over the full `main..feat/arrowtiles-v02` diff (`0` Blockers; fixed the single Major finding by forwarding `format_version` and `area` through `DeepgraphWidget.__init__` / `_bind_data` so `HasTraits.__init__` never swallows them, plus all 3 documentation/consumer-type nits).

---

## 2. Verification & Release Gate Status

- `npm run typecheck`, `npm run build:lib`, `npm run build:widget`, `npm run verify:types`, `npm run build:demo`, `npm pack --dry-run --ignore-scripts`: **PASS**
- `npm run test:unit`: **PASS (`85 / 85`)**
- `python -m build` + `pytest python/tests -v -W error` (against `arrowtiles 0.2` builder) + `marimo check` (`3 / 3`): **PASS (`18 / 18`)**
- Live Chrome WebGPU E2E (`44 / 44` fast E2E + `1 / 1` standalone `Step 2A.1` + `3 / 3` `1.35B` heavy VRAM + `5 / 5` rebuilt `0.3.0` `library-embed` & `marimo-anywidget`): **PASS** (`0` reference-image pixel diffs, `liveDevices = 0`, `liveBytes = 0`, `0 MiB` on RTX 5090).
- **Paused at Release Gate:** No merge to `main`, no git tags, no `git push`, and no npm/PyPI publish executed.
