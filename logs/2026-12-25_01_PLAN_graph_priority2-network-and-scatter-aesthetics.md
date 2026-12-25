---
log_id: 2026-12-25_01
date: 2026-12-25
type: PLAN
status: executed
scope: [graph, shaders, viewer, pydeepgraph]
source_artifact: priority2_network_and_scatter_aesthetics_plan.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Priority 2: Network & Scatterplot Visual Aesthetics (`deepgraph@0.2.0`)

## Goal Description

Elevate `deepgraph` (`0.2.0`) into a first-class **network-based and embedding scatterplot engine** with visual clarity and interactive graph drilldown on par with **`cosmos.gl`** (*Knowledge Network*), **Cosmograph** (*Silk Road* & *Model Atlas*), and **Nomic / Apple Embedding Atlas** (*Landscape of Biomedical Research*)—while preserving `100%` data-agnostic `src/` isolation (`AGENTS.md` §3), `0.0000%` stationary shimmer, `<= 8` storage buffers per shader stage, `0 B` extra full-screen `GPUTexture` allocations, `0` main-thread $O(N)$ data loops, and `100%` clean-room copyright ownership (`AGENTS.md` §2).

> [!NOTE]
> **EGM Parallel Audit Integrated (`egm-zoom-out`, `egm-codebase-details`, `egm-implementation-readiness`):**
> All findings from the 3-agent EGM audit were folded into this approved specification:
> - `EdgeStyleOptions.layer` defaults to **`'auto'`** (`'below'` for `Mode 1` `'disc'` plots; `'above'` for `mean_field`, `'soft'` density, and `'optical'` views so opaque `Mode 2` fields never bury edges), and speculative `blendMode: 'additive'` was cut (YAGNI).
> - `'disc'` mode uses **center-dominant flat-opaque weights** (`wC = 8u..4u` interior where `cov = clamp(count, 0, 1) === 1.0`, plus `1u..3u` 4-step SDF AA rim on both categorical and numeric points, capped at `20 CSS px` diameter) so isolated discs stay `100%` flat-solid while overlapping disc cores dominate neighbor rims without muddy 50/50 Venn lenses or GPU warp stalls.
> - `egoFocusMode: 'isolate'` runs via **dual worker-side filter slots** (`userFilter` + `egoFilter` inside `pmtiles.worker.ts`, `0 B` main-thread retention), **$O(1)$ uniform static-edge dimming** (eliminating 2-hop clique bleed and `100k`-edge repacks on click), and **two-tier containment-aware `atomicMin` picking** (`+2048u` dimmed distance tier).
> - `LabelOverlay` mounts inside an internal `0×0` `position: relative` anchor child (`0` mutations to `container.style`), frustum-culls off-screen anchors, clamps edge pills *before* AABB intersection testing, and culls non-spatial chart labels lacking axis attributes.
> - Commit 5 uses a **real named arXiv physics co-authorship dataset** (Mark Newman's public arXiv Condensed-Matter & Network Science collaboration catalog with real author names, collaboration weights, and research subfields bundled as a `< 450 KiB` offline Parquet fixture + sparse $O(E + N)$ spectral/grid-ForceAtlas2 layout in `< 1.5 s`, `< 40 MiB` RAM).

---

## Atomic Execution Commits

1. **Commit 1 — Center-Dominant SDF Circular Node Discs (`pointShape: 'disc'`), Canvas Background Themes (`backgroundColor`) & Containment-Aware Hub Picking:**
   - `PointShape = 'soft' | 'disc'`, `backgroundColor?: number | string | null` with idempotent sRGB luminance auto-derivation when `lightBackground` is omitted.
   - `400 B` 16-byte-aligned `PaletteUniforms` (`bgColor: vec4<f32>`), `<= 20 CSS px` `'disc'` ceiling, 4-step SDF AA rim (`wRgb = w` for categorical `'disc'`), flat-opaque interior on dark & paper-light backgrounds, and containment-aware `PickingLayer` hit scoring.
2. **Commit 2 — `EdgeOverlay` `'auto' | 'below' | 'above'` Layering, Zero-Texture Premultiplied Compositing & 48-Byte Endpoint-Gradient Coloring:**
   - `EdgeLayerPlacement = 'auto' | 'below' | 'above'` (`'auto'` default) and `EdgeColorMode = 'uniform' | 'source' | 'target' | 'gradient'` (`'uniform'` default).
   - 5th optional `beforeForegroundPass` callback on `ComputeRasterizer.render(...)` + `Mode 2` branch in `fs_fg_overlay`; `48 B` `u32[11]` `HAS_DST_COLOR_GRADIENT` (`bit 7`) + BGR `dstRgb24` (`bits 8..31`) preserved across `patchLayerNonGeoFlags`, with 1D-RTO `colOrigins` parity.
3. **Commit 3 — Cosmograph-Style 1-Hop `'isolate'` Subgraph Focus, Worker Dual-Filter Slots, $O(1)$ Static-Edge Dimming & White-Gap Hub Ring:**
   - `EgoFocusMode = 'arcs' | 'isolate'` (`'arcs'` default), `focusUnselectedOpacity` (`0.12` default), worker `set_ego_rowid_filter`, $O(1)$ `staticLayer` focus dimming, two-tier `+2048u` `PickingLayer` click hopping, two-band white-gap halo ring in `HighlightOverlay`, and 4-path `max_neighbors_override` in `pydeepgraph`.
4. **Commit 4 — Zero-Mutation Collision-Culled Dark-Pill Label Overlay (`LabelOverlay.ts`, `plot.setLabels`, & `pydeepgraph`):**
   - `LabelSpec` + `LabelStyleOptions`, `0×0` `position: relative` internal anchor (`0` mutations to `container.style`), pure headless-testable `cullScreenSpaceLabels` pre-clamped AABB culler, 2-second axis transition & chart-attribute culling, and `pydeepgraph` `set_labels(...)`.
5. **Commit 5 — Real Named arXiv Co-Authorship Network Showcase (`marimo_research_network.py`), LMSys Atlas Upgrade & Docs:**
   - Offline-bundled real named arXiv co-authorship Parquet fixture + fast sparse spectral/grid-ForceAtlas2 builder into `.arrowtiles` + bidirectional CSR Parquet + undirected static edges (`directed: false`), upgraded `marimo_lmsys_mosaic.py` with 28-cluster centroid pills + slate/paper & disc/soft controls, and `0.2.0` docs + new `tests/network-aesthetics.spec.ts` E2E proofs.
