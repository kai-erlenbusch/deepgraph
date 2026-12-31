---
log_id: 2026-12-30_04
date: 2026-12-30
type: WALKTHROUGH
status: executed
scope: [viewer]
source_artifact: 2026-12-30_09_AUDIT_deepgraph_part4-first-split-review.md
conversation_id: 08f564f2-95c1-4b5f-b446-5fb13d4d48ab
---

# Walkthrough — Part 4 Complete: Zero-Behavior-Change Modular Split (`< 3,000` Lines Across All `src/` & `v02` Specs), `@internal` / `private` Markers & Per-Block Screen-Light Truth Helper (`feat/arrowtiles-v02`)

## 1. Executive Summary

Completed **Part 4** of `2026-12-29_03_PLAN_all_trustworthy-and-good-by-default.md` on `feat/arrowtiles-v02` following `2026-12-30_09_AUDIT_deepgraph_part4-first-split-review.md` (`61f5fd5..5a82f0c`, one topic per commit, zero behavior changes in `src/`, `0` pixels changed in any reference baseline, `dist/index.js` down to **`360.7 KiB` raw / `106.72 KiB` gz** `[369,339 B / 109,286 B]`, `< 110 KiB` packed ceiling, `../duckdb-arrowtiles` untouched):

| Commit | Topic | Before → After Line Counts | Verification Highlight |
| :--- | :--- | :--- | :--- |
| `2ac5e92` | `src/workerCodec.ts` → `src/worker/*` | `5,233` → `83` barrel + `ipcUnpack.ts` (`653`), `archiveCatalog.ts` (`1,268`), `tileColumns.ts` (`741`), `rowSelection.ts` (`860`), `areaGrids.ts` (`1,727`) | `104 / 104` AST declarations character-identical (verified in `2026-12-30_09_AUDIT`). |
| `fb409f4` | `src/core/ComputeRasterizer.ts` WGSL shaders | `3,322` → `1,610` + `rasterizerShaders.ts` (`1,547`), `rasterizerAutoExposureShader.ts` (`183`) | `4 / 4` `device.createShaderModule({ code })` final WGSL strings verified SHA-256 character-identical before & after. |
| `f3f0697` | `src/lib/ViewerLayer.ts` outside helpers & visibility | `3,361` → `2,650` + `viewerHelpers.ts` (`807`) | Restored `private` on `activeLoadController`, `hoverAbortController`, `clickAbortController`; marked `51` non-public members `/** @internal */`; kept all `34` public `DeepgraphPlot` methods + `create`/`isSupported` open. |
| `11596be` | `src/PMTilesClient.ts` transport, area sync & row queries | `4,606` → `2,876` + `src/pmtiles/rangeTransport.ts` (`482`), `areaGridSync.ts` (`818`), `rowQueryAndFilter.ts` (`663`) | Restored `private` on `onTileLoaded` and `isAreaRpcInFlight`; marked `72` internal members `/** @internal */`; reduced `dist/index.js` to `106.72 KiB` gz. |
| `101cbaa` | `AGENTS.md` layout & Zero Demo Leakage boundary | Updated Section 3 source tree & Mandatory Library Boundary #1 | Automated check across all `34` library files in `src/`: `0` demo/Gaia leakage, `0` runtime import cycles. |
| `5a82f0c` | `tests/arrowtiles-v02.spec.ts` topic split + screen-block light helper | Deleted `11,177`-line monolith → `5` topic specs (`2,012`..`2,736` lines) + `v02E2eHelpers.ts` + `screenBlockLight.ts` | All `13` existing tests preserved character-for-character + new `11`-step `20 × 20 px` block-light truth test across two ordinary tables (`shop_sales` & `regional_cities`). |

---

## 2. `createShaderModule` SHA-256 Identity Proof (`fb409f4`)

Captured every `GPUDevice.createShaderModule({ code })` call in WebGPU before (`2ac5e92`) and after (`fb409f4`) extracting `src/core/rasterizerShaders.ts` and `src/core/rasterizerAutoExposureShader.ts`:

- `#0 ComputeRasterizer_ComputeShader` (`45,597` chars): `c41c6d0b514938e3d40cd8147ec086774570e93332bd3c31438796d39ac0e784` (identical)
- `#1 ComputeRasterizer_ResolveShader` (`16,024` chars): `0500c842dd0e0653f0fde2bc8b364c0219a326d5b037b275dc3682f6842b8006` (identical)
- `#2 ComputeRasterizer_AreaShader` (`13,353` chars): `3cdfbb9d90fbd60bbdea4df8d51bfcea8a8bb5769882fa5246df921368918256` (identical)
- `#3 AutoExposure_4PassCompute` (`6,266` chars): `296be58053d239e100fb25edccb6421118ab189f14e6ea224b4af74ed32f2357` (identical)

---

## 3. Shared Screen-Block Light vs. Ground-Truth Counts (`5a82f0c`)

Added [`tests/helpers/screenBlockLight.ts`](../tests/helpers/screenBlockLight.ts) (`readScreenBlockLight`, `compareScreenBlockLightAgainstTruth`, `measureScreenBlockLightAgainstTruth`), which maps GPU `accumBuffer` (`4 × u32` linear-flux `Mode 0`) and exact RTC-projected table rows across every `20 × 20 px` block of the `960 × 640` canvas (`1,536` blocks, including empty background blocks):

- **Ordinary Table 1 — `shop_sales` (`320,000` rows, `85,010` [`26.6%`] loaded at default overview, `7` chained actions in `tests/v02-default-look.spec.ts`):**
  1. Zero-config overview (`count = 1`, `exact`): `relTotalError = 0.068%`, `misplacedLightFraction = 1.15%` (`< 3%`)
  2. Row range filter (`items` `1..3`, `estimate`): `relTotalError = 0.283%`, `misplacedLightFraction = 1.56%` (`< 3%`)
  3. Combined category + range filter (`Electronics | Home` + `items` `1..3`, `estimate`): `relTotalError = 0.165%`, `misplacedLightFraction = 2.52%` (`< 3%`)
  4. Clear filter + unsummarized numeric weight (`size: 'items'`, `estimate`): `relTotalError = 0.112%`, `misplacedLightFraction = 2.76%` (`< 3%`)
  5. Summarized nullable numeric weight (`size: 'revenue'`, ~8% `NULL`s, `exact`): `relTotalError = 0.056%`, `misplacedLightFraction = 2.71%` (`< 3%`)
  6. `2.5×` zoom + row range filter (`estimate`): `relTotalError = 0.005%`, `misplacedLightFraction = 0.28%` (`< 3%`)
  7. Clear filter + `size: null` + `fitView()` round-trip (`exact`): `relTotalError = 0.068%`, `misplacedLightFraction = 1.15%` (`0.000%` drift from Step 1)
- **Ordinary Table 2 — `regional_cities` (`200,000` rows across 8 city cores + suburbs + rural towns, `70,860` [`35.4%`] loaded, `4` chained actions):**
  1. Zero-config overview (`count = 1`, `exact`): `relTotalError = 0.268%`, `misplacedLightFraction = 1.40%` (`< 3%`)
  2. `North + East` region filter (`estimate`): `relTotalError = 0.420%`, `misplacedLightFraction = 1.91%` (`< 3%`)
  3. Unsummarized `households` weight (`estimate`): `relTotalError = 0.064%`, `misplacedLightFraction = 2.23%` (`< 3%`)
  4. `2.4×` zoom with unsummarized `households` (`estimate`): `relTotalError = 0.007%`, `misplacedLightFraction = 0.52%` (`< 3%`)

---

## 4. Verification Matrix & Deferred Post-Part-4 Bug Note

- `npm run typecheck`: **PASS**
- `npm run build:lib` + `npm run build:widget` + `npm run build:demo`: **PASS** (`dist/index.js` = `360.7 KiB` raw / **`106.72 KiB` gz** `[369,339 B / 109,286 B]`, `< 110.0 KiB` ceiling; `dist/standalone.js` = `920.2 KiB`; `widget.js` = `944.8 KiB`, `0` external imports)
- `npm run verify:types`: **PASS** (`bundler` + `nodenext` + consumer `vite build`)
- `npm run test:unit`: **PASS (`83 / 83`)**
- `python -m build` + `pytest python/tests -W error`: **PASS (`18 / 18`)**
- `marimo check` (`marimo_lmsys_mosaic.py`, `marimo_research_network.py`, `marimo_gaia_1_35b.py`): **PASS (`3 / 3`)**
- `npm run test:e2e` (`15` spec files incl. all `5` `tests/v02-*.spec.ts` files & `reference-images.spec.ts`) + standalone `Step 2A.1 Hardening Proof`: **PASS (`42 / 42`, `0` pixel diffs)**
- `npm run test:e2e:heavy` (`1.35B` `gaia_full.arrowtiles` Gates 1–6): **PASS (`3 / 3`, `0` pixel diffs across all 4 Gaia views & 8 landmarks, `liveDevices: 0, liveBytes: 0`)**
- Discrete NVIDIA RTX 5090 VRAM: **`0 MiB`** (Playwright verified on Intel `xe-lpg` iGPU)

> [!NOTE]
> **Deferred Post-Part-4 Item (Recorded per `2026-12-30_09_AUDIT`, Unmodified in Part 4):**
> After setting `detailOffset: -2` together with another state change, the first new rendered frame can briefly show `21%` to `53%` too little light while `plot.getDensityInfo()` already reports the settled final state (reproduces identically on pre-Part-4 `8d28320`; intentionally untouched during Part 4's zero-behavior-change refactor so it can be fixed cleanly in its own dedicated commit if desired before Part 5 release).
