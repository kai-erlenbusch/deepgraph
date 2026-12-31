import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import {
  buildRegionalCitiesV02Archive,
  buildShopSalesV02Archive,
  buildV02SmallTownsDarkTableArchives,
} from './helpers/v02TestArchiveBuilder.ts';
import {
  FIXTURES_DIR,
  REPO_ROOT,
  SIBLING_ASSETS_DIR,
  allowDgpu,
  attachSameOriginRangeRouter,
  expectedPowerPref,
  inspectArchivePieces,
} from './helpers/v02E2eHelpers.ts';
import { compareScreenBlockLightAgainstTruth } from './helpers/screenBlockLight.ts';

test.describe('Part 3 & Part 4 — Default Density View, 1%..99% Quantiles & Screen-Block Light Truth', () => {
  test('Part 3 — Zero-Config Density View, Top-Tile 1%..99% Numeric Colour Range (All 5 Rules), 99.5%-Zeros Fallback, ControlsPanel Numeric Legend & Mode 2 Parity', async ({
    page,
  }, testInfo) => {
    test.setTimeout(240_000);
    const pref = testInfo.project.name.includes('discrete')
      ? 'high-performance'
      : 'low-power';

    const shopDefaultRev = buildShopSalesV02Archive(180_000, {
      maxZoom: 3,
      tileCapacity: 9_000,
      defaultColorField: 'revenue',
      includeMostlyZeroColumn: true,
      wholesaleOutlierRate: 0.004,
    });
    const shopDefaultCat = buildShopSalesV02Archive(180_000, {
      maxZoom: 3,
      tileCapacity: 9_000,
      includeMostlyZeroColumn: true,
      wholesaleOutlierRate: 0.004,
    });

    const lmsysLightPath = path.join(
      SIBLING_ASSETS_DIR,
      'v02_test_files',
      'lmsys_light.arrowtiles'
    );
    const hasLmsysLight = fs.existsSync(lmsysLightPath);

    // Inspect byte span of tile `0/0/0`'s `revenue` piece (lane 3, tileId 0) to prove `0` duplicate downloads!
    const tmpShopPath = path.join(REPO_ROOT, 'test-results', '__tmp_shop_part3_inspect.arrowtiles');
    fs.mkdirSync(path.dirname(tmpShopPath), { recursive: true });
    fs.writeFileSync(tmpShopPath, shopDefaultRev.archive);
    const shopInspected = await inspectArchivePieces(tmpShopPath);
    fs.rmSync(tmpShopPath, { force: true });
    const revTopPiece = shopInspected.pieces.find((p) => p.lane === 3 && p.tileId === 0)!;

    const rangeSrv = await attachSameOriginRangeRouter(page);
    const urlShopRev = rangeSrv.registerBuffer('shop_part3_rev.arrowtiles', shopDefaultRev.archive);
    const urlShopCat = rangeSrv.registerBuffer('shop_part3_cat.arrowtiles', shopDefaultCat.archive);
    const urlLmsys = hasLmsysLight
      ? rangeSrv.registerFile('lmsys_part3_defaults.arrowtiles', lmsysLightPath)
      : null;

    const proofOutPath = process.env.DEEPGRAPH_WRITE_PART3_PROOF_PATH || '';

    try {
      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
      page.on('console', (m) => {
        if (m.type() === 'error' && !m.text().includes('favicon.ico')) {
          consoleErrors.push(m.text());
        }
      });

      await page.route('**/__v02_part3_defaults.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#0d1117"><div id="stage" style="width:600px;height:400px;position:relative"></div><div id="fallback-stage" style="width:600px;height:400px;position:relative;display:none"></div></body></html>`,
        });
      });
      await page.goto('/__v02_part3_defaults.html', { waitUntil: 'domcontentloaded' });

      const igpuGuard = await page.evaluate(async (p) => {
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: p });
        if (!adapter) throw new Error('WebGPU adapter unavailable');
        const info: any = (adapter as any).info || {};
        return {
          vendor: String(info.vendor || '').toLowerCase(),
          isFallbackAdapter: Boolean((adapter as any).isFallbackAdapter),
        };
      }, pref);
      if (!allowDgpu) expect(igpuGuard.vendor).not.toBe('nvidia');
      expect(igpuGuard.isFallbackAdapter).toBe(false);

      rangeSrv.clearLogs();

      const part3Result = await page.evaluate(
        async ({ uShopRev, uShopCat, uLmsys, p, wantProof }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { ControlsPanel } = await import('/apps/gaia/ControlsPanel.ts');

          const stage = document.getElementById('stage')!;

          const waitPlotIdle = async (pl: any, requireAreaBuffer = false) => {
            const diag = pl[INTERNAL_DIAGNOSTICS]();
            const tm = diag.getTileManager();
            const st = diag.tileStore;
            const cr = pl.computeRasterizer;
            const rl = pl.renderLoop;
            await new Promise((r) => requestAnimationFrame(r));
            const dl = performance.now() + 12_000;
            while (performance.now() < dl) {
              const idle =
                !st.hasPendingLanesState &&
                !rl.hasPendingUpdates &&
                (!tm ||
                  (!tm.cacheChanged &&
                    tm.loadingTiles.size === 0 &&
                    !tm.hasPendingColumnAppends &&
                    !tm.hasPendingAreaWork)) &&
                (!requireAreaBuffer ||
                  cr.areaCellsBuffer !== null ||
                  (cr.activeAreaData && cr.activeAreaData.regions.length === 0));
              if (idle && st.getActivePointsCount() > 0) break;
              await new Promise((r) => setTimeout(r, 15));
            }
            // Wait past 300ms spawn fade so rendered colours are 100% settled:
            for (const sl of st.slots) {
              if (sl) sl.spawnTime = -10.0;
            }
            cr.autoExpSolved = false;
            rl.markDirty();
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          };

          const captureCanvasMetricsAndPng = (pl: any, includePng: boolean) => {
            const diag = pl[INTERNAL_DIAGNOSTICS]();
            const st = diag.tileStore;
            const cr = pl.computeRasterizer;
            const rw = pl.rendererWrapper;
            const rl = pl.renderLoop;
            const projCtx = rl.getProjectionContexts(pl.session).current;
            // Render twice so live GPU auto-exposure (`autoExpStateBuffer`) solves on pass 1 and resolves on pass 2,
            // then capture in the same synchronous turn before the browser recycles the WebGPU swapchain texture!
            cr.render(rw.camera, st, undefined, projCtx);
            cr.render(rw.camera, st, undefined, projCtx);
            const canvas = stage.querySelector('canvas') as HTMLCanvasElement;
            const oc = document.createElement('canvas');
            oc.width = canvas.width;
            oc.height = canvas.height;
            const ctx = oc.getContext('2d')!;
            ctx.drawImage(canvas, 0, 0);
            const img = ctx.getImageData(0, 0, oc.width, oc.height);
            const d = img.data;
            let litPixels = 0;
            let upperRampPixels = 0; // green/yellow/teal pixels where G >= 85 and G > B * 0.85
            let sumGMinusB = 0;
            for (let i = 0; i < d.length; i += 4) {
              const r = d[i], g = d[i + 1], b = d[i + 2];
              const mx = Math.max(r, g, b);
              if (mx >= 28) {
                litPixels++;
                sumGMinusB += g - b;
                if (g >= 85 && g >= b * 0.85) upperRampPixels++;
              }
            }
            return {
              width: oc.width,
              height: oc.height,
              data: d,
              litPixels,
              upperRampPixels,
              upperRampFrac: litPixels > 0 ? upperRampPixels / litPixels : 0,
              meanGMinusB: litPixels > 0 ? sumGMinusB / litPixels : 0,
              dataUrl: includePng ? canvas.toDataURL('image/png') : '',
              vs: pl.getViewState(),
            };
          };

          const compareBlockMeansRgb = (
            a: { width: number; height: number; data: Uint8ClampedArray },
            b: { width: number; height: number; data: Uint8ClampedArray },
            gridX = 15,
            gridY = 10
          ) => {
            const diffs: number[] = [];
            for (let gy = 0; gy < gridY; gy++) {
              const y0 = Math.floor((gy * a.height) / gridY);
              const y1 = Math.floor(((gy + 1) * a.height) / gridY);
              for (let gx = 0; gx < gridX; gx++) {
                const x0 = Math.floor((gx * a.width) / gridX);
                const x1 = Math.floor(((gx + 1) * a.width) / gridX);
                let ar = 0, ag = 0, ab = 0, br = 0, bg = 0, bb = 0, n = 0, lit = 0;
                for (let y = y0; y < y1; y++) {
                  for (let x = x0; x < x1; x++) {
                    const o = (y * a.width + x) * 4;
                    ar += a.data[o]; ag += a.data[o + 1]; ab += a.data[o + 2];
                    br += b.data[o]; bg += b.data[o + 1]; bb += b.data[o + 2];
                    if (Math.max(a.data[o], a.data[o + 1], a.data[o + 2], b.data[o], b.data[o + 1], b.data[o + 2]) >= 25) {
                      lit++;
                    }
                    n++;
                  }
                }
                if (n > 0 && lit >= n * 0.05) {
                  const dr = Math.abs(ar - br) / n;
                  const dg = Math.abs(ag - bg) / n;
                  const db = Math.abs(ab - bb) / n;
                  diffs.push((dr + dg + db) / 3);
                }
              }
            }
            diffs.sort((x, y) => x - y);
            const meanDiff = diffs.length > 0 ? diffs.reduce((s, v) => s + v, 0) / diffs.length : 0;
            const p95Diff = diffs.length > 0 ? diffs[Math.min(diffs.length - 1, Math.floor(diffs.length * 0.95))] : 0;
            return { activeBlocks: diffs.length, meanStepDiff: meanDiff, p95StepDiff: p95Diff };
          };

          // ===================================================================
          // 1. Zero-config `Deepgraph.create(stage, { url })` on `shop_sales` (`revenue`)
          // ===================================================================
          const shopPlot = await Deepgraph.create(stage, {
            url: uShopRev,
            powerPreference: p,
          });
          // Immediate `getViewState()` check right after `await Deepgraph.create` resolves (0 Frame-1 flash!):
          const shopImmediateVs = shopPlot.getViewState();
          const shopImmediateEnc = shopPlot.getEncoding();

          const panel = new ControlsPanel(shopPlot);
          panel.rebuild(shopPlot.getMetadata()!, false);
          const legendEl = document.getElementById('categorical-legend')!;
          const shopLegendInitial = {
            display: legendEl.style.display,
            hasBar: Boolean(legendEl.querySelector('.dg-numeric-legend-bar')),
            minText: legendEl.querySelector('.dg-numeric-legend-min')?.textContent ?? '',
            maxText: legendEl.querySelector('.dg-numeric-legend-max')?.textContent ?? '',
          };

          await waitPlotIdle(shopPlot, true);
          const shopDensitySettled = shopPlot.getDensityInfo();
          const shopAfterMetrics = captureCanvasMetricsAndPng(shopPlot, wantProof);

          // Rule 4: Zoom in, pan, apply & clear filters -> `[colorMin, colorMax]` MUST have 0 delta!
          const baseMin = shopImmediateVs.colorMin;
          const baseMax = shopImmediateVs.colorMax;
          const vp0 = shopPlot.getViewport();
          shopPlot.setViewport({ x: 50, y: 70, zoom: vp0.zoom * 4.5 });
          await waitPlotIdle(shopPlot, false);
          const vsZoomed = shopPlot.getViewState();
          shopPlot.setViewport({ x: 22, y: 70, zoom: vp0.zoom * 8.0 });
          await waitPlotIdle(shopPlot, false);
          const vsPanned = shopPlot.getViewState();
          shopPlot.setFilter({ ranges: { items: [1, 4] } });
          await waitPlotIdle(shopPlot, false);
          const vsFiltered = shopPlot.getViewState();
          await shopPlot.setFilteredRowIds(Uint32Array.from({ length: 5000 }, (_, i) => i + 1));
          const vsRowIdFiltered = shopPlot.getViewState();
          await shopPlot.setFilteredRowIds(null);
          shopPlot.setFilter(null);
          shopPlot.fitView();
          await waitPlotIdle(shopPlot, true);
          const vsRestored = shopPlot.getViewState();
          const maxNavDomainDelta = Math.max(
            Math.abs(vsZoomed.colorMin - baseMin),
            Math.abs(vsZoomed.colorMax - baseMax),
            Math.abs(vsPanned.colorMin - baseMin),
            Math.abs(vsPanned.colorMax - baseMax),
            Math.abs(vsFiltered.colorMin - baseMin),
            Math.abs(vsFiltered.colorMax - baseMax),
            Math.abs(vsRowIdFiltered.colorMin - baseMin),
            Math.abs(vsRowIdFiltered.colorMax - baseMax),
            Math.abs(vsRestored.colorMin - baseMin),
            Math.abs(vsRestored.colorMax - baseMax)
          );

          // Capture "Before (`[stats.min, stats.max]`)" on `shop_sales` `revenue`:
          const revStat = shopPlot.getMetadata()!.stats.revenue as { min: number; max: number };
          shopPlot.setEncoding({
            color: { field: 'revenue', scale: 'viridis', domain: [revStat.min, revStat.max] },
          });
          await waitPlotIdle(shopPlot, true);
          const shopBeforeMetrics = captureCanvasMetricsAndPng(shopPlot, wantProof);

          // Rule 3: `99.5%`-zeros column (`rare_rebate`, `[0..500]`) via `ControlsPanel` `'Color By'` dropdown
          //         -> auto fallback to `[0, 500]` and bright upper-ramp Viridis green-yellow pixels at `(50, 86)`!
          const gui = panel.getGui()!;
          const colorByCtrl = gui
            .controllersRecursive()
            .find((c: any) => c._name === 'Color By');
          colorByCtrl?.setValue('rare_rebate');
          await waitPlotIdle(shopPlot, true);
          panel.refreshLegend();
          const rareRebateMetrics = captureCanvasMetricsAndPng(shopPlot, wantProof);
          const rareRebateLegend = {
            minText: legendEl.querySelector('.dg-numeric-legend-min')?.textContent ?? '',
            maxText: legendEl.querySelector('.dg-numeric-legend-max')?.textContent ?? '',
          };
          // Scan the rendered `99.5%`-zeros map for bright upper-ramp Viridis green-yellow pixels (`G >= 140 && G - B >= 50`):
          let peakRebateG = 0;
          let peakRebateGMinusB = -999;
          let brightRebatePixels = 0;
          {
            const dReb = rareRebateMetrics.data;
            for (let o = 0; o < dReb.length; o += 4) {
              const g = dReb[o + 1];
              const b = dReb[o + 2];
              if (g > peakRebateG) peakRebateG = g;
              if (g - b > peakRebateGMinusB) peakRebateGMinusB = g - b;
              if (g >= 100 && g - b >= 60) brightRebatePixels++;
            }
          }

          // Rule 5:
          // (a) Switch back to `revenue` (auto `[p01, p99]`), verify `setEncoding(getEncoding())` idempotency,
          //     then switch `sampleGain: 'local' -> false` -> auto domain switches to `[revStat.min, revStat.max]` & `'exact'`!
          shopPlot.setEncoding({ color: 'revenue' });
          await waitPlotIdle(shopPlot, true);
          shopPlot.setEncoding(shopPlot.getEncoding());
          const vsAfterIdempotent = shopPlot.getViewState();

          shopPlot.setEncoding({ opticalTone: { fluxModel: { sampleGain: false } } });
          await waitPlotIdle(shopPlot, true);
          const vsSmoothAuto = shopPlot.getViewState();
          const densitySmoothAuto = shopPlot.getDensityInfo();

          // (b) Manually clipped `domain: [baseMin, baseMax]` in smooth `sampleGain: false` -> `'estimate' / 'clipped_color_domain'`!
          shopPlot.setEncoding({
            color: { field: 'revenue', scale: 'viridis', domain: [baseMin, baseMax] },
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          await waitPlotIdle(shopPlot, true);
          const densitySmoothClipped = shopPlot.getDensityInfo();

          // (c) Clear user domain by switching `rare_rebate -> revenue` back in `sampleGain: 'local'` -> restores `[baseMin, baseMax]`,
          //     then switch to `Mode 2` (`aggregation: 'mean_field'`) -> auto domain switches to `[revStat.min, revStat.max]`!
          shopPlot.setEncoding({
            color: 'rare_rebate',
            opticalTone: { fluxModel: { sampleGain: 'local' } },
          });
          shopPlot.setEncoding({ color: 'revenue' });
          const vsRestoredAutoP99 = shopPlot.getViewState();
          shopPlot.setEncoding({ aggregation: 'mean_field' });
          await waitPlotIdle(shopPlot, true);
          const vsMode2Auto = shopPlot.getViewState();
          const densityMode2Auto = shopPlot.getDensityInfo();

          // (d) Empirical `Mode 2` (`mean_field`) loaded-vs-area RGB block parity on `shop_sales` `revenue`
          //     for BOTH `[stats.min, stats.max]` AND clipped `[p01, p99]`:
          shopPlot.setViewOptions({ detailOffset: 0 }); // Z=0 points + Z=1 `"area"` sums!
          await waitPlotIdle(shopPlot, true);
          const mode2MinMaxArea = captureCanvasMetricsAndPng(shopPlot, false);
          shopPlot.setViewOptions({ detailOffset: 4 }); // 100% of all Z=0..3 rows loaded!
          await waitPlotIdle(shopPlot, false);
          const mode2MinMaxFull = captureCanvasMetricsAndPng(shopPlot, false);
          const mode2MinMaxParity = compareBlockMeansRgb(mode2MinMaxArea, mode2MinMaxFull);

          shopPlot.setEncoding({
            color: { field: 'revenue', scale: 'viridis', domain: [baseMin, baseMax] },
            aggregation: 'mean_field',
          });
          shopPlot.setViewOptions({ detailOffset: 0 });
          await waitPlotIdle(shopPlot, true);
          const densityMode2ClippedP99 = shopPlot.getDensityInfo();
          const mode2P99Area = captureCanvasMetricsAndPng(shopPlot, false);
          shopPlot.setViewOptions({ detailOffset: 4 });
          await waitPlotIdle(shopPlot, false);
          const mode2P99Full = captureCanvasMetricsAndPng(shopPlot, false);
          const mode2P99Parity = compareBlockMeansRgb(mode2P99Area, mode2P99Full);

          // (e) `ControlsPanel` non-Gaia `Mode` & `True-Light Flux` GUI round-trip + slider lock:
          shopPlot.setViewOptions({ detailOffset: 2 });
          const guiModeInitial = String(
            gui.controllersRecursive().find((c: any) => c._name === 'Mode')?.getValue() ?? ''
          );
          const trueLightCtrl = gui
            .controllersRecursive()
            .find((c: any) => c._name === 'True-Light Flux');
          trueLightCtrl?.setValue(true);
          colorByCtrl?.setValue('rare_rebate');
          colorByCtrl?.setValue('revenue');
          trueLightCtrl?.setValue(false);
          await waitPlotIdle(shopPlot, true);
          const guiUncheckedVs = shopPlot.getViewState();
          trueLightCtrl?.setValue(true);
          await waitPlotIdle(shopPlot, true);
          const guiRecheckedVs = shopPlot.getViewState();
          const colorMaxCtrl = gui
            .controllersRecursive()
            .find((c: any) => c._name === 'Color Max');
          colorMaxCtrl?.setValue(500);
          trueLightCtrl?.setValue(false);
          const guiSliderLockedVs = shopPlot.getViewState();

          panel.destroy();
          shopPlot.destroy();

          // ===================================================================
          // 2. Lazy categorical -> numeric switch (`department -> revenue` without domain)
          //    + rapid overlapping worker decode race (`items -> rare_rebate -> { items, domain: [2, 6] }`)
          // ===================================================================
          const catPlot = await Deepgraph.create(stage, {
            url: uShopCat,
            powerPreference: p,
          });
          const catInitVs = catPlot.getViewState();
          await waitPlotIdle(catPlot, true);
          catPlot.setEncoding({ color: 'revenue' });
          await waitPlotIdle(catPlot, true);
          const catLazyRevVs = catPlot.getViewState();
          // Rapid overlapping switch while `0/0/0` `items` & `rare_rebate` decodes are still in flight:
          catPlot.setEncoding({ color: 'items' });
          catPlot.setEncoding({ color: 'rare_rebate' });
          catPlot.setEncoding({ color: { field: 'items', domain: [2, 6] } });
          await waitPlotIdle(catPlot, true);
          const catOverlapLockedVs = catPlot.getViewState();
          // Superseded `load()` during `0/0/0` quantile pre-resolution MUST NOT mutate live `viewState`:
          const pSup = catPlot.load(uShopRev);
          const pWin = catPlot.load(uShopCat, {
            encoding: { pipeline: 'cartesian', color: 'department' },
          });
          let supErrName = '';
          try {
            await pSup;
          } catch (err: any) {
            supErrName = err?.name || String(err);
          }
          await pWin;
          const catWinnerVs = catPlot.getViewState();
          catPlot.destroy();

          // ===================================================================
          // 3. Real `lmsys_light.arrowtiles` (`2,835,490` rows): zero-config `num_of_tokens` & lazy `turn`
          // ===================================================================
          let lmsysCheck: any = null;
          if (uLmsys) {
            const lmPlot = await Deepgraph.create(stage, {
              url: uLmsys,
              powerPreference: p,
            });
            const lmImmediateVs = lmPlot.getViewState();
            const lmPanel = new ControlsPanel(lmPlot);
            lmPanel.rebuild(lmPlot.getMetadata()!, false);
            const lmLegendEl = document.getElementById('categorical-legend')!;
            const lmLegendInitial = {
              display: lmLegendEl.style.display,
              hasBar: Boolean(lmLegendEl.querySelector('.dg-numeric-legend-bar')),
              minText: lmLegendEl.querySelector('.dg-numeric-legend-min')?.textContent ?? '',
              maxText: lmLegendEl.querySelector('.dg-numeric-legend-max')?.textContent ?? '',
            };
            await waitPlotIdle(lmPlot, true);
            const lmDensitySettled = lmPlot.getDensityInfo();
            const lmAfterMetrics = captureCanvasMetricsAndPng(lmPlot, wantProof);

            // Capture Before (`[1, 8113]` min..max) on `lmsys_light` `num_of_tokens`:
            lmPlot.setEncoding({
              color: { field: 'num_of_tokens', scale: 'viridis', domain: [1, 8113] },
            });
            await waitPlotIdle(lmPlot, true);
            const lmBeforeMetrics = captureCanvasMetricsAndPng(lmPlot, wantProof);

            // Lazy switch `clusters_14 -> turn` (no explicit domain -> resolves 0/0/0 `[1, ~48]`):
            lmPlot.setEncoding({ color: 'clusters_14' });
            await waitPlotIdle(lmPlot, true);
            lmPlot.setEncoding({ color: 'turn' });
            await waitPlotIdle(lmPlot, true);
            const lmLazyTurnVs = lmPlot.getViewState();
            lmPanel.refreshLegend();
            const lmTurnLegendMax =
              lmLegendEl.querySelector('.dg-numeric-legend-max')?.textContent ?? '';

            // Mode 2 (`mean_field`) parity on `lmsys_light` `num_of_tokens` (`Z=0 + area` vs `Z=0..2 + area`):
            lmPlot.setEncoding({
              color: {
                field: 'num_of_tokens',
                scale: 'viridis',
                domain: [lmImmediateVs.colorMin, lmImmediateVs.colorMax],
              },
              aggregation: 'mean_field',
            });
            lmPlot.setViewOptions({ detailOffset: -1 });
            await waitPlotIdle(lmPlot, true);
            const lmMode2Z0 = captureCanvasMetricsAndPng(lmPlot, false);
            lmPlot.setViewOptions({ detailOffset: 2 });
            await waitPlotIdle(lmPlot, true);
            const lmMode2Z2 = captureCanvasMetricsAndPng(lmPlot, false);
            const lmMode2P99Parity = compareBlockMeansRgb(lmMode2Z0, lmMode2Z2);

            lmPanel.destroy();
            lmPlot.destroy();

            lmsysCheck = {
              immediateVs: lmImmediateVs,
              legendInitial: lmLegendInitial,
              densitySettled: lmDensitySettled,
              beforeUpperFrac: lmBeforeMetrics.upperRampFrac,
              afterUpperFrac: lmAfterMetrics.upperRampFrac,
              beforeMeanGMinusB: lmBeforeMetrics.meanGMinusB,
              afterMeanGMinusB: lmAfterMetrics.meanGMinusB,
              beforePng: lmBeforeMetrics.dataUrl,
              afterPng: lmAfterMetrics.dataUrl,
              lazyTurnVs: lmLazyTurnVs,
              turnLegendMax: lmTurnLegendMax,
              mode2P99Parity: lmMode2P99Parity,
            };
          }

          // ===================================================================
          // 4. `fallbackImage` live render in `#fallback-stage` when `navigator.gpu` is disabled
          // ===================================================================
          const fbStage = document.getElementById('fallback-stage')!;
          fbStage.style.display = 'block';
          const realGpu = navigator.gpu;
          let fbRejectedMsg = '';
          try {
            Object.defineProperty(navigator, 'gpu', { value: undefined, configurable: true });
            try {
              await Deepgraph.create(fbStage, {
                url: uShopRev,
                fallbackImage: {
                  src: shopAfterMetrics.dataUrl || 'data:image/gif;base64,R0lGODlhAQABAAAAACw=',
                  alt: 'Retail revenue static preview',
                  message: 'WebGPU is not available in this browser. Showing a static preview.',
                },
              });
            } catch (err: any) {
              fbRejectedMsg = String(err?.message ?? err);
            }
          } finally {
            Object.defineProperty(navigator, 'gpu', { value: realGpu, configurable: true });
          }
          const fbImg = fbStage.querySelector('.dg-webgpu-fallback img') as HTMLImageElement | null;
          if (fbImg && !fbImg.complete) {
            await new Promise((r) => {
              fbImg.onload = r;
              fbImg.onerror = r;
            });
          }
          const fallbackCheck = {
            rejectedMsg: fbRejectedMsg,
            hasFallbackBox: Boolean(fbStage.querySelector('.dg-webgpu-fallback')),
            canvasCount: fbStage.querySelectorAll('canvas').length,
            messageText: fbStage.querySelector('.dg-webgpu-fallback-message')?.textContent ?? '',
          };

          return {
            shopImmediateVs: {
              pipeline: shopImmediateVs.pipeline,
              sizeField: shopImmediateVs.sizeField,
              colorField: shopImmediateVs.colorField,
              colorMin: shopImmediateVs.colorMin,
              colorMax: shopImmediateVs.colorMax,
              colorMinClamped: shopImmediateVs.colorMinClamped,
              colorMaxClamped: shopImmediateVs.colorMaxClamped,
              formatColorDomainBounds: shopImmediateVs.formatColorDomainBounds,
              encSize: shopImmediateEnc.size,
            },
            shopLegendInitial,
            shopDensitySettled,
            maxNavDomainDelta,
            shopBeforeUpperFrac: shopBeforeMetrics.upperRampFrac,
            shopAfterUpperFrac: shopAfterMetrics.upperRampFrac,
            shopBeforeMeanGMinusB: shopBeforeMetrics.meanGMinusB,
            shopAfterMeanGMinusB: shopAfterMetrics.meanGMinusB,
            shopBeforePng: shopBeforeMetrics.dataUrl,
            shopAfterPng: shopAfterMetrics.dataUrl,
            rareRebateVs: {
              colorMin: rareRebateMetrics.vs.colorMin,
              colorMax: rareRebateMetrics.vs.colorMax,
              colorMinClamped: rareRebateMetrics.vs.colorMinClamped,
              colorMaxClamped: rareRebateMetrics.vs.colorMaxClamped,
              formatColorDomainBounds: rareRebateMetrics.vs.formatColorDomainBounds,
            },
            rareRebateLegend,
            rareRebatePng: rareRebateMetrics.dataUrl,
            peakRebateG,
            peakRebateGMinusB,
            brightRebatePixels,
            vsAfterIdempotent: [vsAfterIdempotent.colorMin, vsAfterIdempotent.colorMax],
            vsSmoothAuto: [vsSmoothAuto.colorMin, vsSmoothAuto.colorMax],
            densitySmoothAuto,
            densitySmoothClipped,
            vsRestoredAutoP99: [vsRestoredAutoP99.colorMin, vsRestoredAutoP99.colorMax],
            vsMode2Auto: [vsMode2Auto.colorMin, vsMode2Auto.colorMax],
            densityMode2Auto,
            densityMode2ClippedP99,
            mode2MinMaxParity,
            mode2P99Parity,
            guiCheck: {
              modeInitial: guiModeInitial,
              uncheckedPipeline: guiUncheckedVs.pipeline,
              uncheckedBounds: [guiUncheckedVs.colorMin, guiUncheckedVs.colorMax],
              recheckedPipeline: guiRecheckedVs.pipeline,
              recheckedBounds: [guiRecheckedVs.colorMin, guiRecheckedVs.colorMax],
              sliderLockedPipeline: guiSliderLockedVs.pipeline,
              sliderLockedMax: guiSliderLockedVs.colorMax,
            },
            catInitField: catInitVs.colorField,
            catLazyRevBounds: [catLazyRevVs.colorMin, catLazyRevVs.colorMax],
            catLazyRevFormatted: catLazyRevVs.formatColorDomainBounds,
            catOverlapLocked: [
              catOverlapLockedVs.colorField,
              catOverlapLockedVs.colorMin,
              catOverlapLockedVs.colorMax,
            ],
            supersededLoadCheck: {
              errName: supErrName,
              winnerPipeline: catWinnerVs.pipeline,
              winnerColorField: catWinnerVs.colorField,
            },
            lmsysCheck,
            fallbackCheck,
          };
        },
        {
          uShopRev: urlShopRev,
          uShopCat: urlShopCat,
          uLmsys: urlLmsys,
          p: pref,
          wantProof: Boolean(proofOutPath),
        }
      );

      // Verify `0` duplicate HTTP Range downloads for tile `0/0/0`'s `revenue` piece on `shop_part3_rev.arrowtiles`!
      const shopRevRequests = rangeSrv
        .getLogs('shop_part3_rev.arrowtiles')
        .filter((r) => r.end > revTopPiece.start && r.start < revTopPiece.end);

      console.log(
        '[Part 3 Defaults & 1%..99% Quantiles Summary]',
        JSON.stringify({
          shopExactP01: Number(shopDefaultRev.revenueExactP01.toFixed(2)),
          shopExactP99: Number(shopDefaultRev.revenueExactP99.toFixed(2)),
          shopResolved: [part3Result.shopImmediateVs.colorMin, part3Result.shopImmediateVs.colorMax],
          shopLegend: part3Result.shopLegendInitial,
          shopRevTopPieceDownloads: shopRevRequests.length,
          maxNavDomainDelta: part3Result.maxNavDomainDelta,
          shopBeforeAfterUpperFrac: [
            Number(part3Result.shopBeforeUpperFrac.toFixed(4)),
            Number(part3Result.shopAfterUpperFrac.toFixed(4)),
          ],
          rareRebate: {
            bounds: [part3Result.rareRebateVs.colorMin, part3Result.rareRebateVs.colorMax],
            peakRebateG: part3Result.peakRebateG,
            peakRebateGMinusB: part3Result.peakRebateGMinusB,
          },
          mode2MinMaxParity: part3Result.mode2MinMaxParity,
          mode2P99Parity: part3Result.mode2P99Parity,
          lmsys: part3Result.lmsysCheck
            ? {
                resolvedTokens: [
                  part3Result.lmsysCheck.immediateVs.colorMin,
                  part3Result.lmsysCheck.immediateVs.colorMax,
                ],
                legend: part3Result.lmsysCheck.legendInitial,
                lazyTurn: [
                  part3Result.lmsysCheck.lazyTurnVs.colorMin,
                  part3Result.lmsysCheck.lazyTurnVs.colorMax,
                ],
                beforeAfterUpperFrac: [
                  Number(part3Result.lmsysCheck.beforeUpperFrac.toFixed(4)),
                  Number(part3Result.lmsysCheck.afterUpperFrac.toFixed(4)),
                ],
                mode2P99Parity: part3Result.lmsysCheck.mode2P99Parity,
              }
            : null,
        })
      );

      // 1. Assert zero-config `shop_sales` (`revenue`) starts in new look + `<= 10%` of exact `[p01, p99]` + `1` download of `0/0/0` lane:
      expect(shopRevRequests.length).toBe(1);
      expect(part3Result.shopImmediateVs.pipeline).toBe('optical');
      expect(part3Result.shopImmediateVs.sizeField).toBe('');
      expect(part3Result.shopImmediateVs.encSize).toBeNull();
      expect(part3Result.shopDensitySettled).toMatchObject({
        kind: 'exact',
        reason: 'area_counts_and_sums',
        totalRows: 180_000,
      });
      const shopP01Err =
        Math.abs(part3Result.shopImmediateVs.colorMin - shopDefaultRev.revenueExactP01) /
        Math.max(1, shopDefaultRev.revenueExactP01);
      const shopP99Err =
        Math.abs(part3Result.shopImmediateVs.colorMax - shopDefaultRev.revenueExactP99) /
        Math.max(1, shopDefaultRev.revenueExactP99);
      expect(shopP01Err).toBeLessThanOrEqual(0.1);
      expect(shopP99Err).toBeLessThanOrEqual(0.1);
      expect(part3Result.shopImmediateVs.colorMaxClamped).toBe(true);
      expect(part3Result.shopLegendInitial.display).toBe('block');
      expect(part3Result.shopLegendInitial.hasBar).toBe(true);
      expect(part3Result.shopLegendInitial.maxText).toContain('and more');
      expect(part3Result.shopAfterUpperFrac).toBeGreaterThan(
        part3Result.shopBeforeUpperFrac + 0.035
      );
      expect(part3Result.shopAfterMeanGMinusB).toBeGreaterThan(
        part3Result.shopBeforeMeanGMinusB + 10.0
      );

      // 2. Assert Rule 4 (`0` delta across zoom, pan & filters, lazy categorical -> numeric switch, idempotency):
      expect(part3Result.maxNavDomainDelta).toBe(0);
      expect(part3Result.vsAfterIdempotent).toEqual([
        part3Result.shopImmediateVs.colorMin,
        part3Result.shopImmediateVs.colorMax,
      ]);
      expect(part3Result.catInitField).toBe('department');
      expect(part3Result.catLazyRevBounds).toEqual([
        part3Result.shopImmediateVs.colorMin,
        part3Result.shopImmediateVs.colorMax,
      ]);
      expect(part3Result.catLazyRevFormatted[1]).toContain('and more');
      expect(part3Result.catOverlapLocked).toEqual(['items', 2, 6]);
      expect(part3Result.supersededLoadCheck).toEqual({
        errName: 'AbortError',
        winnerPipeline: 'cartesian',
        winnerColorField: 'department',
      });
      expect(part3Result.guiCheck.modeInitial).toBe('Chart Mode');
      expect(part3Result.guiCheck.uncheckedPipeline).toBe('cartesian');
      expect(part3Result.guiCheck.uncheckedBounds[0]).toBeCloseTo(shopDefaultRev.revenueMin, 3);
      expect(part3Result.guiCheck.uncheckedBounds[1]).toBeCloseTo(shopDefaultRev.revenueMax, 3);
      expect(part3Result.guiCheck.recheckedPipeline).toBe('optical');
      expect(part3Result.guiCheck.recheckedBounds).toEqual([
        part3Result.shopImmediateVs.colorMin,
        part3Result.shopImmediateVs.colorMax,
      ]);
      expect(part3Result.guiCheck.sliderLockedPipeline).toBe('cartesian');
      expect(part3Result.guiCheck.sliderLockedMax).toBe(500);

      // 3. Assert Rule 3 (`99.5%`-zeros fallback to `[0, 500]` + clear upper-ramp Viridis green-yellow dots):
      expect(part3Result.rareRebateVs.colorMin).toBe(0);
      expect(part3Result.rareRebateVs.colorMax).toBe(500);
      expect(part3Result.rareRebateVs.colorMinClamped).toBe(false);
      expect(part3Result.rareRebateVs.colorMaxClamped).toBe(false);
      expect(part3Result.rareRebateLegend).toEqual({ minText: '0', maxText: '500' });
      expect(part3Result.peakRebateG).toBeGreaterThan(120);
      expect(part3Result.peakRebateGMinusB).toBeGreaterThan(80);
      expect(part3Result.brightRebatePixels).toBeGreaterThan(40);

      // 4. Assert Rule 5 (`sampleGain: false` & `Mode 2` `mean_field` integrity):
      expect(part3Result.vsSmoothAuto[0]).toBeCloseTo(shopDefaultRev.revenueMin, 3);
      expect(part3Result.vsSmoothAuto[1]).toBeCloseTo(shopDefaultRev.revenueMax, 3);
      expect(part3Result.densitySmoothAuto).toMatchObject({
        kind: 'exact',
        reason: 'area_counts_and_sums',
      });
      expect(part3Result.densitySmoothClipped).toMatchObject({
        kind: 'estimate',
        reason: 'clipped_color_domain',
      });
      expect(part3Result.vsRestoredAutoP99).toEqual([
        part3Result.shopImmediateVs.colorMin,
        part3Result.shopImmediateVs.colorMax,
      ]);
      expect(part3Result.vsMode2Auto[0]).toBeCloseTo(shopDefaultRev.revenueMin, 3);
      expect(part3Result.vsMode2Auto[1]).toBeCloseTo(shopDefaultRev.revenueMax, 3);
      expect(part3Result.densityMode2Auto).toMatchObject({
        kind: 'exact',
        reason: 'area_counts_and_sums',
      });
      // Manually clipped `[p01, p99]` in `Mode 2` (`mean_field`) shifts block means (`~7-9 / 255` steps)
      // because 32x32 area cells average outliers across multi-pixel cells before resolve clamping -> `'estimate' / 'clipped_color_domain'`!
      expect(part3Result.densityMode2ClippedP99).toMatchObject({
        kind: 'estimate',
        reason: 'clipped_color_domain',
      });
      expect(part3Result.mode2MinMaxParity.meanStepDiff).toBeLessThanOrEqual(2.5);
      expect(part3Result.mode2P99Parity.meanStepDiff).toBeGreaterThan(
        part3Result.mode2MinMaxParity.meanStepDiff
      );
      expect(part3Result.mode2P99Parity.meanStepDiff).toBeLessThanOrEqual(12.0);

      // 5. Assert real `lmsys_light.arrowtiles` (`2,835,490` rows, exact `num_of_tokens` `[1, 606]`, `turn` `[1, 45]`):
      if (part3Result.lmsysCheck) {
        const lm = part3Result.lmsysCheck;
        expect(lm.immediateVs.pipeline).toBe('optical');
        expect(lm.immediateVs.sizeField).toBe('');
        expect(lm.densitySettled).toMatchObject({
          kind: 'exact',
          reason: 'area_counts_and_sums',
          totalRows: 2_835_490,
        });
        expect(Math.abs(lm.immediateVs.colorMin - 1) / 1).toBeLessThanOrEqual(0.1);
        expect(Math.abs(lm.immediateVs.colorMax - 606) / 606).toBeLessThanOrEqual(0.1);
        expect(lm.legendInitial.display).toBe('block');
        expect(lm.legendInitial.hasBar).toBe(true);
        expect(lm.legendInitial.maxText).toBe(`${lm.immediateVs.colorMax} and more`);
        expect(lm.afterUpperFrac).toBeGreaterThan(lm.beforeUpperFrac + 0.02);
        expect(lm.afterMeanGMinusB).toBeGreaterThan(lm.beforeMeanGMinusB + 10.0);
        expect(Math.abs(lm.lazyTurnVs.colorMin - 1) / 1).toBeLessThanOrEqual(0.1);
        expect(Math.abs(lm.lazyTurnVs.colorMax - 45) / 45).toBeLessThanOrEqual(0.1);
        expect(lm.turnLegendMax).toBe(`${lm.lazyTurnVs.colorMax} and more`);
        expect(lm.mode2P99Parity.meanStepDiff).toBeLessThanOrEqual(12.0);
      }

      // 6. Assert `fallbackImage` check:
      expect(part3Result.fallbackCheck.rejectedMsg).toContain('WebGPU is not supported');
      expect(part3Result.fallbackCheck.hasFallbackBox).toBe(true);
      expect(part3Result.fallbackCheck.canvasCount).toBe(0);
      expect(part3Result.fallbackCheck.messageText).toBe(
        'WebGPU is not available in this browser. Showing a static preview.'
      );

      // Optional 6-panel Before/After live WebGPU visual proof composition:
      if (proofOutPath && part3Result.lmsysCheck) {
        const fbShotBuf = await page.locator('#fallback-stage').screenshot({ type: 'png' });
        const fbShotDataUrl = `data:image/png;base64,${fbShotBuf.toString('base64')}`;

        const sheetB64 = await page.evaluate(
          async ({ panels, titleText }) => {
            const loadImg = (src: string) =>
              new Promise<HTMLImageElement>((resolve, reject) => {
                const im = new Image();
                im.onload = () => resolve(im);
                im.onerror = reject;
                im.src = src;
              });

            const W = 1320;
            const H = 1480;
            const c = document.createElement('canvas');
            c.width = W;
            c.height = H;
            const ctx = c.getContext('2d')!;
            ctx.fillStyle = '#090c10';
            ctx.fillRect(0, 0, W, H);

            ctx.fillStyle = '#f0f6fc';
            ctx.font = 'bold 21px system-ui, -apple-system, sans-serif';
            ctx.fillText(titleText, 28, 38);
            ctx.fillStyle = '#8b949e';
            ctx.font = '13px monospace';
            ctx.fillText(
              'Live Intel iGPU WebGPU captures — 0 file-format changes, top-tile (0/0/0) quantile_cont(0.01..0.99) + Rule 3/4/5 & fallbackImage',
              28,
              60
            );

            const drawViridisLegendOverlay = (
              px: number,
              py: number,
              pw: number,
              ph: number,
              field: string,
              loLabel: string,
              hiLabel: string
            ) => {
              const boxW = 196;
              const boxH = 56;
              const bx = px + pw - boxW - 12;
              const by = py + ph - boxH - 12;
              ctx.fillStyle = 'rgba(10, 13, 18, 0.84)';
              ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
              ctx.lineWidth = 1;
              ctx.beginPath();
              ctx.roundRect(bx, by, boxW, boxH, 6);
              ctx.fill();
              ctx.stroke();

              ctx.fillStyle = '#f0f6fc';
              ctx.font = 'bold 11px monospace';
              ctx.fillText(field, bx + 10, by + 16);

              const grad = ctx.createLinearGradient(bx + 10, 0, bx + boxW - 10, 0);
              grad.addColorStop(0.0, '#440154');
              grad.addColorStop(0.25, '#3b528b');
              grad.addColorStop(0.5, '#21918c');
              grad.addColorStop(0.75, '#5ec962');
              grad.addColorStop(1.0, '#fde725');
              ctx.fillStyle = grad;
              ctx.fillRect(bx + 10, by + 23, boxW - 20, 11);
              ctx.strokeStyle = 'rgba(255,255,255,0.28)';
              ctx.strokeRect(bx + 10, by + 23, boxW - 20, 11);

              ctx.fillStyle = '#dbe2ef';
              ctx.font = '10.5px monospace';
              ctx.fillText(loLabel, bx + 10, by + 48);
              const rw = ctx.measureText(hiLabel).width;
              ctx.fillText(hiLabel, bx + boxW - 10 - rw, by + 48);
            };

            const cellW = 616;
            const imgH = 396;
            const headerH = 44;
            for (let idx = 0; idx < panels.length; idx++) {
              const col = idx % 2;
              const row = Math.floor(idx / 2);
              const x = 28 + col * (cellW + 32);
              const y = 82 + row * (imgH + headerH + 22);
              const p = panels[idx];

              ctx.fillStyle = '#161b22';
              ctx.strokeStyle = '#30363d';
              ctx.lineWidth = 1.5;
              ctx.beginPath();
              ctx.roundRect(x, y, cellW, headerH + imgH, 8);
              ctx.fill();
              ctx.stroke();

              ctx.fillStyle = p.accent || '#58a6ff';
              ctx.font = 'bold 14px system-ui, -apple-system, sans-serif';
              ctx.fillText(p.title, x + 12, y + 19);
              ctx.fillStyle = '#9ca3af';
              ctx.font = '11.5px monospace';
              ctx.fillText(p.subtitle, x + 12, y + 36);

              const im = await loadImg(p.src);
              ctx.drawImage(im, x + 2, y + headerH, cellW - 4, imgH - 2);

              if (p.legend) {
                drawViridisLegendOverlay(
                  x + 2,
                  y + headerH,
                  cellW - 4,
                  imgH - 2,
                  p.legend.field,
                  p.legend.lo,
                  p.legend.hi
                );
              }
            }

            return c.toDataURL('image/png').replace(/^data:image\/png;base64,/, '');
          },
          {
            titleText:
              'Deepgraph Part 3 — Default Density View, 1%–99% Colour Scaling & WebGPU Fallback',
            panels: [
              {
                title: '1A. Before — LMSys num_of_tokens ([min, max] = [1, 8113])',
                subtitle: '2.84M rows: 8,113-token outliers compress 99% of prompts into dark purple',
                accent: '#f85149',
                src: part3Result.lmsysCheck.beforePng,
                legend: { field: 'num_of_tokens', lo: '1', hi: '8113' },
              },
              {
                title: `1B. After — Zero-Config Deepgraph.create({ url }) ([${part3Result.lmsysCheck.immediateVs.colorMin}, ${part3Result.lmsysCheck.immediateVs.colorMax}])`,
                subtitle: `Top-tile 1%..99% (exact 99% = 606) + "${part3Result.lmsysCheck.immediateVs.formatColorDomainBounds[1]}" legend`,
                accent: '#3fb950',
                src: part3Result.lmsysCheck.afterPng,
                legend: {
                  field: 'num_of_tokens',
                  lo: part3Result.lmsysCheck.immediateVs.formatColorDomainBounds[0],
                  hi: part3Result.lmsysCheck.immediateVs.formatColorDomainBounds[1],
                },
              },
              {
                title: `2A. Before — shop_sales revenue ([min, max] = [${Math.round(shopDefaultRev.revenueMin)}, ${Math.round(shopDefaultRev.revenueMax)}])`,
                subtitle: '180k rows: $18k wholesale outliers squash everyday store revenue to purple',
                accent: '#f85149',
                src: part3Result.shopBeforePng,
                legend: {
                  field: 'revenue',
                  lo: String(Math.round(shopDefaultRev.revenueMin)),
                  hi: String(Math.round(shopDefaultRev.revenueMax)),
                },
              },
              {
                title: `2B. After — Zero-Config Deepgraph.create({ url }) ([${part3Result.shopImmediateVs.formatColorDomainBounds[0]}, ${part3Result.shopImmediateVs.formatColorDomainBounds[1]}])`,
                subtitle: `Top-tile 1%..99% (exact 99% = ${shopDefaultRev.revenueExactP99.toFixed(1)}) reveals store & metro gradient`,
                accent: '#3fb950',
                src: part3Result.shopAfterPng,
                legend: {
                  field: 'revenue',
                  lo: part3Result.shopImmediateVs.formatColorDomainBounds[0],
                  hi: part3Result.shopImmediateVs.formatColorDomainBounds[1],
                },
              },
              {
                title: '3A. Rule 3 — 99.5%-Zeros Column (rare_rebate -> Auto [0, 500] Fallback)',
                subtitle: '1%..99% is [0, 0] (empty) -> falls back to [0, 500] so 0.5% positive rows shine',
                accent: '#d2a8ff',
                src: part3Result.rareRebatePng,
                legend: { field: 'rare_rebate', lo: '0', hi: '500' },
              },
              {
                title: '3B. fallbackImage Without WebGPU (navigator.gpu Unavailable)',
                subtitle: 'Clean .dg-webgpu-fallback static preview + message inside container',
                accent: '#79c0ff',
                src: fbShotDataUrl,
                legend: null,
              },
            ],
          }
        );

        fs.mkdirSync(path.dirname(proofOutPath), { recursive: true });
        fs.writeFileSync(proofOutPath, Buffer.from(sheetB64, 'base64'));
        console.log('[Part 3 Visual Proof Written]', proofOutPath);
      }

      await page.evaluate(() => {
        document.getElementById('fallback-stage')?.replaceChildren();
      });
      const finalGpu = await page.evaluate(async () => {
        const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
        return getGpuStats();
      });
      expect(finalGpu.liveDevices).toBe(0);
      expect(finalGpu.liveBuffers).toBe(0);
      expect(finalGpu.liveTextures).toBe(0);
      expect(finalGpu.liveBytes).toBe(0);
      expect(pageErrors).toEqual([]);
      expect(consoleErrors).toEqual([]);
    } finally {
      await rangeSrv.close();
    }
  });

  test('Part 3 review fixes (2026-12-30_07_AUDIT): Section 3 settings behavior, optical<->cartesian tone preservation (v0.1 & v0.2), neutral light/dark single-colour tables & examples/embed.html v0.2 default look', async ({
    page,
  }) => {
    test.setTimeout(120000);
    const pageErrors: string[] = [];
    const consoleErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
    page.on('console', (m) => {
      if (m.type() === 'error' && !m.text().includes('favicon.ico')) {
        consoleErrors.push(m.text());
      }
    });

    const shopArch = buildShopSalesV02Archive(12_000, {
      defaultColorField: 'revenue',
    });
    const townsArch = buildV02SmallTownsDarkTableArchives(300);
    const v01Buf = fs.readFileSync(path.join(FIXTURES_DIR, 'real_builder_v01.arrowtiles'));

    const rangeSrv = await attachSameOriginRangeRouter(page);
    const shopUrl = rangeSrv.registerBuffer('shop_fix_test.arrowtiles', shopArch.archive);
    const xyUrl = rangeSrv.registerBuffer('towns_xy_only.arrowtiles', townsArch.xyOnlyArchive);
    const constUrl = rangeSrv.registerBuffer(
      'towns_const_cols.arrowtiles',
      townsArch.constantColsArchive
    );
    const embedModelUrl = rangeSrv.registerBuffer(
      'embed_v02_model.arrowtiles',
      townsArch.embedModelArchive
    );
    const v01Url = rangeSrv.registerBuffer('real_v01.arrowtiles', v01Buf);

    try {
      await page.route('**/__part3_audit_fixes.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#0e1015"><div id="stage" style="width:640px;height:420px"></div></body></html>`,
        });
      });
      await page.goto('/__part3_audit_fixes.html', { waitUntil: 'domcontentloaded' });

      const res = await page.evaluate(
        async ({ shopUrl, xyUrl, constUrl, v01Url, pref }) => {
          const { installGpuStatsInstrumentation, getGpuStats } = await import(
            '/tests/helpers/gpuStats.ts'
          );
          installGpuStatsInstrumentation();
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const stage = document.getElementById('stage')!;

          const waitPlotSettled = async (plot: any, expectArea: boolean) => {
            const diag = plot[INTERNAL_DIAGNOSTICS]();
            const tm = diag.getTileManager();
            const st = diag.tileStore;
            const cr = plot.computeRasterizer;
            const rl = plot.renderLoop;
            await new Promise((r) => requestAnimationFrame(r));
            const deadline = performance.now() + 12000;
            while (performance.now() < deadline) {
              const shown = st.slots.filter((s: any) => s?.visible && s.activeRows > 0);
              const dInfo = plot.getDensityInfo();
              const areaOk = !expectArea || dInfo.kind === 'exact' || dInfo.kind === 'estimate';
              if (
                !st.isTransitioning &&
                !st.hasPendingLanesState &&
                st.isDiscScaleSettled !== false &&
                !rl.hasPendingUpdates &&
                shown.length > 0 &&
                (!tm ||
                  (!tm.cacheChanged &&
                    tm.loadingTiles.size === 0 &&
                    tm.queue.size === 0 &&
                    tm.queue.pending === 0 &&
                    !tm.hasPendingColumnAppends &&
                    !tm.hasPendingAreaWork)) &&
                areaOk
              ) {
                break;
              }
              await new Promise((r) => setTimeout(r, 20));
            }
            for (const sl of st.slots) {
              if (sl) sl.spawnTime = -10.0;
            }
            cr.autoExpSolved = false;
            rl.markDirty();
            await new Promise((r) =>
              requestAnimationFrame(() => requestAnimationFrame(r))
            );
          };

          const readPixels = (plot: any, includePng = false) => {
            const diag = plot[INTERNAL_DIAGNOSTICS]();
            const st = diag.tileStore;
            const cr = plot.computeRasterizer;
            const rw = plot.rendererWrapper;
            const rl = plot.renderLoop;
            const projCtx = rl.getProjectionContexts(plot.session).current;
            cr.render(rw.camera, st, undefined, projCtx);
            cr.render(rw.camera, st, undefined, projCtx);
            const c = stage.querySelector('canvas') as HTMLCanvasElement;
            const oc = document.createElement('canvas');
            oc.width = c.width;
            oc.height = c.height;
            const ctx = oc.getContext('2d')!;
            ctx.drawImage(c, 0, 0);
            return {
              w: oc.width,
              h: oc.height,
              data: ctx.getImageData(0, 0, oc.width, oc.height).data,
              pngDataUrl: includePng ? oc.toDataURL('image/png') : '',
            };
          };

          const diffPixels = (a: Uint8ClampedArray, b: Uint8ClampedArray, tol = 0) => {
            let changed = 0;
            let maxStep = 0;
            for (let i = 0; i < a.length; i += 4) {
              const dr = Math.abs(a[i] - b[i]);
              const dg = Math.abs(a[i + 1] - b[i + 1]);
              const db = Math.abs(a[i + 2] - b[i + 2]);
              const m = Math.max(dr, dg, db);
              if (m > tol) changed++;
              if (m > maxStep) maxStep = m;
            }
            return { changed, maxStep };
          };

          // ===================================================================
          // 1. Fix 1 & All Section 3 `docs/API.md` settings:
          // ===================================================================
          // 1a. `size: null` MUST NOT turn off the new default look:
          const plotSizeNull = await Deepgraph.create(stage, {
            url: shopUrl,
            powerPreference: pref,
            encoding: { size: null },
          });
          await waitPlotSettled(plotSizeNull, true);
          const vsSizeNull = plotSizeNull.getViewState();
          const densSizeNull = plotSizeNull.getDensityInfo();
          const pxDefaultBase = readPixels(plotSizeNull);

          // Settings that work IN the default look (`exposure`, `pointSize`, `flipY`, `color`, `backgroundColor`/`lightBackground`, `x`/`y`):
          plotSizeNull.setEncoding({ exposure: 2.2 });
          await waitPlotSettled(plotSizeNull, true);
          const diffExposure = diffPixels(pxDefaultBase.data, readPixels(plotSizeNull).data, 4);

          plotSizeNull.setEncoding({ exposure: 'auto', pointSize: 2.6 });
          await waitPlotSettled(plotSizeNull, true);
          const diffPointSize = diffPixels(pxDefaultBase.data, readPixels(plotSizeNull).data, 4);

          plotSizeNull.setEncoding({ pointSize: 1.0, flipY: true });
          await waitPlotSettled(plotSizeNull, true);
          const diffFlipY = diffPixels(pxDefaultBase.data, readPixels(plotSizeNull).data, 4);

          plotSizeNull.setEncoding({
            flipY: false,
            color: { field: 'revenue', scale: 'turbo', domain: [10, 500], invert: true },
          });
          await waitPlotSettled(plotSizeNull, true);
          const vsColorInDefault = plotSizeNull.getViewState();
          const diffColorInDefault = diffPixels(
            pxDefaultBase.data,
            readPixels(plotSizeNull).data,
            8
          );

          plotSizeNull.setEncoding({
            color: 'revenue',
            backgroundColor: '#f8fafc',
            lightBackground: true,
          });
          await waitPlotSettled(plotSizeNull, true);
          const vsBgInDefault = plotSizeNull.getViewState();
          const diffBgInDefault = diffPixels(pxDefaultBase.data, readPixels(plotSizeNull).data, 32);

          plotSizeNull.setEncoding({
            backgroundColor: null,
            lightBackground: false,
            x: 'items',
            y: 'profit',
          });
          // Skip 2s axis transition directly to target coordinates for deterministic check:
          const stDefault = plotSizeNull[INTERNAL_DIAGNOSTICS]().tileStore;
          stDefault.transitionStartTime = performance.now() - 5000;
          await waitPlotSettled(plotSizeNull, false);
          const vsAxesInDefault = plotSizeNull.getViewState();
          const diffAxesInDefault = diffPixels(
            pxDefaultBase.data,
            readPixels(plotSizeNull).data,
            8
          );

          plotSizeNull.setEncoding({ x: null, y: null });
          stDefault.transitionStartTime = performance.now() - 5000;
          await waitPlotSettled(plotSizeNull, true);

          // ===================================================================
          // 2. Fix 2 — `optical -> cartesian -> optical` preserves `opticalTone` & picture (`0` pixel diffs!)
          // ===================================================================
          const pxV02BeforeSwitch = readPixels(plotSizeNull);
          plotSizeNull.setEncoding({ pipeline: 'cartesian' });
          await waitPlotSettled(plotSizeNull, false);
          const vsV02Away = plotSizeNull.getViewState();
          plotSizeNull.setEncoding({ pipeline: 'optical' });
          await waitPlotSettled(plotSizeNull, true);
          const vsV02Back = plotSizeNull.getViewState();
          const densV02Back = plotSizeNull.getDensityInfo();
          const pxV02AfterBack = readPixels(plotSizeNull);
          const v02RoundTripDiff = diffPixels(pxV02BeforeSwitch.data, pxV02AfterBack.data, 0);
          plotSizeNull.destroy();

          // 1b. `opticalTone` given at `create()` (2026-12-30_08_AUDIT #2) MUST open in the new default look
          //     with that tone (`exact` density + `1%..99%` range), while `opticalTone: null` opts out to `'cartesian'`:
          const plotToneCreate = await Deepgraph.create(stage, {
            url: shopUrl,
            powerPreference: pref,
            encoding: {
              opticalTone: {
                fluxModel: {},
                arcsinhStretch: { saturation: 1.2 },
              },
            },
          });
          await waitPlotSettled(plotToneCreate, true);
          const vsToneCreate = plotToneCreate.getViewState();
          const densToneCreate = plotToneCreate.getDensityInfo();
          plotToneCreate.destroy();

          const plotNullToneCreate = await Deepgraph.create(stage, {
            url: shopUrl,
            powerPreference: pref,
            encoding: { opticalTone: null },
          });
          await waitPlotSettled(plotNullToneCreate, false);
          const vsNullToneCreate = plotNullToneCreate.getViewState();
          plotNullToneCreate.destroy();

          // Classic-look settings on v0.2 (`pointShape: 'disc'`, `maxDiscPixels`, `pointOpacity`, `smoothingKernel`, `size`, `zoomBalance`, `aggregation`):
          const plotDisc = await Deepgraph.create(stage, {
            url: shopUrl,
            powerPreference: pref,
            encoding: { pointShape: 'disc', pointSize: 3.0 },
          });
          await waitPlotSettled(plotDisc, false);
          const vsDisc = plotDisc.getViewState();
          const pxDisc = readPixels(plotDisc);
          plotDisc.setEncoding({ pointShape: 'soft' });
          await waitPlotSettled(plotDisc, false);
          const diffDiscVsSoft = diffPixels(pxDisc.data, readPixels(plotDisc).data, 4);

          plotDisc.setEncoding({ pointShape: 'disc', pointSize: 5.0, maxDiscPixels: 10_000 });
          await waitPlotSettled(plotDisc, false);
          const pxDiscCap4 = readPixels(plotDisc);
          plotDisc.setEncoding({ maxDiscPixels: null });
          await waitPlotSettled(plotDisc, false);
          const diffMaxDiscPixels = diffPixels(pxDiscCap4.data, readPixels(plotDisc).data, 8);
          plotDisc.destroy();

          const plotSizezb = await Deepgraph.create(stage, {
            url: shopUrl,
            powerPreference: pref,
            encoding: { size: { field: 'items', range: [0.5, 1.5] }, zoomBalance: 0.0 },
          });
          await waitPlotSettled(plotSizezb, false);
          const vsSizeNonNull = plotSizezb.getViewState();
          const pxSizeSmall = readPixels(plotSizezb);
          plotSizezb.setEncoding({ size: { field: 'items', range: [2.0, 9.0] } });
          await waitPlotSettled(plotSizezb, false);
          const diffSizeRange = diffPixels(pxSizeSmall.data, readPixels(plotSizezb).data, 4);

          plotSizezb.setViewport({ zoom: plotSizezb.getViewport().zoom * 4.0 });
          await waitPlotSettled(plotSizezb, false);
          const pxZb0 = readPixels(plotSizezb);
          plotSizezb.setEncoding({ zoomBalance: 1.0 });
          await waitPlotSettled(plotSizezb, false);
          const diffZoomBalance = diffPixels(pxZb0.data, readPixels(plotSizezb).data, 4);
          plotSizezb.destroy();

          const plotAgg = await Deepgraph.create(stage, {
            url: shopUrl,
            powerPreference: pref,
            encoding: { aggregation: 'points' },
          });
          await waitPlotSettled(plotAgg, false);
          const vsAggPoints = plotAgg.getViewState();
          const pxAggPoints = readPixels(plotAgg);
          plotAgg.setEncoding({ aggregation: 'mean_field' });
          await waitPlotSettled(plotAgg, true);
          const diffAggregation = diffPixels(pxAggPoints.data, readPixels(plotAgg).data, 8);
          plotAgg.destroy();

          const plotOp = await Deepgraph.create(stage, {
            url: shopUrl,
            powerPreference: pref,
            encoding: { pointOpacity: 0.06 },
          });
          await waitPlotSettled(plotOp, false);
          const vsOp = plotOp.getViewState();
          const pxOpLow = readPixels(plotOp);
          plotOp.setEncoding({ pointOpacity: 0.95 });
          await waitPlotSettled(plotOp, false);
          const diffPointOpacity = diffPixels(pxOpLow.data, readPixels(plotOp).data, 8);
          plotOp.destroy();

          const plotKernel = await Deepgraph.create(stage, {
            url: shopUrl,
            powerPreference: pref,
            encoding: { smoothingKernel: 0 },
          });
          await waitPlotSettled(plotKernel, true);
          const vsKernel = plotKernel.getViewState();
          const pxKernel0 = readPixels(plotKernel);
          plotKernel.setEncoding({ smoothingKernel: 2 });
          await waitPlotSettled(plotKernel, true);
          const diffSmoothingKernel = diffPixels(pxKernel0.data, readPixels(plotKernel).data, 4);
          plotKernel.destroy();

          // Fix 2 on `.arrowtiles 0.1` with custom `opticalTone`:
          const customV01Tone = {
            overviewContrast: {
              logZoomFade: [1.0, 5.0] as [number, number],
              sizeRamp: [0.0, 1.0] as [number, number],
              sizeGain: [1.8, 2.4] as [number, number],
              opacityRamp: [0.0, 1.0] as [number, number],
              opacityGain: [2.2, 3.0] as [number, number],
            },
          };
          const plotV01 = await Deepgraph.create(stage, {
            url: v01Url,
            powerPreference: pref,
            encoding: {
              pipeline: 'optical',
              color: { field: 'val_f32', scale: 'turbo' },
              size: { field: 'sort_val' },
              opticalTone: customV01Tone,
            },
          });
          await waitPlotSettled(plotV01, false);
          const pxV01Before = readPixels(plotV01);
          plotV01.setEncoding({ pipeline: 'cartesian' });
          await waitPlotSettled(plotV01, false);
          plotV01.setEncoding({ pipeline: 'optical' });
          await waitPlotSettled(plotV01, false);
          const vsV01Back = plotV01.getViewState();
          const pxV01After = readPixels(plotV01);
          const v01RoundTripDiff = diffPixels(pxV01Before.data, pxV01After.data, 0);
          plotV01.destroy();

          // ===================================================================
          // 3. Fix 3 — Dark tables (`(x, y)`-only, constant numeric, single-category, all-null, `color: null`)
          // ===================================================================
          const measureForegroundStats = (
            img: Uint8ClampedArray,
            bgRgb: [number, number, number]
          ) => {
            let fgCount = 0;
            let maxLum = 0;
            let minLum = 255;
            let purplePixels = 0;
            let maxChannelSpread = 0;
            for (let i = 0; i < img.length; i += 4) {
              const r = img[i];
              const g = img[i + 1];
              const b = img[i + 2];
              const distBg = Math.max(
                Math.abs(r - bgRgb[0]),
                Math.abs(g - bgRgb[1]),
                Math.abs(b - bgRgb[2])
              );
              if (distBg >= 24) {
                fgCount++;
                const lum = 0.299 * r + 0.587 * g + 0.114 * b;
                if (lum > maxLum) maxLum = lum;
                if (lum < minLum) minLum = lum;
                // Viridis(0) dark purple has R~68, G~1, B~84 (G << R and G << B):
                if (b - g > 35 && r - g > 25) purplePixels++;
                const spread = Math.max(r, g, b) - Math.min(r, g, b);
                if (spread > maxChannelSpread) maxChannelSpread = spread;
              }
            }
            return { fgCount, maxLum, minLum, purplePixels, maxChannelSpread };
          };

          const plotXy = await Deepgraph.create(stage, {
            url: xyUrl,
            powerPreference: pref,
          });
          await waitPlotSettled(plotXy, true);
          const vsXyDark = plotXy.getViewState();
          const densXyDark = plotXy.getDensityInfo();
          const pxXyDark = readPixels(plotXy, true);
          const statsXyDark = measureForegroundStats(pxXyDark.data, [17, 17, 17]);

          plotXy.setEncoding({ lightBackground: true, backgroundColor: '#ffffff' });
          await waitPlotSettled(plotXy, true);
          const pxXyWhite = readPixels(plotXy, true);
          const statsXyWhite = measureForegroundStats(pxXyWhite.data, [255, 255, 255]);
          plotXy.destroy();

          const plotConst = await Deepgraph.create(stage, {
            url: constUrl,
            powerPreference: pref,
          });
          await waitPlotSettled(plotConst, true);
          const pxConstNumDark = readPixels(plotConst, true);
          const statsConstNumDark = measureForegroundStats(pxConstNumDark.data, [17, 17, 17]);

          plotConst.setEncoding({ color: 'const_cat' });
          await waitPlotSettled(plotConst, true);
          const statsConstCatDark = measureForegroundStats(
            readPixels(plotConst).data,
            [17, 17, 17]
          );

          plotConst.setEncoding({ color: 'empty_metric' });
          await waitPlotSettled(plotConst, true);
          const statsAllNullDark = measureForegroundStats(
            readPixels(plotConst).data,
            [17, 17, 17]
          );

          plotConst.setEncoding({
            pipeline: 'optical',
            color: null,
            lightBackground: true,
            backgroundColor: '#ffffff',
          });
          await waitPlotSettled(plotConst, true);
          const pxColorNullWhite = readPixels(plotConst, true);
          const statsColorNullWhite = measureForegroundStats(
            pxColorNullWhite.data,
            [255, 255, 255]
          );
          plotConst.destroy();

          // 3b. Missing values (`NaN`, 2026-12-30_08_AUDIT #1) in a multi-value numeric column render quiet mid-grey
          //     (`vec3(0.42, 0.42, 0.46)`), strictly quieter/dimmer than valid coloured dots and dark-table neutral `#d1d6db`:
          const plotHalfMissing = await Deepgraph.create(stage, {
            url: constUrl,
            powerPreference: pref,
            encoding: {
              color: { field: 'const_num', scale: 'viridis', domain: [0, 100] },
            },
          });
          await waitPlotSettled(plotHalfMissing, false);
          {
            const hmDiag = plotHalfMissing[INTERNAL_DIAGNOSTICS]();
            const hmStore = hmDiag.tileStore;
            const hmDev = plotHalfMissing.rendererWrapper.device;
            for (const sl of hmStore.slots) {
              if (!sl || !sl.visible) continue;
              const xyGpu = sl.buffers.get('xy_u16');
              const cGpu = sl.buffers.get('const_num');
              if (!xyGpu || !cGpu || sl.activeRows <= 0) continue;
              // Read `xy_u16` via staging buffer so left half (`x < 0.5`) gets `NaN` (missing) and right half (`x >= 0.5`) gets `85.0`:
              const nRows = sl.activeRows;
              const stg = hmDev.createBuffer({
                size: nRows * 4,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
              });
              const enc = hmDev.createCommandEncoder();
              enc.copyBufferToBuffer(xyGpu, 0, stg, 0, nRows * 4);
              hmDev.queue.submit([enc.finish()]);
              await stg.mapAsync(GPUMapMode.READ);
              const xyU32 = new Uint32Array(stg.getMappedRange(0, nRows * 4));
              const colVals = new Float32Array(Math.floor(cGpu.size / 4));
              const cOrig = hmStore.colOrigins['const_num'] ?? 0;
              for (let r = 0; r < nRows; r++) {
                const ux = (xyU32[r] & 0xffff) / 65535;
                const gx = sl.tileOffsetX + ux * sl.tileScale;
                colVals[r] = gx < 0.5 ? Number.NaN : 85.0 - cOrig;
              }
              stg.unmap();
              stg.destroy();
              hmDev.queue.writeBuffer(cGpu, 0, colVals);
            }
            plotHalfMissing.computeRasterizer.autoExpSolved = false;
            plotHalfMissing.renderLoop.markDirty();
          }
          const pxHalfMissing = readPixels(plotHalfMissing);
          let missingCount = 0;
          let missingLumSum = 0;
          let missingMaxSpread = 0;
          let validCount = 0;
          let validLumSum = 0;
          for (let py = 0; py < pxHalfMissing.h; py++) {
            for (let px = 0; px < pxHalfMissing.w; px++) {
              const idx = (py * pxHalfMissing.w + px) * 4;
              const r = pxHalfMissing.data[idx];
              const g = pxHalfMissing.data[idx + 1];
              const b = pxHalfMissing.data[idx + 2];
              const distBg = Math.max(Math.abs(r - 17), Math.abs(g - 17), Math.abs(b - 17));
              if (distBg < 16) continue;
              const lum = 0.299 * r + 0.587 * g + 0.114 * b;
              const spread = Math.max(r, g, b) - Math.min(r, g, b);
              if (px < pxHalfMissing.w / 2 - 12) {
                missingCount++;
                missingLumSum += lum;
                if (spread > missingMaxSpread) missingMaxSpread = spread;
              } else if (px > pxHalfMissing.w / 2 + 12) {
                validCount++;
                validLumSum += lum;
              }
            }
          }
          const halfMissingStats = {
            missingCount,
            missingMeanLum: missingCount > 0 ? missingLumSum / missingCount : 0,
            missingMaxSpread,
            validCount,
            validMeanLum: validCount > 0 ? validLumSum / validCount : 0,
          };
          plotHalfMissing.destroy();

          return {
            vsSizeNull,
            densSizeNull,
            vsToneCreate,
            densToneCreate,
            vsNullToneCreate,
            diffExposure,
            diffPointSize,
            diffFlipY,
            vsColorInDefault,
            diffColorInDefault,
            vsBgInDefault,
            diffBgInDefault,
            vsAxesInDefault,
            diffAxesInDefault,
            vsV02Away,
            vsV02Back,
            densV02Back,
            v02RoundTripDiff,
            vsDisc,
            diffDiscVsSoft,
            diffMaxDiscPixels,
            vsSizeNonNull,
            diffSizeRange,
            diffZoomBalance,
            vsAggPoints,
            diffAggregation,
            vsOp,
            diffPointOpacity,
            vsKernel,
            diffSmoothingKernel,
            vsV01Back,
            v01RoundTripDiff,
            vsXyDark,
            densXyDark,
            statsXyDark,
            statsXyWhite,
            statsConstNumDark,
            statsConstCatDark,
            statsAllNullDark,
            statsColorNullWhite,
            halfMissingStats,
            xyDarkPng: pxXyDark.pngDataUrl,
            xyWhitePng: pxXyWhite.pngDataUrl,
            constNumDarkPng: pxConstNumDark.pngDataUrl,
            colorNullWhitePng: pxColorNullWhite.pngDataUrl,
            gpu: getGpuStats(),
          };
        },
        {
          shopUrl,
          xyUrl,
          constUrl,
          v01Url,
          pref: expectedPowerPref,
        }
      );

      // Fix 1 & Section 3 settings assertions:
      expect(res.vsSizeNull.pipeline).toBe('optical');
      expect(Boolean(res.vsSizeNull.opticalTone?.fluxModel)).toBe(true);
      expect(res.densSizeNull.kind).toBe('exact');
      expect(res.vsToneCreate.pipeline).toBe('optical');
      expect(res.vsToneCreate.sizeField).toBe('');
      expect(res.vsToneCreate.opticalTone?.arcsinhStretch?.saturation).toBe(1.2);
      expect(res.densToneCreate.kind).toBe('exact');
      expect(res.vsNullToneCreate.pipeline).toBe('cartesian');
      expect(res.vsNullToneCreate.opticalTone).toBeNull();
      expect(res.diffExposure.changed).toBeGreaterThan(200);
      expect(res.diffPointSize.changed).toBeGreaterThan(200);
      expect(res.diffFlipY.changed).toBeGreaterThan(200);
      expect(res.vsColorInDefault.pipeline).toBe('optical');
      expect(res.diffColorInDefault.changed).toBeGreaterThan(200);
      expect(res.vsBgInDefault.pipeline).toBe('optical');
      expect(res.vsBgInDefault.lightBackground).toBe(true);
      expect(res.diffBgInDefault.changed).toBeGreaterThan(10_000);
      expect(res.vsAxesInDefault.pipeline).toBe('optical');
      expect(res.diffAxesInDefault.changed).toBeGreaterThan(200);

      expect(res.vsDisc.pipeline).toBe('cartesian');
      expect(res.vsDisc.aggregation).toBe('points');
      expect(res.vsDisc.pointShape).toBe('disc');
      expect(res.diffDiscVsSoft.changed).toBeGreaterThan(100);
      expect(res.diffMaxDiscPixels.changed).toBeGreaterThan(100);

      expect(res.vsSizeNonNull.pipeline).toBe('cartesian');
      expect(res.vsSizeNonNull.aggregation).toBe('points');
      expect(res.diffSizeRange.changed).toBeGreaterThan(100);
      expect(res.diffZoomBalance.changed).toBeGreaterThan(50);

      expect(res.vsAggPoints.pipeline).toBe('cartesian');
      expect(res.vsAggPoints.aggregation).toBe('points');
      expect(res.diffAggregation.changed).toBeGreaterThan(100);

      expect(res.vsOp.pipeline).toBe('cartesian');
      expect(res.vsOp.aggregation).toBe('points');
      expect(res.diffPointOpacity.changed).toBeGreaterThan(500);

      expect(res.vsKernel.pipeline).toBe('cartesian');
      expect(res.vsKernel.aggregation).toBe('mean_field');
      expect(res.diffSmoothingKernel.changed).toBeGreaterThan(100);

      // Fix 2 assertions (`0` changed pixels on BOTH v0.2 and v0.1 after `optical -> cartesian -> optical`):
      expect(res.vsV02Away.pipeline).toBe('cartesian');
      expect(res.vsV02Back.pipeline).toBe('optical');
      expect(Boolean(res.vsV02Back.opticalTone?.fluxModel)).toBe(true);
      expect(res.densV02Back.kind).toBe('exact');
      expect(res.v02RoundTripDiff.changed).toBe(0);

      expect(res.vsV01Back.pipeline).toBe('optical');
      expect(Boolean(res.vsV01Back.opticalTone?.overviewContrast)).toBe(true);
      expect(res.v01RoundTripDiff.changed).toBe(0);

      // Fix 3 assertions (300 small towns clearly visible in neutral light/dark colour, 0 dark-purple pixels):
      expect(res.vsXyDark.colorField).toBe('');
      expect(res.densXyDark.kind).toBe('exact');
      for (const sDark of [
        res.statsXyDark,
        res.statsConstNumDark,
        res.statsAllNullDark,
      ]) {
        expect(sDark.fgCount).toBeGreaterThan(150);
        expect(sDark.maxLum).toBeGreaterThan(145);
        expect(sDark.purplePixels).toBe(0);
        expect(sDark.maxChannelSpread).toBeLessThanOrEqual(20);
      }
      // Single-category categorical column renders its bright Tableau `#4e79a7` legend blue (0 Viridis purple):
      expect(res.statsConstCatDark.fgCount).toBeGreaterThan(150);
      expect(res.statsConstCatDark.maxLum).toBeGreaterThan(110);
      expect(res.statsConstCatDark.purplePixels).toBe(0);
      for (const sWhite of [res.statsXyWhite, res.statsColorNullWhite]) {
        expect(sWhite.fgCount).toBeGreaterThan(150);
        expect(sWhite.minLum).toBeLessThan(120);
        expect(sWhite.purplePixels).toBe(0);
        expect(sWhite.maxChannelSpread).toBeLessThanOrEqual(20);
      }

      expect(res.halfMissingStats.missingCount).toBeGreaterThan(40);
      expect(res.halfMissingStats.validCount).toBeGreaterThan(40);
      expect(res.halfMissingStats.missingMaxSpread).toBeLessThanOrEqual(15);
      expect(res.halfMissingStats.missingMeanLum).toBeLessThan(res.halfMissingStats.validMeanLum);
      expect(res.halfMissingStats.missingMeanLum).toBeLessThan(res.statsXyDark.maxLum * 0.72);

      expect(res.gpu.liveDevices).toBe(0);
      expect(res.gpu.liveBuffers).toBe(0);
      expect(res.gpu.liveBytes).toBe(0);

      // Optional PNG proof write to disk (plain fs.writeFileSync, never printed as base64):
      const fixProofDir = process.env.DEEPGRAPH_PART3_FIX_PROOF_DIR;
      if (fixProofDir) {
        fs.mkdirSync(fixProofDir, { recursive: true });
        const savePng = (name: string, dataUrl: string) => {
          const b64 = dataUrl.replace(/^data:image\/png;base64,/, '');
          fs.writeFileSync(path.join(fixProofDir, name), Buffer.from(b64, 'base64'));
        };
        savePng('part3_fix3_300towns_xy_only_dark.png', res.xyDarkPng);
        savePng('part3_fix3_300towns_xy_only_white.png', res.xyWhitePng);
        savePng('part3_fix3_300towns_const_num_dark.png', res.constNumDarkPng);
        savePng('part3_fix3_300towns_color_null_white.png', res.colorNullWhitePng);
      }

      // 4. Verify `examples/embed.html` renders `.arrowtiles v0.2` (with `"area"` grids) in the new default density-accurate look!
      const powerQuery = allowDgpu ? 'high' : 'low';
      await page.goto(
        `/examples/embed.html?file=${encodeURIComponent(embedModelUrl)}&power=${powerQuery}`,
        { waitUntil: 'domcontentloaded' }
      );
      await page.waitForFunction(
        () => Boolean((window as any).__embedPlot?.getMetadata()?.version === '0.2'),
        null,
        { timeout: 15000 }
      );
      const embedV02State = await page.evaluate(async () => {
        const plot = (window as any).__embedPlot;
        const deadline = performance.now() + 10000;
        while (performance.now() < deadline) {
          if (plot.getDensityInfo().kind === 'exact') break;
          await new Promise((r) => setTimeout(r, 30));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const vs = plot.getViewState();
        const dens = plot.getDensityInfo();
        plot.destroy();
        return {
          pipeline: vs.pipeline,
          hasFluxModel: Boolean(vs.opticalTone?.fluxModel),
          densityKind: dens.kind,
        };
      });
      expect(embedV02State.pipeline).toBe('optical');
      expect(embedV02State.hasFluxModel).toBe(true);
      expect(embedV02State.densityKind).toBe('exact');

      expect(pageErrors).toEqual([]);
      expect(consoleErrors).toEqual([]);
    } finally {
      await rangeSrv.close();
    }
  });

  test('Part 4 — Screen-block light vs. ground-truth counts across ordinary tables and chained actions', async ({
    page,
  }, testInfo) => {
    test.setTimeout(180_000);
    const pref = testInfo.project.name.includes('discrete')
      ? 'high-performance'
      : 'low-power';

    const shop = buildShopSalesV02Archive(320_000, {
      maxZoom: 3,
      tileCapacity: 5_000,
      wholesaleOutlierRate: 0.004,
      retainTruthRows: true,
    });
    const shopTruth = shop.truthRows!;
    const cities = buildRegionalCitiesV02Archive(200_000, 3_500);

    // Precompute exact per-row filter masks in Node (DuckDB-equivalent ground truth)
    const items1To3Mask = new Uint8Array(shop.totalRows);
    const elecHomeItems1To3Mask = new Uint8Array(shop.totalRows);
    for (let i = 0; i < shop.totalRows; i++) {
      const inItems = shopTruth.items[i] >= 1 && shopTruth.items[i] <= 3;
      if (inItems) {
        items1To3Mask[i] = 1;
        const d = shopTruth.dept[i];
        if (d === 0 || d === 1) elecHomeItems1To3Mask[i] = 1;
      }
    }
    const northEastMask = new Uint8Array(cities.totalRows);
    for (let i = 0; i < cities.totalRows; i++) {
      const r = cities.region[i];
      if (r === 0 || r === 2) northEastMask[i] = 1;
    }

    const rangeSrv = await attachSameOriginRangeRouter(page);
    const pageErrors: string[] = [];
    const consoleErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => {
      if (m.type() === 'error') consoleErrors.push(m.text());
    });

    try {
      const urlShop = rangeSrv.registerBuffer('part4_shop_blocks.arrowtiles', shop.archive);
      const urlCities = rangeSrv.registerBuffer('part4_cities_blocks.arrowtiles', cities.archive);

      await page.setViewportSize({ width: 960, height: 640 });
      await page.route('**/__v02_part4_blocks.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: '<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#0d1117;"><div id="stage" style="width:960px;height:640px;background:#0d1117;"></div></body></html>',
        });
      });
      await page.goto('/__v02_part4_blocks.html', { waitUntil: 'domcontentloaded' });
      const igpuGuard = await page.evaluate(async (p) => {
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: p });
        if (!adapter) throw new Error('WebGPU adapter unavailable');
        const info: any = (adapter as any).info || {};
        return {
          vendor: String(info.vendor || '').toLowerCase(),
          isFallbackAdapter: Boolean((adapter as any).isFallbackAdapter),
        };
      }, pref);
      if (!allowDgpu) expect(igpuGuard.vendor).not.toBe('nvidia');
      expect(igpuGuard.isFallbackAdapter).toBe(false);

      // 1. Chained action sequence on ordinary retail shop_sales table (320,000 rows, Z=0..3):
      //    open (count=1) -> range filter (items 1..3) -> combined category+range filter ->
      //    clear filter + unsummarized weight (items) -> summarized nullable weight (revenue) ->
      //    2.5x zoom + range filter -> fitView + clear filter + back to count=1 default view!
      const shopReadings = await page.evaluate(
        async ({ u, p }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { readScreenBlockLight } = await import('/tests/helpers/screenBlockLight.ts');

          const stage = document.getElementById('stage')!;
          const plot = await Deepgraph.create(stage, {
            url: u,
            powerPreference: p,
          });
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const store = diag.tileStore;
          const cr = (plot as any).computeRasterizer;
          const rl = (plot as any).renderLoop;
          const rw = (plot as any).rendererWrapper;
          const dev: GPUDevice = rw.device;

          const waitSettled = async (needArea = true) => {
            await new Promise((r) => requestAnimationFrame(r));
            const dl = performance.now() + 25_000;
            while (
              performance.now() < dl &&
              (store.getActivePointsCount() === 0 ||
                rl.overlayDirty ||
                rl.framesInFlight > 0 ||
                rl.hasPendingUpdates ||
                tm.cacheChanged ||
                tm.loadingTiles.size > 0 ||
                tm.hasPendingColumnAppends ||
                tm.hasPendingAreaWork ||
                store.hasPendingLanesState ||
                (needArea && cr.areaCellsBuffer === null))
            ) {
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            await dev.queue.onSubmittedWorkDone();
          };

          await waitSettled(true);
          const step1OverviewCount = await readScreenBlockLight(plot, { blockPx: 20 });

          await plot.setFilter({ ranges: { items: [1, 3] } });
          await waitSettled(true);
          const step2FilteredItems1To3 = await readScreenBlockLight(plot, { blockPx: 20 });

          await plot.setFilter({
            ranges: { items: [1, 3] },
            categories: { department: ['Electronics', 'Home'] },
          });
          await waitSettled(true);
          const step3FilteredDeptAndItems = await readScreenBlockLight(plot, { blockPx: 20 });

          plot.setFilter(null);
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'department' },
            size: { field: 'items' },
            opticalTone: { fluxModel: { sampleGain: 'local' } },
          });
          await waitSettled(true);
          const step4UnsummarizedItemsWeight = await readScreenBlockLight(plot, { blockPx: 20 });

          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'revenue', scale: 'viridis' },
            size: { field: 'revenue' },
            opticalTone: { fluxModel: { sampleGain: 'local' } },
          });
          await waitSettled(true);
          const step5SummarizedRevenueWeight = await readScreenBlockLight(plot, { blockPx: 20 });

          const baseVp = plot.getViewport();
          plot.setViewport({ x: 50.0, y: 58.0, zoom: baseVp.zoom * 2.5 });
          plot.setFilter({ ranges: { items: [1, 3] } });
          await waitSettled(true);
          const step6ZoomedFilteredRevenue = await readScreenBlockLight(plot, { blockPx: 20 });

          plot.setFilter(null);
          plot.setEncoding({
            color: { field: 'department' },
            size: null,
          });
          plot.fitView();
          await waitSettled(true);
          const step7ReturnedOverviewCount = await readScreenBlockLight(plot, { blockPx: 20 });

          plot.destroy();
          return {
            step1OverviewCount,
            step2FilteredItems1To3,
            step3FilteredDeptAndItems,
            step4UnsummarizedItemsWeight,
            step5SummarizedRevenueWeight,
            step6ZoomedFilteredRevenue,
            step7ReturnedOverviewCount,
          };
        },
        { u: urlShop, p: pref }
      );

      const s1 = compareScreenBlockLightAgainstTruth(shopReadings.step1OverviewCount, {
        nx: shopTruth.nx,
        ny: shopTruth.ny,
      });
      const s2 = compareScreenBlockLightAgainstTruth(shopReadings.step2FilteredItems1To3, {
        nx: shopTruth.nx,
        ny: shopTruth.ny,
        selectedMask: items1To3Mask,
      });
      const s3 = compareScreenBlockLightAgainstTruth(shopReadings.step3FilteredDeptAndItems, {
        nx: shopTruth.nx,
        ny: shopTruth.ny,
        selectedMask: elecHomeItems1To3Mask,
      });
      const s4 = compareScreenBlockLightAgainstTruth(shopReadings.step4UnsummarizedItemsWeight, {
        nx: shopTruth.nx,
        ny: shopTruth.ny,
        weights: shopTruth.items,
      });
      const s5 = compareScreenBlockLightAgainstTruth(shopReadings.step5SummarizedRevenueWeight, {
        nx: shopTruth.nx,
        ny: shopTruth.ny,
        weights: shopTruth.revenue,
      });
      const s6 = compareScreenBlockLightAgainstTruth(shopReadings.step6ZoomedFilteredRevenue, {
        nx: shopTruth.nx,
        ny: shopTruth.ny,
        weights: shopTruth.revenue,
        selectedMask: items1To3Mask,
      });
      const s7 = compareScreenBlockLightAgainstTruth(shopReadings.step7ReturnedOverviewCount, {
        nx: shopTruth.nx,
        ny: shopTruth.ny,
      });

      expect(s1.loadedRows).toBeLessThan(shop.totalRows * 0.35);
      expect(s1.densityInfo).toMatchObject({ kind: 'exact', reason: 'area_counts_and_sums' });
      expect(s2.densityInfo).toMatchObject({ kind: 'estimate', reason: 'row_filter' });
      expect(s3.densityInfo).toMatchObject({ kind: 'estimate', reason: 'row_filter' });
      expect(s4.densityInfo).toMatchObject({ kind: 'estimate', reason: 'missing_column_sums' });
      expect(s5.densityInfo).toMatchObject({ kind: 'exact', reason: 'area_counts_and_sums' });
      expect(s6.densityInfo).toMatchObject({ kind: 'estimate', reason: 'row_filter' });
      expect(s7.densityInfo).toMatchObject({ kind: 'exact', reason: 'area_counts_and_sums' });

      for (const [label, cmp] of [
        ['shop step1 overview count', s1],
        ['shop step2 filtered items 1..3', s2],
        ['shop step3 filtered dept+items', s3],
        ['shop step4 unsummarized items weight', s4],
        ['shop step5 summarized revenue weight', s5],
        ['shop step6 zoomed+filtered revenue', s6],
        ['shop step7 returned overview count', s7],
      ] as const) {
        expect(cmp.relTotalError, `${label} total error`).toBeLessThan(0.01);
        expect(cmp.misplacedLightFraction, `${label} misplaced share`).toBeLessThan(0.03);
        expect(cmp.relHalfL1Error, `${label} half-L1 error`).toBeLessThan(0.03);
        expect(cmp.checkedWindows, `${label} checked 8x8 windows`).toBeGreaterThan(0);
        expect(cmp.maxWindowRelError, `${label} worst 8x8 window error`).toBeLessThan(0.3);
      }
      // Chained round-trip returns to the identical screen-block total within 0.05%!
      expect(Math.abs(s7.gpuTotal - s1.gpuTotal) / s1.gpuTotal).toBeLessThan(0.0005);

      // 2. Second ordinary table: regional_cities (200,000 rows across 8 dense city cores + rural towns):
      //    overview count=1 -> region filter -> unsummarized households -> 2.4x zoom -> fitView,
      //    plus negative-control planted 80x80 black square (canvas px x 630..709, y 70..149) on overview!
      const cityReadings = await page.evaluate(
        async ({ u, p }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { readScreenBlockLight } = await import('/tests/helpers/screenBlockLight.ts');

          const stage = document.getElementById('stage')!;
          stage.innerHTML = '';
          const plot = await Deepgraph.create(stage, {
            url: u,
            powerPreference: p,
          });
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const store = diag.tileStore;
          const cr = (plot as any).computeRasterizer;
          const rl = (plot as any).renderLoop;
          const rw = (plot as any).rendererWrapper;
          const dev: GPUDevice = rw.device;

          const waitSettled = async () => {
            await new Promise((r) => requestAnimationFrame(r));
            const dl = performance.now() + 25_000;
            while (
              performance.now() < dl &&
              (store.getActivePointsCount() === 0 ||
                rl.overlayDirty ||
                rl.framesInFlight > 0 ||
                rl.hasPendingUpdates ||
                tm.cacheChanged ||
                tm.loadingTiles.size > 0 ||
                tm.hasPendingColumnAppends ||
                tm.hasPendingAreaWork ||
                store.hasPendingLanesState ||
                cr.areaCellsBuffer === null)
            ) {
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            await dev.queue.onSubmittedWorkDone();
          };

          await waitSettled();
          const c1Overview = await readScreenBlockLight(plot, { blockPx: 20 });
          const c1BlackSquare80 = await readScreenBlockLight(plot, {
            blockPx: 20,
            blackoutRect: { minPx: 630, maxPx: 709, minPy: 70, maxPy: 149 },
          });

          await plot.setFilter({ categories: { region: ['North', 'East'] } });
          await waitSettled();
          const c2RegionFilter = await readScreenBlockLight(plot, { blockPx: 20 });

          plot.setFilter(null);
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'residents', scale: 'viridis' },
            size: { field: 'households' },
            opticalTone: { fluxModel: { sampleGain: 'local' } },
          });
          await waitSettled();
          const c3UnsummarizedHouseholds = await readScreenBlockLight(plot, { blockPx: 20 });

          const vp0 = plot.getViewport();
          plot.setViewport({ x: 58.0, y: 51.0, zoom: vp0.zoom * 2.4 });
          await waitSettled();
          const c4ZoomedHouseholds = await readScreenBlockLight(plot, { blockPx: 20 });

          plot.destroy();
          const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
          const gpuStats = getGpuStats();
          return {
            c1Overview,
            c1BlackSquare80,
            c2RegionFilter,
            c3UnsummarizedHouseholds,
            c4ZoomedHouseholds,
            gpuStats,
          };
        },
        { u: urlCities, p: pref }
      );

      const c1 = compareScreenBlockLightAgainstTruth(cityReadings.c1Overview, {
        nx: cities.nx,
        ny: cities.ny,
      });
      const c1BlackSquare = compareScreenBlockLightAgainstTruth(cityReadings.c1BlackSquare80, {
        nx: cities.nx,
        ny: cities.ny,
      });
      const c2 = compareScreenBlockLightAgainstTruth(cityReadings.c2RegionFilter, {
        nx: cities.nx,
        ny: cities.ny,
        selectedMask: northEastMask,
      });
      const c3 = compareScreenBlockLightAgainstTruth(cityReadings.c3UnsummarizedHouseholds, {
        nx: cities.nx,
        ny: cities.ny,
        weights: cities.households,
      });
      const c4 = compareScreenBlockLightAgainstTruth(cityReadings.c4ZoomedHouseholds, {
        nx: cities.nx,
        ny: cities.ny,
        weights: cities.households,
      });

      console.log(
        '[Part 4 Screen-Block Light Summary]',
        JSON.stringify({
          shop: [s1, s2, s3, s4, s5, s6, s7].map((c) => ({
            loaded: c.loadedRows,
            relErr: Number(c.relTotalError.toFixed(5)),
            misplaced: Number(c.misplacedLightFraction.toFixed(5)),
            winChecked: c.checkedWindows,
            maxWinErr: Number(c.maxWindowRelError.toFixed(4)),
            kind: c.densityInfo.kind,
          })),
          cities: [c1, c2, c3, c4].map((c) => ({
            loaded: c.loadedRows,
            relErr: Number(c.relTotalError.toFixed(5)),
            misplaced: Number(c.misplacedLightFraction.toFixed(5)),
            winChecked: c.checkedWindows,
            maxWinErr: Number(c.maxWindowRelError.toFixed(4)),
            kind: c.densityInfo.kind,
          })),
          plantedBlackSquare80x80: {
            relTotalErr: Number(c1BlackSquare.relTotalError.toFixed(5)),
            misplaced: Number(c1BlackSquare.misplacedLightFraction.toFixed(5)),
            winChecked: c1BlackSquare.checkedWindows,
            maxWinErr: Number(c1BlackSquare.maxWindowRelError.toFixed(4)),
            worstWindow: c1BlackSquare.worstWindow,
          },
        })
      );
      for (const [label, cmp] of [
        ['cities c1 overview count', c1],
        ['cities c2 North+East filter', c2],
        ['cities c3 unsummarized households', c3],
        ['cities c4 zoomed unsummarized households', c4],
      ] as const) {
        expect(cmp.relTotalError, `${label} total error`).toBeLessThan(0.01);
        expect(cmp.misplacedLightFraction, `${label} misplaced share`).toBeLessThan(0.03);
        expect(cmp.relHalfL1Error, `${label} half-L1 error`).toBeLessThan(0.03);
        expect(cmp.checkedWindows, `${label} checked 8x8 windows`).toBeGreaterThan(0);
        expect(cmp.maxWindowRelError, `${label} worst 8x8 window error`).toBeLessThan(0.3);
      }
      // Negative control: planted 80x80 black square at canvas px (630..709, 70..149) on regional_cities
      // slipped under the old whole-screen 1% / 3% sums, and NOW decisively trips the 30% 8x8 window limit!
      expect(c1BlackSquare.relTotalError).toBeLessThan(0.01);
      expect(c1BlackSquare.misplacedLightFraction).toBeLessThan(0.03);
      expect(c1BlackSquare.checkedWindows).toBeGreaterThan(0);
      expect(c1BlackSquare.maxWindowRelError).toBeGreaterThan(0.3);
      expect(cityReadings.gpuStats.liveDevices).toBe(0);
      expect(cityReadings.gpuStats.liveBuffers).toBe(0);
      expect(cityReadings.gpuStats.liveTextures).toBe(0);
      expect(cityReadings.gpuStats.liveBytes).toBe(0);
      expect(pageErrors).toEqual([]);
      expect(consoleErrors).toEqual([]);
    } finally {
      await rangeSrv.close();
    }
  });
});
