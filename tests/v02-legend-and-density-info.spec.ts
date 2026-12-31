import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import {
  buildEqualRowsV02Archive,
  buildNoAreaV02Archive,
  buildRegionalCitiesV02Archive,
  buildShopSalesV02Archive,
  buildSmallV01Archive,
  buildTemporalAndSmallNumbersV02Archive,
} from './helpers/v02TestArchiveBuilder.ts';
import {
  FIXTURES_DIR,
  SIBLING_ASSETS_DIR,
  allowDgpu,
  attachSameOriginRangeRouter,
  inspectArchiveBufferPieces,
  type RecordedRangeRequest,
} from './helpers/v02E2eHelpers.ts';

test.describe('Part 1 — Equal Legend Coverage, Light Totals & getDensityInfo() Runtime Truth', () => {
  test('Equal Legend Coverage (dark & white <= 0.02), True White-BG Legend Colours (<= 2/255) + Smooth Viridis Area & Filtered / Unsummarized Light Totals (< 1% on Shop Sales & LMSys)', async ({
    page,
  }, testInfo) => {
    test.setTimeout(240_000);
    const pref = testInfo.project.name.includes('discrete')
      ? 'high-performance'
      : 'low-power';

    const equalArchive = buildEqualRowsV02Archive(300_000); // 600,000 evenly spread rows (300k left + 300k right, Z=0..2)
    const shopTruth = buildShopSalesV02Archive(180_000); // 180,000 retail rows (dept, nullable/outlier revenue, unsummarized items, negative profit)

    const noAreaV02Archive = buildNoAreaV02Archive(512);
    const lmsysLightPath = path.join(
      SIBLING_ASSETS_DIR,
      'v02_test_files',
      'lmsys_light.arrowtiles'
    );
    const hasLmsysLight = fs.existsSync(lmsysLightPath);

    const rangeSrv = await attachSameOriginRangeRouter(page);
    const urlEqual = rangeSrv.registerBuffer('equal_rows_v02.arrowtiles', equalArchive);
    const urlShop = rangeSrv.registerBuffer('shop_sales_v02.arrowtiles', shopTruth.archive);
    const urlNoAreaV02 = rangeSrv.registerBuffer('no_area_v02.arrowtiles', noAreaV02Archive);
    const urlLmsys = hasLmsysLight
      ? rangeSrv.registerFile('lmsys_light_checks.arrowtiles', lmsysLightPath)
      : null;

    try {
      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
      page.on('console', (m) => {
        if (m.type() === 'error' && !m.text().includes('favicon.ico')) {
          consoleErrors.push(m.text());
        }
      });

      await page.route('**/__v02_four_checks.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#0d1117"><div id="stage" style="width:800px;height:600px"></div></body></html>`,
        });
      });
      await page.goto('/__v02_four_checks.html', { waitUntil: 'domcontentloaded' });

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

      // =====================================================================
      // CHECK 1 & CHECK 2:
      // - Equal row counts (300k left vs 300k right) cover within <= 0.02 on BOTH dark (#0d1117) and white (#ffffff)
      //   for Blue (#4e79a7) vs Orange (#f28e2b) AND Green (#59a14f) vs Yellow (#edc948), with cover >= 0.50!
      // - Full/dense flagship areas reach exact legend sRGB colour (<= 2/255) on white (#ffffff) AND dark (#0d1117)!
      // - Smooth filled "area" cells (sampleGain: false) on Viridis match 100%-loaded dark purple without blow-out!
      // =====================================================================
      const check12AndShop = await page.evaluate(
        async ({ uEqual, uShop, uSmallPlain, p, shopExpected, wantProofPanels }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { projectDataToWorld64 } = await import('/src/core/FilterGpuResources.ts');
          const { evaluateWorkerColorRampRgb } = await import('/src/workerCodec.ts');

          const stage = document.getElementById('stage')!;
          const plot = await Deepgraph.create(stage, {
            url: uEqual,
            powerPreference: p,
            detailOffset: 0,
            backgroundColor: '#0d1117',
            lightBackground: false,
          });
          const getRefs = () => {
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const tm = diag.getTileManager();
            const store = diag.tileStore;
            const cr = (plot as any).computeRasterizer;
            const rl = (plot as any).renderLoop;
            const rw = (plot as any).rendererWrapper;
            const dev: GPUDevice = rw.device;
            return { diag, tm, store, cr, rl, rw, dev };
          };

          const waitSettled = async (needArea: boolean) => {
            await new Promise((r) => requestAnimationFrame(r));
            const dl = performance.now() + 25_000;
            while (performance.now() < dl) {
              const { tm, store, cr, rl } = getRefs();
              if (
                store.getActivePointsCount() > 0 &&
                !rl.overlayDirty &&
                rl.framesInFlight === 0 &&
                !rl.hasPendingUpdates &&
                !tm.cacheChanged &&
                tm.loadingTiles.size === 0 &&
                !tm.hasPendingColumnAppends &&
                !tm.hasPendingAreaWork &&
                !store.hasPendingLanesState &&
                (!needArea || cr.areaCellsBuffer !== null)
              ) {
                break;
              }
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            await getRefs().dev.queue.onSubmittedWorkDone();
          };

          const readCanvas = () => {
            const { store, cr, rl, rw } = getRefs();
            const projCtx = rl.getProjectionContexts((plot as any).session).current;
            cr.render(rw.camera, store, undefined, projCtx);
            const W = rw.canvas.width;
            const H = rw.canvas.height;
            const oc = document.createElement('canvas');
            oc.width = W;
            oc.height = H;
            const ctx = oc.getContext('2d', { willReadFrequently: true })!;
            ctx.drawImage(rw.canvas, 0, 0);
            const pngDataUrl = wantProofPanels ? oc.toDataURL('image/png') : '';
            return { W, H, data: ctx.getImageData(0, 0, W, H).data, pngDataUrl };
          };

          const readAccumWeightTotal = async (): Promise<number> => {
            const { store, cr, rw, dev } = getRefs();
            const W = rw.canvas.width;
            const H = rw.canvas.height;
            const byteLen = W * H * 16;
            const stg = dev.createBuffer({
              size: byteLen,
              usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            const enc = dev.createCommandEncoder();
            enc.copyBufferToBuffer(cr.accumBuffer, 0, stg, 0, byteLen);
            dev.queue.submit([enc.finish()]);
            await stg.mapAsync(GPUMapMode.READ);
            const u32 = new Uint32Array(stg.getMappedRange(0, byteLen));
            let sumW = 0;
            for (let i = 0; i < W * H; i++) {
              sumW += u32[i * 4 + 3];
            }
            stg.unmap();
            stg.destroy();
            const relZoom = rw.camera.zoom / Math.max(1e-30, rw.baseZoom);
            const zp = store.evaluateLinearFluxZoomParams(relZoom)!;
            return (sumW / zp.fluxToU32Scale) * zp.cap;
          };

          const dataToScreen = (dataX: number, dataY: number) => {
            const { rl, rw } = getRefs();
            const projCtx = rl.getProjectionContexts((plot as any).session).current;
            const { worldX, worldY } = projectDataToWorld64(dataX, dataY, projCtx);
            const cam = rw.camera;
            const camLeft = cam.position.x + cam.left / cam.zoom;
            const camRight = cam.position.x + cam.right / cam.zoom;
            const camBottom = cam.position.y + cam.bottom / cam.zoom;
            const camTop = cam.position.y + cam.top / cam.zoom;
            return {
              px: Math.round(((worldX - camLeft) / (camRight - camLeft)) * rw.canvas.width),
              py: Math.round(((camTop - worldY) / (camTop - camBottom)) * rw.canvas.height),
            };
          };

          // Measure left vs right mean coverage toward exact legend sRGB colour:
          // `cover = dot(px - bg, leg - bg) / dot(leg - bg, leg - bg)` across interior of each half!
          const measureHalfCovers = (
            px: { W: number; H: number; data: Uint8ClampedArray },
            bgRgb: [number, number, number],
            leftLeg: [number, number, number],
            rightLeg: [number, number, number]
          ) => {
            const evalDataBox = (
              dx0: number,
              dx1: number,
              dy0: number,
              dy1: number,
              leg: [number, number, number]
            ) => {
              const pA = dataToScreen(dx0, dy0);
              const pB = dataToScreen(dx1, dy1);
              const x0 = Math.max(0, Math.min(pA.px, pB.px));
              const x1 = Math.min(px.W, Math.max(pA.px, pB.px));
              const y0 = Math.max(0, Math.min(pA.py, pB.py));
              const y1 = Math.min(px.H, Math.max(pA.py, pB.py));
              const dr = leg[0] - bgRgb[0];
              const dg = leg[1] - bgRgb[1];
              const db = leg[2] - bgRgb[2];
              const denom = Math.max(1e-6, dr * dr + dg * dg + db * db);
              let sum = 0;
              let cnt = 0;
              for (let y = y0; y < y1; y++) {
                for (let x = x0; x < x1; x++) {
                  const k = (y * px.W + x) * 4;
                  const pr = px.data[k] - bgRgb[0];
                  const pg = px.data[k + 1] - bgRgb[1];
                  const pb = px.data[k + 2] - bgRgb[2];
                  sum += (pr * dr + pg * dg + pb * db) / denom;
                  cnt++;
                }
              }
              return sum / Math.max(1, cnt);
            };
            // Left data x in [5, 47], y in [8, 92] -> interior [10, 42] x [15, 85]
            // Right data x in [53, 95], y in [8, 92] -> interior [58, 90] x [15, 85]
            const leftCover = evalDataBox(10, 42, 15, 85, leftLeg);
            const rightCover = evalDataBox(58, 90, 15, 85, rightLeg);
            return {
              leftCover,
              rightCover,
              absDiff: Math.abs(leftCover - rightCover),
            };
          };

          const BLUE: [number, number, number] = [78, 121, 167]; // #4e79a7
          const ORANGE: [number, number, number] = [242, 142, 43]; // #f28e2b
          const GREEN: [number, number, number] = [89, 161, 79]; // #59a14f
          const YELLOW: [number, number, number] = [237, 201, 72]; // #edc948
          const DARK_BG: [number, number, number] = [13, 17, 23]; // #0d1117
          const WHITE_BG: [number, number, number] = [255, 255, 255]; // #ffffff

          const equalResults: Record<string, any> = {};
          let panelEqualDark = '';
          let panelEqualWhite = '';

          for (const [detailTag, detailOffset, needArea] of [
            ['partial_gain', 1, true],
            ['all_loaded', 3, false],
          ] as const) {
            for (const [bgTag, bgHex, isLight, bgRgb] of [
              ['dark', '#0d1117', false, DARK_BG],
              ['white', '#ffffff', true, WHITE_BG],
            ] as const) {
              plot.setViewOptions({
                detailOffset,
                backgroundColor: bgHex,
                lightBackground: isLight,
              });
              plot.setEncoding({
                pipeline: 'optical',
                color: { field: 'pair_bo' },
                size: null,
                opticalTone: { fluxModel: {} },
              });
              await waitSettled(needArea);
              const pxBo = readCanvas();
              if (detailTag === 'all_loaded' && bgTag === 'dark') panelEqualDark = pxBo.pngDataUrl;
              if (detailTag === 'all_loaded' && bgTag === 'white') panelEqualWhite = pxBo.pngDataUrl;
              equalResults[`bo_${detailTag}_${bgTag}`] = {
                ...measureHalfCovers(pxBo, bgRgb, BLUE, ORANGE),
                loadedRows: getRefs().store.getActivePointsCount(),
              };

              plot.setEncoding({
                pipeline: 'optical',
                color: { field: 'pair_gy' },
                size: null,
                opticalTone: { fluxModel: {} },
              });
              await waitSettled(needArea);
              const pxGy = readCanvas();
              equalResults[`gy_${detailTag}_${bgTag}`] = measureHalfCovers(
                pxGy,
                bgRgb,
                GREEN,
                YELLOW
              );
            }
          }

          // =================================================================
          // Load ordinary retail `shop_sales.arrowtiles` for Check 2 & Check 3!
          // =================================================================
          await plot.load(uShop);
          plot.fitView();

          // Check 2A: Dense flagship clusters of Blue (#4e79a7), Orange (#f28e2b), Green (#59a14f)
          // reach their EXACT legend sRGB colour (<= 2/255 steps) on WHITE (#ffffff) AND DARK (#0d1117)!
          const denseLegendDiffs: Record<string, { bestDiff: number; exactPixels: number; sampleRgb: number[] }> = {};
          for (const [bgTag, bgHex, isLight] of [
            ['white', '#ffffff', true],
            ['dark', '#0d1117', false],
          ] as const) {
            plot.setViewOptions({
              detailOffset: 1,
              backgroundColor: bgHex,
              lightBackground: isLight,
            });
            plot.setEncoding({
              pipeline: 'optical',
              color: { field: 'department' },
              size: null,
              opticalTone: { fluxModel: {} },
            });
            await waitSettled(true);
            const px = readCanvas();

            // Flagship centers in data coordinates: (22, 70), (50, 70), (78, 70)
            for (const [cName, dataX, dataY, target] of [
              ['blue', 22.0, 70.0, BLUE],
              ['orange', 50.0, 70.0, ORANGE],
              ['green', 78.0, 70.0, GREEN],
            ] as const) {
              const { px: cx, py: cy } = dataToScreen(dataX, dataY);
              let bestDiff = 999;
              let exactPixels = 0;
              let bestRgb = [0, 0, 0];
              for (let y = Math.max(0, cy - 12); y <= Math.min(px.H - 1, cy + 12); y++) {
                for (let x = Math.max(0, cx - 12); x <= Math.min(px.W - 1, cx + 12); x++) {
                  const k = (y * px.W + x) * 4;
                  const r = px.data[k], g = px.data[k + 1], b = px.data[k + 2];
                  const d = Math.max(
                    Math.abs(r - target[0]),
                    Math.abs(g - target[1]),
                    Math.abs(b - target[2])
                  );
                  if (d <= 2) exactPixels++;
                  if (d < bestDiff) {
                    bestDiff = d;
                    bestRgb = [r, g, b];
                  }
                }
              }
              denseLegendDiffs[`${cName}_${bgTag}`] = {
                bestDiff,
                exactPixels,
                sampleRgb: bestRgb,
              };
            }
          }

          // Check 2B: Smooth filled `"area"` cells (`sampleGain: false`, `detailOffset: -2` vs `100%`-loaded `detailOffset: 4`)
          // on continuous Viridis (`val_viridis` in [0..100]): dark-purple left strip (`dataX in [8, 14]`, `dataY in [14, 44]`)
          // preserves true dark-purple Viridis colour without neon-magenta luminance blow-out!
          const sampleDataBoxMeanRgb = (
            px: { W: number; H: number; data: Uint8ClampedArray },
            dx0: number,
            dx1: number,
            dy0: number,
            dy1: number
          ) => {
            const pA = dataToScreen(dx0, dy0);
            const pB = dataToScreen(dx1, dy1);
            const x0 = Math.max(0, Math.min(pA.px, pB.px));
            const x1 = Math.min(px.W, Math.max(pA.px, pB.px));
            const y0 = Math.max(0, Math.min(pA.py, pB.py));
            const y1 = Math.min(px.H, Math.max(pA.py, pB.py));
            let sr = 0, sg = 0, sb = 0, n = 0;
            for (let y = y0; y < y1; y++) {
              for (let x = x0; x < x1; x++) {
                const k = (y * px.W + x) * 4;
                sr += px.data[k];
                sg += px.data[k + 1];
                sb += px.data[k + 2];
                n++;
              }
            }
            return [sr / Math.max(1, n), sg / Math.max(1, n), sb / Math.max(1, n)];
          };

          plot.setViewOptions({ detailOffset: 4, backgroundColor: '#0d1117', lightBackground: false });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'val_viridis', scale: 'viridis', domain: [0, 100] },
            size: null,
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          await waitSettled(false);
          const pxVirTruth = readCanvas();
          const virPurpleTruth = sampleDataBoxMeanRgb(pxVirTruth, 8, 14, 15, 43);

          plot.setViewOptions({ detailOffset: -2 });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'val_viridis', scale: 'viridis', domain: [0, 100] },
            size: null,
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          await waitSettled(true);
          const hasSmoothVirArea = getRefs().cr.areaCellsBuffer !== null;
          const pxVirSmooth = readCanvas();
          const virPurpleSmooth = sampleDataBoxMeanRgb(pxVirSmooth, 8, 14, 15, 43);

          // Check 3A: Ordinary retail `shop_sales.arrowtiles` totals (< 1.0% vs exact ground truth!):
          // 1) Unfiltered count (`size: null`) at `detailOffset: 1` (coarse 25% load = 45k / 180k rows, 4x gain!)
          plot.setFilter(null);
          plot.setViewOptions({ detailOffset: 1, backgroundColor: '#0d1117', lightBackground: false });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'department' },
            size: null,
            opticalTone: { fluxModel: {} },
          });
          await waitSettled(true);
          const shopLoadedCoarse = getRefs().store.getActivePointsCount();
          const shopUnfilteredCount = await readAccumWeightTotal();

          // 2) Unfiltered `size: 'revenue'` (with ~8% NULLs and $15k wholesale outliers!)
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'department' },
            size: { field: 'revenue' },
            opticalTone: { fluxModel: {} },
          });
          await waitSettled(true);
          const shopUnfilteredRevenue = await readAccumWeightTotal();

          // 3) Filtered `items in [1, 3]` on `size: null` (count) AND on `size: 'revenue'`
          //    (proving `sf = ''` count-1 gain avoids unloaded `items >= 20` $15k wholesale revenue outliers!)
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'department' },
            size: null,
            opticalTone: { fluxModel: {} },
          });
          plot.setFilter({ ranges: { items: [1, 3] } });
          await waitSettled(true);
          const shopHasAreaUnderItemsFilter = getRefs().cr.areaCellsBuffer !== null;
          const shopItems1To3Count = await readAccumWeightTotal();

          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'department' },
            size: { field: 'revenue' },
            opticalTone: { fluxModel: {} },
          });
          await waitSettled(true);
          const shopItems1To3Revenue = await readAccumWeightTotal();
          // Verify `ViewerLayer.syncActiveAreaHandover` preserves count-1 `areaCellsBuffer` synchronously
          // across `setViewOptions` while a row filter is active on summarized `size: 'revenue'`!
          plot.setViewOptions({ backgroundColor: '#ffffff', lightBackground: true });
          const areaPreservedOnFilteredViewOpts = getRefs().cr.areaCellsBuffer !== null;
          plot.setViewOptions({ backgroundColor: '#0d1117', lightBackground: false });

          // 4) Unsummarized `size: 'items'` (no stored `"area"` sums for `items` in the archive!)
          plot.setFilter(null);
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'department' },
            size: { field: 'items' },
            opticalTone: { fluxModel: {} },
          });
          await waitSettled(true);
          const shopHasAreaForUnsummarizedItems = getRefs().cr.areaCellsBuffer !== null;
          const shopUnsummarizedItemsTotal = await readAccumWeightTotal();
          // Verify `syncActiveAreaHandover` also preserves count-1 `areaCellsBuffer` synchronously
          // across `setEncoding` when `size: 'items'` is unsummarized!
          plot.setEncoding({ pointSize: 1.05 });
          const areaPreservedOnUnsumEncoding = getRefs().cr.areaCellsBuffer !== null;
          plot.setEncoding({ pointSize: 1.0 });

          // Verify `< 5%` `arcsinhStretch` parameter change at a stationary camera re-solves `autoExpStateBuffer`
          // immediately (`stationary = 0`, not swallowed by the `5%` stationary hysteresis band):
          const readAeK = async (): Promise<number> => {
            const { cr, rl, rw, store, dev } = getRefs();
            const projCtx = rl.getProjectionContexts((plot as any).session).current;
            cr.render(rw.camera, store, undefined, projCtx);
            const stg = dev.createBuffer({
              size: 16,
              usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            const enc = dev.createCommandEncoder();
            enc.copyBufferToBuffer(cr.autoExpStateBuffer, 0, stg, 0, 16);
            dev.queue.submit([enc.finish()]);
            await stg.mapAsync(GPUMapMode.READ);
            const kVal = new Float32Array(stg.getMappedRange(0, 16))[1];
            stg.unmap();
            stg.destroy();
            return kVal;
          };
          const aeKBase = await readAeK();
          plot.setEncoding({
            opticalTone: { fluxModel: {}, arcsinhStretch: { stretchK: 0.412 } }, // +3.0% (< 5% hysteresis band)
          });
          const aeKNudged3Pct = await readAeK();
          const aeKRatio3Pct = aeKNudged3Pct / Math.max(1e-12, aeKBase);

          // Verify pure-black (`0x000000`: `rU = gU = bU = 0u, wU > 0u`) swatch on `#ffffff` (`lightBackground: true`)
          // AND `u32` ceiling saturation (`unit: 1e-4` -> `wU == LINEAR_FLUX_MAX_ACCUM = 3,758,096,384u`) hue-preservation on Blue `#4e79a7`!
          plot.setViewOptions({ detailOffset: 1, backgroundColor: '#ffffff', lightBackground: true });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'val_viridis', scale: [0x000000, 0x000000], domain: [0, 100] },
            size: null,
            opticalTone: { fluxModel: { sampleGain: 'local' } },
          });
          await waitSettled(true);
          const pxPureBlackOnWhite = readCanvas();
          const { px: bx0, py: by0 } = dataToScreen(22.0, 70.0);
          let pureBlackBestMaxCh = 255;
          for (let y = Math.max(0, by0 - 8); y <= Math.min(pxPureBlackOnWhite.H - 1, by0 + 8); y++) {
            for (let x = Math.max(0, bx0 - 8); x <= Math.min(pxPureBlackOnWhite.W - 1, bx0 + 8); x++) {
              const k = (y * pxPureBlackOnWhite.W + x) * 4;
              const mx = Math.max(
                pxPureBlackOnWhite.data[k],
                pxPureBlackOnWhite.data[k + 1],
                pxPureBlackOnWhite.data[k + 2]
              );
              if (mx < pureBlackBestMaxCh) pureBlackBestMaxCh = mx;
            }
          }

          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'department' },
            size: { field: 'items' },
            opticalTone: { fluxModel: { unit: 0.005, sampleGain: 'local' } },
          });
          await waitSettled(true);
          const pxSatBlueOnWhite = readCanvas();
          let satBlueBestDiff = 999;
          for (let y = Math.max(0, by0 - 8); y <= Math.min(pxSatBlueOnWhite.H - 1, by0 + 8); y++) {
            for (let x = Math.max(0, bx0 - 8); x <= Math.min(pxSatBlueOnWhite.W - 1, bx0 + 8); x++) {
              const k = (y * pxSatBlueOnWhite.W + x) * 4;
              const d = Math.max(
                Math.abs(pxSatBlueOnWhite.data[k] - BLUE[0]),
                Math.abs(pxSatBlueOnWhite.data[k + 1] - BLUE[1]),
                Math.abs(pxSatBlueOnWhite.data[k + 2] - BLUE[2])
              );
              if (d < satBlueBestDiff) satBlueBestDiff = d;
            }
          }
          let satMaxAccumW = 0;
          {
            const { cr, rw, dev } = getRefs();
            const byteLen = rw.canvas.width * rw.canvas.height * 16;
            const stg = dev.createBuffer({
              size: byteLen,
              usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            const enc = dev.createCommandEncoder();
            enc.copyBufferToBuffer(cr.accumBuffer, 0, stg, 0, byteLen);
            dev.queue.submit([enc.finish()]);
            await stg.mapAsync(GPUMapMode.READ);
            const u32 = new Uint32Array(stg.getMappedRange(0, byteLen));
            for (let i = 3; i < u32.length; i += 4) {
              if (u32[i] > satMaxAccumW) satMaxAccumW = u32[i];
            }
            stg.unmap();
            stg.destroy();
          }
          plot.setViewOptions({ detailOffset: 1, backgroundColor: '#0d1117', lightBackground: false });

          // 5) Negative `profit` (`min < 0`) cleanly rejected from linear-flux `size`
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'department' },
            size: { field: 'profit' },
            opticalTone: { fluxModel: {} },
          });
          await waitSettled(false);
          const negativeProfitRejected = getRefs().store.isLinearFluxMode0 === false;

          // =================================================================
          // Check 1B (`2026-12-29_05_AUDIT` Problem 1): Dense-place detail on `shop_sales`
          // Draw monochrome white on pure `#000000` so pixel brightness in [0..1] === coverage `c`:
          // P90..P100 must rise clearly (`P100 - P90 >= 0.05`) and `<= 3.0%` of lit pixels sit at `1.0`!
          // =================================================================
          const measureMonochromeDenseDetail = (px: { W: number; H: number; data: Uint8ClampedArray }) => {
            const lit: number[] = [];
            let atCeiling = 0;
            for (let i = 0; i < px.data.length; i += 4) {
              const v = px.data[i];
              if (v >= 5) {
                lit.push(v / 255);
                if (v >= 254) atCeiling++;
              }
            }
            lit.sort((a, b) => a - b);
            const pct = (q: number) =>
              lit.length === 0
                ? 0
                : lit[Math.min(lit.length - 1, Math.max(0, Math.floor(q * (lit.length - 1))))];
            const p90 = pct(0.9);
            const p99 = pct(0.99);
            const p100 = pct(1.0);
            return {
              litPixels: lit.length,
              p90: Math.round(p90 * 10000) / 10000,
              p99: Math.round(p99 * 10000) / 10000,
              p100: Math.round(p100 * 10000) / 10000,
              p100MinusP90: Math.round((p100 - p90) * 10000) / 10000,
              ceilingPct: lit.length > 0 ? Math.round((atCeiling / lit.length) * 10000) / 10000 : 0,
            };
          };

          plot.setFilter(null);
          plot.setViewOptions({
            detailOffset: 1,
            backgroundColor: '#000000',
            lightBackground: false,
            colorScale: [0xffffff, 0xffffff],
          });
          plot.setEncoding({
            pipeline: 'optical',
            color: null,
            size: null,
            opticalTone: { fluxModel: {} },
          });
          await waitSettled(true);
          const pxShopMono = readCanvas();
          const shopDenseDetail = measureMonochromeDenseDetail(pxShopMono);

          // =================================================================
          // Check 2C (`2026-12-29_05_AUDIT` Problem 2): Numeric colour scale averages VALUES before ramp lookup!
          // `shop_sales` coloured by `items` (`domain: [1, 9]`, scale `'viridis'`, average ~2.91 -> Viridis blue!)
          // =================================================================
          const meanItemsT = Math.max(0, Math.min(1, (shopExpected.itemsClamped1To9Mean - 1) / 8));
          const expVirRgb = evaluateWorkerColorRampRgb(meanItemsT, 'viridis').map((c) => c * 255) as [
            number,
            number,
            number,
          ];
          const expInvVirRgb = evaluateWorkerColorRampRgb(1 - meanItemsT, 'viridis').map(
            (c) => c * 255
          ) as [number, number, number];

          plot.setViewOptions({
            detailOffset: 1,
            backgroundColor: '#0d1117',
            lightBackground: false,
          });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'items', scale: 'viridis', domain: [1, 9], invert: false },
            size: null,
            opticalTone: { fluxModel: {} },
          });
          await waitSettled(true);
          const pxShopItemsCoarse = readCanvas();
          const panelShopItemsViridis = pxShopItemsCoarse.pngDataUrl;

          // Also measure all 9 clusters (`flagship_0..2` + `metro_0..5`) at `detailOffset: 4` (100% loaded)
          // alongside monochrome white at `detailOffset: 4` for exact per-pixel coverage `cov`,
          // plus verify `detailOffset: 1` flagship cores!
          plot.setViewOptions({
            detailOffset: 4,
            backgroundColor: '#000000',
            lightBackground: false,
            colorScale: [0xffffff, 0xffffff],
          });
          plot.setEncoding({
            pipeline: 'optical',
            color: null,
            size: null,
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          await waitSettled(false);
          const pxShopMonoFull = readCanvas();

          plot.setViewOptions({
            detailOffset: 4,
            backgroundColor: '#0d1117',
            lightBackground: false,
          });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'items', scale: 'viridis', domain: [1, 9], invert: false },
            size: null,
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          await waitSettled(false);
          const pxShopItemsDark = readCanvas();

          const shopClusterProbes: readonly [string, number, number][] = [
            ['flagship_0', 22.0, 70.0],
            ['flagship_1', 50.0, 70.0],
            ['flagship_2', 78.0, 70.0],
            ['metro_0', 20.0, 50.0],
            ['metro_1', 40.0, 52.0],
            ['metro_2', 62.0, 49.0],
            ['metro_3', 82.0, 51.0],
            ['metro_4', 34.0, 28.0],
            ['metro_5', 56.0, 27.0],
          ];
          const evalClusterPatch = (
            pxItems: { W: number; H: number; data: Uint8ClampedArray },
            pxMono: { W: number; H: number; data: Uint8ClampedArray },
            dx: number,
            dy: number,
            rad: number
          ) => {
            const { px: cx, py: cy } = dataToScreen(dx, dy);
            let sr = 0,
              sg = 0,
              sb = 0,
              scov = 0,
              cnt = 0;
            for (let y = Math.max(0, cy - rad); y <= Math.min(pxItems.H - 1, cy + rad); y++) {
              for (let x = Math.max(0, cx - rad); x <= Math.min(pxItems.W - 1, cx + rad); x++) {
                const k = (y * pxItems.W + x) * 4;
                const cov = pxMono.data[k] / 255;
                if (cov >= 0.45) {
                  sr += pxItems.data[k];
                  sg += pxItems.data[k + 1];
                  sb += pxItems.data[k + 2];
                  scov += cov;
                  cnt++;
                }
              }
            }
            const mr = sr / Math.max(1, cnt);
            const mg = sg / Math.max(1, cnt);
            const mb = sb / Math.max(1, cnt);
            const mcov = scov / Math.max(1, cnt);
            const er = DARK_BG[0] + mcov * (expVirRgb[0] - DARK_BG[0]);
            const eg = DARK_BG[1] + mcov * (expVirRgb[1] - DARK_BG[1]);
            const eb = DARK_BG[2] + mcov * (expVirRgb[2] - DARK_BG[2]);
            const maxStepDiff = Math.max(Math.abs(mr - er), Math.abs(mg - eg), Math.abs(mb - eb));
            return {
              sampleRgb: [Math.round(mr), Math.round(mg), Math.round(mb)],
              expectedBlendedRgb: [Math.round(er), Math.round(eg), Math.round(eb)],
              maxStepDiff: Math.round(maxStepDiff * 100) / 100,
              blueMinusRed: Math.round((mb - mr) * 100) / 100,
            };
          };
          const itemsClusterChecks: Record<
            string,
            { sampleRgb: number[]; expectedBlendedRgb: number[]; maxStepDiff: number; blueMinusRed: number }
          > = {};
          for (const [name, dx, dy] of shopClusterProbes) {
            itemsClusterChecks[name] = evalClusterPatch(pxShopItemsDark, pxShopMonoFull, dx, dy, 4);
          }
          for (const [name, dx, dy] of shopClusterProbes.slice(0, 3)) {
            itemsClusterChecks[`${name}_coarse_gain`] = evalClusterPatch(
              pxShopItemsCoarse,
              pxShopMono,
              dx,
              dy,
              4
            );
          }

          // Check `invert: true` on `items` (`domain: [1, 9]`, `1 - meanT ~ 0.761` -> Viridis lime-green!):
          plot.setViewOptions({ detailOffset: 1 });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'items', scale: 'viridis', domain: [1, 9], invert: true },
            size: null,
            opticalTone: { fluxModel: {} },
          });
          await waitSettled(true);
          const pxShopItemsInv = readCanvas();
          const { px: icx, py: icy } = dataToScreen(22.0, 70.0);
          const invIdx = (icy * pxShopItemsInv.W + icx) * 4;
          const invCov = pxShopMono.data[invIdx] / 255;
          const invActual = [
            pxShopItemsInv.data[invIdx],
            pxShopItemsInv.data[invIdx + 1],
            pxShopItemsInv.data[invIdx + 2],
          ];
          const invExpected = [
            DARK_BG[0] + invCov * (expInvVirRgb[0] - DARK_BG[0]),
            DARK_BG[1] + invCov * (expInvVirRgb[1] - DARK_BG[1]),
            DARK_BG[2] + invCov * (expInvVirRgb[2] - DARK_BG[2]),
          ];
          const invItemsMaxStepDiff = Math.max(
            Math.abs(invActual[0] - invExpected[0]),
            Math.abs(invActual[1] - invExpected[1]),
            Math.abs(invActual[2] - invExpected[2])
          );

          // Check smooth `"area"` (`sampleGain: false`) numeric value-averaging inside dense `metro_3` (`(82, 51)`),
          // where overlapping rows mix 50% `0.0` (dark purple) + 50% `100.0` (bright yellow) -> mean `50.0` (true Viridis teal t=0.5!):
          plot.setViewOptions({ detailOffset: 4, backgroundColor: '#0d1117', lightBackground: false });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'val_viridis', scale: 'viridis', domain: [0, 100] },
            size: null,
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          await waitSettled(false);
          const virMixed50Truth = sampleDataBoxMeanRgb(readCanvas(), 81, 83, 50, 52);

          plot.setViewOptions({ detailOffset: -2 });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'val_viridis', scale: 'viridis', domain: [0, 100] },
            size: null,
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          await waitSettled(true);
          const virMixed50Smooth = sampleDataBoxMeanRgb(readCanvas(), 81, 83, 50, 52);

          // Check `NULL` (`NaN`) numeric colour handling in linear-flux Mode 0:
          // (a) All-NULL numeric colour -> neutral grey (`maxCh - minCh <= 10`) while preserving 100% weight!
          // (b) 50% NULL + 50% `100.0` (Viridis yellow t=1) -> pure Viridis yellow (unbiased by NULLs) + 100% weight!
          plot.setViewOptions({ detailOffset: 4, backgroundColor: '#000000', lightBackground: false });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'val_viridis', scale: 'viridis', domain: [0, 100], invert: false },
            size: null,
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          await waitSettled(false);
          {
            const { store, dev, cr } = getRefs();
            for (let si = 0; si < store.maxSlots; si++) {
              const sl = store.slots[si];
              if (!sl || !sl.visible) continue;
              const cBuf = sl.buffers.get('val_viridis');
              if (cBuf) {
                const n = Math.floor(cBuf.size / 4);
                dev.queue.writeBuffer(cBuf, 0, new Float32Array(n).fill(Number.NaN));
              }
            }
            cr.autoExpSolved = false;
          }
          const pxAllNullNum = readCanvas();
          const allNullNumWeightTotal = await readAccumWeightTotal();
          let allNullNumMaxChroma = 0;
          let allNullNumLit = 0;
          for (let i = 0; i < pxAllNullNum.data.length; i += 4) {
            const r = pxAllNullNum.data[i],
              g = pxAllNullNum.data[i + 1],
              b = pxAllNullNum.data[i + 2];
            const mx = Math.max(r, g, b);
            if (mx >= 35) {
              allNullNumLit++;
              const ch = mx - Math.min(r, g, b);
              if (ch > allNullNumMaxChroma) allNullNumMaxChroma = ch;
            }
          }
          {
            const { store, dev, cr } = getRefs();
            for (let si = 0; si < store.maxSlots; si++) {
              const sl = store.slots[si];
              if (!sl || !sl.visible) continue;
              const cBuf = sl.buffers.get('val_viridis');
              if (cBuf) {
                const n = Math.floor(cBuf.size / 4);
                const arr = new Float32Array(n);
                for (let j = 0; j < n; j++) arr[j] = (j & 1) === 0 ? Number.NaN : 100.0;
                dev.queue.writeBuffer(cBuf, 0, arr);
              }
            }
            cr.autoExpSolved = false;
          }
          const pxHalfNullYellow = readCanvas();
          const halfNullYellowWeightTotal = await readAccumWeightTotal();
          const { px: ycx, py: ycy } = dataToScreen(22.0, 70.0);
          const yIdx = (ycy * pxHalfNullYellow.W + ycx) * 4;
          const halfNullYellowCoreRgb = [
            pxHalfNullYellow.data[yIdx],
            pxHalfNullYellow.data[yIdx + 1],
            pxHalfNullYellow.data[yIdx + 2],
          ];
          const expYellow100 = evaluateWorkerColorRampRgb(1.0, 'viridis').map((c) => Math.round(c * 255));
          const halfNullYellowDiff = Math.max(
            Math.abs(halfNullYellowCoreRgb[0] - expYellow100[0]),
            Math.abs(halfNullYellowCoreRgb[1] - expYellow100[1]),
            Math.abs(halfNullYellowCoreRgb[2] - expYellow100[2])
          );

          // =================================================================
          // Check 4: `plot.getDensityInfo()` & `plot.on('density', ...)` across all cases!
          // =================================================================
          const densityPlot = await Deepgraph.create(stage, {
            powerPreference: p,
            detailOffset: 0,
          });
          const densityEvents: Array<{ kind: string; reason: string }> = [];
          const offDensity = densityPlot.on('density', (info) => {
            densityEvents.push({ kind: info.kind, reason: info.reason });
          });
          const snapDensity = () => {
            const d = densityPlot.getDensityInfo();
            return {
              kind: d.kind,
              reason: d.reason,
              loadedRows: d.loadedRows,
              totalRows: d.totalRows,
            };
          };
          const waitDensitySettled = async (
            wantReason?: string,
            timeoutMs = 8_000
          ) => {
            const dDiag = (densityPlot as any)[INTERNAL_DIAGNOSTICS]();
            const dTm = dDiag.getTileManager();
            const dSt = dDiag.tileStore;
            const dRl = (densityPlot as any).renderLoop;
            const dl = performance.now() + timeoutMs;
            while (performance.now() < dl) {
              const cur = densityPlot.getDensityInfo();
              const idle =
                !dSt.hasPendingLanesState &&
                !dRl.hasPendingUpdates &&
                (!dTm ||
                  (!dTm.cacheChanged &&
                    dTm.loadingTiles.size === 0 &&
                    !dTm.hasPendingColumnAppends &&
                    !dTm.hasPendingAreaWork));
              if (idle && (!wantReason || cur.reason === wantReason)) break;
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          };
          const densityStates: Record<string, any> = {};
          // (0) Before load:
          densityStates.beforeLoad = snapDensity();
          // (1) Load `.arrowtiles v0.1` archive (immediately after load, before tiles stream):
          await densityPlot.load('/samples/lmsys_sample.arrowtiles');
          densityStates.v01Sample = snapDensity();
          const eventsAfterV01 = densityEvents.length;
          // (2) Load `v0.2` `--area none` archive (immediately `'no_area_summaries'` -> 0 duplicate events; once all 512 rows upload -> `'exact' / 'all_rows_loaded'`!):
          if (uSmallPlain) {
            await densityPlot.load(uSmallPlain);
            densityStates.v02NoArea = snapDensity();
          }
          const eventsAfterV02NoArea = densityEvents.length;
          if (uSmallPlain) {
            await waitDensitySettled('all_rows_loaded');
            densityStates.v02NoAreaAllLoaded = snapDensity();
          }
          // (3) Load `shop_sales` `v0.2` (`180k` rows) with counts & sums in linear-flux Mode 0:
          //     immediately after `load()` before `"area"` settles -> `'loaded_only' / 'area_loading'`,
          //     then once `"area"` settles -> `'exact' / 'area_counts_and_sums'`!
          await densityPlot.load(uShop, {
            encoding: {
              pipeline: 'optical',
              color: { field: 'department' },
              size: null,
              opticalTone: { fluxModel: {} },
            },
          });
          densityStates.areaLoadingInitial = snapDensity();
          await waitDensitySettled('area_counts_and_sums');
          densityStates.exactCounts = snapDensity();
          const eventsBeforePan = densityEvents.length;
          densityPlot.setViewport({ zoom: densityPlot.getViewport().zoom * 1.5 });
          await waitDensitySettled('area_counts_and_sums');
          const eventsAfterPan = densityEvents.length;
          // (4) Row filters (`ranges`, `categories`, `setFilteredRowIds`) with `sampleGain: 'local'` -> `'estimate' / 'row_filter'` (deduplicated!)
          densityPlot.setFilter({ ranges: { items: [1, 3] } });
          await waitDensitySettled('row_filter');
          densityStates.estimateRangeFilter = snapDensity();
          const eventsAfterRangeFilter = densityEvents.length;
          densityPlot.setFilter({ categories: { department: ['Electronics'] } });
          densityStates.estimateCatFilter = snapDensity();
          await densityPlot.setFilteredRowIds(new Uint32Array([1, 2, 3, 4]));
          densityPlot.setFilter(null);
          densityStates.estimateRowIdFilter = snapDensity();
          const eventsAfterAllRowFilters = densityEvents.length;
          // (5) Smooth `sampleGain: false` with row filter active -> `'loaded_only' / 'row_filter_uncorrected'`!
          densityPlot.setEncoding({
            pipeline: 'optical',
            color: { field: 'val_viridis', scale: 'viridis', domain: [0, 100] },
            size: null,
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          densityStates.smoothWithRowFilter = snapDensity();
          await densityPlot.setFilteredRowIds(null);
          densityStates.smoothLoadingAfterClearFilter = snapDensity();
          await waitDensitySettled('area_counts_and_sums');
          densityStates.smoothExactAfterClearFilter = snapDensity();
          // (6) Unsummarized `size: 'items'` with `sampleGain: 'local'` -> `'estimate' / 'missing_column_sums'`!
          densityPlot.setEncoding({
            pipeline: 'optical',
            color: { field: 'department' },
            size: { field: 'items' },
            opticalTone: { fluxModel: { sampleGain: 'local' } },
          });
          await waitDensitySettled('missing_column_sums');
          densityStates.estimateMissingSums = snapDensity();
          // (7) Smooth `sampleGain: false` on unsummarized `size: 'items'`, AND cross-column `size: 'revenue' + color: 'val_viridis'`
          //     without `revenue * val_viridis` weighted sum -> `'loaded_only' / 'missing_summary_lane'` (0 fake t=0.5 teal!),
          //     whereas constant monochrome custom ramp `[0xffffff, 0xffffff]` with `size: 'revenue'` -> settles to `'exact'`!
          densityPlot.setEncoding({
            pipeline: 'optical',
            color: { field: 'val_viridis', scale: 'viridis', domain: [0, 100] },
            size: { field: 'items' },
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          densityStates.smoothMissingSums = snapDensity();
          densityPlot.setEncoding({
            pipeline: 'optical',
            color: { field: 'val_viridis', scale: 'viridis', domain: [0, 100] },
            size: { field: 'revenue' },
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          densityStates.smoothCrossColumnMissingWeightedColor = snapDensity();
          densityPlot.setEncoding({
            pipeline: 'optical',
            color: { field: 'items', scale: [0xffffff, 0xffffff], domain: [1, 9] },
            size: { field: 'revenue' },
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          densityStates.smoothConstantWhiteLoading = snapDensity();
          await waitDensitySettled('area_counts_and_sums');
          densityStates.smoothConstantWhiteExact = snapDensity();
          // Failed `load()` on invalid source transitions cleanly back to `'loaded_only' / 'no_dataset'` and emits `'density'`:
          let failedLoadThrew = false;
          try {
            await densityPlot.load('/__nonexistent_invalid_v02__.arrowtiles');
          } catch {
            failedLoadThrew = true;
          }
          densityStates.afterFailedLoad = { ...snapDensity(), failedLoadThrew };
          await densityPlot.load(uShop, {
            encoding: {
              pipeline: 'cartesian',
              aggregation: 'mean_field',
              color: { field: 'revenue', scale: 'viridis' },
              size: null,
              opticalTone: null,
            },
          });
          // (8) Mode 2 (`mean_field`): starts `'area_loading'`, settles to summarized `revenue` (`'exact'`), unsummarized `items` (`'missing_summary_lane'`), and filtered `revenue` (`'row_filter_uncorrected'`)!
          densityStates.mode2LoadingInitial = snapDensity();
          await waitDensitySettled('area_counts_and_sums');
          densityStates.mode2Exact = snapDensity();
          densityPlot.setEncoding({ color: { field: 'items', scale: 'viridis' } });
          densityStates.mode2Unsummarized = snapDensity();
          densityPlot.setEncoding({ color: { field: 'revenue', scale: 'viridis' } });
          densityPlot.setFilter({ ranges: { items: [1, 3] } });
          densityStates.mode2Filtered = snapDensity();
          densityPlot.setFilter(null);
          // (9) Discrete `'points'` mode on `v0.2` archive with area grids -> `'loaded_only' / 'points_mode'`!
          densityPlot.setEncoding({
            pipeline: 'cartesian',
            aggregation: 'points',
            color: { field: 'department' },
          });
          densityStates.pointsMode = snapDensity();
          // (10) Custom non-spatial chart axes -> `'loaded_only' / 'non_spatial_axes'` -> back to spatial (`x: null, y: null`) -> settles to `'exact'`!
          densityPlot.setEncoding({
            pipeline: 'optical',
            color: { field: 'department' },
            size: null,
            opticalTone: { fluxModel: {} },
          });
          await waitDensitySettled('area_counts_and_sums');
          densityStates.backToExactBeforeChart = snapDensity();
          densityPlot.setEncoding({ x: 'items', y: 'revenue' });
          densityStates.chartAxesImmediate = snapDensity();
          // Wait for `items` & `revenue` lanes to append so the axis switch promotes, then fast-settle and animate back to spatial!
          const dStore = (densityPlot as any)[INTERNAL_DIAGNOSTICS]().tileStore;
          const tWaitChart = performance.now() + 8_000;
          while (performance.now() < tWaitChart && dStore.hasPendingLanesState) {
            await new Promise((r) => setTimeout(r, 15));
          }
          // Complete forward move and trigger return transition to `x: null, y: null`
          dStore.transitionDurationMs = 20;
          await new Promise((r) => setTimeout(r, 45));
          densityPlot.setEncoding({ x: null, y: null });
          densityStates.duringReturnTransition = snapDensity();
          dStore.transitionDurationMs = 60;
          await waitDensitySettled('area_counts_and_sums', 4_000);
          densityStates.settledSpatialAfterChart = snapDensity();
          offDensity();
          densityPlot.destroy();

          plot.destroy();
          return {
            equalResults,
            denseLegendDiffs,
            hasSmoothVirArea,
            virPurpleTruth,
            virPurpleSmooth,
            shopDenseDetail,
            numericRampCheck: {
              meanItemsVal: shopExpected.itemsClamped1To9Mean,
              expVirRgb: expVirRgb.map((v) => Math.round(v)),
              itemsClusterChecks,
              invItemsMaxStepDiff: Math.round(invItemsMaxStepDiff * 100) / 100,
              virMixed50Truth,
              virMixed50Smooth,
              allNullNumLit,
              allNullNumMaxChroma,
              allNullNumWeightTotal,
              halfNullYellowCoreRgb,
              halfNullYellowDiff,
              halfNullYellowWeightTotal,
            },
            densityCheck: {
              states: densityStates,
              events: densityEvents,
              eventsAfterV01,
              eventsAfterV02NoArea,
              eventsBeforePan,
              eventsAfterPan,
              eventsAfterRangeFilter,
              eventsAfterAllRowFilters,
            },
            shop: {
              loadedCoarse: shopLoadedCoarse,
              unfilteredCount: shopUnfilteredCount,
              unfilteredRevenue: shopUnfilteredRevenue,
              hasAreaUnderItemsFilter: shopHasAreaUnderItemsFilter,
              items1To3Count: shopItems1To3Count,
              items1To3Revenue: shopItems1To3Revenue,
              hasAreaForUnsummarizedItems: shopHasAreaForUnsummarizedItems,
              unsummarizedItemsTotal: shopUnsummarizedItemsTotal,
              areaPreservedOnFilteredViewOpts,
              areaPreservedOnUnsumEncoding,
              aeKRatio3Pct,
              pureBlackBestMaxCh,
              satBlueBestDiff,
              satMaxAccumW,
              negativeProfitRejected,
              expected: {
                totalRows: shopExpected.totalRows,
                revenueTotalSum: shopExpected.revenueTotalSum,
                items1To3Count: shopExpected.items1To3Count,
                items1To3RevenueSum: shopExpected.items1To3RevenueSum,
                itemsTotalSum: shopExpected.itemsTotalSum,
              },
            },
            proofPanels: {
              panelEqualDark,
              panelEqualWhite,
              panelShopItemsViridis,
            },
          };
        },
        {
          uEqual: urlEqual,
          uShop: urlShop,
          uSmallPlain: urlNoAreaV02,
          p: pref,
          shopExpected: {
            totalRows: shopTruth.totalRows,
            revenueTotalSum: shopTruth.revenueTotalSum,
            itemsClamped1To9Mean: shopTruth.itemsClamped1To9Mean,
            items1To3Count: shopTruth.items1To3Count,
            items1To3RevenueSum: shopTruth.items1To3RevenueSum,
            itemsTotalSum: shopTruth.itemsTotalSum,
          },
          wantProofPanels: Boolean(process.env.DEEPGRAPH_VISUAL_PROOF_OUT),
        }
      );

      console.log(
        '[Check 1 & 2 — Equal Legend Coverage & White-BG True Legend Colours]',
        JSON.stringify({
          equalResults: check12AndShop.equalResults,
          denseLegendDiffs: check12AndShop.denseLegendDiffs,
          virPurpleTruth: check12AndShop.virPurpleTruth,
          virPurpleSmooth: check12AndShop.virPurpleSmooth,
          shopDenseDetail: check12AndShop.shopDenseDetail,
          numericRampCheck: check12AndShop.numericRampCheck,
          densityEvents: check12AndShop.densityCheck.events,
        })
      );
      console.log('[Check 3A — Shop Sales Totals]', JSON.stringify(check12AndShop.shop));

      // Assert Check 1: Equal rows look equal (<= 0.02 cover diff on BOTH dark and white, cover >= 0.45 at 1.0x scale)!
      for (const [key, res] of Object.entries<any>(check12AndShop.equalResults)) {
        expect(res.absDiff, `${key}: left=${res.leftCover} right=${res.rightCover}`).toBeLessThanOrEqual(0.02);
        expect(res.leftCover, `${key} leftCover`).toBeGreaterThanOrEqual(0.45);
        expect(res.rightCover, `${key} rightCover`).toBeGreaterThanOrEqual(0.45);
      }
      expect(check12AndShop.equalResults.bo_partial_gain_dark.loadedRows).toBeLessThan(300_000);
      expect(check12AndShop.equalResults.bo_all_loaded_dark.loadedRows).toBe(600_000);

      // Assert Dense-Place Detail (`2026-12-29_05_AUDIT` Problem 1) on `shop_sales`:
      expect(check12AndShop.shopDenseDetail.p100MinusP90).toBeGreaterThanOrEqual(0.05);
      expect(check12AndShop.shopDenseDetail.ceilingPct).toBeLessThanOrEqual(0.03);

      // Assert Numeric Colour Scale Value-Averaging (`2026-12-29_05_AUDIT` Problem 2) on `shop_sales`:
      for (const [cKey, cRes] of Object.entries<any>(check12AndShop.numericRampCheck.itemsClusterChecks)) {
        expect(
          cRes.maxStepDiff,
          `${cKey}: actual=${cRes.sampleRgb} expected=${cRes.expectedBlendedRgb}`
        ).toBeLessThanOrEqual(10);
        // True Viridis blue at ~2.9/9 has B >> R, never muddy grey!
        expect(cRes.blueMinusRed, `${cKey} Viridis blue vs red`).toBeGreaterThanOrEqual(45);
      }
      expect(check12AndShop.numericRampCheck.invItemsMaxStepDiff).toBeLessThanOrEqual(10);
      // Smooth `"area"` (`sampleGain: false`) mixed 0+100 -> 50 matches 100%-loaded Viridis teal (G, B >> R):
      for (let ch = 0; ch < 3; ch++) {
        expect(
          Math.abs(
            check12AndShop.numericRampCheck.virMixed50Smooth[ch] -
              check12AndShop.numericRampCheck.virMixed50Truth[ch]
          )
        ).toBeLessThanOrEqual(10);
      }
      expect(
        check12AndShop.numericRampCheck.virMixed50Smooth[1] -
          check12AndShop.numericRampCheck.virMixed50Smooth[0]
      ).toBeGreaterThan(60);
      expect(
        check12AndShop.numericRampCheck.virMixed50Smooth[2] -
          check12AndShop.numericRampCheck.virMixed50Smooth[0]
      ).toBeGreaterThan(60);
      // NULL numeric colour: all-NULL renders neutral grey + conserves 100% weight; half-NULL + 100.0 renders pure Viridis yellow!
      expect(check12AndShop.numericRampCheck.allNullNumLit).toBeGreaterThan(1000);
      expect(check12AndShop.numericRampCheck.allNullNumMaxChroma).toBeLessThanOrEqual(15);
      expect(
        Math.abs(check12AndShop.numericRampCheck.allNullNumWeightTotal - shopTruth.totalRows) /
          shopTruth.totalRows
      ).toBeLessThan(0.005);
      expect(check12AndShop.numericRampCheck.halfNullYellowDiff).toBeLessThanOrEqual(10);
      expect(
        Math.abs(check12AndShop.numericRampCheck.halfNullYellowWeightTotal - shopTruth.totalRows) /
          shopTruth.totalRows
      ).toBeLessThan(0.005);

      // Assert Check 4: `plot.getDensityInfo()` & deduplicated `'density'` events across all cases!
      const dc = check12AndShop.densityCheck;
      expect(dc.states.beforeLoad).toMatchObject({ kind: 'loaded_only', reason: 'no_dataset', loadedRows: 0, totalRows: null });
      expect(dc.states.v01Sample).toMatchObject({ kind: 'loaded_only', reason: 'no_area_summaries' });
      expect(dc.eventsAfterV01).toBe(1);
      expect(dc.states.v02NoArea).toMatchObject({ kind: 'loaded_only', reason: 'no_area_summaries' });
      expect(dc.eventsAfterV02NoArea).toBe(1);
      expect(dc.states.v02NoAreaAllLoaded).toMatchObject({
        kind: 'exact',
        reason: 'all_rows_loaded',
        loadedRows: 512,
        totalRows: 512,
      });
      expect(dc.states.areaLoadingInitial).toMatchObject({
        kind: 'loaded_only',
        reason: 'area_loading',
        totalRows: shopTruth.totalRows,
      });
      expect(dc.states.exactCounts).toMatchObject({ kind: 'exact', reason: 'area_counts_and_sums', totalRows: shopTruth.totalRows });
      expect(dc.eventsAfterPan).toBe(dc.eventsBeforePan);
      expect(dc.states.estimateRangeFilter).toMatchObject({ kind: 'estimate', reason: 'row_filter' });
      expect(dc.states.estimateCatFilter).toMatchObject({ kind: 'estimate', reason: 'row_filter' });
      expect(dc.states.estimateRowIdFilter).toMatchObject({ kind: 'estimate', reason: 'row_filter' });
      expect(dc.eventsAfterAllRowFilters).toBe(dc.eventsAfterRangeFilter);
      expect(dc.states.smoothWithRowFilter).toMatchObject({ kind: 'loaded_only', reason: 'row_filter_uncorrected' });
      expect(dc.states.smoothLoadingAfterClearFilter).toMatchObject({ kind: 'loaded_only', reason: 'area_loading' });
      expect(dc.states.smoothExactAfterClearFilter).toMatchObject({ kind: 'exact', reason: 'area_counts_and_sums' });
      expect(dc.states.estimateMissingSums).toMatchObject({ kind: 'estimate', reason: 'missing_column_sums' });
      expect(dc.states.smoothMissingSums).toMatchObject({ kind: 'loaded_only', reason: 'missing_summary_lane' });
      expect(dc.states.smoothCrossColumnMissingWeightedColor).toMatchObject({
        kind: 'loaded_only',
        reason: 'missing_summary_lane',
      });
      expect(dc.states.smoothConstantWhiteLoading).toMatchObject({
        kind: 'loaded_only',
        reason: 'area_loading',
      });
      expect(dc.states.smoothConstantWhiteExact).toMatchObject({
        kind: 'exact',
        reason: 'area_counts_and_sums',
      });
      expect(dc.states.afterFailedLoad).toMatchObject({
        kind: 'loaded_only',
        reason: 'no_dataset',
        failedLoadThrew: true,
      });
      expect(dc.states.mode2LoadingInitial).toMatchObject({ kind: 'loaded_only', reason: 'area_loading' });
      expect(dc.states.mode2Exact).toMatchObject({ kind: 'exact', reason: 'area_counts_and_sums' });
      expect(dc.states.mode2Unsummarized).toMatchObject({ kind: 'loaded_only', reason: 'missing_summary_lane' });
      expect(dc.states.mode2Filtered).toMatchObject({ kind: 'loaded_only', reason: 'row_filter_uncorrected' });
      expect(dc.states.pointsMode).toMatchObject({ kind: 'loaded_only', reason: 'points_mode' });
      expect(dc.states.backToExactBeforeChart).toMatchObject({ kind: 'exact', reason: 'area_counts_and_sums' });
      expect(dc.states.chartAxesImmediate).toMatchObject({ kind: 'loaded_only', reason: 'non_spatial_axes' });
      expect(dc.states.duringReturnTransition).toMatchObject({ kind: 'loaded_only', reason: 'non_spatial_axes' });
      expect(dc.states.settledSpatialAfterChart).toMatchObject({ kind: 'exact', reason: 'area_counts_and_sums' });
      // Every adjacent pair of emitted `'density'` events MUST differ in `kind` or `reason` (0 duplicates)!
      for (let ei = 1; ei < dc.events.length; ei++) {
        const prev = dc.events[ei - 1];
        const curr = dc.events[ei];
        expect(`${curr.kind}:${curr.reason}`).not.toBe(`${prev.kind}:${prev.reason}`);
      }

      // Assert Check 2: Full/dense areas reach exact legend sRGB colour (<= 2/255) on white AND dark!
      for (const [key, info] of Object.entries(check12AndShop.denseLegendDiffs)) {
        expect(info.bestDiff, `${key}: got RGB(${info.sampleRgb.join(',')})`).toBeLessThanOrEqual(2);
        expect(info.exactPixels, `${key} exact pixels`).toBeGreaterThan(25);
      }
      // Smooth filled Viridis dark-purple cells match 100%-loaded Viridis purple without magenta blow-out!
      expect(check12AndShop.hasSmoothVirArea).toBe(true);
      for (let ch = 0; ch < 3; ch++) {
        expect(
          Math.abs(check12AndShop.virPurpleSmooth[ch] - check12AndShop.virPurpleTruth[ch])
        ).toBeLessThan(12);
      }
      // Specifically confirm dark Viridis R channel stays dark (< 85), NEVER blown out to > 180!
      expect(check12AndShop.virPurpleSmooth[0]).toBeLessThan(85);

      // Assert Check 3A: Ordinary retail `shop_sales` unfiltered, filtered, and unsummarized `items` totals (< 1.0%)!
      const sp = check12AndShop.shop;
      expect(sp.loadedCoarse).toBeLessThan(sp.expected.totalRows * 0.35);
      expect(sp.hasAreaUnderItemsFilter).toBe(true);
      expect(sp.hasAreaForUnsummarizedItems).toBe(true);
      expect(sp.areaPreservedOnFilteredViewOpts).toBe(true);
      expect(sp.areaPreservedOnUnsumEncoding).toBe(true);
      expect(sp.aeKRatio3Pct).toBeGreaterThan(1.02);
      expect(sp.aeKRatio3Pct).toBeLessThan(1.04);
      expect(sp.pureBlackBestMaxCh).toBeLessThanOrEqual(2);
      expect(sp.satMaxAccumW).toBe(3_758_096_384);
      expect(sp.satBlueBestDiff).toBeLessThanOrEqual(2);
      expect(sp.negativeProfitRejected).toBe(true);
      expect(Math.abs(sp.unfilteredCount - sp.expected.totalRows) / sp.expected.totalRows).toBeLessThan(0.005);
      expect(
        Math.abs(sp.unfilteredRevenue - sp.expected.revenueTotalSum) / sp.expected.revenueTotalSum
      ).toBeLessThan(0.005);
      expect(
        Math.abs(sp.items1To3Count - sp.expected.items1To3Count) / sp.expected.items1To3Count
      ).toBeLessThan(0.01);
      expect(
        Math.abs(sp.items1To3Revenue - sp.expected.items1To3RevenueSum) /
          sp.expected.items1To3RevenueSum
      ).toBeLessThan(0.01);
      expect(
        Math.abs(sp.unsummarizedItemsTotal - sp.expected.itemsTotalSum) / sp.expected.itemsTotalSum
      ).toBeLessThan(0.01);

      // =====================================================================
      // CHECK 3B: Real `lmsys_light.arrowtiles` (`2,835,490` rows) Filtered & Unsummarized Totals
      // =====================================================================
      let lmsysProofPanels: {
        topicsDark: string;
        topicsWhite: string;
        topicsZoomDark: string;
        topicsZoomWhite: string;
        filteredGain: string;
        filteredTruth: string;
      } | null = null;
      if (urlLmsys) {
        const lmsysCheck3 = await page.evaluate(
          async ({ u, p, wantProofPanels }) => {
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');

            const stage = document.getElementById('stage')!;
            const plot = await Deepgraph.create(stage, {
              url: u,
              powerPreference: p,
              detailOffset: 6,
              backgroundColor: '#0d1117',
              lightBackground: false,
            });
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const tm = diag.getTileManager();
            const store = diag.tileStore;
            const cr = (plot as any).computeRasterizer;
            const rl = (plot as any).renderLoop;
            const rw = (plot as any).rendererWrapper;
            const dev: GPUDevice = rw.device;

            const waitSettled = async (needArea: boolean) => {
              await new Promise((r) => requestAnimationFrame(r));
              const dl = performance.now() + 35_000;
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

            const readWeightTotal = async (): Promise<number> => {
              const W = rw.canvas.width;
              const H = rw.canvas.height;
              const byteLen = W * H * 16;
              const stg = dev.createBuffer({
                size: byteLen,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
              });
              const enc = dev.createCommandEncoder();
              enc.copyBufferToBuffer(cr.accumBuffer, 0, stg, 0, byteLen);
              dev.queue.submit([enc.finish()]);
              await stg.mapAsync(GPUMapMode.READ);
              const u32 = new Uint32Array(stg.getMappedRange(0, byteLen));
              let sumW = 0;
              for (let i = 0; i < W * H; i++) sumW += u32[i * 4 + 3];
              stg.unmap();
              stg.destroy();
              const relZoom = rw.camera.zoom / Math.max(1e-30, rw.baseZoom);
              const zp = store.evaluateLinearFluxZoomParams(relZoom)!;
              return (sumW / zp.fluxToU32Scale) * zp.cap;
            };

            const readLoadedColumnSum = async (field: string): Promise<number> => {
              const origin = Number(store.colOrigins?.[field] ?? 0);
              let total = 0;
              for (let si = 0; si < store.maxSlots; si++) {
                const sl = store.slots[si];
                if (!sl || !sl.visible || sl.activeRows <= 0) continue;
                const buf: GPUBuffer | undefined = sl.buffers.get(field);
                if (!buf) continue;
                const byteLen = sl.activeRows * 4;
                const stg = dev.createBuffer({
                  size: byteLen,
                  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
                });
                const enc = dev.createCommandEncoder();
                enc.copyBufferToBuffer(buf, 0, stg, 0, byteLen);
                dev.queue.submit([enc.finish()]);
                await stg.mapAsync(GPUMapMode.READ);
                const f32 = new Float32Array(stg.getMappedRange(0, byteLen));
                for (let i = 0; i < sl.activeRows; i++) {
                  const v = f32[i] + origin;
                  if (Number.isFinite(v) && v > 0) total += v;
                }
                stg.unmap();
                stg.destroy();
              }
              return total;
            };

            const readCanvas = () => {
              const projCtx = rl.getProjectionContexts((plot as any).session).current;
              cr.render(rw.camera, store, undefined, projCtx);
              const W = rw.canvas.width;
              const H = rw.canvas.height;
              const oc = document.createElement('canvas');
              oc.width = W;
              oc.height = H;
              const ctx = oc.getContext('2d', { willReadFrequently: true })!;
              ctx.drawImage(rw.canvas, 0, 0);
              const pngDataUrl = wantProofPanels ? oc.toDataURL('image/png') : '';
              return { W, H, data: ctx.getImageData(0, 0, W, H).data, pngDataUrl };
            };

            const blockLumas24 = (px: { W: number; H: number; data: Uint8ClampedArray }) => {
              const out = new Float64Array(24 * 24);
              const cnt = new Uint32Array(24 * 24);
              for (let y = 0; y < px.H; y++) {
                const by = Math.min(23, Math.floor((y * 24) / px.H));
                for (let x = 0; x < px.W; x++) {
                  const bx = Math.min(23, Math.floor((x * 24) / px.W));
                  const k = (y * px.W + x) * 4;
                  out[by * 24 + bx] +=
                    (0.299 * px.data[k] + 0.587 * px.data[k + 1] + 0.114 * px.data[k + 2]) / 255;
                  cnt[by * 24 + bx] += 1;
                }
              }
              for (let i = 0; i < out.length; i++) if (cnt[i] > 0) out[i] /= cnt[i];
              return out;
            };

            // 0. Measure exact 100%-loaded (`2,835,490` rows) ground truth directly from full-table load!
            plot.setEncoding({
              pipeline: 'optical',
              color: { field: 'clusters_14' },
              size: { field: 'turn' },
              opticalTone: { fluxModel: { sampleGain: false } },
            });
            await waitSettled(false);
            const fullRows = store.getActivePointsCount();
            const truthTurnSum = await readWeightTotal();

            plot.setEncoding({
              pipeline: 'optical',
              color: { field: 'clusters_14' },
              size: null,
              opticalTone: { fluxModel: { sampleGain: false } },
            });
            await waitSettled(false);
            const topicsDarkPng = readCanvas().pngDataUrl;

            if (wantProofPanels) {
              plot.setViewOptions({ backgroundColor: '#ffffff', lightBackground: true });
              await waitSettled(false);
            }
            const topicsWhitePng = wantProofPanels ? readCanvas().pngDataUrl : '';
            if (wantProofPanels) {
              plot.setViewOptions({ backgroundColor: '#0d1117', lightBackground: false });
              await waitSettled(false);
            }

            plot.setFilter({ ranges: { turn: [1, 3] }, unselectedOpacity: 0 });
            await waitSettled(false);
            const truthTurn1To3Count = await readWeightTotal();
            const pxFilteredTruth = readCanvas();
            const blocksFilteredTruth = blockLumas24(pxFilteredTruth);
            const filteredTruthPng = pxFilteredTruth.pngDataUrl;
            plot.setFilter(null);

            const catCounts = (plot.getMetadata()!.stats.clusters_14 as any).counts as number[];
            const truthCat017 = catCounts[0] + catCounts[1] + catCounts[7];

            // Build deterministic 50% subset of row_ids (`minId + i * 2` -> ~1,417,745 rows)
            const db = plot.getMetadata()!.dataBounds!;
            plot.setFilter({
              rect: { minX: db.min_x, maxX: db.max_x, minY: db.min_y, maxY: db.max_y },
            });
            const sampleSel = await plot.getSelectedRowIds(1_200_000);
            plot.setFilter(null);
            let minId = Infinity;
            for (let i = 0; i < sampleSel.rowIds.length; i++) {
              const id = sampleSel.rowIds[i];
              if (id < minId) minId = id;
            }
            const subsetIds = new Uint32Array(Math.floor(fullRows / 2));
            for (let i = 0; i < subsetIds.length; i++) {
              subsetIds[i] = minId + i * 2;
            }

            // Verify exact ground-truth matched count of `subsetIds` at `detailOffset: 6` (100% loaded)!
            await plot.setFilteredRowIds(subsetIds);
            await waitSettled(false);
            const truthBitmaskCount = await readWeightTotal();
            await plot.setFilteredRowIds(null);

            // First measure native `size: { field: 'turn' }` (with `area.0.turn` stored sums intact) at `detailOffset: -2` & `2`:
            const measureNativeTurn = async (detailOffset: number) => {
              plot.setViewOptions({ detailOffset, backgroundColor: '#0d1117', lightBackground: false });
              plot.setEncoding({
                pipeline: 'optical',
                color: { field: 'clusters_14' },
                size: { field: 'turn' },
                opticalTone: { fluxModel: { sampleGain: 'local' } },
              });
              await waitSettled(true);
              return await readWeightTotal();
            };
            const summarizedTurnNeg2 = await measureNativeTurn(-2);
            const summarizedTurnPos2 = await measureNativeTurn(2);

            // Now explicitly remove `turn` from `tm.mode0PlainAreaMatches` to test `size: { field: 'turn' }`
            // when the archive has ZERO stored sums for `turn`!
            delete tm.mode0PlainAreaMatches.turn;

            // 1. Test at `detailOffset: -2` (25,000 rows = 0.88%, ~113.4x gain),
            //    `detailOffset: 1` (125,000 rows = 4.4%, ~22.7x gain),
            //    and `detailOffset: 2` (458,389 rows = 16.2%, ~6.2x gain)
            const runAtOffset = async (detailOffset: number, capturePanel: boolean) => {
              plot.setViewOptions({ detailOffset, backgroundColor: '#0d1117', lightBackground: false });
              plot.setFilter(null);
              await plot.setFilteredRowIds(null);
              plot.setEncoding({
                pipeline: 'optical',
                color: { field: 'clusters_14' },
                size: null,
                opticalTone: { fluxModel: { sampleGain: 'local' } },
              });
              await waitSettled(true);
              const loadedRows = store.getActivePointsCount();

              // (a) Range filter `turn in [1, 3]` with `sampleGain: 'local'` vs `sampleGain: false`
              plot.setFilter({ ranges: { turn: [1, 3] }, unselectedOpacity: 0 });
              await waitSettled(true);
              const turn1To3GainTotal = await readWeightTotal();
              const pxGain = readCanvas();
              const blocksGain = blockLumas24(pxGain);
              const gainPng = capturePanel ? pxGain.pngDataUrl : '';

              plot.setEncoding({
                pipeline: 'optical',
                color: { field: 'clusters_14' },
                size: null,
                opticalTone: { fluxModel: { sampleGain: false } },
              });
              await waitSettled(false);
              const turn1To3NoGainTotal = await readWeightTotal();
              const blocksNoGain = blockLumas24(readCanvas());

              let maeGain = 0;
              let maeNoGain = 0;
              let litB = 0;
              for (let i = 0; i < 24 * 24; i++) {
                if (blocksFilteredTruth[i] > 0.08) {
                  maeGain += Math.abs(blocksGain[i] - blocksFilteredTruth[i]);
                  maeNoGain += Math.abs(blocksNoGain[i] - blocksFilteredTruth[i]);
                  litB++;
                }
              }
              maeGain /= Math.max(1, litB);
              maeNoGain /= Math.max(1, litB);

              // Restore `sampleGain: 'local'`
              plot.setEncoding({
                pipeline: 'optical',
                color: { field: 'clusters_14' },
                size: null,
                opticalTone: { fluxModel: { sampleGain: 'local' } },
              });

              // (b) Category filter `clusters_14 in ['0', '1', '7']`
              plot.setFilter({ categories: { clusters_14: ['0', '1', '7'] }, unselectedOpacity: 0 });
              await waitSettled(true);
              const cat017Total = await readWeightTotal();
              plot.setFilter(null);

              // (c) `setFilteredRowIds` bitmask (`unselectedOpacity: 0` AND 2-pass `unselectedOpacity: 0.2`)
              await plot.setFilteredRowIds(subsetIds);
              await waitSettled(true);
              const bitmaskTotal = await readWeightTotal();

              // Refinement C: 2-pass dimming (`unselectedOpacity: 0.2`) under `setFilteredRowIds` bitmask (`SLOT_MASK = 2u`, `HAS_GLOBAL = 0u`)
              // must still scale `main_unselected` in `runArea(1)` — prove this with ZERO matched foreground rows (`main_selected == 0`)!
              await plot.setFilteredRowIds(new Uint32Array([999_999_999]));
              plot.setFilter({ unselectedOpacity: 0.2 });
              await waitSettled(true);
              const pxBitmaskDim = readCanvas();
              let dimLitPixels = 0;
              for (let k = 0; k < pxBitmaskDim.data.length; k += 4) {
                if (pxBitmaskDim.data[k] > 20 || pxBitmaskDim.data[k + 1] > 24 || pxBitmaskDim.data[k + 2] > 32) {
                  dimLitPixels++;
                }
              }
              plot.setFilter(null);
              await plot.setFilteredRowIds(null);

              // (d) Unsummarized `size: { field: 'turn' }` (`mode0PlainAreaMatches.turn` deleted!)
              plot.setEncoding({
                pipeline: 'optical',
                color: { field: 'clusters_14' },
                size: { field: 'turn' },
                opticalTone: { fluxModel: { sampleGain: 'local' } },
              });
              await waitSettled(true);
              const hasCount1AreaForUnsumTurn =
                cr.areaCellsBuffer !== null && cr.activeAreaData?.column === '';
              const unsummarizedTurnTotal = await readWeightTotal();
              const loadedTurnRawSum = await readLoadedColumnSum('turn');
              const exactGlobalHtTurnEstimate = (fullRows / Math.max(1, loadedRows)) * loadedTurnRawSum;

              return {
                loadedRows,
                turn1To3GainTotal,
                turn1To3NoGainTotal,
                maeGain,
                maeNoGain,
                cat017Total,
                bitmaskTotal,
                dimLitPixels,
                hasCount1AreaForUnsumTurn,
                unsummarizedTurnTotal,
                exactGlobalHtTurnEstimate,
                gainPng,
              };
            };

            const offNeg2 = await runAtOffset(-2, false);
            const offPos1 = await runAtOffset(1, false);
            const offPos2 = await runAtOffset(2, true);

            // Also measure Dense-Place Detail (`2026-12-29_05_AUDIT` Problem 1) on LMSys Topics overview & zoomed-in (4.0x),
            // plus capture zoomed-in Dark (1A) and White (1B) & overview White (3A) proof panels!
            const measureMonoDetail = (px: { W: number; H: number; data: Uint8ClampedArray }) => {
              const lit: number[] = [];
              let atCeiling = 0;
              for (let i = 0; i < px.data.length; i += 4) {
                const v = px.data[i];
                if (v >= 5) {
                  lit.push(v / 255);
                  if (v >= 254) atCeiling++;
                }
              }
              lit.sort((a, b) => a - b);
              const pct = (q: number) =>
                lit.length === 0
                  ? 0
                  : lit[Math.min(lit.length - 1, Math.max(0, Math.floor(q * (lit.length - 1))))];
              const p90 = pct(0.9);
              const p99 = pct(0.99);
              const p100 = pct(1.0);
              return {
                litPixels: lit.length,
                p90: Math.round(p90 * 10000) / 10000,
                p99: Math.round(p99 * 10000) / 10000,
                p100: Math.round(p100 * 10000) / 10000,
                p100MinusP90: Math.round((p100 - p90) * 10000) / 10000,
                ceilingPct:
                  lit.length > 0 ? Math.round((atCeiling / lit.length) * 10000) / 10000 : 0,
              };
            };

            // Restore `turn` plain area match before overview/zoom detail & timing checks
            plot.fitView();
            plot.setFilter(null);
            plot.setViewOptions({
              detailOffset: 2,
              backgroundColor: '#000000',
              lightBackground: false,
              colorScale: [0xffffff, 0xffffff],
            });
            plot.setEncoding({
              pipeline: 'optical',
              color: null,
              size: null,
              opticalTone: { fluxModel: { sampleGain: 'local' } },
            });
            await waitSettled(true);
            const lmsysOverviewDetail = measureMonoDetail(readCanvas());

            const baseVp = plot.getViewport();
            plot.setViewport({ x: baseVp.x, y: baseVp.y, zoom: baseVp.zoom * 3.6 });
            await waitSettled(true);
            const lmsysZoomedDetail = measureMonoDetail(readCanvas());

            let topicsZoomDarkPng = '';
            let topicsZoomWhitePng = '';
            if (wantProofPanels) {
              plot.setViewOptions({ backgroundColor: '#0d1117', lightBackground: false });
              plot.setEncoding({
                pipeline: 'optical',
                color: { field: 'clusters_14' },
                size: null,
                opticalTone: { fluxModel: { sampleGain: 'local' } },
              });
              await waitSettled(true);
              topicsZoomDarkPng = readCanvas().pngDataUrl;

              plot.setViewOptions({ backgroundColor: '#ffffff', lightBackground: true });
              await waitSettled(true);
              topicsZoomWhitePng = readCanvas().pngDataUrl;
            }
            plot.fitView();
            plot.setViewOptions({ backgroundColor: '#0d1117', lightBackground: false });

            // Also measure 7-round single-frame GPU time on LMSys Topics (`960x540`, `detailOffset: 2`)
            stage.style.width = '960px';
            stage.style.height = '540px';
            plot.setViewOptions({ detailOffset: 2 });
            plot.setFilter(null);
            plot.setEncoding({
              pipeline: 'optical',
              color: { field: 'clusters_14' },
              size: null,
              opticalTone: { fluxModel: { sampleGain: 'local' } },
            });
            await waitSettled(true);
            const lmsysFullMs: number[] = [];
            const lmsysCachedMs: number[] = [];
            const projCtx = rl.getProjectionContexts((plot as any).session).current;
            for (let r = 0; r < 7; r++) {
              cr.autoExpSolved = false;
              await dev.queue.onSubmittedWorkDone();
              const t0 = performance.now();
              cr.render(rw.camera, store, undefined, projCtx);
              await dev.queue.onSubmittedWorkDone();
              lmsysFullMs.push(performance.now() - t0);

              const t1 = performance.now();
              cr.render(rw.camera, store, undefined, projCtx);
              await dev.queue.onSubmittedWorkDone();
              lmsysCachedMs.push(performance.now() - t1);
            }
            lmsysFullMs.sort((a, b) => a - b);
            lmsysCachedMs.sort((a, b) => a - b);
            stage.style.width = '800px';
            stage.style.height = '600px';

            plot.destroy();
            return {
              fullRows,
              truthTurnSum,
              truthTurn1To3Count,
              truthCat017,
              truthBitmaskCount,
              summarizedTurnNeg2,
              summarizedTurnPos2,
              offNeg2,
              offPos1,
              offPos2,
              lmsysOverviewDetail,
              lmsysZoomedDetail,
              lmsysTiming: {
                bestFullMs: Math.round(lmsysFullMs[0] * 100) / 100,
                medianFullMs: Math.round(lmsysFullMs[3] * 100) / 100,
                bestCachedMs: Math.round(lmsysCachedMs[0] * 100) / 100,
                medianCachedMs: Math.round(lmsysCachedMs[3] * 100) / 100,
              },
              panels: {
                topicsDark: topicsDarkPng,
                topicsWhite: topicsWhitePng,
                topicsZoomDark: topicsZoomDarkPng,
                topicsZoomWhite: topicsZoomWhitePng,
                filteredGain: offPos2.gainPng,
                filteredTruth: filteredTruthPng,
              },
            };
          },
          {
            u: urlLmsys,
            p: pref,
            wantProofPanels: Boolean(process.env.DEEPGRAPH_VISUAL_PROOF_OUT),
          }
        );

        lmsysProofPanels = lmsysCheck3.panels;
        console.log(
          '[Check 3B — LMSys Filtered & Unsummarized Totals + Frame Time]',
          JSON.stringify({
            fullRows: lmsysCheck3.fullRows,
            truthTurnSum: lmsysCheck3.truthTurnSum,
            truthTurn1To3Count: lmsysCheck3.truthTurn1To3Count,
            truthCat017: lmsysCheck3.truthCat017,
            truthBitmaskCount: lmsysCheck3.truthBitmaskCount,
            summarizedTurnNeg2: lmsysCheck3.summarizedTurnNeg2,
            summarizedTurnPos2: lmsysCheck3.summarizedTurnPos2,
            offNeg2: { ...lmsysCheck3.offNeg2, gainPng: undefined },
            offPos1: { ...lmsysCheck3.offPos1, gainPng: undefined },
            offPos2: { ...lmsysCheck3.offPos2, gainPng: undefined },
            lmsysOverviewDetail: lmsysCheck3.lmsysOverviewDetail,
            lmsysZoomedDetail: lmsysCheck3.lmsysZoomedDetail,
            lmsysTiming: lmsysCheck3.lmsysTiming,
          })
        );

        expect(lmsysCheck3.lmsysOverviewDetail.p100MinusP90).toBeGreaterThanOrEqual(0.05);
        expect(lmsysCheck3.lmsysOverviewDetail.ceilingPct).toBeLessThanOrEqual(0.03);
        expect(lmsysCheck3.lmsysZoomedDetail.p100MinusP90).toBeGreaterThanOrEqual(0.05);
        expect(lmsysCheck3.lmsysZoomedDetail.ceilingPct).toBeLessThanOrEqual(0.03);

        expect(lmsysCheck3.fullRows).toBe(2_835_490);
        expect(
          Math.abs(lmsysCheck3.summarizedTurnNeg2 - lmsysCheck3.truthTurnSum) /
            lmsysCheck3.truthTurnSum
        ).toBeLessThan(0.005);
        expect(
          Math.abs(lmsysCheck3.summarizedTurnPos2 - lmsysCheck3.truthTurnSum) /
            lmsysCheck3.truthTurnSum
        ).toBeLessThan(0.005);

        for (const [tag, r, hasPartialLeafSaturation] of [
          ['detailOffset=-2', lmsysCheck3.offNeg2, false],
          ['detailOffset=1', lmsysCheck3.offPos1, false],
          ['detailOffset=2', lmsysCheck3.offPos2, true],
        ] as const) {
          expect(r.hasCount1AreaForUnsumTurn, `${tag} count-1 area active`).toBe(true);
          expect(
            Math.abs(r.turn1To3GainTotal - lmsysCheck3.truthTurn1To3Count) /
              lmsysCheck3.truthTurn1To3Count,
            `${tag} turn in [1,3] total`
          ).toBeLessThan(0.01);
          // Confirm uncorrected `sampleGain: false` really was < 25% of true total!
          expect(r.turn1To3NoGainTotal / lmsysCheck3.truthTurn1To3Count).toBeLessThan(0.25);
          expect(
            Math.abs(r.cat017Total - lmsysCheck3.truthCat017) / lmsysCheck3.truthCat017,
            `${tag} categories total`
          ).toBeLessThan(0.01);
          expect(
            Math.abs(r.bitmaskTotal - lmsysCheck3.truthBitmaskCount) /
              lmsysCheck3.truthBitmaskCount,
            `${tag} setFilteredRowIds total`
          ).toBeLessThan(0.01);
          expect(r.dimLitPixels).toBeGreaterThan(20_000);

          if (hasPartialLeafSaturation) {
            // At `detailOffset: 2` (458k rows), outer Z=2 tiles are 100% loaded while inner Z=2 tiles
            // are capped at 25k: `sampleGain: 'local'` eliminates the central Z=2 square (> 2x block MAE drop,
            // measured ~5.0x!) AND unsummarized heavy-tailed `turn` is < 1.0% of the full 2.84M sum!
            expect(r.maeGain, `${tag} block MAE`).toBeLessThan(r.maeNoGain * 0.5);
            expect(
              Math.abs(r.unsummarizedTurnTotal - lmsysCheck3.truthTurnSum) /
                lmsysCheck3.truthTurnSum,
              `${tag} unsummarized size='turn' total`
            ).toBeLessThan(0.01);
          } else {
            // Uniformly capped coarse levels (`detailOffset: -2` = 25k rows / 0.88%, `detailOffset: 1` = 125k rows / 4.4%):
            // WebGPU `accumBuffer` matches the exact Horvitz-Thompson sample sum within < 0.35%,
            // and the heavy-tailed `turn` (`1..215`) random sample draw is within < 2.0% of the 2.84M sum!
            expect(
              Math.abs(r.unsummarizedTurnTotal - r.exactGlobalHtTurnEstimate) /
                r.exactGlobalHtTurnEstimate,
              `${tag} exact Horvitz-Thompson match`
            ).toBeLessThan(0.0035);
            expect(
              Math.abs(r.unsummarizedTurnTotal - lmsysCheck3.truthTurnSum) /
                lmsysCheck3.truthTurnSum,
              `${tag} coarse-sample Monte Carlo bound`
            ).toBeLessThan(0.02);
          }
        }
      }

      // Optional 6-panel live WebGPU visual proof composite (when DEEPGRAPH_VISUAL_PROOF_OUT is set)
      const proofOutPath = process.env.DEEPGRAPH_VISUAL_PROOF_OUT;
      if (
        proofOutPath &&
        lmsysProofPanels &&
        check12AndShop.proofPanels.panelEqualDark &&
        lmsysProofPanels.topicsDark
      ) {
        const compositeB64 = await page.evaluate(
          async (panels) => {
            const PW = 640;
            const PH = 480;
            const HEADER_H = 38;
            const PAD = 16;
            const W = PAD * 3 + PW * 2;
            const H = PAD * 4 + (PH + HEADER_H) * 3;
            const c = document.createElement('canvas');
            c.width = W;
            c.height = H;
            const ctx = c.getContext('2d')!;
            ctx.fillStyle = '#161b22';
            ctx.fillRect(0, 0, W, H);

            const items = [
              { col: 0, row: 0, title: '1A. LMSys Topics Zoomed In (3.6x) — Dark (#0d1117, Inner Folds & Cores)', url: panels.topicsZoomDark },
              { col: 1, row: 0, title: '1B. LMSys Topics Zoomed In (3.6x) — White (#ffffff, True Legend + Folds)', url: panels.topicsZoomWhite },
              { col: 0, row: 1, title: '2A. Shop Sales Coloured by items (1..9, Viridis) — True Blue Avg (~2.9, No Grey)', url: panels.shopItemsViridis },
              { col: 1, row: 1, title: '2B. Equal 300k Blue #4e79a7 vs 300k Orange #f28e2b — Equal Cover (~0.49 = ~0.49)', url: panels.equalDark },
              { col: 0, row: 2, title: '3A. LMSys 2.84M Topics Overview — White (#ffffff, True Legend Colours)', url: panels.topicsWhite },
              { col: 1, row: 2, title: '3B. LMSys Filtered turn in [1, 3] — sampleGain: "local" (detailOffset=2)', url: panels.filteredGain },
            ];

            for (const it of items) {
              const x = PAD + it.col * (PW + PAD);
              const y = PAD + it.row * (PH + HEADER_H + PAD);
              ctx.fillStyle = '#21262d';
              ctx.fillRect(x, y, PW, HEADER_H + PH);
              ctx.fillStyle = '#e6edf3';
              ctx.font = '600 13px system-ui, -apple-system, Segoe UI, sans-serif';
              ctx.fillText(it.title, x + 12, y + 24);
              const img = new Image();
              img.src = it.url;
              await img.decode();
              ctx.drawImage(img, x, y + HEADER_H, PW, PH);
              ctx.strokeStyle = '#30363d';
              ctx.lineWidth = 1;
              ctx.strokeRect(x + 0.5, y + 0.5, PW - 1, HEADER_H + PH - 1);
            }
            return c.toDataURL('image/png').replace(/^data:image\/png;base64,/, '');
          },
          {
            topicsZoomDark: lmsysProofPanels.topicsZoomDark,
            topicsZoomWhite: lmsysProofPanels.topicsZoomWhite,
            shopItemsViridis: check12AndShop.proofPanels.panelShopItemsViridis,
            equalDark: check12AndShop.proofPanels.panelEqualDark,
            topicsWhite: lmsysProofPanels.topicsWhite,
            filteredGain: lmsysProofPanels.filteredGain,
          }
        );
        fs.mkdirSync(path.dirname(proofOutPath), { recursive: true });
        fs.writeFileSync(proofOutPath, Buffer.from(compositeB64, 'base64'));
        console.log('[6-Panel Visual Proof Written]', proofOutPath);
      }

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

  test('getDensityInfo() runtime truth: 250ms slow-link area_loading, HTTP-500 area_failed + 15s automatic self-heal across all 4 modes (+ sticky dead server), and ~3,000-row all_rows_loaded across all 6 modes & 3x zoom', async ({
    page,
  }, testInfo) => {
    test.setTimeout(120_000);
    const pref = testInfo.project.name.includes('discrete')
      ? 'high-performance'
      : 'low-power';

    const shopLarge = buildShopSalesV02Archive(180_000);
    const shopPieces = await inspectArchiveBufferPieces(shopLarge.archive);
    const areaSpans = shopPieces.pieces.filter((p) => p.laneKind === 'area');
    expect(areaSpans.length).toBeGreaterThan(0);
    const minAreaByte = Math.min(...areaSpans.map((p) => p.start));
    const maxAreaByte = Math.max(...areaSpans.map((p) => p.end));
    const virAreaSpans = shopPieces.pieces.filter((p) => p.laneName === 'area.0.val_viridis');
    expect(virAreaSpans.length).toBeGreaterThan(0);
    const minVirAreaByte = Math.min(...virAreaSpans.map((p) => p.start));
    const maxVirAreaByte = Math.max(...virAreaSpans.map((p) => p.end));

    // ~3,000-row archives (`Z = 0..2`, multi-tile `tileCapacity = 400`, plus real `small_plain.arrowtiles` `3,009` rows):
    const smallV01Buf = buildSmallV01Archive(3_000);
    const smallNoAreaV02Buf = buildNoAreaV02Archive(3_000);
    const smallWithAreaV02 = buildShopSalesV02Archive(3_000, {
      maxZoom: 2,
      tileCapacity: 400,
    });

    const rangeSrv = await attachSameOriginRangeRouter(page);
    const urlShopSlow = rangeSrv.registerBuffer('shop_slow_250ms.arrowtiles', shopLarge.archive);
    const urlShop500Heal1 = rangeSrv.registerBuffer('shop_500_m1.arrowtiles', shopLarge.archive);
    const urlShop500Heal2 = rangeSrv.registerBuffer('shop_500_m2.arrowtiles', shopLarge.archive);
    const urlShop500Heal3 = rangeSrv.registerBuffer('shop_500_m3.arrowtiles', shopLarge.archive);
    const urlShop500Heal4 = rangeSrv.registerBuffer('shop_500_m4.arrowtiles', shopLarge.archive);
    const urlShop500Sticky = rangeSrv.registerBuffer('shop_500_sticky.arrowtiles', shopLarge.archive);
    const urlShop500PerLane = rangeSrv.registerBuffer('shop_500_per_lane.arrowtiles', shopLarge.archive);
    const urlSmallV01 = rangeSrv.registerBuffer('small_3k_v01.arrowtiles', smallV01Buf);
    const urlSmallNoAreaV02 = rangeSrv.registerBuffer('small_3k_no_area_v02.arrowtiles', smallNoAreaV02Buf);
    const urlSmallWithAreaV02 = rangeSrv.registerBuffer('small_3k_with_area_v02.arrowtiles', smallWithAreaV02.archive);
    const urlRealSmallPlain = rangeSrv.registerFile(
      'real_small_plain_3009.arrowtiles',
      path.join(FIXTURES_DIR, 'small_plain.arrowtiles')
    );

    const overlapsAreaPiece = (req: RecordedRangeRequest) =>
      req.end > minAreaByte && req.start < maxAreaByte;

    try {
      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      let allowExpectedArea500 = false;
      page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
      page.on('console', (m) => {
        if (m.type() === 'error' && !m.text().includes('favicon.ico')) {
          if (
            allowExpectedArea500 &&
            (m.text().includes('500') || m.text().includes('Failed to load resource'))
          ) {
            return;
          }
          consoleErrors.push(m.text());
        }
      });

      await page.route('**/__v02_density_truth.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#0d1117"><div id="stage" style="width:640px;height:400px"></div></body></html>`,
        });
      });
      await page.goto('/__v02_density_truth.html', { waitUntil: 'domcontentloaded' });
      await page.evaluate(async () => {
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
      });

      // =====================================================================
      // Part 1: Slow-connection `250 ms` latency check on `"area"` pieces
      // =====================================================================
      let delayedAreaReqs = 0;
      let releaseAreaAfterPointsObserved!: () => void;
      const pointsObservedGate = new Promise<void>((resolve) => {
        releaseAreaAfterPointsObserved = resolve;
      });
      await page.exposeFunction('__notifySlowLinkPointsObserved', () => {
        releaseAreaAfterPointsObserved();
      });
      await page.route('**/__range_v02/shop_slow_250ms.arrowtiles*', async (route, request) => {
        const rangeHdr = request.headers()['range'] ?? request.headers()['Range'];
        if (typeof rangeHdr === 'string') {
          const m = /^bytes=(\d+)-(\d*)$/.exec(rangeHdr.trim());
          if (m) {
            const s = parseInt(m[1], 10);
            const e = m[2] ? parseInt(m[2], 10) + 1 : shopLarge.archive.byteLength;
            if (e > minAreaByte && s < maxAreaByte) {
              delayedAreaReqs++;
              await Promise.all([
                new Promise((r) => setTimeout(r, 250)),
                Promise.race([
                  pointsObservedGate,
                  new Promise((r) => setTimeout(r, 4_000)),
                ]),
              ]);
            }
          }
        }
        await route.fallback();
      });

      const slowLinkCheck = await page.evaluate(
        async ({ u, p, totalRows }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const events: { kind: string; reason: string; loadedRows: number; tMs: number }[] = [];
          const t0 = performance.now();
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            powerPreference: p,
          });
          plot.on('density', (info) => {
            events.push({
              kind: info.kind,
              reason: info.reason,
              loadedRows: info.loadedRows,
              tMs: Math.round(performance.now() - t0),
            });
          });
          await plot.load(u, {
            encoding: {
              pipeline: 'optical',
              color: { field: 'department' },
              size: null,
              opticalTone: { fluxModel: {} },
            },
          });
          const immediateAfterLoad = plot.getDensityInfo();
          let sawPointsWithAreaStillLoading = false;
          let pointsDuringLoading = 0;
          let prematureExactOrEstimate = false;
          let notifiedGate = false;

          const dl = performance.now() + 8_000;
          while (performance.now() < dl) {
            const cur = plot.getDensityInfo();
            if (cur.kind === 'exact') break;
            if (cur.kind === 'estimate') prematureExactOrEstimate = true;
            if (
              cur.loadedRows > 0 &&
              cur.loadedRows < totalRows &&
              cur.kind === 'loaded_only' &&
              cur.reason === 'area_loading'
            ) {
              sawPointsWithAreaStillLoading = true;
              pointsDuringLoading = Math.max(pointsDuringLoading, cur.loadedRows);
              if (!notifiedGate) {
                notifiedGate = true;
                await (window as any).__notifySlowLinkPointsObserved();
              }
            }
            await new Promise((r) => setTimeout(r, 12));
          }
          if (!notifiedGate) {
            await (window as any).__notifySlowLinkPointsObserved();
          }
          const settled = plot.getDensityInfo();
          plot.destroy();
          return {
            immediateAfterLoad,
            sawPointsWithAreaStillLoading,
            pointsDuringLoading,
            prematureExactOrEstimate,
            settled,
            events,
          };
        },
        { u: urlShopSlow, p: pref, totalRows: shopLarge.totalRows }
      );
      await page.unroute('**/__range_v02/shop_slow_250ms.arrowtiles*');

      expect(delayedAreaReqs).toBeGreaterThan(0);
      expect(slowLinkCheck.immediateAfterLoad).toMatchObject({
        kind: 'loaded_only',
        reason: 'area_loading',
      });
      expect(slowLinkCheck.prematureExactOrEstimate).toBe(false);
      expect(slowLinkCheck.sawPointsWithAreaStillLoading).toBe(true);
      expect(slowLinkCheck.pointsDuringLoading).toBeGreaterThan(10_000);
      expect(slowLinkCheck.settled).toMatchObject({
        kind: 'exact',
        reason: 'area_counts_and_sums',
        totalRows: shopLarge.totalRows,
      });
      expect(slowLinkCheck.events.map((e) => `${e.kind}:${e.reason}`)).toEqual([
        'loaded_only:area_loading',
        'exact:area_counts_and_sums',
      ]);

      // =====================================================================
      // Part 2: ~3,000-row `all_rows_loaded` across all 6 modes + `3x` spatial zoom
      // =====================================================================
      const allRowsCheck = await page.evaluate(
        async ({ uV01, uNoArea, uRealSmallPlain, uWithArea, p }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            powerPreference: p,
          });
          const events: { kind: string; reason: string }[] = [];
          plot.on('density', (info) => {
            events.push({ kind: info.kind, reason: info.reason });
          });

          const waitIdlePlot = async () => {
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const tm = diag.getTileManager();
            const st = diag.tileStore;
            const rl = (plot as any).renderLoop;
            await new Promise((r) => requestAnimationFrame(r));
            const dl = performance.now() + 8_000;
            while (
              performance.now() < dl &&
              (st.hasPendingLanesState ||
                rl.hasPendingUpdates ||
                (tm &&
                  (tm.cacheChanged ||
                    tm.loadingTiles.size > 0 ||
                    tm.hasPendingColumnAppends ||
                    tm.hasPendingAreaWork)))
            ) {
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          };

          // (a) `.arrowtiles 0.1` (`3,000` rows across `Z = 0..2`):
          await plot.load(uV01);
          const v01BeforeTiles = plot.getDensityInfo();
          await waitIdlePlot();
          const v01AllLoaded = plot.getDensityInfo();

          // (b1) `.arrowtiles 0.2` without counts (`--area none`, `3,000` rows):
          await plot.load(uNoArea);
          const v02NoAreaBeforeTiles = plot.getDensityInfo();
          await waitIdlePlot();
          const v02NoAreaAllLoaded = plot.getDensityInfo();

          // (b2) Real `duckdb-arrowtiles` `small_plain.arrowtiles` (`3,009` rows across 80 `Z=0..4` tiles):
          //      Zero-config `load` starts in Part 3's default density-accurate view (`exact / area_counts_and_sums`),
          //      while explicit `pipeline: 'cartesian'` without sums for `mag` starts `loaded_only` at `Z=2`,
          //      reaches `'all_rows_loaded'` across all 80 tiles, and drops out synchronously in `0 ms` on chart axes / `detailOffset: 0`:
          await plot.load(uRealSmallPlain, {
            keepColumns: ['val_f32', 'val_f64', 'val_i16', 'x', 'y'],
          });
          await waitIdlePlot();
          const realSmallAutoDefaultAtZ2 = plot.getDensityInfo();
          plot.setEncoding({ pipeline: 'cartesian' });
          await waitIdlePlot();
          const realSmallAtZ2 = plot.getDensityInfo(); // only Z=0..2 (< 3,009 rows) drawn in Cartesian!
          const realNonSpatialCols = plot
            .getMetadata()!
            .schemaFields.filter((f) => f !== 'x_u16' && f !== 'y_u16' && f !== 'row_id');
          // Pre-warm two non-spatial payload columns across all 80 tiles so `hasPendingLanesState === false` on switch!
          plot.setViewOptions({ detailOffset: plot.getMetadata()!.archiveMaxZoom });
          plot.setEncoding({
            color: { field: realNonSpatialCols[0] },
            size: { field: realNonSpatialCols[1] },
          });
          await waitIdlePlot();
          const realSmallAll80Loaded = plot.getDensityInfo(); // all 80 tiles = 3,009 rows drawn!
          const eventsBeforeRealChart = events.length;
          plot.setEncoding({ x: realNonSpatialCols[0], y: realNonSpatialCols[1] });
          const realSmallSyncChartAxes = plot.getDensityInfo(); // 0 ms synchronous!
          const eventsAfterRealChartSync = events.length;
          const stReal = (plot as any)[INTERNAL_DIAGNOSTICS]().tileStore;
          stReal.transitionDurationMs = 20;
          await new Promise((r) => setTimeout(r, 45));
          await waitIdlePlot();
          const realSmallSettledChartAxes = plot.getDensityInfo();
          plot.setEncoding({ x: null, y: null, size: null });
          stReal.transitionDurationMs = 20;
          await new Promise((r) => setTimeout(r, 45));
          await waitIdlePlot();
          const realSmallRestoredSpatial = plot.getDensityInfo();
          const eventsBeforeDetail0 = events.length;
          plot.setViewOptions({ detailOffset: 0 });
          const realSmallSyncDetail0 = plot.getDensityInfo(); // 0 ms synchronous!
          const eventsAfterDetail0Sync = events.length;
          plot.setViewOptions({ detailOffset: 2 });

          // (c) `.arrowtiles 0.2` WITH counts (`3,000` rows across `Z = 0..2`) + row filters (`ranges`, `categories`, `setFilteredRowIds`):
          await plot.load(uWithArea, {
            keepColumns: ['department', 'revenue', 'items', 'val_viridis'],
            encoding: {
              pipeline: 'optical',
              color: { field: 'department' },
              size: null,
              opticalTone: { fluxModel: {} },
            },
          });
          const v02WithAreaBeforeTiles = plot.getDensityInfo();
          await waitIdlePlot();
          const v02WithAreaUnfiltered = plot.getDensityInfo();

          plot.setFilter({ ranges: { items: [1, 3] } });
          await waitIdlePlot();
          const v02FilteredRange = plot.getDensityInfo();

          plot.setFilter({ categories: { department: ['Electronics', 'Home'] } });
          await waitIdlePlot();
          const v02FilteredCategory = plot.getDensityInfo();

          const filterPromise = plot.setFilteredRowIds(
            Uint32Array.from({ length: 679 }, (_, i) => i + 1)
          );
          const v02DuringRowIdInFlight = plot.getDensityInfo();
          await filterPromise;
          plot.setFilter(null);
          await waitIdlePlot();
          const v02FilteredRowIds = plot.getDensityInfo();
          await plot.setFilteredRowIds(null);

          // (d) Unsummarized `size: 'items'`:
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'department' },
            size: { field: 'items' },
            opticalTone: { fluxModel: { sampleGain: 'local' } },
          });
          await waitIdlePlot();
          const v02UnsummarizedSize = plot.getDensityInfo();

          // (e) Custom non-spatial chart axes (`x: 'items', y: 'revenue'`):
          plot.setEncoding({ x: 'items', y: 'revenue' });
          const stRef = (plot as any)[INTERNAL_DIAGNOSTICS]().tileStore;
          stRef.transitionDurationMs = 30;
          await new Promise((r) => setTimeout(r, 60));
          await waitIdlePlot();
          const v02CustomChartAxes = plot.getDensityInfo();

          // Return to spatial axes, then test (f) `'points'` mode + `3x` spatial zoom (off-screen slots ready in VRAM!):
          plot.setEncoding({
            x: null,
            y: null,
            pipeline: 'cartesian',
            aggregation: 'points',
            color: { field: 'department' },
            size: null,
            opticalTone: null,
          });
          stRef.transitionDurationMs = 30;
          await new Promise((r) => setTimeout(r, 60));
          await waitIdlePlot();
          const v02PointsOverview = plot.getDensityInfo();

          const baseVp = plot.getViewport();
          plot.setViewport({ x: 10.0, y: 92.0, zoom: baseVp.zoom * 3.0 });
          await waitIdlePlot();
          const v02PointsZoomed3x = plot.getDensityInfo();

          plot.destroy();
          return {
            v01BeforeTiles,
            v01AllLoaded,
            v02NoAreaBeforeTiles,
            v02NoAreaAllLoaded,
            realSmallAutoDefaultAtZ2,
            realSmallAtZ2,
            realSmallAll80Loaded,
            realSmallSyncChartAxes,
            realSmallSettledChartAxes,
            realSmallRestoredSpatial,
            realSmallSyncDetail0,
            realChartEmittedSync: eventsAfterRealChartSync > eventsBeforeRealChart,
            realDetail0EmittedSync: eventsAfterDetail0Sync > eventsBeforeDetail0,
            v02WithAreaBeforeTiles,
            v02WithAreaUnfiltered,
            v02FilteredRange,
            v02FilteredCategory,
            v02DuringRowIdInFlight,
            v02FilteredRowIds,
            v02UnsummarizedSize,
            v02CustomChartAxes,
            v02PointsOverview,
            v02PointsZoomed3x,
            events,
          };
        },
        {
          uV01: urlSmallV01,
          uNoArea: urlSmallNoAreaV02,
          uRealSmallPlain: urlRealSmallPlain,
          uWithArea: urlSmallWithAreaV02,
          p: pref,
        }
      );

      expect(allRowsCheck.v01BeforeTiles).toMatchObject({ kind: 'loaded_only', reason: 'no_area_summaries' });
      expect(allRowsCheck.v01AllLoaded).toMatchObject({ kind: 'exact', reason: 'all_rows_loaded', loadedRows: 3_000, totalRows: 3_000 });
      expect(allRowsCheck.v02NoAreaBeforeTiles).toMatchObject({ kind: 'loaded_only', reason: 'no_area_summaries' });
      expect(allRowsCheck.v02NoAreaAllLoaded).toMatchObject({ kind: 'exact', reason: 'all_rows_loaded', loadedRows: 3_000, totalRows: 3_000 });
      expect(allRowsCheck.realSmallAutoDefaultAtZ2).toMatchObject({
        kind: 'exact',
        reason: 'area_counts_and_sums',
        totalRows: 3_009,
      });
      expect(allRowsCheck.realSmallAutoDefaultAtZ2.loadedRows).toBeLessThan(3_009);
      expect(allRowsCheck.realSmallAtZ2).toMatchObject({ kind: 'loaded_only', totalRows: 3_009 });
      expect(allRowsCheck.realSmallAtZ2.loadedRows).toBeLessThan(3_009);
      expect(allRowsCheck.realSmallAll80Loaded).toMatchObject({ kind: 'exact', reason: 'all_rows_loaded', loadedRows: 3_009, totalRows: 3_009 });
      expect(allRowsCheck.realSmallSyncChartAxes).toMatchObject({ kind: 'loaded_only', reason: 'non_spatial_axes' });
      expect(allRowsCheck.realChartEmittedSync).toBe(true);
      expect(allRowsCheck.realSmallSettledChartAxes).toMatchObject({ kind: 'loaded_only', reason: 'non_spatial_axes' });
      expect(allRowsCheck.realSmallRestoredSpatial).toMatchObject({
        kind: 'exact',
        reason: 'all_rows_loaded',
        loadedRows: 3_009,
      });
      expect(allRowsCheck.realSmallSyncDetail0).toMatchObject({ kind: 'loaded_only', totalRows: 3_009 });
      expect(allRowsCheck.realSmallSyncDetail0.reason).not.toBe('all_rows_loaded');
      expect(allRowsCheck.realDetail0EmittedSync).toBe(true);
      expect(allRowsCheck.v02WithAreaBeforeTiles).toMatchObject({ kind: 'loaded_only', reason: 'area_loading' });
      expect(allRowsCheck.v02WithAreaUnfiltered).toMatchObject({ kind: 'exact', reason: 'all_rows_loaded', loadedRows: 3_000, totalRows: 3_000 });
      expect(allRowsCheck.v02FilteredRange).toMatchObject({ kind: 'exact', reason: 'all_rows_loaded', totalRows: 3_000 });
      expect(allRowsCheck.v02FilteredCategory).toMatchObject({ kind: 'exact', reason: 'all_rows_loaded', totalRows: 3_000 });
      expect(allRowsCheck.v02DuringRowIdInFlight.reason).not.toBe('all_rows_loaded');
      expect(allRowsCheck.v02FilteredRowIds).toMatchObject({ kind: 'exact', reason: 'all_rows_loaded', totalRows: 3_000 });
      expect(allRowsCheck.v02UnsummarizedSize).toMatchObject({ kind: 'exact', reason: 'all_rows_loaded', totalRows: 3_000 });
      expect(allRowsCheck.v02CustomChartAxes).toMatchObject({ kind: 'exact', reason: 'all_rows_loaded', loadedRows: 3_000, totalRows: 3_000 });
      expect(allRowsCheck.v02PointsOverview).toMatchObject({ kind: 'exact', reason: 'all_rows_loaded', loadedRows: 3_000, totalRows: 3_000 });
      expect(allRowsCheck.v02PointsZoomed3x).toMatchObject({ kind: 'exact', reason: 'all_rows_loaded', totalRows: 3_000 });
      expect(allRowsCheck.v02PointsZoomed3x.loadedRows).toBeLessThan(3_000);
      for (let i = 1; i < allRowsCheck.events.length; i++) {
        expect(`${allRowsCheck.events[i].kind}:${allRowsCheck.events[i].reason}`).not.toBe(
          `${allRowsCheck.events[i - 1].kind}:${allRowsCheck.events[i - 1].reason}`
        );
      }

      // =====================================================================
      // Part 3: HTTP 500 on `"area"` pieces + automatic `15 s` self-heal (`0` clicks!)
      //         across ALL 4 Claude modes + 5th permanently dead server sticky check!
      // =====================================================================
      allowExpectedArea500 = true;
      let healableFaultActive = true;
      let area500Count = 0;
      const healableRoutes = new Set([
        'shop_500_m1.arrowtiles',
        'shop_500_m2.arrowtiles',
        'shop_500_m3.arrowtiles',
        'shop_500_m4.arrowtiles',
      ]);
      rangeSrv.setFaultInjector((req) => {
        if (
          req.routeKey === 'shop_500_per_lane.arrowtiles' &&
          req.end > minVirAreaByte &&
          req.start < maxVirAreaByte
        ) {
          area500Count++;
          return { status: 500 };
        }
        if (!overlapsAreaPiece(req)) return null;
        if (req.routeKey === 'shop_500_sticky.arrowtiles') {
          area500Count++;
          return { status: 500 };
        }
        if (healableFaultActive && healableRoutes.has(req.routeKey)) {
          area500Count++;
          return { status: 500 };
        }
        return null;
      });

      // Part 3a: Rapid per-lane HTTP-500 `setEncoding` switch check (`val_viridis` sum lane HTTP 500 <-> `revenue` sum lane HTTP 200):
      const perLaneSwitchCheck = await page.evaluate(
        async ({ u, p }) => {
          const { Deepgraph } = await import('/src/index.ts');
          document.body.innerHTML = `<div id="st_perlane" style="width:320px;height:200px;background:#0d1117"></div>`;
          const plot = await Deepgraph.create(document.getElementById('st_perlane')!, {
            powerPreference: p,
          });
          const events: string[] = [];
          plot.on('density', (info) => events.push(`${info.kind}:${info.reason}`));
          await plot.load(u, {
            encoding: {
              pipeline: 'cartesian',
              aggregation: 'mean_field',
              color: { field: 'val_viridis', scale: 'viridis' },
              size: null,
              opticalTone: null,
            },
          });
          const waitReason = async (want: string, timeout = 10_000) => {
            const dl = performance.now() + timeout;
            let sawExactOrEstimate = false;
            while (performance.now() < dl) {
              const cur = plot.getDensityInfo();
              if (cur.reason === want) return { cur, sawExactOrEstimate };
              if (cur.kind === 'exact' || cur.kind === 'estimate') sawExactOrEstimate = true;
              await new Promise((r) => setTimeout(r, 20));
            }
            return { cur: plot.getDensityInfo(), sawExactOrEstimate };
          };
          const failA = await waitReason('area_failed');
          // Switch to `revenue` (HTTP 200!) -> immediate `area_loading` (0 leaked `area_failed`!) -> `area_counts_and_sums`:
          plot.setEncoding({ color: { field: 'revenue', scale: 'viridis' } });
          const immB = plot.getDensityInfo();
          const okB = await waitReason('area_counts_and_sums');
          // Rapid back-to-back switch `revenue -> points_mode -> val_viridis` (still HTTP 500!):
          plot.setEncoding({ aggregation: 'points', color: { field: 'department' } });
          plot.setEncoding({
            aggregation: 'mean_field',
            color: { field: 'val_viridis', scale: 'viridis' },
          });
          const immBackA = plot.getDensityInfo();
          const failA2 = await waitReason('area_failed');
          plot.destroy();
          return { failA, immB, okB, immBackA, failA2, events };
        },
        { u: urlShop500PerLane, p: pref }
      );
      expect(perLaneSwitchCheck.failA.cur).toMatchObject({ kind: 'loaded_only', reason: 'area_failed' });
      expect(perLaneSwitchCheck.failA.sawExactOrEstimate).toBe(false);
      expect(perLaneSwitchCheck.immB).toMatchObject({ kind: 'loaded_only', reason: 'area_loading' });
      expect(perLaneSwitchCheck.okB.cur).toMatchObject({ kind: 'exact', reason: 'area_counts_and_sums' });
      expect(perLaneSwitchCheck.immBackA).toMatchObject({ kind: 'loaded_only', reason: 'area_loading' });
      expect(perLaneSwitchCheck.failA2.cur).toMatchObject({ kind: 'loaded_only', reason: 'area_failed' });
      expect(perLaneSwitchCheck.failA2.sawExactOrEstimate).toBe(false);
      for (let i = 1; i < perLaneSwitchCheck.events.length; i++) {
        expect(perLaneSwitchCheck.events[i]).not.toBe(perLaneSwitchCheck.events[i - 1]);
      }

      const startedModes = await page.evaluate(
        async ({ urls, p }) => {
          const { Deepgraph } = await import('/src/index.ts');
          document.body.innerHTML = [0, 1, 2, 3, 4]
            .map(
              (idx) =>
                `<div id="st_${idx}" style="width:320px;height:200px;display:inline-block;background:#0d1117"></div>`
            )
            .join('');

          const specs = [
            {
              name: 'normal_local_gain',
              url: urls.m1,
              encoding: {
                pipeline: 'optical' as const,
                color: { field: 'department' },
                size: null,
                opticalTone: { fluxModel: { sampleGain: 'local' as const } },
              },
              filter: null,
              expectedHealed: { kind: 'exact', reason: 'area_counts_and_sums' },
            },
            {
              name: 'smooth_no_gain',
              url: urls.m2,
              encoding: {
                pipeline: 'optical' as const,
                color: { field: 'val_viridis', scale: 'viridis' as const, domain: [0, 100] as [number, number] },
                size: null,
                opticalTone: { fluxModel: { sampleGain: false as const } },
              },
              filter: null,
              expectedHealed: { kind: 'exact', reason: 'area_counts_and_sums' },
            },
            {
              name: 'mean_field_mode2',
              url: urls.m3,
              encoding: {
                pipeline: 'cartesian' as const,
                aggregation: 'mean_field' as const,
                color: { field: 'revenue', scale: 'viridis' as const },
                size: null,
                opticalTone: null,
              },
              filter: null,
              expectedHealed: { kind: 'exact', reason: 'area_counts_and_sums' },
            },
            {
              name: 'filtered_local_gain',
              url: urls.m4,
              encoding: {
                pipeline: 'optical' as const,
                color: { field: 'department' },
                size: null,
                opticalTone: { fluxModel: { sampleGain: 'local' as const } },
              },
              filter: { ranges: { items: [1, 3] as const } },
              expectedHealed: { kind: 'estimate', reason: 'row_filter' },
            },
            {
              name: 'sticky_dead_server',
              url: urls.sticky,
              encoding: {
                pipeline: 'optical' as const,
                color: { field: 'department' },
                size: null,
                opticalTone: { fluxModel: { sampleGain: 'local' as const } },
              },
              filter: null,
              expectedHealed: { kind: 'loaded_only', reason: 'area_failed' },
            },
          ];

          const handles: any[] = [];
          for (let i = 0; i < specs.length; i++) {
            const sp = specs[i];
            const plot = await Deepgraph.create(document.getElementById(`st_${i}`)!, {
              powerPreference: p,
              ...(sp.filter ? { filter: sp.filter } : {}),
            });
            const events: { kind: string; reason: string; loadedRows: number; tMs: number }[] = [];
            const t0 = performance.now();
            plot.on('density', (info) => {
              events.push({
                kind: info.kind,
                reason: info.reason,
                loadedRows: info.loadedRows,
                tMs: Math.round(performance.now() - t0),
              });
            });
            await plot.load(sp.url, { encoding: sp.encoding });
            handles.push({
              name: sp.name,
              plot,
              events,
              expectedHealed: sp.expectedHealed,
              initial: plot.getDensityInfo(),
              sawPrematureExactOrEstimate: false,
            });
          }

          // Wait until ALL 5 plots exhaust their 4 retries (`~3.5s`) and transition to `'loaded_only' / 'area_failed'`!
          const dlFail = performance.now() + 10_000;
          while (performance.now() < dlFail) {
            let allFailed = true;
            for (const h of handles) {
              const cur = h.plot.getDensityInfo();
              if (cur.kind === 'exact' || cur.kind === 'estimate') {
                h.sawPrematureExactOrEstimate = true;
              }
              if (cur.reason !== 'area_failed') allFailed = false;
            }
            if (allFailed) break;
            await new Promise((r) => setTimeout(r, 25));
          }

          (window as any).__densityHealHandles = handles;
          return handles.map((h) => ({
            name: h.name,
            initial: h.initial,
            atFailed: h.plot.getDensityInfo(),
            sawPrematureExactOrEstimate: h.sawPrematureExactOrEstimate,
            eventsSoFar: [...h.events],
          }));
        },
        {
          urls: {
            m1: urlShop500Heal1,
            m2: urlShop500Heal2,
            m3: urlShop500Heal3,
            m4: urlShop500Heal4,
            sticky: urlShop500Sticky,
          },
          p: pref,
        }
      );

      expect(area500Count).toBeGreaterThanOrEqual(20);
      for (const m of startedModes) {
        expect(m.initial, `${m.name} initial`).toMatchObject({
          kind: 'loaded_only',
          reason: 'area_loading',
        });
        expect(m.sawPrematureExactOrEstimate, `${m.name} 0 premature exact/estimate`).toBe(false);
        expect(m.atFailed, `${m.name} at retry exhaustion`).toMatchObject({
          kind: 'loaded_only',
          reason: 'area_failed',
          totalRows: shopLarge.totalRows,
        });
        // Point tiles STILL loaded and rendered while only `"area"` failed!
        expect(m.atFailed.loadedRows, `${m.name} loaded point rows`).toBeGreaterThan(10_000);
        expect(m.atFailed.loadedRows, `${m.name} partial rows`).toBeLessThan(shopLarge.totalRows);
        expect(
          m.eventsSoFar.map((e: any) => `${e.kind}:${e.reason}`),
          `${m.name} events up to area_failed`
        ).toEqual(['loaded_only:area_loading', 'loaded_only:area_failed']);
      }

      // Now clear the HTTP-500 fault on the 4 healable modes (leaving `sticky_dead_server` returning HTTP 500)
      // and wait for the automatic `15 s` self-heal recovery timer with ZERO user interaction!
      const sticky500BeforeCooldown = area500Count;
      healableFaultActive = false;

      const healedModes = await page.evaluate(async () => {
        const handles: any[] = (window as any).__densityHealHandles;
        const healable = handles.slice(0, 4);
        const sticky = handles[4];

        const dlHeal = performance.now() + 24_000;
        while (performance.now() < dlHeal) {
          const all4Healed = healable.every((h) => {
            const cur = h.plot.getDensityInfo();
            return cur.kind === h.expectedHealed.kind && cur.reason === h.expectedHealed.reason;
          });
          if (all4Healed) break;
          await new Promise((r) => setTimeout(r, 50));
        }
        // Let the sticky dead-server plot also run through its 15s background retry window (~4s of retries)
        // to prove `'area_failed'` stays sticky with 0 `'area_failed -> area_loading -> area_failed'` spam!
        await new Promise((r) => setTimeout(r, 4_200));

        const summary = handles.map((h) => ({
          name: h.name,
          expectedHealed: h.expectedHealed,
          final: h.plot.getDensityInfo(),
          events: [...h.events],
        }));
        for (const h of handles) h.plot.destroy();
        (window as any).__densityHealHandles = null;
        void sticky;
        return summary;
      });

      rangeSrv.setFaultInjector(null);
      // Confirm the sticky dead server genuinely attempted its 15s background retries against HTTP 500:
      expect(area500Count).toBeGreaterThan(sticky500BeforeCooldown);

      for (const m of healedModes) {
        expect(m.final, `${m.name} final`).toMatchObject(m.expectedHealed);
        const seq = m.events.map((e: any) => `${e.kind}:${e.reason}`);
        if (m.name === 'sticky_dead_server') {
          expect(seq, 'sticky_dead_server must emit 0 oscillation events across 15s retry').toEqual([
            'loaded_only:area_loading',
            'loaded_only:area_failed',
          ]);
        } else {
          expect(seq, `${m.name} clean self-heal event sequence`).toEqual([
            'loaded_only:area_loading',
            'loaded_only:area_failed',
            `${m.expectedHealed.kind}:${m.expectedHealed.reason}`,
          ]);
        }
      }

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

  test('First-frame getDensityInfo() truth after detailOffset -2 combined with viewport, exposure, colour, or filter changes', async ({
    page,
  }, testInfo) => {
    test.setTimeout(120_000);
    const pref = testInfo.project.name.includes('discrete')
      ? 'high-performance'
      : 'low-power';

    const shop = buildShopSalesV02Archive(180_000, { wholesaleOutlierRate: 0.004 });
    const cities = buildRegionalCitiesV02Archive(200_000, 6_000);
    const equalAllLoaded = buildEqualRowsV02Archive(50_000); // 100k rows across Z=0..2 -> 100% loaded at detailOffset=2 (regions=[])
    const equalPartial = buildEqualRowsV02Archive(300_000); // 600k rows across Z=0..2 -> partial at detailOffset=0

    const rangeSrv = await attachSameOriginRangeRouter(page);
    const pageErrors: string[] = [];
    const consoleErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => {
      if (m.type() === 'error' && !m.text().includes('favicon.ico')) {
        consoleErrors.push(m.text());
      }
    });

    try {
      const uShop = rangeSrv.registerBuffer('f1_shop.arrowtiles', shop.archive);
      const uCities = rangeSrv.registerBuffer('f1_cities.arrowtiles', cities.archive);
      const uEqAll = rangeSrv.registerBuffer('f1_eq_all.arrowtiles', equalAllLoaded);
      const uEqPart = rangeSrv.registerBuffer('f1_eq_part.arrowtiles', equalPartial);

      await page.setViewportSize({ width: 960, height: 640 });
      await page.route('**/__v02_first_frame_density.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: '<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#0d1117;"><div id="stage" style="width:960px;height:640px;"></div></body></html>',
        });
      });
      await page.goto('/__v02_first_frame_density.html', { waitUntil: 'domcontentloaded' });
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

      const results = await page.evaluate(
        async ({ uShop, uCities, uEqAll, uEqPart, p }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');

          const runScenario = async (
            name: string,
            url: string,
            initOpts: Record<string, any>,
            prepare: ((plot: any, waitSettled: () => Promise<void>) => Promise<void>) | null,
            mutate: (plot: any) => void
          ) => {
            const stage = document.getElementById('stage')!;
            stage.innerHTML = '';
            const plot = await Deepgraph.create(stage, {
              url,
              powerPreference: p,
              ...initOpts,
            });
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const tm = diag.getTileManager();
            const store = diag.tileStore;
            const cr = (plot as any).computeRasterizer;
            const rl = (plot as any).renderLoop;
            const rw = (plot as any).rendererWrapper;
            const dev: GPUDevice = rw.device;

            const waitSettled = async () => {
              const dl = performance.now() + 20_000;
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
                  store.hasPendingLanesState)
              ) {
                await new Promise((r) => setTimeout(r, 15));
              }
              await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
              await dev.queue.onSubmittedWorkDone();
            };

            // Copies cr.accumBuffer synchronously in the exact rAF turn right after RenderLoop draws Frame 1
            const snapFrameSync = () => {
              const W = rw.canvas.width;
              const H = rw.canvas.height;
              const byteLen = W * H * 16;
              const stg = dev.createBuffer({
                size: byteLen,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
              });
              const enc = dev.createCommandEncoder();
              enc.copyBufferToBuffer(cr.accumBuffer, 0, stg, 0, byteLen);
              dev.queue.submit([enc.finish()]);
              const relZoom = rw.camera.zoom / Math.max(1e-30, rw.baseZoom);
              const zp = store.evaluateLinearFluxZoomParams(relZoom)!;
              const info = plot.getDensityInfo();
              return {
                info,
                readTotal: async () => {
                  await stg.mapAsync(GPUMapMode.READ);
                  const u32 = new Uint32Array(stg.getMappedRange(0, byteLen));
                  const chOff = zp.linearPalette ? 3 : 0;
                  let sumW = 0;
                  for (let i = 0; i < W * H; i++) sumW += u32[i * 4 + chOff];
                  stg.unmap();
                  stg.destroy();
                  return (sumW / zp.fluxToU32Scale) * zp.cap;
                },
              };
            };

            await waitSettled();
            if (prepare) await prepare(plot, waitSettled);

            mutate(plot);

            // Capture the FIRST new frame after mutation (waiting only if pendingLanes holds the old view)
            const snaps = [];
            for (let f = 0; f < 16; f++) {
              await new Promise((r) => requestAnimationFrame(r));
              if (store.hasPendingLanesState) continue;
              snaps.push(snapFrameSync());
              if (!tm.hasPendingAreaWork && !rl.overlayDirty && !tm.cacheChanged) break;
            }
            await waitSettled();
            const settledSnap = snapFrameSync();
            const settledTotal = await settledSnap.readTotal();
            const frames = [];
            for (let i = 0; i < snaps.length; i++) {
              const total = await snaps[i].readTotal();
              frames.push({
                frame: i + 1,
                total,
                ratioToSettled: total / Math.max(1e-9, settledTotal),
                kind: snaps[i].info.kind,
                reason: snaps[i].info.reason,
                loadedRows: snaps[i].info.loadedRows,
              });
            }
            plot.destroy();
            return {
              name,
              settledTotal,
              settledInfo: settledSnap.info,
              frames,
            };
          };

          const scenarios = [];
          scenarios.push(
            await runScenario(
              'shop_zoom3_then_detail_minus2_and_fitView',
              uShop,
              { detailOffset: 2 },
              async (plot, waitSettled) => {
                plot.setViewport({ x: 50, y: 70, zoom: plot.getViewport().zoom * 3.0 });
                await waitSettled();
              },
              (plot) => {
                plot.setViewOptions({ detailOffset: -2 });
                plot.fitView();
              }
            )
          );
          scenarios.push(
            await runScenario(
              'cities_zoom3_then_detail_minus2_and_fitView',
              uCities,
              { detailOffset: 2 },
              async (plot, waitSettled) => {
                plot.setViewport({ x: 50, y: 70, zoom: plot.getViewport().zoom * 3.0 });
                await waitSettled();
              },
              (plot) => {
                plot.setViewOptions({ detailOffset: -2 });
                plot.fitView();
              }
            )
          );
          scenarios.push(
            await runScenario(
              'all_loaded_then_detail_minus2_and_exposure',
              uEqAll,
              { detailOffset: 2 },
              null,
              (plot) => {
                plot.setViewOptions({ detailOffset: -2, exposure: 1.1 });
              }
            )
          );
          scenarios.push(
            await runScenario(
              'partial_loaded_then_detail_minus2_and_unloaded_cat_color',
              uEqPart,
              { detailOffset: 0 },
              null,
              (plot) => {
                plot.setViewOptions({ detailOffset: -2, colorField: 'pair_gy' });
              }
            )
          );
          scenarios.push(
            await runScenario(
              'shop_smooth_area_then_detail_minus2_and_colorMax',
              uShop,
              {
                detailOffset: 2,
                encoding: {
                  pipeline: 'optical',
                  color: { field: 'val_viridis', scale: 'viridis', domain: [0, 100] },
                  size: null,
                  opticalTone: { fluxModel: { sampleGain: false } },
                },
              },
              null,
              (plot) => {
                plot.setViewOptions({ detailOffset: -2, colorMax: 50 });
              }
            )
          );

          const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
          return { scenarios, gpuStats: getGpuStats() };
        },
        { uShop, uCities, uEqAll, uEqPart, p: pref }
      );

      console.log('[First-Frame Density Truth]', JSON.stringify(results.scenarios));

      for (const sc of results.scenarios) {
        expect(sc.frames.length, `${sc.name} captured frames`).toBeGreaterThanOrEqual(1);
        expect(['exact', 'estimate']).toContain(sc.settledInfo.kind);
        for (const f of sc.frames) {
          if (f.kind === 'exact' || f.kind === 'estimate') {
            // Whenever getDensityInfo() claims exact or estimate (including on Frame 1!),
            // the rendered light on screen MUST match the settled total within 2% — NEVER 21%-53% dark!
            expect(
              Math.abs(f.ratioToSettled - 1.0),
              `${sc.name} frame #${f.frame} claimed ${f.kind}/${f.reason} with ratio=${f.ratioToSettled.toFixed(4)}`
            ).toBeLessThan(0.02);
          } else {
            expect(f.kind).toBe('loaded_only');
            expect(f.reason).toBe('area_loading');
          }
        }
      }

      expect(results.gpuStats.liveDevices).toBe(0);
      expect(results.gpuStats.liveBytes).toBe(0);
      expect(pageErrors).toEqual([]);
      expect(consoleErrors).toEqual([]);
    } finally {
      await rangeSrv.close();
    }
  });

  test('Legend formatting for Arrow Date32, Timestamp, ~0.00001, and <1e-12 columns (DOM legend + WebGPU ramp)', async ({
    page,
  }, testInfo) => {
    test.setTimeout(90_000);
    const pref = testInfo.project.name.includes('discrete') ? 'high-performance' : 'low-power';
    const archiveBuf = buildTemporalAndSmallNumbersV02Archive(2400);
    const rangeSrv = await attachSameOriginRangeRouter(page);
    const uTemporal = rangeSrv.registerBuffer('temporal_small_v02.arrowtiles', archiveBuf);

    try {
      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
      page.on('console', (m) => {
        if (m.type() === 'error' && !m.text().includes('favicon.ico')) {
          consoleErrors.push(m.text());
        }
      });

      await page.route('**/__v02_temporal_small_legend.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#0d1117"><div id="stage" style="width:640px;height:480px"></div><div id="legend"></div></body></html>`,
        });
      });
      await page.goto('/__v02_temporal_small_legend.html', { waitUntil: 'domcontentloaded' });

      const out = await page.evaluate(
        async ({ u, p }) => {
          const { installGpuStatsInstrumentation, getGpuStats } = await import(
            '/tests/helpers/gpuStats.ts'
          );
          installGpuStatsInstrumentation();
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { renderNumericLegend } = await import('/apps/gaia/ControlsPanel.ts');

          const stage = document.getElementById('stage')!;
          const legendEl = document.getElementById('legend')!;
          const plot = await Deepgraph.create(stage, {
            url: u,
            powerPreference: p,
            detailOffset: 0,
          });
          const getRefs = () => {
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            return {
              tm: diag.getTileManager(),
              store: diag.tileStore,
              cr: (plot as any).computeRasterizer,
              rl: (plot as any).renderLoop,
              rw: (plot as any).rendererWrapper,
              dev: (plot as any).rendererWrapper.device as GPUDevice,
            };
          };
          const waitSettled = async () => {
            await new Promise((r) => requestAnimationFrame(r));
            const dl = performance.now() + 15_000;
            while (performance.now() < dl) {
              const { tm, store, rl } = getRefs();
              if (
                store.getActivePointsCount() > 0 &&
                !rl.overlayDirty &&
                rl.framesInFlight === 0 &&
                !rl.hasPendingUpdates &&
                !tm.cacheChanged &&
                tm.loadingTiles.size === 0 &&
                !tm.hasPendingColumnAppends &&
                !tm.hasPendingAreaWork &&
                !store.hasPendingLanesState
              ) {
                break;
              }
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            await getRefs().dev.queue.onSubmittedWorkDone();
          };

          const inspectColumn = async (field: string) => {
            plot.setEncoding({ color: field });
            await waitSettled();
            const vs = plot.getViewState();
            renderNumericLegend(legendEl, vs);
            const domMin = legendEl.querySelector('.dg-numeric-legend-min')?.textContent ?? '';
            const domMax = legendEl.querySelector('.dg-numeric-legend-max')?.textContent ?? '';
            const barBg =
              (legendEl.querySelector('.dg-numeric-legend-bar') as HTMLElement | null)?.style
                .background ?? '';

            const { store, cr, rl, rw } = getRefs();
            const projCtx = rl.getProjectionContexts((plot as any).session).current;
            cr.render(rw.camera, store, undefined, projCtx);
            const W = rw.canvas.width;
            const H = rw.canvas.height;
            const oc = document.createElement('canvas');
            oc.width = W;
            oc.height = H;
            const ctx = oc.getContext('2d', { willReadFrequently: true })!;
            ctx.drawImage(rw.canvas, 0, 0);
            const px = ctx.getImageData(0, 0, W, H).data;
            let leftG = 0,
              leftN = 0,
              rightG = 0,
              rightN = 0;
            for (let y = 0; y < H; y++) {
              for (let x = 0; x < W; x++) {
                const i = (y * W + x) * 4;
                const r = px[i],
                  g = px[i + 1],
                  b = px[i + 2];
                if (r > 20 || g > 24 || b > 36) {
                  if (x < W * 0.45) {
                    leftG += g;
                    leftN++;
                  } else if (x > W * 0.55) {
                    rightG += g;
                    rightN++;
                  }
                }
              }
            }
            return {
              field,
              colorMin: vs.colorMin,
              colorMax: vs.colorMax,
              colorMinClamped: vs.colorMinClamped,
              colorMaxClamped: vs.colorMaxClamped,
              bounds: vs.formatColorDomainBounds,
              domMin,
              domMax,
              hasGradientStops: barBg.includes(',') && !barBg.includes('#d1d6db 0%, #d1d6db 100%'),
              leftMeanG: leftN > 0 ? leftG / leftN : 0,
              rightMeanG: rightN > 0 ? rightG / rightN : 0,
              litCount: leftN + rightN,
            };
          };

          const fieldTypes = plot.getMetadata()?.fieldTypes ?? {};
          const orderDateRes = await inspectColumn('order_date');
          const eventTsRes = await inspectColumn('event_ts');
          const loggedAtRes = await inspectColumn('logged_at');
          const traceConcRes = await inspectColumn('trace_conc');
          const femtoRes = await inspectColumn('femto_signal');

          plot.destroy();
          return {
            fieldTypes,
            orderDateRes,
            eventTsRes,
            loggedAtRes,
            traceConcRes,
            femtoRes,
            gpuStats: getGpuStats(),
          };
        },
        { u: uTemporal, p: pref }
      );

      console.log('[Temporal & Small-Number Legend Check]', JSON.stringify(out));

      expect(out.fieldTypes).toMatchObject({
        order_date: 'date32',
        event_ts: 'timestamp',
        logged_at: 'timestamp',
        trace_conc: 'float32',
        femto_signal: 'float64',
      });

      // 1. Arrow Date32 column: formatted as YYYY-MM-DD dates (never raw 13-digit epoch ms!)
      expect(out.orderDateRes.colorMinClamped).toBe(true);
      expect(out.orderDateRes.colorMaxClamped).toBe(true);
      expect(out.orderDateRes.domMin).toMatch(/^2020-01-\d{2} or less$/);
      expect(out.orderDateRes.domMax).toMatch(/^2023-12-\d{2} and more$/);
      expect(out.orderDateRes.bounds).toEqual([out.orderDateRes.domMin, out.orderDateRes.domMax]);
      expect(out.orderDateRes.hasGradientStops).toBe(true);

      // 2a. Intra-2-day Timestamp column: formatted with YYYY-MM-DD HH:MM
      expect(out.eventTsRes.colorMinClamped).toBe(true);
      expect(out.eventTsRes.colorMaxClamped).toBe(true);
      expect(out.eventTsRes.domMin).toMatch(/^2020-01-01 \d{2}:\d{2} or less$/);
      expect(out.eventTsRes.domMax).toMatch(/^2020-01-02 \d{2}:\d{2} and more$/);
      expect(out.eventTsRes.hasGradientStops).toBe(true);

      // 2b. Multi-year Timestamp column: formatted as YYYY-MM-DD
      expect(out.loggedAtRes.domMin).toMatch(/^2020-01-\d{2} or less$/);
      expect(out.loggedAtRes.domMax).toMatch(/^2023-\d{2}-\d{2} and more$/);

      // 3a. Small numbers around ~0.00001: plain decimal with sufficient digits + "or less" / "and more"
      //     AND live WebGPU Viridis ramp (right side much brighter green/yellow than left purple!)
      expect(out.traceConcRes.colorMinClamped).toBe(true);
      expect(out.traceConcRes.colorMaxClamped).toBe(true);
      expect(out.traceConcRes.domMin).toBe('0.00000383 or less');
      expect(out.traceConcRes.domMax).toBe('0.0000263 and more');
      expect(out.traceConcRes.hasGradientStops).toBe(true);
      expect(out.traceConcRes.litCount).toBeGreaterThan(500);
      expect(out.traceConcRes.rightMeanG).toBeGreaterThan(out.traceConcRes.leftMeanG + 35);

      // 3b. Ultra-small numbers < 1e-12: scientific notation with "or less" / "and more" (NEVER "0"!)
      expect(out.femtoRes.colorMinClamped).toBe(true);
      expect(out.femtoRes.colorMaxClamped).toBe(true);
      expect(out.femtoRes.domMin).toMatch(/^\d+(\.\d+)?e-13 or less$/);
      expect(out.femtoRes.domMax).toMatch(/^\d+(\.\d+)?e-12 and more$/);
      expect(out.femtoRes.hasGradientStops).toBe(true);
      expect(out.femtoRes.rightMeanG).toBeGreaterThan(out.femtoRes.leftMeanG + 35);

      expect(out.gpuStats.liveDevices).toBe(0);
      expect(out.gpuStats.liveBytes).toBe(0);
      expect(pageErrors).toEqual([]);
      expect(consoleErrors).toEqual([]);
    } finally {
      await rangeSrv.close();
    }
  });
});
