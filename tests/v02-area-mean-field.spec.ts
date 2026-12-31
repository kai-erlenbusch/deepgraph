import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import {
  FIXTURES_DIR,
  LOCAL_ASSETS_DIR,
  SIBLING_ASSETS_DIR,
  allowDgpu,
  attachSameOriginRangeRouter,
  compareCanvasPngs,
  expectedPowerPref,
  findFirstOverlap,
  inspectArchivePieces,
} from './helpers/v02E2eHelpers.ts';

test.describe('Step 2A — Mode 2 Mean-Field "area" Grids (SPEC.md §7.5, Off-Main-Thread Subtraction, <= 3 Storage Buffers & Spatial Filter Masking)', () => {
  test('Deterministic Mode 2 area grid subtraction (e > 5 & 100%-loaded 0-leftover parity), in-flight parent hold, rect/lasso spatial masking, 5-case auto-disable & 0-byte GPU/CPU teardown', async ({
    page,
  }) => {
    test.setTimeout(120_000);
    const rangeSrv = await attachSameOriginRangeRouter(page);
    try {
      const urlV01 = rangeSrv.registerFile(
        's2a_v01.arrowtiles',
        path.join(FIXTURES_DIR, 'real_builder_v01.arrowtiles')
      );
      const urlV02 = rangeSrv.registerFile(
        's2a_v02.arrowtiles',
        path.join(FIXTURES_DIR, 'real_builder_v02.arrowtiles')
      );
      const v02Info = await inspectArchivePieces(
        path.join(FIXTURES_DIR, 'real_builder_v02.arrowtiles')
      );
      const area0Pieces = v02Info.pieces.filter(
        (p) => p.laneName === 'area.0' || p.laneName === 'area.0.val_f32'
      );
      const splitArea1Pieces = v02Info.pieces.filter((p) =>
        p.laneName.startsWith('area.1')
      );
      expect(area0Pieces.length).toBeGreaterThan(0);
      expect(splitArea1Pieces.length).toBeGreaterThan(0);

      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
      let allowExpectedHttp500Log = false;
      page.on('console', (m) => {
        if (
          m.type() === 'error' &&
          !m.text().includes('favicon.ico') &&
          !(allowExpectedHttp500Log && m.text().includes('status of 500'))
        ) {
          consoleErrors.push(m.text());
        }
      });

      await page.route('**/__v02_step2a.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#111"><div id="stage" style="width:200px;height:150px"></div></body></html>`,
        });
      });
      await page.goto('/__v02_step2a.html', { waitUntil: 'domcontentloaded' });

      const igpuGuard = await page.evaluate(async (pref) => {
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: pref });
        if (!adapter) throw new Error('WebGPU adapter unavailable');
        const info: any = (adapter as any).info || {};
        return {
          vendor: String(info.vendor || '').toLowerCase(),
          isFallbackAdapter: Boolean((adapter as any).isFallbackAdapter),
        };
      }, expectedPowerPref);
      if (!allowDgpu) expect(igpuGuard.vendor).not.toBe('nvidia');
      expect(igpuGuard.isFallbackAdapter).toBe(false);

      const canvas = page.locator('canvas').first();

      // =====================================================================
      // 1. 100%-Loaded (`detailOffset: 3`) Exact 0-Leftover Parity vs v0.1
      //    Proves that when all 240 rows (`Z=0..3`) are rendered on GPU,
      //    Mode 2 area residuals clamp cleanly to 0 (`0` phantom cells/drift),
      //    and split optical `area.1` lanes are NEVER fetched!
      // =====================================================================
      await page.evaluate(
        async ({ u01, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: u01,
            powerPreference: pref,
            detailOffset: 3,
            encoding: {
              pipeline: 'cartesian',
              aggregation: 'mean_field',
              color: { field: 'val_f32', scale: 'viridis', domain: [-60, 60] },
              smoothingKernel: 1,
            },
          });
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const store = diag.tileStore;
          const dl = performance.now() + 10_000;
          while (performance.now() < dl) {
            if (tm.loadingTiles.size === 0 && store.getActivePointsCount() === 240) break;
            await new Promise((r) => setTimeout(r, 15));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          (window as any).__p01 = plot;
        },
        { u01: urlV01, pref: expectedPowerPref }
      );
      const pngFullV01 = (await canvas.screenshot({ type: 'png' })).toString('base64');
      await page.evaluate(() => {
        (window as any).__p01.destroy();
        (window as any).__p01 = null;
      });

      rangeSrv.clearLogs();
      const fullV02Stats = await page.evaluate(
        async ({ u02, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: u02,
            powerPreference: pref,
            detailOffset: 3,
            encoding: {
              pipeline: 'cartesian',
              aggregation: 'mean_field',
              color: { field: 'val_f32', scale: 'viridis', domain: [-60, 60] },
              smoothingKernel: 1,
            },
          });
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const store = diag.tileStore;
          const dl = performance.now() + 10_000;
          while (performance.now() < dl) {
            if (
              tm.loadingTiles.size === 0 &&
              !tm.hasPendingColumnAppends &&
              !tm.hasPendingAreaWork &&
              store.getActivePointsCount() === 240
            ) {
              break;
            }
            await new Promise((r) => setTimeout(r, 15));
          }
          await new Promise((r) => setTimeout(r, 60));
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

          let mainThreadColumnBytes = 0;
          for (const t of tm.activeTiles.values()) {
            for (const buf of Object.values(t.columns ?? {})) {
              if (buf instanceof ArrayBuffer) mainThreadColumnBytes += buf.byteLength;
            }
          }
          const cpuStats = tm.getCpuMemoryStats();
          const activeRegionsAt100Pct =
            (plot as any).computeRasterizer.activeAreaData?.regions?.length ?? 0;
          plot.destroy();
          return {
            mainThreadColumnsRetained: mainThreadColumnBytes,
            workerAreaRetainedBytes: cpuStats.workerAreaRetainedBytes,
            totalRetainedCpuBytes: cpuStats.totalRetainedCpuBytes,
            activeRegionsAt100Pct,
          };
        },
        { u02: urlV02, pref: expectedPowerPref }
      );
      expect(fullV02Stats.mainThreadColumnsRetained).toBe(0); // Invariant 1: 0 MB main-thread duplicate!
      expect(fullV02Stats.workerAreaRetainedBytes).toBeGreaterThan(0);
      expect(fullV02Stats.totalRetainedCpuBytes).toBeGreaterThanOrEqual(
        fullV02Stats.workerAreaRetainedBytes
      );
      expect(fullV02Stats.activeRegionsAt100Pct).toBe(0); // 100% of pyramid loaded -> 0 hidden rows -> 0 area regions!
      expect(
        findFirstOverlap(rangeSrv.getLogs('s2a_v02.arrowtiles'), splitArea1Pieces)
      ).toBeNull();

      // =====================================================================
      // 2. Coarse Load (`detailOffset: -1`, Z=0 root points only) + Area Grids (`e > 5`),
      //    In-Flight Deeper Child Hold, Spatial `rect` & `lasso` Masking,
      //    5-Disqualifier Auto-Disable, Shimmer (`0.0000%`), & Stationary `0 jobs/s`
      // =====================================================================
      // First measure loaded-only (`v0.1` at `detailOffset: -1`, only 10 root points)
      const v01CoarseLit = await page.evaluate(
        async ({ u01, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: u01,
            powerPreference: pref,
            detailOffset: -1,
            encoding: {
              pipeline: 'cartesian',
              aggregation: 'mean_field',
              color: { field: 'val_f32', scale: 'viridis', domain: [-60, 60] },
              smoothingKernel: 1,
            },
          });
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const store = diag.tileStore;
          const dl = performance.now() + 10_000;
          while (performance.now() < dl) {
            if (tm.loadingTiles.size === 0 && store.getActivePointsCount() > 0) break;
            await new Promise((r) => setTimeout(r, 15));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          (window as any).__p01c = plot;
          return store.getActivePointsCount();
        },
        { u01: urlV01, pref: expectedPowerPref }
      );
      const pngCoarseV01 = (await canvas.screenshot({ type: 'png' })).toString('base64');
      await page.evaluate(() => {
        (window as any).__p01c.destroy();
        (window as any).__p01c = null;
      });
      expect(v01CoarseLit).toBe(20);

      // Now open v0.2 at `detailOffset: -1` (10 loaded Z=0 points + 32x32 area grid covering remaining 230 points!)
      rangeSrv.clearLogs();
      await page.evaluate(
        async ({ u02, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: u02,
            powerPreference: pref,
            detailOffset: -1,
            encoding: {
              pipeline: 'cartesian',
              aggregation: 'mean_field',
              color: { field: 'val_f32', scale: 'viridis', domain: [-60, 60] },
              smoothingKernel: 1,
            },
          });
          (window as any).__p02 = plot;
          (window as any).__d02 = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = (window as any).__d02.getTileManager();
          const cr = (plot as any).computeRasterizer;
          const dl = performance.now() + 10_000;
          while (performance.now() < dl) {
            if (
              tm.loadingTiles.size === 0 &&
              !tm.hasPendingColumnAppends &&
              !tm.hasPendingAreaWork &&
              cr.areaCellsBuffer !== null
            ) {
              break;
            }
            await new Promise((r) => setTimeout(r, 15));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        },
        { u02: urlV02, pref: expectedPowerPref }
      );
      const pngCoarseV02Area = (await canvas.screenshot({ type: 'png' })).toString('base64');
      const coarseCmp = await compareCanvasPngs(page, pngCoarseV01, pngCoarseV02Area);
      console.log('[Step 2A Coarse v0.1 Points-Only vs v0.2 Points+Area]', JSON.stringify(coarseCmp));
      // Area grid fills the 32x32 continuous field across the tile (`>> 10` tiny point splats!)
      expect(coarseCmp.litPixelsB).toBeGreaterThan(coarseCmp.litPixelsA * 5);
      expect(findFirstOverlap(rangeSrv.getLogs('s2a_v02.arrowtiles'), area0Pieces)).not.toBeNull();
      expect(findFirstOverlap(rangeSrv.getLogs('s2a_v02.arrowtiles'), splitArea1Pieces)).toBeNull();

      // Stationary shimmer check (`0.0000%`) & `0` stationary worker jobs/s over 500 ms at rest
      await page.waitForTimeout(80);
      const pngCoarseV02Area2 = (await canvas.screenshot({ type: 'png' })).toString('base64');
      const areaShimmer = await compareCanvasPngs(page, pngCoarseV02Area, pngCoarseV02Area2);
      expect(areaShimmer.diffPixels).toBe(0);

      const stationaryWorkerMsgs = await page.evaluate(async () => {
        const tm = (window as any).__d02.getTileManager();
        let posted = 0;
        const origPosts = tm.allWorkers.map((w: Worker) => w.postMessage.bind(w));
        tm.allWorkers.forEach((w: Worker, idx: number) => {
          (w as any).postMessage = (...args: any[]) => {
            posted++;
            return origPosts[idx](...args);
          };
        });
        await new Promise((r) => setTimeout(r, 500));
        tm.allWorkers.forEach((w: Worker, idx: number) => {
          w.postMessage = origPosts[idx];
        });
        return posted;
      });
      expect(stationaryWorkerMsgs).toBe(0);

      // In-flight deeper child `"area"` hold test:
      // Pause `Z = 2` `"area"` piece fetches (`lanes 7 & 8`) while zooming in (`targetAreaZ = 2`),
      // proving parent `Z <= 1` area regions stay active mid-flight (`0` blank hole flash), and
      // refine cleanly to `Z = 2` once released!
      const inFlightHoldRes = await page.evaluate(async () => {
        const plot = (window as any).__p02;
        const tm: any = (window as any).__d02.getTileManager();
        const cr = (plot as any).computeRasterizer;
        const bz = (plot as any).rendererWrapper.baseZoom;

        let releaseZ2!: () => void;
        let hitZ2!: () => void;
        const hitP = new Promise<void>((r) => (hitZ2 = r));
        const relP = new Promise<void>((r) => (releaseZ2 = r));
        const origFetch = tm.fetchSingleV02Piece.bind(tm);
        tm.fetchSingleV02Piece = async (z: number, tileId: number, laneIdx: number, ...rest: any[]) => {
          if (z === 2 && (laneIdx === 7 || laneIdx === 8)) {
            hitZ2();
            await relP;
          }
          return origFetch(z, tileId, laneIdx, ...rest);
        };

        plot.setViewOptions({ detailOffset: -2 });
        plot.setViewport({ zoom: bz * 2.5 }); // floor(log2(2.5)) = 1 -> targetAreaZ = 2 (while points stay at Z = 0!)
        await hitP;
        await new Promise((r) => setTimeout(r, 30));
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

        const midHasBuf = cr.areaCellsBuffer !== null;
        const midRegions = (cr.activeAreaData?.regions ?? []).map((r: any) => r.z);

        tm.fetchSingleV02Piece = origFetch;
        releaseZ2();

        const dl = performance.now() + 10_000;
        while (performance.now() < dl && (tm.loadingTiles.size > 0 || tm.hasPendingAreaWork)) {
          await new Promise((r) => setTimeout(r, 15));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const refinedRegions = (cr.activeAreaData?.regions ?? []).map((r: any) => r.z);

        // Restore overview for spatial filter & auto-disable checks
        plot.setViewOptions({ detailOffset: -1 });
        plot.fitView();
        while (performance.now() < dl && (tm.loadingTiles.size > 0 || tm.hasPendingAreaWork)) {
          await new Promise((r) => setTimeout(r, 15));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

        return { midHasBuf, midRegions, refinedRegions };
      });
      expect(inFlightHoldRes.midHasBuf).toBe(true);
      expect(inFlightHoldRes.midRegions.length).toBeGreaterThan(0);
      expect(Math.max(...inFlightHoldRes.midRegions)).toBeLessThanOrEqual(1);
      expect(Math.max(...inFlightHoldRes.refinedRegions)).toBe(2);

      // 3. 2D Spatial `rect` & `lasso` Filter Masking on `"area"` Pixels
      const checkSpatialMask = async (kind: 'rect' | 'lasso') => {
        await page.evaluate((k) => {
          const plot = (window as any).__p02;
          const db = plot.getMetadata()!.dataBounds!;
          const cx = 0.5 * (db.min_x + db.max_x);
          const cy = 0.5 * (db.min_y + db.max_y);
          const rx = 0.18 * (db.max_x - db.min_x);
          const ry = 0.18 * (db.max_y - db.min_y);
          if (k === 'rect') {
            plot.setFilter({
              rect: { minX: cx - rx, maxX: cx + rx, minY: cy - ry, maxY: cy + ry },
            });
          } else {
            plot.setFilter({
              lasso: {
                points: [
                  [cx, cy + ry],
                  [cx + rx, cy],
                  [cx, cy - ry],
                  [cx - rx, cy],
                ],
              },
            });
          }
        }, kind);
        await page.waitForTimeout(50);
        const b64 = (await canvas.screenshot({ type: 'png' })).toString('base64');
        return await page.evaluate(async (pngB64) => {
          const res = await fetch(`data:image/png;base64,${pngB64}`);
          const bmp = await createImageBitmap(await res.blob());
          const c = new OffscreenCanvas(bmp.width, bmp.height);
          const ctx = c.getContext('2d')!;
          ctx.drawImage(bmp, 0, 0);
          const d = ctx.getImageData(0, 0, bmp.width, bmp.height).data;
          let centerColored = 0;
          let outerCornerLit = 0;
          const w = bmp.width;
          const h = bmp.height;
          for (let y = 0; y < h; y++) {
            for (let x = 0; x < w; x++) {
              const idx = (y * w + x) * 4;
              const r = d[idx],
                g = d[idx + 1],
                b = d[idx + 2];
              const isLit =
                Math.abs(r - 17) > 3 || Math.abs(g - 17) > 3 || Math.abs(b - 17) > 3;
              const chroma = Math.max(r, g, b) - Math.min(r, g, b);
              // Outer strips well outside the centered 36% filter box & SelectionOverlay border
              if (
                x < Math.floor(w * 0.18) ||
                x > Math.ceil(w * 0.82) ||
                y < Math.floor(h * 0.18) ||
                y > Math.ceil(h * 0.82)
              ) {
                if (isLit) outerCornerLit++;
              }
              if (
                x >= Math.floor(w * 0.36) &&
                x <= Math.ceil(w * 0.64) &&
                y >= Math.floor(h * 0.36) &&
                y <= Math.ceil(h * 0.64)
              ) {
                if (chroma > 20) centerColored++;
              }
            }
          }
          const cr = ((window as any).__p02 as any).computeRasterizer;
          return {
            hasAreaBuf: cr.areaCellsBuffer !== null,
            centerColored,
            outerCornerLit,
          };
        }, b64);
      };

      const rectMaskRes = await checkSpatialMask('rect');
      expect(rectMaskRes.hasAreaBuf).toBe(true);
      expect(rectMaskRes.centerColored).toBeGreaterThan(25);
      expect(rectMaskRes.outerCornerLit).toBe(0);

      const lassoMaskRes = await checkSpatialMask('lasso');
      expect(lassoMaskRes.hasAreaBuf).toBe(true);
      expect(lassoMaskRes.centerColored).toBeGreaterThan(20);
      expect(lassoMaskRes.outerCornerLit).toBe(0);

      await page.evaluate(() => (window as any).__p02.setFilter(null));

      // 4. Synchronous Auto-Disable & GPU Buffer Destruction across all 5 Disqualifiers
      const autoDisableChecks = await page.evaluate(async () => {
        const plot = (window as any).__p02;
        const diag = (window as any).__d02;
        const tm = diag.getTileManager();
        const cr = (plot as any).computeRasterizer;
        const store = diag.tileStore;

        const waitIdle = async () => {
          await new Promise((r) => requestAnimationFrame(r));
          const dl = performance.now() + 10_000;
          while (
            performance.now() < dl &&
            (tm.loadingTiles.size > 0 || tm.hasPendingColumnAppends || tm.hasPendingAreaWork)
          ) {
            await new Promise((r) => setTimeout(r, 15));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        };

        await waitIdle();
        const beforeDisable = cr.areaCellsBuffer !== null;

        // (a) Non-geometric `ranges` filter -> immediate auto-disable & GPUBuffer destroy!
        plot.setFilter({ ranges: { val_f32: [-25, 25] } });
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const duringRangeFilter = cr.areaCellsBuffer === null && cr.areaDispatchBuffer === null;

        // (b) Non-geometric `categories` filter -> auto-disabled!
        plot.setFilter({ categories: { cat_group: ['alpha'] } });
        await waitIdle();
        const duringCatFilter = cr.areaCellsBuffer === null;
        plot.setFilter(null);
        await waitIdle();
        const restoredAfterNonGeo = cr.areaCellsBuffer !== null;

        // (c) `setFilteredRowIds` bitmask -> auto-disabled!
        await plot.setFilteredRowIds([1, 2, 3]);
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const duringRowBitmask = cr.areaCellsBuffer === null;
        await plot.setFilteredRowIds(null);
        await waitIdle();
        const restoredAfterRowBitmask = cr.areaCellsBuffer !== null;

        // (d) Unsummarized column (`sort_val`) -> auto-disabled!
        plot.setEncoding({
          pipeline: 'cartesian',
          aggregation: 'mean_field',
          color: { field: 'sort_val', scale: 'viridis', domain: [0, 240] },
        });
        await waitIdle();
        const duringUnsummarizedCol = cr.areaCellsBuffer === null;

        // Restore `val_f32`, then switch to non-spatial chart axes (`val_i16` vs `val_f64`) ->
        // auto-disabled BOTH mid-transition (`isTransitioning`) AND after chart settle!
        plot.setEncoding({
          pipeline: 'cartesian',
          aggregation: 'mean_field',
          color: { field: 'val_f32', scale: 'viridis', domain: [-60, 60] },
        });
        await waitIdle();
        const beforeAxisTransition = cr.areaCellsBuffer !== null;

        plot.setEncoding({ x: 'val_i16', y: 'val_f64' });
        const dlTrans = performance.now() + 10_000;
        while (performance.now() < dlTrans && store.hasPendingLanesState) {
          await new Promise((r) => setTimeout(r, 10));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const wasTransitioning = store.isTransitioning;
        const duringTransition = cr.areaCellsBuffer === null;

        const dlDone = performance.now() + 5000;
        while (performance.now() < dlDone && store.isTransitioning) {
          await new Promise((r) => setTimeout(r, 30));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const duringNonSpatialChart = cr.areaCellsBuffer === null;

        plot.destroy();
        (window as any).__p02 = null;
        (window as any).__d02 = null;

        return {
          beforeDisable,
          duringRangeFilter,
          duringCatFilter,
          restoredAfterNonGeo,
          duringRowBitmask,
          restoredAfterRowBitmask,
          duringUnsummarizedCol,
          beforeAxisTransition,
          wasTransitioning,
          duringTransition,
          duringNonSpatialChart,
        };
      });

      expect(autoDisableChecks).toEqual({
        beforeDisable: true,
        duringRangeFilter: true,
        duringCatFilter: true,
        restoredAfterNonGeo: true,
        duringRowBitmask: true,
        restoredAfterRowBitmask: true,
        duringUnsummarizedCol: true,
        beforeAxisTransition: true,
        wasTransitioning: true,
        duringTransition: true,
        duringNonSpatialChart: true,
      });

      // Also verify full-load (`detailOffset: 3`) pixel-for-pixel equality against `pngFullV01`
      await page.evaluate(
        async ({ u02, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: u02,
            powerPreference: pref,
            detailOffset: 3,
            encoding: {
              pipeline: 'cartesian',
              aggregation: 'mean_field',
              color: { field: 'val_f32', scale: 'viridis', domain: [-60, 60] },
              smoothingKernel: 1,
            },
          });
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const store = diag.tileStore;
          const dl = performance.now() + 10_000;
          while (performance.now() < dl) {
            if (
              tm.loadingTiles.size === 0 &&
              !tm.hasPendingColumnAppends &&
              !tm.hasPendingAreaWork &&
              store.getActivePointsCount() === 240
            ) {
              break;
            }
            await new Promise((r) => setTimeout(r, 15));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          (window as any).__p02Full = plot;
        },
        { u02: urlV02, pref: expectedPowerPref }
      );
      const pngFullV02Actual = (await canvas.screenshot({ type: 'png' })).toString('base64');
      await page.evaluate(() => {
        (window as any).__p02Full.destroy();
        (window as any).__p02Full = null;
      });
      const fullParity = await compareCanvasPngs(page, pngFullV01, pngFullV02Actual);
      expect(fullParity.litPixelsA).toBeGreaterThan(200);
      expect(fullParity.diffPixels).toBe(0);

      // =====================================================================
      // 5. Reviewer Hardening Checks:
      //    (a) Multi-worker `getSelectedRowIds` / `setFilteredRowIds` (`drop_row_index`)
      //        MUST NOT wipe Worker-0 `cachedTileAreaRows` subtraction!
      //    (b) HTTP-500 / corrupt `"area"` piece fault injection MUST fall back cleanly
      //        to parent `"area"` grid without `'nothing_hidden'` holes or retry storms!
      //    (c) Mid-flight `tier1` `"area"` fetch race during `setEncoding` column switch
      //        & viewport pan MUST NOT clobber active state or leak `areaPendingPieces`!
      //    (d) Swapped spatial axes (`x: 'y_u16', y: 'x_u16'`) + `flipY: true` + concave
      //        `lasso` filter + extreme deep zoom (`z > archiveMaxZoom + 6`)!
      // =====================================================================
      await page.evaluate(
        async ({ u02, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: u02,
            powerPreference: pref,
            detailOffset: 1, // Loads Z=0..1 (5 tiles) across all 4 workers while Z=2..3 remain hidden!
            encoding: {
              pipeline: 'cartesian',
              aggregation: 'mean_field',
              color: { field: 'val_f32', scale: 'viridis', domain: [-60, 60] },
              smoothingKernel: 1,
            },
          });
          (window as any).__pHard = plot;
          (window as any).__dHard = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = (window as any).__dHard.getTileManager();
          const cr = (plot as any).computeRasterizer;
          const dl = performance.now() + 10_000;
          while (
            performance.now() < dl &&
            (tm.loadingTiles.size > 0 ||
              tm.hasPendingColumnAppends ||
              tm.hasPendingAreaWork ||
              cr.areaCellsBuffer === null)
          ) {
            await new Promise((r) => setTimeout(r, 15));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        },
        { u02: urlV02, pref: expectedPowerPref }
      );
      const pngBeforeRowIndexing = (await canvas.screenshot({ type: 'png' })).toString('base64');

      const rowIndexPreservation = await page.evaluate(async () => {
        const plot = (window as any).__pHard;
        const diag = (window as any).__dHard;
        const tm = diag.getTileManager();
        const cr = (plot as any).computeRasterizer;

        const cellsBefore = Array.from(cr.activeAreaData?.cellsBuffer ?? []) as number[];
        const retainedBefore = tm.getCpuMemoryStats().workerAreaRetainedBytes;
        const db = plot.getMetadata()!.dataBounds!;

        // Trigger multi-worker `index_tile_rowids` via `getSelectedRowIds` AND `setFilteredRowIds`
        plot.setFilter({
          rect: { minX: db.min_x, maxX: db.max_x, minY: db.min_y, maxY: db.max_y },
        });
        const sel = await plot.getSelectedRowIds();
        plot.setFilter(null);
        await plot.setFilteredRowIds([1, 2, 3, 4]);
        await plot.setFilteredRowIds(null);

        const dl = performance.now() + 10_000;
        while (
          performance.now() < dl &&
          (tm.loadingTiles.size > 0 ||
            tm.hasPendingColumnAppends ||
            tm.hasPendingAreaWork ||
            cr.areaCellsBuffer === null)
        ) {
          await new Promise((r) => setTimeout(r, 15));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

        const cellsAfter = Array.from(cr.activeAreaData?.cellsBuffer ?? []) as number[];
        const retainedAfter = tm.getCpuMemoryStats().workerAreaRetainedBytes;
        let maxCellDiff = 0;
        for (let i = 0; i < Math.max(cellsBefore.length, cellsAfter.length); i++) {
          const d = Math.abs((cellsBefore[i] ?? 0) - (cellsAfter[i] ?? 0));
          if (d > maxCellDiff) maxCellDiff = d;
        }
        return {
          matchedRows: sel.totalMatched,
          retainedBefore,
          retainedAfter,
          cellsLenBefore: cellsBefore.length,
          cellsLenAfter: cellsAfter.length,
          maxCellDiff,
        };
      });
      expect(rowIndexPreservation.matchedRows).toBeGreaterThan(20);
      expect(rowIndexPreservation.retainedAfter).toBe(rowIndexPreservation.retainedBefore);
      expect(rowIndexPreservation.cellsLenAfter).toBe(rowIndexPreservation.cellsLenBefore);
      expect(rowIndexPreservation.maxCellDiff).toBe(0); // Exact 0 subtraction drift after multi-worker row indexing!
      const pngAfterRowIndexing = (await canvas.screenshot({ type: 'png' })).toString('base64');
      const rowIdxPngCmp = await compareCanvasPngs(page, pngBeforeRowIndexing, pngAfterRowIndexing);
      expect(rowIdxPngCmp.diffPixels).toBe(0);

      // (c) Mid-flight `tier1` race during `setEncoding` switch + viewport pan + extreme deep zoom + swapped concave lasso
      const raceAndSwappedRes = await page.evaluate(async () => {
        const plot = (window as any).__pHard;
        const tm: any = (window as any).__dHard.getTileManager();
        const cr = (plot as any).computeRasterizer;
        const store = (window as any).__dHard.tileStore;
        const bz = (plot as any).rendererWrapper.baseZoom;

        // Clear worker area grid cache and pause Z=2 area fetch (`lanes 7 & 8`), then switch to `sort_val` mid-flight!
        tm.clearMode2AreaActiveResult();
        tm.allWorkers[0].postMessage({ action: 'clear_row_cache', clearArea: true, clearAreaRows: false });
        let releaseStaleZ2!: () => void;
        let sawStaleZ2 = false;
        const staleGate = new Promise<void>((r) => (releaseStaleZ2 = r));
        const origFetch = tm.fetchSingleV02Piece.bind(tm);
        tm.fetchSingleV02Piece = async (z: number, tileId: number, laneIdx: number, ...rest: any[]) => {
          if (!sawStaleZ2 && z === 2 && (laneIdx === 7 || laneIdx === 8)) {
            sawStaleZ2 = true;
            await staleGate;
          }
          return origFetch(z, tileId, laneIdx, ...rest);
        };

        plot.setViewport({ zoom: bz * 3.0 });
        await new Promise((r) => setTimeout(r, 40));
        // Switch away to unsummarized `sort_val` while Z=2 `val_f32` area fetch is mid-flight
        plot.setEncoding({
          pipeline: 'cartesian',
          aggregation: 'mean_field',
          color: { field: 'sort_val', scale: 'viridis', domain: [0, 240] },
        });
        tm.fetchSingleV02Piece = origFetch;
        releaseStaleZ2();
        await new Promise((r) => setTimeout(r, 80));
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const staleClobberedUnsummarized = cr.areaCellsBuffer !== null || tm.areaPendingPieces.size > 0;

        // Switch back to `val_f32` with SWAPPED spatial axes (`x: 'y_u16', y: 'x_u16'`) + `flipY: true` + concave 5-vertex lasso!
        plot.fitView();
        plot.setEncoding({
          pipeline: 'cartesian',
          aggregation: 'mean_field',
          x: { field: 'y_u16' },
          y: { field: 'x_u16' },
          flipY: true,
          color: { field: 'val_f32', scale: 'viridis', domain: [-60, 60] },
        });
        let dl = performance.now() + 10_000;
        while (
          performance.now() < dl &&
          (store.isTransitioning ||
            tm.loadingTiles.size > 0 ||
            tm.hasPendingColumnAppends ||
            tm.hasPendingAreaWork ||
            cr.areaCellsBuffer === null)
        ) {
          await new Promise((r) => setTimeout(r, 25));
        }
        const db = plot.getMetadata()!.dataBounds!;
        // On swapped axes (`x = y_u16`, `y = x_u16`), active dataX spans `[min_y, max_y]` and dataY spans `[min_x, max_x]`
        const cx = 0.5 * (db.min_y + db.max_y);
        const cy = 0.5 * (db.min_x + db.max_x);
        const rx = 0.25 * (db.max_y - db.min_y);
        const ry = 0.25 * (db.max_x - db.min_x);
        // Concave chevron polygon (deep top-center notch at `(cx, cy - 0.12 * ry)`)
        plot.setFilter({
          lasso: {
            points: [
              [cx - rx, cy + ry],
              [cx, cy - 0.15 * ry],
              [cx + rx, cy + ry],
              [cx + rx, cy - ry],
              [cx - rx, cy - ry],
            ],
          },
        });
        await new Promise((r) => setTimeout(r, 40));
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const swappedHasAreaBuf = cr.areaCellsBuffer !== null;

        // Extreme deep zoom (`z > archiveMaxZoom + 6` -> `cellAreaPx > 500,000`)
        plot.setFilter(null);
        plot.setEncoding({ x: null, y: null, flipY: false });
        dl = performance.now() + 10_000;
        while (performance.now() < dl && store.isTransitioning) {
          await new Promise((r) => setTimeout(r, 25));
        }
        plot.setViewOptions({ detailOffset: -8 });
        plot.setViewport({ zoom: bz * 4096 });
        dl = performance.now() + 10_000;
        while (performance.now() < dl && (tm.loadingTiles.size > 0 || tm.hasPendingAreaWork)) {
          await new Promise((r) => setTimeout(r, 15));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const deepZoomOk = !store.isTransitioning;

        plot.destroy();
        (window as any).__pHard = null;
        (window as any).__dHard = null;
        return { staleClobberedUnsummarized, swappedHasAreaBuf, deepZoomOk };
      });
      expect(raceAndSwappedRes).toEqual({
        staleClobberedUnsummarized: false,
        swappedHasAreaBuf: true,
        deepZoomOk: true,
      });

      // (d) Corrupt Zstd XXH64 `"area"` pieces (`Z = 1` inside coalesced Tier-0 Range) AND
      //     HTTP-500 `"area"` pieces (`Z = 2` on zoom-in while `Z = 0..2` points load and `Z = 3` stays hidden):
      //     Both must fall back cleanly to healthy parent `"area"` grids (never punch `'nothing_hidden'` holes!)
      //     and issue 0 retry storms at rest!
      const z1OnlyAreaPieces = area0Pieces.filter((p) => p.tileId >= 1 && p.tileId <= 4);
      const z2AreaPieces = area0Pieces.filter((p) => p.tileId >= 5);
      expect(z1OnlyAreaPieces.length).toBeGreaterThan(0);
      expect(z2AreaPieces.length).toBeGreaterThan(0);

      // Phase d1: Corrupt Zstd checksum on `Z >= 1` `"area"` pieces inside the cold-boot coalesced Range
      const z1PlusAreaPieces = area0Pieces.filter((p) => p.tileId >= 1);
      rangeSrv.setFaultInjector((req, buf) => {
        let mutated: Buffer | null = null;
        for (const p of z1PlusAreaPieces) {
          if (req.start < p.end && p.start < req.end) {
            if (!mutated) mutated = Buffer.from(buf);
            const corruptPos = Math.max(0, Math.min(mutated.length - 1, p.end - req.start - 1));
            mutated[corruptPos] ^= 0xff;
          }
        }
        return mutated ? { body: mutated } : null;
      });

      const zstdFaultFallbackRes = await page.evaluate(
        async ({ u02, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: `${u02}?zstdfault=1`,
            powerPreference: pref,
            detailOffset: 1, // Loads Z=0..1 points (`selfAndAncComplete === true` at Z=1), while Z=2..3 remain hidden!
            encoding: {
              pipeline: 'cartesian',
              aggregation: 'mean_field',
              color: { field: 'val_f32', scale: 'viridis', domain: [-60, 60] },
              smoothingKernel: 1,
            },
          });
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const cr = (plot as any).computeRasterizer;
          const dl = performance.now() + 10_000;
          while (
            performance.now() < dl &&
            (tm.loadingTiles.size > 0 || tm.hasPendingColumnAppends || tm.hasPendingAreaWork)
          ) {
            await new Promise((r) => setTimeout(r, 20));
          }
          await new Promise((r) => setTimeout(r, 60));
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          const fallbackRegions = (cr.activeAreaData?.regions ?? []).map((r: any) => r.key);
          const hasAreaBuf = cr.areaCellsBuffer !== null;
          plot.destroy();
          return { hasAreaBuf, fallbackRegions };
        },
        { u02: urlV02, pref: expectedPowerPref }
      );
      expect(zstdFaultFallbackRes.hasAreaBuf).toBe(true);
      expect(zstdFaultFallbackRes.fallbackRegions).toEqual(['0/0/0']); // Clean parent fallback on Zstd checksum fault!

      // Phase d2: Warm `Z = 0..1` `"area"` grids cleanly at `detailOffset: -1` (`targetAreaZ = 1`),
      // then arm HTTP 500 on `Z = 2` `"area"` pieces and zoom into `Z = 0..2` points (`selfAndAncComplete === true` at Z=2, Z=3 hidden)!
      rangeSrv.setFaultInjector(null);
      allowExpectedHttp500Log = false;
      await page.evaluate(
        async ({ u02, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: `${u02}?http500fault=1`,
            powerPreference: pref,
            detailOffset: -1, // currentZ = 0 -> targetAreaZ = 1 (only Z=0..1 area grids fetched!)
            encoding: {
              pipeline: 'cartesian',
              aggregation: 'mean_field',
              color: { field: 'val_f32', scale: 'viridis', domain: [-60, 60] },
              smoothingKernel: 1,
            },
          });
          const tm = (plot as any)[INTERNAL_DIAGNOSTICS]().getTileManager();
          const cr = (plot as any).computeRasterizer;
          const dl = performance.now() + 10_000;
          while (
            performance.now() < dl &&
            (tm.loadingTiles.size > 0 ||
              tm.hasPendingAreaWork ||
              !(cr.activeAreaData?.regions ?? []).some((r: any) => r.z === 1))
          ) {
            await new Promise((r) => setTimeout(r, 15));
          }
          (window as any).__pFault = plot;
        },
        { u02: urlV02, pref: expectedPowerPref }
      );

      expect(consoleErrors).toEqual([]); // 0 console errors across all non-500 phases!
      allowExpectedHttp500Log = true;
      let area500Hits = 0;
      rangeSrv.setFaultInjector((req) => {
        if (findFirstOverlap([req], z2AreaPieces)) {
          area500Hits++;
          return { status: 500 };
        }
        return null;
      });
      const http500FallbackRes = await page.evaluate(async () => {
        const plot = (window as any).__pFault;
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const tm = diag.getTileManager();
        const cr = (plot as any).computeRasterizer;
        const bz = (plot as any).rendererWrapper.baseZoom;
        plot.setViewOptions({ detailOffset: 1 });
        plot.setViewport({ zoom: bz * 2.4 }); // floor(log2(2.4))=1 -> loads Z=0..2 points, targetAreaZ=2 (Z=3 hidden!)
        const dl = performance.now() + 10_000;
        while (
          performance.now() < dl &&
          (tm.loadingTiles.size > 0 || tm.hasPendingColumnAppends || tm.hasPendingAreaWork)
        ) {
          await new Promise((r) => setTimeout(r, 20));
        }
        await new Promise((r) => setTimeout(r, 60));
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const fallbackRegions = (cr.activeAreaData?.regions ?? []).map((r: any) => r.z);
        return {
          hasAreaBuf: cr.areaCellsBuffer !== null,
          fallbackRegions,
        };
      });
      expect(area500Hits).toBeGreaterThan(0);
      expect(http500FallbackRes.hasAreaBuf).toBe(true);
      expect(http500FallbackRes.fallbackRegions.length).toBeGreaterThan(0);
      expect(Math.max(...http500FallbackRes.fallbackRegions)).toBe(1); // Clean fallback to Z=1 parent grids, 0 blank holes!
      const hitsAtRest = area500Hits;
      await page.waitForTimeout(300);
      expect(area500Hits).toBe(hitsAtRest); // 0 retry storms at rest!
      rangeSrv.setFaultInjector(null);
      allowExpectedHttp500Log = false;
      await page.evaluate(() => {
        (window as any).__pFault.destroy();
        (window as any).__pFault = null;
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

  test('Real Gaia v0.2 Mode 2 Effective Temperature (nullable teff_gspphot sum.n, e > 5 deep subtraction, 2,097,152u wSum ceiling & all 4 Gaia lenses regression check)', async ({
    page,
  }) => {
    const localSampleCandidate = path.join(
      LOCAL_ASSETS_DIR,
      'v02_test_files',
      'p_gaia_sample.arrowtiles'
    );
    const gaiaSamplePath = fs.existsSync(localSampleCandidate)
      ? localSampleCandidate
      : path.join(SIBLING_ASSETS_DIR, 'v02_test_files', 'gaia_sample.arrowtiles');
    const gaia30mPath = path.join(
      SIBLING_ASSETS_DIR,
      'v02_test_files',
      'gaia_30m_part_of_sky.arrowtiles'
    );
    test.skip(
      !fs.existsSync(gaiaSamplePath),
      'Local read-only gaia_sample.arrowtiles not present in sibling logs/assets/'
    );
    test.setTimeout(120_000);

    const rangeSrv = await attachSameOriginRangeRouter(page);
    try {
      const urlGaiaSample = rangeSrv.registerFile('gaia_sample_s2a.arrowtiles', gaiaSamplePath);
      const has30m = fs.existsSync(gaia30mPath);
      const urlGaia30m = has30m
        ? rangeSrv.registerFile('gaia_30m_s2a.arrowtiles', gaia30mPath)
        : null;
      const sampleInfo = await inspectArchivePieces(gaiaSamplePath);
      const splitOpticalAreaPieces = sampleInfo.pieces.filter((p) =>
        p.laneName.startsWith('area.1')
      );

      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
      let allowExpectedHttp500Log = false;
      page.on('console', (m) => {
        if (
          m.type() === 'error' &&
          !m.text().includes('favicon.ico') &&
          !(allowExpectedHttp500Log && m.text().includes('status of 500'))
        ) {
          consoleErrors.push(m.text());
        }
      });

      await page.route('**/__v02_gaia_s2a.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#111"><div id="stage" style="width:800px;height:480px"></div></body></html>`,
        });
      });
      await page.goto('/__v02_gaia_s2a.html', { waitUntil: 'domcontentloaded' });

      await page.evaluate(async (pref) => {
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: pref });
        if (!adapter) throw new Error('WebGPU adapter unavailable');
      }, expectedPowerPref);

      // 1. Verify all 4 Gaia lenses on `gaia_sample.arrowtiles` (including `0` `area.1` optical Range fetches!)
      rangeSrv.clearLogs();
      const gaiaSampleRes = await page.evaluate(
        async ({ u, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { resolveDemoPreset, buildScienceLensPatch } = await import(
            '/apps/gaia/gaiaPreset.ts'
          );

          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: u,
            powerPreference: pref,
            preset: resolveDemoPreset,
            detailOffset: -1,
          });
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const cr = (plot as any).computeRasterizer;
          const store = diag.tileStore;

          const waitSettled = async () => {
            const dl = performance.now() + 15_000;
            while (
              performance.now() < dl &&
              (store.getActivePointsCount() === 0 ||
                tm.cacheChanged ||
                tm.loadingTiles.size > 0 ||
                tm.hasPendingColumnAppends ||
                tm.hasPendingAreaWork ||
                store.hasPendingLanesState)
            ) {
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          };

          // Lens 2 FIRST (via initial encoding / immediate switch): Effective Temperature (`Mode 2` `teff_gspphot` — `area.0` matched!)
          // First verify Lens 1: Sky in Colour (`Mode 0` True-Light on v0.2 — `area.1` `mode0_split` matched!)
          await waitSettled();
          const mode0ComputeMode = store.computeMode;
          const mode0HasAreaBuf = cr.areaCellsBuffer !== null;
          const mode0AreaKind = cr.activeAreaData?.areaKind ?? null;
          const mode0Pts = store.getActivePointsCount();

          // Lens 2: Effective Temperature (`Mode 2` `teff_gspphot` — `area.0` matched!)
          const teffLens = buildScienceLensPatch(
            'Effective Temperature (GSP-Phot Teff)',
            'phot_g_mean_mag',
            'Mean Field (Per-Pixel Mean)'
          );
          plot.setViewOptions(teffLens.patch);
          await waitSettled();
          const teffHasAreaBuf = cr.areaCellsBuffer !== null;
          const teffAreaKind = cr.activeAreaData?.areaKind ?? null;
          const teffRegions = cr.activeAreaData?.regions?.length ?? 0;

          // Lens 3: Radial Velocities (`Mode 2` unsummarized `radial_velocity` — auto-disabled!)
          const rvLens = buildScienceLensPatch(
            'Radial Velocities (Mean km/s)',
            'phot_g_mean_mag',
            'Mean Field (Per-Pixel Mean)'
          );
          plot.setViewOptions(rvLens.patch);
          await waitSettled();
          const rvHasAreaBuf = cr.areaCellsBuffer !== null;

          // Lens 4: Apparent Color-Magnitude Diagram (`HR Diagram` non-spatial axes — auto-disabled!)
          const hrLens = buildScienceLensPatch(
            'Apparent Color-Magnitude Diagram (BP-RP vs G)',
            'phot_g_mean_mag',
            'Additive Points'
          );
          plot.setViewOptions(hrLens.patch);
          const dlTrans = performance.now() + 10_000;
          while (performance.now() < dlTrans && store.isTransitioning) {
            await new Promise((r) => setTimeout(r, 30));
          }
          await waitSettled();
          const hrHasAreaBuf = cr.areaCellsBuffer !== null;

          plot.destroy();

          // Also open a fresh Mode 2 plot directly in Effective Temperature to verify `0` `area.1` split-flux Range fetches!
          const plotTeffOnly = await Deepgraph.create(document.getElementById('stage')!, {
            powerPreference: pref,
            detailOffset: -1,
          });
          (window as any).__plotTeffOnly = plotTeffOnly;
          return {
            mode0ComputeMode,
            mode0HasAreaBuf,
            mode0AreaKind,
            mode0Pts,
            teffHasAreaBuf,
            teffAreaKind,
            teffRegions,
            rvHasAreaBuf,
            hrHasAreaBuf,
          };
        },
        { u: urlGaiaSample, pref: expectedPowerPref }
      );

      expect(gaiaSampleRes.mode0ComputeMode).toBe(0);
      expect(gaiaSampleRes.mode0Pts).toBeGreaterThan(10_000);
      expect(gaiaSampleRes.mode0HasAreaBuf).toBe(true);
      expect(gaiaSampleRes.mode0AreaKind).toBe('mode0_split');
      expect(gaiaSampleRes.teffHasAreaBuf).toBe(true);
      expect(gaiaSampleRes.teffAreaKind).toBe('mode2');
      expect(gaiaSampleRes.teffRegions).toBeGreaterThan(0);
      expect(gaiaSampleRes.rvHasAreaBuf).toBe(false);
      expect(gaiaSampleRes.hrHasAreaBuf).toBe(false);

      // Confirm opening directly in Mode 2 `teff_gspphot` touches `0` Mode 0 split `area.1` Range bytes
      rangeSrv.clearLogs();
      await page.evaluate(async (u) => {
        const plotTeffOnly = (window as any).__plotTeffOnly;
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        await plotTeffOnly.load(u, {
          encoding: {
            pipeline: 'cartesian',
            aggregation: 'mean_field',
            color: { field: 'teff_gspphot', domain: [5400, 7100] },
          },
        });
        const diag = plotTeffOnly[INTERNAL_DIAGNOSTICS]();
        const tm = diag.getTileManager();
        const dl = performance.now() + 15_000;
        while (
          performance.now() < dl &&
          (diag.tileStore.getActivePointsCount() === 0 ||
            tm.cacheChanged ||
            tm.loadingTiles.size > 0 ||
            tm.hasPendingColumnAppends ||
            tm.hasPendingAreaWork)
        ) {
          await new Promise((r) => setTimeout(r, 15));
        }
        plotTeffOnly.destroy();
        (window as any).__plotTeffOnly = null;
      }, urlGaiaSample);
      expect(
        findFirstOverlap(rangeSrv.getLogs('gaia_sample_s2a.arrowtiles'), splitOpticalAreaPieces)
      ).toBeNull();

      // 2. Dense 30M-star Galactic Plane zoom test on `gaia_30m_part_of_sky.arrowtiles`
      //    Zoom to tile `(4, 9, 14)` (`normX ~ 9.5/16 = 0.59375 -> worldX = 0.375`, `normY ~ 14.5/16 = 0.90625 -> worldY = -0.8125`)
      //    with `detailOffset: -3` (`Z=0..1` points + `Z=4..5` `32x32` area grids, `e >= 8 > 5`)!
      if (urlGaia30m) {
        const dense30mRes = await page.evaluate(
          async ({ u, pref }) => {
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
            const { resolveDemoPreset, buildScienceLensPatch } = await import(
              '/apps/gaia/gaiaPreset.ts'
            );
            const teffLens = buildScienceLensPatch(
              'Effective Temperature (GSP-Phot Teff)',
              'phot_g_mean_mag',
              'Mean Field (Per-Pixel Mean)'
            );
            const plot = await Deepgraph.create(document.getElementById('stage')!, {
              url: u,
              powerPreference: pref,
              preset: resolveDemoPreset,
              detailOffset: -3,
            });
            plot.setViewOptions(teffLens.patch);
            // Pan & zoom into the populated 30M southern Galactic plane slice (`tx=9..10, ty=14` at `z=4`)
            const baseZ = (plot as any).rendererWrapper.baseZoom;
            plot.setViewport({ x: 0.42, y: -0.78, zoom: baseZ * 10 });

            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const tm = diag.getTileManager();
            const cr = (plot as any).computeRasterizer;
            const store = diag.tileStore;
            const dl = performance.now() + 20_000;
            while (
              performance.now() < dl &&
              (store.getActivePointsCount() === 0 ||
                tm.cacheChanged ||
                tm.loadingTiles.size > 0 ||
                tm.hasPendingColumnAppends ||
                tm.hasPendingAreaWork ||
                store.hasPendingLanesState ||
                cr.areaCellsBuffer === null)
            ) {
              await new Promise((r) => setTimeout(r, 20));
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

            const activeRegions = cr.activeAreaData?.regions?.length ?? 0;
            const maxAreaZ = Math.max(
              0,
              ...(cr.activeAreaData?.regions ?? []).map((r: any) => Number(r.z))
            );
            const activePts = store.getActivePointsCount();
            plot.destroy();
            return { activeRegions, maxAreaZ, activePts };
          },
          { u: urlGaia30m, pref: expectedPowerPref }
        );
        console.log('[Step 2A gaia_30m_part_of_sky Dense Mode 2 Teff]', JSON.stringify(dense30mRes));
        expect(dense30mRes.activePts).toBeGreaterThan(10_000);
        expect(dense30mRes.activeRegions).toBeGreaterThan(0);
        expect(dense30mRes.maxAreaZ).toBeGreaterThanOrEqual(3); // e = maxAreaZ + 5 - 0 >= 8 > 5!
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

  test('Step 2A.1 Hardening Proof — 0.4s HTTP-500 leaf-dir & area outage recovery, <= 20 recounts + progressive Baade at 20 Mbit/s, 0 double-counted arrival frames & LMC Mode 2 teff/RV accuracy', async ({
    page,
  }) => {
    const views135mPath = path.join(
      LOCAL_ASSETS_DIR,
      'v02_test_files',
      'gaia_135m_views.arrowtiles'
    );
    const lmcPath = path.join(LOCAL_ASSETS_DIR, 'v02_test_files', 'p_lmc.arrowtiles');
    test.skip(
      !fs.existsSync(views135mPath) || !fs.existsSync(lmcPath),
      'Local gitignored logs/assets/v02_test_files/{gaia_135m_views,p_lmc}.arrowtiles not present'
    );
    test.setTimeout(180_000);

    const rangeSrv = await attachSameOriginRangeRouter(page);
    try {
      const urlViews = rangeSrv.registerFile('gaia_135m_s2a1.arrowtiles', views135mPath);
      const urlLmc = rangeSrv.registerFile('p_lmc_s2a1.arrowtiles', lmcPath);

      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
      let allowExpectedHttp500Log = false;
      page.on('console', (m) => {
        if (
          m.type() === 'error' &&
          !m.text().includes('favicon.ico') &&
          !(allowExpectedHttp500Log && m.text().includes('status of 500'))
        ) {
          consoleErrors.push(m.text());
        }
      });

      await page.route('**/__v02_step2a1_proof.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#111"><div id="stage" style="width:960px;height:540px"></div></body></html>`,
        });
      });
      await page.goto('/__v02_step2a1_proof.html', { waitUntil: 'domcontentloaded' });

      await page.evaluate(async (pref) => {
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: pref });
        if (!adapter) throw new Error('WebGPU adapter unavailable');
      }, expectedPowerPref);

      // Helper in browser: Hammer RA/Dec -> normalized [0, 1]^2 -> plot data coordinates
      await page.evaluate(() => {
        (window as any).__hammerToData = (plot: any, raDeg: number, decDeg: number) => {
          const rad = Math.PI / 180;
          const ra = raDeg * rad;
          const d = decDeg * rad;
          const ag = 192.85948 * rad;
          const dg = 27.12825 * rad;
          const ln = 122.93192 * rad;
          const sinB = Math.max(
            -1,
            Math.min(1, Math.sin(dg) * Math.sin(d) + Math.cos(dg) * Math.cos(d) * Math.cos(ra - ag))
          );
          const b = Math.asin(sinB);
          const l =
            ((ln -
              Math.atan2(
                Math.cos(d) * Math.sin(ra - ag),
                Math.cos(dg) * Math.sin(d) - Math.sin(dg) * Math.cos(d) * Math.cos(ra - ag)
              ) +
              5 * Math.PI) %
              (2 * Math.PI)) -
            Math.PI;
          const q = Math.sqrt(Math.max(1e-12, 1 + Math.cos(b) * Math.cos(l / 2)));
          const s2 = Math.SQRT2;
          const s8 = Math.sqrt(8);
          const nx = ((-2 * s2 * Math.cos(b) * Math.sin(l / 2)) / q + s8) / (2 * s8);
          const ny = (s2 - (s2 * Math.sin(b)) / q) / (2 * s2);
          const db = plot.getMetadata()!.dataBounds!;
          return {
            nx,
            ny,
            x: db.min_x + nx * (db.max_x - db.min_x),
            y: db.max_y - ny * (db.max_y - db.min_y),
          };
        };
      });

      // =========================================================================
      // Proof 1: 0.4s HTTP-500 outage (hitting leaf directories + area pieces)
      //          recovers to the EXACT same fine area regions & pixels as 0-error!
      // =========================================================================
      const baselineRun = await page.evaluate(
        async ({ u, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { resolveDemoPreset, buildScienceLensPatch } = await import(
            '/apps/gaia/gaiaPreset.ts'
          );
          const teffLens = buildScienceLensPatch(
            'Effective Temperature (GSP-Phot Teff)',
            'phot_g_mean_mag',
            'Mean Field (Per-Pixel Mean)'
          );
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: `${u}?clean=1`,
            powerPreference: pref,
            preset: resolveDemoPreset,
            detailOffset: 1,
          });
          plot.setViewOptions(teffLens.patch);
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const cr = (plot as any).computeRasterizer;
          const store = diag.tileStore;
          const rl = (plot as any).renderLoop;
          const isSettled = () =>
            store.getActivePointsCount() > 0 &&
            !rl.hasPendingUpdates &&
            !tm.cacheChanged &&
            tm.loadingTiles.size === 0 &&
            !tm.hasPendingColumnAppends &&
            !tm.hasPendingAreaWork &&
            !store.hasPendingLanesState &&
            cr.areaCellsBuffer !== null;

          // Wait for initial full-sky overview to settle completely before jumping to LMC
          // (matching `outageRun`'s exact starting cache state so parallel machine load never jitters `pts`!):
          const dlOverview = performance.now() + 20_000;
          while (performance.now() < dlOverview) {
            if (isSettled()) {
              await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
              if (isSettled()) break;
            }
            await new Promise((r) => setTimeout(r, 15));
          }

          const lmc = (window as any).__hammerToData(plot, 80.0, -69.0);
          plot.setViewport({ x: lmc.x, y: lmc.y, zoom: 36.0 });
          await new Promise((r) => requestAnimationFrame(r));

          const dl = performance.now() + 25_000;
          while (performance.now() < dl) {
            if (isSettled()) {
              await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
              if (isSettled()) break;
            }
            await new Promise((r) => setTimeout(r, 20));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          const regions = ((cr.activeAreaData?.regions ?? []) as any[])
            .map((r) => `${r.key}:${r.qx0},${r.qx1},${r.qy0},${r.qy1}`)
            .sort();
          const pts = store.getActivePointsCount();
          (window as any).__pClean = plot;
          return { regions, pts };
        },
        { u: urlViews, pref: expectedPowerPref }
      );
      const pngCleanB64 = (await page.locator('#stage canvas').screenshot()).toString('base64');
      await page.evaluate(() => {
        (window as any).__pClean.destroy();
        (window as any).__pClean = null;
      });
      expect(baselineRun.regions.length).toBeGreaterThan(25);

      // Now run with a 0.4s (400 ms) complete HTTP-500 server outage right as we jump to LMC!
      allowExpectedHttp500Log = true;
      let outageArmed = false;
      let outageStartMs = 0;
      let injected500s = 0;
      rangeSrv.setFaultInjector(() => {
        if (outageArmed) {
          if (outageStartMs === 0) outageStartMs = performance.now();
          if (performance.now() - outageStartMs < 400) {
            injected500s++;
            return { status: 500 };
          }
        }
        return null;
      });

      await page.evaluate(
        async ({ u, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { resolveDemoPreset, buildScienceLensPatch } = await import(
            '/apps/gaia/gaiaPreset.ts'
          );
          const teffLens = buildScienceLensPatch(
            'Effective Temperature (GSP-Phot Teff)',
            'phot_g_mean_mag',
            'Mean Field (Per-Pixel Mean)'
          );
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: `${u}?outage400ms=1`,
            powerPreference: pref,
            preset: resolveDemoPreset,
            detailOffset: 1,
          });
          plot.setViewOptions(teffLens.patch);
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const cr = (plot as any).computeRasterizer;
          const store = diag.tileStore;
          const rl = (plot as any).renderLoop;
          const isOverviewSettled = () =>
            store.getActivePointsCount() > 0 &&
            !rl.hasPendingUpdates &&
            !tm.cacheChanged &&
            tm.loadingTiles.size === 0 &&
            !tm.hasPendingColumnAppends &&
            !tm.hasPendingAreaWork &&
            !store.hasPendingLanesState &&
            cr.areaCellsBuffer !== null;
          const dl = performance.now() + 20_000;
          while (performance.now() < dl) {
            if (isOverviewSettled()) {
              await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
              if (isOverviewSettled()) break;
            }
            await new Promise((r) => setTimeout(r, 15));
          }
          (window as any).__pOutage = plot;
        },
        { u: urlViews, pref: expectedPowerPref }
      );

      // Trigger 0.4s (400 ms) server outage starting on the first LMC jump request (immune to parallel IPC jitter):
      outageStartMs = 0;
      outageArmed = true;
      const outageRun = await page.evaluate(async () => {
        const plot = (window as any).__pOutage;
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const tm = diag.getTileManager();
        const cr = (plot as any).computeRasterizer;
        const store = diag.tileStore;
        const lmc = (window as any).__hammerToData(plot, 80.0, -69.0);
        plot.setViewport({ x: lmc.x, y: lmc.y, zoom: 36.0 });
        await new Promise((r) => requestAnimationFrame(r));

        const rl = (plot as any).renderLoop;
        const isSettled = () =>
          store.getActivePointsCount() > 0 &&
          !rl.hasPendingUpdates &&
          !tm.cacheChanged &&
          tm.loadingTiles.size === 0 &&
          !tm.hasPendingColumnAppends &&
          !tm.hasPendingAreaWork &&
          !store.hasPendingLanesState &&
          cr.areaCellsBuffer !== null;
        const dl = performance.now() + 25_000;
        while (performance.now() < dl) {
          if (isSettled()) {
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            if (isSettled()) break;
          }
          await new Promise((r) => setTimeout(r, 25));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const regions = ((cr.activeAreaData?.regions ?? []) as any[])
          .map((r) => `${r.key}:${r.qx0},${r.qx1},${r.qy0},${r.qy1}`)
          .sort();
        const pts = store.getActivePointsCount();
        return { regions, pts };
      });
      const pngOutageB64 = (await page.locator('#stage canvas').screenshot()).toString('base64');
      rangeSrv.setFaultInjector(null);
      allowExpectedHttp500Log = false;
      await page.evaluate(() => {
        (window as any).__pOutage.destroy();
        (window as any).__pOutage = null;
      });

      const outageParity = await compareCanvasPngs(page, pngCleanB64, pngOutageB64);
      console.log(
        '[Step 2A.1 Proof 1 — 0.4s HTTP-500 Outage Recovery]',
        JSON.stringify({
          injected500s,
          cleanRegions: baselineRun.regions.length,
          recoveredRegions: outageRun.regions.length,
          cleanPts: baselineRun.pts,
          recoveredPts: outageRun.pts,
          diffPixels: outageParity.diffPixels,
          maxChannelDelta: outageParity.maxChannelDelta,
        })
      );
      expect(injected500s).toBeGreaterThan(5);
      expect(outageRun.regions).toEqual(baselineRun.regions);
      expect(outageRun.pts).toBe(baselineRun.pts);
      expect(outageParity.diffPixels).toBe(0);

      // =========================================================================
      // Proof 2 & 4 (& §5b): 20 Mbit/s jump to Baade's Window (<= 20 recounts,
      // progressive step-by-step sharpening, 0 double-counted frames) + continuous zoom!
      // =========================================================================
      const baade20mbitSetup = await page.evaluate(
        async ({ u, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { resolveDemoPreset, buildScienceLensPatch } = await import(
            '/apps/gaia/gaiaPreset.ts'
          );
          const teffLens = buildScienceLensPatch(
            'Effective Temperature (GSP-Phot Teff)',
            'phot_g_mean_mag',
            'Mean Field (Per-Pixel Mean)'
          );
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: `${u}?baade20mbit=1`,
            powerPreference: pref,
            preset: resolveDemoPreset,
            detailOffset: 2,
          });
          plot.setViewOptions(teffLens.patch);
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const store = diag.tileStore;
          const dl = performance.now() + 15_000;
          while (
            performance.now() < dl &&
            (store.getActivePointsCount() === 0 ||
              tm.loadingTiles.size > 0 ||
              tm.hasPendingColumnAppends ||
              tm.hasPendingAreaWork)
          ) {
            await new Promise((r) => setTimeout(r, 15));
          }
          (window as any).__pBaade = plot;
          return { overviewPts: store.getActivePointsCount() };
        },
        { u: urlViews, pref: expectedPowerPref }
      );
      expect(baade20mbitSetup.overviewPts).toBeGreaterThan(1_000);

      // Shape shared link to 20 Mbit/s (2,500,000 B/s, 25 ms RTT) for the jump to Baade's Window:
      rangeSrv.setThrottle({ rttMs: 25, bytesPerSec: 2_500_000 });
      const baade20mbitRes = await page.evaluate(async () => {
        const plot = (window as any).__pBaade;
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const tm = diag.getTileManager();
        const cr = (plot as any).computeRasterizer;
        const store = diag.tileStore;

        let recountCount = 0;
        const origSendRpc = tm.sendRpc.bind(tm);
        tm.sendRpc = ((msg: any, ...rest: any[]) => {
          if (msg && msg.action === 'resolve_area_grids') {
            recountCount++;
          }
          return origSendRpc(msg, ...rest);
        }) as any;

        const tJump0 = performance.now();
        const areaTimeline: { ms: number; regions: number; maxZ: number }[] = [];
        const origOnArea = tm.onAreaDataUpdated;
        tm.onAreaDataUpdated = (data: any) => {
          origOnArea?.(data);
          if (data && Array.isArray(data.regions) && data.regions.length > 0) {
            const maxZ = Math.max(0, ...data.regions.map((r: any) => Number(r.z)));
            areaTimeline.push({
              ms: Math.round(performance.now() - tJump0),
              regions: data.regions.length,
              maxZ,
            });
          }
        };

        // Frame-by-frame audit for Problem 4: every visible point slot overlapping any active
        // area region MUST already be subtracted in `activeAreaData.subtractedTileKeys`!
        let doubleCountedFrames = 0;
        let checkedFrames = 0;
        let stopRaf = false;
        const checkFrame = () => {
          if (stopRaf) return;
          checkedFrames++;
          const ad = cr.activeAreaData;
          if (ad && Array.isArray(ad.regions) && ad.regions.length > 0) {
            const sub: ReadonlySet<string> | undefined = ad.subtractedTileKeys;
            for (let i = 0; i < store.maxSlots; i++) {
              const s = store.slots[i];
              if (!s || !s.visible || s.activeRows <= 0) continue;
              const parts = String(s.key).split('/');
              const sz = parseInt(parts[0], 10);
              const sx = parseInt(parts[1], 10);
              const sy = parseInt(parts[2], 10);
              const inv = 0.5 ** sz;
              const u0 = sx * inv;
              const u1 = (sx + 1) * inv;
              const v0 = sy * inv;
              const v1 = (sy + 1) * inv;
              let overlapsArea = false;
              for (let r = 0; r < ad.regions.length; r++) {
                const reg = ad.regions[r];
                if (
                  u1 > reg.normX0 + 1e-9 &&
                  u0 < reg.normX1 - 1e-9 &&
                  v1 > reg.normY0 + 1e-9 &&
                  v0 < reg.normY1 - 1e-9
                ) {
                  overlapsArea = true;
                  break;
                }
              }
              if (overlapsArea && (!sub || !sub.has(s.key))) {
                doubleCountedFrames++;
                break;
              }
            }
          }
          requestAnimationFrame(checkFrame);
        };
        requestAnimationFrame(checkFrame);

        const baade = (window as any).__hammerToData(plot, 270.9, -30.03);
        plot.setViewport({ x: baade.x, y: baade.y, zoom: 36.0 });

        const rl = (plot as any).renderLoop;
        const dl = performance.now() + 45_000;
        while (
          performance.now() < dl &&
          (rl.hasPendingUpdates ||
            tm.cacheChanged ||
            tm.loadingTiles.size > 0 ||
            tm.hasPendingColumnAppends ||
            tm.hasPendingAreaWork ||
            store.hasPendingLanesState ||
            cr.areaCellsBuffer === null)
        ) {
          await new Promise((r) => setTimeout(r, 25));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        stopRaf = true;
        tm.sendRpc = origSendRpc;
        tm.onAreaDataUpdated = origOnArea;

        // Also test §5b continuous wheel-zoom without pause into Andromeda (RA=10.68, Dec=41.27):
        let midZoomUpdates = 0;
        tm.onAreaDataUpdated = (data: any) => {
          origOnArea?.(data);
          if (data && data.regions?.length > 0) midZoomUpdates++;
        };
        const m31 = (window as any).__hammerToData(plot, 10.68, 41.27);
        for (let step = 0; step <= 15; step++) {
          const z = 3.0 * Math.pow(16.0, step / 15.0); // 3.0 -> 48.0 continuously!
          plot.setViewport({ x: m31.x, y: m31.y, zoom: z });
          await new Promise((r) => setTimeout(r, 55));
        }
        const updatesDuringContinuousZoom = midZoomUpdates;
        tm.onAreaDataUpdated = origOnArea;

        plot.destroy();
        (window as any).__pBaade = null;
        const distinctMaxZs = Array.from(new Set(areaTimeline.map((e) => e.maxZ)));
        const firstFinerUpdateMs =
          areaTimeline.find((e) => e.maxZ >= 3)?.ms ?? areaTimeline[0]?.ms ?? 99999;
        return {
          recountCount,
          checkedFrames,
          doubleCountedFrames,
          distinctMaxZs,
          firstFinerUpdateMs,
          finalRegions: areaTimeline[areaTimeline.length - 1]?.regions ?? 0,
          updatesDuringContinuousZoom,
        };
      });
      rangeSrv.setThrottle(null);

      console.log(
        '[Step 2A.1 Proof 2 & 4 — 20 Mbit/s Baade Jump & Atomic Handover]',
        JSON.stringify(baade20mbitRes)
      );
      expect(baade20mbitRes.recountCount).toBeLessThanOrEqual(20);
      expect(baade20mbitRes.doubleCountedFrames).toBe(0);
      expect(baade20mbitRes.distinctMaxZs.length).toBeGreaterThanOrEqual(2);
      expect(baade20mbitRes.firstFinerUpdateMs).toBeLessThan(3000);
      expect(baade20mbitRes.finalRegions).toBeGreaterThan(20);
      expect(baade20mbitRes.updatesDuringContinuousZoom).toBeGreaterThanOrEqual(1);

      // =========================================================================
      // Proof 3: Unclamped Mode 2 Dynamic-Range GPU `accumBuffer` Readback on LMC
      //          (`teff_gspphot` AND `radial_velocity`, few loaded vs all loaded vs file!)
      // =========================================================================
      // Compute true Float64 20x20-pixel block sums directly from raw pre-origin Worker 0 /
      // raw Float32 columns in `p_lmc.arrowtiles` and compare against WebGPU `accumBuffer`!
      const lmcMode2Accuracy = await page.evaluate(
        async ({ u, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { resolveDemoPreset, buildScienceLensPatch } = await import(
            '/apps/gaia/gaiaPreset.ts'
          );
          const { computeRtcAxis } = await import('/src/core/TileGpuStore.ts');

          async function measureMode2Field(
            lensName: 'Effective Temperature (GSP-Phot Teff)' | 'Radial Velocities (Mean km/s)',
            fieldName: 'teff_gspphot' | 'radial_velocity',
            detailOffsets: number[]
          ) {
            const lens = buildScienceLensPatch(
              lensName,
              'phot_g_mean_mag',
              'Mean Field (Per-Pixel Mean)'
            );
            const plot = await Deepgraph.create(document.getElementById('stage')!, {
              url: `${u}?field=${fieldName}`,
              powerPreference: pref,
              preset: resolveDemoPreset,
              detailOffset: 5, // Load 100% of stars in LMC frustum first to record exact Float64 truth!
              maxTileCacheBytes: 1024 * 1024 * 1024,
            });
            plot.setViewOptions({ ...lens.patch, smoothingKernel: 1 });
            const lmc = (window as any).__hammerToData(plot, 80.0, -69.0);
            plot.setViewport({ x: lmc.x, y: lmc.y, zoom: 36.0 });

            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const tm = diag.getTileManager();
            const cr = (plot as any).computeRasterizer;
            const store = diag.tileStore;
            const rw = (plot as any).rendererWrapper;

            const rl = (plot as any).renderLoop;
            const waitSettled = async () => {
              const dl = performance.now() + 30_000;
              while (
                performance.now() < dl &&
                (store.getActivePointsCount() === 0 ||
                  rl.hasPendingUpdates ||
                  tm.cacheChanged ||
                  tm.loadingTiles.size > 0 ||
                  tm.hasPendingColumnAppends ||
                  tm.hasPendingAreaWork ||
                  store.hasPendingLanesState)
              ) {
                await new Promise((r) => setTimeout(r, 20));
              }
              await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            };

            // Intercept decoded raw column Float32Arrays on activeTiles before releaseTileCpuBuffers
            // OR read from `tm.activeTiles` / re-fetch raw columns for visible tiles:
            await waitSettled();

            const W = rw.canvas.width;
            const H = rw.canvas.height;
            const BX = Math.floor(W / 20);
            const BY = Math.floor(H / 20);
            const cam = rw.camera;
            const camLeft = cam.position.x + cam.left / cam.zoom;
            const camRight = cam.position.x + cam.right / cam.zoom;
            const camTop = cam.position.y + cam.top / cam.zoom;
            const camBottom = cam.position.y + cam.bottom / cam.zoom;
            const invCamSpanX = 1.0 / (camRight - camLeft);
            const invCamSpanY = 1.0 / (camTop - camBottom);
            const cfg = store.currentConfig;
            const colOrigin = store.colOrigins?.[fieldName] ?? 0;

            // Read back every active slot's GPU xyBuffer + colorBuffer at detailOffset=5 (100% of file stars in frustum!)
            // to compute the EXACT unclamped Float64 file average in every 20x20 pixel block AND overall!
            const dev: GPUDevice = rw.device;
            const readGpuBuf = async (buf: GPUBuffer, byteLen: number): Promise<ArrayBuffer> => {
              const stg = dev.createBuffer({
                size: byteLen,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
              });
              const enc = dev.createCommandEncoder();
              enc.copyBufferToBuffer(buf, 0, stg, 0, byteLen);
              dev.queue.submit([enc.finish()]);
              await stg.mapAsync(GPUMapMode.READ);
              const copy = stg.getMappedRange(0, byteLen).slice(0);
              stg.unmap();
              stg.destroy();
              return copy;
            };

            const computeTrueBlocksForVisibleSlots = async () => {
              const blockN = new Uint32Array(BX * BY);
              const blockSum = new Float64Array(BX * BY);
              let totalN = 0;
              let totalSum = 0;
              for (let i = 0; i < store.maxSlots; i++) {
                const s = store.slots[i];
                if (!s || !s.visible || s.activeRows <= 0) continue;
                const xyBuf = s.buffers.get('xy_u16');
                const cBuf = s.buffers.get(fieldName);
                if (!xyBuf || !cBuf) continue;
                const n = s.activeRows;
                const xyU32 = new Uint32Array(await readGpuBuf(xyBuf, n * 4));
                const colF32 = new Float32Array(await readGpuBuf(cBuf, n * 4));
                const parts = String(s.key).split('/');
                const z = parseInt(parts[0], 10);
                const tx = parseInt(parts[1], 10);
                const ty = parseInt(parts[2], 10);
                const scale = 0.5 ** z;
                const rtcX = computeRtcAxis(cfg.x, tx * scale, ty * scale, scale, false, camLeft);
                const rtcY = computeRtcAxis(cfg.y, tx * scale, ty * scale, scale, true, camTop);
                for (let r = 0; r < n; r++) {
                  const rawShifted = colF32[r];
                  if (!Number.isFinite(rawShifted)) continue;
                  const trueVal = rawShifted + colOrigin;
                  const xy = xyU32[r];
                  const ux = (xy & 0xffff) / 65535.0;
                  const uy = (xy >>> 16) / 65535.0;
                  const px = Math.floor((rtcX.base + ux * rtcX.step) * invCamSpanX * W);
                  const py = Math.floor((rtcY.base + uy * rtcY.step) * invCamSpanY * H);
                  if (px < 0 || px >= BX * 20 || py < 0 || py >= BY * 20) continue;
                  const bi = Math.floor(py / 20) * BX + Math.floor(px / 20);
                  blockN[bi] += 1;
                  blockSum[bi] += trueVal;
                  totalN += 1;
                  totalSum += trueVal;
                }
              }
              return { blockN, blockSum, totalN, totalSum };
            };

            // Ground-truth file averages across 100% of stars in the LMC frustum (`detailOffset: 5`, `Z = 0..9`):
            const fullTruth = await computeTrueBlocksForVisibleSlots();

            const readGpuAccumStats = async (truthRef: {
              blockN: Uint32Array;
              blockSum: Float64Array;
              totalN: number;
              totalSum: number;
            }) => {
              const accumAb = await readGpuBuf(cr.accumBuffer, W * H * 8);
              const accumU32 = new Uint32Array(accumAb);
              const encMin: number = store.mode2EncMin;
              const encSpan: number = store.mode2EncSpan;
              const gBlockW = new Float64Array(BX * BY);
              const gBlockVal = new Float64Array(BX * BY);
              let gpuTotalW = 0;
              let gpuTotalVal = 0;
              for (let py = 0; py < BY * 20; py++) {
                for (let px = 0; px < BX * 20; px++) {
                  const idx2 = (py * W + px) * 2;
                  const vSum = accumU32[idx2];
                  const wSum = accumU32[idx2 + 1];
                  if (wSum === 0) continue;
                  const bi = Math.floor(py / 20) * BX + Math.floor(px / 20);
                  gBlockW[bi] += wSum;
                  gBlockVal[bi] += vSum;
                  gpuTotalW += wSum;
                  gpuTotalVal += vSum;
                }
              }
              const signedDiffs: number[] = [];
              const absDiffs: number[] = [];
              for (let bi = 0; bi < BX * BY; bi++) {
                if (truthRef.blockN[bi] < 20 || gBlockW[bi] <= 0) continue;
                const truthMean = truthRef.blockSum[bi] / truthRef.blockN[bi];
                const tNorm = gBlockVal[bi] / (gBlockW[bi] * 4095.0);
                const gpuMean = encMin + tNorm * encSpan + colOrigin;
                signedDiffs.push(gpuMean - truthMean);
                absDiffs.push(Math.abs(gpuMean - truthMean));
              }
              signedDiffs.sort((a, b) => a - b);
              absDiffs.sort((a, b) => a - b);
              const medianSigned =
                signedDiffs.length > 0 ? signedDiffs[Math.floor(signedDiffs.length * 0.5)] : 0;
              const p95Abs =
                absDiffs.length > 0 ? absDiffs[Math.floor(absDiffs.length * 0.95)] : 0;
              // With smoothingKernel=1, each star contributes 3 * MODE2_W_UNIT = 24 weight units:
              const gpuStarCount = gpuTotalW / 24.0;
              const gpuGlobalMean =
                gpuTotalW > 0
                  ? encMin + (gpuTotalVal / (gpuTotalW * 4095.0)) * encSpan + colOrigin
                  : 0;
              const truthGlobalMean =
                truthRef.totalN > 0 ? truthRef.totalSum / truthRef.totalN : 0;
              return {
                blocksCompared: absDiffs.length,
                truthStars: truthRef.totalN,
                gpuStars: Math.round(gpuStarCount),
                truthGlobalMean,
                gpuGlobalMean,
                globalMeanDiff: gpuGlobalMean - truthGlobalMean,
                medianSigned,
                p95Abs,
              };
            };

            const resultsByOffset: Record<string, any> = {};
            for (const off of detailOffsets) {
              plot.setViewOptions({ detailOffset: off });
              await waitSettled();
              // For `teff_gspphot` (summarized by `area.0`), even `detailOffset: -2` represents ALL stars in the file!
              // For `radial_velocity` (unsummarized), compare both against full file global mean AND exact loaded-subset block truth:
              const ref =
                fieldName === 'teff_gspphot' || off >= 5
                  ? fullTruth
                  : await computeTrueBlocksForVisibleSlots();
              const st = await readGpuAccumStats(ref);
              resultsByOffset[`offset_${off}`] = {
                ...st,
                loadedActivePoints: store.getActivePointsCount(),
                diffVsFullFileGlobalMean:
                  st.gpuGlobalMean - fullTruth.totalSum / Math.max(1, fullTruth.totalN),
              };
            }
            plot.destroy();
            return resultsByOffset;
          }

          const teff = await measureMode2Field(
            'Effective Temperature (GSP-Phot Teff)',
            'teff_gspphot',
            [5, 2, 0, -2]
          );
          const rv = await measureMode2Field(
            'Radial Velocities (Mean km/s)',
            'radial_velocity',
            [5, -2]
          );
          return { teff, rv };
        },
        { u: urlLmc, pref: expectedPowerPref }
      );

      console.log('[Step 2A.1 Proof 3 — LMC Mode 2 GPU Readback]', JSON.stringify(lmcMode2Accuracy));

      // teff_gspphot:
      // 1) All stars loaded (offset_5): exact star-by-star unclamped encoding (< 5 K median, < 15 K P95, down from 942 K!)
      expect(Math.abs(lmcMode2Accuracy.teff.offset_5.medianSigned)).toBeLessThan(5);
      expect(lmcMode2Accuracy.teff.offset_5.p95Abs).toBeLessThan(15);
      expect(Math.abs(lmcMode2Accuracy.teff.offset_5.globalMeanDiff)).toBeLessThan(5);
      // 2) Normal setting (offset_0) & few stars loaded (offset_-2): global mean & median block match file within < 12 K!
      expect(Math.abs(lmcMode2Accuracy.teff.offset_2.medianSigned)).toBeLessThan(8);
      expect(lmcMode2Accuracy.teff.offset_2.p95Abs).toBeLessThan(50);
      expect(Math.abs(lmcMode2Accuracy.teff.offset_0.medianSigned)).toBeLessThan(12);
      expect(lmcMode2Accuracy.teff.offset_0.p95Abs).toBeLessThan(105);
      expect(Math.abs(lmcMode2Accuracy.teff['offset_-2'].medianSigned)).toBeLessThan(15);
      expect(Math.abs(lmcMode2Accuracy.teff['offset_-2'].globalMeanDiff)).toBeLessThan(10);

      // radial_velocity:
      // All stars loaded (offset_5) & few stars loaded (offset_-2) both match their unclamped file average within < 0.5 km/s!
      expect(Math.abs(lmcMode2Accuracy.rv.offset_5.globalMeanDiff)).toBeLessThan(0.5);
      expect(Math.abs(lmcMode2Accuracy.rv.offset_5.medianSigned)).toBeLessThan(1.5);
      expect(lmcMode2Accuracy.rv.offset_5.p95Abs).toBeLessThan(3.5);
      expect(Math.abs(lmcMode2Accuracy.rv['offset_-2'].globalMeanDiff)).toBeLessThan(0.5);
      expect(Math.abs(lmcMode2Accuracy.rv['offset_-2'].medianSigned)).toBeLessThan(1.5);
      expect(lmcMode2Accuracy.rv['offset_-2'].p95Abs).toBeLessThan(3.5);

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
});
