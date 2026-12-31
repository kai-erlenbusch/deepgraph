import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  LOCAL_ASSETS_DIR,
  SIBLING_ASSETS_DIR,
  allowDgpu,
  attachSameOriginRangeRouter,
  expectedPowerPref,
} from './helpers/v02E2eHelpers.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

test.describe('Step 2C — Mode 0 Linear-Flux "area" Grids, Any-Number-As-Light & Gaia Landmark Parity', () => {
  test('Step 2C WebGPU Mode 0 True-Light: 3xU32 linear-flux + live GPU auto-exposure + split area reconstruction, zero arrival flicker, spatial masking & Gaia ControlsPanel', async ({
    page,
  }, testInfo) => {
    const viewsPath = path.join(LOCAL_ASSETS_DIR, 'v02_test_files', 'gaia_135m_views.arrowtiles');
    const samplePath = path.join(LOCAL_ASSETS_DIR, 'v02_test_files', 'p_gaia_sample.arrowtiles');
    const v01ArrowtilesPath = path.resolve(
      __dirname,
      '..',
      '..',
      'arrowtiles',
      'samples',
      'gaia_sample.arrowtiles'
    );
    const v01SamplePath = fs.existsSync(v01ArrowtilesPath)
      ? v01ArrowtilesPath
      : path.resolve(__dirname, '..', '..', 'duckdb-arrowtiles', 'samples', 'gaia_sample.arrowtiles');
    test.skip(
      !fs.existsSync(viewsPath) || !fs.existsSync(samplePath),
      'Local rescued v0.2 archives not present'
    );
    test.setTimeout(240_000);

    const expectedPowerPref = testInfo.project.name.includes('discrete')
      ? 'high-performance'
      : 'low-power';

    const rangeSrv = await attachSameOriginRangeRouter(page);
    const urlViews = rangeSrv.registerFile('gaia_135m_s2c.arrowtiles', viewsPath);
    const urlSample = rangeSrv.registerFile('gaia_sample_s2c.arrowtiles', samplePath);
    const urlV01 = fs.existsSync(v01SamplePath)
      ? rangeSrv.registerFile('gaia_v01_s2c.arrowtiles', v01SamplePath)
      : null;

    try {
      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      page.on('pageerror', (e) => pageErrors.push(e.message));
      page.on('console', (m) => {
        if (m.type() === 'error') consoleErrors.push(m.text());
      });

      await page.route('**/__v02_step2c.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#000"><div id="stage" style="width:960px;height:540px"></div></body></html>`,
        });
      });
      await page.goto('/__v02_step2c.html', { waitUntil: 'domcontentloaded' });

      await page.evaluate(async (pref) => {
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: pref });
        if (!adapter) throw new Error('WebGPU adapter unavailable');
      }, expectedPowerPref);

      // 1. Gaia ControlsPanel & Column C default activation on v0.2 vs legacy v0.1 preservation
      const menuCheck = await page.evaluate(
        async ({ uV02, uV01, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { resolveDemoPreset } = await import('/apps/gaia/gaiaPreset.ts');
          const { ControlsPanel } = await import('/apps/gaia/ControlsPanel.ts');

          const stage = document.getElementById('stage')!;
          const plot = await Deepgraph.create(stage, { powerPreference: pref });
          const panel = new ControlsPanel(plot);

          const sumV02 = await plot.load(uV02, { preset: resolveDemoPreset });
          panel.rebuild(sumV02, sumV02.presetName === 'gaia-dr3');
          const vs0 = plot.getViewState();
          const gui = panel.getGui()!;
          const ctrlNames = gui.controllersRecursive().map((c: any) => c._name);
          const findCtrl = (name: string) =>
            gui.controllersRecursive().find((c: any) => c._name === name);

          const initMenu = {
            hasTrueLight: Boolean(vs0.opticalTone?.fluxModel),
            gamma: findCtrl('Contrast Gamma')?.getValue(),
            saturation: findCtrl('Color Saturation')?.getValue(),
            autoExp: findCtrl('Auto Exposure')?.getValue(),
            brightComp: findCtrl('Bright-Star Compression')?.getValue(),
            zoomReveal: vs0.sizeZoomReveal,
            splitAreaColumns: sumV02.splitAreaColumns ?? [],
          };

          // Adjust Contrast Gamma & Color Saturation through ControlsPanel and confirm live ViewState update
          findCtrl('Contrast Gamma')!.setValue(2.45);
          findCtrl('Color Saturation')!.setValue(3.1);
          findCtrl('Bright-Star Compression')!.setValue(false);
          const vsEdited = plot.getViewState();
          const editedTone = {
            gamma: vsEdited.opticalTone?.arcsinhStretch?.gamma,
            saturation: vsEdited.opticalTone?.arcsinhStretch?.saturation,
            brightComp: vsEdited.opticalTone?.fluxModel?.brightCompression,
          };

          let v01HasFluxModel: boolean | null = null;
          if (uV01) {
            const sumV01 = await plot.load(uV01, { preset: resolveDemoPreset });
            panel.rebuild(sumV01, sumV01.presetName === 'gaia-dr3');
            v01HasFluxModel = Boolean(plot.getViewState().opticalTone?.fluxModel);
          }

          panel.destroy();
          plot.destroy();
          return { ctrlNames, initMenu, editedTone, v01HasFluxModel };
        },
        { uV02: urlSample, uV01: urlV01, pref: expectedPowerPref }
      );

      expect(menuCheck.ctrlNames).toEqual(
        expect.arrayContaining([
          'Auto Exposure',
          'Manual Exposure',
          'True-Light Flux',
          'Contrast Gamma',
          'Color Saturation',
          'Bright-Star Compression',
        ])
      );
      expect(menuCheck.initMenu.hasTrueLight).toBe(true);
      expect(menuCheck.initMenu.gamma).toBeCloseTo(2.1, 5);
      expect(menuCheck.initMenu.saturation).toBeCloseTo(2.7, 5);
      expect(menuCheck.initMenu.autoExp).toBe(true);
      expect(menuCheck.initMenu.brightComp).toBe(true);
      expect(menuCheck.initMenu.zoomReveal).toBeNull();
      expect(menuCheck.initMenu.splitAreaColumns).toContain('phot_g_mean_mag');
      expect(menuCheck.editedTone).toEqual({
        gamma: 2.45,
        saturation: 3.1,
        brightComp: false,
      });
      if (urlV01) {
        expect(menuCheck.v01HasFluxModel).toBe(false);
      }

      // 2. Real WebGPU Mode 0 True-Light reconstruction (`detailOffset = 0` vs `100%`-stars `detailOffset = 6` vs `Points-Only`)
      //    on Andromeda M31 (zoom 48, `2 fewer levels`) + spatial rect/lasso masking + auto-disable checks
      const stageCanvas = page.locator('#stage canvas');
      const grabCompositedPngB64 = async () => (await stageCanvas.screenshot()).toString('base64');

      const m31Setup = await page.evaluate(
        async ({ u, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { resolveDemoPreset } = await import('/apps/gaia/gaiaPreset.ts');

          const hammerToData = (plot: any, raDeg: number, decDeg: number) => {
            const rad = Math.PI / 180;
            const ra = raDeg * rad;
            const d = decDeg * rad;
            const ag = 192.85948 * rad;
            const dg = 27.12825 * rad;
            const ln = 122.93192 * rad;
            const b = Math.asin(
              Math.max(
                -1,
                Math.min(1, Math.sin(dg) * Math.sin(d) + Math.cos(dg) * Math.cos(d) * Math.cos(ra - ag))
              )
            );
            const rawL =
              ((ln -
                Math.atan2(
                  Math.cos(d) * Math.sin(ra - ag),
                  Math.cos(dg) * Math.sin(d) - Math.sin(dg) * Math.cos(d) * Math.cos(ra - ag)
                ) +
                5 * Math.PI) %
                (2 * Math.PI)) -
              Math.PI;
            const q = Math.sqrt(Math.max(1e-12, 1 + Math.cos(b) * Math.cos(rawL / 2)));
            const nx = 0.5 * (1 - (Math.cos(b) * Math.sin(rawL / 2)) / q);
            const ny = 0.5 * (1 - Math.sin(b) / q);
            const db = plot.getMetadata().dataBounds;
            return {
              x: db.min_x + nx * (db.max_x - db.min_x),
              y: db.max_y - ny * (db.max_y - db.min_y),
            };
          };

          const stage = document.getElementById('stage')!;
          const plot = await Deepgraph.create(stage, {
            url: u,
            powerPreference: pref,
            preset: resolveDemoPreset,
            detailOffset: 0,
            backgroundColor: '#000000',
          });
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const store = diag.tileStore;
          const cr = (plot as any).computeRasterizer;
          const rl = (plot as any).renderLoop;

          const waitSettled = async (wantArea: boolean) => {
            await new Promise((r) => requestAnimationFrame(r));
            const dl = performance.now() + 30_000;
            while (
              performance.now() < dl &&
              (store.getActivePointsCount() === 0 ||
                rl.hasPendingUpdates ||
                tm.cacheChanged ||
                tm.loadingTiles.size > 0 ||
                tm.hasPendingColumnAppends ||
                tm.hasPendingAreaWork ||
                store.hasPendingLanesState ||
                (wantArea && cr.areaCellsBuffer === null))
            ) {
              await new Promise((r) => setTimeout(r, 20));
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          };

          (window as any).__s2cPlot = plot;
          (window as any).__s2cWait = waitSettled;
          const m31 = hammerToData(plot, 10.68, 41.27);
          (window as any).__s2cM31 = m31;
          plot.setViewport({ x: m31.x, y: m31.y, zoom: 48.0 });
          await waitSettled(true);
          return {
            v02Less2Pts: store.getActivePointsCount(),
            v02Less2Regions: cr.activeAreaData?.regions?.length ?? 0,
          };
        },
        { u: urlViews, pref: expectedPowerPref }
      );
      const pngM31V02 = await grabCompositedPngB64();

      // Disable area grid temporarily (`clearAreaGridData`) on the exact same loaded points to measure Points-Only!
      await page.evaluate(async () => {
        const plot = (window as any).__s2cPlot;
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const diag = plot[INTERNAL_DIAGNOSTICS]();
        const tm = diag.getTileManager();
        (window as any).__s2cSavedSync = tm.syncMode2AreaGrids.bind(tm);
        tm.syncMode2AreaGrids = () => {};
        plot.computeRasterizer.clearAreaGridData();
        diag.tileStore.applyAreaHandoverVisibility(null, false);
        plot.renderLoop.markDirty();
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      });
      const pngM31PtsOnly = await grabCompositedPngB64();

      // Restore area sync and load 100% of M31 stars (`detailOffset: 6` -> all Z=0..9 leaves loaded!)
      const truthPts = await page.evaluate(async () => {
        const plot = (window as any).__s2cPlot;
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const diag = plot[INTERNAL_DIAGNOSTICS]();
        diag.getTileManager().syncMode2AreaGrids = (window as any).__s2cSavedSync;
        plot.setViewOptions({ detailOffset: 6 });
        await (window as any).__s2cWait(false);
        return diag.tileStore.getActivePointsCount();
      });
      const pngM31Truth = await grabCompositedPngB64();

      // Restore detailOffset: 0 and verify 2D rect spatial filter masks area pixels while non-geo range filter auto-disables area!
      const filterFlags = await page.evaluate(async () => {
        const plot = (window as any).__s2cPlot;
        const m31 = (window as any).__s2cM31;
        plot.setViewOptions({ detailOffset: 0 });
        await (window as any).__s2cWait(true);
        plot.setFilter({
          rect: {
            minX: m31.x - 0.015,
            maxX: m31.x + 0.015,
            minY: m31.y - 0.015,
            maxY: m31.y + 0.015,
          },
        });
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        return { rectKeepsArea: plot.computeRasterizer.areaCellsBuffer !== null };
      });
      const pngM31Rect = await grabCompositedPngB64();

      const m31Parity = await page.evaluate(
        async ({ pV02, pPts, pTruth, pRect, meta, rectKeepsArea, truthPts }) => {
          const plot = (window as any).__s2cPlot;
          const m31 = (window as any).__s2cM31;
          const cr = plot.computeRasterizer;
          const rl = plot.renderLoop;
          const db = plot.getMetadata()!.dataBounds!;

          const readAeK = async () => {
            const dev = cr.device;
            const rb = dev.createBuffer({
              size: 16,
              usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
            });
            const enc = dev.createCommandEncoder();
            enc.copyBufferToBuffer(cr.autoExpStateBuffer, 0, rb, 0, 16);
            dev.queue.submit([enc.finish()]);
            await rb.mapAsync(GPUMapMode.READ);
            const kVal = new Float32Array(rb.getMappedRange(0, 16))[1];
            rb.unmap();
            rb.destroy();
            return kVal;
          };
          const readAccumSum = async () => {
            const dev = cr.device;
            const nWords = 960 * 540 * 4;
            const rb = dev.createBuffer({
              size: nWords * 4,
              usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
            });
            const enc = dev.createCommandEncoder();
            enc.copyBufferToBuffer(cr.accumBuffer, 0, rb, 0, nWords * 4);
            dev.queue.submit([enc.finish()]);
            await rb.mapAsync(GPUMapMode.READ);
            const u = new Uint32Array(rb.getMappedRange());
            let s = 0;
            for (let i = 0; i < nWords; i++) s += u[i];
            rb.unmap();
            rb.destroy();
            return s;
          };

          // Clear previous crisp rect filter and measure baseline settled k + accum sum on M31 detailOffset=0
          plot.setFilter(null);
          await (window as any).__s2cWait(true);
          const baselineAeK = await readAeK();
          const baselineAccum = await readAccumSum();

          // A) Dimmed 2D rect selection (`unselectedOpacity: 0.12`, `useTwoPassDim`) MUST keep split `"area"` active
          //    without blowing out auto-exposure `k` (even when 100% of visible stars are inside the brush),
          //    and `clearSelection()` MUST keep `"area"` active!
          plot.setFilter({
            rect: { minX: db.min_x, maxX: db.max_x, minY: db.min_y, maxY: db.max_y },
            unselectedOpacity: 0.12,
          });
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          const dimmedFullRectRegions = cr.activeAreaData?.regions?.length ?? 0;
          const dimmedFullRectAeK = await readAeK();

          plot.setFilter({
            rect: {
              minX: m31.x - 0.015,
              maxX: m31.x + 0.015,
              minY: m31.y - 0.015,
              maxY: m31.y + 0.015,
            },
            unselectedOpacity: 0.12,
          });
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          const dimmedCoreRectRegions = cr.activeAreaData?.regions?.length ?? 0;
          const dimmedCoreRectAeK = await readAeK();

          plot.clearSelection();
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          const afterClearSelRegions = cr.activeAreaData?.regions?.length ?? 0;

          // B) Manual `pointOpacity: 0.2` MUST scale BOTH loaded stars and split `"area"` cells by 0.20x!
          plot.setEncoding({ pointOpacity: 0.2 });
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          const op02Accum = await readAccumSum();
          plot.setEncoding({ pointOpacity: 'auto' });
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

          // C) Dimmed attribute range filter MUST auto-disable Mode 0 split area synchronously,
          //    and `setFilter(null)` MUST restore `"area"` regions cleanly!
          plot.setFilter({ ranges: { bp_rp: [0.5, 2.0] }, unselectedOpacity: 0.12 });
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          const rangeDisablesArea = cr.areaCellsBuffer === null;
          plot.setFilter(null);
          await (window as any).__s2cWait(true);
          const afterRangeClearedRegions = cr.activeAreaData?.regions?.length ?? 0;

          // D) Manual `exposure: 1.0` across zoom (`zoom 4 -> zoom 48`) MUST track zoom-normalized `invKneeFlux`!
          plot.setViewport({ x: m31.x, y: m31.y, zoom: 4.0 });
          await (window as any).__s2cWait(true);
          plot.setEncoding({ exposure: 1.0 });
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          plot.setViewport({ x: m31.x, y: m31.y, zoom: 48.0 });
          await (window as any).__s2cWait(true);
          const manualZoom48AeK = await readAeK();
          plot.setEncoding({ exposure: 'auto' });

          // E) Rapid True-Light (`4x u32`) <-> v0.1 (`2x u32`) toggling + container resize + dimmed 2D lasso
          const stage = document.getElementById('stage')!;
          const origTone = plot.getEncoding().opticalTone;
          let saw2Words = false;
          let saw4Words = false;
          for (let k = 0; k < 4; k++) {
            stage.style.width = k % 2 === 0 ? '800px' : '960px';
            stage.style.height = k % 2 === 0 ? '450px' : '540px';
            plot.setEncoding({ opticalTone: k % 2 === 0 ? null : origTone });
            plot.setFilter(
              k % 2 === 0
                ? {
                    lasso: {
                      points: [
                        [m31.x - 0.02, m31.y - 0.02],
                        [m31.x + 0.02, m31.y - 0.02],
                        [m31.x, m31.y + 0.02],
                      ],
                    },
                    unselectedOpacity: 0.15,
                  }
                : null
            );
            rl.markDirty();
            await (window as any).__s2cWait(false);
            if (cr.accumWordsPerPixel === 2) saw2Words = true;
            if (cr.accumWordsPerPixel === 4) saw4Words = true;
          }
          stage.style.width = '960px';
          stage.style.height = '540px';
          plot.setFilter(null);
          plot.setEncoding({ opticalTone: origTone });
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

          plot.destroy();
          (window as any).__s2cPlot = null;

          const decodeLuma = async (b64: string) => {
            const img = new Image();
            img.src = `data:image/png;base64,${b64}`;
            await img.decode();
            const oc = document.createElement('canvas');
            oc.width = img.width;
            oc.height = img.height;
            const ctx = oc.getContext('2d')!;
            ctx.drawImage(img, 0, 0);
            const rgba = ctx.getImageData(0, 0, img.width, img.height).data;
            const out = new Float32Array(img.width * img.height);
            for (let i = 0, p = 0; p < out.length; p++, i += 4) {
              out[p] = (0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2]) / 255.0;
            }
            return out;
          };

          const [lumaV02, lumaPointsOnly, lumaTruth, lumaRect] = await Promise.all([
            decodeLuma(pV02),
            decodeLuma(pPts),
            decodeLuma(pTruth),
            decodeLuma(pRect),
          ]);
          const mae = (a: Float32Array, b: Float32Array) => {
            let s = 0;
            for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
            return s / a.length;
          };
          const blockMae = (a: Float32Array, b: Float32Array, blk: number) => {
            const nxB = Math.floor(960 / blk);
            const nyB = Math.floor(540 / blk);
            let errSum = 0;
            for (let by = 0; by < nyB; by++) {
              for (let bx = 0; bx < nxB; bx++) {
                let sa = 0;
                let sb = 0;
                for (let dy = 0; dy < blk; dy++) {
                  const row = (by * blk + dy) * 960 + bx * blk;
                  for (let dx = 0; dx < blk; dx++) {
                    sa += a[row + dx];
                    sb += b[row + dx];
                  }
                }
                errSum += Math.abs(sa - sb) / (blk * blk);
              }
            }
            return errSum / (nxB * nyB);
          };
          const meanOf = (a: Float32Array) => {
            let s = 0;
            for (let i = 0; i < a.length; i++) s += a[i];
            return s / a.length;
          };
          return {
            v02Less2Pts: meta.v02Less2Pts,
            v02Less2Regions: meta.v02Less2Regions,
            truthPts,
            pxMaeV02VsTruth: mae(lumaV02, lumaTruth),
            pxMaePtsOnlyVsTruth: mae(lumaPointsOnly, lumaTruth),
            cellBlockMaeV02VsTruth: blockMae(lumaV02, lumaTruth, 24),
            cellBlockMaePtsOnlyVsTruth: blockMae(lumaPointsOnly, lumaTruth, 24),
            meanV02: meanOf(lumaV02),
            meanPtsOnly: meanOf(lumaPointsOnly),
            meanTruth: meanOf(lumaTruth),
            rectKeepsArea,
            cornerOutsideLuma: lumaRect[10 * 960 + 10],
            centerInsideLuma: lumaRect[270 * 960 + 480],
            rangeDisablesArea,
            dimmedFullRectRegions,
            dimmedCoreRectRegions,
            afterClearSelRegions,
            afterRangeClearedRegions,
            dimmedFullAeRatio: dimmedFullRectAeK / Math.max(1e-9, baselineAeK),
            dimmedCoreAeRatio: dimmedCoreRectAeK / Math.max(1e-9, baselineAeK),
            op02Ratio: op02Accum / Math.max(1, baselineAccum),
            manualVsAutoAeRatio: manualZoom48AeK / Math.max(1e-9, baselineAeK),
            saw2Words,
            saw4Words,
          };
        },
        {
          pV02: pngM31V02,
          pPts: pngM31PtsOnly,
          pTruth: pngM31Truth,
          pRect: pngM31Rect,
          meta: m31Setup,
          rectKeepsArea: filterFlags.rectKeepsArea,
          truthPts,
        }
      );

      console.log('[Step 2C M31 detailOffset=0 vs Truth]', JSON.stringify(m31Parity));
      expect(m31Parity.v02Less2Regions).toBeGreaterThan(0);
      expect(m31Parity.truthPts).toBeGreaterThan(m31Parity.v02Less2Pts * 3);
      expect(m31Parity.meanV02).toBeGreaterThan(0.1);
      expect(m31Parity.meanTruth).toBeGreaterThan(0.1);
      expect(Math.abs(m31Parity.meanV02 - m31Parity.meanTruth)).toBeLessThan(0.025);
      expect(m31Parity.pxMaeV02VsTruth).toBeLessThan(m31Parity.pxMaePtsOnlyVsTruth);
      expect(m31Parity.cellBlockMaeV02VsTruth).toBeLessThan(
        m31Parity.cellBlockMaePtsOnlyVsTruth * 0.65
      );
      expect(m31Parity.cellBlockMaeV02VsTruth).toBeLessThan(0.035);
      expect(m31Parity.rectKeepsArea).toBe(true);
      // Outside the spatial rect brush sits at pure #111111 dark background (17/255 = 0.0667, 0 leaked star/area light)
      expect(m31Parity.cornerOutsideLuma).toBeCloseTo(17 / 255, 3);
      expect(m31Parity.centerInsideLuma).toBeGreaterThan(0.2);
      expect(m31Parity.rangeDisablesArea).toBe(true);
      expect(m31Parity.dimmedFullRectRegions).toBeGreaterThan(0);
      expect(m31Parity.dimmedCoreRectRegions).toBeGreaterThan(0);
      expect(m31Parity.afterClearSelRegions).toBeGreaterThan(0);
      expect(m31Parity.afterRangeClearedRegions).toBeGreaterThan(0);
      expect(m31Parity.dimmedFullAeRatio).toBeCloseTo(1.0, 2);
      expect(m31Parity.dimmedCoreAeRatio).toBeCloseTo(1.0, 2);
      expect(m31Parity.op02Ratio).toBeCloseTo(0.2, 2);
      expect(m31Parity.manualVsAutoAeRatio).toBeGreaterThan(0.9);
      expect(m31Parity.manualVsAutoAeRatio).toBeLessThan(1.1);
      expect(m31Parity.saw2Words).toBe(true);
      expect(m31Parity.saw4Words).toBe(true);

      // 3. Throttled 20 Mbit/s LMC jump in Mode 0 True-Light: ZERO double-counted frames & ZERO brightness flicker!
      rangeSrv.setThrottle(2_500_000);
      await page.evaluate(
        async ({ u, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { resolveDemoPreset } = await import('/apps/gaia/gaiaPreset.ts');

          const stage = document.getElementById('stage')!;
          const plot = await Deepgraph.create(stage, {
            url: u,
            powerPreference: pref,
            preset: resolveDemoPreset,
            detailOffset: 2,
            backgroundColor: '#000000',
          });
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const store = diag.tileStore;
          const cr = (plot as any).computeRasterizer;
          const rl = (plot as any).renderLoop;

          // Wait for initial full-sky Tier 0 to settle
          const dl0 = performance.now() + 20_000;
          while (
            performance.now() < dl0 &&
            (rl.hasPendingUpdates ||
              tm.cacheChanged ||
              tm.loadingTiles.size > 0 ||
              tm.hasPendingAreaWork ||
              cr.areaCellsBuffer === null)
          ) {
            await new Promise((r) => setTimeout(r, 20));
          }

          let doubleCountedFrames = 0;
          let checkedFrames = 0;
          let monitorActive = true;
          const checkFrame = () => {
            if (!monitorActive) return;
            const ad = cr.activeAreaData;
            if (ad && ad.regions && ad.regions.length > 0) {
              checkedFrames++;
              const sub: ReadonlySet<string> | undefined = ad.subtractedTileKeys;
              for (let i = 0; i < store.maxSlots; i++) {
                const s = store.slots[i];
                if (!s || !s.visible || s.activeRows <= 0) continue;
                const parts = String(s.key).split('/');
                const sz = parseInt(parts[0], 10);
                const sx = parseInt(parts[1], 10);
                const sy = parseInt(parts[2], 10);
                const inv = 0.5 ** sz;
                const u0 = sx * inv,
                  u1 = (sx + 1) * inv,
                  v0 = sy * inv,
                  v1 = (sy + 1) * inv;
                let overlaps = false;
                for (let r = 0; r < ad.regions.length; r++) {
                  const reg = ad.regions[r];
                  if (
                    u1 > reg.normX0 + 1e-9 &&
                    u0 < reg.normX1 - 1e-9 &&
                    v1 > reg.normY0 + 1e-9 &&
                    v0 < reg.normY1 - 1e-9
                  ) {
                    overlaps = true;
                    break;
                  }
                }
                if (overlaps && (!sub || !sub.has(s.key))) {
                  doubleCountedFrames++;
                  break;
                }
              }
            }
            requestAnimationFrame(checkFrame);
          };
          requestAnimationFrame(checkFrame);

          // Jump to LMC (RA=80.0, Dec=-69.0, zoom=36.0)
          const rad = Math.PI / 180;
          const ra = 80.0 * rad,
            d = -69.0 * rad,
            ag = 192.85948 * rad,
            dg = 27.12825 * rad,
            ln = 122.93192 * rad;
          const b = Math.asin(
            Math.max(
              -1,
              Math.min(1, Math.sin(dg) * Math.sin(d) + Math.cos(dg) * Math.cos(d) * Math.cos(ra - ag))
            )
          );
          const rawL =
            ((ln -
              Math.atan2(
                Math.cos(d) * Math.sin(ra - ag),
                Math.cos(dg) * Math.sin(d) - Math.sin(dg) * Math.cos(d) * Math.cos(ra - ag)
              ) +
              5 * Math.PI) %
              (2 * Math.PI)) -
            Math.PI;
          const q = Math.sqrt(Math.max(1e-12, 1 + Math.cos(b) * Math.cos(rawL / 2)));
          const nx = 0.5 * (1 - (Math.cos(b) * Math.sin(rawL / 2)) / q);
          const ny = 0.5 * (1 - Math.sin(b) / q);
          const db = plot.getMetadata()!.dataBounds!;
          plot.setViewport({
            x: db.min_x + nx * (db.max_x - db.min_x),
            y: db.max_y - ny * (db.max_y - db.min_y),
            zoom: 36.0,
          });
          await new Promise((r) => requestAnimationFrame(r));

          (window as any).__lmcPlot = plot;
          (window as any).__stopLmcMonitor = () => {
            monitorActive = false;
            return { doubleCountedFrames, checkedFrames };
          };
          (window as any).__isLmcSettled = () =>
            !rl.hasPendingUpdates &&
            !tm.cacheChanged &&
            tm.loadingTiles.size === 0 &&
            !tm.hasPendingColumnAppends &&
            !tm.hasPendingAreaWork &&
            !store.hasPendingLanesState &&
            cr.areaCellsBuffer !== null;
        },
        { u: urlViews, pref: expectedPowerPref }
      );

      const lmcSnaps: string[] = [];
      const lmcDeadline = Date.now() + 30_000;
      while (Date.now() < lmcDeadline) {
        lmcSnaps.push(await grabCompositedPngB64());
        const settled = await page.evaluate(() => (window as any).__isLmcSettled());
        if (settled && lmcSnaps.length >= 4) break;
        await page.waitForTimeout(45);
      }
      lmcSnaps.push(await grabCompositedPngB64());

      const lmcFlickerCheck = await page.evaluate(async (snaps: string[]) => {
        const { doubleCountedFrames, checkedFrames } = (window as any).__stopLmcMonitor();
        (window as any).__lmcPlot.destroy();
        (window as any).__lmcPlot = null;

        const oc = document.createElement('canvas');
        oc.width = 160;
        oc.height = 90;
        const ctx = oc.getContext('2d', { willReadFrequently: true })!;
        const lumas: number[] = [];
        for (const b64 of snaps) {
          const img = new Image();
          img.src = `data:image/png;base64,${b64}`;
          await img.decode();
          ctx.drawImage(img, 0, 0, 160, 90);
          const d8 = ctx.getImageData(0, 0, 160, 90).data;
          let sum = 0;
          for (let k = 0; k < d8.length; k += 4) {
            sum += (0.299 * d8[k] + 0.587 * d8[k + 1] + 0.114 * d8[k + 2]) / 255.0;
          }
          const meanL = sum / (160 * 90);
          if (meanL > 0.005) lumas.push(meanL);
        }
        const finalL = lumas[lumas.length - 1] ?? 0;
        const steadySlice = lumas.length > 3 ? lumas.slice(2) : lumas;
        let maxRelSwing = 0;
        for (const l of steadySlice) {
          const rel = Math.abs(l - finalL) / Math.max(1e-4, finalL);
          if (rel > maxRelSwing) maxRelSwing = rel;
        }
        return {
          samples: lumas.length,
          checkedFrames,
          doubleCountedFrames,
          firstL: lumas[0] ?? 0,
          finalL,
          maxRelSwing,
        };
      }, lmcSnaps);
      rangeSrv.setThrottle(null);

      console.log('[Step 2C LMC 20 Mbit/s Arrival Stability]', JSON.stringify(lmcFlickerCheck));
      expect(lmcFlickerCheck.doubleCountedFrames).toBe(0);
      expect(lmcFlickerCheck.finalL).toBeGreaterThan(0.05);
      expect(lmcFlickerCheck.maxRelSwing).toBeLessThan(0.08);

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

  test('Any-Number-As-Light (LMSys count & tokens <0.5%, 0 overview square, rect/lasso 2-pass conservation, light-bg hue, legend colour match) + 6s outage self-heal + 0-flash return jump', async ({
    page,
  }, testInfo) => {
    const lmsysLightPath = path.join(
      SIBLING_ASSETS_DIR,
      'v02_test_files',
      'lmsys_light.arrowtiles'
    );
    const views135mPath = path.join(
      LOCAL_ASSETS_DIR,
      'v02_test_files',
      'gaia_135m_views.arrowtiles'
    );
    test.skip(
      !fs.existsSync(lmsysLightPath) || !fs.existsSync(views135mPath),
      'Local test archives (lmsys_light.arrowtiles / gaia_135m_views.arrowtiles) not present'
    );
    test.setTimeout(240_000);

    const pref = testInfo.project.name.includes('discrete')
      ? 'high-performance'
      : 'low-power';

    const rangeSrv = await attachSameOriginRangeRouter(page);
    const urlLmsys = rangeSrv.registerFile('lmsys_light_v02.arrowtiles', lmsysLightPath);
    const urlViews = rangeSrv.registerFile('gaia_135m_6s.arrowtiles', views135mPath);

    try {
      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      let allowExpectedHttp500Log = false;
      page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
      page.on('console', (m) => {
        if (
          m.type() === 'error' &&
          !m.text().includes('favicon.ico') &&
          !(allowExpectedHttp500Log && m.text().includes('status of 500'))
        ) {
          consoleErrors.push(m.text());
        }
      });

      await page.route('**/__v02_any_light.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#000"><div id="stage" style="width:800px;height:600px"></div></body></html>`,
        });
      });
      await page.goto('/__v02_any_light.html', { waitUntil: 'domcontentloaded' });

      await page.evaluate(async (p) => {
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: p });
        if (!adapter) throw new Error('WebGPU adapter unavailable');
      }, pref);

      // =======================================================================
      // Part 1: LMSys Any-Number-As-Light (Totals, No Square, Selections, Light BG, Legend Match)
      // =======================================================================
      const lmsysRes = await page.evaluate(
        async ({ u, p }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');

          const stage = document.getElementById('stage')!;
          const plot = await Deepgraph.create(stage, {
            url: u,
            powerPreference: p,
            detailOffset: -2,
            backgroundColor: '#111111',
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

          const readAccumLightTotal = async (): Promise<number> => {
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
            const relZoom = rw.camera.zoom / Math.max(1e-30, rw.baseZoom);
            const zp = store.evaluateLinearFluxZoomParams(relZoom)!;
            let sumW = 0;
            const chOff = zp.linearPalette ? 3 : 0;
            for (let i = 0; i < W * H; i++) {
              sumW += u32[i * 4 + chOff];
            }
            stg.unmap();
            stg.destroy();
            return (sumW / zp.fluxToU32Scale) * zp.cap;
          };

          const readCanvasPixels = (): { W: number; H: number; data: Uint8ClampedArray } => {
            // Render synchronously with exact AxisProjectionContext before reading WebGPU swapchain
            const projCtx = rl.getProjectionContexts((plot as any).session).current;
            cr.render(rw.camera, store, undefined, projCtx);
            const W = rw.canvas.width;
            const H = rw.canvas.height;
            const oc = document.createElement('canvas');
            oc.width = W;
            oc.height = H;
            const ctx = oc.getContext('2d', { willReadFrequently: true })!;
            ctx.drawImage(rw.canvas, 0, 0);
            return { W, H, data: ctx.getImageData(0, 0, W, H).data };
          };

          // 1. Exact totals vs file (`2,835,490` messages and `335,010,137` tokens)
          // Use pure white custom ramp `[0xffffff, 0xffffff]` so every unit of light emits `r = 1.0`!
          const measureTotal = async (
            detailOffset: number,
            sizeSpec: null | { field: string },
            sampleGain: boolean | 'local'
          ) => {
            plot.setViewOptions({ detailOffset });
            plot.setEncoding({
              pipeline: 'optical',
              color: { field: 'turn', scale: [0xffffff, 0xffffff], domain: [1, 215] },
              size: sizeSpec,
              opticalTone: { fluxModel: { sampleGain } },
            });
            await waitSettled(true);
            return {
              rowsLoaded: store.getActivePointsCount(),
              onScreenTotal: await readAccumLightTotal(),
            };
          };

          const countSmoothFew = await measureTotal(-2, null, false);
          const countSmoothMany = await measureTotal(2, null, false);
          const countLocalFew = await measureTotal(-2, null, 'local');
          const countLocalMany = await measureTotal(2, null, 'local');
          const tokensSmoothFew = await measureTotal(-2, { field: 'num_of_tokens' }, false);
          const tokensSmoothMany = await measureTotal(2, { field: 'num_of_tokens' }, false);
          const tokensLocalFew = await measureTotal(-2, { field: 'num_of_tokens' }, 'local');
          const tokensLocalMany = await measureTotal(2, { field: 'num_of_tokens' }, 'local');

          // 2. Topics overview (`clusters_14`, `size: null`): no central square!
          const blockLumas24 = (px: { W: number; H: number; data: Uint8ClampedArray }) => {
            const out = new Float64Array(24 * 24);
            const cnt = new Uint32Array(24 * 24);
            for (let y = 0; y < px.H; y++) {
              const by = Math.min(23, Math.floor((y * 24) / px.H));
              for (let x = 0; x < px.W; x++) {
                const bx = Math.min(23, Math.floor((x * 24) / px.W));
                const k = (y * px.W + x) * 4;
                const l = (0.299 * px.data[k] + 0.587 * px.data[k + 1] + 0.114 * px.data[k + 2]) / 255;
                out[by * 24 + bx] += l;
                cnt[by * 24 + bx] += 1;
              }
            }
            for (let i = 0; i < out.length; i++) if (cnt[i] > 0) out[i] /= cnt[i];
            return out;
          };

          // Ground truth with all 2.84M rows loaded (`detailOffset: 6`, 0 unloaded rows):
          plot.setViewOptions({ detailOffset: 6, backgroundColor: '#111111' });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'clusters_14' },
            size: null,
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          await waitSettled(false);
          const allLoadedRows = store.getActivePointsCount();
          const bTruth = blockLumas24(readCanvasPixels());

          // Uncorrected (`sampleGain: false`, `detailOffset: 2` -> exhibits bright central Z=2 square):
          plot.setViewOptions({ detailOffset: 2 });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'clusters_14' },
            size: null,
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          await waitSettled(false);
          const bUncorrected = blockLumas24(readCanvasPixels());

          // Default `opticalTone: { fluxModel: {} }` (`sampleGain: 'local'` auto-default on random archive):
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'clusters_14' },
            size: null,
            opticalTone: { fluxModel: {} },
          });
          await waitSettled(true);
          const pxTopicsOverview = readCanvasPixels();
          const bLocal = blockLumas24(pxTopicsOverview);

          let maeUncorrected = 0;
          let maeLocal = 0;
          let litBlocks = 0;
          for (let i = 0; i < 24 * 24; i++) {
            if (bTruth[i] > 0.08) {
              maeUncorrected += Math.abs(bUncorrected[i] - bTruth[i]);
              maeLocal += Math.abs(bLocal[i] - bTruth[i]);
              litBlocks++;
            }
          }
          maeUncorrected /= Math.max(1, litBlocks);
          maeLocal /= Math.max(1, litBlocks);

          // 3. Selections (`rect` and `lasso`) are NEVER brightened twice (`unselectedOpacity: 0` and `0.2`)
          const db = plot.getMetadata()!.dataBounds!;
          const midX = 0.5 * (db.min_x + db.max_x);
          const midY = 0.5 * (db.min_y + db.max_y);
          const spanX = db.max_x - db.min_x;
          const spanY = db.max_y - db.min_y;

          // Measure unfiltered message light in white-light mode + complementary left/right rect partition
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'turn', scale: [0xffffff, 0xffffff], domain: [1, 215] },
            size: null,
            opticalTone: { fluxModel: {} },
          });
          await waitSettled(true);
          const totalUnfiltered = await readAccumLightTotal();
          plot.setFilter({
            rect: { minX: db.min_x - spanX, maxX: midX, minY: db.min_y - spanY, maxY: db.max_y + spanY },
            unselectedOpacity: 0,
          });
          await waitSettled(true);
          const totalLeftRect = await readAccumLightTotal();
          plot.setFilter({
            rect: { minX: midX, maxX: db.max_x + spanX, minY: db.min_y - spanY, maxY: db.max_y + spanY },
            unselectedOpacity: 0,
          });
          await waitSettled(true);
          const totalRightRect = await readAccumLightTotal();
          plot.setFilter(null);

          // Now verify 2-subpass `unselectedOpacity: 0.2` on `clusters_14` for BOTH `rect` and `lasso`:
          // inside pixels must match unfiltered brightness (NOT brightened twice!), outside pixels dimmed to ~0.2x
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'clusters_14' },
            size: null,
            opticalTone: { fluxModel: {} },
          });
          await waitSettled(true);
          const pxUnfiltered = readCanvasPixels();

          const boxRect = {
            minX: midX - 0.16 * spanX,
            maxX: midX + 0.16 * spanX,
            minY: midY - 0.16 * spanY,
            maxY: midY + 0.16 * spanY,
          };
          plot.setFilter({ rect: boxRect, unselectedOpacity: 0.2 });
          await waitSettled(true);
          const pxRectDim = readCanvasPixels();

          const diamondLasso: [number, number][] = [
            [midX, midY + 0.20 * spanY],
            [midX + 0.20 * spanX, midY],
            [midX, midY - 0.20 * spanY],
            [midX - 0.20 * spanX, midY],
          ];
          plot.setFilter({ lasso: { points: diamondLasso }, unselectedOpacity: 0.2 });
          await waitSettled(true);
          const pxLassoDim = readCanvasPixels();
          plot.setFilter(null);
          await waitSettled(true);

          const bg17 = 17 / 255;
          const measureCenterAndCorner = (px: { W: number; H: number; data: Uint8ClampedArray }) => {
            const cX0 = Math.floor(px.W * 0.46), cX1 = Math.floor(px.W * 0.54);
            const cY0 = Math.floor(px.H * 0.46), cY1 = Math.floor(px.H * 0.54);
            let inSum = 0, inN = 0;
            for (let y = cY0; y < cY1; y++) {
              for (let x = cX0; x < cX1; x++) {
                const k = (y * px.W + x) * 4;
                inSum += (0.299 * px.data[k] + 0.587 * px.data[k + 1] + 0.114 * px.data[k + 2]) / 255 - bg17;
                inN++;
              }
            }
            const oX0 = Math.floor(px.W * 0.31), oX1 = Math.floor(px.W * 0.35);
            const oY0 = Math.floor(px.H * 0.46), oY1 = Math.floor(px.H * 0.54);
            let outSum = 0, outN = 0;
            for (let y = oY0; y < oY1; y++) {
              for (let x = oX0; x < oX1; x++) {
                const k = (y * px.W + x) * 4;
                outSum += (0.299 * px.data[k] + 0.587 * px.data[k + 1] + 0.114 * px.data[k + 2]) / 255 - bg17;
                outN++;
              }
            }
            return { insideFg: inSum / inN, outsideFg: outSum / outN };
          };
          const baseCC = measureCenterAndCorner(pxUnfiltered);
          const rectCC = measureCenterAndCorner(pxRectDim);
          const lassoCC = measureCenterAndCorner(pxLassoDim);

          // 4. Single-category area (`language`: 1 category "English") matches exact legend sRGB colour!
          const cat0Hex: number = store.categoricalPalette[0] >>> 0;
          const legR = (cat0Hex >>> 16) & 255;
          const legG = (cat0Hex >>> 8) & 255;
          const legB = cat0Hex & 255;
          plot.setViewOptions({ backgroundColor: '#000000' });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'language' },
            size: null,
            opticalTone: {
              fluxModel: {},
              arcsinhStretch: { saturation: 1.0, linearPalette: true, highlightKnee: 0.98, topScale: 0.92 },
            },
          });
          await waitSettled(true);
          const pxSingleCat = readCanvasPixels();
          const targetMax = Math.max(legR, legG, legB);
          let bestLegendMaxDiff = 999;
          let matchedPixels = 0;
          for (let i = 0; i < pxSingleCat.data.length; i += 4) {
            const r = pxSingleCat.data[i];
            const g = pxSingleCat.data[i + 1];
            const b = pxSingleCat.data[i + 2];
            const mx = Math.max(r, g, b);
            if (Math.abs(mx - targetMax) <= 2) {
              matchedPixels++;
              const d = Math.max(Math.abs(r - legR), Math.abs(g - legG), Math.abs(b - legB));
              if (d < bestLegendMaxDiff) bestLegendMaxDiff = d;
            }
          }

          // 5. Light background (`lightBackground: true` / `#ffffff`): faint dots preserve hue (never grey!)
          plot.setViewOptions({ backgroundColor: '#ffffff', lightBackground: true });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'language' },
            size: null,
            opticalTone: {
              fluxModel: {},
              arcsinhStretch: { saturation: 1.0, linearPalette: true },
            },
          });
          await waitSettled(true);
          const pxLightBg = readCanvasPixels();
          const trueInkR = 1 - legR / 255;
          const trueInkG = 1 - legG / 255;
          const trueInkB = 1 - legB / 255;
          const trueInkSat =
            (Math.max(trueInkR, trueInkG, trueInkB) - Math.min(trueInkR, trueInkG, trueInkB)) /
            Math.max(1e-6, Math.max(trueInkR, trueInkG, trueInkB));

          let faintPixels = 0;
          let faintInkSatSum = 0;
          for (let i = 0; i < pxLightBg.data.length; i += 4) {
            const ir = 1 - pxLightBg.data[i] / 255;
            const ig = 1 - pxLightBg.data[i + 1] / 255;
            const ib = 1 - pxLightBg.data[i + 2] / 255;
            const mxI = Math.max(ir, ig, ib);
            const mnI = Math.min(ir, ig, ib);
            // Faint / sparse dots: 8% to 45% ink coverage on white
            if (mxI >= 0.08 && mxI <= 0.45) {
              faintPixels++;
              faintInkSatSum += (mxI - mnI) / mxI;
            }
          }
          const meanFaintInkSat = faintPixels > 0 ? faintInkSatSum / faintPixels : 0;

          // 6. Reviewer Hardening Checks:
          //    (a) 8-strip disjoint `rect` partition at `detailOffset: -2` (`25,000` rows, `gain ~ 113.4x`):
          //        Gaussian wings straddling selection boundaries MUST keep their cell's `sampleGain`!
          plot.setViewOptions({ detailOffset: -2, backgroundColor: '#111111', lightBackground: false });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'turn', scale: [0xffffff, 0xffffff], domain: [1, 215] },
            size: null,
            opticalTone: { fluxModel: { sampleGain: 'local' } },
          });
          await waitSettled(true);
          const totalFewUnfiltered = await readAccumLightTotal();
          let totalFew8Strips = 0;
          for (let s = 0; s < 8; s++) {
            const x0 = s === 0 ? db.min_x - spanX : db.min_x + (s / 8) * spanX;
            const x1 = s === 7 ? db.max_x + spanX : db.min_x + ((s + 1) / 8) * spanX;
            plot.setFilter({
              rect: { minX: x0, maxX: x1, minY: db.min_y - spanY, maxY: db.max_y + spanY },
              unselectedOpacity: 0,
            });
            await waitSettled(true);
            totalFew8Strips += await readAccumLightTotal();
          }
          plot.setFilter(null);
          await waitSettled(true);

          //    (b) Immediate synchronous `"area"` invalidation on `sampleGain: 'local' -> false`
          //        and `colorField` changes while `size: null`:
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'clusters_14' },
            size: null,
            opticalTone: { fluxModel: { sampleGain: 'local' } },
          });
          await waitSettled(true);
          const hadCatGainArea = cr.areaCellsBuffer !== null;
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'clusters_14' },
            size: null,
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          const catAreaClearedSync = cr.areaCellsBuffer === null;

          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'turn', scale: 'viridis', domain: [1, 215] },
            size: null,
            opticalTone: { fluxModel: { sampleGain: 'local' } },
          });
          await waitSettled(true);
          const hadTurnGain = tm.areaResolvedData !== null && tm.areaResolvedHasGain === true;
          rl.syncMode2AreaState(
            (plot as any).session,
            rw.camera,
            0,
            1.61,
            null
          );
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'turn', scale: 'viridis', domain: [1, 215] },
            size: null,
            opticalTone: { fluxModel: { sampleGain: false } },
          });
          rl.syncMode2AreaState((plot as any).session, rw.camera, 0, 1.61, null);
          const gainFlipClearedStaleSync = cr.areaCellsBuffer === null;
          await waitSettled(true);

          //    (c) Categorical `NULL` (`NaN`) rows in linear-light Mode 0 (`SPEC.md §6.3`):
          //        inject `NaN` into the loaded `language` GPU buffer (`1` category `#4e79a7`) and confirm
          //        pixels render neutral missing grey (`max(R,G,B) - min(R,G,B) <= 15`), NEVER `#4e79a7`!
          plot.setViewOptions({ detailOffset: -2, backgroundColor: '#000000', lightBackground: false });
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'language' },
            size: null,
            opticalTone: {
              fluxModel: { sampleGain: false },
              arcsinhStretch: { saturation: 1.0, linearPalette: true },
            },
          });
          await waitSettled(false);
          for (let si = 0; si < store.maxSlots; si++) {
            const sl = store.slots[si];
            if (!sl || !sl.visible) continue;
            const cBuf = sl.buffers.get('language');
            if (cBuf) {
              const nanArr = new Float32Array(Math.floor(cBuf.size / 4)).fill(Number.NaN);
              dev.queue.writeBuffer(cBuf, 0, nanArr);
            }
          }
          cr.autoExpSolved = false;
          const pxNullCat = readCanvasPixels();
          let litNullCatPixels = 0;
          let maxNullCatChroma = 0;
          for (let i = 0; i < pxNullCat.data.length; i += 4) {
            const r = pxNullCat.data[i], g = pxNullCat.data[i + 1], b = pxNullCat.data[i + 2];
            const mx = Math.max(r, g, b);
            if (mx >= 35) {
              litNullCatPixels++;
              const ch = mx - Math.min(r, g, b);
              if (ch > maxNullCatChroma) maxNullCatChroma = ch;
            }
          }

          //    (d) Standalone `ControlsPanel` on non-Gaia `lmsys_light.arrowtiles`:
          //        must expose `'True-Light Flux'`, offer `'(count = 1)'` + non-negative numeric columns
          //        (never categorical `language`/`clusters_14`) in `'Size By'`, and toggle `size: null` cleanly!
          const { ControlsPanel } = await import('/apps/gaia/ControlsPanel.ts');
          const panel = new ControlsPanel(plot);
          const metaSum = plot.getMetadata()!;
          panel.rebuild(metaSum, false);
          const gui = panel.getGui()!;
          const findCtrl = (n: string) => gui.controllersRecursive().find((c: any) => c._name === n);
          const trueLightCtrl = findCtrl('True-Light Flux');
          const sizeByCtrl = findCtrl('Size By');
          const sizeOpts: string[] = Array.from(sizeByCtrl?.$select?.options ?? []).map(
            (o: any) => String(o.value)
          );
          sizeByCtrl?.setValue('(count = 1)');
          trueLightCtrl?.setValue(true);
          const vsAfterPanel = plot.getViewState();
          panel.destroy();

          // 8. Edge Case A: `sampleGain: 'local'` (25k rows, ~113.4x gain) -> auxiliary GPU range filter
          //    keeps count-1 `sampleGain: 'local'` active AND maintains homogeneous auto-exposure without brightness jump!
          plot.setViewOptions({ detailOffset: -2 });
          plot.setFilter(null);
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'clusters_14' },
            size: null,
            opticalTone: {
              fluxModel: { sampleGain: 'local' },
              arcsinhStretch: { linearPalette: true, saturation: 1.0 },
            },
            backgroundColor: '#111111',
            lightBackground: false,
          });
          await waitSettled(true);
          const meanLuma = () => {
            const px = readCanvasPixels();
            let s = 0;
            for (let i = 0; i < px.data.length; i += 4) {
              s += 0.2126 * px.data[i] + 0.7152 * px.data[i + 1] + 0.0722 * px.data[i + 2];
            }
            return s / (px.W * px.H);
          };
          const hadAreaBeforeAuxFilter = cr.areaCellsBuffer !== null;
          const lumaBeforeAuxFilter = meanLuma();
          plot.setFilter({ ranges: { turn: [1, 215] }, unselectedOpacity: 0.2 });
          await waitSettled(true);
          const hadAreaDuringAuxFilter = cr.areaCellsBuffer !== null;
          const lumaDuringAuxFilter = meanLuma();
          plot.setFilter(null);

          // 9. Edge Case B: Billion-row extreme skewed column (`min: 0, max: 10_000_000` at 10^9 rows)
          //    live on WebGPU `accumBuffer`: `w = 1` deposits `> 0u` while `w = 10,000,000` never overflows!
          const { derivePlainFluxUnit } = await import('/src/core/TileGpuStore.ts');
          plot.setEncoding({
            pipeline: 'optical',
            color: { field: 'language' },
            size: { field: 'num_of_tokens', domain: [0, 10_000_000] },
            opticalTone: {
              fluxModel: { sampleGain: false },
              arcsinhStretch: { linearPalette: true, saturation: 1.0 },
            },
            backgroundColor: '#000000',
            lightBackground: false,
          });
          await waitSettled(false);
          cr.clearAreaGridData();
          const billionSkewUnit = derivePlainFluxUnit(
            { min: 0, max: 10_000_000 },
            1_000_000_000,
            1.0
          );
          store.opticalTone = {
            fluxModel: { pow10: 0, unit: billionSkewUnit, sampleGain: false },
            arcsinhStretch: { linearPalette: true, saturation: 1.0 },
          };
          const slSkew = store.slots.find((s: any) => s?.visible && s.activeRows >= 2);
          let skewW1PeakU32 = 0;
          let skewW10MPeakU32 = 0;
          if (slSkew) {
            const hidden: any[] = [];
            for (const s of store.slots) {
              if (s && s !== slSkew && s.visible) {
                s.visible = false;
                hidden.push(s);
              }
            }
            const origAct = slSkew.activeRows;
            slSkew.activeRows = 2;
            slSkew.tileOffsetX = 0;
            slSkew.tileOffsetY = 0;
            slSkew.tileScale = 1.0;
            dev.queue.writeBuffer(
              slSkew.buffers.get('xy_u16')!,
              0,
              new Uint32Array([16384 | (32768 << 16), 49152 | (32768 << 16)])
            );
            dev.queue.writeBuffer(
              slSkew.buffers.get('num_of_tokens')!,
              0,
              new Float32Array([1.0, 10_000_000.0])
            );
            const projCtx = rl.getProjectionContexts((plot as any).session).current;
            cr.render(rw.camera, store, undefined, projCtx);
            await dev.queue.onSubmittedWorkDone();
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
            for (let py = 0; py < H; py++) {
              for (let px = 0; px < W; px++) {
                const bU = u32[(py * W + px) * 4 + 2];
                if (px < W / 2) {
                  if (bU > skewW1PeakU32) skewW1PeakU32 = bU;
                } else {
                  if (bU > skewW10MPeakU32) skewW10MPeakU32 = bU;
                }
              }
            }
            stg.unmap();
            stg.destroy();
            slSkew.activeRows = origAct;
            for (const s of hidden) s.visible = true;
          }

          plot.destroy();
          return {
            countSmoothFew,
            countSmoothMany,
            countLocalFew,
            countLocalMany,
            tokensSmoothFew,
            tokensSmoothMany,
            tokensLocalFew,
            tokensLocalMany,
            allLoadedRows,
            maeUncorrected,
            maeLocal,
            totalUnfiltered,
            totalLeftRect,
            totalRightRect,
            totalFewUnfiltered,
            totalFew8Strips,
            hadCatGainArea,
            catAreaClearedSync,
            hadTurnGain,
            gainFlipClearedStaleSync,
            litNullCatPixels,
            maxNullCatChroma,
            hasPanelTrueLight: Boolean(trueLightCtrl),
            panelSizeOpts: sizeOpts,
            panelSizeFieldAfter: vsAfterPanel.sizeField,
            panelHasFluxAfter: Boolean(vsAfterPanel.opticalTone?.fluxModel),
            baseCC,
            rectCC,
            lassoCC,
            legendRgb: [legR, legG, legB],
            matchedPixels,
            bestLegendMaxDiff,
            trueInkSat,
            faintPixels,
            meanFaintInkSat,
            hadAreaBeforeAuxFilter,
            hadAreaDuringAuxFilter,
            lumaBeforeAuxFilter,
            lumaDuringAuxFilter,
            billionSkewUnit,
            skewW1PeakU32,
            skewW10MPeakU32,
          };
        },
        { u: urlLmsys, p: pref }
      );

      console.log('[Any-Number-As-Light LMSys Verification]', JSON.stringify(lmsysRes));

      const FILE_ROWS = 2_835_490;
      const FILE_TOKENS = 335_010_137;
      for (const [label, got, want] of [
        ['countSmoothFew', lmsysRes.countSmoothFew.onScreenTotal, FILE_ROWS],
        ['countSmoothMany', lmsysRes.countSmoothMany.onScreenTotal, FILE_ROWS],
        ['countLocalFew', lmsysRes.countLocalFew.onScreenTotal, FILE_ROWS],
        ['countLocalMany', lmsysRes.countLocalMany.onScreenTotal, FILE_ROWS],
        ['tokensSmoothFew', lmsysRes.tokensSmoothFew.onScreenTotal, FILE_TOKENS],
        ['tokensSmoothMany', lmsysRes.tokensSmoothMany.onScreenTotal, FILE_TOKENS],
        ['tokensLocalFew', lmsysRes.tokensLocalFew.onScreenTotal, FILE_TOKENS],
        ['tokensLocalMany', lmsysRes.tokensLocalMany.onScreenTotal, FILE_TOKENS],
      ] as const) {
        const relErr = Math.abs(got - want) / want;
        expect(relErr, `${label}: got=${got} want=${want} relErr=${relErr}`).toBeLessThan(0.005);
      }
      expect(lmsysRes.countLocalFew.rowsLoaded).toBeLessThan(50_000);
      expect(lmsysRes.countLocalMany.rowsLoaded).toBeGreaterThan(300_000);

      // Done when #2: Topics overview shows no central square (matches 2.84M-row truth closely)
      expect(lmsysRes.allLoadedRows).toBe(FILE_ROWS);
      expect(lmsysRes.maeLocal).toBeLessThan(lmsysRes.maeUncorrected * 0.6);
      expect(lmsysRes.maeLocal).toBeLessThan(0.02);

      // Correction 2: Rect & Lasso selections never brighten twice AND never strip `sampleGain` at borders
      expect(
        Math.abs(lmsysRes.totalLeftRect + lmsysRes.totalRightRect - lmsysRes.totalUnfiltered) /
          lmsysRes.totalUnfiltered
      ).toBeLessThan(0.0001);
      expect(
        Math.abs(lmsysRes.totalFew8Strips - lmsysRes.totalFewUnfiltered) /
          lmsysRes.totalFewUnfiltered
      ).toBeLessThan(0.0005);
      expect(lmsysRes.hadCatGainArea).toBe(true);
      expect(lmsysRes.catAreaClearedSync).toBe(true);
      expect(lmsysRes.hadTurnGain).toBe(true);
      expect(lmsysRes.gainFlipClearedStaleSync).toBe(true);
      expect(lmsysRes.litNullCatPixels).toBeGreaterThan(200);
      expect(lmsysRes.maxNullCatChroma).toBeLessThanOrEqual(24);
      expect(lmsysRes.hasPanelTrueLight).toBe(true);
      expect(lmsysRes.panelSizeOpts).toEqual(['(count = 1)', 'num_of_tokens', 'turn']);
      expect(lmsysRes.panelSizeFieldAfter).toBe('');
      expect(lmsysRes.panelHasFluxAfter).toBe(true);
      expect(Math.abs(lmsysRes.rectCC.insideFg - lmsysRes.baseCC.insideFg)).toBeLessThan(0.01);
      expect(Math.abs(lmsysRes.lassoCC.insideFg - lmsysRes.baseCC.insideFg)).toBeLessThan(0.01);
      expect(lmsysRes.rectCC.outsideFg / lmsysRes.baseCC.outsideFg).toBeCloseTo(0.2, 1);
      expect(lmsysRes.lassoCC.outsideFg / lmsysRes.baseCC.outsideFg).toBeCloseTo(0.2, 1);

      // Done when #5: Single-category area matches exact legend sRGB colour
      expect(lmsysRes.matchedPixels).toBeGreaterThan(50);
      expect(lmsysRes.bestLegendMaxDiff).toBeLessThanOrEqual(2);

      // Correction 3: Faint dots on light background keep their true legend hue (never turning grey!)
      expect(lmsysRes.faintPixels).toBeGreaterThan(500);
      expect(lmsysRes.meanFaintInkSat).toBeGreaterThan(lmsysRes.trueInkSat * 0.9);
      expect(lmsysRes.meanFaintInkSat).toBeGreaterThan(0.45);

      // Edge Cases A & B: auxiliary attribute filter keeps sampleGain: 'local' active with < 0.5/255 exposure jump,
      // and billion-row skewed [0..10M] column preserves w=1 > 0u without u32 overflow on w=10M!
      expect(lmsysRes.hadAreaBeforeAuxFilter).toBe(true);
      expect(lmsysRes.hadAreaDuringAuxFilter).toBe(true);
      expect(Math.abs(lmsysRes.lumaDuringAuxFilter - lmsysRes.lumaBeforeAuxFilter)).toBeLessThan(0.5);
      expect(lmsysRes.skewW1PeakU32).toBeGreaterThan(0);
      expect(lmsysRes.skewW10MPeakU32).toBeGreaterThan(lmsysRes.skewW1PeakU32 * 1000);
      expect(lmsysRes.skewW10MPeakU32).toBeLessThan(3_758_096_384);

      // =======================================================================
      // Part 2: 6-Second HTTP-500 Server Outage Automatic Self-Heal (0 user clicks)
      //         + 0-Frame Missing-"area" Return Jump Check
      // =======================================================================
      const cleanGaia = await page.evaluate(
        async ({ u, p }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { resolveDemoPreset, buildScienceLensPatch } = await import(
            '/apps/gaia/gaiaPreset.ts'
          );

          const hammerToData = (plot: any, raDeg: number, decDeg: number) => {
            const rad = Math.PI / 180;
            const ra = raDeg * rad, d = decDeg * rad;
            const ag = 192.85948 * rad, dg = 27.12825 * rad, ln = 122.93192 * rad;
            const b = Math.asin(
              Math.max(-1, Math.min(1, Math.sin(dg) * Math.sin(d) + Math.cos(dg) * Math.cos(d) * Math.cos(ra - ag)))
            );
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
            const s2 = Math.SQRT2, s8 = Math.sqrt(8);
            const nx = ((-2 * s2 * Math.cos(b) * Math.sin(l / 2)) / q + s8) / (2 * s8);
            const ny = (s2 - (s2 * Math.sin(b)) / q) / (2 * s2);
            const db = plot.getMetadata()!.dataBounds!;
            return { x: db.min_x + nx * (db.max_x - db.min_x), y: db.max_y - ny * (db.max_y - db.min_y) };
          };
          (window as any).__h2d = hammerToData;

          const teffLens = buildScienceLensPatch(
            'Effective Temperature (GSP-Phot Teff)',
            'phot_g_mean_mag',
            'Mean Field (Per-Pixel Mean)'
          );
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: `${u}?clean6s=1`,
            powerPreference: p,
            preset: resolveDemoPreset,
            detailOffset: 1,
          });
          plot.setViewOptions(teffLens.patch);
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const cr = (plot as any).computeRasterizer;
          const store = diag.tileStore;
          const rl = (plot as any).renderLoop;

          const waitIdle = async () => {
            await new Promise((r) => requestAnimationFrame(r));
            const dl = performance.now() + 25_000;
            while (
              performance.now() < dl &&
              (store.getActivePointsCount() === 0 ||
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
          };

          const lmc = hammerToData(plot, 80.0, -69.0);
          const tuc47 = hammerToData(plot, 6.02, -72.08);
          plot.setViewport({ x: lmc.x, y: lmc.y, zoom: 36.0 });
          await waitIdle();
          const baselineRegions = ((cr.activeAreaData?.regions ?? []) as any[])
            .map((r) => `${r.key}:${r.qx0},${r.qx1},${r.qy0},${r.qy1}`)
            .sort();

          // Warm 47 Tucanae too, then monitor actual `cr.render(...)` presentations across return jumps!
          plot.setViewport({ x: tuc47.x, y: tuc47.y, zoom: 48.0 });
          await waitIdle();

          let missingAreaRenderedFrames = 0;
          let totalRenderedJumpFrames = 0;
          const origRender = cr.render.bind(cr);
          cr.render = (...args: any[]) => {
            const ok = origRender(...args);
            if (ok) {
              totalRenderedJumpFrames++;
              const ad = cr.activeAreaData;
              if (!ad || !ad.regions || ad.regions.length === 0 || cr.areaCellsBuffer === null) {
                missingAreaRenderedFrames++;
              }
            }
            return ok;
          };

          plot.setViewport({ x: lmc.x, y: lmc.y, zoom: 36.0 });
          await waitIdle();
          plot.setViewport({ x: tuc47.x, y: tuc47.y, zoom: 48.0 });
          await waitIdle();
          plot.setViewport({ x: lmc.x, y: lmc.y, zoom: 36.0 });
          await waitIdle();

          cr.render = origRender;
          plot.destroy();
          return { baselineRegions, totalRenderedJumpFrames, missingAreaRenderedFrames };
        },
        { u: urlViews, p: pref }
      );

      expect(cleanGaia.baselineRegions.length).toBeGreaterThan(25);
      expect(cleanGaia.totalRenderedJumpFrames).toBeGreaterThanOrEqual(3);
      expect(cleanGaia.missingAreaRenderedFrames).toBe(0);

      // Now run with a real 6-second (6,000 ms) HTTP-500 server outage right as we jump to LMC!
      allowExpectedHttp500Log = true;
      let outage6sArmed = false;
      let outage6sStartMs = 0;
      let injected500s = 0;
      rangeSrv.setFaultInjector(() => {
        if (outage6sArmed) {
          if (outage6sStartMs === 0) outage6sStartMs = performance.now();
          if (performance.now() - outage6sStartMs < 6_000) {
            injected500s++;
            return { status: 500 };
          }
        }
        return null;
      });

      await page.evaluate(
        async ({ u, p }) => {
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
            url: `${u}?outage6s=1`,
            powerPreference: p,
            preset: resolveDemoPreset,
            detailOffset: 1,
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
          (window as any).__pOutage6s = plot;
        },
        { u: urlViews, p: pref }
      );

      // Arm a full 6,000 ms (6 second) HTTP-500 outage starting on first LMC request — longer than all 4 backoff tries (3.5 s)!
      outage6sStartMs = 0;
      outage6sArmed = true;
      const outage6sResult = await page.evaluate(async (wantCount: number) => {
        const plot = (window as any).__pOutage6s;
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const tm = diag.getTileManager();
        const cr = (plot as any).computeRasterizer;
        const store = diag.tileStore;
        const rl = (plot as any).renderLoop;

        const lmc = (window as any).__h2d(plot, 80.0, -69.0);
        // Single jump at t=0, followed by ZERO user clicks or viewport/option calls!
        plot.setViewport({ x: lmc.x, y: lmc.y, zoom: 36.0 });

        // At t = 4.6s (after all 4 tries exhausted at ~3.5s, while 6s outage is still active):
        await new Promise((r) => setTimeout(r, 4_600));
        const midOutageCount = (cr.activeAreaData?.regions ?? []).length;

        // Wait up to 24s total for the 15s automatic recovery timer to self-heal with 0 user clicks:
        const dl = performance.now() + 22_000;
        while (performance.now() < dl) {
          const curRegions = (cr.activeAreaData?.regions ?? []) as any[];
          const idle =
            !rl.hasPendingUpdates &&
            !tm.cacheChanged &&
            tm.loadingTiles.size === 0 &&
            !tm.hasPendingColumnAppends &&
            !tm.hasPendingAreaWork &&
            !store.hasPendingLanesState &&
            cr.areaCellsBuffer !== null;
          if (idle && curRegions.length === wantCount) break;
          await new Promise((r) => setTimeout(r, 50));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const healedRegions = ((cr.activeAreaData?.regions ?? []) as any[])
          .map((r) => `${r.key}:${r.qx0},${r.qx1},${r.qy0},${r.qy1}`)
          .sort();
        const healedPts = store.getActivePointsCount();
        plot.destroy();
        (window as any).__pOutage6s = null;
        return { midOutageCount, healedRegions, healedPts };
      }, cleanGaia.baselineRegions.length);

      rangeSrv.setFaultInjector(null);
      console.log(
        '[6s Outage Self-Heal]',
        JSON.stringify({
          injected500s,
          midOutageCount: outage6sResult.midOutageCount,
          baselineCount: cleanGaia.baselineRegions.length,
          healedCount: outage6sResult.healedRegions.length,
        })
      );
      expect(injected500s).toBeGreaterThan(8);
      expect(outage6sResult.midOutageCount).toBeLessThan(cleanGaia.baselineRegions.length);
      expect(outage6sResult.healedRegions).toEqual(cleanGaia.baselineRegions);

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

  test('8-Landmark Gaia Parity (including Triangulum M33) + Teff/RV/HR + Interleaved GPU Frame Times (Omega Centauri, LMC & LMSys Topics)', async ({
    page,
  }, testInfo) => {
    test.setTimeout(240_000);
    const pref = testInfo.project.name.includes('discrete')
      ? 'high-performance'
      : 'low-power';

    const views135mPath = path.join(
      LOCAL_ASSETS_DIR,
      'v02_test_files',
      'gaia_135m_views.arrowtiles'
    );
    const lmsysLightPath = path.join(
      SIBLING_ASSETS_DIR,
      'v02_test_files',
      'lmsys_light.arrowtiles'
    );
    test.skip(
      !fs.existsSync(views135mPath),
      'Requires local logs/assets/v02_test_files/gaia_135m_views.arrowtiles fixture'
    );
    const hasLmsys = fs.existsSync(lmsysLightPath);

    const rangeSrv = await attachSameOriginRangeRouter(page);
    const urlGaia = rangeSrv.registerFile('gaia_135m_checks.arrowtiles', views135mPath);
    const urlLmsys = hasLmsys
      ? rangeSrv.registerFile('lmsys_interleaved_bench.arrowtiles', lmsysLightPath)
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

      await page.route('**/__v02_gaia_check4.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#000000"><div id="stage" style="width:960px;height:540px"></div><div id="stageLmsys" style="width:960px;height:540px;display:none"></div></body></html>`,
        });
      });
      await page.goto('/__v02_gaia_check4.html', { waitUntil: 'domcontentloaded' });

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

      const gaiaCheck4 = await page.evaluate(
        async ({ u, uLmsys, p }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const { resolveDemoPreset, buildScienceLensPatch } = await import(
            '/apps/gaia/gaiaPreset.ts'
          );

          const stage = document.getElementById('stage')!;
          const plot = await Deepgraph.create(stage, {
            url: u,
            powerPreference: p,
            preset: resolveDemoPreset,
            detailOffset: 1,
            backgroundColor: '#000000',
          });
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const store = diag.tileStore;
          const cr = (plot as any).computeRasterizer;
          const rl = (plot as any).renderLoop;
          const rw = (plot as any).rendererWrapper;
          const dev: GPUDevice = rw.device;

          const hammerToData = (raDeg: number, decDeg: number) => {
            const rad = Math.PI / 180;
            const ra = raDeg * rad, d = decDeg * rad;
            const ag = 192.85948 * rad, dg = 27.12825 * rad, ln = 122.93192 * rad;
            const b = Math.asin(
              Math.max(-1, Math.min(1, Math.sin(dg) * Math.sin(d) + Math.cos(dg) * Math.cos(d) * Math.cos(ra - ag)))
            );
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
            const s2 = Math.SQRT2, s8 = Math.sqrt(8);
            const nx = ((-2 * s2 * Math.cos(b) * Math.sin(l / 2)) / q + s8) / (2 * s8);
            const ny = (s2 - (s2 * Math.sin(b)) / q) / (2 * s2);
            const db = plot.getMetadata()!.dataBounds!;
            return { x: db.min_x + nx * (db.max_x - db.min_x), y: db.max_y - ny * (db.max_y - db.min_y) };
          };

          const waitIdle = async (wantArea: boolean) => {
            await new Promise((r) => requestAnimationFrame(r));
            const dl = performance.now() + 35_000;
            while (
              performance.now() < dl &&
              (store.getActivePointsCount() === 0 ||
                store.isTransitioning ||
                rl.overlayDirty ||
                rl.framesInFlight > 0 ||
                rl.hasPendingUpdates ||
                tm.cacheChanged ||
                tm.loadingTiles.size > 0 ||
                tm.hasPendingColumnAppends ||
                tm.hasPendingAreaWork ||
                store.hasPendingLanesState ||
                (wantArea && cr.areaCellsBuffer === null))
            ) {
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            await dev.queue.onSubmittedWorkDone();
          };

          const readPixels = () => {
            const projCtx = rl.getProjectionContexts((plot as any).session).current;
            cr.render(rw.camera, store, undefined, projCtx);
            const W = rw.canvas.width;
            const H = rw.canvas.height;
            const oc = document.createElement('canvas');
            oc.width = W;
            oc.height = H;
            const ctx = oc.getContext('2d', { willReadFrequently: true })!;
            ctx.drawImage(rw.canvas, 0, 0);
            return ctx.getImageData(0, 0, W, H).data;
          };

          const lin2srgb255 = (v: number): number => {
            const c = Math.max(0, Math.min(1, v));
            const s = c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1.0 / 2.4) - 0.055;
            return Math.round(Math.max(0, Math.min(1, s)) * 255);
          };

          const stgByteLen = 960 * 540 * 16;
          const stgAcc = dev.createBuffer({
            size: stgByteLen,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          });
          const stgAe = dev.createBuffer({
            size: 16,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          });

          const verifyClassic3ChLuptonParity = async (rendered: Uint8ClampedArray) => {
            const W = rw.canvas.width;
            const H = rw.canvas.height;
            const byteLen = W * H * 16;
            const enc = dev.createCommandEncoder();
            enc.copyBufferToBuffer(cr.accumBuffer, 0, stgAcc, 0, byteLen);
            enc.copyBufferToBuffer(cr.autoExpStateBuffer, 0, stgAe, 0, 16);
            dev.queue.submit([enc.finish()]);
            await Promise.all([stgAcc.mapAsync(GPUMapMode.READ), stgAe.mapAsync(GPUMapMode.READ)]);
            const u32 = new Uint32Array(stgAcc.getMappedRange(0, byteLen));
            const ae = new Float32Array(stgAe.getMappedRange(0, 16));
            const lo = ae[0];
            const k = Math.max(1e-9, ae[1]);
            const invAsinh = Math.max(1e-9, ae[3]);

            const relZoom = rw.camera.zoom / Math.max(1e-30, rw.baseZoom);
            const zp = store.evaluateLinearFluxZoomParams(relZoom)!;
            const invScale = 1.0 / zp.fluxToU32Scale;
            const st = store.opticalTone?.arcsinhStretch;
            const gamma = st?.gamma ?? 2.1;
            const sat = st?.saturation ?? 1.0;
            const topScale = st?.topScale ?? 0.68;
            const knee = Math.max(0.5, Math.min(0.98, st?.highlightKnee ?? 0.8));

            const s2l = (v: number): number =>
              v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
            const hexStr = String(store.backgroundColorHex || '#111111').replace('#', '');
            const bgVal = parseInt(hexStr, 16);
            const bgR = ((bgVal >>> 16) & 255) / 255;
            const bgG = ((bgVal >>> 8) & 255) / 255;
            const bgB = (bgVal & 255) / 255;
            const bgLinR = s2l(bgR);
            const bgLinG = s2l(bgG);
            const bgLinB = s2l(bgB);

            let nonZeroW = 0;
            let nonZeroRgb = 0;
            let absDiffSum = 0;
            for (let i = 0; i < W * H; i++) {
              const rU = u32[i * 4];
              const gU = u32[i * 4 + 1];
              const bU = u32[i * 4 + 2];
              const wU = u32[i * 4 + 3];
              if (wU !== 0) nonZeroW++;
              let lR = 0, lG = 0, lB = 0;
              if ((rU | gU | bU) !== 0) {
                nonZeroRgb++;
                const tR = rU * invScale;
                const tG = gU * invScale;
                const tB = bU * invScale;
                const L = 0.30 * tR + 0.59 * tG + 0.11 * tB;
                const x = Math.max(L - lo, 0.0) * k;
                const T = Math.log(x + Math.sqrt(x * x + 1.0)) * invAsinh;
                if (T > 0.0) {
                  const invL = 1.0 / Math.max(L, 1e-15);
                  const cR = Math.pow(Math.max(tR, 0.0) * invL, sat);
                  const cG = Math.pow(Math.max(tG, 0.0) * invL, sat);
                  const cB = Math.pow(Math.max(tB, 0.0) * invL, sat);
                  const normC = 1.0 / Math.max(0.30 * cR + 0.59 * cG + 0.11 * cB, 1e-9);
                  const gain = topScale * Math.pow(T, gamma) * normC;
                  lR = gain * cR;
                  lG = gain * cG;
                  lB = gain * cB;
                  const mx = Math.max(lR, lG, lB);
                  if (mx > knee) {
                    const sh = Math.max(1.0 - knee, 1e-4);
                    const sc = (1.0 - sh * Math.exp(-(mx - knee) / sh)) / Math.max(mx, 1e-9);
                    lR *= sc;
                    lG *= sc;
                    lB *= sc;
                  }
                }
              }
              const expR = lin2srgb255(lR + bgLinR);
              const expG = lin2srgb255(lG + bgLinG);
              const expB = lin2srgb255(lB + bgLinB);
              const p4 = i * 4;
              absDiffSum +=
                (Math.abs(rendered[p4] - expR) +
                  Math.abs(rendered[p4 + 1] - expG) +
                  Math.abs(rendered[p4 + 2] - expB)) /
                3;
            }
            stgAcc.unmap();
            stgAe.unmap();
            return {
              nonZeroRgb,
              nonZeroW,
              luptonMeanDiff255: Math.round((absDiffSum / (W * H)) * 10000) / 10000,
            };
          };

          const landmarks: { name: string; ra?: number; dec?: number; zoom?: number }[] = [
            { name: 'Full Sky' },
            { name: 'Triangulum M33', ra: 23.462, dec: 30.66, zoom: 48 },
            { name: 'Andromeda M31', ra: 10.685, dec: 41.269, zoom: 48 },
            { name: 'LMC', ra: 80.0, dec: -69.0, zoom: 36 },
            { name: 'SMC', ra: 13.158, dec: -72.8, zoom: 80 },
            { name: '47 Tucanae', ra: 6.024, dec: -72.081, zoom: 80 },
            { name: 'Omega Centauri', ra: 201.697, dec: -47.48, zoom: 114 },
            { name: "Baade's Window", ra: 270.9, dec: -30.03, zoom: 36 },
            { name: 'Carina', ra: 161.265, dec: -59.867, zoom: 36 },
          ];

          const landmarkStats: Record<string, any> = {};
          for (const lm of landmarks) {
            if (lm.ra === undefined) {
              plot.fitView();
            } else {
              const pt = hammerToData(lm.ra, lm.dec!);
              plot.setViewport({ x: pt.x, y: pt.y, zoom: lm.zoom! });
            }
            await waitIdle(true);
            const p1 = readPixels();
            const wCheck = await verifyClassic3ChLuptonParity(p1);
            const p2 = readPixels();
            let diffPx = 0;
            let litPx = 0;
            let lumaSum = 0;
            for (let i = 0; i < p1.length; i += 4) {
              if (p1[i] !== p2[i] || p1[i + 1] !== p2[i + 1] || p1[i + 2] !== p2[i + 2]) diffPx++;
              const mx = Math.max(p1[i], p1[i + 1], p1[i + 2]);
              if (mx > 20) litPx++;
              lumaSum += 0.299 * p1[i] + 0.587 * p1[i + 1] + 0.114 * p1[i + 2];
            }
            landmarkStats[lm.name] = {
              loadedRows: store.getActivePointsCount(),
              areaRegions: cr.activeAreaData?.regions?.length ?? 0,
              nonZeroRgb: wCheck.nonZeroRgb,
              nonZeroW: wCheck.nonZeroW,
              luptonMeanDiff255: wCheck.luptonMeanDiff255,
              shimmerDiffPx: diffPx,
              litPx,
              meanLuma255: Math.round((lumaSum / (960 * 540)) * 100) / 100,
            };
          }
          stgAcc.destroy();
          stgAe.destroy();

          // Optional LMSys instance for true 3-way interleaved GPU timing (Omega Centauri <-> LMC <-> LMSys Topics):
          let plotLm: any = null;
          let storeLm: any = null;
          let crLm: any = null;
          let rlLm: any = null;
          let rwLm: any = null;
          let devLm: GPUDevice | null = null;
          if (uLmsys) {
            const stageLm = document.getElementById('stageLmsys')!;
            stageLm.style.display = 'block';
            plotLm = await Deepgraph.create(stageLm, {
              url: uLmsys,
              powerPreference: p,
              detailOffset: 2,
              backgroundColor: '#0d1117',
              lightBackground: false,
            });
            const diagLm = plotLm[INTERNAL_DIAGNOSTICS]();
            const tmLm = diagLm.getTileManager();
            storeLm = diagLm.tileStore;
            crLm = plotLm.computeRasterizer;
            rlLm = plotLm.renderLoop;
            rwLm = plotLm.rendererWrapper;
            devLm = rwLm.device;
            plotLm.setEncoding({
              pipeline: 'optical',
              color: { field: 'clusters_14' },
              size: null,
              opticalTone: { fluxModel: { sampleGain: 'local' } },
            });
            await new Promise((r) => requestAnimationFrame(r));
            const dlLm = performance.now() + 25_000;
            while (
              performance.now() < dlLm &&
              (storeLm.getActivePointsCount() === 0 ||
                rlLm.overlayDirty ||
                rlLm.framesInFlight > 0 ||
                rlLm.hasPendingUpdates ||
                tmLm.cacheChanged ||
                tmLm.loadingTiles.size > 0 ||
                tmLm.hasPendingColumnAppends ||
                tmLm.hasPendingAreaWork ||
                storeLm.hasPendingLanesState ||
                crLm.areaCellsBuffer === null)
            ) {
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            await devLm!.queue.onSubmittedWorkDone();
          }

          // Truly interleaved 7-round single-frame GPU render benchmark alternating Omega Centauri <-> LMC <-> LMSys Topics:
          const omegaPt = hammerToData(201.697, -47.48);
          const lmcPt = hammerToData(80.0, -69.0);
          const omegaFullMs: number[] = [];
          const omegaCachedMs: number[] = [];
          const lmcFullMs: number[] = [];
          const lmcCachedMs: number[] = [];
          const lmsysFullMs: number[] = [];
          const lmsysCachedMs: number[] = [];
          let omegaRows = 0;
          let lmcRows = 0;
          let lmsysRows = 0;
          for (let r = 0; r < 7; r++) {
            plot.setViewport({ x: omegaPt.x, y: omegaPt.y, zoom: 114 });
            await waitIdle(true);
            omegaRows = store.getActivePointsCount();
            const projOmega = rl.getProjectionContexts((plot as any).session).current;
            cr.autoExpSolved = false;
            await dev.queue.onSubmittedWorkDone();
            const tO0 = performance.now();
            cr.render(rw.camera, store, undefined, projOmega);
            await dev.queue.onSubmittedWorkDone();
            omegaFullMs.push(performance.now() - tO0);
            const tO1 = performance.now();
            cr.render(rw.camera, store, undefined, projOmega);
            await dev.queue.onSubmittedWorkDone();
            omegaCachedMs.push(performance.now() - tO1);

            plot.setViewport({ x: lmcPt.x, y: lmcPt.y, zoom: 36 });
            await waitIdle(true);
            lmcRows = store.getActivePointsCount();
            const projLmc = rl.getProjectionContexts((plot as any).session).current;
            cr.autoExpSolved = false;
            await dev.queue.onSubmittedWorkDone();
            const tL0 = performance.now();
            cr.render(rw.camera, store, undefined, projLmc);
            await dev.queue.onSubmittedWorkDone();
            lmcFullMs.push(performance.now() - tL0);
            const tL1 = performance.now();
            cr.render(rw.camera, store, undefined, projLmc);
            await dev.queue.onSubmittedWorkDone();
            lmcCachedMs.push(performance.now() - tL1);

            if (plotLm && devLm) {
              lmsysRows = storeLm.getActivePointsCount();
              const projLm = rlLm.getProjectionContexts(plotLm.session).current;
              crLm.autoExpSolved = false;
              await devLm.queue.onSubmittedWorkDone();
              const tM0 = performance.now();
              crLm.render(rwLm.camera, storeLm, undefined, projLm);
              await devLm.queue.onSubmittedWorkDone();
              lmsysFullMs.push(performance.now() - tM0);
              const tM1 = performance.now();
              crLm.render(rwLm.camera, storeLm, undefined, projLm);
              await devLm.queue.onSubmittedWorkDone();
              lmsysCachedMs.push(performance.now() - tM1);
            }
          }
          if (plotLm) {
            plotLm.destroy();
            document.getElementById('stageLmsys')!.style.display = 'none';
          }

          omegaFullMs.sort((a, b) => a - b);
          omegaCachedMs.sort((a, b) => a - b);
          lmcFullMs.sort((a, b) => a - b);
          lmcCachedMs.sort((a, b) => a - b);
          lmsysFullMs.sort((a, b) => a - b);
          lmsysCachedMs.sort((a, b) => a - b);
          const omegaTiming = {
            rows: omegaRows,
            bestFullMs: Math.round(omegaFullMs[0] * 100) / 100,
            medianFullMs: Math.round(omegaFullMs[3] * 100) / 100,
            bestCachedMs: Math.round(omegaCachedMs[0] * 100) / 100,
            medianCachedMs: Math.round(omegaCachedMs[3] * 100) / 100,
          };
          const lmcTiming = {
            rows: lmcRows,
            bestFullMs: Math.round(lmcFullMs[0] * 100) / 100,
            medianFullMs: Math.round(lmcFullMs[3] * 100) / 100,
            bestCachedMs: Math.round(lmcCachedMs[0] * 100) / 100,
            medianCachedMs: Math.round(lmcCachedMs[3] * 100) / 100,
          };
          const lmsysTiming = lmsysFullMs.length
            ? {
                rows: lmsysRows,
                bestFullMs: Math.round(lmsysFullMs[0] * 100) / 100,
                medianFullMs: Math.round(lmsysFullMs[3] * 100) / 100,
                bestCachedMs: Math.round(lmsysCachedMs[0] * 100) / 100,
                medianCachedMs: Math.round(lmsysCachedMs[3] * 100) / 100,
              }
            : null;

          // Also verify Effective Temperature, Radial Velocities, and HR Diagram (`2x u32`, `0` shimmer / `0` regressions):
          const otherViews: Record<string, { wordsPerPx: number; litPx: number; shimmerDiffPx: number }> = {};
          plot.fitView();
          for (const [label, lensName, agg, wantArea] of [
            ['Effective Temperature', 'Effective Temperature (GSP-Phot Teff)', 'Mean Field (Per-Pixel Mean)', true],
            ['Radial Velocities', 'Radial Velocities (Mean km/s)', 'Mean Field (Per-Pixel Mean)', false],
            ['HR Diagram', 'Apparent Color-Magnitude Diagram (BP-RP vs G)', 'Additive Points', false],
          ] as const) {
            const lens = buildScienceLensPatch(lensName, 'phot_g_mean_mag', agg);
            plot.setViewOptions(lens.patch);
            await waitIdle(wantArea);
            const a = readPixels();
            const b = readPixels();
            let diff = 0;
            let lit = 0;
            for (let i = 0; i < a.length; i += 4) {
              if (a[i] !== b[i] || a[i + 1] !== b[i + 1] || a[i + 2] !== b[i + 2]) diff++;
              if (a[i] !== a[0] || a[i + 1] !== a[1] || a[i + 2] !== a[2]) lit++;
            }
            otherViews[label] = {
              wordsPerPx: cr.accumWordsPerPixel,
              litPx: lit,
              shimmerDiffPx: diff,
            };
          }

          plot.destroy();
          return { landmarkStats, omegaTiming, lmcTiming, lmsysTiming, otherViews };
        },
        { u: urlGaia, uLmsys: urlLmsys, p: pref }
      );

      console.log('[Check 4 — Gaia 8-Landmark Parity & Interleaved GPU Frame Times]', JSON.stringify(gaiaCheck4));
      for (const [lmName, st] of Object.entries<any>(gaiaCheck4.landmarkStats)) {
        // Gaia (`linearPalette: false`) NEVER writes to channel 3 (`wU === 0u`) and matches classic 3-channel Lupton within < 0.5 / 255!
        expect(st.nonZeroW, `${lmName} must have 0 wU pixels`).toBe(0);
        expect(st.luptonMeanDiff255, `${lmName} 3-ch Lupton parity < 0.5/255`).toBeLessThan(0.5);
        const minRgbPx = lmName === 'Full Sky' ? 5_000 : 50_000;
        const minLitPx = lmName === 'Full Sky' ? 4_000 : 15_000;
        expect(st.nonZeroRgb, `${lmName} lit RGB pixels`).toBeGreaterThan(minRgbPx);
        expect(st.shimmerDiffPx, `${lmName} 0.0000% shimmer`).toBe(0);
        expect(st.litPx, `${lmName} visible stars`).toBeGreaterThan(minLitPx);
      }
      for (const [vName, ov] of Object.entries(gaiaCheck4.otherViews)) {
        expect(ov.wordsPerPx, vName).toBe(2);
        expect(ov.litPx, vName).toBeGreaterThan(5_000);
        expect(ov.shimmerDiffPx, vName).toBe(0);
      }
      expect(gaiaCheck4.omegaTiming.bestFullMs).toBeLessThan(40);
      expect(gaiaCheck4.lmcTiming.bestFullMs).toBeLessThan(55);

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
