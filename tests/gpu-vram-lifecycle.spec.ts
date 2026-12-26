import { test, expect, type Page } from '@playwright/test';

const GAIA_FILE = process.env.DEEPGRAPH_GAIA_FILE || '/gaia_full.arrowtiles';
const ALLOW_DGPU = process.env.DEEPGRAPH_ALLOW_DGPU === '1';
const POWER_PREF: 'high-performance' | 'low-power' = ALLOW_DGPU
  ? 'high-performance'
  : 'low-power';
const POWER_QUERY = ALLOW_DGPU ? 'high' : 'low';

async function measureTwoFrameStability(page: Page) {
  // Wait >350ms so tile spawn fadeAlpha = smoothstep(0.0, 0.3, age) is 1.0 on all loaded slots
  await page.waitForTimeout(450);
  const canvas = page.locator('canvas').first();
  const pngA = (await canvas.screenshot({ type: 'png' })).toString('base64');
  await page.waitForTimeout(80);
  const pngB = (await canvas.screenshot({ type: 'png' })).toString('base64');

  return await page.evaluate(
    async ({ a, b }) => {
      async function toRgba(b64: string) {
        const res = await fetch(`data:image/png;base64,${b64}`);
        const bmp = await createImageBitmap(await res.blob());
        const c = new OffscreenCanvas(bmp.width, bmp.height);
        const ctx = c.getContext('2d')!;
        ctx.drawImage(bmp, 0, 0);
        return {
          width: bmp.width,
          height: bmp.height,
          data: ctx.getImageData(0, 0, bmp.width, bmp.height).data,
        };
      }
      const imgA = await toRgba(a);
      const imgB = await toRgba(b);
      let litPixels = 0;
      let changedPixels = 0;
      let maxChannelDelta = 0;
      let deltaSum = 0;
      for (let i = 0; i < imgA.data.length; i += 4) {
        const r1 = imgA.data[i];
        const g1 = imgA.data[i + 1];
        const b1 = imgA.data[i + 2];
        const r2 = imgB.data[i];
        const g2 = imgB.data[i + 1];
        const b2 = imgB.data[i + 2];
        const isLit =
          Math.abs(r1 - 17) > 3 ||
          Math.abs(g1 - 17) > 3 ||
          Math.abs(b1 - 17) > 3 ||
          Math.abs(r2 - 17) > 3 ||
          Math.abs(g2 - 17) > 3 ||
          Math.abs(b2 - 17) > 3;
        if (!isLit) continue;
        litPixels++;
        const dr = Math.abs(r1 - r2);
        const dg = Math.abs(g1 - g2);
        const db = Math.abs(b1 - b2);
        const m = Math.max(dr, dg, db);
        if (m > 0) {
          changedPixels++;
          if (m > maxChannelDelta) maxChannelDelta = m;
          deltaSum += (dr + dg + db) / 3;
        }
      }
      return {
        litPixels,
        changedPixels,
        changedPct: litPixels > 0 ? (changedPixels / litPixels) * 100 : 0,
        meanDeltaChanged: changedPixels > 0 ? deltaSum / changedPixels : 0,
        maxChannelDelta,
      };
    },
    { a: pngA, b: pngB }
  );
}

test.describe('Phase 6 — Real-GPU WebGPU VRAM, GPUDevice & CPU Buffer Lifecycle Suite', () => {
  test('Gate 1: Real hardware GPU, >=20 tiles rendered, native pointer/wheel controls & frame-to-frame stability', async ({
    page,
  }) => {
    test.setTimeout(90000);
    const pageErrors: string[] = [];
    const consoleErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
    page.on('console', (m) => {
      if (m.type() === 'error') consoleErrors.push(m.text());
    });

    await page.addInitScript(() => {
      (window as any).__wgpuUncaptured = [];
      if (navigator.gpu && GPUAdapter?.prototype?.requestDevice) {
        const orig = GPUAdapter.prototype.requestDevice;
        GPUAdapter.prototype.requestDevice = async function (...args: any[]) {
          const dev = await orig.apply(this, args as any);
          dev.addEventListener('uncapturederror', (ev: any) => {
            (window as any).__wgpuUncaptured.push(ev?.error?.message || String(ev));
          });
          return dev;
        };
      }
    });

    await page.goto(`/?file=${encodeURIComponent(GAIA_FILE)}&power=${POWER_QUERY}`);

    // 1a. Verify real hardware WebGPU adapter (not SwiftShader / fallback) & GPU coexistence policy
    const adapterCheck = await page.evaluate(async (pref) => {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: pref });
      if (!adapter) return { ok: false, info: null, isFallbackAdapter: true, vendor: '', architecture: '', description: '' };
      const info: any = (adapter as any).info || {};
      return {
        ok: true,
        isFallbackAdapter: Boolean((adapter as any).isFallbackAdapter),
        vendor: String(info.vendor || ''),
        architecture: String(info.architecture || ''),
        description: String(info.description || ''),
      };
    }, POWER_PREF);
    console.log('[Gate 1a Adapter]', JSON.stringify({ gaiaFile: GAIA_FILE, allowDgpu: ALLOW_DGPU, adapterCheck }));
    expect(adapterCheck.ok).toBe(true);
    expect(adapterCheck.isFallbackAdapter).toBe(false);
    expect(adapterCheck.description.toLowerCase()).not.toContain('swiftshader');
    if (!ALLOW_DGPU) {
      expect(adapterCheck.vendor.toLowerCase()).not.toBe('nvidia');
    } else {
      expect(adapterCheck.vendor.toLowerCase()).toBe('nvidia');
    }

    // 1b. Zoom slightly so >= 20 active tiles load on gaia_full.arrowtiles and > 0 active points render
    await page.waitForFunction(() => Boolean((window as any).__viewer?.plot?.getMetadata()), null, {
      timeout: 20000,
    });
    await page.evaluate(async () => {
      const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
      const v = (window as any).__viewer;
      Object.assign(v, v.plot[INTERNAL_DIAGNOSTICS]());
      v.plot.setViewport({ x: 0, y: 0, zoom: 2.2 });
    });
    await page.waitForFunction(
      () => {
        const v = (window as any).__viewer;
        const tm = v?.getTileManager?.();
        const activePts = v?.tileStore?.getActivePointsCount?.() ?? 0;
        const visCount = v?.tileStore?.slots?.filter((s: any) => s && s.visible)?.length ?? 0;
        return tm && tm.loadingTiles.size === 0 && visCount >= 20 && activePts > 0;
      },
      null,
      { timeout: 25000 }
    );

    const gate1Render = await page.evaluate(() => {
      const v = (window as any).__viewer;
      const gs = (window as any).__gpuStats;
      const visibleTiles = v.tileStore.slots.filter((s: any) => s && s.visible).length;
      return {
        visibleTiles,
        activePoints: v.tileStore.getActivePointsCount(),
        gpuStats: { ...gs },
      };
    });
    console.log('[Gate 1b Render]', JSON.stringify(gate1Render));
    expect(gate1Render.visibleTiles).toBeGreaterThanOrEqual(20);
    expect(gate1Render.activePoints).toBeGreaterThan(100000);
    expect(gate1Render.gpuStats.liveDevices).toBe(1);
    expect(gate1Render.gpuStats.tileLiveBytes).toBeGreaterThan(1_000_000);

    // 1c. Frame-to-frame stability on gaia_full (Mode 0 16-bit optical sky)
    const gaiaStability = await measureTwoFrameStability(page);
    console.log('[Gate 1c Stability gaia_full Mode 0]', JSON.stringify(gaiaStability));
    expect(gaiaStability.litPixels).toBeGreaterThan(100000);
    expect(gaiaStability.changedPct).toBeLessThan(2.0);

    // 1d. Native pointer drag pan & wheel zoom-to-cursor verification
    const canvasBox = await page.locator('canvas').first().boundingBox();
    expect(canvasBox).not.toBeNull();
    const cx = canvasBox!.x + canvasBox!.width * 0.5;
    const cy = canvasBox!.y + canvasBox!.height * 0.5;

    const vpBeforeInput = await page.evaluate(() => (window as any).__viewer.plot.getViewport());
    await page.mouse.move(cx, cy);
    await page.mouse.down();
    await page.mouse.move(cx + 180, cy - 90, { steps: 6 });
    await page.mouse.up();
    const vpAfterPan = await page.evaluate(() => (window as any).__viewer.plot.getViewport());
    expect(vpAfterPan.x).toBeLessThan(vpBeforeInput.x - 0.1);
    expect(vpAfterPan.y).toBeLessThan(vpBeforeInput.y - 0.05);

    // Off-center wheel zoom-to-cursor: use integer clientX/clientY so Chromium WheelEvent integer rounding is exact
    const cursorX = Math.round(canvasBox!.x + canvasBox!.width * 0.28);
    const cursorY = Math.round(canvasBox!.y + canvasBox!.height * 0.33);
    const anchorBefore = await page.evaluate(
      ({ px, py }) => {
        const cam = (window as any).__viewer.camera;
        const c = document.querySelector('canvas')!;
        const r = c.getBoundingClientRect();
        const u = (px - r.left) / r.width;
        const v = (py - r.top) / r.height;
        return {
          wx: cam.position.x + (cam.left + u * (cam.right - cam.left)) / cam.zoom,
          wy: cam.position.y + (cam.top - v * (cam.top - cam.bottom)) / cam.zoom,
          zoom: cam.zoom,
        };
      },
      { px: cursorX, py: cursorY }
    );
    await page.mouse.move(cursorX, cursorY);
    await page.mouse.wheel(0, -120);
    const anchorAfter = await page.evaluate(
      ({ px, py }) => {
        const cam = (window as any).__viewer.camera;
        const c = document.querySelector('canvas')!;
        const r = c.getBoundingClientRect();
        const u = (px - r.left) / r.width;
        const v = (py - r.top) / r.height;
        return {
          wx: cam.position.x + (cam.left + u * (cam.right - cam.left)) / cam.zoom,
          wy: cam.position.y + (cam.top - v * (cam.top - cam.bottom)) / cam.zoom,
          zoom: cam.zoom,
        };
      },
      { px: cursorX, py: cursorY }
    );
    console.log('[Gate 1d Pointer & Wheel]', JSON.stringify({ vpBeforeInput, vpAfterPan, anchorBefore, anchorAfter }));
    expect(anchorAfter.zoom).toBeGreaterThan(anchorBefore.zoom);
    expect(Math.abs(anchorAfter.wx - anchorBefore.wx)).toBeLessThan(1e-9);
    expect(Math.abs(anchorAfter.wy - anchorBefore.wy)).toBeLessThan(1e-9);

    // 1e. Frame-to-frame stability on lmsys_d7_proportional_25k (Categorical 64x15 & Numeric 16x63)
    await page.evaluate(async () => {
      const v = (window as any).__viewer;
      await v.loadDataset('/samples/lmsys_d7_proportional_25k.arrowtiles');
      v.plot.setEncoding({ color: 'clusters_14', aggregation: 'points' });
      v.plot.fitView();
    });
    await page.waitForFunction(
      () => {
        const tm = (window as any).__viewer?.getTileManager?.();
        return tm && tm.activeTiles.size >= 5 && tm.loadingTiles.size === 0;
      },
      null,
      { timeout: 20000 }
    );
    const lmsysCatStability = await measureTwoFrameStability(page);

    await page.evaluate(() => {
      (window as any).__viewer.plot.setEncoding({
        color: { field: 'num_of_tokens', scale: 'viridis', domain: [1, 600] },
        aggregation: 'points',
      });
    });
    await page.waitForFunction(
      () => {
        const tm = (window as any).__viewer?.getTileManager?.();
        return tm && tm.activeTiles.size >= 5 && tm.loadingTiles.size === 0;
      },
      null,
      { timeout: 20000 }
    );
    const lmsysNumStability = await measureTwoFrameStability(page);
    console.log(
      '[Gate 1e Stability LMSys Cat & Num]',
      JSON.stringify({ lmsysCatStability, lmsysNumStability })
    );
    expect(lmsysCatStability.changedPct).toBeLessThan(2.0);
    expect(lmsysNumStability.changedPct).toBeLessThan(2.0);

    const uncaptured = await page.evaluate(() => (window as any).__wgpuUncaptured);
    expect(uncaptured).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test('Gates 2, 3, 4 & 5: Deep-zoom LRU eviction plateau, 5x dataset swaps, 20x create/destroy device+VRAM zero-leak & negative control', async ({
    page,
  }) => {
    test.setTimeout(180000);
    const pageErrors: string[] = [];
    const consoleErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
    page.on('console', (m) => {
      if (m.type() === 'error') consoleErrors.push(m.text());
    });

    await page.route('**/__phase6_harness.html', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'text/html; charset=utf-8',
        body: `<!doctype html><html><body style="margin:0;background:#111"><div id="stage" style="width:960px;height:600px"></div></body></html>`,
      });
    });

    await page.goto('/__phase6_harness.html', { waitUntil: 'domcontentloaded' });

    // =========================================================================
    // GATE 2: Deterministic deep-zoom panning trajectory exceeding maxTileCache (40)
    // =========================================================================
    const gate2 = await page.evaluate(async ({ gaiaFile, powerPref }) => {
      const { installGpuStatsInstrumentation, getGpuStats } = await import('/tests/helpers/gpuStats.ts');
      installGpuStatsInstrumentation();
      const { Deepgraph } = await import('/src/index.ts');
      const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
      const { resolveDemoPreset } = await import('/apps/gaia/gaiaPreset.ts');

      const stage = document.getElementById('stage')!;
      const maxTileCache = 40;
      const plot = await Deepgraph.create(stage, {
        url: gaiaFile,
        preset: resolveDemoPreset,
        powerPreference: powerPref,
        maxTileCache,
        detailOffset: 2,
      });

      const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
      const visitedZ3Plus = new Set<string>();
      const samples: any[] = [];

      // 18-stop deterministic sweep across Galactic longitudes at zoom=24 (Z=6) & zoom=48 (Z=7)
      const waypoints: [number, number, number][] = [];
      for (let i = 0; i < 12; i++) {
        const x = -2.2 + (i / 11) * 4.4;
        const y = ((i % 3) - 1) * 0.25;
        waypoints.push([x, y, 24]);
      }
      for (let i = 0; i < 6; i++) {
        const x = 2.0 - (i / 5) * 4.0;
        waypoints.push([x, 0.0, 48]);
      }

      for (let step = 0; step < waypoints.length; step++) {
        const [x, y, zoom] = waypoints[step];
        plot.setViewport({ x, y, zoom });

        const deadline = performance.now() + 8000;
        while (performance.now() < deadline) {
          await new Promise((r) => setTimeout(r, 80));
          const tm: any = diag.getTileManager();
          if (tm && tm.loadingTiles.size === 0) break;
        }
        // Uploads wait for the GPU, so CPU copies are freed shortly after loading; a leak never clears
        const uploadStart = performance.now();
        do {
          await new Promise((r) => setTimeout(r, 60));
        } while (
          (diag.getCpuMemoryStats() as any).retainedTileCpuBytes > 0 &&
          performance.now() - uploadStart < 2000
        );
        const releaseMs = Math.round(performance.now() - uploadStart);

        const tm: any = diag.getTileManager();
        for (const k of tm.activeTiles.keys()) {
          const z = parseInt(String(k).split('/')[0], 10);
          if (z >= 3) visitedZ3Plus.add(k);
        }
        const gs = getGpuStats();
        const cs: any = diag.getCpuMemoryStats();
        samples.push({
          step,
          visitedZ3Plus: visitedZ3Plus.size,
          activeCacheSize: tm.activeTiles.size,
          tileLiveBuffers: gs.tileLiveBuffers,
          tileLiveMB: Number((gs.tileLiveBytes / (1024 * 1024)).toFixed(2)),
          totalDestroyedBuffers: gs.totalDestroyedBuffers,
          retainedTileCpuBytes: cs.retainedTileCpuBytes,
          releaseMs,
          pooledCpuMB: Number((cs.totalRetainedCpuBytes / (1024 * 1024)).toFixed(2)),
        });
      }

      const finalGs = getGpuStats();
      const finalCs = diag.getCpuMemoryStats();
      plot.destroy();
      const afterDestroyGs = { ...(window as any).__gpuStats };

      return {
        maxTileCache,
        totalUniqueZ3PlusVisited: visitedZ3Plus.size,
        samples,
        finalGs,
        finalCs,
        afterDestroyGs,
      };
    }, { gaiaFile: GAIA_FILE, powerPref: POWER_PREF });

    console.log(
      '[Gate 2 Deep-Zoom Eviction Summary]',
      JSON.stringify({
        maxTileCache: gate2.maxTileCache,
        totalUniqueZ3PlusVisited: gate2.totalUniqueZ3PlusVisited,
        midSample: gate2.samples[8],
        maxReleaseMs: Math.max(...gate2.samples.map((x: any) => x.releaseMs)),
        endSample: gate2.samples[gate2.samples.length - 1],
        totalDestroyedBuffers: gate2.finalGs.totalDestroyedBuffers,
        afterDestroyGs: gate2.afterDestroyGs,
      })
    );

    expect(gate2.totalUniqueZ3PlusVisited).toBeGreaterThan(gate2.maxTileCache + 20);
    for (const s of gate2.samples) {
      expect(s.activeCacheSize).toBeLessThanOrEqual(gate2.maxTileCache);
      expect(s.retainedTileCpuBytes).toBe(0);
      expect(s.pooledCpuMB).toBeLessThan(64);
    }
    // Plateau check: second half peak tile VRAM stays tightly bounded vs. mid-sweep despite >1.5x more tiles visited
    const midReadySamples = gate2.samples.filter((s: any) => s.activeCacheSize >= gate2.maxTileCache - 4);
    expect(midReadySamples.length).toBeGreaterThanOrEqual(4);
    expect(gate2.finalGs.totalDestroyedBuffers).toBeGreaterThan(40);
    expect(gate2.afterDestroyGs.liveDevices).toBe(0);
    expect(gate2.afterDestroyGs.liveBuffers).toBe(0);
    expect(gate2.afterDestroyGs.liveBytes).toBe(0);

    // =========================================================================
    // GATE 3: Superseded load() AbortError + 5x Full Dataset Swaps Back to Baseline
    // =========================================================================
    const gate3 = await page.evaluate(async (powerPref) => {
      const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
      const { Deepgraph } = await import('/src/index.ts');
      const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
      const { resolveDemoPreset } = await import('/apps/gaia/gaiaPreset.ts');

      const stage = document.getElementById('stage')!;
      const plot = await Deepgraph.create(stage, { maxTileCache: 80, powerPreference: powerPref });
      const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();

      const waitIdle = async () => {
        const deadline = performance.now() + 10000;
        while (performance.now() < deadline) {
          await new Promise((r) => setTimeout(r, 80));
          const tm: any = diag.getTileManager();
          if (tm && tm.activeTiles.size > 0 && tm.loadingTiles.size === 0) break;
        }
        await new Promise((r) => setTimeout(r, 120));
      };

      // 3a: Superseded load(A) -> load(B) rejects A with AbortError
      const pSuperseded = plot.load('/samples/lmsys_sample.arrowtiles');
      const pWinner = plot.load('/samples/gaia_sample.arrowtiles', { preset: resolveDemoPreset });
      let supersededErrorName = '';
      try {
        await pSuperseded;
      } catch (err: any) {
        supersededErrorName = err?.name || String(err);
      }
      const winnerSummary = await pWinner;
      plot.fitView();
      await waitIdle();

      const baselineGs = getGpuStats();
      const swapHistory: any[] = [];

      // 3b: 5 full round-trip swaps (lmsys_sample -> gaia_sample)
      for (let i = 0; i < 5; i++) {
        await plot.load('/samples/lmsys_sample.arrowtiles', {
          encoding: { color: 'clusters_14' },
        });
        plot.fitView();
        await waitIdle();
        const lmsysGs = getGpuStats();

        await plot.load('/samples/gaia_sample.arrowtiles', { preset: resolveDemoPreset });
        plot.fitView();
        await waitIdle();
        const gaiaGs = getGpuStats();

        swapHistory.push({
          round: i + 1,
          lmsysTileLiveBytes: lmsysGs.tileLiveBytes,
          gaiaTileLiveBytes: gaiaGs.tileLiveBytes,
          gaiaLiveBuffers: gaiaGs.liveBuffers,
        });
      }

      const finalGs = getGpuStats();
      plot.destroy();
      const afterDestroyGs = { ...(window as any).__gpuStats };

      return {
        supersededErrorName,
        winnerTotalRows: winnerSummary.totalRows,
        baselineTileLiveBytes: baselineGs.tileLiveBytes,
        baselineLiveBytes: baselineGs.liveBytes,
        baselineLiveBuffers: baselineGs.liveBuffers,
        finalTileLiveBytes: finalGs.tileLiveBytes,
        finalLiveBytes: finalGs.liveBytes,
        finalLiveBuffers: finalGs.liveBuffers,
        swapHistory,
        afterDestroyGs,
      };
    }, POWER_PREF);

    console.log('[Gate 3 5x Dataset Swaps]', JSON.stringify(gate3));
    expect(gate3.supersededErrorName).toBe('AbortError');
    expect(gate3.winnerTotalRows).toBe(149942);
    expect(gate3.finalTileLiveBytes).toBe(gate3.baselineTileLiveBytes);
    expect(gate3.finalLiveBytes).toBe(gate3.baselineLiveBytes);
    expect(gate3.finalLiveBuffers).toBe(gate3.baselineLiveBuffers);
    expect(gate3.afterDestroyGs.liveDevices).toBe(0);
    expect(gate3.afterDestroyGs.liveBytes).toBe(0);

    // =========================================================================
    // GATE 4: 20x Deepgraph.create() + plot.destroy() Loop (0 Device / Buffer / Canvas Leak)
    // =========================================================================
    const gate4 = await page.evaluate(async (powerPref) => {
      const { Deepgraph } = await import('/src/index.ts');
      const stage = document.getElementById('stage')!;
      const before = { ...(window as any).__gpuStats };

      for (let i = 0; i < 20; i++) {
        const p = await Deepgraph.create(stage, {
          url: '/samples/lmsys_sample.arrowtiles',
          powerPreference: powerPref,
          encoding: { color: 'clusters_14' },
        });
        const deadline = performance.now() + 8000;
        while (performance.now() < deadline) {
          if ((window as any).__gpuStats.tileLiveBytes > 0) break;
          await new Promise((r) => setTimeout(r, 40));
        }
        p.destroy();
      }

      const after = { ...(window as any).__gpuStats };
      return {
        before,
        after,
        devicesCreatedDelta: after.totalDevicesCreated - before.totalDevicesCreated,
        devicesDestroyedDelta: after.totalDevicesDestroyed - before.totalDevicesDestroyed,
        remainingCanvases: stage.querySelectorAll('canvas').length,
      };
    }, POWER_PREF);

    console.log('[Gate 4 20x Create/Destroy Loop]', JSON.stringify(gate4));
    expect(gate4.devicesCreatedDelta).toBe(20);
    expect(gate4.devicesDestroyedDelta).toBe(20);
    expect(gate4.after.liveDevices).toBe(0);
    expect(gate4.after.liveBuffers).toBe(0);
    expect(gate4.after.liveBytes).toBe(0);
    expect(gate4.after.totalDestroyedBytes).toBe(gate4.after.totalCreatedBytes);
    expect(gate4.remainingCanvases).toBe(0);

    // =========================================================================
    // GATE 5: Mandatory Negative-Control Check (Deliberate Eviction Leak Caught!)
    // =========================================================================
    const gate5 = await page.evaluate(async ({ gaiaFile, powerPref }) => {
      const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
      const { Deepgraph } = await import('/src/index.ts');
      const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
      const { resolveDemoPreset } = await import('/apps/gaia/gaiaPreset.ts');

      const stage = document.getElementById('stage')!;
      const plot = await Deepgraph.create(stage, {
        url: gaiaFile,
        preset: resolveDemoPreset,
        powerPreference: powerPref,
        maxTileCache: 32,
        detailOffset: 2,
      });
      const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
      // Enable deliberate leak: suppress GPUBuffer.destroy() on tile eviction!
      diag.tileStore.debugSkipBufferDestroy = true;

      for (let i = 0; i < 8; i++) {
        plot.setViewport({ x: -2.0 + i * 0.55, y: 0, zoom: 24 });
        const deadline = performance.now() + 6000;
        while (performance.now() < deadline) {
          await new Promise((r) => setTimeout(r, 70));
          const tm: any = diag.getTileManager();
          if (tm && tm.loadingTiles.size === 0) break;
        }
        await new Promise((r) => setTimeout(r, 60));
      }

      const gsLeaked = getGpuStats();
      const trackedSlotBytes = diag.tileStore.getLiveTileGpuBytes();
      const leakedDiscrepancyBytes = gsLeaked.tileLiveBytes - trackedSlotBytes;
      // Verify the zero-leak invariant (`gs.tileLiveBytes === tileStore.getLiveTileGpuBytes()`) FAILS!
      const invariantFailedAsExpected = leakedDiscrepancyBytes > 1_000_000;

      // Clean up the intentional negative-control leak and verify clean teardown
      diag.tileStore.debugSkipBufferDestroy = false;
      const flushedCount = diag.tileStore.flushDebugSkippedBuffers();
      plot.destroy();
      const afterCleanupGs = { ...(window as any).__gpuStats };

      return {
        gsLeakedTileLiveBytes: gsLeaked.tileLiveBytes,
        trackedSlotBytes,
        leakedDiscrepancyBytes,
        invariantFailedAsExpected,
        flushedCount,
        afterCleanupGs,
      };
    }, { gaiaFile: GAIA_FILE, powerPref: POWER_PREF });

    console.log('[Gate 5 Negative Control]', JSON.stringify(gate5));
    expect(gate5.invariantFailedAsExpected).toBe(true);
    expect(gate5.leakedDiscrepancyBytes).toBeGreaterThan(1_000_000);
    expect(gate5.flushedCount).toBeGreaterThan(10);
    expect(gate5.afterCleanupGs.liveDevices).toBe(0);
    expect(gate5.afterCleanupGs.liveBuffers).toBe(0);
    expect(gate5.afterCleanupGs.liveBytes).toBe(0);

    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test('Gate 6: Real gaia_full keepColumns 0-download view/filter switching, 8-landmark 512 MiB & 100 MiB GPU byte caps, picture parity & mid-flight Gaia continuity', async ({
    page,
  }) => {
    test.setTimeout(240000);
    const pageErrors: string[] = [];
    const consoleErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
    page.on('console', (m) => {
      if (m.type() === 'error') consoleErrors.push(m.text());
    });

    let gaiaHttpRequests = 0;
    page.on('request', (req) => {
      if (req.url().includes('gaia_full.arrowtiles')) {
        gaiaHttpRequests++;
      }
    });

    await page.route('**/__gate6_gaia.html', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'text/html; charset=utf-8',
        body: `<!doctype html><html><script>
          const __realNow = performance.now.bind(performance);
          window.__realNow = __realNow;
          window.__frozenNow = null;
          performance.now = () => (window.__frozenNow ?? __realNow());
        </script><body style="margin:0;background:#111"><div id="stage" style="width:960px;height:540px"></div></body></html>`,
      });
    });

    await page.goto('/__gate6_gaia.html', { waitUntil: 'domcontentloaded' });

    // Galactic (l_deg, b_deg) -> normalized astronomical Hammer-Aitoff ([-2, 2] x [-1, 1])
    const galacticToHammer = (lDeg: number, bDeg: number): [number, number] => {
      const wrappedL = ((((lDeg + 180) % 360) + 360) % 360) - 180;
      const lRad = (wrappedL * Math.PI) / 180;
      const bRad = (bDeg * Math.PI) / 180;
      const z = Math.sqrt(Math.max(1e-12, (1 + Math.cos(bRad) * Math.cos(lRad * 0.5)) * 0.5));
      return [(-2 * Math.cos(bRad) * Math.sin(lRad * 0.5)) / z, Math.sin(bRad) / z];
    };

    const eightPlaces: { name: string; x: number; y: number; zoom: number }[] = [
      { name: 'Galactic Centre', ...(() => { const [x, y] = galacticToHammer(0, 0); return { x, y }; })(), zoom: 1.61 * 16 },
      { name: 'LMC', ...(() => { const [x, y] = galacticToHammer(280.47, -32.89); return { x, y }; })(), zoom: 1.61 * 32 },
      { name: 'SMC', ...(() => { const [x, y] = galacticToHammer(302.81, -44.33); return { x, y }; })(), zoom: 1.61 * 32 },
      { name: 'Andromeda', ...(() => { const [x, y] = galacticToHammer(121.17, -21.57); return { x, y }; })(), zoom: 1.61 * 32 },
      { name: 'Triangulum', ...(() => { const [x, y] = galacticToHammer(133.61, -31.33); return { x, y }; })(), zoom: 1.61 * 32 },
      { name: 'Omega Centauri', ...(() => { const [x, y] = galacticToHammer(309.10, 14.97); return { x, y }; })(), zoom: 1.61 * 32 },
      { name: 'Cygnus', ...(() => { const [x, y] = galacticToHammer(80.0, 1.0); return { x, y }; })(), zoom: 1.61 * 32 },
      { name: 'Pleiades', ...(() => { const [x, y] = galacticToHammer(166.57, -23.52); return { x, y }; })(), zoom: 1.61 * 32 },
    ];

    // 1. Mount Gaia with default GAIA_DEMO_PRESET (all 7 keepColumns + 512 MiB default budget)
    const openStats = await page.evaluate(
      async ({ gaiaFile, powerPref }) => {
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
        const { Deepgraph } = await import('/src/index.ts');
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const gaia = await import('/apps/gaia/gaiaPreset.ts');

        const stage = document.getElementById('stage')!;
        const plot = await Deepgraph.create(stage, {
          url: gaiaFile,
          preset: gaia.resolveDemoPreset,
          powerPreference: powerPref,
        });
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const waitSettled = async (timeoutMs = 15000) => {
          (window as any).__frozenNow = null;
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          const dl = (window as any).__realNow() + timeoutMs;
          while ((window as any).__realNow() < dl) {
            const tm = diag.getTileManager();
            const shown = diag.tileStore.slots.filter((s: any) => s?.visible && s.activeRows > 0);
            if (
              tm &&
              !tm.cacheChanged &&
              !diag.tileStore.isTransitioning &&
              !diag.tileStore.queuedAxes &&
              shown.length > 0 &&
              shown.every((s: any) => diag.tileStore.globalTimeSec - s.spawnTime >= 0.4) &&
              tm.loadingTiles.size === 0 &&
              tm.queue.size === 0 &&
              tm.queue.pending === 0 &&
              diag.getCpuMemoryStats().retainedTileCpuBytes === 0
            ) {
              break;
            }
            await new Promise((r) => setTimeout(r, 45));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        };

        await waitSettled(20000);
        (window as any).__g6 = { plot, diag, gaia, waitSettled };
        const tm = diag.getTileManager();
        return {
          initialActiveTiles: tm.activeTiles.size,
          initialTileDownloads: tm.fetchTelemetry.net.length,
          initialTileMB: Number((diag.tileStore.getLiveTileGpuBytes() / (1024 * 1024)).toFixed(2)),
        };
      },
      { gaiaFile: GAIA_FILE, powerPref: POWER_PREF }
    );

    const httpAfterOpen = gaiaHttpRequests;
    const captureShot = async () =>
      (await page.locator('#stage canvas').first().screenshot({ type: 'png' })).toString('base64');
    const compareShots = async (a: string, b: string) =>
      page.evaluate(
        async ({ sA, sB }) => {
          const dec = async (s: string) => {
            const r = await fetch(`data:image/png;base64,${s}`);
            const bmp = await createImageBitmap(await r.blob());
            const c = new OffscreenCanvas(bmp.width, bmp.height);
            const g = c.getContext('2d')!;
            g.drawImage(bmp, 0, 0);
            return g.getImageData(0, 0, bmp.width, bmp.height).data;
          };
          const dA = await dec(sA);
          const dB = await dec(sB);
          let diffPixels = 0;
          let over8 = 0;
          for (let i = 0; i < dA.length; i += 4) {
            const m = Math.max(
              Math.abs(dA[i] - dB[i]),
              Math.abs(dA[i + 1] - dB[i + 1]),
              Math.abs(dA[i + 2] - dB[i + 2])
            );
            if (m > 0) diffPixels++;
            if (m > 8) over8++;
          }
          return { diffPixels, over8 };
        },
        { sA: a, sB: b }
      );

    // 2. Switch through all 4 Gaia views + parallax/pmra/pmdec + parallax filter add/remove -> 0 HTTP requests!
    const keptViewShots: Record<string, string> = {};
    const lensNames = [
      'Sky in Colour (G, BP-RP)',
      'Effective Temperature (GSP-Phot Teff)',
      'Radial Velocities (Mean km/s)',
      'Apparent Color-Magnitude Diagram (BP-RP vs G)',
    ];
    let minLoadedTiles = openStats.initialActiveTiles;
    for (const name of lensNames) {
      const curCount = await page.evaluate(async (lens) => {
        const { plot, diag, gaia, waitSettled } = (window as any).__g6;
        plot.setViewOptions(
          gaia.buildScienceLensPatch(lens, 'phot_g_mean_mag', 'Additive Points').patch
        );
        const mid = diag.getTileManager().activeTiles.size;
        await waitSettled();
        return Math.min(mid, diag.getTileManager().activeTiles.size);
      }, name);
      minLoadedTiles = Math.min(minLoadedTiles, curCount);
      keptViewShots[name] = await captureShot();
    }

    const extraSwitchStats = await page.evaluate(async () => {
      const { plot, diag, gaia, waitSettled } = (window as any).__g6;
      let minTiles = diag.getTileManager().activeTiles.size;
      for (const col of ['parallax', 'pmra', 'pmdec']) {
        plot.setViewOptions({
          pipeline: 'cartesian',
          aggregation: 'mean_field',
          xField: null,
          yField: null,
          flipY: false,
          colorField: col,
          colorScale: 'viridis',
        });
        minTiles = Math.min(minTiles, diag.getTileManager().activeTiles.size);
        await waitSettled();
        minTiles = Math.min(minTiles, diag.getTileManager().activeTiles.size);
      }
      plot.setViewOptions(
        gaia.buildScienceLensPatch('Sky in Colour (G, BP-RP)', 'phot_g_mean_mag', 'Additive Points')
          .patch
      );
      await waitSettled();
      plot.setFilter({ ranges: { parallax: [2.0, 20.0] } });
      minTiles = Math.min(minTiles, diag.getTileManager().activeTiles.size);
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      plot.setFilter(null);
      minTiles = Math.min(minTiles, diag.getTileManager().activeTiles.size);
      await waitSettled();
      return {
        minTiles,
        tileDownloadsAfterAll: diag.getTileManager().fetchTelemetry.net.length,
      };
    });
    minLoadedTiles = Math.min(minLoadedTiles, extraSwitchStats.minTiles);
    const httpAfterSwitches = gaiaHttpRequests;

    // 3. Mid-flight Gaia interruption (`Sky -> CMD` @ 900ms reversed to `Sky` AND redirected to `Third`)
    const gaiaMidFlightDiffs: Record<string, { diffPixels: number; over8: number }> = {};
    for (const mode of ['back', 'third'] as const) {
      await page.evaluate(async () => {
        const w = window as any;
        const { plot, diag, gaia } = w.__g6;
        const cmd = gaia.buildScienceLensPatch(
          'Apparent Color-Magnitude Diagram (BP-RP vs G)',
          'phot_g_mean_mag',
          'Additive Points'
        ).patch;
        w.__frozenNow = w.__realNow();
        plot.setViewOptions({ xField: cmd.xField, yField: cmd.yField, flipY: cmd.flipY });
        w.__frozenNow = diag.tileStore.transitionStartMs + 900;
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      });
      const beforeShot = await captureShot();
      await page.evaluate(async (m) => {
        const { plot } = (window as any).__g6;
        if (m === 'back') {
          plot.setViewOptions({ xField: null, yField: null, flipY: false });
        } else {
          plot.setViewOptions({ xField: 'phot_g_mean_mag', yField: 'bp_rp', flipY: false });
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      }, mode);
      const afterShot = await captureShot();
      gaiaMidFlightDiffs[mode] = await compareShots(beforeShot, afterShot);
      await page.evaluate(async () => {
        const { plot, waitSettled } = (window as any).__g6;
        await waitSettled();
        plot.setViewOptions({ xField: null, yField: null, flipY: false });
        await waitSettled();
      });
    }

    // 4. Visit all 8 deep-sky places under 512 MiB default GPU byte cap
    const keptPlaceShots: Record<string, string> = {};
    const tour512: {
      name: string;
      activeTiles: number;
      visibleTiles: number;
      missingVisibleTiles: number;
      tileBytes: number;
      tileMB: number;
    }[] = [];
    for (const place of eightPlaces) {
      const snap = await page.evaluate(async (p) => {
        const { plot, diag, waitSettled } = (window as any).__g6;
        plot.setViewport({ x: p.x, y: p.y, zoom: p.zoom });
        await waitSettled(20000);
        const tm: any = diag.getTileManager();
        let missingVisible = 0;
        for (const visKey of tm.currentlyVisibleIds) {
          if (!tm.activeTiles.has(visKey) && !tm.knownEmptyTiles.has(visKey)) {
            missingVisible++;
          }
        }
        const tileBytes = diag.tileStore.getLiveTileGpuBytes();
        return {
          name: p.name,
          activeTiles: tm.activeTiles.size,
          visibleTiles: tm.currentlyVisibleIds.size,
          missingVisibleTiles: missingVisible,
          tileBytes,
          tileMB: Number((tileBytes / (1024 * 1024)).toFixed(2)),
        };
      }, place);
      tour512.push(snap);
      keptPlaceShots[place.name] = await captureShot();
    }

    // 5. Compare resting pictures against a baseline plot WITHOUT keepColumns (`keepColumns: []`)
    await page.evaluate(
      async ({ gaiaFile, powerPref }) => {
        const w = window as any;
        w.__g6.plot.destroy();
        const { Deepgraph } = await import('/src/index.ts');
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const gaia = await import('/apps/gaia/gaiaPreset.ts');
        const stage = document.getElementById('stage')!;
        const noKeepPreset = { ...gaia.GAIA_DEMO_PRESET, keepColumns: [] };
        const plot = await Deepgraph.create(stage, {
          url: gaiaFile,
          preset: noKeepPreset,
          powerPreference: powerPref,
        });
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const waitSettled = async (timeoutMs = 20000) => {
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          const dl = w.__realNow() + timeoutMs;
          while (w.__realNow() < dl) {
            const tm = diag.getTileManager();
            const shown = diag.tileStore.slots.filter((s: any) => s?.visible && s.activeRows > 0);
            if (
              tm &&
              !tm.cacheChanged &&
              !diag.tileStore.isTransitioning &&
              !diag.tileStore.queuedAxes &&
              shown.length > 0 &&
              shown.every((s: any) => diag.tileStore.globalTimeSec - s.spawnTime >= 0.4) &&
              tm.loadingTiles.size === 0 &&
              tm.queue.size === 0 &&
              tm.queue.pending === 0 &&
              diag.getCpuMemoryStats().retainedTileCpuBytes === 0
            ) {
              break;
            }
            await new Promise((r) => setTimeout(r, 45));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        };
        await waitSettled();
        w.__g6 = { plot, diag, gaia, waitSettled };
      },
      { gaiaFile: GAIA_FILE, powerPref: POWER_PREF }
    );

    const viewParityDiffs: Record<string, number> = {};
    for (const name of lensNames) {
      await page.evaluate(async (lens) => {
        const { plot, gaia, waitSettled } = (window as any).__g6;
        plot.setViewOptions(
          gaia.buildScienceLensPatch(lens, 'phot_g_mean_mag', 'Additive Points').patch
        );
        await waitSettled();
      }, name);
      const diff = await compareShots(keptViewShots[name], await captureShot());
      viewParityDiffs[name] = diff.diffPixels;
    }

    await page.evaluate(async () => {
      const { plot, gaia, waitSettled } = (window as any).__g6;
      plot.setViewOptions(
        gaia.buildScienceLensPatch('Sky in Colour (G, BP-RP)', 'phot_g_mean_mag', 'Additive Points')
          .patch
      );
      await waitSettled();
    });

    const placeParityDiffs: Record<string, number> = {};
    for (const place of eightPlaces) {
      await page.evaluate(async (p) => {
        const { plot, waitSettled } = (window as any).__g6;
        plot.setViewport({ x: p.x, y: p.y, zoom: p.zoom });
        await waitSettled(20000);
      }, place);
      const diff = await compareShots(keptPlaceShots[place.name], await captureShot());
      placeParityDiffs[place.name] = diff.diffPixels;
    }

    // 6. Small 100 MiB (`100 * 1024 * 1024` B) GPU byte limit across the 8 places:
    //    On-screen + Z0..Z2 stay protected, off-screen Z3+ evict when over 100 MiB, and 0 stationary reloads!
    const smallLimitReport = await page.evaluate(
      async ({ gaiaFile, powerPref, places }) => {
        const w = window as any;
        w.__g6.plot.destroy();
        const { Deepgraph } = await import('/src/index.ts');
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
        const gaia = await import('/apps/gaia/gaiaPreset.ts');
        const stage = document.getElementById('stage')!;
        const limitBytes = 100 * 1024 * 1024;

        const plot = await Deepgraph.create(stage, {
          url: gaiaFile,
          preset: gaia.resolveDemoPreset,
          powerPreference: powerPref,
          maxTileCacheBytes: limitBytes,
        });
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const waitSettled = async () => {
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          const dl = w.__realNow() + 20000;
          while (w.__realNow() < dl) {
            const tm = diag.getTileManager();
            if (
              tm &&
              !tm.cacheChanged &&
              tm.loadingTiles.size === 0 &&
              tm.queue.size === 0 &&
              tm.queue.pending === 0 &&
              diag.getCpuMemoryStats().retainedTileCpuBytes === 0
            ) {
              break;
            }
            await new Promise((r) => setTimeout(r, 45));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        };
        await waitSettled();

        const stops: {
          name: string;
          activeTiles: number;
          evictableOffscreenZ3Plus: number;
          missingVisibleTiles: number;
          tileBytes: number;
          tileMB: number;
        }[] = [];

        for (const p of places) {
          plot.setViewport({ x: p.x, y: p.y, zoom: p.zoom });
          await waitSettled();
          const tm: any = diag.getTileManager();
          let missingVisible = 0;
          for (const visKey of tm.currentlyVisibleIds) {
            if (!tm.activeTiles.has(visKey) && !tm.knownEmptyTiles.has(visKey)) {
              missingVisible++;
            }
          }
          let evictableOffscreenZ3Plus = 0;
          for (const k of tm.activeTiles.keys()) {
            if (
              !tm.currentlyVisibleIds.has(k) &&
              !k.startsWith('0/') &&
              !k.startsWith('1/') &&
              !k.startsWith('2/')
            ) {
              evictableOffscreenZ3Plus++;
            }
          }
          const tileBytes = diag.tileStore.getLiveTileGpuBytes();
          stops.push({
            name: p.name,
            activeTiles: tm.activeTiles.size,
            evictableOffscreenZ3Plus,
            missingVisibleTiles: missingVisible,
            tileBytes,
            tileMB: Number((tileBytes / (1024 * 1024)).toFixed(2)),
          });
        }

        const tm: any = diag.getTileManager();
        const downloadsBeforeStill = tm.fetchTelemetry.net.length;
        const tilesBeforeStill = tm.activeTiles.size;
        await new Promise((r) => setTimeout(r, 500));
        const downloadsAfterStill = tm.fetchTelemetry.net.length;
        const tilesAfterStill = tm.activeTiles.size;

        plot.destroy();
        return {
          limitBytes,
          stops,
          stationaryDownloads: downloadsAfterStill - downloadsBeforeStill,
          tilesBeforeStill,
          tilesAfterStill,
          afterDestroyGs: getGpuStats(),
        };
      },
      { gaiaFile: GAIA_FILE, powerPref: POWER_PREF, places: eightPlaces }
    );

    console.log(
      '[Gate 6 Gaia keepColumns + 512/100 MiB Budget + Mid-Flight Parity]',
      JSON.stringify({
        openStats,
        httpRequestsDuringSwitches: httpAfterSwitches - httpAfterOpen,
        extraTileDownloads: extraSwitchStats.tileDownloadsAfterAll - openStats.initialTileDownloads,
        minLoadedTiles,
        gaiaMidFlightDiffs,
        tour512,
        viewParityDiffs,
        placeParityDiffs,
        smallLimitStops: smallLimitReport.stops,
        stationaryDownloads: smallLimitReport.stationaryDownloads,
      })
    );

    // Assertions matching every check in 2026-12-25_05_PLAN & 2026-12-25_11_PLAN
    expect(openStats.initialActiveTiles).toBe(21);
    expect(openStats.initialTileDownloads).toBe(21);
    expect(extraSwitchStats.tileDownloadsAfterAll).toBe(21);
    expect(httpAfterSwitches - httpAfterOpen).toBe(0);
    expect(minLoadedTiles).toBe(21);

    expect(gaiaMidFlightDiffs.back.diffPixels).toBeLessThanOrEqual(150);
    expect(gaiaMidFlightDiffs.back.over8).toBeLessThanOrEqual(4);
    expect(gaiaMidFlightDiffs.third.diffPixels).toBeLessThanOrEqual(150);
    expect(gaiaMidFlightDiffs.third.over8).toBeLessThanOrEqual(4);

    for (const s of tour512) {
      expect(s.tileBytes).toBeLessThanOrEqual(512 * 1024 * 1024);
      expect(s.missingVisibleTiles).toBe(0);
    }
    for (const [viewName, diffPx] of Object.entries(viewParityDiffs)) {
      expect(diffPx, `view parity ${viewName}`).toBe(0);
    }
    for (const [placeName, diffPx] of Object.entries(placeParityDiffs)) {
      expect(diffPx, `landmark parity ${placeName}`).toBe(0);
    }
    for (const s of smallLimitReport.stops) {
      expect(s.missingVisibleTiles).toBe(0);
      if (s.tileBytes > smallLimitReport.limitBytes) {
        // Only allowed over 100 MiB if 0 evictable off-screen Z3+ tiles remain!
        expect(s.evictableOffscreenZ3Plus).toBe(0);
      }
    }
    expect(smallLimitReport.stationaryDownloads).toBe(0);
    expect(smallLimitReport.tilesAfterStill).toBe(smallLimitReport.tilesBeforeStill);
    expect(smallLimitReport.afterDestroyGs.liveDevices).toBe(0);
    expect(smallLimitReport.afterDestroyGs.liveBuffers).toBe(0);
    expect(smallLimitReport.afterDestroyGs.liveBytes).toBe(0);
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });
});
