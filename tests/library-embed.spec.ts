import { test, expect } from '@playwright/test';
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const allowDgpu = process.env.DEEPGRAPH_ALLOW_DGPU === '1';
const expectedPowerPref: 'high-performance' | 'low-power' = allowDgpu
  ? 'high-performance'
  : 'low-power';
const powerQuery = allowDgpu ? 'high' : 'low';

test.describe('Phase 8 — Built `dist/index.js` Single-HTML Embed & Public-API Demo Proof (Intel iGPU Sample-Only)', () => {
  test.beforeAll(() => {
    if (!fs.existsSync(path.join(rootDir, 'dist', 'standalone.js'))) {
      execSync('npm run build:lib', { cwd: rootDir, stdio: 'inherit' });
    }
  });

  test('`examples/embed.html` loads built `../dist/standalone.js` + worker/WASM cleanly, picks points & tears down cleanly on Intel iGPU', async ({
    page,
  }) => {
    test.setTimeout(60000);
    const pageErrors: string[] = [];
    const consoleErrors: string[] = [];
    const failedUrls: string[] = [];

    page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
    page.on('console', (m) => {
      if (m.type() === 'error') consoleErrors.push(m.text());
    });
    page.on('response', (res) => {
      if (res.status() >= 400 && !res.url().endsWith('/favicon.ico')) {
        failedUrls.push(`${res.status()} ${res.url()}`);
      }
    });

    // 0. Strict Option B Intel iGPU Pre-Check BEFORE navigating to embed.html / calling requestDevice()
    await page.route('**/__phase8_igpu_guard.html', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'text/html; charset=utf-8',
        body: '<!doctype html><html><body></body></html>',
      });
    });
    await page.goto('/__phase8_igpu_guard.html', { waitUntil: 'domcontentloaded' });

    const igpuGuard = await page.evaluate(async (pref) => {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: pref });
      if (!adapter) {
        throw new Error(`ABORT: ${pref} WebGPU adapter unavailable`);
      }
      const info: any = (adapter as any).info || {};
      const vendor = String(info.vendor || '').toLowerCase();
      return {
        vendor,
        architecture: String(info.architecture || ''),
        isFallbackAdapter: Boolean((adapter as any).isFallbackAdapter),
      };
    }, expectedPowerPref);
    console.log('[Phase 8 GPU Pre-Check]', JSON.stringify(igpuGuard));
    if (!allowDgpu) {
      expect(igpuGuard.vendor).not.toBe('nvidia');
    }
    expect(igpuGuard.isFallbackAdapter).toBe(false);

    // 1. Navigate to standalone `/examples/embed.html` importing `../dist/standalone.js`
    const loadedDistRequests: string[] = [];
    page.on('request', (req) => {
      const p = new URL(req.url()).pathname;
      if (p.startsWith('/dist/')) {
        loadedDistRequests.push(p);
      }
    });

    await page.goto(`/examples/embed.html?power=${powerQuery}`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(
      () => Boolean((window as any).__embedPlot?.getMetadata()?.totalRows === 100000),
      null,
      { timeout: 15000 }
    );

    // Wait until rendered UMAP pixels appear on the canvas (proves built worker + base64 Zstd WASM decoded tiles!)
    await page.waitForFunction(
      async () => {
        const c = document.querySelector('#plot canvas') as HTMLCanvasElement | null;
        if (!c || c.width === 0) return false;
        const b64 = c.toDataURL('image/png');
        const res = await fetch(b64);
        const bmp = await createImageBitmap(await res.blob());
        const oc = new OffscreenCanvas(bmp.width, bmp.height);
        const ctx = oc.getContext('2d')!;
        ctx.drawImage(bmp, 0, 0);
        const d = ctx.getImageData(
          Math.floor(bmp.width * 0.2),
          Math.floor(bmp.height * 0.2),
          Math.floor(bmp.width * 0.6),
          Math.floor(bmp.height * 0.6)
        ).data;
        let lit = 0;
        for (let i = 0; i < d.length; i += 16) {
          if (d[i] > 28 || d[i + 1] > 28 || d[i + 2] > 28) lit++;
        }
        return lit > 500;
      },
      null,
      { timeout: 15000 }
    );

    // 2. Center on known LMSys row_id=40064 and click canvas center -> #hit-readout updates from public 'click' event!
    await page.evaluate(async () => {
      const plot = (window as any).__embedPlot;
      plot.setViewport({ x: 88.76073587009975, y: 69.12738843695004, zoom: 128 });
      await new Promise<void>((resolve) => {
        let seen = 0;
        const off = plot.on('telemetry', (snap: any) => {
          if (snap.currentZ >= 4 && snap.activePoints > 0 && ++seen >= 2) {
            off();
            resolve();
          }
        });
      });
    });

    const plotBox = await page.locator('#plot').boundingBox();
    expect(plotBox).not.toBeNull();
    await page.mouse.click(
      Math.round(plotBox!.x + plotBox!.width * 0.5),
      Math.round(plotBox!.y + plotBox!.height * 0.5)
    );

    await expect(page.locator('#hit-readout')).toContainText('Clicked row_id=40064', {
      timeout: 6000,
    });
    await expect(page.locator('#hit-readout')).toContainText('"model":"mixtral"');

    const embedCleanup = await page.evaluate(() => {
      const lilGuiCount = document.querySelectorAll('.lil-gui').length;
      const winGpuStatsDefined = (window as any).__gpuStats !== undefined;
      const readoutText = document.getElementById('hit-readout')?.textContent ?? '';
      (window as any).__embedPlot.destroy();
      const canvasesAfterDestroy = document.querySelectorAll('#plot canvas').length;
      return { lilGuiCount, winGpuStatsDefined, readoutText, canvasesAfterDestroy };
    });

    console.log(
      '[Phase 8 Standalone Embed Summary]',
      JSON.stringify({ loadedDistRequests, embedCleanup, failedUrls })
    );
    expect(loadedDistRequests).toEqual(['/dist/standalone.js']);
    expect(embedCleanup.lilGuiCount).toBe(0);
    expect(embedCleanup.winGpuStatsDefined).toBe(false);
    expect(embedCleanup.canvasesAfterDestroy).toBe(0);
    expect(failedUrls).toEqual([]);

    // 3. Verify pure-public-API Demo App (`/?file=/samples/lmsys_sample.arrowtiles&power=...`)
    //    works with 0 deep internal imports and shows hover/click inspect card!
    await page.goto(`/?file=/samples/lmsys_sample.arrowtiles&power=${powerQuery}`, {
      waitUntil: 'domcontentloaded',
    });
    await page.waitForFunction(
      () => Boolean((window as any).__viewer?.plot?.getMetadata()?.totalRows === 100000),
      null,
      { timeout: 15000 }
    );

    const demoPublicApiCheck = await page.evaluate(async () => {
      const v = (window as any).__viewer;
      const viewerKeys = Object.keys(v).sort();
      // Wait for initial overview tiles via public 'telemetry' event first
      await new Promise<void>((resolve) => {
        const off = v.plot.on('telemetry', (snap: any) => {
          if (snap.activePoints > 0 && snap.activeTiles >= 1) {
            off();
            resolve();
          }
        });
      });
      v.plot.setViewport({ x: 88.76073587009975, y: 69.12738843695004, zoom: 128 });
      // Wait 2 telemetry ticks (~500ms) + rAF after zooming to Z=4 leaf tile
      await new Promise<void>((resolve) => {
        let seen = 0;
        const off = v.plot.on('telemetry', (snap: any) => {
          if (snap.currentZ >= 4 && snap.activePoints > 0 && ++seen >= 2) {
            off();
            resolve();
          }
        });
      });
      return { viewerKeys };
    });
    expect(demoPublicApiCheck.viewerKeys).toEqual(['getGui', 'loadDataset', 'plot']);

    const demoCanvasBox = await page.locator('#app canvas').boundingBox();
    expect(demoCanvasBox).not.toBeNull();
    const demoCenterX = Math.round(demoCanvasBox!.x + demoCanvasBox!.width * 0.5);
    const demoCenterY = Math.round(demoCanvasBox!.y + demoCanvasBox!.height * 0.5);

    // Move first to verify live hover readout (`Hover row_id: 40064`), then click to pin (`Selected row_id: 40064`)!
    await page.mouse.move(demoCenterX - 40, demoCenterY - 40);
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    await page.mouse.move(demoCenterX, demoCenterY);
    await expect
      .poll(
        async () => {
          await page.mouse.move(demoCenterX, demoCenterY);
          return (await page.locator('#point-inspect-card').textContent()) ?? '';
        },
        { timeout: 6000, intervals: [60, 80, 120] }
      )
      .toContain('Hover row_id: 40064');

    await page.mouse.click(demoCenterX, demoCenterY);
    await expect(page.locator('#point-inspect-card')).toContainText('Selected row_id: 40064', {
      timeout: 6000,
    });

    const demoDestroyGs = await page.evaluate(() => {
      (window as any).__viewer.plot.destroy();
      return { ...(window as any).__gpuStats };
    });
    console.log('[Phase 8 Public-API Demo Teardown]', JSON.stringify(demoDestroyGs));
    expect(demoDestroyGs.liveDevices).toBe(0);
    expect(demoDestroyGs.liveBuffers).toBe(0);
    expect(demoDestroyGs.liveBytes).toBe(0);

    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test('`dist/standalone.js` boots from an in-memory `blob:` ESM URL (`anywidget` simulation with `/assets/*` blocked 404) & streams via `CustomRangeSource`', async ({
    page,
  }) => {
    test.setTimeout(60000);
    const pageErrors: string[] = [];
    const consoleErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
    page.on('console', (m) => {
      if (m.type() === 'error') consoleErrors.push(m.text());
    });

    const standaloneCode = fs.readFileSync(path.join(rootDir, 'dist', 'standalone.js'), 'utf8');
    const preferredSample = path.resolve(
      rootDir,
      '..',
      'arrowtiles',
      'samples',
      'lmsys_sample.arrowtiles'
    );
    const sampleBuf = fs.readFileSync(
      fs.existsSync(preferredSample)
        ? preferredSample
        : path.resolve(rootDir, '..', 'duckdb-arrowtiles', 'samples', 'lmsys_sample.arrowtiles')
    );
    const sampleB64 = sampleBuf.toString('base64');

    // Hard-block all `/assets/*` and `/dist/assets/*` URLs with 404 so any external worker/WASM request fails!
    let blockedAssetAttempts = 0;
    await page.route('**/assets/**', async (route) => {
      blockedAssetAttempts++;
      await route.fulfill({ status: 404, body: 'Blocked in anywidget simulation' });
    });
    await page.route('**/__anywidget_blob_test.html', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'text/html; charset=utf-8',
        body: '<!doctype html><html><body style="margin:0;background:#111"><div id="cell" style="width:800px;height:500px"></div></body></html>',
      });
    });

    await page.goto('/__anywidget_blob_test.html', { waitUntil: 'domcontentloaded' });

    const blobResult = await page.evaluate(
      async ({ code, b64, pref }) => {
        const bin = atob(b64);
        const archiveBytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) archiveBytes[i] = bin.charCodeAt(i);

        let rangeCalls = 0;
        const customSource = {
          key: 'anywidget://lmsys_sample',
          maxLeafPrefetchBytes: 256 * 1024,
          async getBytes(offset: number, length: number, signal?: AbortSignal) {
            if (signal?.aborted) {
              throw new DOMException('Aborted', 'AbortError');
            }
            rangeCalls++;
            const end = Math.min(archiveBytes.byteLength, offset + length);
            return {
              data: archiveBytes.slice(offset, end).buffer,
            };
          },
        };

        const blobUrl = URL.createObjectURL(new Blob([code], { type: 'text/javascript' }));
        try {
          const mod = await import(/* @vite-ignore */ blobUrl);
          const cell = document.getElementById('cell')!;
          const plot = await mod.Deepgraph.create(cell, {
            url: customSource,
            powerPreference: pref,
            encoding: { color: 'model', aggregation: 'points' },
          });

          plot.setViewport({ x: 88.76073587009975, y: 69.12738843695004, zoom: 128 });
          await new Promise<void>((resolve) => {
            let ticks = 0;
            const off = plot.on('telemetry', (snap: any) => {
              if (snap.currentZ >= 4 && snap.activePoints > 0 && ++ticks >= 2) {
                off();
                resolve();
              }
            });
          });
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

          const c = cell.querySelector('canvas')!;
          const pngRes = await fetch(c.toDataURL('image/png'));
          const bmp = await createImageBitmap(await pngRes.blob());
          const oc = new OffscreenCanvas(bmp.width, bmp.height);
          const ctx = oc.getContext('2d')!;
          ctx.drawImage(bmp, 0, 0);
          const img = ctx.getImageData(0, 0, bmp.width, bmp.height).data;
          let lit = 0;
          for (let i = 0; i < img.length; i += 16) {
            if (img[i] > 28 || img[i + 1] > 28 || img[i + 2] > 28) lit++;
          }

          const hit = await plot.pickAt(400, 250);
          const totalRows = plot.getMetadata()?.totalRows ?? 0;

          // Verify concurrent load(slowHangingSourceA) -> load(customSource) supersession when
          // slowHangingSourceA.getBytes() ignores its AbortSignal and resolves late!
          let slowSignalObservedAborted = false;
          let resolveSlowBytes: (() => void) | null = null;
          const slowSourceA = {
            getKey: () => 'anywidget://slow_hanging_source',
            getBytes(_offset: number, _length: number, signal?: AbortSignal) {
              signal?.addEventListener('abort', () => {
                slowSignalObservedAborted = true;
              });
              // Intentionally ignore `signal` and stay pending until resolved late!
              return new Promise<{ data: ArrayBuffer }>((resolve) => {
                resolveSlowBytes = () =>
                  resolve({ data: archiveBytes.slice(0, Math.min(archiveBytes.byteLength, 16384)).buffer });
              });
            },
          };

          const tSup0 = performance.now();
          const pLoadA = plot.load(slowSourceA);
          const pLoadB = plot.load(customSource);
          let loadAErrorName = '';
          try {
            await pLoadA;
          } catch (err: any) {
            loadAErrorName = String(err?.name || '');
          }
          const loadASupersededMs = performance.now() - tSup0;
          const metaB = await pLoadB;
          // Resolve slowSourceA late and ensure zero errors or state corruption
          if (resolveSlowBytes) (resolveSlowBytes as () => void)();
          await new Promise((r) => setTimeout(r, 30));

          plot.destroy();
          return {
            totalRows,
            rangeCalls,
            lit,
            hitRowId: hit?.rowId ?? -1,
            hitModel: hit?.attributes?.model ?? null,
            slowSignalObservedAborted,
            loadAErrorName,
            loadASupersededMs,
            metaBTotalRows: metaB.totalRows,
            canvasesLeft: cell.querySelectorAll('canvas').length,
          };
        } finally {
          URL.revokeObjectURL(blobUrl);
        }
      },
      { code: standaloneCode, b64: sampleB64, pref: expectedPowerPref }
    );

    console.log('[Phase 8b/v0.1.1 Blob ESM + CustomRangeSource]', JSON.stringify(blobResult));
    expect(blockedAssetAttempts).toBe(0);
    expect(blobResult.totalRows).toBe(100000);
    expect(blobResult.rangeCalls).toBeGreaterThan(2);
    expect(blobResult.lit).toBeGreaterThan(20);
    expect(blobResult.hitRowId).toBe(40064);
    expect(blobResult.hitModel).toBe('mixtral');
    expect(blobResult.slowSignalObservedAborted).toBe(true);
    expect(blobResult.loadAErrorName).toBe('AbortError');
    expect(blobResult.loadASupersededMs).toBeLessThan(500);
    expect(blobResult.metaBTotalRows).toBe(100000);
    expect(blobResult.canvasesLeft).toBe(0);
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test('Minified `dist/index.js` + `dist/assets/pmtiles.worker-*.js` bundled via downstream Vite app renders `.arrowtiles v0.2`, picks points & tears down cleanly on Intel iGPU', async ({
    page,
  }) => {
    test.setTimeout(60000);
    const osMod = await import('node:os');
    const tmpDir = fs.mkdtempSync(path.join(osMod.tmpdir(), 'dg-built-lib-e2e-'));
    try {
      const nmRoot = path.join(tmpDir, 'node_modules');
      fs.mkdirSync(nmRoot, { recursive: true });
      fs.symlinkSync(rootDir, path.join(nmRoot, 'deepgraph'), 'junction');
      for (const dep of ['pmtiles', 'p-queue', 'fflate', '@uwdata/flechette', '@uwdata/wk-geojson', '@bokuweb/zstd-wasm']) {
        const srcDep = path.join(rootDir, 'node_modules', dep);
        if (fs.existsSync(srcDep)) {
          const dstDep = path.join(nmRoot, dep);
          fs.mkdirSync(path.dirname(dstDep), { recursive: true });
          fs.symlinkSync(srcDep, dstDep, 'junction');
        }
      }
      fs.writeFileSync(
        path.join(tmpDir, 'package.json'),
        JSON.stringify({ name: 'dg-built-index-e2e', private: true, type: 'module' }),
        'utf8'
      );
      fs.writeFileSync(
        path.join(tmpDir, 'main.js'),
        `import { Deepgraph } from 'deepgraph';\nwindow.__BuiltDeepgraph = Deepgraph;\n`,
        'utf8'
      );
      fs.writeFileSync(
        path.join(tmpDir, 'index.html'),
        `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#111"><div id="stage" style="width:640px;height:400px"></div><script type="module" src="/main.js"></script></body></html>`,
        'utf8'
      );
      const viteCli = path.join(rootDir, 'node_modules', 'vite', 'bin', 'vite.js');
      execSync(`"${process.execPath}" "${viteCli}" build --base ./ --outDir out --logLevel error`, {
        cwd: tmpDir,
        stdio: 'inherit',
      });

      const outDir = path.join(tmpDir, 'out');
      const v02Bytes = fs.readFileSync(path.join(rootDir, 'tests', 'fixtures', 'real_builder_v02.arrowtiles'));
      const v02B64 = v02Bytes.toString('base64');

      await page.route('**/__built_consumer/**', async (route) => {
        const rel = new URL(route.request().url()).pathname.replace(/^.*\/__built_consumer\//, '') || 'index.html';
        const target = path.resolve(outDir, rel);
        if (!target.startsWith(outDir) || !fs.existsSync(target)) {
          await route.fulfill({ status: 404, body: 'Not found' });
          return;
        }
        const ct = target.endsWith('.html')
          ? 'text/html; charset=utf-8'
          : target.endsWith('.js')
            ? 'text/javascript; charset=utf-8'
            : 'application/octet-stream';
        await route.fulfill({ status: 200, contentType: ct, body: fs.readFileSync(target) });
      });

      const pageErrors: string[] = [];
      page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));

      await page.goto('/__built_consumer/index.html', { waitUntil: 'domcontentloaded' });
      await page.waitForFunction(() => Boolean((window as any).__BuiltDeepgraph?.create));

      const builtRes = await page.evaluate(
        async ({ b64, pref }) => {
          const bin = atob(b64);
          const bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
          const ab = bytes.buffer;

          const Deepgraph = (window as any).__BuiltDeepgraph;
          const stage = document.getElementById('stage')!;
          const plot = await Deepgraph.create(stage, {
            url: {
              key: 'mem://built-index-v02',
              getBytes: async (o: number, l: number) => ({ data: ab.slice(o, o + l) }),
            },
            powerPreference: pref,
            detailOffset: 3,
            hoverFields: ['val_i16', 'cat_group'],
            encoding: {
              color: 'sort_val',
              size: { field: 'val_f32', range: [3.0, 5.0] },
              aggregation: 'points',
              pointShape: 'disc',
            },
          });

          await new Promise<void>((resolve) => {
            const off = plot.on('telemetry', (snap: any) => {
              if (snap.activePoints === 240) {
                off();
                resolve();
              }
            });
          });
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

          const counts = await plot.getCategoryCounts('cat_group');
          let pickedKeys: string[] = [];
          for (let y = 80; y <= 320 && pickedKeys.length === 0; y += 20) {
            for (let x = 100; x <= 540; x += 20) {
              const hit = await plot.pickAt(x, y);
              if (hit) {
                pickedKeys = Object.keys(hit.attributes).sort();
                break;
              }
            }
          }
          const hoverCfg = plot.getHoverFields();
          plot.destroy();
          return {
            hasGroupsLane: counts?.hasGroupsLane ?? false,
            pickedKeys,
            hoverCfg,
            canvasesLeft: stage.querySelectorAll('canvas').length,
          };
        },
        { b64: v02B64, pref: expectedPowerPref }
      );

      expect(builtRes.hasGroupsLane).toBe(true);
      expect(builtRes.pickedKeys.length).toBe(5);
      expect(builtRes.hoverCfg).toEqual(['val_i16', 'cat_group']);
      expect(builtRes.canvasesLeft).toBe(0);
      expect(pageErrors).toEqual([]);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  test('`fallbackImage` renders static preview + message strictly inside container when WebGPU is unavailable, blocks unsafe URL schemes, and rejects cleanly', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));

    await page.route('**/__fallback_no_webgpu.html', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'text/html; charset=utf-8',
        body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#111"><div id="stage" style="width:480px;height:300px;border:1px solid #333"></div><div id="outside">untouched</div></body></html>`,
      });
    });
    await page.goto('/__fallback_no_webgpu.html', { waitUntil: 'domcontentloaded' });

    const res = await page.evaluate(async () => {
      const { Deepgraph } = await import('/src/index.ts');
      const stage = document.getElementById('stage')!;
      const initialStageStyle = stage.getAttribute('style');

      // Generate a real 64x40 PNG data URL via OffscreenCanvas:
      const oc = new OffscreenCanvas(64, 40);
      const ctx = oc.getContext('2d')!;
      ctx.fillStyle = '#1b263b';
      ctx.fillRect(0, 0, 64, 40);
      ctx.fillStyle = '#38b000';
      ctx.fillRect(12, 10, 40, 20);
      const blob = await oc.convertToBlob({ type: 'image/png' });
      const pngDataUrl = await new Promise<string>((resolve) => {
        const fr = new FileReader();
        fr.onload = () => resolve(String(fr.result));
        fr.readAsDataURL(blob);
      });

      const realGpu = navigator.gpu;
      try {
        // 1. `navigator.gpu` absent (`!Deepgraph.isSupported()`):
        Object.defineProperty(navigator, 'gpu', {
          value: undefined,
          configurable: true,
        });
        const supportedWhenAbsent = Deepgraph.isSupported();

        // 1a. Unsafe schemes MUST be blocked (`0` fallback DOM elements injected):
        const blockedSchemes = [
          'javascript:alert(1)',
          '  java\tscript:alert(1)',
          'vbscript:msgbox(1)',
          'data:text/html,<script>alert(1)</script>',
        ];
        const blockedCounts: number[] = [];
        for (const badSrc of blockedSchemes) {
          let rejected = false;
          try {
            await Deepgraph.create(stage, {
              url: '/samples/lmsys_sample.arrowtiles',
              fallbackImage: badSrc,
            });
          } catch {
            rejected = true;
          }
          if (!rejected) throw new Error(`Expected rejection for ${badSrc}`);
          blockedCounts.push(stage.children.length);
        }

        // 1b. Object form `{ src, alt, message }` renders strictly inside `stage` with 0 `stage.style` mutations:
        let errNoGpu = '';
        try {
          await Deepgraph.create(stage, {
            url: '/samples/lmsys_sample.arrowtiles',
            fallbackImage: {
              src: pngDataUrl,
              alt: 'Embeddings static preview',
              message: 'WebGPU unavailable — showing static preview.',
            },
          });
        } catch (err: any) {
          errNoGpu = String(err?.message ?? err);
        }
        const img1 = stage.querySelector('.dg-webgpu-fallback img') as HTMLImageElement | null;
        if (img1 && !img1.complete) {
          await new Promise((r) => {
            img1.onload = r;
            img1.onerror = r;
          });
        }
        const objCheck = {
          errNoGpu,
          fallbackCount: stage.querySelectorAll('.dg-webgpu-fallback').length,
          canvasCount: stage.querySelectorAll('canvas').length,
          alt: img1?.alt ?? '',
          naturalWidth: img1?.naturalWidth ?? 0,
          message: stage.querySelector('.dg-webgpu-fallback-message')?.textContent ?? '',
          stageStyleUnchanged: stage.getAttribute('style') === initialStageStyle,
          outsideUnchanged: document.getElementById('outside')?.textContent === 'untouched',
        };

        // 2. `navigator.gpu` present, but `requestAdapter() -> null` (must dispose blank `<canvas>`,
        //    replace previous `.dg-webgpu-fallback` without stacking duplicates, and reject cleanly!):
        Object.defineProperty(navigator, 'gpu', {
          value: {
            requestAdapter: async () => null,
            getPreferredCanvasFormat: () => 'bgra8unorm',
          },
          configurable: true,
        });
        let errNullAdapter = '';
        try {
          await Deepgraph.create(stage, {
            url: '/samples/lmsys_sample.arrowtiles',
            fallbackImage: pngDataUrl,
          });
        } catch (err: any) {
          errNullAdapter = String(err?.message ?? err);
        }
        const img2 = stage.querySelector('.dg-webgpu-fallback img') as HTMLImageElement | null;
        if (img2 && !img2.complete) {
          await new Promise((r) => {
            img2.onload = r;
            img2.onerror = r;
          });
        }
        const nullAdapterCheck = {
          errNullAdapter,
          fallbackCount: stage.querySelectorAll('.dg-webgpu-fallback').length,
          canvasCount: stage.querySelectorAll('canvas').length,
          alt: img2?.alt ?? '',
          naturalWidth: img2?.naturalWidth ?? 0,
          defaultMessage: stage.querySelector('.dg-webgpu-fallback-message')?.textContent ?? '',
          stageStyleUnchanged: stage.getAttribute('style') === initialStageStyle,
        };

        // 3. Restoring real WebGPU on the same container removes the stale `.dg-webgpu-fallback` element cleanly:
        Object.defineProperty(navigator, 'gpu', {
          value: realGpu,
          configurable: true,
        });
        let recoveryFallbackCount = -1;
        let recoveryCanvasCount = -1;
        if (Deepgraph.isSupported()) {
          const recoveredPlot = await Deepgraph.create(stage, {
            powerPreference: 'low-power',
          });
          recoveryFallbackCount = stage.querySelectorAll('.dg-webgpu-fallback').length;
          recoveryCanvasCount = stage.querySelectorAll('canvas').length;
          recoveredPlot.destroy();
        }

        return {
          supportedWhenAbsent,
          blockedCounts,
          objCheck,
          nullAdapterCheck,
          recoveryFallbackCount,
          recoveryCanvasCount,
        };
      } finally {
        Object.defineProperty(navigator, 'gpu', {
          value: realGpu,
          configurable: true,
        });
      }
    });

    expect(res.supportedWhenAbsent).toBe(false);
    expect(res.blockedCounts).toEqual([0, 0, 0, 0]);
    expect(res.objCheck.errNoGpu).toContain('WebGPU is not supported');
    expect(res.objCheck.fallbackCount).toBe(1);
    expect(res.objCheck.canvasCount).toBe(0);
    expect(res.objCheck.alt).toBe('Embeddings static preview');
    expect(res.objCheck.naturalWidth).toBe(64);
    expect(res.objCheck.message).toBe('WebGPU unavailable — showing static preview.');
    expect(res.objCheck.stageStyleUnchanged).toBe(true);
    expect(res.objCheck.outsideUnchanged).toBe(true);

    expect(res.nullAdapterCheck.errNullAdapter).toContain('Failed to acquire a WebGPU adapter');
    expect(res.nullAdapterCheck.fallbackCount).toBe(1);
    expect(res.nullAdapterCheck.canvasCount).toBe(0);
    expect(res.nullAdapterCheck.alt).toBe('Static plot preview');
    expect(res.nullAdapterCheck.naturalWidth).toBe(64);
    expect(res.nullAdapterCheck.defaultMessage).toBe(
      'WebGPU is not available in this browser. Showing a static preview.'
    );
    expect(res.nullAdapterCheck.stageStyleUnchanged).toBe(true);
    if (res.recoveryFallbackCount >= 0) {
      expect(res.recoveryFallbackCount).toBe(0);
      expect(res.recoveryCanvasCount).toBe(1);
    }
    expect(pageErrors).toEqual([]);
  });
});
