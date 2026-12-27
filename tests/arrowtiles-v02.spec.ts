import { test, expect, type Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { Compression, PMTiles, SharedPromiseCache } from 'pmtiles';
import { V02_LANE_STEP } from '../src/PMTilesClient.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const FIXTURES_DIR = path.resolve(__dirname, 'fixtures');
const SIBLING_ASSETS_DIR = path.resolve(
  REPO_ROOT,
  '..',
  'duckdb-arrowtiles',
  'logs',
  'assets'
);

const allowDgpu = process.env.DEEPGRAPH_ALLOW_DGPU === '1';
const expectedPowerPref: 'high-performance' | 'low-power' = allowDgpu
  ? 'high-performance'
  : 'low-power';

const zlibAny = zlib as any;

interface RecordedRangeRequest {
  routeKey: string;
  start: number;
  end: number;
  length: number;
  timestampMs: number;
}

interface PieceSpanInfo {
  lane: number;
  laneName: string;
  laneKind: string;
  tileId: number;
  isTier0: boolean;
  start: number;
  end: number;
}

async function inspectArchivePieces(filePath: string): Promise<{
  header: any;
  metadata: any;
  pieces: PieceSpanInfo[];
}> {
  const fd = fs.openSync(filePath, 'r');
  try {
    const src = {
      getKey: () => filePath,
      getBytes: async (offset: number, length: number) => {
        const buf = Buffer.alloc(length);
        const n = fs.readSync(fd, buf, 0, length, offset);
        return { data: buf.buffer.slice(buf.byteOffset, buf.byteOffset + n) as ArrayBuffer };
      },
    };
    const decomp = async (ab: ArrayBuffer, comp: Compression): Promise<ArrayBuffer> => {
      const code = comp as number;
      if (comp === Compression.None || code === 1) return ab;
      if (comp === Compression.Gzip || code === 2) {
        const out = zlib.gunzipSync(new Uint8Array(ab));
        return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength) as ArrayBuffer;
      }
      const out = zlibAny.zstdDecompressSync(new Uint8Array(ab));
      return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength) as ArrayBuffer;
    };
    const cache = new SharedPromiseCache(512, true, decomp);
    const pm = new PMTiles(src, cache, decomp);
    const header = await pm.getHeader();
    const metadata: any = await pm.getMetadata();
    const lanes: any[] = Array.isArray(metadata?.lanes) ? metadata.lanes : [];

    const pieces: PieceSpanInfo[] = [];
    const walkDir = async (dirOff: number, dirLen: number) => {
      if (!dirLen || dirLen <= 0) return;
      const entries = await cache.getDirectory(src, dirOff, dirLen, header);
      for (const e of entries) {
        if (e.runLength > 0) {
          const lane = lanes.length > 0 ? Math.floor(e.tileId / V02_LANE_STEP) : 0;
          const tileId = e.tileId - lane * V02_LANE_STEP;
          pieces.push({
            lane,
            laneName: lanes[lane]?.name ?? `lane_${lane}`,
            laneKind: lanes[lane]?.kind ?? 'columns',
            tileId,
            isTier0: tileId <= 20,
            start: header.tileDataOffset + e.offset,
            end: header.tileDataOffset + e.offset + e.length,
          });
        } else {
          await walkDir(header.leafDirectoryOffset + e.offset, e.length);
        }
      }
    };
    await walkDir(header.rootDirectoryOffset, header.rootDirectoryLength);
    return { header, metadata, pieces };
  } finally {
    fs.closeSync(fd);
  }
}

/**
 * Same-origin HTTP 206 Range router (`/__range_v02/<routeKey>`) supporting:
 * - Zero-copy read-only `fs.openSync` / `fs.readSync` serving from any disk path (0 file copies)
 * - Exact `(start, end, length, timestampMs)` byte-range recording per route
 * - Optional hold gate (`holdPredicate`) to deterministically test mid-flight column append frames
 * - Optional shared-link `50 Mbit/s` (`6,250,000 B/s`) + `50 ms` RTT network shaping
 */
async function attachSameOriginRangeRouter(page: Page) {
  const routes = new Map<string, { filePath: string; size: number }>();
  const logs: RecordedRangeRequest[] = [];
  let throttleConfig: { rttMs: number; bytesPerSec: number } | null = null;
  let nextLinkFreeMs = 0;
  let holdGate: {
    predicate: (req: RecordedRangeRequest) => boolean;
    releasePromise: Promise<void>;
    notifyHit: () => void;
  } | null = null;
  let faultInjector:
    | ((
        req: RecordedRangeRequest,
        buf: Buffer
      ) => { status?: number; body?: Buffer | string } | null)
    | null = null;

  await page.route('**/__range_v02/*', async (route) => {
    const req = route.request();
    const method = req.method();
    const urlObj = new URL(req.url());
    const routeKey = urlObj.pathname.replace(/^.*\/__range_v02\//, '');
    const entry = routes.get(routeKey);
    if (!entry) {
      await route.fulfill({ status: 404, body: 'Not found' });
      return;
    }

    const etag = `"sz-${entry.size}"`;
    if (method === 'HEAD') {
      await route.fulfill({
        status: 200,
        headers: {
          'Accept-Ranges': 'bytes',
          'Content-Length': String(entry.size),
          'Content-Type': 'application/octet-stream',
          ETag: etag,
        },
      });
      return;
    }

    let start = 0;
    let endExclusive = entry.size;
    let statusCode = 200;
    const headersMap = req.headers();
    const rangeHdr = headersMap['range'] ?? headersMap['Range'];
    if (typeof rangeHdr === 'string') {
      const m = /^bytes=(\d+)-(\d*)$/.exec(rangeHdr.trim());
      if (m) {
        start = parseInt(m[1], 10);
        const rawEnd = m[2] ? parseInt(m[2], 10) : entry.size - 1;
        endExclusive = Math.min(entry.size, rawEnd + 1);
        statusCode = 206;
      }
    }
    if (start >= entry.size || endExclusive <= start) {
      await route.fulfill({
        status: 416,
        headers: { 'Content-Range': `bytes */${entry.size}` },
      });
      return;
    }

    const length = endExclusive - start;
    const rec: RecordedRangeRequest = {
      routeKey,
      start,
      end: endExclusive,
      length,
      timestampMs: performance.now(),
    };
    logs.push(rec);

    if (holdGate && holdGate.predicate(rec)) {
      holdGate.notifyHit();
      await holdGate.releasePromise;
    }

    const throttle = throttleConfig;
    if (throttle) {
      // 1. Per-request RTT propagation latency (50 ms)
      await new Promise((r) => setTimeout(r, throttle.rttMs));
      // 2. Shared 50 Mbit/s (`6,250,000 B/s`) link pipe serialization across concurrent Range requests
      const txMs = (length / throttle.bytesPerSec) * 1000;
      const now = performance.now();
      const finishAt = Math.max(now, nextLinkFreeMs) + txMs;
      nextLinkFreeMs = finishAt;
      const waitMs = finishAt - now;
      if (waitMs > 0.5) {
        await new Promise((r) => setTimeout(r, waitMs));
      }
    }

    const fd = fs.openSync(entry.filePath, 'r');
    let buf: Buffer;
    try {
      buf = Buffer.allocUnsafe(length);
      fs.readSync(fd, buf, 0, length, start);
    } finally {
      fs.closeSync(fd);
    }

    if (faultInjector) {
      const fault = faultInjector(rec, buf);
      if (fault) {
        const fStatus = fault.status ?? statusCode;
        if (fStatus >= 400) {
          await route.fulfill({
            status: fStatus,
            headers: { 'Content-Type': 'text/plain' },
            body: typeof fault.body === 'string' ? fault.body : `Injected HTTP ${fStatus}`,
          });
          return;
        }
        if (Buffer.isBuffer(fault.body)) {
          buf = fault.body;
        }
      }
    }

    const respHeaders: Record<string, string> = {
      'Accept-Ranges': 'bytes',
      'Content-Type': 'application/octet-stream',
      'Content-Length': String(length),
      ETag: etag,
    };
    if (statusCode === 206) {
      respHeaders['Content-Range'] = `bytes ${start}-${endExclusive - 1}/${entry.size}`;
    }
    await route.fulfill({
      status: statusCode,
      headers: respHeaders,
      body: buf,
    });
  });

  return {
    registerFile(routeKey: string, filePath: string): string {
      const st = fs.statSync(filePath);
      routes.set(routeKey, { filePath, size: st.size });
      return `/__range_v02/${routeKey}`;
    },
    clearLogs() {
      logs.length = 0;
    },
    getLogs(routeKey?: string): RecordedRangeRequest[] {
      return routeKey ? logs.filter((l) => l.routeKey === routeKey) : [...logs];
    },
    setThrottle(cfg: { rttMs: number; bytesPerSec: number } | null) {
      throttleConfig = cfg;
      nextLinkFreeMs = performance.now();
    },
    setFaultInjector(
      fn:
        | ((
            req: RecordedRangeRequest,
            buf: Buffer
          ) => { status?: number; body?: Buffer | string } | null)
        | null
    ) {
      faultInjector = fn;
    },
    armHoldGate(predicate: (req: RecordedRangeRequest) => boolean) {
      let release!: () => void;
      let hitResolve!: () => void;
      const hitPromise = new Promise<void>((r) => {
        hitResolve = r;
      });
      const releasePromise = new Promise<void>((r) => {
        release = r;
      });
      holdGate = {
        predicate,
        releasePromise,
        notifyHit: () => hitResolve(),
      };
      return {
        waitForHit: () => hitPromise,
        release: () => {
          holdGate = null;
          release();
        },
      };
    },
    close: async () => {},
  };
}

async function compareCanvasPngs(
  page: Page,
  pngBase64A: string,
  pngBase64B: string
): Promise<{
  totalPixels: number;
  litPixelsA: number;
  litPixelsB: number;
  diffPixels: number;
  maxChannelDelta: number;
  distinctColorsB: number;
}> {
  return await page.evaluate(
    async ({ a, b }) => {
      async function decode(b64: string) {
        const res = await fetch(`data:image/png;base64,${b64}`);
        const bmp = await createImageBitmap(await res.blob());
        const c = new OffscreenCanvas(bmp.width, bmp.height);
        const ctx = c.getContext('2d')!;
        ctx.drawImage(bmp, 0, 0);
        return ctx.getImageData(0, 0, bmp.width, bmp.height).data;
      }
      const dA = await decode(a);
      const dB = await decode(b);
      let litPixelsA = 0;
      let litPixelsB = 0;
      let diffPixels = 0;
      let maxChannelDelta = 0;
      const colorSetB = new Set<number>();
      for (let i = 0; i < dA.length; i += 4) {
        const r1 = dA[i],
          g1 = dA[i + 1],
          b1 = dA[i + 2];
        const r2 = dB[i],
          g2 = dB[i + 1],
          b2 = dB[i + 2];
        if (Math.abs(r1 - 17) > 3 || Math.abs(g1 - 17) > 3 || Math.abs(b1 - 17) > 3) {
          litPixelsA++;
        }
        if (Math.abs(r2 - 17) > 3 || Math.abs(g2 - 17) > 3 || Math.abs(b2 - 17) > 3) {
          litPixelsB++;
          colorSetB.add((r2 << 16) | (g2 << 8) | b2);
        }
        const delta = Math.max(Math.abs(r1 - r2), Math.abs(g1 - g2), Math.abs(b1 - b2));
        if (delta > 0) {
          diffPixels++;
          if (delta > maxChannelDelta) maxChannelDelta = delta;
        }
      }
      return {
        totalPixels: dA.length >>> 2,
        litPixelsA,
        litPixelsB,
        diffPixels,
        maxChannelDelta,
        distinctColorsB: colorSetB.size,
      };
    },
    { a: pngBase64A, b: pngBase64B }
  );
}

function findFirstOverlap(
  reqs: ReadonlyArray<RecordedRangeRequest>,
  pieces: ReadonlyArray<PieceSpanInfo>
): { req: RecordedRangeRequest; piece: PieceSpanInfo } | null {
  for (let i = 0; i < reqs.length; i++) {
    const r = reqs[i];
    for (let j = 0; j < pieces.length; j++) {
      const p = pieces[j];
      if (r.start < p.end && p.start < r.end) {
        return { req: r, piece: p };
      }
    }
  }
  return null;
}

test.describe('Step 1 — .arrowtiles v0.2 Lanes, Unknown-Lane Skipping, Two-Tier Coalescer & Blink-Free Column Append', () => {
  test('Full Step 1 WebGPU E2E verification on real-builder v0.1/v0.2 fixtures & unknown-lane files (Intel iGPU)', async ({
    page,
  }) => {
    test.setTimeout(120_000);
    const rangeSrv = await attachSameOriginRangeRouter(page);
    try {
      const urlV01 = rangeSrv.registerFile(
        'real_v01.arrowtiles',
        path.join(FIXTURES_DIR, 'real_builder_v01.arrowtiles')
      );
      const urlV02 = rangeSrv.registerFile(
        'real_v02.arrowtiles',
        path.join(FIXTURES_DIR, 'real_builder_v02.arrowtiles')
      );
      const urlSmallPlain = rangeSrv.registerFile(
        'small_plain.arrowtiles',
        path.join(FIXTURES_DIR, 'small_plain.arrowtiles')
      );
      const urlSmallFirst = rangeSrv.registerFile(
        'small_unknown_first.arrowtiles',
        path.join(FIXTURES_DIR, 'small_unknown_first.arrowtiles')
      );
      const urlSmallMiddle = rangeSrv.registerFile(
        'small_unknown_middle.arrowtiles',
        path.join(FIXTURES_DIR, 'small_unknown_middle.arrowtiles')
      );
      const urlSmallLast = rangeSrv.registerFile(
        'small_unknown_last.arrowtiles',
        path.join(FIXTURES_DIR, 'small_unknown_last.arrowtiles')
      );

      const v02Info = await inspectArchivePieces(
        path.join(FIXTURES_DIR, 'real_builder_v02.arrowtiles')
      );

      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      const consoleWarnings: string[] = [];
      page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
      page.on('console', (m) => {
        if (m.type() === 'error' && !m.text().includes('favicon.ico')) {
          consoleErrors.push(m.text());
        }
        if (m.type() === 'warning') consoleWarnings.push(m.text());
      });

      await page.route('**/__v02_harness.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#111"><div id="stage" style="width:800px;height:500px"></div></body></html>`,
        });
      });
      await page.goto('/__v02_harness.html', { waitUntil: 'domcontentloaded' });

      // 0. GPU Coexistence Pre-Check + VRAM Lifecycle Instrumentation
      const igpuGuard = await page.evaluate(async (pref) => {
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: pref });
        if (!adapter) throw new Error('WebGPU adapter unavailable');
        const info: any = (adapter as any).info || {};
        return {
          vendor: String(info.vendor || '').toLowerCase(),
          architecture: String(info.architecture || ''),
          isFallbackAdapter: Boolean((adapter as any).isFallbackAdapter),
        };
      }, expectedPowerPref);
      console.log('[v0.2 E2E GPU Pre-Check]', JSON.stringify(igpuGuard));
      if (!allowDgpu) expect(igpuGuard.vendor).not.toBe('nvidia');
      expect(igpuGuard.isFallbackAdapter).toBe(false);

      const canvas = page.locator('canvas').first();

      // =======================================================================
      // 1. Gate 1: Real-Builder v0.1 vs v0.2 Exact Pixel & pickAt() Parity
      // =======================================================================
      await page.evaluate(
        async ({ url, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const stage = document.getElementById('stage')!;
          const plot = await Deepgraph.create(stage, {
            url,
            powerPreference: pref,
            detailOffset: 3,
            encoding: {
              color: { field: 'sort_val', scale: 'viridis', domain: [0, 240] },
              aggregation: 'points',
              pointShape: 'disc',
              pointSize: 3.5,
            },
          });
          (window as any).__plot = plot;
          (window as any).__diag = (plot as any)[INTERNAL_DIAGNOSTICS]();

          const deadline = performance.now() + 10_000;
          while (performance.now() < deadline) {
            const tm: any = (window as any).__diag.getTileManager();
            if (tm && tm.loadingTiles.size === 0 && tm.activeTiles.size === 19) break;
            await new Promise((r) => setTimeout(r, 15));
          }
          await new Promise((r) => setTimeout(r, 420)); // allow 300ms fadeAlpha & 280ms disc settle
        },
        { url: urlV01, pref: expectedPowerPref }
      );
      const pngV01 = (await canvas.screenshot({ type: 'png' })).toString('base64');

      // Find a rendered point on v0.1 for exact pickAt() comparison
      const v01Probe = await page.evaluate(async () => {
        const plot = (window as any).__plot;
        let hit: any = null;
        let hitCoord: [number, number] = [0, 0];
        for (let y = 80; y <= 420 && !hit; y += 20) {
          for (let x = 80; x <= 720 && !hit; x += 20) {
            const h = await plot.pickAt(x, y);
            if (h) {
              hit = {
                rowId: h.rowId,
                rowIdBigIntStr: h.rowIdBigInt !== undefined ? String(h.rowIdBigInt) : null,
                spatialX: h.spatialX,
                spatialY: h.spatialY,
                attributes: h.attributes,
              };
              hitCoord = [x, y];
            }
          }
        }
        plot.destroy();
        (window as any).__plot = null;
        return { hit, hitCoord };
      });
      expect(v01Probe.hit).not.toBeNull();

      // Now open real_builder_v02 with keepColumns: ['val_f32'] and identical view/encoding!
      rangeSrv.clearLogs();
      await page.evaluate(
        async ({ url, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const stage = document.getElementById('stage')!;
          const plot = await Deepgraph.create(stage, {
            url,
            powerPreference: pref,
            detailOffset: 3,
            keepColumns: ['val_f32'],
            encoding: {
              color: { field: 'sort_val', scale: 'viridis', domain: [0, 240] },
              aggregation: 'points',
              pointShape: 'disc',
              pointSize: 3.5,
            },
          });
          (window as any).__plot = plot;
          (window as any).__diag = (plot as any)[INTERNAL_DIAGNOSTICS]();

          const deadline = performance.now() + 10_000;
          while (performance.now() < deadline) {
            const tm: any = (window as any).__diag.getTileManager();
            if (tm && tm.loadingTiles.size === 0 && tm.activeTiles.size === 19) break;
            await new Promise((r) => setTimeout(r, 15));
          }
          await new Promise((r) => setTimeout(r, 420));
        },
        { url: urlV02, pref: expectedPowerPref }
      );
      const pngV02 = (await canvas.screenshot({ type: 'png' })).toString('base64');
      const parity01vs02 = await compareCanvasPngs(page, pngV01, pngV02);
      console.log('[1. Real-Builder v0.1 vs v0.2 Pixel Parity]', JSON.stringify(parity01vs02));
      expect(parity01vs02.litPixelsA).toBeGreaterThan(200);
      expect(parity01vs02.diffPixels).toBe(0);

      // Stationary shimmer check on v0.2 (`0.0000%`)
      await page.waitForTimeout(80);
      const pngV02Stationary = (await canvas.screenshot({ type: 'png' })).toString('base64');
      const shimmerCheck = await compareCanvasPngs(page, pngV02, pngV02Stationary);
      expect(shimmerCheck.diffPixels).toBe(0);

      // =======================================================================
      // 2. Gates 2 & 3: Frame-1 Active-Lane Isolation & Z=0..2 vs Z>=3 Batch Isolation
      // =======================================================================
      const frame1Reqs = rangeSrv
        .getLogs('real_v02.arrowtiles')
        .filter((r) => !(r.start === 0 && r.end === Math.min(16384, r.end)));
      const overlapsPiece = (r: RecordedRangeRequest, p: PieceSpanInfo) =>
        r.start < p.end && p.start < r.end;

      let lastTier0Idx = -1;
      let firstTier1Idx = Infinity;
      for (let i = 0; i < frame1Reqs.length; i++) {
        const req = frame1Reqs[i];
        const hitPieces = v02Info.pieces.filter((p) => overlapsPiece(req, p));
        // Only place (`0`) and sort_val (`2`) may be touched on Frame 1 (`0` keepColumns `val_f32` or `row_id` or `area`/`groups`)!
        for (const hp of hitPieces) {
          expect(['place', 'sort_val']).toContain(hp.laneName);
        }
        const hasT0 = hitPieces.some((p) => p.isTier0);
        const hasT1 = hitPieces.some((p) => !p.isTier0);
        expect(hasT0 && hasT1).toBe(false);
        if (hasT0) lastTier0Idx = Math.max(lastTier0Idx, i);
        if (hasT1) firstTier1Idx = Math.min(firstTier1Idx, i);
      }
      expect(lastTier0Idx).toBeGreaterThanOrEqual(0);
      expect(firstTier1Idx).toBeLessThan(Infinity);
      expect(lastTier0Idx).toBeLessThan(firstTier1Idx);

      // =======================================================================
      // 3. Gate 5: Hover (Active/Resident Lanes Only) vs Click/pickAt (All Columns, Trap M-4)
      // =======================================================================
      rangeSrv.clearLogs();
      const hoverAndPick = await page.evaluate(
        async ([hx, hy]) => {
          const plot = (window as any).__plot;
          let hoverPayload: any = null;
          const off = plot.on('hover', (ev: any) => {
            if (ev) {
              hoverPayload = {
                rowId: ev.rowId,
                rowIdBigIntStr: ev.rowIdBigInt !== undefined ? String(ev.rowIdBigInt) : null,
                attrKeys: Object.keys(ev.attributes).sort(),
              };
            }
          });
          const rect = document.querySelector('canvas')!.getBoundingClientRect();
          document.querySelector('canvas')!.dispatchEvent(
            new PointerEvent('pointermove', {
              clientX: rect.left + hx,
              clientY: rect.top + hy,
              bubbles: true,
            })
          );
          const deadline = performance.now() + 5000;
          while (!hoverPayload && performance.now() < deadline) {
            await new Promise((r) => setTimeout(r, 15));
          }
          off();
          return hoverPayload;
        },
        v01Probe.hitCoord
      );
      expect(hoverAndPick).not.toBeNull();
      expect(hoverAndPick.rowId).toBe(v01Probe.hit.rowId);
      expect(hoverAndPick.attrKeys).toEqual(['sort_val']);

      // Hover must have fetched ONLY `row_id` (`0` cold `val_i16`, `val_f32`, `val_f64`, `cat_group` bytes!)
      const hoverReqs = rangeSrv.getLogs('real_v02.arrowtiles');
      for (const req of hoverReqs) {
        const hitLanes = v02Info.pieces
          .filter((p) => overlapsPiece(req, p))
          .map((p) => p.laneName);
        for (const ln of hitLanes) {
          expect(ln).toBe('row_id');
        }
      }

      // Now full `pickAt()` on the exact same point must hydrate ALL 5 `"columns"` attributes (`0` hover poisoning!)
      const v02Pick = await page.evaluate(async ([hx, hy]) => {
        const h = await (window as any).__plot.pickAt(hx, hy);
        return h
          ? {
              rowId: h.rowId,
              rowIdBigIntStr: h.rowIdBigInt !== undefined ? String(h.rowIdBigInt) : null,
              spatialX: h.spatialX,
              spatialY: h.spatialY,
              attributes: h.attributes,
            }
          : null;
      }, v01Probe.hitCoord);
      expect(v02Pick).toEqual(v01Probe.hit);

      // =======================================================================
      // 4. Gate 4: Blink-Free Column Append, Mid-Flight Anti-Blank Hold & VRAM keepColumns
      // =======================================================================
      const valF32Pieces = v02Info.pieces.filter((p) => p.laneName === 'val_f32');
      rangeSrv.clearLogs();
      const gate = rangeSrv.armHoldGate((req) =>
        valF32Pieces.some((p) => overlapsPiece(req, p))
      );

      // Record slot spawnTimes BEFORE switching color to uncached `val_f32`
      const preAppendState = await page.evaluate(() => {
        const store = (window as any).__diag.tileStore;
        const spawnTimes: Record<string, number> = {};
        for (const s of store.slots) {
          if (s) spawnTimes[s.key] = s.spawnTime;
        }
        (window as any).__plot.setEncoding({
          color: { field: 'val_f32', scale: 'plasma', domain: [-60, 60] },
          aggregation: 'points',
          pointShape: 'disc',
          pointSize: 3.5,
        });
        return { spawnTimes, pending: store.hasPendingLanesState };
      });
      expect(preAppendState.pending).toBe(true);

      // Wait until the Range request for `val_f32` hits the server and is paused in-flight!
      await gate.waitForHit();
      await page.waitForTimeout(50);

      // Sample canvas MID-FLIGHT: must NOT flash blank (`0` lit pixels) and must match `pngV02` (`0` garbage buffer read)!
      const pngMidFlight = (await canvas.screenshot({ type: 'png' })).toString('base64');
      const midFlightCmp = await compareCanvasPngs(page, pngV02, pngMidFlight);
      expect(midFlightCmp.litPixelsB).toBe(parity01vs02.litPixelsB);
      expect(midFlightCmp.diffPixels).toBe(0);

      // Release server gate and wait for `val_f32` append to complete
      gate.release();
      const postAppendState = await page.evaluate(async () => {
        const diag = (window as any).__diag;
        const store = diag.tileStore;
        const deadline = performance.now() + 10_000;
        while (performance.now() < deadline) {
          if (!store.hasPendingLanesState && store.currentConfig.color.field === 'val_f32') {
            break;
          }
          await new Promise((r) => setTimeout(r, 15));
        }
        await new Promise((r) => setTimeout(r, 60));
        const spawnTimes: Record<string, number> = {};
        for (const s of store.slots) {
          if (s) spawnTimes[s.key] = s.spawnTime;
        }
        return {
          spawnTimes,
          colorField: store.currentConfig.color.field,
        };
      });
      expect(postAppendState.colorField).toBe('val_f32');
      // `0` 300ms fade blink: every resident GpuTileSlot kept its exact spawnTime!
      expect(postAppendState.spawnTimes).toEqual(preAppendState.spawnTimes);

      const pngValF32 = (await canvas.screenshot({ type: 'png' })).toString('base64');
      const valF32Cmp = await compareCanvasPngs(page, pngV02, pngValF32);
      expect(valF32Cmp.litPixelsB).toBeGreaterThan(200);
      expect(valF32Cmp.diffPixels).toBeGreaterThan(50);

      // Verify append fetched ONLY `val_f32` (`0` `place` or `sort_val` re-downloads!)
      const appendReqs = rangeSrv.getLogs('real_v02.arrowtiles');
      expect(appendReqs.length).toBeGreaterThan(0);
      for (const req of appendReqs) {
        const hitLanes = v02Info.pieces
          .filter((p) => overlapsPiece(req, p))
          .map((p) => p.laneName);
        for (const ln of hitLanes) {
          expect(ln).toBe('val_f32');
        }
      }

      // Switch to `cat_group`, wait for append, then switch BACK to `keepColumns`-retained `val_f32` (`0` Range reads!)
      await page.evaluate(async () => {
        const plot = (window as any).__plot;
        const store = (window as any).__diag.tileStore;
        plot.setEncoding({ color: 'cat_group', aggregation: 'points', pointShape: 'disc', pointSize: 3.5 });
        const deadline = performance.now() + 10_000;
        while (performance.now() < deadline) {
          if (!store.hasPendingLanesState && store.currentConfig.color.field === 'cat_group') break;
          await new Promise((r) => setTimeout(r, 15));
        }
      });
      rangeSrv.clearLogs();
      await page.evaluate(async () => {
        const plot = (window as any).__plot;
        plot.setEncoding({
          color: { field: 'val_f32', scale: 'plasma', domain: [-60, 60] },
          aggregation: 'points',
          pointShape: 'disc',
          pointSize: 3.5,
        });
        await new Promise((r) => setTimeout(r, 80));
      });
      expect(rangeSrv.getLogs('real_v02.arrowtiles').length).toBe(0);

      // Also verify blink-free x/y axis switch to uncached w=2 (val_i16) & w=8 (val_f64) packed lanes
      // WITH `transform: 'literal'` + immediate `plot.fitView()` held mid-flight:
      // - `0` `baseZoom` explosion or blank canvas while `val_i16`/`val_f64` are in flight!
      // - `0` `place` re-downloads!
      // - deferred `fitView()` frames the literal axes cleanly once `pendingLanes` promotes!
      const valI16Pieces = v02Info.pieces.filter((p) => p.laneName === 'val_i16');
      rangeSrv.clearLogs();
      const literalGate = rangeSrv.armHoldGate((req) =>
        valI16Pieces.some((p) => overlapsPiece(req, p))
      );
      const preLiteralPng = (await canvas.screenshot({ type: 'png' })).toString('base64');
      await page.evaluate(() => {
        const plot = (window as any).__plot;
        plot.setEncoding({
          x: { field: 'val_i16', transform: 'literal' },
          y: { field: 'val_f64', transform: 'literal' },
        });
        plot.fitView();
      });
      await literalGate.waitForHit();
      await page.waitForTimeout(50);

      // Mid-flight check: spatial points MUST stay visible at unchanged zoom (`0` blank flash, `0` deep-tile storm!)
      const midLiteralState = await page.evaluate(() => {
        const diag = (window as any).__diag;
        return {
          pending: diag.tileStore.hasPendingLanesState,
          camZoom: diag.camera.zoom,
        };
      });
      expect(midLiteralState.pending).toBe(true);
      expect(midLiteralState.camZoom).toBeCloseTo(1.61, 2);
      const midLiteralPng = (await canvas.screenshot({ type: 'png' })).toString('base64');
      const midLiteralCmp = await compareCanvasPngs(page, preLiteralPng, midLiteralPng);
      expect(midLiteralCmp.litPixelsB).toBeGreaterThan(200);
      expect(midLiteralCmp.diffPixels).toBe(0);

      literalGate.release();
      const postLiteralState = await page.evaluate(async () => {
        const store = (window as any).__diag.tileStore;
        const deadline = performance.now() + 10_000;
        while (performance.now() < deadline) {
          if (
            !store.hasPendingLanesState &&
            store.currentConfig.x.field === 'val_i16' &&
            store.currentConfig.y.field === 'val_f64'
          ) {
            break;
          }
          await new Promise((r) => setTimeout(r, 15));
        }
        await new Promise((r) => requestAnimationFrame(() => r(null)));
        return {
          camZoom: (window as any).__diag.camera.zoom,
          xField: store.currentConfig.x.field,
          yField: store.currentConfig.y.field,
        };
      });
      expect(postLiteralState.xField).toBe('val_i16');
      expect(postLiteralState.yField).toBe('val_f64');
      // Deferred `fitView()` framed the wider literal data range (`val_i16` span >> 2)
      expect(postLiteralState.camZoom).not.toBeCloseTo(1.61, 2);

      const axisAppendReqs = rangeSrv.getLogs('real_v02.arrowtiles');
      expect(axisAppendReqs.length).toBeGreaterThan(0);
      for (const req of axisAppendReqs) {
        const hitLanes = v02Info.pieces
          .filter((p) => overlapsPiece(req, p))
          .map((p) => p.laneName);
        for (const ln of hitLanes) {
          expect(['val_i16', 'val_f64']).toContain(ln);
        }
      }
      await page.evaluate(async () => {
        const plot = (window as any).__plot;
        plot.setEncoding({ x: null, y: null });
        plot.fitView();
        await new Promise((r) => setTimeout(r, 40));
      });

      // =======================================================================
      // 5. Gates 6 & 7: Lazy row_id Indexing (setFilteredRowIds) & getCategoryCounts (0 Tile-Skipping)
      // =======================================================================
      const filterAndGroups = await page.evaluate(async (targetIdStr: string) => {
        const plot = (window as any).__plot;
        const diag = (window as any).__diag;
        const tm = diag.getTileManager();
        // Clear rawPickCache so setFilteredRowIds must fetch row_id across uncached tiles on demand
        tm.clearRawPickTileCache(true, false);

        await plot.setFilteredRowIds([BigInt(targetIdStr)]);
        await new Promise((r) => setTimeout(r, 60));
        await plot.setFilteredRowIds(null);

        // Apply 0% unselectedOpacity category filter and prove 0 tiles are skipped (Adjustment 2)
        plot.setFilter({ categories: { cat_group: ['alpha'] }, unselectedOpacity: 0 });
        await new Promise((r) => setTimeout(r, 60));
        const counts = await plot.getCategoryCounts('cat_group');
        return {
          activeTileCount: tm.activeTiles.size,
          counts,
        };
      }, v01Probe.hit.rowIdBigIntStr ?? String(v01Probe.hit.rowId));

      expect(filterAndGroups.activeTileCount).toBe(19);
      expect(filterAndGroups.counts).not.toBeNull();
      expect(filterAndGroups.counts.hasGroupsLane).toBe(true);
      expect(filterAndGroups.counts.loadedTiles.length).toBe(19);
      expect(filterAndGroups.counts.loadedCounts).toEqual(filterAndGroups.counts.totalCounts);

      await page.evaluate(() => {
        (window as any).__plot.destroy();
        (window as any).__plot = null;
      });

      // =======================================================================
      // 6. Browser Unknown-Lane Skipping: small_plain vs small_unknown_{first,middle,last}
      // =======================================================================
      const renderSmallArchive = async (url: string) => {
        return await page.evaluate(
          async ({ u, pref }) => {
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
            const stage = document.getElementById('stage')!;
            const plot = await Deepgraph.create(stage, {
              url: u,
              powerPreference: pref,
              detailOffset: 5,
              encoding: {
                aggregation: 'points',
                pointShape: 'disc',
                pointSize: 2.5,
              },
            });
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const tm: any = diag.getTileManager();
            const deadline = performance.now() + 15_000;
            // Wait until PMTilesClient finishes AND RenderLoop uploads slots into TileGpuStore
            while (performance.now() < deadline) {
              if (
                tm.loadingTiles.size === 0 &&
                tm.activeTiles.size > 0 &&
                !tm.cacheChanged &&
                !diag.tileStore.hasPendingLanesState &&
                diag.tileStore.getActivePointsCount() > 0
              ) {
                break;
              }
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => r(null)));
            await new Promise((r) => setTimeout(r, 400));
            const activeTiles = tm.activeTiles.size;
            (window as any).__smallPlot = plot;
            return activeTiles;
          },
          { u: url, pref: expectedPowerPref }
        );
      };

      await renderSmallArchive(urlSmallPlain);
      const pngSmallPlain = (await canvas.screenshot({ type: 'png' })).toString('base64');
      await page.evaluate(() => {
        (window as any).__smallPlot.destroy();
        (window as any).__smallPlot = null;
      });

      for (const [routeKey, url, fileName] of [
        ['small_unknown_first.arrowtiles', urlSmallFirst, 'small_unknown_first.arrowtiles'],
        ['small_unknown_middle.arrowtiles', urlSmallMiddle, 'small_unknown_middle.arrowtiles'],
        ['small_unknown_last.arrowtiles', urlSmallLast, 'small_unknown_last.arrowtiles'],
      ] as const) {
        const info = await inspectArchivePieces(path.join(FIXTURES_DIR, fileName));
        const unknownPieces = info.pieces.filter(
          (p) => p.laneKind !== 'columns' && p.laneKind !== 'area' && p.laneKind !== 'groups'
        );
        expect(unknownPieces.length).toBeGreaterThanOrEqual(2);

        consoleWarnings.length = 0;
        rangeSrv.clearLogs();
        await renderSmallArchive(url);
        const pngUnk = (await canvas.screenshot({ type: 'png' })).toString('base64');
        await page.evaluate(() => {
          (window as any).__smallPlot.destroy();
          (window as any).__smallPlot = null;
        });

        const cmp = await compareCanvasPngs(page, pngSmallPlain, pngUnk);
        expect(cmp.litPixelsA).toBeGreaterThan(300);
        expect(cmp.diffPixels).toBe(0);

        const skipWarnings = consoleWarnings.filter((w) =>
          w.includes('Skipping 2 unknown v0.2 lane(s)')
        );
        expect(skipWarnings.length).toBe(1);

        const reqs = rangeSrv
          .getLogs(routeKey)
          .filter((r) => !(r.start === 0 && r.end === 16384));
        expect(findFirstOverlap(reqs, unknownPieces)).toBeNull();
      }

      // =======================================================================
      // 7. Gate 8: Deterministic GPU Memory Teardown (`liveDevices === 0, liveBytes === 0`)
      // =======================================================================
      const finalGpu = await page.evaluate(async () => {
        const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
        return getGpuStats();
      });
      console.log('[v0.2 Fast E2E Final GPU Stats]', JSON.stringify(finalGpu));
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

  test('Local read-only 50 Mbit/s, 50 ms RTT benchmark: lmsys.arrowtiles vs talk.arrowtiles (link_count after unknown lane 39) + arxiv/gaia_sample', async ({
    page,
  }) => {
    const lmsysPath = path.join(SIBLING_ASSETS_DIR, 'v02_test_files', 'lmsys.arrowtiles');
    const talkPath = path.join(SIBLING_ASSETS_DIR, 'links_text_v03', 'talk.arrowtiles');
    const arxivPath = path.join(SIBLING_ASSETS_DIR, 'links_text_v03', 'arxiv.arrowtiles');
    const lmsysSamplePath = path.join(
      SIBLING_ASSETS_DIR,
      'v02_test_files',
      'lmsys_sample.arrowtiles'
    );
    const gaiaSamplePath = path.join(
      SIBLING_ASSETS_DIR,
      'v02_test_files',
      'gaia_sample.arrowtiles'
    );
    const gaia30mPath = path.join(
      SIBLING_ASSETS_DIR,
      'v02_test_files',
      'gaia_30m_part_of_sky.arrowtiles'
    );

    test.skip(
      !fs.existsSync(lmsysPath) || !fs.existsSync(talkPath),
      'Local read-only v0.2 benchmark archives not present in sibling logs/assets/'
    );
    test.setTimeout(180_000);

    const rangeSrv = await attachSameOriginRangeRouter(page);
    try {
      const urlLmsys = rangeSrv.registerFile('lmsys.arrowtiles', lmsysPath);
      const urlTalk = rangeSrv.registerFile('talk.arrowtiles', talkPath);
      const urlArxiv = fs.existsSync(arxivPath)
        ? rangeSrv.registerFile('arxiv.arrowtiles', arxivPath)
        : null;
      const urlLmsysSample = fs.existsSync(lmsysSamplePath)
        ? rangeSrv.registerFile('lmsys_sample.arrowtiles', lmsysSamplePath)
        : null;
      const urlGaiaSample = fs.existsSync(gaiaSamplePath)
        ? rangeSrv.registerFile('gaia_sample.arrowtiles', gaiaSamplePath)
        : null;
      const urlGaia30m = fs.existsSync(gaia30mPath)
        ? rangeSrv.registerFile('gaia_30m_part_of_sky.arrowtiles', gaia30mPath)
        : null;

      // Inspect exact PMTiles directory spans of unknown lanes 39, 41, 42 in talk.arrowtiles!
      const talkInfo = await inspectArchivePieces(talkPath);
      const talkUnknownPieces = talkInfo.pieces.filter(
        (p) => p.lane === 39 || p.lane === 41 || p.lane === 42
      );
      const talkLinkCountPieces = talkInfo.pieces.filter((p) => p.lane === 40);
      expect(talkUnknownPieces.length).toBeGreaterThan(0);
      expect(talkLinkCountPieces.length).toBeGreaterThan(0);

      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      const consoleWarnings: string[] = [];
      page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
      page.on('console', (m) => {
        if (m.type() === 'error' && !m.text().includes('favicon.ico')) {
          consoleErrors.push(m.text());
        }
        if (m.type() === 'warning') consoleWarnings.push(m.text());
      });

      await page.route('**/__v02_wan_bench.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#111"><div id="stage" style="width:960px;height:600px"></div></body></html>`,
        });
      });
      await page.goto('/__v02_wan_bench.html', { waitUntil: 'domcontentloaded' });

      const urlWarmFixture = rangeSrv.registerFile(
        'warm_v02.arrowtiles',
        urlLmsysSample ? lmsysSamplePath : path.join(FIXTURES_DIR, 'real_builder_v02.arrowtiles')
      );
      await page.evaluate(
        async ({ pref, warmUrl }) => {
          const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
          installGpuStatsInstrumentation();
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const adapter = await navigator.gpu.requestAdapter({ powerPreference: pref });
          if (!adapter) throw new Error('WebGPU adapter unavailable');
          // Pre-warm Vite dev-server worker transform + Zstd WASM binary across worker pool so both
          // lmsys.arrowtiles and talk.arrowtiles measure network + decode TTFF symmetrically!
          const warm = await Deepgraph.create(document.getElementById('stage')!, {
            url: warmUrl,
            powerPreference: pref,
            detailOffset: 2,
          });
          const tm: any = (warm as any)[INTERNAL_DIAGNOSTICS]().getTileManager();
          const dl = performance.now() + 5000;
          while (performance.now() < dl && tm.loadingTiles.size > 0) {
            await new Promise((r) => setTimeout(r, 15));
          }
          warm.destroy();
        },
        { pref: expectedPowerPref, warmUrl: urlWarmFixture }
      );

      // Enable exact 50 Mbit/s (`6,250,000 B/s`) + 50 ms RTT throttling on the Range server!
      const WAN_50MBPS_50MS = { rttMs: 50, bytesPerSec: (50 * 1_000_000) / 8 };
      const canvas = page.locator('canvas').first();

      const runTimedFirstPicture = async (routeKey: string, url: string) => {
        rangeSrv.clearLogs();
        rangeSrv.setThrottle(WAN_50MBPS_50MS);

        const timing = await page.evaluate(
          async ({ u, pref }) => {
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
            const stage = document.getElementById('stage')!;
            const tStart = performance.now();
            const plot = await Deepgraph.create(stage, {
              url: u,
              powerPreference: pref,
              detailOffset: 2,
              encoding: {
                color: 'clusters_14',
                aggregation: 'points',
                pointShape: 'disc',
                pointSize: 1.5,
              },
            });
            (window as any).__benchPlot = plot;
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            (window as any).__benchDiag = diag;
            const tm: any = diag.getTileManager();
            const store: any = diag.tileStore;

            let firstPointsMs = -1;
            let firstPointsCount = 0;
            const deadline = performance.now() + 60_000;
            while (performance.now() < deadline) {
              const pts = store.getActivePointsCount();
              if (firstPointsMs < 0 && pts > 0) {
                await new Promise((r) => requestAnimationFrame(() => r(null)));
                firstPointsMs = performance.now() - tStart;
                firstPointsCount = store.getActivePointsCount();
              }
              if (pts > 0 && tm.loadingTiles.size === 0 && !store.hasPendingLanesState) {
                break;
              }
              await new Promise((r) => setTimeout(r, 10));
            }
            await new Promise((r) => requestAnimationFrame(() => r(null)));
            const overviewCompleteMs = performance.now() - tStart;
            return {
              firstPointsMs,
              firstPointsCount,
              overviewCompleteMs,
              overviewActiveTiles: tm.activeTiles.size,
              overviewActivePoints: store.getActivePointsCount(),
            };
          },
          { u: url, pref: expectedPowerPref }
        );

        const reqs = rangeSrv.getLogs(routeKey);
        const totalBytes = reqs.reduce((acc, r) => acc + r.length, 0);
        // Settle 300ms fadeAlpha & 280ms disc scale before exact pixel comparison
        await page.waitForTimeout(420);
        const png = (await canvas.screenshot({ type: 'png' })).toString('base64');
        return { ...timing, rangeRequests: reqs.length, bytesDownloaded: totalBytes, reqs, png };
      };

      // 1. Timed 50 Mbit/s, 50 ms run on `lmsys.arrowtiles` (166 MB)
      const lmsysBench = await runTimedFirstPicture('lmsys.arrowtiles', urlLmsys);
      await page.evaluate(() => {
        (window as any).__benchPlot.destroy();
        (window as any).__benchPlot = null;
      });

      // 2. Timed 50 Mbit/s, 50 ms run on `talk.arrowtiles` (859 MB, lanes 39, 41, 42 unknown; lane 40 link_count)
      consoleWarnings.length = 0;
      const talkBench = await runTimedFirstPicture('talk.arrowtiles', urlTalk);

      console.log(
        '[50 Mbit/s, 50 ms Benchmark — lmsys.arrowtiles]',
        JSON.stringify({
          firstPointsMs: Math.round(lmsysBench.firstPointsMs * 10) / 10,
          firstPointsCount: lmsysBench.firstPointsCount,
          overviewCompleteMs: Math.round(lmsysBench.overviewCompleteMs * 10) / 10,
          overviewActiveTiles: lmsysBench.overviewActiveTiles,
          overviewActivePoints: lmsysBench.overviewActivePoints,
          rangeRequests: lmsysBench.rangeRequests,
          bytesDownloaded: lmsysBench.bytesDownloaded,
        })
      );
      console.log(
        '[50 Mbit/s, 50 ms Benchmark — talk.arrowtiles]',
        JSON.stringify({
          firstPointsMs: Math.round(talkBench.firstPointsMs * 10) / 10,
          firstPointsCount: talkBench.firstPointsCount,
          overviewCompleteMs: Math.round(talkBench.overviewCompleteMs * 10) / 10,
          overviewActiveTiles: talkBench.overviewActiveTiles,
          overviewActivePoints: talkBench.overviewActivePoints,
          rangeRequests: talkBench.rangeRequests,
          bytesDownloaded: talkBench.bytesDownloaded,
        })
      );

      // Verify single console.warn naming lanes #39 'rows', #41 'links', #42 'content'
      const talkWarn = consoleWarnings.filter((w) =>
        w.includes('Skipping 3 unknown v0.2 lane(s)')
      );
      expect(talkWarn.length).toBe(1);
      expect(talkWarn[0]).toContain("#39 'rows'");
      expect(talkWarn[0]).toContain("#41 'links'");
      expect(talkWarn[0]).toContain("#42 'content'");

      // Verify ZERO Range requests overlapped unknown lanes 39, 41, or 42!
      expect(findFirstOverlap(talkBench.reqs, talkUnknownPieces)).toBeNull();

      // Verify talk.arrowtiles downloaded ~the same bytes as lmsys.arrowtiles (plus slightly larger directory, < 150 KiB delta!)
      const byteDelta = Math.abs(talkBench.bytesDownloaded - lmsysBench.bytesDownloaded);
      expect(byteDelta).toBeLessThan(150 * 1024);

      // Verify EXACT rendered pixel parity (`0` diff pixels!) between talk.arrowtiles and lmsys.arrowtiles!
      const parityTalkVsLmsys = await compareCanvasPngs(page, lmsysBench.png, talkBench.png);
      console.log(
        '[Pixel Parity — lmsys.arrowtiles vs talk.arrowtiles]',
        JSON.stringify(parityTalkVsLmsys)
      );
      expect(parityTalkVsLmsys.litPixelsA).toBeGreaterThan(20_000);
      expect(parityTalkVsLmsys.diffPixels).toBe(0);

      // 3. Color `talk.arrowtiles` by `link_count` (lane 40, positioned AFTER unknown lane 39!)
      rangeSrv.clearLogs();
      await page.evaluate(async () => {
        const plot = (window as any).__benchPlot;
        const store = (window as any).__benchDiag.tileStore;
        plot.setEncoding({
          color: { field: 'link_count', scale: 'plasma', domain: [0, 8] },
          aggregation: 'points',
          pointShape: 'disc',
          pointSize: 1.5,
        });
        const deadline = performance.now() + 30_000;
        while (performance.now() < deadline) {
          if (!store.hasPendingLanesState && store.currentConfig.color.field === 'link_count') {
            break;
          }
          await new Promise((r) => setTimeout(r, 15));
        }
        await new Promise((r) => setTimeout(r, 120));
      });
      const pngTalkLinkCount = (await canvas.screenshot({ type: 'png' })).toString('base64');
      const linkCountCmp = await compareCanvasPngs(page, talkBench.png, pngTalkLinkCount);
      console.log('[talk.arrowtiles colored by link_count (lane 40)]', JSON.stringify(linkCountCmp));
      expect(linkCountCmp.litPixelsB).toBeGreaterThan(20_000);
      expect(linkCountCmp.distinctColorsB).toBeGreaterThan(25);
      expect(linkCountCmp.diffPixels).toBeGreaterThan(10_000);

      const linkCountReqs = rangeSrv.getLogs('talk.arrowtiles');
      expect(linkCountReqs.length).toBeGreaterThan(0);
      expect(findFirstOverlap(linkCountReqs, talkUnknownPieces)).toBeNull();

      await page.evaluate(() => {
        (window as any).__benchPlot.destroy();
        (window as any).__benchPlot = null;
      });

      // 4. Unthrottled smoke & integrity checks on arxiv.arrowtiles, lmsys_sample.arrowtiles, and gaia_sample.arrowtiles (with "area" lanes)
      rangeSrv.setThrottle(null);

      if (urlArxiv) {
        const arxivInfo = await inspectArchivePieces(arxivPath);
        const arxivUnk = arxivInfo.pieces.filter(
          (p) => p.laneKind !== 'columns' && p.laneKind !== 'area' && p.laneKind !== 'groups'
        );
        rangeSrv.clearLogs();
        const arxivStats = await page.evaluate(
          async ({ u, pref }) => {
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
            const plot = await Deepgraph.create(document.getElementById('stage')!, {
              url: u,
              powerPreference: pref,
              encoding: {
                color: { field: 'link_count', scale: 'viridis', domain: [0, 20] },
                aggregation: 'points',
                pointShape: 'disc',
              },
            });
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const tm: any = diag.getTileManager();
            const deadline = performance.now() + 10_000;
            while (performance.now() < deadline) {
              if (
                tm.loadingTiles.size === 0 &&
                tm.activeTiles.size > 0 &&
                !tm.cacheChanged &&
                !diag.tileStore.hasPendingLanesState &&
                diag.tileStore.getActivePointsCount() > 0
              ) {
                break;
              }
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => r(null)));
            const pts = diag.tileStore.getActivePointsCount();
            plot.destroy();
            return { pts, schemaFields: plot.getMetadata()?.schemaFields ?? [] };
          },
          { u: urlArxiv, pref: expectedPowerPref }
        );
        expect(arxivStats.pts).toBeGreaterThan(1000);
        const arxivReqs = rangeSrv
          .getLogs('arxiv.arrowtiles')
          .filter((r) => !(r.start === 0 && r.end === 16384));
        expect(findFirstOverlap(arxivReqs, arxivUnk)).toBeNull();
      }

      if (urlLmsysSample) {
        const lmsysSampleRes = await page.evaluate(
          async ({ u, pref }) => {
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
            const plot = await Deepgraph.create(document.getElementById('stage')!, {
              url: u,
              powerPreference: pref,
              encoding: { color: 'model', aggregation: 'points', pointShape: 'disc' },
            });
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const tm: any = diag.getTileManager();
            const deadline = performance.now() + 10_000;
            while (performance.now() < deadline) {
              if (
                tm.loadingTiles.size === 0 &&
                tm.activeTiles.size > 0 &&
                !tm.cacheChanged &&
                !diag.tileStore.hasPendingLanesState &&
                diag.tileStore.getActivePointsCount() > 0
              ) {
                break;
              }
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => r(null)));
            const counts = await plot.getCategoryCounts('model');
            const pts = diag.tileStore.getActivePointsCount();
            plot.destroy();
            return { pts, hasGroupsLane: counts?.hasGroupsLane ?? false };
          },
          { u: urlLmsysSample, pref: expectedPowerPref }
        );
        expect(lmsysSampleRes.pts).toBeGreaterThan(1000);
        expect(lmsysSampleRes.hasGroupsLane).toBe(true);
      }

      if (urlGaiaSample) {
        const gaiaSampleRes = await page.evaluate(
          async ({ u, pref }) => {
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
            const plot = await Deepgraph.create(document.getElementById('stage')!, {
              url: u,
              powerPreference: pref,
              encoding: {
                pipeline: 'optical',
                color: { field: 'bp_rp', scale: 'coolwarm', domain: [-0.5, 2.5] },
                size: { field: 'phot_g_mean_mag', domain: [21, 5], range: [0.6, 3.0] },
              },
            });
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const tm: any = diag.getTileManager();
            const deadline = performance.now() + 10_000;
            while (performance.now() < deadline) {
              if (
                tm.loadingTiles.size === 0 &&
                tm.activeTiles.size > 0 &&
                !tm.cacheChanged &&
                !diag.tileStore.hasPendingLanesState &&
                diag.tileStore.getActivePointsCount() > 0
              ) {
                break;
              }
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => r(null)));
            const pts = diag.tileStore.getActivePointsCount();
            const version = plot.getMetadata()?.version;
            plot.destroy();
            return { pts, version };
          },
          { u: urlGaiaSample, pref: expectedPowerPref }
        );
        expect(gaiaSampleRes.version).toBe('0.2');
        expect(gaiaSampleRes.pts).toBeGreaterThan(5000);
      }

      if (urlGaia30m) {
        rangeSrv.clearLogs();
        const gaia30mRes = await page.evaluate(
          async ({ u, pref }) => {
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
            const plot = await Deepgraph.create(document.getElementById('stage')!, {
              url: u,
              powerPreference: pref,
              detailOffset: 2,
              encoding: {
                pipeline: 'optical',
                color: { field: 'bp_rp', scale: 'coolwarm', domain: [-0.5, 2.5] },
                size: { field: 'phot_g_mean_mag', domain: [21, 5], range: [0.6, 3.0] },
              },
            });
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const tm: any = diag.getTileManager();
            const deadline = performance.now() + 15_000;
            while (performance.now() < deadline) {
              if (
                tm.loadingTiles.size === 0 &&
                tm.activeTiles.size > 0 &&
                !tm.cacheChanged &&
                !diag.tileStore.hasPendingLanesState &&
                diag.tileStore.getActivePointsCount() > 0
              ) {
                break;
              }
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => r(null)));
            const pts = diag.tileStore.getActivePointsCount();
            const meta = plot.getMetadata();
            plot.destroy();
            return { pts, version: meta?.version, totalRows: meta?.totalRows };
          },
          { u: urlGaia30m, pref: expectedPowerPref }
        );
        const gaia30mBytes = rangeSrv
          .getLogs('gaia_30m_part_of_sky.arrowtiles')
          .reduce((a, r) => a + r.length, 0);
        console.log(
          '[gaia_30m_part_of_sky.arrowtiles (728 MB, partial sky + area grids)]',
          JSON.stringify({ ...gaia30mRes, bytesDownloaded: gaia30mBytes })
        );
        expect(gaia30mRes.version).toBe('0.2');
        expect(gaia30mRes.pts).toBeGreaterThan(10_000);
        // Only active Z=0..2 columns fetched (<< 15 MiB out of 728 MiB archive!)
        expect(gaia30mBytes).toBeLessThan(15 * 1024 * 1024);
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

  test('Audit combined fix-list verification (Items 1-8): 0 stationary worker jobs/s after colour/axis/filter+zoom, per-(tile,col) 500/404/damaged retries, 300-row 0.1 vs 0.2 categories & 0 Frame-1 row_ids, concurrent selection dedup, pending-axis canApplyFilterOnGpu, and hoverFields', async ({
    page,
  }) => {
    test.setTimeout(180_000);
    const rangeSrv = await attachSameOriginRangeRouter(page);
    try {
      const urlV01 = rangeSrv.registerFile(
        'fix_v01.arrowtiles',
        path.join(FIXTURES_DIR, 'real_builder_v01.arrowtiles')
      );
      const urlV02 = rangeSrv.registerFile(
        'fix_v02.arrowtiles',
        path.join(FIXTURES_DIR, 'real_builder_v02.arrowtiles')
      );
      const v02Info = await inspectArchivePieces(
        path.join(FIXTURES_DIR, 'real_builder_v02.arrowtiles')
      );

      const siblingSamplesDir = fs.existsSync(path.resolve(REPO_ROOT, '..', 'arrowtiles', 'samples'))
        ? path.resolve(REPO_ROOT, '..', 'arrowtiles', 'samples')
        : path.resolve(REPO_ROOT, '..', 'duckdb-arrowtiles', 'samples');
      const lmsysV01Path = path.join(siblingSamplesDir, 'lmsys_sample.arrowtiles');
      const lmsysV02Path = path.join(
        SIBLING_ASSETS_DIR,
        'v02_test_files',
        'lmsys_sample.arrowtiles'
      );
      const hasLmsysPair = fs.existsSync(lmsysV01Path) && fs.existsSync(lmsysV02Path);
      const urlLmsysV01 = hasLmsysPair
        ? rangeSrv.registerFile('lmsys_v01.arrowtiles', lmsysV01Path)
        : null;
      const urlLmsysV02 = hasLmsysPair
        ? rangeSrv.registerFile('lmsys_v02.arrowtiles', lmsysV02Path)
        : null;
      const lmsysV02Info = hasLmsysPair ? await inspectArchivePieces(lmsysV02Path) : null;

      const pageErrors: string[] = [];
      const consoleWarnings: string[] = [];
      page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
      page.on('console', (m) => {
        if (m.type() === 'warning') consoleWarnings.push(m.text());
      });

      await page.route('**/__v02_fixlist.html', async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><link rel="icon" href="data:,"></head><body style="margin:0;background:#111"><div id="stage" style="width:800px;height:500px"></div></body></html>`,
        });
      });
      await page.goto('/__v02_fixlist.html', { waitUntil: 'domcontentloaded' });

      // =====================================================================
      // ITEM 1: 0 worker jobs/sec at rest after colour change, axis change,
      // and filter ON/OFF, each followed by a zoom!
      // =====================================================================
      const item1Result = await page.evaluate(
        async ({ u, pref }) => {
          const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
          installGpuStatsInstrumentation();
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');

          const stage = document.getElementById('stage')!;
          const plot = await Deepgraph.create(stage, {
            url: u,
            powerPreference: pref,
            detailOffset: 0,
            encoding: {
              color: { field: 'sort_val', scale: 'viridis' },
              size: { field: 'sort_val', range: [2.0, 4.0] },
              aggregation: 'points',
              pointShape: 'disc',
            },
          });
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm: any = diag.getTileManager();
          const store: any = diag.tileStore;

          let workerJobs = 0;
          for (const w of tm.allWorkers) {
            const origPost = w.postMessage.bind(w);
            w.postMessage = (...args: any[]) => {
              workerJobs++;
              return origPost(...args);
            };
          }

          const waitIdle = async () => {
            const dl = performance.now() + 15_000;
            while (performance.now() < dl) {
              if (
                tm.loadingTiles.size === 0 &&
                !tm.hasPendingColumnAppends &&
                !tm.cacheChanged &&
                !store.hasPendingLanesState &&
                !store.isTransitioning &&
                !store.queuedAxes &&
                store.isDiscScaleSettled
              ) {
                break;
              }
              await new Promise((r) => setTimeout(r, 20));
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          };

          const measureRestJobs600ms = async () => {
            workerJobs = 0;
            await new Promise((r) => setTimeout(r, 600));
            return workerJobs;
          };

          await waitIdle();

          // 1a. Colour change (`sort_val` -> `val_f32`) followed by a zoom (`Z=0 -> Z=3`)
          plot.setEncoding({
            color: { field: 'val_f32', scale: 'plasma' },
            size: { field: 'val_f32', range: [2.0, 4.0] },
          });
          await waitIdle();
          plot.setViewport({ zoom: 14 });
          await waitIdle();
          const restJobsAfterColorZoom = await measureRestJobs600ms();
          const reqAfterColor = [...tm.requestedColumns].sort();

          // 1b. Axis change (spatial -> `val_i16`/`val_f64` -> back to spatial, waiting for 2s transition) followed by a zoom
          plot.fitView();
          await waitIdle();
          plot.setEncoding({ x: 'val_i16', y: 'val_f64' });
          await waitIdle(); // waits full 2s axis transition completion!
          const reqAfterChartSettle = [...tm.requestedColumns].sort();
          plot.setEncoding({ x: null, y: null });
          await waitIdle(); // waits full 2s return transition completion!
          plot.setViewport({ zoom: 14 });
          await waitIdle();
          const restJobsAfterAxisZoom = await measureRestJobs600ms();
          const reqAfterAxis = [...tm.requestedColumns].sort();

          // 1c. Filter switched ON (`val_i16`) and OFF (`null`), followed by a zoom
          plot.fitView();
          await waitIdle();
          plot.setFilter({ ranges: { val_i16: [-10_000, 10_000] } });
          await waitIdle();
          plot.setFilter(null);
          await waitIdle();
          plot.setViewport({ zoom: 14 });
          await waitIdle();
          const restJobsAfterFilterZoom = await measureRestJobs600ms();
          const reqAfterFilter = [...tm.requestedColumns].sort();

          plot.destroy();
          return {
            restJobsAfterColorZoom,
            restJobsAfterAxisZoom,
            restJobsAfterFilterZoom,
            reqAfterColor,
            reqAfterChartSettle,
            reqAfterAxis,
            reqAfterFilter,
          };
        },
        { u: urlV02, pref: expectedPowerPref }
      );
      console.log('[Item 1 Stationary Worker Jobs]', JSON.stringify(item1Result));
      expect(item1Result.restJobsAfterColorZoom).toBe(0);
      expect(item1Result.restJobsAfterAxisZoom).toBe(0);
      expect(item1Result.restJobsAfterFilterZoom).toBe(0);
      expect(item1Result.reqAfterColor).toEqual(['val_f32', 'xy_u16']);
      expect(item1Result.reqAfterAxis).toEqual(['val_f32', 'xy_u16']);
      expect(item1Result.reqAfterFilter).toEqual(['val_f32', 'xy_u16']);

      // =====================================================================
      // ITEM 5 & ITEM 8: `canApplyFilterOnGpu` during pending axis load,
      // plus `hoverFields` (default active-only vs named list vs `'all'`)
      // =====================================================================
      const valI16Pieces = v02Info.pieces.filter((p) => p.laneName === 'val_i16');
      const axisHold = rangeSrv.armHoldGate((req) => findFirstOverlap([req], valI16Pieces) !== null);

      const item5CheckP = page.evaluate(
        async ({ u01, u02, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const stage = document.getElementById('stage')!;
          // First check v0.1 truth on the exact same axis switch + 2-extra-column filter,
          // and locate a deterministic point screen coordinate before opening p02!
          const p01 = await Deepgraph.create(stage, {
            url: u01,
            powerPreference: pref,
            encoding: {
              color: 'sort_val',
              size: 'sort_val',
              aggregation: 'points',
              pointShape: 'disc',
              pointSize: 4.0,
            },
          });
          await new Promise<void>((resolve) => {
            const off = p01.on('telemetry', (snap) => {
              if (snap.activePoints > 0 && snap.activeTiles >= 1) {
                off();
                resolve();
              }
            });
          });
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          let foundHit: { x: number; y: number; clickKeys: string[] } | null = null;
          for (let y = 120; y <= 380 && !foundHit; y += 20) {
            for (let x = 160; x <= 640 && !foundHit; x += 20) {
              const h = await p01.pickAt(x, y);
              if (h) {
                foundHit = {
                  x: Math.round(h.screenX),
                  y: Math.round(h.screenY),
                  clickKeys: Object.keys(h.attributes).sort(),
                };
              }
            }
          }
          p01.setEncoding({ x: 'val_i16', y: 'val_f64' });
          const v01CanTwoExtra = p01.canApplyFilterOnGpu({
            ranges: { val_f32: [-100, 100], cat_group: [0, 2] },
          });
          p01.destroy();

          const p02 = await Deepgraph.create(stage, {
            url: u02,
            powerPreference: pref,
            encoding: {
              color: 'sort_val',
              size: 'sort_val',
              aggregation: 'points',
              pointShape: 'disc',
              pointSize: 3.0,
            },
          });
          (window as any).__item5Plot = p02;
          const beforeAxisSwitch = p02.canApplyFilterOnGpu({
            ranges: { val_f32: [-100, 100], cat_group: [0, 2] },
          });
          // Trigger axis change (`val_i16` will pause in holdGate while `pendingLanes` is active!)
          p02.setEncoding({ x: 'val_i16', y: 'val_f64' });
          const duringPendingAxisLoad = p02.canApplyFilterOnGpu({
            ranges: { val_f32: [-100, 100], cat_group: [0, 2] },
          });
          return { v01CanTwoExtra, beforeAxisSwitch, duringPendingAxisLoad, foundHit };
        },
        { u01: urlV01, u02: urlV02, pref: expectedPowerPref }
      );
      await axisHold.waitForHit();
      const item5Res = await item5CheckP;
      axisHold.release();
      expect(item5Res.beforeAxisSwitch).toBe(true);
      expect(item5Res.v01CanTwoExtra).toBe(false);
      expect(item5Res.duringPendingAxisLoad).toBe(false);
      const hitTarget = item5Res.foundHit;
      expect(hitTarget).not.toBeNull();
      expect(hitTarget!.clickKeys.length).toBe(5); // all 5 user columns on full pickAt/click

      // Reset back to spatial axes (first verifying `canApplyFilterOnGpu` returns `true` immediately
      // on `Chart -> Spatial + new unloaded size 'val_f32'` while `pendingLanes` is in flight, matching `v0.1`!)
      // and test Item 8 (`hoverFields`) on live GPU canvas hover BEFORE any full `pickAt` warms `allColLanes`!
      const duringReturnToSpatialCanTwoExtra = await page.evaluate(async () => {
        const plot = (window as any).__item5Plot;
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const tm = diag.getTileManager();
        const store = diag.tileStore;
        // Wait for the chart axes `val_i16` / `val_f64` to promote into `currentConfig` first
        let dl = performance.now() + 10_000;
        while (performance.now() < dl && store.hasPendingLanesState) {
          await new Promise((r) => setTimeout(r, 20));
        }
        plot.setEncoding({
          x: null,
          y: null,
          color: 'sort_val',
          size: 'val_f32',
          aggregation: 'points',
          pointShape: 'disc',
          pointSize: 4.0,
        });
        const canDuringReturnToSpatial = plot.canApplyFilterOnGpu({
          ranges: { cat_group: [0, 2], sort_val: [-100, 100] },
        });
        dl = performance.now() + 10_000;
        while (performance.now() < dl) {
          if (
            tm.loadingTiles.size === 0 &&
            !tm.hasPendingColumnAppends &&
            !store.hasPendingLanesState &&
            !store.isTransitioning &&
            store.getActivePointsCount() > 0
          ) {
            break;
          }
          await new Promise((r) => setTimeout(r, 20));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        return canDuringReturnToSpatial;
      });
      expect(duringReturnToSpatialCanTwoExtra).toBe(true);

      const stageBox = await page.locator('#stage').boundingBox();
      expect(stageBox).not.toBeNull();
      const hoverScreenX = stageBox!.x + hitTarget!.x;
      const hoverScreenY = stageBox!.y + hitTarget!.y;

      const probeHoverFields = async (hoverOpt: string[] | 'all' | null) => {
        await page.mouse.move(stageBox!.x + 2, stageBox!.y + 2);
        await page.evaluate(
          (opt) => {
            const plot = (window as any).__item5Plot;
            plot.setHoverFields(opt as any);
            (window as any).__lastHoverKeys = null;
            if (!(window as any).__hoverUnsub) {
              (window as any).__hoverUnsub = plot.on('hover', (ev: any) => {
                if (ev) (window as any).__lastHoverKeys = Object.keys(ev.attributes).sort();
              });
            }
          },
          hoverOpt
        );
        await page.waitForTimeout(60);
        await page.mouse.move(hoverScreenX, hoverScreenY);
        await expect
          .poll(
            async () => {
              await page.mouse.move(hoverScreenX, hoverScreenY);
              return await page.evaluate(() => (window as any).__lastHoverKeys);
            },
            { timeout: 5000, intervals: [60, 80, 100] }
          )
          .not.toBeNull();
        return (await page.evaluate(() => (window as any).__lastHoverKeys)) as string[];
      };

      const defaultHoverKeys = await probeHoverFields(null);
      expect(defaultHoverKeys).toEqual(['sort_val', 'val_f32']); // 2 active fields only!

      const namedHoverKeys = await probeHoverFields(['val_i16', 'cat_group', 'nonexistent_col']);
      expect(namedHoverKeys).toEqual(['cat_group', 'sort_val', 'val_f32', 'val_i16']);

      const allHoverKeys = await probeHoverFields('all');
      expect(allHoverKeys).toEqual(hitTarget!.clickKeys); // all 5 schema fields!

      await page.evaluate(() => {
        (window as any).__hoverUnsub?.();
        (window as any).__hoverUnsub = null;
        (window as any).__item5Plot.destroy();
        (window as any).__item5Plot = null;
      });

      // =====================================================================
      // ITEM 2: Failing column on live WebGPU (`500`, `404`, and `1 damaged piece`)
      // - At most 4 tries per (tile, column) with growing pauses
      // - Warning names tile and column; `deadTiles` stays empty (0)
      // - Other tiles change colour; `'error'` event if NO tile could load
      // - Tile with bad column still appears in all other colours
      // - Bad column is tried again and succeeds when picked later!
      // =====================================================================
      const valF32Pieces = v02Info.pieces.filter((p) => p.laneName === 'val_f32');
      const rootValF32Piece = valF32Pieces.find((p) => p.tileId === 0)!;
      const tier1ValF32Pieces = valF32Pieces.filter((p) => !p.isTier0);
      expect(rootValF32Piece).toBeDefined();
      expect(tier1ValF32Pieces.length).toBeGreaterThan(0);

      await page.evaluate(
        async ({ u, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: u,
            powerPreference: pref,
            detailOffset: 3, // loads all 19 tiles (Z=0..3, 240 rows = 170 Tier-0 + 70 Tier-1)
            encoding: {
              color: { field: 'sort_val', scale: 'viridis' },
              size: { field: 'sort_val', range: [2.0, 4.0] },
              aggregation: 'points',
              pointShape: 'disc',
            },
          });
          (window as any).__failPlot = plot;
          (window as any).__failErrors = [] as string[];
          plot.on('error', (err) => (window as any).__failErrors.push(err.message));
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const store = diag.tileStore;
          const dl = performance.now() + 10_000;
          while (performance.now() < dl) {
            if (
              tm.loadingTiles.size === 0 &&
              store.getActivePointsCount() === 240 &&
              !store.hasPendingLanesState
            ) {
              break;
            }
            await new Promise((r) => setTimeout(r, 20));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        },
        { u: urlV02, pref: expectedPowerPref }
      );

      // 2A: HTTP 500 across ALL tiles for `val_f32` -> <= 4 tries, warning naming tile+col, `error` event emitted!
      consoleWarnings.length = 0;
      const attempts500: number[] = [];
      rangeSrv.setFaultInjector((req) => {
        if (findFirstOverlap([req], valF32Pieces)) {
          attempts500.push(req.timestampMs);
          return { status: 500 };
        }
        return null;
      });

      const res500 = await page.evaluate(async () => {
        const plot = (window as any).__failPlot;
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const tm = diag.getTileManager();
        const store = diag.tileStore;
        (window as any).__failErrors.length = 0;
        plot.setEncoding({ color: { field: 'val_f32', scale: 'plasma' } });
        const dl = performance.now() + 15_000;
        while (performance.now() < dl) {
          if (!tm.hasPendingColumnAppends && !store.hasPendingLanesState) break;
          await new Promise((r) => setTimeout(r, 40));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        return {
          errors: [...(window as any).__failErrors],
          deadTiles: tm.deadTiles.size,
          activePoints: store.getActivePointsCount(),
          drawnColor: store.currentConfig.color.field,
        };
      });
      expect(res500.errors.length).toBe(1);
      expect(res500.errors[0]).toContain('val_f32');
      expect(res500.deadTiles).toBe(0);
      expect(res500.activePoints).toBe(240);
      expect(res500.drawnColor).toBe('sort_val');
      expect(
        consoleWarnings.some((w) => w.includes('0/0/0') && w.includes('val_f32'))
      ).toBe(true);
      const count500AtRest = attempts500.length;
      await page.waitForTimeout(350);
      expect(attempts500.length).toBe(count500AtRest); // 0 retries at rest!

      // 2B: HTTP 404 on Tier-1 (`Z=3`, 70 rows) `val_f32` while Tier-0 (`Z=0..2`, 170 rows) succeeds!
      consoleWarnings.length = 0;
      const tier1Timestamps404: number[] = [];
      rangeSrv.setFaultInjector((req) => {
        if (findFirstOverlap([req], tier1ValF32Pieces)) {
          tier1Timestamps404.push(req.timestampMs);
          return { status: 404 };
        }
        return null;
      });

      const res404Partial = await page.evaluate(async () => {
        const plot = (window as any).__failPlot;
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const tm = diag.getTileManager();
        const store = diag.tileStore;
        (window as any).__failErrors.length = 0;
        plot.setEncoding({ color: { field: 'val_f32', scale: 'plasma' } });
        const dl = performance.now() + 15_000;
        while (performance.now() < dl) {
          if (!tm.hasPendingColumnAppends && !store.hasPendingLanesState) break;
          await new Promise((r) => setTimeout(r, 40));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        return {
          errors: [...(window as any).__failErrors],
          deadTiles: tm.deadTiles.size,
          activePointsInValF32: store.getActivePointsCount(),
          drawnColor: store.currentConfig.color.field,
        };
      });
      expect(res404Partial.errors).toEqual([]); // 170 points in Z=0..2 succeeded!
      expect(res404Partial.drawnColor).toBe('val_f32'); // The other tiles changed colour!
      expect(res404Partial.activePointsInValF32).toBe(170);
      expect(res404Partial.deadTiles).toBe(0);
      expect(consoleWarnings.some((w) => w.includes('3/') && w.includes('val_f32'))).toBe(true);

      // Switch to `val_i16` -> ALL 19 tiles (including the Z=3 tiles with bad `val_f32`) appear (`240` rows)!
      const resOtherColorAfter404 = await page.evaluate(async () => {
        const plot = (window as any).__failPlot;
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const tm = diag.getTileManager();
        const store = diag.tileStore;
        plot.setEncoding({ color: { field: 'val_i16', scale: 'viridis' } });
        const dl = performance.now() + 10_000;
        while (performance.now() < dl) {
          if (
            !tm.hasPendingColumnAppends &&
            !store.hasPendingLanesState &&
            store.currentConfig.color.field === 'val_i16'
          ) {
            break;
          }
          await new Promise((r) => setTimeout(r, 25));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        return {
          activePoints: store.getActivePointsCount(),
          drawnColor: store.currentConfig.color.field,
        };
      });
      expect(resOtherColorAfter404.drawnColor).toBe('val_i16');
      expect(resOtherColorAfter404.activePoints).toBe(240);

      // 2C: One damaged piece (corrupt Zstd XXH64 checksum on tile `0/0/0` `val_f64`, `10` rows)
      // while the other `18` tiles (`230` rows) succeed!
      const valF64Pieces = v02Info.pieces.filter((p) => p.laneName === 'val_f64');
      const rootValF64Piece = valF64Pieces.find((p) => p.tileId === 0)!;
      expect(rootValF64Piece).toBeDefined();
      consoleWarnings.length = 0;
      const damagedRootTimestamps: number[] = [];
      rangeSrv.setFaultInjector((req, buf) => {
        if (req.start < rootValF64Piece.end && rootValF64Piece.start < req.end) {
          damagedRootTimestamps.push(req.timestampMs);
          const mutated = Buffer.from(buf);
          const corruptPos = Math.min(mutated.length - 1, rootValF64Piece.end - req.start - 1);
          mutated[corruptPos] ^= 0xff;
          return { body: mutated };
        }
        return null;
      });

      const resDamaged = await page.evaluate(async () => {
        const plot = (window as any).__failPlot;
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const tm = diag.getTileManager();
        const store = diag.tileStore;
        (window as any).__failErrors.length = 0;
        plot.setEncoding({ color: { field: 'val_f64', scale: 'turbo' } });
        const dl = performance.now() + 15_000;
        while (performance.now() < dl) {
          if (!tm.hasPendingColumnAppends && !store.hasPendingLanesState) break;
          await new Promise((r) => setTimeout(r, 40));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        return {
          errors: [...(window as any).__failErrors],
          deadTiles: tm.deadTiles.size,
          rootTileRows: tm.activeTiles.get('0/0/0')?.numRows ?? 0,
          activePointsInValF64: store.getActivePointsCount(),
          drawnColor: store.currentConfig.color.field,
        };
      });
      expect(damagedRootTimestamps.length).toBe(4);
      const pause1 = damagedRootTimestamps[1] - damagedRootTimestamps[0];
      const pause2 = damagedRootTimestamps[2] - damagedRootTimestamps[1];
      const pause3 = damagedRootTimestamps[3] - damagedRootTimestamps[2];
      expect(pause2).toBeGreaterThan(pause1);
      expect(pause3).toBeGreaterThan(pause2);
      expect(resDamaged.errors).toEqual([]);
      expect(resDamaged.drawnColor).toBe('val_f64'); // Other 18 tiles changed colour!
      expect(resDamaged.rootTileRows).toBeGreaterThan(0);
      expect(resDamaged.activePointsInValF64).toBe(240 - resDamaged.rootTileRows);
      expect(resDamaged.deadTiles).toBe(0);
      expect(consoleWarnings.some((w) => w.includes('0/0/0') && w.includes('val_f64'))).toBe(true);

      // While faultInjector is STILL active on `(0/0/0, val_f64)`, verify that unrelated `setViewOptions`,
      // `setFilter`, and switching AWAY to `sort_val` do NOT trigger a 5th retry on `(0/0/0, val_f64)`!
      await page.evaluate(async () => {
        const plot = (window as any).__failPlot;
        plot.setViewOptions({ pointSize: 2.5 });
        plot.setFilter({ rect: { minX: -10, maxX: 10, minY: -10, maxY: 10 } });
        plot.setFilter(null);
        await new Promise((r) => setTimeout(r, 120));
      });
      expect(damagedRootTimestamps.length).toBe(4);

      // Switch to `sort_val` -> tile `0/0/0` still appears (`240` rows)!
      // Then clear faultInjector and pick `val_f64` again later -> `val_f64` is tried again and all `240` rows appear!
      rangeSrv.setFaultInjector(null);
      const resRecover = await page.evaluate(async () => {
        const plot = (window as any).__failPlot;
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const tm = diag.getTileManager();
        const store = diag.tileStore;

        plot.setEncoding({ color: { field: 'sort_val', scale: 'viridis' } });
        let dl = performance.now() + 10_000;
        while (performance.now() < dl) {
          if (
            !tm.hasPendingColumnAppends &&
            !store.hasPendingLanesState &&
            store.currentConfig.color.field === 'sort_val'
          ) {
            break;
          }
          await new Promise((r) => setTimeout(r, 25));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const pointsInSortVal = store.getActivePointsCount();

        // Pick `val_f64` AND `val_f32` later now that server works -> both retry and load all 240 points!
        plot.setEncoding({ color: { field: 'val_f64', scale: 'turbo' } });
        dl = performance.now() + 10_000;
        while (performance.now() < dl) {
          if (
            !tm.hasPendingColumnAppends &&
            !store.hasPendingLanesState &&
            store.currentConfig.color.field === 'val_f64'
          ) {
            break;
          }
          await new Promise((r) => setTimeout(r, 25));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const pointsInRecoveredValF64 = store.getActivePointsCount();

        plot.setEncoding({ color: { field: 'val_f32', scale: 'plasma' } });
        dl = performance.now() + 10_000;
        while (performance.now() < dl) {
          if (
            !tm.hasPendingColumnAppends &&
            !store.hasPendingLanesState &&
            store.currentConfig.color.field === 'val_f32'
          ) {
            break;
          }
          await new Promise((r) => setTimeout(r, 25));
        }
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const pointsInRecoveredValF32 = store.getActivePointsCount();

        plot.destroy();
        (window as any).__failPlot = null;
        return { pointsInSortVal, pointsInRecoveredValF64, pointsInRecoveredValF32 };
      });
      expect(resRecover.pointsInSortVal).toBe(240);
      expect(resRecover.pointsInRecoveredValF64).toBe(240);
      expect(resRecover.pointsInRecoveredValF32).toBe(240);

      // 2D: Initial-load 0-tile column failure (`Deepgraph.create` opened directly on HTTP 500 `val_f32`
      // when `pendingLanes === null`) must emit `'error'`, keep `deadTiles.size === 0`, and render all
      // `240` rows as soon as the user switches to `sort_val`!
      rangeSrv.setFaultInjector((req) => (findFirstOverlap([req], valF32Pieces) ? { status: 500 } : null));
      const resInitialFail = await page.evaluate(
        async ({ u, pref }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const errs: string[] = [];
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: u,
            powerPreference: pref,
            detailOffset: 3,
            encoding: {
              color: { field: 'val_f32', scale: 'plasma' },
              size: { field: 'x_u16', range: [2.0, 4.0] },
              aggregation: 'points',
              pointShape: 'disc',
            },
          });
          plot.on('error', (e) => errs.push(e.message));
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const store = diag.tileStore;
          let dl = performance.now() + 15_000;
          while (performance.now() < dl) {
            if (tm.loadingTiles.size === 0 && !tm.hasPendingColumnAppends && errs.length > 0) {
              break;
            }
            await new Promise((r) => setTimeout(r, 40));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          const deadAfterFail = tm.deadTiles.size;
          const ptsDuringFail = store.getActivePointsCount();

          // Switch to healthy `sort_val` -> all 240 rows appear!
          plot.setEncoding({ color: { field: 'sort_val', scale: 'viridis' } });
          dl = performance.now() + 10_000;
          while (performance.now() < dl) {
            if (!tm.hasPendingColumnAppends && !store.hasPendingLanesState && store.getActivePointsCount() === 240) {
              break;
            }
            await new Promise((r) => setTimeout(r, 25));
          }
          const ptsInSortVal = store.getActivePointsCount();
          plot.destroy();
          return { errs, deadAfterFail, ptsDuringFail, ptsInSortVal };
        },
        { u: urlV02, pref: expectedPowerPref }
      );
      rangeSrv.setFaultInjector(null);
      expect(resInitialFail.errs.length).toBe(1);
      expect(resInitialFail.errs[0]).toContain('val_f32');
      expect(resInitialFail.deadAfterFail).toBe(0);
      expect(resInitialFail.ptsDuringFail).toBe(0);
      expect(resInitialFail.ptsInSortVal).toBe(240);

      // =====================================================================
      // ITEM 3 & ITEM 4:
      // - First picture downloads NO `row_id`s (even with `enableRowIdIndex: true`)
      // - Concurrent selection calls at once + subsequent calls never double-count (`0.1` & `0.2`)
      // - Same 300 rows give the exact same categories in `0.1` and `0.2`, both with
      //   `enableRowIdIndex: true` from start and when switched on later!
      // =====================================================================
      const pairV01Url = hasLmsysPair ? urlLmsysV01! : urlV01;
      const pairV02Url = hasLmsysPair ? urlLmsysV02! : urlV02;
      const pairV02Route = hasLmsysPair ? 'lmsys_v02.arrowtiles' : 'fix_v02.arrowtiles';
      const pairV02Pieces = hasLmsysPair ? lmsysV02Info!.pieces : v02Info.pieces;
      const pairRowIdPieces = pairV02Pieces.filter(
        (p) => p.laneKind === 'columns' && p.laneName === 'row_id'
      );
      expect(pairRowIdPieces.length).toBeGreaterThan(0);

      rangeSrv.clearLogs();
      const firstPicRes = await page.evaluate(
        async ({ u02, pref, isLmsys }) => {
          const { Deepgraph } = await import('/src/index.ts');
          const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
          const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: u02,
            powerPreference: pref,
            enableRowIdIndex: true, // ON from the start (like pydeepgraph!)
            detailOffset: 2,
            encoding: {
              color: isLmsys ? 'num_of_tokens' : 'sort_val',
              aggregation: 'points',
              pointShape: 'disc',
            },
          });
          const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
          const tm = diag.getTileManager();
          const store = diag.tileStore;
          const dl = performance.now() + 15_000;
          while (performance.now() < dl) {
            if (
              tm.loadingTiles.size === 0 &&
              store.getActivePointsCount() > 0 &&
              !store.hasPendingLanesState
            ) {
              break;
            }
            await new Promise((r) => setTimeout(r, 20));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          const pts = store.getActivePointsCount();
          plot.destroy();
          return { pts };
        },
        { u02: pairV02Url, pref: expectedPowerPref, isLmsys: hasLmsysPair }
      );
      expect(firstPicRes.pts).toBeGreaterThan(100);
      const firstPicReqs = rangeSrv.getLogs(pairV02Route);
      expect(findFirstOverlap(firstPicReqs, pairRowIdPieces)).toBeNull(); // 0 row_id bytes on first picture!

      const runCategoriesAndSelectionParity = async (
        archiveUrl: string,
        enableFromStart: boolean,
        sampleRowIds: number[] | null
      ) => {
        return await page.evaluate(
          async ({ u, pref, fromStart, targetIds, isLmsys }) => {
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
            const plot = await Deepgraph.create(document.getElementById('stage')!, {
              url: u,
              powerPreference: pref,
              enableRowIdIndex: fromStart,
              detailOffset: 1,
              encoding: {
                color: isLmsys ? 'num_of_tokens' : 'sort_val',
                aggregation: 'points',
                pointShape: 'disc',
              },
            });
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const tm = diag.getTileManager();
            const store = diag.tileStore;
            const filtRes = diag.filterResources;

            const waitReady = async () => {
              const dl = performance.now() + 15_000;
              while (performance.now() < dl) {
                if (
                  tm.loadingTiles.size === 0 &&
                  !tm.hasPendingColumnAppends &&
                  !tm.cacheChanged &&
                  !store.hasPendingLanesState &&
                  store.getActivePointsCount() > 0
                ) {
                  break;
                }
                await new Promise((r) => setTimeout(r, 20));
              }
              await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            };

            await waitReady();
            const meta = plot.getMetadata()!;
            const db = meta.dataBounds!;
            plot.setFilter({
              rect: {
                minX: db.min_x - 1,
                maxX: db.max_x + 1,
                minY: db.min_y - 1,
                maxY: db.max_y + 1,
              },
            });

            // Item 4: Fire TWO selection calls AT ONCE, plus a 3rd call AFTER!
            const expectedLoadedPts = store.getActivePointsCount();
            const [selA, selB] = await Promise.all([
              plot.getSelectedRowIds(),
              plot.getSelectedRowIds(),
            ]);
            const selAfter = await plot.getSelectedRowIds();
            plot.setFilter(null);

            // Zoom in to load deeper tiles (exercising post-index zoom before setFilteredRowIds!)
            plot.setViewport({ zoom: isLmsys ? 10 : 12 });
            await waitReady();

            let chosenIds = targetIds;
            if (!chosenIds) {
              plot.setFilter({
                rect: {
                  minX: db.min_x - 1,
                  maxX: db.max_x + 1,
                  minY: db.min_y - 1,
                  maxY: db.max_y + 1,
                },
              });
              const allLoaded = await plot.getSelectedRowIds();
              plot.setFilter(null);
              const want = Math.min(300, allLoaded.rowIds.length);
              const step = Math.max(1, Math.floor(allLoaded.rowIds.length / want));
              chosenIds = [];
              for (let i = 0; i < allLoaded.rowIds.length && chosenIds.length < want; i += step) {
                chosenIds.push(allLoaded.rowIds[i]);
              }
            }

            const expectedPostZoomPts = store.getActivePointsCount();
            plot.setFilter({
              rect: {
                minX: db.min_x - 1,
                maxX: db.max_x + 1,
                minY: db.min_y - 1,
                maxY: db.max_y + 1,
              },
            });
            const [selDuringUpgrade] = await Promise.all([
              plot.getSelectedRowIds(),
              plot.setFilteredRowIds(chosenIds),
            ]);
            plot.setFilter(null);
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

            const catCols = Object.keys(meta.categories).sort();
            const categoryCountsByCol: Record<string, number> = {};
            const categoryLabelsByCol: Record<string, string[]> = {};
            for (const col of catCols) {
              const labels = meta.categories[col] ?? [];
              const presentLabels: string[] = [];
              for (const lbl of labels) {
                if (filtRes.isUserMaskCategoryPresent(col, lbl, store.categoricalDictionaries) === true) {
                  presentLabels.push(lbl);
                }
              }
              categoryCountsByCol[col] = presentLabels.length;
              categoryLabelsByCol[col] = presentLabels;
            }

            await plot.setFilteredRowIds(null);
            plot.setFilter({
              rect: {
                minX: db.min_x - 1,
                maxX: db.max_x + 1,
                minY: db.min_y - 1,
                maxY: db.max_y + 1,
              },
            });
            const selPostUpgradeClear = await plot.getSelectedRowIds();
            plot.setFilter(null);

            plot.destroy();
            return {
              expectedLoadedPts,
              expectedPostZoomPts,
              selDuringUpgradeLen: selDuringUpgrade.rowIds.length,
              selDuringUpgradeUnique: new Set(selDuringUpgrade.rowIds).size,
              selPostUpgradeClearTotal: selPostUpgradeClear.totalMatched,
              selATotal: selA.totalMatched,
              selBTotal: selB.totalMatched,
              selAfterTotal: selAfter.totalMatched,
              uniqueIdsA: new Set(selA.rowIds).size,
              chosenIds,
              categoryCountsByCol,
              categoryLabelsByCol,
            };
          },
          {
            u: archiveUrl,
            pref: expectedPowerPref,
            fromStart: enableFromStart,
            targetIds: sampleRowIds,
            isLmsys: hasLmsysPair,
          }
        );
      };

      const v01StartOn = await runCategoriesAndSelectionParity(pairV01Url, true, null);
      const sampledIds = v01StartOn.chosenIds!;
      expect(sampledIds.length).toBe(hasLmsysPair ? 300 : Math.min(300, sampledIds.length));
      expect(v01StartOn.selATotal).toBe(v01StartOn.expectedLoadedPts);
      expect(v01StartOn.selBTotal).toBe(v01StartOn.expectedLoadedPts);
      expect(v01StartOn.selAfterTotal).toBe(v01StartOn.expectedLoadedPts);
      expect(v01StartOn.uniqueIdsA).toBe(v01StartOn.expectedLoadedPts);

      const v01SwitchedLater = await runCategoriesAndSelectionParity(pairV01Url, false, sampledIds);
      expect(v01SwitchedLater.selATotal).toBe(v01SwitchedLater.expectedLoadedPts);
      expect(v01SwitchedLater.selBTotal).toBe(v01SwitchedLater.expectedLoadedPts);
      expect(v01SwitchedLater.selAfterTotal).toBe(v01SwitchedLater.expectedLoadedPts);
      expect(v01SwitchedLater.categoryLabelsByCol).toEqual(v01StartOn.categoryLabelsByCol);

      const v02StartOn = await runCategoriesAndSelectionParity(pairV02Url, true, sampledIds);
      expect(v02StartOn.selATotal).toBe(v02StartOn.expectedLoadedPts);
      expect(v02StartOn.selBTotal).toBe(v02StartOn.expectedLoadedPts);
      expect(v02StartOn.selAfterTotal).toBe(v02StartOn.expectedLoadedPts);
      expect(v02StartOn.uniqueIdsA).toBe(v02StartOn.expectedLoadedPts);
      expect(v02StartOn.categoryCountsByCol).toEqual(v01StartOn.categoryCountsByCol);
      expect(v02StartOn.categoryLabelsByCol).toEqual(v01StartOn.categoryLabelsByCol);

      const v02SwitchedLater = await runCategoriesAndSelectionParity(pairV02Url, false, sampledIds);
      expect(v02SwitchedLater.selATotal).toBe(v02SwitchedLater.expectedLoadedPts);
      expect(v02SwitchedLater.selBTotal).toBe(v02SwitchedLater.expectedLoadedPts);
      expect(v02SwitchedLater.selAfterTotal).toBe(v02SwitchedLater.expectedLoadedPts);
      expect(v02SwitchedLater.uniqueIdsA).toBe(v02SwitchedLater.expectedLoadedPts);
      expect(v02SwitchedLater.categoryCountsByCol).toEqual(v01StartOn.categoryCountsByCol);
      expect(v02SwitchedLater.categoryLabelsByCol).toEqual(v01StartOn.categoryLabelsByCol);
      for (const r of [v01StartOn, v01SwitchedLater, v02StartOn, v02SwitchedLater]) {
        expect(r.selDuringUpgradeUnique).toBe(r.selDuringUpgradeLen);
        expect(r.selPostUpgradeClearTotal).toBe(r.expectedPostZoomPts);
      }
      console.log(
        '[Item 3 & 4 — 0.1 vs 0.2 Category Counts & Concurrent Selection Parity]',
        JSON.stringify({
          rowsSampled: sampledIds.length,
          v01Counts: v01StartOn.categoryCountsByCol,
          v02StartOnCounts: v02StartOn.categoryCountsByCol,
          v02SwitchedLaterCounts: v02SwitchedLater.categoryCountsByCol,
        })
      );

      // Final GPU leak check (`liveDevices === 0, liveBuffers === 0, liveBytes === 0`)
      const finalGpu = await page.evaluate(async () => {
        const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
        return getGpuStats();
      });
      expect(finalGpu.liveDevices).toBe(0);
      expect(finalGpu.liveBuffers).toBe(0);
      expect(finalGpu.liveTextures).toBe(0);
      expect(finalGpu.liveBytes).toBe(0);
      expect(pageErrors).toEqual([]);
    } finally {
      await rangeSrv.close();
    }
  });
});
