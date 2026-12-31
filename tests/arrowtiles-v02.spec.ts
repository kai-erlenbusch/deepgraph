import { test, expect, type Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { Compression, PMTiles, SharedPromiseCache } from 'pmtiles';
import { V02_LANE_STEP } from '../src/PMTilesClient.ts';
import {
  buildEqualRowsV02Archive,
  buildNoAreaV02Archive,
  buildShopSalesV02Archive,
  buildSmallV01Archive,
  buildV02SmallTownsDarkTableArchives,
} from './helpers/v02TestArchiveBuilder.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const FIXTURES_DIR = path.resolve(__dirname, 'fixtures');
const LOCAL_ASSETS_DIR = path.resolve(REPO_ROOT, 'logs', 'assets');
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

async function inspectArchiveBufferPieces(memBuf: Buffer): Promise<{
  header: any;
  metadata: any;
  pieces: PieceSpanInfo[];
}> {
  const src = {
    getKey: () => `mem-${memBuf.byteLength}`,
    getBytes: async (offset: number, length: number) => {
      const slice = memBuf.subarray(offset, offset + length);
      const copy = new Uint8Array(slice.byteLength);
      copy.set(slice);
      return { data: copy.buffer as ArrayBuffer };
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
}

/**
 * Same-origin HTTP 206 Range router (`/__range_v02/<routeKey>`) supporting:
 * - Zero-copy read-only `fs.openSync` / `fs.readSync` serving from any disk path (0 file copies)
 * - Exact `(start, end, length, timestampMs)` byte-range recording per route
 * - Optional hold gate (`holdPredicate`) to deterministically test mid-flight column append frames
 * - Optional shared-link `50 Mbit/s` (`6,250,000 B/s`) + `50 ms` RTT network shaping
 */
async function attachSameOriginRangeRouter(page: Page) {
  const routes = new Map<string, { filePath?: string; memBuf?: Buffer; size: number }>();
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
      ) => { status?: number; body?: Buffer | string; delayMs?: number } | null)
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

    let buf: Buffer;
    if (entry.memBuf) {
      buf = entry.memBuf.subarray(start, start + length);
    } else {
      const fd = fs.openSync(entry.filePath!, 'r');
      try {
        buf = Buffer.allocUnsafe(length);
        fs.readSync(fd, buf, 0, length, start);
      } finally {
        fs.closeSync(fd);
      }
    }

    if (faultInjector) {
      const fault = faultInjector(rec, buf);
      if (fault) {
        if (fault.delayMs && fault.delayMs > 0) {
          await new Promise((r) => setTimeout(r, fault.delayMs));
        }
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
    registerBuffer(routeKey: string, memBuf: Buffer): string {
      routes.set(routeKey, { memBuf, size: memBuf.byteLength });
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
          ) => { status?: number; body?: Buffer | string; delayMs?: number } | null)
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
            const store: any = (window as any).__diag.tileStore;
            const nowSec = performance.now() * 0.001;
            let allFadedIn = true;
            for (const s of store?.slots ?? []) {
              if (s && s.visible && nowSec - s.spawnTime < 0.36) allFadedIn = false;
            }
            if (
              tm &&
              tm.loadingTiles.size === 0 &&
              tm.activeTiles.size === 19 &&
              store.getActivePointsCount() === 240 &&
              store.isDiscScaleSettled !== false &&
              allFadedIn
            ) {
              break;
            }
            await new Promise((r) => setTimeout(r, 15));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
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
            const store: any = (window as any).__diag.tileStore;
            const nowSec = performance.now() * 0.001;
            let allFadedIn = true;
            for (const s of store?.slots ?? []) {
              if (s && s.visible && nowSec - s.spawnTime < 0.36) allFadedIn = false;
            }
            if (
              tm &&
              tm.loadingTiles.size === 0 &&
              tm.activeTiles.size === 19 &&
              store.getActivePointsCount() === 240 &&
              store.isDiscScaleSettled !== false &&
              allFadedIn
            ) {
              break;
            }
            await new Promise((r) => setTimeout(r, 15));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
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
});
