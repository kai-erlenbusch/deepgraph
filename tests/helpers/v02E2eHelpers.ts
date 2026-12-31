import type { Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { Compression, PMTiles, SharedPromiseCache } from 'pmtiles';
import { V02_LANE_STEP } from '../../src/PMTilesClient.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = path.resolve(__dirname, '..', '..');
export const FIXTURES_DIR = path.resolve(__dirname, '..', 'fixtures');
export const LOCAL_ASSETS_DIR = path.resolve(REPO_ROOT, 'logs', 'assets');
export const SIBLING_ASSETS_DIR = path.resolve(
  REPO_ROOT,
  '..',
  'duckdb-arrowtiles',
  'logs',
  'assets'
);

export const allowDgpu = process.env.DEEPGRAPH_ALLOW_DGPU === '1';
export const expectedPowerPref: 'high-performance' | 'low-power' = allowDgpu
  ? 'high-performance'
  : 'low-power';

const zlibAny = zlib as any;

export interface RecordedRangeRequest {
  routeKey: string;
  start: number;
  end: number;
  length: number;
  timestampMs: number;
}

export interface PieceSpanInfo {
  lane: number;
  laneName: string;
  laneKind: string;
  tileId: number;
  isTier0: boolean;
  start: number;
  end: number;
}

export async function inspectArchivePieces(filePath: string): Promise<{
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

export async function inspectArchiveBufferPieces(memBuf: Buffer): Promise<{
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
export async function attachSameOriginRangeRouter(page: Page) {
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
      await new Promise((r) => setTimeout(r, throttle.rttMs));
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

export async function compareCanvasPngs(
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

export function findFirstOverlap(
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
