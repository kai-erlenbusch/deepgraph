import {
    EtagMismatch,
    FetchSource,
    SharedPromiseCache,
    findTile,
    zxyToTileId,
    type RangeResponse,
    type Source,
} from 'pmtiles';
import { decompressSync } from 'fflate';
import type { CustomRangeSource, TileSource } from '../lib/types.ts';
import type { PMTilesClient } from '../PMTilesClient.ts';

export const MAX_TILE_FAILURE_ATTEMPTS = 4;
export const BASE_RETRY_DELAY_MS = 500;
export const DEAD_TILE_RECOVERY_COOLDOWN_MS = 15_000;
export const DEFAULT_MAX_TILE_CACHE_BYTES = 512 * 1024 * 1024; // 512 MiB default live tile GPU byte cap
export const V02_LANE_STEP = 2199023255552; // 2 ** 41
export const MAX_COALESCE_GAP_BYTES = 16 * 1024; // 16 KiB
export const MAX_COALESCE_SPAN_BYTES = 8 * 1024 * 1024; // 8 MiB
const TIER0_PRIORITY_BOOST = 1_000_000;

export interface CoalescedRangeSlice<T> {
    offset: number;
    length: number;
    lane: number;
    tags: T[];
}

export interface CoalescedRangePlan<T> {
    offset: number;
    length: number;
    lane: number;
    slices: CoalescedRangeSlice<T>[];
}

export function planCoalescedRanges<T>(
    items: ReadonlyArray<{ offset: number; length: number; lane?: number; tag: T }>
): CoalescedRangePlan<T>[] {
    if (items.length === 0) return [];
    const dedup = new Map<string, CoalescedRangeSlice<T>>();
    for (const it of items) {
        if (it.length <= 0) continue;
        const k = `${it.offset}:${it.length}`;
        const ex = dedup.get(k);
        if (ex) ex.tags.push(it.tag);
        else {
            dedup.set(k, {
                offset: it.offset,
                length: it.length,
                lane: it.lane ?? 0,
                tags: [it.tag],
            });
        }
    }
    const sorted = Array.from(dedup.values()).sort(
        (a, b) => a.lane - b.lane || a.offset - b.offset || a.length - b.length
    );
    if (sorted.length === 0) return [];

    const plans: CoalescedRangePlan<T>[] = [];
    let curLane = sorted[0].lane;
    let curStart = sorted[0].offset;
    let curEnd = sorted[0].offset + sorted[0].length;
    let curSlices: CoalescedRangeSlice<T>[] = [sorted[0]];

    for (let i = 1; i < sorted.length; i++) {
        const s = sorted[i];
        const sEnd = s.offset + s.length;
        const nextEnd = Math.max(curEnd, sEnd);
        if (
            s.lane === curLane &&
            s.offset - curEnd <= MAX_COALESCE_GAP_BYTES &&
            nextEnd - curStart <= MAX_COALESCE_SPAN_BYTES
        ) {
            curEnd = nextEnd;
            curSlices.push(s);
        } else {
            plans.push({
                offset: curStart,
                length: curEnd - curStart,
                lane: curLane,
                slices: curSlices,
            });
            curLane = s.lane;
            curStart = s.offset;
            curEnd = sEnd;
            curSlices = [s];
        }
    }
    plans.push({ offset: curStart, length: curEnd - curStart, lane: curLane, slices: curSlices });
    return plans;
}

export const abortErr = (msg = 'Aborted'): DOMException => new DOMException(msg, 'AbortError');

/**
 * `pmtiles` 4.5.0's `SharedPromiseCache` inserts Promises into `cache` & `pendingFetches` before
 * the HTTP Range fetch completes and omits `.catch` cleanup on rejection, which would permanently
 * poison leaf-directory or header lookups after a transient HTTP 500. Evict failed entries immediately.
 */
export function evictFailedSharedCacheEntry(cache: SharedPromiseCache, key: string): void {
    const anyCache = cache as unknown as {
        cache?: Map<string, unknown>;
        pendingFetches?: Map<string, unknown>;
    };
    anyCache.cache?.delete(key);
    anyCache.pendingFetches?.delete(key);
}

async function locatePieceInDir(
    cache: SharedPromiseCache,
    source: Source,
    header: any,
    pieceId: number,
    enforceHeaderZoom: number | null,
    signal?: AbortSignal
): Promise<{ offset: number; length: number } | null> {
    if (
        enforceHeaderZoom !== null &&
        (enforceHeaderZoom < header.minZoom || enforceHeaderZoom > header.maxZoom)
    ) {
        return null;
    }
    let dirOff = header.rootDirectoryOffset;
    let dirLen = header.rootDirectoryLength;
    for (let depth = 0; depth <= 3; depth++) {
        if (signal?.aborted) throw abortErr();
        const dirKey = `${source.getKey()}|${header.etag || ''}|${dirOff}|${dirLen}`;
        let dir;
        try {
            dir = await cache.getDirectory(source, dirOff, dirLen, header, signal);
        } catch (dirErr) {
            evictFailedSharedCacheEntry(cache, dirKey);
            throw dirErr;
        }
        if (signal?.aborted) throw abortErr();
        const entry = findTile(dir, pieceId);
        if (!entry) return null;
        if (entry.runLength > 0) {
            return entry.length > 0
                ? { offset: header.tileDataOffset + entry.offset, length: entry.length }
                : null;
        }
        dirOff = header.leafDirectoryOffset + entry.offset;
        dirLen = entry.length;
    }
    throw new Error('Maximum PMTiles directory depth exceeded');
}

function makeRefSignal(
    signals: AbortSignal[],
    pool: Set<AbortController>
): { controller: AbortController; cleanup: () => void } {
    const controller = new AbortController();
    pool.add(controller);
    const live = signals.filter((s) => !s.aborted);
    if (live.length === 0) {
        controller.abort();
        pool.delete(controller);
        return { controller, cleanup: () => {} };
    }
    let rem = live.length;
    const fns = live.map((sig) => {
        const fn = () => {
            if (--rem <= 0) controller.abort();
        };
        sig.addEventListener('abort', fn, { once: true });
        return fn;
    });
    return {
        controller,
        cleanup: () => {
            pool.delete(controller);
            for (let i = 0; i < live.length; i++) {
                live[i].removeEventListener('abort', fns[i]);
            }
        },
    };
}

export function toArrayBuffer(d: ArrayBuffer | Uint8Array): ArrayBuffer {
    if (d instanceof ArrayBuffer) return d.slice(0);
    const view =
        d instanceof Uint8Array
            ? d
            : new Uint8Array((d as any).buffer, (d as any).byteOffset, (d as any).byteLength);
    return view.slice().buffer as ArrayBuffer;
}

export function prepareSliceTransfers(
    items: ReadonlyArray<ArrayBuffer | Uint8Array | null | undefined>
): { copies: (ArrayBuffer | null)[]; transfers: ArrayBuffer[] } {
    const transfers: ArrayBuffer[] = [];
    const copies = items.map((d) => {
        if (!d || d.byteLength === 0) return null;
        const buf = toArrayBuffer(d);
        transfers.push(buf);
        return buf;
    });
    return { copies, transfers };
}

export function parseKeyTileId(key: string): { z: number; tileId: number } {
    const [zS, xS, yS] = key.split('/');
    const z = parseInt(zS, 10);
    return { z, tileId: zxyToTileId(z, parseInt(xS, 10), parseInt(yS, 10)) };
}

export interface PendingPieceReq {
    pieceId: number;
    zCheck: number | null;
    priority: number;
    signal: AbortSignal;
    resolve: (buf: ArrayBuffer | null) => void;
    reject: (err: any) => void;
}

export function normalizeMaxTileCacheBytes(raw: number | null | undefined): number {
    if (raw === null) return Infinity;
    if (raw === undefined) return DEFAULT_MAX_TILE_CACHE_BYTES;
    if (typeof raw !== 'number' || !Number.isFinite(raw) || raw <= 0) return Infinity;
    return Math.max(1, Math.trunc(raw));
}

export function isCustomRangeSource(src: TileSource): src is CustomRangeSource {
    return (
        typeof src === 'object' &&
        src !== null &&
        !(typeof File !== 'undefined' && src instanceof File) &&
        typeof (src as CustomRangeSource).getBytes === 'function'
    );
}

/**
 * Wraps an HTTP `FetchSource` or `CustomRangeSource` to pre-cache the PMTiles leaf directory
 * region in RAM (only ~367 KB across ~193,000 leaf tiles in billion-row pyramids), eliminating
 * secondary Range round-trips when zooming/panning into Z=5..8 subtrees, while cancelling
 * any in-flight prefetch cleanly on `destroy()`.
 */
export class FastFetchSource implements Source {
    private inner: Source;
    private maxLeafBytes: number;
    private prefetchController = new AbortController();
    private leafOffset = -1;
    private leafLength = 0;
    private leafBuffer: ArrayBuffer | null = null;
    private leafPromise: Promise<ArrayBuffer | null> | null = null;

    constructor(urlOrSource: string | Source, maxLeafBytes = 16 * 1024 * 1024) {
        if (typeof urlOrSource === 'string') {
            const fetchInner = new FetchSource(urlOrSource);
            (fetchInner as any).chromeWindowsNoCache = false;
            this.inner = fetchInner;
        } else {
            this.inner = urlOrSource;
        }
        this.maxLeafBytes = Math.max(0, maxLeafBytes);
    }

    public getKey(): string {
        return this.inner.getKey();
    }

    public abortPrefetch(): void {
        this.prefetchController.abort();
    }

    public invalidateLeafCache(): void {
        this.leafOffset = -1;
        this.leafLength = 0;
        this.leafBuffer = null;
        this.leafPromise = null;
    }

    public prefetchLeafDirectories(leafOffset: number, leafLength: number): void {
        if (
            this.prefetchController.signal.aborted ||
            this.maxLeafBytes <= 0 ||
            !leafLength ||
            leafLength <= 0 ||
            leafLength > this.maxLeafBytes ||
            this.leafPromise
        ) {
            return;
        }
        this.leafOffset = leafOffset;
        this.leafLength = leafLength;
        this.leafPromise = this.inner
            .getBytes(leafOffset, leafLength, this.prefetchController.signal)
            .then((res) => {
                if (!this.prefetchController.signal.aborted) {
                    this.leafBuffer = res.data;
                    return res.data;
                }
                return null;
            })
            .catch(() => null);
    }

    public async getBytes(
        offset: number,
        length: number,
        signal?: AbortSignal,
        etag?: string
    ): Promise<RangeResponse> {
        if (
            this.leafOffset >= 0 &&
            offset >= this.leafOffset &&
            offset + length <= this.leafOffset + this.leafLength
        ) {
            const buf = this.leafBuffer ?? (this.leafPromise ? await this.leafPromise : null);
            if (buf) {
                const relStart = offset - this.leafOffset;
                return { data: buf.slice(relStart, relStart + length) };
            }
        }
        return this.inner.getBytes(
            offset,
            length,
            signal ?? this.prefetchController.signal,
            etag
        );
    }
}

export async function execPieceTier(
    c: PMTilesClient,
    cache: SharedPromiseCache,
    src: Source,
    items: PendingPieceReq[],
    isTier0: boolean,
    initialAttempt: 0 | 1 = 0
): Promise<void> {
    const live = items.filter((it) => {
        if (c.destroyed || it.signal.aborted) {
            it.reject(abortErr());
            return false;
        }
        return true;
    });
    if (live.length === 0) return;

    const runAttempt = async (attempt: 0 | 1): Promise<void> => {
        const dirRef = makeRefSignal(live.map((it) => it.signal), c.rangeCtrls);
        let header: any;
        let located: ({ offset: number; length: number } | null)[];
        try {
            try {
                header = await cache.getHeader(src);
            } catch (hdrErr) {
                evictFailedSharedCacheEntry(cache, src.getKey());
                throw hdrErr;
            }
            located = await Promise.all(
                live.map((it) =>
                    it.signal.aborted
                        ? Promise.resolve(null)
                        : locatePieceInDir(cache, src, header, it.pieceId, it.zCheck, dirRef.controller.signal)
                )
            );
        } catch (err) {
            dirRef.cleanup();
            if (err instanceof EtagMismatch && attempt === 0 && !c.destroyed) {
                cache.invalidate(src);
                c.fastFetch?.invalidateLeafCache();
                return runAttempt(1);
            }
            throw err;
        }
        dirRef.cleanup();
        c.directoryWarm = true;

        const toFetch: { offset: number; length: number; lane: number; tag: PendingPieceReq }[] = [];
        for (let i = 0; i < live.length; i++) {
            const it = live[i];
            if (it.signal.aborted) {
                it.reject(abortErr());
                continue;
            }
            const loc = located[i];
            if (!loc) it.resolve(null);
            else {
                toFetch.push({
                    offset: loc.offset,
                    length: loc.length,
                    lane: Math.floor(it.pieceId / V02_LANE_STEP),
                    tag: it,
                });
            }
        }
        if (toFetch.length === 0) return;

        const isGzip = (header.tileCompression as number) === 2;
        const plans = planCoalescedRanges(toFetch);
        let sawEtag = false;
        const retry: PendingPieceReq[] = [];

        const tasks = plans.map((plan) => {
            let maxPrio = 0;
            const planTags: PendingPieceReq[] = [];
            for (const s of plan.slices) {
                for (const t of s.tags) {
                    planTags.push(t);
                    if (t.priority > maxPrio) maxPrio = t.priority;
                }
            }
            return c.queue.add(
                async () => {
                    const active = planTags.filter((t) => {
                        if (c.destroyed || t.signal.aborted) {
                            t.reject(abortErr());
                            return false;
                        }
                        return true;
                    });
                    if (active.length === 0) return;

                    const rRef = makeRefSignal(active.map((t) => t.signal), c.rangeCtrls);
                    try {
                        const resp = await src.getBytes(
                            plan.offset,
                            plan.length,
                            rRef.controller.signal,
                            header.etag
                        );
                        for (const s of plan.slices) {
                            const rel = s.offset - plan.offset;
                            let outBuf: ArrayBuffer | null = null;
                            for (const t of s.tags) {
                                if (t.signal.aborted || c.destroyed) {
                                    t.reject(abortErr());
                                } else {
                                    if (!outBuf) {
                                        outBuf = isGzip
                                            ? (decompressSync(new Uint8Array(resp.data, rel, s.length)).slice().buffer as ArrayBuffer)
                                            : resp.data.slice(rel, rel + s.length);
                                    }
                                    t.resolve(outBuf);
                                }
                            }
                        }
                    } catch (err) {
                        if (err instanceof EtagMismatch && attempt === 0 && !c.destroyed) {
                            sawEtag = true;
                            for (const t of active) {
                                if (!t.signal.aborted) retry.push(t);
                                else t.reject(abortErr());
                            }
                            return;
                        }
                        for (const t of active) {
                            t.reject(t.signal.aborted ? abortErr() : err);
                        }
                    } finally {
                        rRef.cleanup();
                    }
                },
                { priority: (isTier0 ? TIER0_PRIORITY_BOOST : 0) + maxPrio }
            );
        });

        await Promise.all(tasks);
        if (sawEtag && retry.length > 0) {
            if (c.destroyed) {
                for (const t of retry) t.reject(abortErr());
            } else {
                cache.invalidate(src);
                c.fastFetch?.invalidateLeafCache();
                await execPieceTier(c, cache, src, retry, isTier0, 1);
            }
        }
    };

    try {
        await runAttempt(initialAttempt);
    } catch (err) {
        for (const it of live) {
            it.reject(it.signal.aborted ? abortErr() : err);
        }
    }
}
