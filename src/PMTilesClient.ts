import {
    PMTiles,
    Compression,
    EtagMismatch,
    FileSource,
    FetchSource,
    SharedPromiseCache,
    findTile,
    zxyToTileId,
    type Source,
    type RangeResponse,
} from 'pmtiles';
import PQueue from 'p-queue';
import { decompressSync } from 'fflate';
import type { BoundingBox, CustomRangeSource, TileSource } from './lib/types.ts';
import type {
    ArchiveInspectOptions,
    InspectedArchiveMetadata,
    V02LaneKind,
    WorkerSpatialQuerySpec,
} from './workerCodec.ts';

const MAX_COL_POOL_PER_COLUMN = 8;
const MAX_COL_POOL_TOTAL_BYTES = 16 * 1024 * 1024; // 16 MiB total cap across recycled column ArrayBuffers
const MAX_RAW_PICK_CACHE_ENTRIES = 256;
const MAX_RAW_PICK_CACHE_BYTES = 24 * 1024 * 1024; // 24 MiB hard cap for compressed pick piece LRU
const MAX_TILE_FAILURE_ATTEMPTS = 4;
const BASE_RETRY_DELAY_MS = 500;
const MIN_TILE_CACHE_SIZE = 32; // >= 21 pinned Z=0..2 overview tiles + working budget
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
        if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
        const dir = await cache.getDirectory(source, dirOff, dirLen, header, signal);
        if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
        const entry = findTile(dir, pieceId);
        if (!entry) return null;
        if (entry.runLength > 0) {
            return { offset: header.tileDataOffset + entry.offset, length: entry.length };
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

function toArrayBuffer(
    d: ArrayBuffer | Uint8Array,
    cloneBuffer: boolean
): ArrayBuffer {
    if (d instanceof ArrayBuffer) return cloneBuffer ? d.slice(0) : d;
    if (!cloneBuffer && d.byteOffset === 0 && d.byteLength === d.buffer.byteLength) {
        return d.buffer as ArrayBuffer;
    }
    const view = d instanceof Uint8Array ? d : new Uint8Array((d as any).buffer, (d as any).byteOffset, (d as any).byteLength);
    return view.slice().buffer as ArrayBuffer;
}

function prepareSliceTransfers(
    items: ReadonlyArray<ArrayBuffer | Uint8Array | null | undefined>,
    cloneBuffers: boolean
): { copies: (ArrayBuffer | null)[]; transfers: ArrayBuffer[] } {
    const transfers: ArrayBuffer[] = [];
    const copies = items.map((d) => {
        if (!d || d.byteLength === 0) return null;
        const buf = toArrayBuffer(d, cloneBuffers);
        transfers.push(buf);
        return buf;
    });
    return { copies, transfers };
}

function parseRowIdIterable(
    ids: Iterable<number | bigint | string> | Uint32Array | BigUint64Array
): { rawU32: Uint32Array | null; rawU64: BigUint64Array | null } {
    if (ids instanceof Uint32Array) return { rawU32: ids, rawU64: null };
    if (ids instanceof BigUint64Array) return { rawU32: null, rawU64: ids };
    let needs64 = false;
    const nums: number[] = [];
    const bigs: bigint[] = [];
    for (const item of ids) {
        if (typeof item === 'bigint') {
            bigs.push(BigInt.asUintN(64, item));
            if (item < 0n || item > 0xffffffffn) needs64 = true;
        } else if (typeof item === 'string') {
            const s = item.trim();
            if (!s) continue;
            const b = BigInt.asUintN(64, BigInt(s));
            bigs.push(b);
            if (b > 0xffffffffn) needs64 = true;
        } else if (typeof item === 'number' && Number.isFinite(item)) {
            if (item >= 0 && item <= 0xffffffff && Number.isInteger(item)) nums.push(item >>> 0);
            else {
                bigs.push(BigInt.asUintN(64, BigInt(Math.trunc(item))));
                needs64 = true;
            }
        }
    }
    if (!needs64 && bigs.length === 0) return { rawU32: new Uint32Array(nums), rawU64: null };
    if (!needs64) {
        const out = new Uint32Array(nums.length + bigs.length);
        for (let i = 0; i < nums.length; i++) out[i] = nums[i];
        for (let i = 0; i < bigs.length; i++) out[nums.length + i] = Number(bigs[i]);
        return { rawU32: out, rawU64: null };
    }
    const out = new BigUint64Array(nums.length + bigs.length);
    for (let i = 0; i < nums.length; i++) out[i] = BigInt(nums[i]);
    for (let i = 0; i < bigs.length; i++) out[nums.length + i] = bigs[i];
    return { rawU32: null, rawU64: out };
}

function mergeSpatialSelectionChunks(
    results: ReadonlyArray<{ idsBuffer: ArrayBuffer; totalMatched: number }>,
    cap: number
): { rowIds: number[]; rowIdsBigInt: bigint[]; totalMatched: number; truncated: boolean } {
    let totalMatched = 0;
    let combinedLen = 0;
    for (const r of results) {
        totalMatched += r.totalMatched;
        combinedLen += Math.floor(r.idsBuffer.byteLength / 8);
    }
    if (combinedLen === 0) {
        return { rowIds: [], rowIdsBigInt: [], totalMatched: 0, truncated: false };
    }
    const merged = new BigUint64Array(combinedLen);
    let offset = 0;
    for (const r of results) {
        const view = new BigUint64Array(r.idsBuffer);
        merged.set(view, offset);
        offset += view.length;
    }
    merged.sort();
    let uniqueTotal = 0;
    for (let i = 0; i < merged.length; i++) {
        if (i === 0 || merged[i] !== merged[i - 1]) uniqueTotal++;
    }
    const reportedTotal = Math.max(uniqueTotal, totalMatched);
    const outLen = Math.min(uniqueTotal, cap);
    const rowIds = new Array<number>(outLen);
    const rowIdsBigInt = new Array<bigint>(outLen);
    let outIdx = 0;
    for (let i = 0; i < merged.length && outIdx < outLen; i++) {
        const v = merged[i];
        if (i > 0 && v === merged[i - 1]) continue;
        rowIdsBigInt[outIdx] = v;
        rowIds[outIdx] = Number(v);
        outIdx++;
    }
    return { rowIds, rowIdsBigInt, totalMatched: reportedTotal, truncated: reportedTotal > outLen };
}

interface PendingPieceReq {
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

function isCustomRangeSource(src: TileSource): src is CustomRangeSource {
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

export type { BoundingBox };

export interface TileData {
    key: string; // "z/x/y"
    columns: Record<string, ArrayBuffer>;
    numRows: number;
    needsUpdate?: boolean;
    uploadedToGpu?: boolean;
    rowMaskSlices?: ArrayBuffer[];
    rowMaskCatBitsets?: Record<string, Uint32Array>;
    egoRowMaskSlices?: ArrayBuffer[];
}

export interface SchemaField {
    name: string;
    type: string;
    nullable?: boolean;
}

export interface ClientLaneDescriptor {
    index: number;
    name: string;
    kind: V02LaneKind;
    isKnown: boolean;
    schemaBytes: Uint8Array;
    packing: 'none' | 'shuffle' | 'delta-shuffle';
    fields: SchemaField[];
}

export interface DecodedTileRow {
    rowId: number;
    rowIdBigInt?: bigint;
    xU16: number;
    yU16: number;
    attributes: Record<string, unknown>;
}

export class PMTilesClient {
    private static nextClientSeq = 0;
    private readonly clientSeq = ++PMTilesClient.nextClientSeq;
    private rootBounds: BoundingBox;
    public cacheChanged = true;
    private activeTiles = new Map<string, TileData>();
    public onTileLoaded: ((tile: TileData) => void) | null = null;
    public onTileUnloaded: ((tileId: string) => void) | null = null;
    public onDictionariesLoaded: ((dictionaries: Record<string, string[]>) => void) | null = null;
    private loadingTiles = new Set<string>();
    private currentlyVisibleIds = new Set<string>();
    private lastSeenTimestamp = new Map<string, number>();
    private knownEmptyTiles = new Set<string>();
    private failedTileBackoff = new Map<string, { attempts: number; nextRetryAt: number }>();
    private permanentlyFailedTiles = new Set<string>();
    private retryTimers = new Set<ReturnType<typeof setTimeout>>();
    private maxCacheSize: number;
    private maxCacheBytes: number;
    private getTileGpuBytes?: () => number;
    private queue = new PQueue({ concurrency: 6 });
    private allWorkers: Worker[] = [];
    private idleWorkers: Worker[] = [];
    private pendingTasks: { payload: any; transfer: any[]; abortSignal?: AbortSignal }[] = [];
    private abortControllers = new Map<string, AbortController>();
    private resolvers = new Map<
        string,
        {
            resolve: Function;
            reject: Function;
            t0: number;
            tNetEnd: number;
            tWorkerStart: number;
            wasDirectoryWarm: boolean;
            signal?: AbortSignal;
            onAbort?: () => void;
        }
    >();
    private rowDecodeResolvers = new Map<
        string,
        {
            resolve: (data: any) => void;
            reject: (err: Error) => void;
            onCacheMiss?: () => void;
        }
    >();
    private retainRowIds = false;
    private hasActiveRowIdFilter = false;
    private hasActiveEgoRowIdFilter = false;
    private userRowIdFilterGen = 0;
    private egoRowIdFilterGen = 0;
    private rowIdFilterQueue: Promise<void> = Promise.resolve();
    private retainedFilterBufferBytes = 0;
    private indexedTileKeys = new Set<string>();
    private tileRowIndexBytes = new Map<string, number>();
    private pickCache = new Map<string, { buffer: ArrayBuffer; byteLength: number }>();
    private pickCacheBytes = 0;
    private workerRowKey = new Map<Worker, string>();
    private inflightPieces = new Map<
        string,
        {
            promise: Promise<ArrayBuffer | null>;
            controller: AbortController;
            waiters: Set<object>;
        }
    >();
    private tier0Queue: PendingPieceReq[] = [];
    private tier1Queue: PendingPieceReq[] = [];
    private flushScheduled = false;
    private rangeCtrls = new Set<AbortController>();
    private v02Lanes: ClientLaneDescriptor[] | null = null;
    private colToLane = new Map<string, number>();
    private placeLane = -1;
    private rowIdLane = -1;
    private allColLanes: number[] = [];
    private catCols: string[] = [];
    private nextReqId = 0;
    private destroyed = false;
    private directoryWarm = false;
    private fastFetch: FastFetchSource | null = null;
    private coreSource!: Source;
    private sharedCache!: SharedPromiseCache;

    private colPool = new Map<string, ArrayBuffer[]>();

    private requestedColumns: string[] = ['xy_u16'];
    private colOrigins: Record<string, number> = {};

    public fetchTelemetry = {
        net: [] as number[],
        worker: [] as number[],
        steadyTotals: [] as number[],
        coldBootMs: 0,
        p95: 0,
        sloBudgetMs: 50,
        isSloViolated: false,
    };

    private corePmtiles: PMTiles;
    public currentMaxZ = 0;
    public archiveMaxZoom = 14;

    constructor(
        coreSource: TileSource,
        _layerUrls: string[],
        rootBounds: BoundingBox,
        maxCacheSize = 250,
        schemaBuffer: Uint8Array | null = null,
        archiveMaxZoom = 14,
        maxCacheBytes: number | null | undefined = DEFAULT_MAX_TILE_CACHE_BYTES,
        getTileGpuBytes?: () => number
    ) {
        this.rootBounds = rootBounds;
        this.maxCacheSize = Math.max(MIN_TILE_CACHE_SIZE, maxCacheSize);
        this.maxCacheBytes = normalizeMaxTileCacheBytes(maxCacheBytes);
        this.getTileGpuBytes = getTileGpuBytes;
        this.archiveMaxZoom = Math.max(0, Math.min(20, archiveMaxZoom));

        const hwCores = navigator.hardwareConcurrency || 8;
        const numWorkers = Math.min(6, Math.max(2, Math.floor(hwCores / 2)));
        for (let i = 0; i < numWorkers; i++) {
            const worker = new Worker(new URL('./pmtiles.worker.ts', import.meta.url), {
                type: 'module',
            });
            worker.onmessage = (e) => this.handleWorkerMessage(e, worker);

            if (schemaBuffer) {
                const schemaCopy = schemaBuffer.slice();
                worker.postMessage(
                    { action: 'init_schema', schemaBuffer: schemaCopy },
                    [schemaCopy.buffer]
                );
            }

            this.allWorkers.push(worker);
            this.idleWorkers.push(worker);
        }

        const customDecompress = async (
            buf: ArrayBuffer,
            compression: Compression
        ): Promise<ArrayBuffer> => {
            const compCode = compression as number;
            if (compression === Compression.None || compCode === 1) return buf;
            if (compression === Compression.Gzip || compCode === 2) {
                const out = decompressSync(new Uint8Array(buf));
                return out.byteOffset === 0 && out.byteLength === out.buffer.byteLength
                    ? (out.buffer as ArrayBuffer)
                    : (out.slice().buffer as ArrayBuffer);
            }
            if (compCode === 4) {
                const copy = buf.slice(0);
                const res = await this.sendRpc({ action: 'decompress', buffer: copy }, [copy]);
                return res.buffer;
            }
            throw new Error(`Unsupported compression: ${compression}`);
        };

        const tileDecompress = async (
            buf: ArrayBuffer,
            compression: Compression
        ): Promise<ArrayBuffer> => {
            const compCode = compression as number;
            if (compression === Compression.None || compCode === 1 || compCode === 4) return buf;
            return customDecompress(buf, compression);
        };

        const sharedCache = new SharedPromiseCache(2048, true, customDecompress);
        this.sharedCache = sharedCache;
        const createPmtiles = (src: TileSource, isCore = false) => {
            let source: Source;
            let fastFetch: FastFetchSource | null = null;
            if (typeof src === 'string') {
                fastFetch = new FastFetchSource(src, 16 * 1024 * 1024);
                if (isCore) this.fastFetch = fastFetch;
                source = fastFetch;
            } else if (isCustomRangeSource(src)) {
                const resolvedKey = src.key ?? src.getKey?.() ?? `custom_${this.clientSeq}`;
                const adapted: Source = {
                    getKey: () => resolvedKey,
                    getBytes: (offset, length, signal, etag) =>
                        src.getBytes(offset, length, signal, etag),
                };
                const maxPrefetch = src.maxLeafPrefetchBytes ?? 1 * 1024 * 1024;
                fastFetch = new FastFetchSource(adapted, maxPrefetch);
                if (isCore) this.fastFetch = fastFetch;
                source = fastFetch;
            } else {
                source = new FileSource(src);
            }
            if (isCore) this.coreSource = source;
            return new PMTiles(source, sharedCache, tileDecompress);
        };

        this.corePmtiles = createPmtiles(coreSource, true);
    }

    /** Reads header and metadata from the single owned `PMTiles` instance (skipping upfront full leaf prefetch on `v0.2`). */
    public async getHeaderAndMetadata(): Promise<{ header: any; metadata: any }> {
        const header = await this.corePmtiles.getHeader();
        const metadata: any = await this.corePmtiles.getMetadata();
        const isV02Lanes =
            metadata?.version === '0.2' ||
            (Array.isArray(metadata?.required_features) &&
                metadata.required_features.includes('lanes')) ||
            Array.isArray(metadata?.lanes);
        if (
            !isV02Lanes &&
            this.fastFetch &&
            header.leafDirectoryOffset &&
            header.leafDirectoryLength
        ) {
            this.fastFetch.prefetchLeafDirectories(
                header.leafDirectoryOffset,
                header.leafDirectoryLength
            );
        }
        return { header, metadata };
    }

    public configureArchive(
        schemaBuffer: Uint8Array | null,
        archiveMaxZoom: number,
        rootBounds: BoundingBox,
        isLegacyV00 = false
    ): void {
        this.rootBounds = rootBounds;
        this.archiveMaxZoom = Math.max(0, Math.min(20, archiveMaxZoom));
        this.v02Lanes = null;
        this.colToLane.clear();
        this.placeLane = -1;
        this.rowIdLane = -1;
        this.allColLanes = [];
        this.clearRawPickTileCache(false);
        if (schemaBuffer || isLegacyV00) {
            for (const worker of this.allWorkers) {
                const schemaCopy = schemaBuffer ? schemaBuffer.slice() : null;
                worker.postMessage(
                    {
                        action: 'init_schema',
                        schemaBuffer: schemaCopy,
                        isLegacyV00,
                    },
                    schemaCopy ? [schemaCopy.buffer] : []
                );
            }
        }
    }

    private sendRpc(
        payload: Record<string, any>,
        transfers: Transferable[] = [],
        target?: Worker,
        signal?: AbortSignal,
        onCacheMiss?: () => void
    ): Promise<any> {
        if (this.destroyed) return Promise.reject(new Error('PMTilesClient destroyed'));
        if (signal?.aborted) {
            return Promise.reject(new DOMException('Hover decode aborted', 'AbortError'));
        }
        return new Promise((resolve, reject) => {
            const id = `r_${++this.nextReqId}`;
            payload.id = id;
            const onAbort = () => {
                if (this.rowDecodeResolvers.delete(id)) {
                    reject(new DOMException('Hover decode aborted', 'AbortError'));
                }
            };
            signal?.addEventListener('abort', onAbort, { once: true });
            this.rowDecodeResolvers.set(id, {
                resolve: (d) => {
                    signal?.removeEventListener('abort', onAbort);
                    resolve(d);
                },
                reject: (e) => {
                    signal?.removeEventListener('abort', onAbort);
                    reject(e);
                },
                ...(onCacheMiss
                    ? {
                          onCacheMiss: () => {
                              signal?.removeEventListener('abort', onAbort);
                              onCacheMiss();
                          },
                      }
                    : {}),
            });
            if (target) target.postMessage(payload, transfers);
            else this.dispatchToWorker(payload, transfers, signal);
        });
    }

    private abortPendingWork(): void {
        for (const ctrl of this.rangeCtrls) ctrl.abort();
        this.rangeCtrls.clear();
        for (const it of this.tier0Queue.splice(0)) {
            it.reject(new DOMException('Aborted', 'AbortError'));
        }
        for (const it of this.tier1Queue.splice(0)) {
            it.reject(new DOMException('Aborted', 'AbortError'));
        }
        for (const abort of this.abortControllers.values()) abort.abort();
        this.abortControllers.clear();
    }

    public async inspectMetadataInWorker(
        rawMeta: Record<string, any>,
        parsedStatsRaw?: Record<string, any>,
        opts?: ArchiveInspectOptions
    ): Promise<InspectedArchiveMetadata> {
        const res = await this.sendRpc({
            action: 'inspect_archive_metadata',
            rawMeta,
            parsedStatsRaw,
            opts,
        });
        return res.inspected;
    }

    public configureV02Lanes(params: {
        lanes: ClientLaneDescriptor[];
        columnToLane: Record<string, number>;
        placeLaneIndex: number;
        rowIdLaneIndex: number;
        groupsColumnToLane: Record<string, number>;
        archiveMaxZoom: number;
        rootBounds: BoundingBox;
    }): void {
        this.rootBounds = params.rootBounds;
        this.archiveMaxZoom = Math.max(0, Math.min(20, params.archiveMaxZoom));
        this.v02Lanes = params.lanes;
        this.colToLane = new Map(Object.entries(params.columnToLane));
        this.placeLane = params.placeLaneIndex;
        this.rowIdLane = params.rowIdLaneIndex;
        this.allColLanes = params.lanes
            .filter((l) => l.kind === 'columns')
            .map((l) => l.index)
            .sort((a, b) => a - b);
        this.clearRawPickTileCache(false);

        for (const worker of this.allWorkers) {
            const transfers: ArrayBuffer[] = [];
            const workerLanes = params.lanes.map((l) => {
                const buf = l.schemaBytes.slice().buffer as ArrayBuffer;
                if (buf.byteLength > 0) transfers.push(buf);
                return {
                    name: l.name,
                    kind: l.kind,
                    isKnown: l.isKnown,
                    packing: l.packing,
                    schemaBuffer: buf,
                    requireChecksum: true,
                };
            });
            worker.postMessage({ action: 'init_lanes', lanes: workerLanes }, transfers);
        }
    }

    public get isLanesArchive(): boolean {
        return this.v02Lanes !== null;
    }

    private cachePickPiece(
        tileKey: string,
        laneIndex: number,
        rawItem: ArrayBuffer | Uint8Array | null | undefined
    ): ArrayBuffer | null {
        if (!rawItem || rawItem.byteLength === 0 || rawItem.byteLength > MAX_RAW_PICK_CACHE_BYTES) {
            return null;
        }
        const pieceKey = `${tileKey}:${laneIndex}`;
        const existing = this.pickCache.get(pieceKey);
        if (existing) {
            this.pickCache.delete(pieceKey);
            this.pickCache.set(pieceKey, existing);
            return existing.buffer;
        }
        const buf = toArrayBuffer(rawItem, true);
        const byteLength = buf.byteLength;

        while (
            this.pickCache.size >= MAX_RAW_PICK_CACHE_ENTRIES ||
            (this.pickCache.size > 0 &&
                this.pickCacheBytes + byteLength > MAX_RAW_PICK_CACHE_BYTES)
        ) {
            const oldestKey = this.pickCache.keys().next().value;
            if (oldestKey === undefined) break;
            const evicted = this.pickCache.get(oldestKey);
            this.pickCache.delete(oldestKey);
            if (evicted) {
                this.pickCacheBytes = Math.max(0, this.pickCacheBytes - evicted.byteLength);
            }
        }
        this.pickCache.set(pieceKey, { buffer: buf, byteLength });
        this.pickCacheBytes += byteLength;
        return buf;
    }

    private getPickPiece(tileKey: string, laneIndex: number): ArrayBuffer | null {
        const pieceKey = `${tileKey}:${laneIndex}`;
        const entry = this.pickCache.get(pieceKey);
        if (!entry) return null;
        this.pickCache.delete(pieceKey);
        this.pickCache.set(pieceKey, entry);
        return entry.buffer;
    }

    public clearRawPickTileCache(notifyWorkers = true, clearRowIds = false): void {
        this.pickCache.clear();
        this.pickCacheBytes = 0;
        this.workerRowKey.clear();
        if (clearRowIds) {
            this.userRowIdFilterGen++;
            this.egoRowIdFilterGen++;
            this.indexedTileKeys.clear();
            this.tileRowIndexBytes.clear();
            this.hasActiveRowIdFilter = false;
            this.hasActiveEgoRowIdFilter = false;
            this.retainedFilterBufferBytes = 0;
        }
        for (const inflight of this.inflightPieces.values()) {
            inflight.controller.abort();
        }
        this.inflightPieces.clear();
        if (notifyWorkers) {
            for (const worker of this.allWorkers) {
                worker.postMessage({ action: 'clear_row_cache', clearRowIds });
            }
        }
    }

    private notifyWorkersDropTile(key: string): void {
        if (!this.indexedTileKeys.has(key) && !this.tileRowIndexBytes.has(key)) return;
        this.indexedTileKeys.delete(key);
        this.tileRowIndexBytes.delete(key);
        for (const worker of this.allWorkers) {
            worker.postMessage({ action: 'drop_tile', key });
        }
    }

    public setRetainRowIds(enabled: boolean): void {
        if (this.destroyed || this.retainRowIds === enabled) return;
        this.retainRowIds = enabled;
        if (!enabled && !this.hasActiveRowIdFilter && !this.hasActiveEgoRowIdFilter) {
            this.indexedTileKeys.clear();
            this.tileRowIndexBytes.clear();
        }
        for (const worker of this.allWorkers) {
            worker.postMessage({ action: 'set_retain_row_ids', enabled });
        }
    }

    public setCategoryColumns(categories: Record<string, string[]>): void {
        if (this.destroyed) return;
        const categoryDicts: Record<string, string[]> = {};
        for (const [colName, dict] of Object.entries(categories)) {
            if (Array.isArray(dict) && dict.length > 0 && dict.length <= 512) {
                categoryDicts[colName] = dict;
            }
        }
        this.catCols = Object.keys(categoryDicts);
        for (const worker of this.allWorkers) {
            worker.postMessage({ action: 'set_category_columns', categoryDicts });
        }
    }

    private scheduleFlush(): void {
        if (this.flushScheduled || this.destroyed) return;
        this.flushScheduled = true;
        queueMicrotask(() => {
            this.flushScheduled = false;
            if (this.destroyed) return;
            const t0 = this.tier0Queue.splice(0);
            const t1 = this.tier1Queue.splice(0);
            void (async () => {
                if (t0.length > 0) await this.runTier(t0, true);
                if (t1.length > 0 && !this.destroyed) await this.runTier(t1, false);
            })();
        });
    }

    private async runTier(items: PendingPieceReq[], isTier0: boolean): Promise<void> {
        const live = items.filter((it) => {
            if (this.destroyed || it.signal.aborted) {
                it.reject(new DOMException('Aborted', 'AbortError'));
                return false;
            }
            return true;
        });
        if (live.length === 0) return;

        const runAttempt = async (attempt: 0 | 1): Promise<void> => {
            const dirRef = makeRefSignal(
                live.map((it) => it.signal),
                this.rangeCtrls
            );
            let header: any;
            let located: ({ offset: number; length: number } | null)[];
            try {
                header = await this.sharedCache.getHeader(this.coreSource);
                located = await Promise.all(
                    live.map((it) =>
                        it.signal.aborted
                            ? Promise.resolve(null)
                            : locatePieceInDir(
                                  this.sharedCache,
                                  this.coreSource,
                                  header,
                                  it.pieceId,
                                  it.zCheck,
                                  dirRef.controller.signal
                              )
                    )
                );
            } catch (err) {
                dirRef.cleanup();
                if (err instanceof EtagMismatch && attempt === 0 && !this.destroyed) {
                    this.sharedCache.invalidate(this.coreSource);
                    this.fastFetch?.invalidateLeafCache();
                    return runAttempt(1);
                }
                throw err;
            }
            dirRef.cleanup();
            this.directoryWarm = true;

            const toFetch: {
                offset: number;
                length: number;
                lane: number;
                tag: PendingPieceReq;
            }[] = [];
            for (let i = 0; i < live.length; i++) {
                const it = live[i];
                if (it.signal.aborted) {
                    it.reject(new DOMException('Aborted', 'AbortError'));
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
                return this.queue.add(
                    async () => {
                        const active = planTags.filter((t) => {
                            if (this.destroyed || t.signal.aborted) {
                                t.reject(new DOMException('Aborted', 'AbortError'));
                                return false;
                            }
                            return true;
                        });
                        if (active.length === 0) return;

                        const rRef = makeRefSignal(
                            active.map((t) => t.signal),
                            this.rangeCtrls
                        );
                        try {
                            const resp = await this.coreSource.getBytes(
                                plan.offset,
                                plan.length,
                                rRef.controller.signal,
                                header.etag
                            );
                            for (const s of plan.slices) {
                                const rel = s.offset - plan.offset;
                                let outBuf: ArrayBuffer | null = null;
                                for (const t of s.tags) {
                                    if (t.signal.aborted || this.destroyed) {
                                        t.reject(new DOMException('Aborted', 'AbortError'));
                                    } else {
                                        if (!outBuf) {
                                            outBuf = isGzip
                                                ? (decompressSync(
                                                      new Uint8Array(resp.data, rel, s.length)
                                                  ).slice().buffer as ArrayBuffer)
                                                : resp.data.slice(rel, rel + s.length);
                                        }
                                        t.resolve(outBuf);
                                    }
                                }
                            }
                        } catch (err) {
                            if (err instanceof EtagMismatch && attempt === 0 && !this.destroyed) {
                                sawEtag = true;
                                for (const t of active) {
                                    if (!t.signal.aborted) retry.push(t);
                                    else t.reject(new DOMException('Aborted', 'AbortError'));
                                }
                                return;
                            }
                            for (const t of active) {
                                t.reject(
                                    t.signal.aborted
                                        ? new DOMException('Aborted', 'AbortError')
                                        : err
                                );
                            }
                        } finally {
                            rRef.cleanup();
                        }
                    },
                    { priority: (isTier0 ? TIER0_PRIORITY_BOOST : 0) + maxPrio }
                );
            });

            void Promise.all(tasks).then(async () => {
                if (sawEtag && retry.length > 0 && !this.destroyed) {
                    this.sharedCache.invalidate(this.coreSource);
                    this.fastFetch?.invalidateLeafCache();
                    try {
                        await this.runTier(retry, isTier0);
                    } catch (e) {
                        for (const t of retry) t.reject(e);
                    }
                }
            });
        };

        try {
            await runAttempt(0);
        } catch (err) {
            for (const it of live) {
                it.reject(it.signal.aborted ? new DOMException('Aborted', 'AbortError') : err);
            }
        }
    }

    public fetchSingleV02Piece(
        z: number,
        tileId: number,
        laneIndex: number,
        tileKey: string | null,
        priority: number,
        signal: AbortSignal | undefined,
        usePickCache: boolean,
        seedPickCache: boolean
    ): Promise<ArrayBuffer | null> {
        if (this.destroyed) return Promise.resolve(null);
        if (signal?.aborted) {
            return Promise.reject(new DOMException('Aborted', 'AbortError'));
        }
        if (this.v02Lanes) {
            const desc = this.v02Lanes[laneIndex];
            if (!desc || !desc.isKnown) {
                return Promise.reject(
                    new Error(`Cannot fetch unknown or out-of-range v0.2 lane ${laneIndex}`)
                );
            }
        }
        if (usePickCache && tileKey) {
            const hit = this.getPickPiece(tileKey, laneIndex);
            if (hit) return Promise.resolve(hit);
        }

        const inflightKey = `${tileId}:${laneIndex}`;
        let inflight = this.inflightPieces.get(inflightKey);
        if (!inflight) {
            const controller = new AbortController();
            const waiters = new Set<object>();
            const pieceId = laneIndex * V02_LANE_STEP + tileId;
            const zCheck = this.v02Lanes ? null : z;
            const promise = new Promise<ArrayBuffer | null>((resolve, reject) => {
                const entry: PendingPieceReq = {
                    pieceId,
                    zCheck,
                    priority,
                    signal: controller.signal,
                    resolve: (buf) => {
                        if (buf && seedPickCache && tileKey) {
                            this.cachePickPiece(tileKey, laneIndex, buf);
                        }
                        resolve(buf);
                    },
                    reject,
                };
                if (z <= 2) this.tier0Queue.push(entry);
                else this.tier1Queue.push(entry);
                this.scheduleFlush();
            }).finally(() => {
                if (this.inflightPieces.get(inflightKey)?.controller === controller) {
                    this.inflightPieces.delete(inflightKey);
                }
            });
            inflight = { promise, controller, waiters };
            this.inflightPieces.set(inflightKey, inflight);
        }

        const token = {};
        inflight.waiters.add(token);
        const captured = inflight;
        const onAbort = () => {
            captured.waiters.delete(token);
            queueMicrotask(() => {
                if (captured.waiters.size === 0) {
                    captured.controller.abort();
                    if (this.inflightPieces.get(inflightKey) === captured) {
                        this.inflightPieces.delete(inflightKey);
                    }
                }
            });
        };
        signal?.addEventListener('abort', onAbort, { once: true });

        return inflight.promise
            .then((buf) => {
                if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
                if (buf && seedPickCache && tileKey) {
                    this.cachePickPiece(tileKey, laneIndex, buf);
                }
                return buf;
            })
            .finally(() => {
                signal?.removeEventListener('abort', onAbort);
                captured.waiters.delete(token);
            });
    }

    private requestPieces(
        z: number,
        tileId: number,
        tileKey: string | null,
        laneIndices: ReadonlyArray<number>,
        priority: number,
        signal: AbortSignal | undefined,
        usePickCache: boolean,
        seedPickCache: boolean
    ): Promise<(ArrayBuffer | null)[]> {
        return Promise.all(
            laneIndices.map((lIdx) =>
                this.fetchSingleV02Piece(
                    z,
                    tileId,
                    lIdx,
                    tileKey,
                    priority,
                    signal,
                    usePickCache,
                    seedPickCache
                )
            )
        );
    }

    private indexLanes(): number[] {
        const set = new Set<number>();
        if (this.placeLane >= 0) set.add(this.placeLane);
        if (this.rowIdLane >= 0) set.add(this.rowIdLane);
        for (const col of this.catCols) {
            const lIdx = this.colToLane.get(col);
            if (lIdx !== undefined) set.add(lIdx);
        }
        return Array.from(set).sort((a, b) => a - b);
    }

    private loadLanes(): number[] {
        const set = new Set<number>();
        if (this.placeLane >= 0) set.add(this.placeLane);
        for (const col of this.requestedColumns) {
            if (col === 'xy_u16' || col === 'x_u16' || col === 'y_u16') continue;
            const lIdx = this.colToLane.get(col);
            if (lIdx !== undefined) set.add(lIdx);
        }
        if (this.retainRowIds || this.hasActiveRowIdFilter || this.hasActiveEgoRowIdFilter) {
            if (this.rowIdLane >= 0) set.add(this.rowIdLane);
            if (this.hasActiveRowIdFilter) {
                for (const col of this.catCols) {
                    const lIdx = this.colToLane.get(col);
                    if (lIdx !== undefined) set.add(lIdx);
                }
            }
        }
        return Array.from(set).sort((a, b) => a - b);
    }

    private hasUnindexedActiveTiles(): boolean {
        for (const k of this.activeTiles.keys()) {
            if (!this.indexedTileKeys.has(k)) return true;
        }
        return false;
    }

    private async ensureResidentTilesIndexed(): Promise<void> {
        if (this.destroyed) return;
        const missingKeys: string[] = [];
        for (const key of this.activeTiles.keys()) {
            if (!this.indexedTileKeys.has(key)) {
                missingKeys.push(key);
            }
        }
        if (missingKeys.length === 0) return;

        const concurrency = Math.max(1, Math.min(6, missingKeys.length));
        let cursor = 0;
        await Promise.all(
            Array.from({ length: concurrency }, async () => {
                while (cursor < missingKeys.length && !this.destroyed) {
                    const key = missingKeys[cursor++];
                    if (!this.activeTiles.has(key)) continue;
                    const [zStr, xStr, yStr] = key.split('/');
                    const z = parseInt(zStr, 10);
                    const x = parseInt(xStr, 10);
                    const y = parseInt(yStr, 10);
                    const laneIndices = this.v02Lanes ? this.indexLanes() : undefined;
                    const rawSlices = await this.requestPieces(
                        z,
                        zxyToTileId(z, x, y),
                        key,
                        laneIndices ?? [0],
                        z <= 2 ? 400 : 200,
                        undefined,
                        true,
                        true
                    );
                    if (!rawSlices || rawSlices.every((s) => !s) || this.destroyed || !this.activeTiles.has(key)) {
                        continue;
                    }

                    const { copies, transfers } = prepareSliceTransfers(rawSlices, true);
                    const res = await this.sendRpc(
                        { action: 'index_tile_rowids', key, buffers: copies, laneIndices },
                        transfers
                    );
                    if (this.destroyed) break;
                    if (this.activeTiles.has(key)) {
                        this.indexedTileKeys.add(key);
                        if (typeof res.rowIndexBytes === 'number' && res.rowIndexBytes > 0) {
                            this.tileRowIndexBytes.set(key, res.rowIndexBytes);
                        }
                        const t = this.activeTiles.get(key);
                        if (t) {
                            if (
                                this.hasActiveRowIdFilter &&
                                Array.isArray(res.slices) &&
                                res.slices.length > 0
                            ) {
                                t.rowMaskSlices = res.slices;
                                if (res.catBitsets) t.rowMaskCatBitsets = res.catBitsets;
                            }
                            if (
                                this.hasActiveEgoRowIdFilter &&
                                Array.isArray(res.egoSlices) &&
                                res.egoSlices.length > 0
                            ) {
                                t.egoRowMaskSlices = res.egoSlices;
                            }
                        }
                    } else {
                        this.notifyWorkersDropTile(key);
                    }
                }
            })
        );
    }

    private enqueueRowIdFilterOp<T>(fn: () => Promise<T>): Promise<T> {
        const run = this.rowIdFilterQueue.then(fn, fn);
        this.rowIdFilterQueue = run.then(
            () => undefined,
            () => undefined
        );
        return run;
    }

    private clearTileUserMasks(): void {
        for (const tile of this.activeTiles.values()) {
            delete tile.rowMaskSlices;
            delete tile.rowMaskCatBitsets;
        }
    }

    private clearTileEgoMasks(): void {
        for (const tile of this.activeTiles.values()) {
            delete tile.egoRowMaskSlices;
        }
    }

    public setRowIdFilter(
        ids: Iterable<number | bigint | string> | Uint32Array | BigUint64Array | null,
        probeRowIds?: BigUint64Array | null
    ): Promise<{
        masks: Map<string, ArrayBuffer[]>;
        catBitsets: Map<string, Record<string, Uint32Array>>;
        probeMatches: Uint8Array | null;
        hasEffectiveMask: boolean;
        inputRowCount: number;
    }> {
        if (this.destroyed) {
            return Promise.resolve({
                masks: new Map(),
                catBitsets: new Map(),
                probeMatches: null,
                hasEffectiveMask: false,
                inputRowCount: 0,
            });
        }
        const myGen = ++this.userRowIdFilterGen;
        if (ids === null) {
            this.hasActiveRowIdFilter = false;
            this.clearTileUserMasks();
        }
        return this.enqueueRowIdFilterOp(() =>
            this.executeSetRowIdFilter(ids, probeRowIds, myGen)
        );
    }

    private async broadcastWorkerFilterClear(
        action: 'set_rowid_filter' | 'set_ego_rowid_filter'
    ): Promise<boolean> {
        const responses = await Promise.all(
            this.allWorkers.map((w) => this.sendRpc({ action, hasFilter: false }, [], w))
        );
        return responses.some((r) => Boolean(r?.hasAnyActiveFilter));
    }

    private async executeSetRowIdFilter(
        ids: Iterable<number | bigint | string> | Uint32Array | BigUint64Array | null,
        probeRowIds: BigUint64Array | null | undefined,
        myGen: number
    ): Promise<{
        masks: Map<string, ArrayBuffer[]>;
        catBitsets: Map<string, Record<string, Uint32Array>>;
        probeMatches: Uint8Array | null;
        hasEffectiveMask: boolean;
        inputRowCount: number;
    }> {
        const result = new Map<string, ArrayBuffer[]>();
        const catBitsets = new Map<string, Record<string, Uint32Array>>();
        const emptyRes = () => ({
            masks: result,
            catBitsets,
            probeMatches: null,
            hasEffectiveMask: false,
            inputRowCount: 0,
        });
        if (this.destroyed || myGen !== this.userRowIdFilterGen) return emptyRes();

        if (ids === null) {
            this.hasActiveRowIdFilter = false;
            this.retainedFilterBufferBytes = 0;
            this.clearTileUserMasks();
            const hasAnyActiveFilter = await this.broadcastWorkerFilterClear('set_rowid_filter');
            if (this.destroyed || myGen !== this.userRowIdFilterGen) return emptyRes();
            this.clearTileUserMasks();
            if (!hasAnyActiveFilter && !this.retainRowIds && !this.hasActiveEgoRowIdFilter) {
                this.indexedTileKeys.clear();
                this.tileRowIndexBytes.clear();
            }
            return emptyRes();
        }

        const { rawU32, rawU64 } = parseRowIdIterable(ids);
        const inputRowCount = rawU32?.length ?? rawU64?.length ?? 0;
        this.setRetainRowIds(true);
        await this.ensureResidentTilesIndexed();
        if (this.destroyed || myGen !== this.userRowIdFilterGen) return emptyRes();
        this.hasActiveRowIdFilter = true;
        const singleFilterBytes = rawU32?.byteLength ?? rawU64?.byteLength ?? 0;
        this.retainedFilterBufferBytes = singleFilterBytes * this.allWorkers.length;

        let probeMatches: Uint8Array | null = null;
        const workerResponses = await Promise.all(
            this.allWorkers.map(async (worker, workerIdx) => {
                const u32Copy = rawU32 ? (rawU32.slice().buffer as ArrayBuffer) : null;
                const u64Copy = rawU64 ? (rawU64.slice().buffer as ArrayBuffer) : null;
                const probeCopy =
                    workerIdx === 0 && probeRowIds && probeRowIds.length > 0
                        ? (probeRowIds.slice().buffer as ArrayBuffer)
                        : null;
                const transfers: ArrayBuffer[] = [];
                if (u32Copy) transfers.push(u32Copy);
                if (u64Copy) transfers.push(u64Copy);
                if (probeCopy) transfers.push(probeCopy);
                const res = await this.sendRpc(
                    {
                        action: 'set_rowid_filter',
                        hasFilter: true,
                        isSorted: false,
                        u32Buffer: u32Copy,
                        u64Buffer: u64Copy,
                        probeRowIdsBuffer: probeCopy,
                    },
                    transfers,
                    worker
                );
                if (workerIdx === 0 && res.probeMaskBuffer instanceof ArrayBuffer) {
                    probeMatches = new Uint8Array(res.probeMaskBuffer);
                }
                return (res.masks ?? []) as {
                    key: string;
                    slices: ArrayBuffer[];
                    catBitsets?: Record<string, Uint32Array>;
                }[];
            })
        );
        if (this.destroyed || myGen !== this.userRowIdFilterGen) return emptyRes();

        for (const masks of workerResponses) {
            for (const m of masks) {
                result.set(m.key, m.slices);
                if (m.catBitsets) catBitsets.set(m.key, m.catBitsets);
                const tile = this.activeTiles.get(m.key);
                if (tile && !tile.uploadedToGpu) {
                    tile.rowMaskSlices = m.slices;
                    if (m.catBitsets) tile.rowMaskCatBitsets = m.catBitsets;
                    else delete tile.rowMaskCatBitsets;
                }
            }
        }
        if (this.hasUnindexedActiveTiles()) {
            await this.ensureResidentTilesIndexed();
            if (this.destroyed || myGen !== this.userRowIdFilterGen) return emptyRes();
            for (const [k, tile] of this.activeTiles.entries()) {
                if (!result.has(k) && tile.rowMaskSlices) {
                    result.set(k, tile.rowMaskSlices);
                    if (tile.rowMaskCatBitsets) catBitsets.set(k, tile.rowMaskCatBitsets);
                    if (tile.uploadedToGpu) {
                        delete tile.rowMaskSlices;
                        delete tile.rowMaskCatBitsets;
                    }
                }
            }
        }
        return { masks: result, catBitsets, probeMatches, hasEffectiveMask: true, inputRowCount };
    }

    public setEgoRowIdFilter(
        egoIds: BigUint64Array | null
    ): Promise<{ masks: Map<string, ArrayBuffer[]>; hasEffectiveMask: boolean }> {
        if (this.destroyed) {
            return Promise.resolve({ masks: new Map(), hasEffectiveMask: false });
        }
        const myGen = ++this.egoRowIdFilterGen;
        if (egoIds === null) {
            this.hasActiveEgoRowIdFilter = false;
            this.clearTileEgoMasks();
        }
        return this.enqueueRowIdFilterOp(() => this.executeSetEgoRowIdFilter(egoIds, myGen));
    }

    private async executeSetEgoRowIdFilter(
        egoIds: BigUint64Array | null,
        myGen: number
    ): Promise<{ masks: Map<string, ArrayBuffer[]>; hasEffectiveMask: boolean }> {
        const result = new Map<string, ArrayBuffer[]>();
        const emptyEgo = () => ({ masks: result, hasEffectiveMask: false });
        if (this.destroyed || myGen !== this.egoRowIdFilterGen) return emptyEgo();

        if (egoIds === null) {
            this.hasActiveEgoRowIdFilter = false;
            this.clearTileEgoMasks();
            const hasAnyActiveFilter =
                await this.broadcastWorkerFilterClear('set_ego_rowid_filter');
            if (this.destroyed || myGen !== this.egoRowIdFilterGen) return emptyEgo();
            this.clearTileEgoMasks();
            if (!hasAnyActiveFilter && !this.retainRowIds && !this.hasActiveRowIdFilter) {
                this.indexedTileKeys.clear();
                this.tileRowIndexBytes.clear();
            }
            return emptyEgo();
        }

        this.setRetainRowIds(true);
        await this.ensureResidentTilesIndexed();
        if (this.destroyed || myGen !== this.egoRowIdFilterGen) return emptyEgo();
        this.hasActiveEgoRowIdFilter = true;

        const workerResponses = await Promise.all(
            this.allWorkers.map(async (worker) => {
                const u64Copy = egoIds.slice().buffer as ArrayBuffer;
                const res = await this.sendRpc(
                    {
                        action: 'set_ego_rowid_filter',
                        hasFilter: true,
                        isSorted: false,
                        u64Buffer: u64Copy,
                    },
                    [u64Copy],
                    worker
                );
                return (res?.masks ?? []) as { key: string; slices: ArrayBuffer[] }[];
            })
        );
        if (this.destroyed || myGen !== this.egoRowIdFilterGen) {
            return { masks: result, hasEffectiveMask: false };
        }
        for (const masks of workerResponses) {
            for (const m of masks) {
                result.set(m.key, m.slices);
                const tile = this.activeTiles.get(m.key);
                if (tile && !tile.uploadedToGpu) {
                    tile.egoRowMaskSlices = m.slices;
                }
            }
        }
        if (this.hasUnindexedActiveTiles()) {
            await this.ensureResidentTilesIndexed();
            if (this.destroyed || myGen !== this.egoRowIdFilterGen) {
                return { masks: result, hasEffectiveMask: false };
            }
            for (const [k, tile] of this.activeTiles.entries()) {
                if (!result.has(k) && tile.egoRowMaskSlices) {
                    result.set(k, tile.egoRowMaskSlices);
                    if (tile.uploadedToGpu) delete tile.egoRowMaskSlices;
                }
            }
        }
        return { masks: result, hasEffectiveMask: true };
    }

    /**
     * Probes arbitrary 64-bit `row_id`s against the active sorted `setFilteredRowIds` arrays
     * on worker 0 without detaching the caller's `probeRowIds` view. Returns `null` when no
     * `row_id` filter is active.
     */
    public async probeRowIdsInActiveFilter(
        probeRowIds: BigUint64Array
    ): Promise<Uint8Array | null> {
        if (this.destroyed || !this.hasActiveRowIdFilter || this.allWorkers.length === 0) {
            return null;
        }
        if (probeRowIds.length === 0) {
            return new Uint8Array(0);
        }
        const probeCopy = probeRowIds.slice().buffer as ArrayBuffer;
        const res = await this.sendRpc(
            { action: 'probe_rowids', probeRowIdsBuffer: probeCopy },
            [probeCopy],
            this.allWorkers[0]
        );
        return res.probeMaskBuffer instanceof ArrayBuffer
            ? new Uint8Array(res.probeMaskBuffer)
            : null;
    }

    /** Queries loaded visible tiles in workers for `row_id`s matching a spatial `rect` or `lasso`. */
    public async queryLoadedSpatialSelection(
        spec: WorkerSpatialQuerySpec,
        maxCount?: number
    ): Promise<{
        rowIds: number[];
        rowIdsBigInt: bigint[];
        totalMatched: number;
        truncated: boolean;
    }> {
        if (this.destroyed) {
            return { rowIds: [], rowIdsBigInt: [], totalMatched: 0, truncated: false };
        }
        const cap =
            maxCount !== undefined && Number.isFinite(maxCount) && maxCount >= 0
                ? Math.trunc(maxCount)
                : Infinity;
        if (cap === 0) {
            return { rowIds: [], rowIdsBigInt: [], totalMatched: 0, truncated: true };
        }

        this.setRetainRowIds(true);
        await this.ensureResidentTilesIndexed();
        if (this.destroyed) {
            return { rowIds: [], rowIdsBigInt: [], totalMatched: 0, truncated: false };
        }

        const visibleKeys = Array.from(this.currentlyVisibleIds);
        const results = await Promise.all(
            this.allWorkers.map(async (worker) => {
                const res = await this.sendRpc(
                    {
                        action: 'query_loaded_selection',
                        visibleKeys,
                        spec,
                        ...(Number.isFinite(cap) ? { maxIds: cap } : {}),
                    },
                    [],
                    worker
                );
                return {
                    idsBuffer: res.idsBuffer as ArrayBuffer,
                    totalMatched: Number(res.totalMatched ?? 0),
                };
            })
        );
        return mergeSpatialSelectionChunks(results, cap);
    }

    public setRootBounds(rootBounds: BoundingBox): void {
        this.rootBounds = rootBounds;
    }

    public setColOrigins(origins: Record<string, number>): void {
        this.colOrigins = { ...origins };
    }

    private recycleColumnMap(columns: Record<string, ArrayBuffer> | undefined): void {
        if (!columns) return;
        let currentPoolBytes = 0;
        for (const arr of this.colPool.values()) {
            for (const b of arr) currentPoolBytes += b.byteLength;
        }
        const perColCap = Math.min(MAX_COL_POOL_PER_COLUMN, Math.max(2, this.allWorkers.length + 2));
        for (const colName of Object.keys(columns)) {
            const buf = columns[colName];
            if (!buf || buf.byteLength === 0) continue;
            if (!this.requestedColumns.includes(colName)) continue;
            if (currentPoolBytes + buf.byteLength > MAX_COL_POOL_TOTAL_BYTES) continue;
            let pool = this.colPool.get(colName);
            if (!pool) {
                pool = [];
                this.colPool.set(colName, pool);
            }
            if (pool.length < perColCap) {
                pool.push(buf);
                currentPoolBytes += buf.byteLength;
            }
        }
    }

    /**
     * Releases a tile's CPU `ArrayBuffer`s immediately after they have been uploaded to `GPUBuffer`s,
     * eliminating duplicate CPU TypedArray retention across cached tiles.
     */
    public releaseTileCpuBuffers(tile: TileData): void {
        if (tile.columns) {
            this.recycleColumnMap(tile.columns);
            tile.columns = {};
        }
        delete tile.rowMaskSlices;
        delete tile.rowMaskCatBitsets;
        delete tile.egoRowMaskSlices;
        tile.uploadedToGpu = true;
    }

    /** Returns exact CPU `ArrayBuffer` retention & recycling pool metrics for Phase 6 lifecycle audits. */
    public getCpuMemoryStats(): {
        activeTileCount: number;
        uploadedTileCount: number;
        retainedTileColumnArrays: number;
        retainedTileCpuBytes: number;
        pooledColumnBuffers: number;
        pooledColumnBytes: number;
        pooledRawPayloadBuffers: number;
        pooledRawPayloadBytes: number;
        rawPickCacheEntries: number;
        rawPickCacheBytes: number;
        totalRetainedCpuBytes: number;
    } {
        let uploadedTileCount = 0;
        let retainedTileColumnArrays = 0;
        let retainedTileCpuBytes = 0;
        for (const tile of this.activeTiles.values()) {
            if (tile.uploadedToGpu) uploadedTileCount++;
            if (tile.columns) {
                for (const k of Object.keys(tile.columns)) {
                    const b = tile.columns[k];
                    if (b) {
                        retainedTileColumnArrays++;
                        retainedTileCpuBytes += b.byteLength;
                    }
                }
            }
        }
        let pooledColumnBuffers = 0;
        let pooledColumnBytes = 0;
        for (const arr of this.colPool.values()) {
            for (const b of arr) {
                pooledColumnBuffers++;
                pooledColumnBytes += b.byteLength;
            }
        }
        let workerRowIndexBytes = 0;
        for (const b of this.tileRowIndexBytes.values()) {
            workerRowIndexBytes += b;
        }
        return {
            activeTileCount: this.activeTiles.size,
            uploadedTileCount,
            retainedTileColumnArrays,
            retainedTileCpuBytes,
            pooledColumnBuffers,
            pooledColumnBytes,
            pooledRawPayloadBuffers: 0,
            pooledRawPayloadBytes: 0,
            rawPickCacheEntries: this.pickCache.size,
            rawPickCacheBytes: this.pickCacheBytes,
            totalRetainedCpuBytes:
                retainedTileCpuBytes +
                pooledColumnBytes +
                this.pickCacheBytes +
                workerRowIndexBytes +
                this.retainedFilterBufferBytes,
        };
    }

    private recycleAbortedPayload(payload: any) {
        if (payload?.pooledColumns) {
            this.recycleColumnMap(payload.pooledColumns);
        }
    }

    private dispatchToWorker(payload: any, transfer: any[], abortSignal?: AbortSignal) {
        if (this.destroyed || abortSignal?.aborted) {
            this.recycleAbortedPayload(payload);
            return;
        }
        const worker = this.idleWorkers.shift();
        if (worker) {
            if (payload.reqId) {
                const req = this.resolvers.get(payload.reqId);
                if (req) req.tWorkerStart = performance.now();
            }
            worker.postMessage(payload, transfer);
        } else if (
            payload.action === 'decompress' ||
            payload.action === 'get_schema' ||
            payload.action === 'inspect_archive_metadata'
        ) {
            this.pendingTasks.unshift({ payload, transfer, abortSignal });
        } else {
            this.pendingTasks.push({ payload, transfer, abortSignal });
        }
    }

    private checkPendingTasks(worker: Worker) {
        if (this.destroyed) return;
        while (this.pendingTasks.length > 0) {
            const task = this.pendingTasks.shift()!;
            if (task.abortSignal?.aborted) {
                this.recycleAbortedPayload(task.payload);
                continue;
            }
            if (task.payload.reqId) {
                const req = this.resolvers.get(task.payload.reqId);
                if (req) req.tWorkerStart = performance.now();
            }
            worker.postMessage(task.payload, task.transfer);
            return;
        }
        this.idleWorkers.push(worker);
    }

    public setRequestedColumns(cols: string[]) {
        const normalized = cols.includes('xy_u16') ? [...cols] : ['xy_u16', ...cols];
        const alreadyLoaded =
            (this.activeTiles.size > 0 || this.loadingTiles.size > 0) &&
            normalized.every((c) => this.requestedColumns.includes(c));

        if (alreadyLoaded) {
            return;
        }
        if (
            this.activeTiles.size === 0 &&
            this.loadingTiles.size === 0 &&
            normalized.length === this.requestedColumns.length &&
            normalized.every((c, i) => c === this.requestedColumns[i])
        ) {
            return;
        }

        // Prune buffer pools for columns that are no longer active when resetting tiles
        const nextSet = new Set(normalized);
        for (const pooledCol of Array.from(this.colPool.keys())) {
            if (!nextSet.has(pooledCol)) {
                this.colPool.delete(pooledCol);
            }
        }

        // F-09: Notify GPU store to unload every active tile BEFORE recycling/clearing buffers!
        this.requestedColumns = normalized;
        if (this.onTileUnloaded) {
            for (const key of this.activeTiles.keys()) {
                this.onTileUnloaded(key);
            }
        }

        for (const [key, tile] of this.activeTiles.entries()) {
            this.notifyWorkersDropTile(key);
            this.recycleColumnMap(tile.columns);
            tile.columns = {};
        }

        this.activeTiles.clear();
        this.lastSeenTimestamp.clear();
        this.failedTileBackoff.clear();
        for (const timer of this.retryTimers) clearTimeout(timer);
        this.retryTimers.clear();
        this.cacheChanged = true;
        this.queue.clear();
        this.loadingTiles.clear();
        this.abortPendingWork();
        this.clearRawPickTileCache(true, false);
    }

    private dispatchDecodeRowWithBuffers(
        workerCacheKey: string,
        rawSlices: (ArrayBuffer | null)[],
        rowIndex: number,
        categories: Record<string, string[]>,
        signal?: AbortSignal,
        laneIndices?: ReadonlyArray<number>,
        fallbackXY?: { xU16: number; yU16: number }
    ): Promise<DecodedTileRow | null> {
        if (this.destroyed) return Promise.resolve(null);
        const { copies, transfers } = prepareSliceTransfers(rawSlices, true);
        return this.sendRpc(
            {
                action: 'decode_row',
                key: workerCacheKey,
                buffers: copies,
                laneIndices,
                rowIndex,
                categories,
                fallbackXY,
            },
            transfers,
            undefined,
            signal
        );
    }

    public async decodeTileRow(
        z: number,
        x: number,
        y: number,
        rowIndex: number,
        categories: Record<string, string[]> = {},
        signal?: AbortSignal,
        options?: {
            mode?: 'hover' | 'full';
            columns?: ReadonlyArray<string>;
            fallbackXY?: { xU16: number; yU16: number };
        }
    ): Promise<DecodedTileRow | null> {
        if (this.destroyed || rowIndex < 0) return null;
        if (signal?.aborted) {
            throw new DOMException('Hover decode aborted', 'AbortError');
        }

        const tileKey = `${z}/${x}/${y}`;
        let laneIndices: number[] | undefined;
        let fullWorkerCacheKey: string | undefined;
        if (this.v02Lanes) {
            const isHover = options?.mode === 'hover';
            if (isHover) {
                const set = new Set<number>();
                if (this.rowIdLane >= 0) set.add(this.rowIdLane);
                const cols = options?.columns ?? this.requestedColumns;
                for (const c of cols) {
                    if (c === 'xy_u16' || c === 'x_u16' || c === 'y_u16') continue;
                    const lIdx = this.colToLane.get(c);
                    if (lIdx !== undefined) set.add(lIdx);
                }
                if (
                    this.placeLane >= 0 &&
                    (!options?.fallbackXY ||
                        this.pickCache.has(`${tileKey}:${this.placeLane}`))
                ) {
                    set.add(this.placeLane);
                }
                laneIndices = Array.from(set).sort((a, b) => a - b);
            } else {
                laneIndices = this.allColLanes;
            }
            fullWorkerCacheKey = `${this.clientSeq}:${tileKey}|L:${this.allColLanes.join(',')}`;
        }

        const workerCacheKey = laneIndices
            ? `${this.clientSeq}:${tileKey}|L:${laneIndices.join(',')}`
            : `${this.clientSeq}:${tileKey}`;

        const warmIdx = this.idleWorkers.findIndex((w) => {
            const wk = this.workerRowKey.get(w);
            return (
                wk === workerCacheKey ||
                (options?.mode === 'hover' && fullWorkerCacheKey !== undefined && wk === fullWorkerCacheKey)
            );
        });
        if (warmIdx >= 0) {
            const matchedKey = this.workerRowKey.get(this.idleWorkers[warmIdx])!;
            for (const lIdx of laneIndices ?? [0]) this.getPickPiece(tileKey, lIdx);
            const warmWorker = this.idleWorkers.splice(warmIdx, 1)[0];
            let missed = false;
            const hit = await new Promise<DecodedTileRow | null>((resolve, reject) => {
                this.sendRpc(
                    {
                        action: 'decode_row',
                        key: matchedKey,
                        buffers: null,
                        rowIndex,
                        categories,
                        fallbackXY: options?.fallbackXY,
                    },
                    [],
                    warmWorker,
                    signal,
                    () => {
                        missed = true;
                        resolve(null);
                    }
                ).then(resolve, reject);
            });
            if (!missed) return hit;
        }

        const rawSlices = await this.requestPieces(
            z,
            zxyToTileId(z, x, y),
            tileKey,
            laneIndices ?? [0],
            z <= 2 ? 500 : 250,
            signal,
            true,
            true
        );
        if (!rawSlices || rawSlices.every((s) => !s) || this.destroyed) return null;
        return this.dispatchDecodeRowWithBuffers(
            workerCacheKey,
            rawSlices,
            rowIndex,
            categories,
            signal,
            laneIndices,
            options?.fallbackXY
        );
    }

    public destroy() {
        if (this.destroyed) return;
        this.destroyed = true;
        this.fastFetch?.abortPrefetch();
        this.clearRawPickTileCache(false);
        for (const timer of this.retryTimers) {
            clearTimeout(timer);
        }
        this.retryTimers.clear();
        this.queue.clear();
        this.abortPendingWork();
        for (const [, rpcReq] of this.rowDecodeResolvers) {
            rpcReq.reject(new Error('PMTilesClient destroyed'));
        }
        this.rowDecodeResolvers.clear();
        this.userRowIdFilterGen++;
        this.egoRowIdFilterGen++;
        this.indexedTileKeys.clear();
        this.tileRowIndexBytes.clear();
        this.hasActiveRowIdFilter = false;
        this.hasActiveEgoRowIdFilter = false;
        this.retainedFilterBufferBytes = 0;
        for (const worker of this.allWorkers) {
            worker.terminate();
        }
        this.allWorkers = [];
        this.idleWorkers = [];
        this.pendingTasks = [];
        this.activeTiles.clear();
        this.loadingTiles.clear();
        this.colPool.clear();
        this.failedTileBackoff.clear();
        this.permanentlyFailedTiles.clear();
    }

    private handleWorkerMessage(e: MessageEvent, worker: Worker) {
        if (this.destroyed) return;
        const data = e.data;
        if (
            data.action === 'set_rowid_filter' ||
            data.action === 'set_ego_rowid_filter' ||
            data.action === 'query_loaded_selection' ||
            data.action === 'index_tile_rowids' ||
            data.action === 'probe_rowids' ||
            data.action === 'decompress' ||
            data.action === 'get_schema' ||
            data.action === 'inspect_archive_metadata'
        ) {
            const resolver = this.rowDecodeResolvers.get(data.id);
            if (resolver) {
                this.rowDecodeResolvers.delete(data.id);
                if (data.error) resolver.reject(new Error(data.error));
                else resolver.resolve(data);
            }
            if (
                data.action === 'index_tile_rowids' ||
                data.action === 'decompress' ||
                data.action === 'get_schema' ||
                data.action === 'inspect_archive_metadata'
            ) {
                this.checkPendingTasks(worker);
            }
            return;
        }

        if (data.action === 'decode_row') {
            if (!data.error && !data.cacheMiss && typeof data.cachedKey === 'string') {
                this.workerRowKey.set(worker, data.cachedKey);
            } else if (data.cacheMiss) {
                this.workerRowKey.delete(worker);
            }
            const resolver = this.rowDecodeResolvers.get(data.id);
            if (resolver) {
                this.rowDecodeResolvers.delete(data.id);
                if (data.cacheMiss && resolver.onCacheMiss) {
                    resolver.onCacheMiss();
                } else if (data.error) {
                    resolver.reject(new Error(data.error));
                } else if (!data.result) {
                    resolver.resolve(null);
                } else {
                    const r = data.result;
                    resolver.resolve({
                        rowId: r.rowId,
                        ...(r.rowIdBigIntStr ? { rowIdBigInt: BigInt(r.rowIdBigIntStr) } : {}),
                        xU16: r.xU16,
                        yU16: r.yU16,
                        attributes: r.attributes || {},
                    } as DecodedTileRow);
                }
            }
            this.checkPendingTasks(worker);
            return;
        }

        const resolverKey = data.reqId || data.key;
        if (data.error) {
            console.error('Worker error:', data.error);
        }
        if (!data.columns || !data.columns['xy_u16']) {
            const resolver = this.resolvers.get(resolverKey);
            if (resolver) {
                this.resolvers.delete(resolverKey);
                if (resolver.signal && resolver.onAbort) {
                    resolver.signal.removeEventListener('abort', resolver.onAbort);
                }
                resolver.reject(new Error(data.error || 'No xBuffer/yBuffer'));
            }
            this.checkPendingTasks(worker);
            return;
        }

        const numRows = data.numRows;
        const req = this.resolvers.get(resolverKey);
        if (req) {
            this.resolvers.delete(resolverKey);
            if (req.signal && req.onAbort) {
                req.signal.removeEventListener('abort', req.onAbort);
            }
            if (data.error) {
                req.reject(new Error(data.error));
            } else {
                if (data.dictionaries && this.onDictionariesLoaded) {
                    this.onDictionariesLoaded(data.dictionaries);
                }
                if (typeof data.rowIndexBytes === 'number' && data.rowIndexBytes > 0) {
                    this.indexedTileKeys.add(data.key);
                    this.tileRowIndexBytes.set(data.key, data.rowIndexBytes);
                    for (const w of this.allWorkers) {
                        if (w !== worker) {
                            w.postMessage({ action: 'drop_tile', key: data.key });
                        }
                    }
                }
                const tileData: TileData = {
                    key: data.key,
                    columns: data.columns,
                    numRows,
                    needsUpdate: true,
                    uploadedToGpu: false,
                    ...(this.hasActiveRowIdFilter &&
                    Array.isArray(data.rowMaskSlices) &&
                    data.rowMaskSlices.length > 0
                        ? {
                              rowMaskSlices: data.rowMaskSlices,
                              ...(data.rowMaskCatBitsets
                                  ? { rowMaskCatBitsets: data.rowMaskCatBitsets }
                                  : {}),
                          }
                        : {}),
                    ...(this.hasActiveEgoRowIdFilter &&
                    Array.isArray(data.egoRowMaskSlices) &&
                    data.egoRowMaskSlices.length > 0
                        ? { egoRowMaskSlices: data.egoRowMaskSlices }
                        : {}),
                };
                req.resolve(tileData);

                const tWorkerEnd = performance.now();
                const netMs = Math.max(0, req.tNetEnd - req.t0);
                // Prefer pure synchronous worker decode time (`data.decodeMs`) to exclude main-thread queue & cold WASM compile
                const workerMs =
                    typeof data.decodeMs === 'number' && Number.isFinite(data.decodeMs)
                        ? Math.max(0, data.decodeMs)
                        : Math.max(0, tWorkerEnd - (req.tWorkerStart || req.tNetEnd));

                const isSteadySample = Boolean(data.wasWarm) && req.wasDirectoryWarm;
                if (!isSteadySample) {
                    this.fetchTelemetry.coldBootMs = Math.max(
                        this.fetchTelemetry.coldBootMs,
                        netMs + workerMs
                    );
                } else {
                    this.fetchTelemetry.steadyTotals.push(netMs + workerMs);
                    if (this.fetchTelemetry.steadyTotals.length > 50) {
                        this.fetchTelemetry.steadyTotals.shift();
                    }
                }

                this.fetchTelemetry.net.push(netMs);
                this.fetchTelemetry.worker.push(workerMs);
                if (this.fetchTelemetry.net.length > 50) {
                    this.fetchTelemetry.net.shift();
                    this.fetchTelemetry.worker.shift();
                }

                // Compute SLO P95 over steady-state samples once available (so cold WASM/directory boot never pins SLO red)
                const sloSource =
                    this.fetchTelemetry.steadyTotals.length > 0
                        ? this.fetchTelemetry.steadyTotals
                        : this.fetchTelemetry.net.map(
                              (n, i) => n + (this.fetchTelemetry.worker[i] ?? 0)
                          );
                const sortedTotals = [...sloSource].sort((a, b) => a - b);
                const p95Idx = Math.min(
                    sortedTotals.length - 1,
                    Math.floor(sortedTotals.length * 0.95)
                );
                this.fetchTelemetry.p95 = sortedTotals[p95Idx] ?? 0;
                this.fetchTelemetry.isSloViolated =
                    this.fetchTelemetry.steadyTotals.length > 0 &&
                    this.fetchTelemetry.p95 > this.fetchTelemetry.sloBudgetMs;
            }
        } else {
            // Request was aborted before worker responded — drop any cached row index on that worker
            if (typeof data.key === 'string') {
                worker.postMessage({ action: 'drop_tile', key: data.key });
                this.notifyWorkersDropTile(data.key);
            }
            this.recycleColumnMap(data.columns);
        }
        this.checkPendingTasks(worker);
    }

    private visibleTilesBuf: TileData[] = [];

    public getVisibleTiles(
        worldFrustum: BoundingBox,
        z: number,
        flipY = false,
        isSpatialX = true,
        isSpatialY = true
    ): TileData[] {
        if (this.destroyed) return [];
        this.currentlyVisibleIds.clear();

        const effectiveZ =
            !isSpatialX && !isSpatialY
                ? Math.min(z, 2, this.archiveMaxZoom)
                : Math.min(z, this.archiveMaxZoom);

        const candidateTiles: {
            cz: number;
            x: number;
            y: number;
            key: string;
            score: number;
        }[] = [];

        const centerX = (worldFrustum.minX + worldFrustum.maxX) / 2.0;
        const centerY = (worldFrustum.minY + worldFrustum.maxY) / 2.0;

        const traverse = (cz: number, x: number, y: number) => {
            if (cz > effectiveZ) return;
            const key = `${cz}/${x}/${y}`;

            if (this.knownEmptyTiles.has(key)) return;

            const numTiles = 1 << cz;
            const width = (this.rootBounds.maxX - this.rootBounds.minX) / numTiles;
            const height = (this.rootBounds.maxY - this.rootBounds.minY) / numTiles;

            const minX = this.rootBounds.minX + x * width;
            const maxX = this.rootBounds.minX + (x + 1) * width;
            const minY = flipY
                ? this.rootBounds.minY + y * height
                : this.rootBounds.maxY - (y + 1) * height;
            const maxY = flipY
                ? this.rootBounds.minY + (y + 1) * height
                : this.rootBounds.maxY - y * height;

            const cullX = isSpatialX && (maxX < worldFrustum.minX || minX > worldFrustum.maxX);
            const cullY = isSpatialY && (maxY < worldFrustum.minY || minY > worldFrustum.maxY);
            if (cullX || cullY) {
                return;
            }

            const tileCenterX = (minX + maxX) / 2.0;
            const tileCenterY = (minY + maxY) / 2.0;

            const dX = (tileCenterX - centerX) / (this.rootBounds.maxX - this.rootBounds.minX);
            const dY = (tileCenterY - centerY) / (this.rootBounds.maxY - this.rootBounds.minY);
            const distSq = dX * dX + dY * dY;

            const score = distSq + cz * 0.25;
            candidateTiles.push({ cz, x, y, key, score });

            if (cz < effectiveZ) {
                traverse(cz + 1, x * 2, y * 2);
                traverse(cz + 1, x * 2 + 1, y * 2);
                traverse(cz + 1, x * 2, y * 2 + 1);
                traverse(cz + 1, x * 2 + 1, y * 2 + 1);
            }
        };

        traverse(0, 0, 0);
        candidateTiles.sort((a, b) => a.score - b.score);

        const budget = Math.max(1, this.maxCacheSize - 10);
        const selectedTiles = candidateTiles.slice(0, budget);
        this.currentMaxZ = effectiveZ;

        const now = performance.now();
        for (let i = 0; i < selectedTiles.length; i++) {
            const { cz, x, y, key } = selectedTiles[i];
            if (this.permanentlyFailedTiles.has(key)) continue;

            this.currentlyVisibleIds.add(key);
            this.lastSeenTimestamp.set(key, now);

            if (!this.activeTiles.has(key) && !this.loadingTiles.has(key)) {
                const backoff = this.failedTileBackoff.get(key);
                if (backoff && now < backoff.nextRetryAt) {
                    continue;
                }
                const abortController = new AbortController();
                this.loadingTiles.add(key);
                this.abortControllers.set(key, abortController);
                const queuePriority = budget - i;
                this.loadTile(cz, x, y, key, abortController, queuePriority);
            }
        }

        for (const key of Array.from(this.loadingTiles)) {
            if (!this.currentlyVisibleIds.has(key)) {
                this.abortControllers.get(key)?.abort();
                this.abortControllers.delete(key);
                this.loadingTiles.delete(key);
            }
        }

        this.enforceCacheLimits();

        this.visibleTilesBuf.length = 0;
        for (const key of this.currentlyVisibleIds) {
            const tile = this.activeTiles.get(key);
            if (tile) this.visibleTilesBuf.push(tile);
        }
        return this.visibleTilesBuf;
    }

    /**
     * Releases orphaned off-screen unuploaded CPU tile payloads and evicts oldest off-screen
     * `Z >= 3` tiles whenever `maxCacheSize` or `maxCacheBytes` is exceeded, while strictly
     * preserving on-screen (`currentlyVisibleIds`) and `Z = 0..2` foundation tiles.
     */
    public enforceCacheLimits(): number {
        for (const [key, tile] of Array.from(this.activeTiles.entries())) {
            if (!this.currentlyVisibleIds.has(key) && !tile.uploadedToGpu) {
                this.notifyWorkersDropTile(key);
                this.recycleColumnMap(tile.columns);
                tile.columns = {};
                this.activeTiles.delete(key);
                this.lastSeenTimestamp.delete(key);
            }
        }

        let evicted = 0;
        let totalTiles = this.activeTiles.size + this.loadingTiles.size;
        const hasByteCap = Number.isFinite(this.maxCacheBytes) && Boolean(this.getTileGpuBytes);
        while (
            totalTiles > this.maxCacheSize ||
            (hasByteCap && this.getTileGpuBytes!() > this.maxCacheBytes)
        ) {
            let oldestKey: string | null = null;
            let oldestTime = Infinity;

            for (const key of this.activeTiles.keys()) {
                if (
                    !this.currentlyVisibleIds.has(key) &&
                    !key.startsWith('0/') &&
                    !key.startsWith('1/') &&
                    !key.startsWith('2/')
                ) {
                    const time = this.lastSeenTimestamp.get(key) || 0;
                    if (time < oldestTime) {
                        oldestTime = time;
                        oldestKey = key;
                    }
                }
            }

            if (oldestKey) {
                const evictedTile = this.activeTiles.get(oldestKey);
                if (evictedTile) {
                    this.recycleColumnMap(evictedTile.columns);
                    evictedTile.columns = {};
                }
                this.notifyWorkersDropTile(oldestKey);
                this.activeTiles.delete(oldestKey);
                this.lastSeenTimestamp.delete(oldestKey);
                if (this.onTileUnloaded) this.onTileUnloaded(oldestKey);
                totalTiles--;
                evicted++;
            } else {
                break;
            }
        }
        return evicted;
    }

    private parseArrowInWorker(
        key: string,
        dataArray: (Uint8Array | ArrayBuffer | null)[],
        t0: number,
        tNetEnd: number,
        wasDirectoryWarm: boolean,
        signal: AbortSignal,
        laneIndices?: ReadonlyArray<number>
    ): Promise<TileData> {
        return new Promise((resolve, reject) => {
            const reqId = `req_${++this.nextReqId}`;
            let timeoutId: ReturnType<typeof setTimeout>;

            const cleanup = () => {
                clearTimeout(timeoutId);
                this.resolvers.delete(reqId);
            };

            const onAbort = () => {
                cleanup();
                reject(new DOMException('Aborted', 'AbortError'));
            };

            if (signal.aborted) {
                onAbort();
                return;
            }
            signal.addEventListener('abort', onAbort);

            timeoutId = setTimeout(() => {
                signal.removeEventListener('abort', onAbort);
                cleanup();
                reject(new Error(`Worker decode timeout for tile ${key}`));
            }, 15000);

            const wrappedResolve = (val: any) => {
                clearTimeout(timeoutId);
                resolve(val);
            };
            const wrappedReject = (err: any) => {
                clearTimeout(timeoutId);
                reject(err);
            };

            this.resolvers.set(reqId, {
                resolve: wrappedResolve,
                reject: wrappedReject,
                t0,
                tNetEnd,
                tWorkerStart: tNetEnd,
                wasDirectoryWarm,
                signal,
                onAbort,
            });

            const { copies, transfers: transferables } = prepareSliceTransfers(dataArray, false);

            const pooledColumns: Record<string, ArrayBuffer> = {};
            for (const col of this.requestedColumns) {
                const p = this.colPool.get(col)?.pop();
                if (p) {
                    pooledColumns[col] = p;
                    transferables.push(p);
                }
            }

            const payload = {
                action: 'decode',
                reqId,
                key,
                buffers: copies,
                laneIndices,
                requestedColumns: this.requestedColumns,
                pooledColumns,
                colOrigins: this.colOrigins,
                retainRowIds:
                    this.retainRowIds ||
                    this.hasActiveRowIdFilter ||
                    this.hasActiveEgoRowIdFilter,
            };
            this.dispatchToWorker(payload, transferables, signal);
        });
    }

    private async loadTile(
        z: number,
        x: number,
        y: number,
        key: string,
        abortController: AbortController,
        priority: number
    ) {
        try {
            const hasByteCap =
                Number.isFinite(this.maxCacheBytes) && Boolean(this.getTileGpuBytes);
            if (
                !this.currentlyVisibleIds.has(key) &&
                (this.activeTiles.size + this.loadingTiles.size >= this.maxCacheSize ||
                    (hasByteCap && this.getTileGpuBytes!() >= this.maxCacheBytes))
            ) {
                return;
            }
            const wasDirectoryWarm = this.directoryWarm;
            const t0 = performance.now();
            const laneIndices = this.v02Lanes ? this.loadLanes() : undefined;
            const payloads = await this.requestPieces(
                z,
                zxyToTileId(z, x, y),
                key,
                laneIndices ?? [0],
                priority,
                abortController.signal,
                true,
                true
            );
            if (this.destroyed || abortController.signal.aborted) return;
            const tNetEnd = performance.now();
            if (payloads[0]) {
                const tileData = await this.parseArrowInWorker(
                    key,
                    payloads,
                    t0,
                    tNetEnd,
                    wasDirectoryWarm,
                    abortController.signal,
                    laneIndices
                );
                if (this.destroyed || abortController.signal.aborted) {
                    this.recycleColumnMap(tileData.columns);
                    return;
                }
                this.failedTileBackoff.delete(key);
                this.activeTiles.set(key, tileData);
                this.cacheChanged = true;
                if (this.onTileLoaded) this.onTileLoaded(tileData);
            } else {
                this.failedTileBackoff.delete(key);
                this.knownEmptyTiles.add(key);
            }
        } catch (e: any) {
            if (this.destroyed || e?.name === 'AbortError' || abortController.signal.aborted) {
                return;
            }
            const prev = this.failedTileBackoff.get(key);
            const attempts = (prev?.attempts ?? 0) + 1;
            if (attempts >= MAX_TILE_FAILURE_ATTEMPTS) {
                this.failedTileBackoff.delete(key);
                this.permanentlyFailedTiles.add(key);
                console.warn(
                    `[ArrowTiles] Tile ${key} failed ${attempts} times; added to negative cache:`,
                    e
                );
            } else {
                const delayMs = Math.min(16_000, BASE_RETRY_DELAY_MS * Math.pow(2, attempts - 1));
                this.failedTileBackoff.set(key, {
                    attempts,
                    nextRetryAt: performance.now() + delayMs,
                });
                console.warn(
                    `[ArrowTiles] Transient failure loading tile ${key} (attempt ${attempts}/${MAX_TILE_FAILURE_ATTEMPTS}, retry in ${delayMs}ms):`,
                    e
                );
                const timer = setTimeout(() => {
                    this.retryTimers.delete(timer);
                    if (!this.destroyed) {
                        this.cacheChanged = true;
                    }
                }, delayMs);
                this.retryTimers.add(timer);
            }
        } finally {
            if (this.abortControllers.get(key) === abortController) {
                this.loadingTiles.delete(key);
                this.abortControllers.delete(key);
            }
        }
    }
}
