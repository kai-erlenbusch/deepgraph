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
import { isConstantColorScale } from './core/areaDensityPlan.ts';
import type {
    BoundingBox,
    CategoryCountsSummary,
    CustomRangeSource,
    TileSource,
} from './lib/types.ts';
import type {
    AreaSubRegion,
    AreaTileCoord,
    ArchiveInspectOptions,
    ExtractedAreaColumnBuffer,
    InspectedArchiveMetadata,
    Mode0SplitAreaGridMatch,
    Mode2AreaGridMatch,
    V02LaneKind,
    WorkerSpatialQuerySpec,
} from './workerCodec.ts';

export interface Mode2AreaSyncSpec {
    areaKind?: 'mode2';
    colorField: string;
    colOrigin: number;
    targetAreaZ: number;
    normBounds: { minU: number; maxU: number; minV: number; maxV: number };
    renderedPointKeys: ReadonlyArray<string>;
}

export interface Mode0AreaSyncSpec {
    areaKind: 'mode0_split';
    sizeField: string;
    reqPow10: number;
    sampleGain?: false | 'tile' | 'local';
    linearPalette?: boolean;
    isCategoricalColor?: boolean;
    colorField: string;
    colorMin: number;
    colorMax: number;
    invertColorScale: boolean;
    colorScale: string | ReadonlyArray<number>;
    brightCompression: boolean;
    cap: number;
    g: number;
    ex: number;
    baseSigma: number;
    deepSigmaAdd: number;
    brightGrow?: number;
    maxSigma?: number;
    targetAreaZ: number;
    normBounds: { minU: number; maxU: number; minV: number; maxV: number };
    renderedPointKeys: ReadonlyArray<string>;
}

export interface ResolvedMode2AreaData {
    areaKind?: 'mode2' | 'mode0_split';
    column: string;
    colorColumn?: string;
    hasGain?: boolean;
    fullyCovered?: boolean;
    hasFailedUncovered?: boolean;
    cells: number;
    cellsStride?: 2 | 4;
    regions: AreaSubRegion[];
    cellsBuffer: Float32Array;
    subtractedTileKeys: ReadonlySet<string>;
}

const MAX_COL_POOL_PER_COLUMN = 8;
const MAX_COL_POOL_TOTAL_BYTES = 16 * 1024 * 1024; // 16 MiB total cap across recycled column ArrayBuffers
const MAX_RAW_PICK_CACHE_ENTRIES = 256;
const MAX_RAW_PICK_CACHE_BYTES = 24 * 1024 * 1024; // 24 MiB hard cap for compressed pick piece LRU
const MAX_TILE_FAILURE_ATTEMPTS = 4;
const BASE_RETRY_DELAY_MS = 500;
const DEAD_TILE_RECOVERY_COOLDOWN_MS = 15_000;
const AREA_PROGRESSIVE_WAKEUP_MS = 105;
const AREA_PROGRESSIVE_BATCH_SIZE = 16;
const AREA_POINT_COALESCE_MS = 260;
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

const abortErr = (msg = 'Aborted'): DOMException => new DOMException(msg, 'AbortError');

/**
 * `pmtiles` 4.5.0's `SharedPromiseCache` inserts Promises into `cache` & `pendingFetches` before
 * the HTTP Range fetch completes and omits `.catch` cleanup on rejection, which would permanently
 * poison leaf-directory or header lookups after a transient HTTP 500. Evict failed entries immediately.
 */
function evictFailedSharedCacheEntry(cache: SharedPromiseCache, key: string): void {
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

function toArrayBuffer(d: ArrayBuffer | Uint8Array): ArrayBuffer {
    if (d instanceof ArrayBuffer) return d.slice(0);
    const view =
        d instanceof Uint8Array
            ? d
            : new Uint8Array((d as any).buffer, (d as any).byteOffset, (d as any).byteLength);
    return view.slice().buffer as ArrayBuffer;
}

function prepareSliceTransfers(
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

function parseKeyTileId(key: string): { z: number; tileId: number } {
    const [zS, xS, yS] = key.split('/');
    const z = parseInt(zS, 10);
    return { z, tileId: zxyToTileId(z, parseInt(xS, 10), parseInt(yS, 10)) };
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
    appendedColumns?: Record<string, ArrayBuffer>;
    numRows: number;
    needsUpdate?: boolean;
    needsColumnAppend?: boolean;
    uploadedToGpu?: boolean;
    rowMaskSlices?: ArrayBuffer[];
    rowMaskCatBitsets?: Record<string, Uint32Array>;
    egoRowMaskSlices?: ArrayBuffer[];
    _areaXyBuffer?: ArrayBuffer;
    _areaColBuffers?: Record<string, ExtractedAreaColumnBuffer>;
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
    public onError: ((err: Error) => void) | null = null;
    private emittedZeroTilesError = false;
    loadingTiles = new Set<string>();
    private currentlyVisibleIds = new Set<string>();
    private lastSeenTimestamp = new Map<string, number>();
    knownEmptyTiles = new Set<string>();
    private backoff = new Map<string, { attempts: number; nextRetryAt: number }>();
    private colBackoff = new Map<
        string,
        { attempts: number; nextRetryAt: number; lastError: Error }
    >();
    private deadTiles = new Set<string>();
    private deadTileTimestamps = new Map<string, number>();
    retryTimers = new Set<ReturnType<typeof setTimeout>>();
    maxCacheSize: number;
    private maxCacheBytes: number;
    private getTileGpuBytes?: () => number;
    queue = new PQueue({ concurrency: 6 });
    allWorkers: Worker[] = [];
    private idleWorkers: Worker[] = [];
    private pendingTasks: { payload: any; transfer: any[]; abortSignal?: AbortSignal }[] = [];
    private loadCtrls = new Map<string, AbortController>();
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
            fromIdlePool?: boolean;
        }
    >();
    private retainRowIds = false;
    private hasActiveRowIdFilter = false;
    private hasActiveEgoFilter = false;
    private userFilterGeneration = 0;
    private egoFilterGeneration = 0;
    private filterOpQueue: Promise<void> = Promise.resolve();
    private retainedFilterBytes = 0;
    private indexedRowIdTileKeys = new Set<string>();
    private indexedCatTileKeys = new Set<string>();
    private tileIndexWorker = new Map<string, Worker>();
    private inflightTileIndex = new Map<string, { promise: Promise<void>; withCats: boolean }>();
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
    rangeCtrls = new Set<AbortController>();
    v02Lanes: ClientLaneDescriptor[] | null = null;
    private colToLane = new Map<string, number>();
    private groupsLanes = new Map<string, number>();
    private tileCols = new Map<string, Set<string>>();
    private appendCtrls = new Map<string, { ctrl: AbortController; sig: string }>();
    private placeLane = -1;
    private rowIdLane = -1;
    private allColLanes: number[] = [];
    catCols: string[] = [];
    count1AreaMatch: { cells: number; gridLane: number } | null = null;
    mode2AreaMatches: Record<string, Mode2AreaGridMatch> = {};
    mode0SplitAreaMatches: Record<string, Mode0SplitAreaGridMatch> = {};
    mode0PlainAreaMatches: Record<string, Mode0SplitAreaGridMatch> = {};
    retainedAreaCols = new Set<string>();
    private pendingAppendAreaCols = new WeakMap<
        object,
        Record<string, ExtractedAreaColumnBuffer>
    >();
    tileAreaXyBytes = new Map<string, number>();
    tileAreaColBytes = new Map<string, Map<string, number>>();
    workerDecodedAreaGridBytes = 0;
    areaAbsentByPair = new Map<string, Set<string>>();
    areaBackoffByPair = new Map<
        string,
        Map<string, { attempts: number; nextRetryAt: number }>
    >();
    areaStickyFailedPairs = new Set<string>();
    areaFetchInflight = new Map<string, Promise<void>>();
    areaFetchCtrls = new Set<AbortController>();
    areaPendingPieces = new Map<string, Map<string, ArrayBuffer[]>>();
    areaWakeupTimer: ReturnType<typeof setTimeout> | null = null;
    areaCoalesceTimer: ReturnType<typeof setTimeout> | null = null;
    areaNewlySettledCount = 0;
    areaLastBoundsSig = '';
    areaResolvedBoundsSig = '';
    areaResolveGeneration = 0;
    areaResolveInFlight = false;
    areaActivePairKey = '';
    areaLatestSpec: {
        areaKind: 'mode2' | 'mode0_split';
        cells: number;
        column: string;
        laneIndices: number[];
        pairKey: string;
        rpcExtras: Record<string, any>;
        candZ: number;
        quantizedNormBounds: { minU: number; maxU: number; minV: number; maxV: number };
        renderedSorted: string[];
        boundsSig: string;
        baseSig: string;
    } | null = null;
    areaQueuedJob: {
        areaKind: 'mode2' | 'mode0_split';
        cells: number;
        column: string;
        laneIndices: number[];
        pairKey: string;
        rpcExtras: Record<string, any>;
        candZ: number;
        quantizedNormBounds: { minU: number; maxU: number; minV: number; maxV: number };
        renderedSorted: string[];
        boundsSig: string;
        baseSig: string;
    } | null = null;
    areaLastResolvedSig = '';
    areaResolvedHasGain = false;
    areaResolvedData: ResolvedMode2AreaData | null = null;
    public onAreaDataUpdated: ((data: ResolvedMode2AreaData | null) => void) | null = null;
    public enableTopTileQuantiles = false;
    public onTopTileQuantiles:
        | ((quantiles: Record<string, [number, number] | null>) => void)
        | null = null;
    private nextReqId = 0;
    destroyed = false;
    directoryWarm = false;
    fastFetch: FastFetchSource | null = null;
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
    private visibleDepthComplete = false;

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
        let header: any;
        try {
            header = await this.corePmtiles.getHeader();
        } catch (err) {
            evictFailedSharedCacheEntry(this.sharedCache, this.coreSource.getKey());
            throw err;
        }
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
        this.visibleDepthComplete = false;
        this.v02Lanes = null;
        this.colToLane.clear();
        this.groupsLanes.clear();
        this.tileCols.clear();
        for (const a of this.appendCtrls.values()) a.ctrl.abort();
        this.appendCtrls.clear();
        this.colBackoff.clear();
        this.emittedZeroTilesError = false;
        this.placeLane = -1;
        this.rowIdLane = -1;
        this.allColLanes = [];
        this.count1AreaMatch = null;
        this.mode2AreaMatches = {};
        this.mode0SplitAreaMatches = {};
        this.mode0PlainAreaMatches = {};
        this.retainedAreaCols.clear();
        resetAllAreaState(this, false);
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

    sendRpc(
        payload: Record<string, any>,
        transfers: Transferable[] = [],
        target?: Worker,
        signal?: AbortSignal,
        onCacheMiss?: () => void
    ): Promise<any> {
        if (this.destroyed) return Promise.reject(new Error('PMTilesClient destroyed'));
        if (signal?.aborted) {
            return Promise.reject(abortErr('Hover decode aborted'));
        }
        return new Promise((resolve, reject) => {
            const id = `r_${++this.nextReqId}`;
            payload.id = id;
            const onAbort = () => {
                if (this.rowDecodeResolvers.delete(id)) {
                    reject(abortErr('Hover decode aborted'));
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
                fromIdlePool: !target,
            });
            if (target) target.postMessage(payload, transfers);
            else this.dispatchToWorker(payload, transfers, signal);
        });
    }

    private async sendWarmRpc(
        payload: Record<string, any>,
        worker: Worker,
        signal?: AbortSignal
    ): Promise<{ hit: any; missed: boolean }> {
        let missed = false;
        const hit = await new Promise<any>((resolve, reject) => {
            this.sendRpc(payload, [], worker, signal, () => {
                missed = true;
                resolve(null);
            }).then(resolve, reject);
        });
        return { hit, missed };
    }

    private abortPendingWork(): void {
        for (const timer of this.retryTimers) clearTimeout(timer);
        this.retryTimers.clear();
        this.queue.clear();
        for (const ctrl of this.rangeCtrls) ctrl.abort();
        this.rangeCtrls.clear();
        for (const it of this.tier0Queue.splice(0)) it.reject(abortErr());
        for (const it of this.tier1Queue.splice(0)) it.reject(abortErr());
        for (const a of this.appendCtrls.values()) a.ctrl.abort();
        this.appendCtrls.clear();
        for (const abort of this.loadCtrls.values()) abort.abort();
        this.loadCtrls.clear();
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
        count1AreaMatch?: { cells: number; gridLane: number } | null;
        mode2AreaMatches?: Record<string, Mode2AreaGridMatch>;
        mode0SplitAreaMatches?: Record<string, Mode0SplitAreaGridMatch>;
        mode0PlainAreaMatches?: Record<string, Mode0SplitAreaGridMatch>;
        archiveMaxZoom: number;
        rootBounds: BoundingBox;
    }): void {
        this.configureArchive(null, params.archiveMaxZoom, params.rootBounds, false);
        this.v02Lanes = params.lanes;
        this.colToLane = new Map(Object.entries(params.columnToLane));
        this.groupsLanes = new Map(Object.entries(params.groupsColumnToLane));
        this.mode2AreaMatches = params.mode2AreaMatches ? { ...params.mode2AreaMatches } : {};
        this.mode0SplitAreaMatches = params.mode0SplitAreaMatches
            ? { ...params.mode0SplitAreaMatches }
            : {};
        this.mode0PlainAreaMatches = params.mode0PlainAreaMatches
            ? { ...params.mode0PlainAreaMatches }
            : {};
        const fallbackGrid =
            Object.values(this.mode2AreaMatches)[0] ??
            Object.values(this.mode0PlainAreaMatches)[0] ??
            Object.values(this.mode0SplitAreaMatches)[0] ??
            null;
        this.count1AreaMatch =
            params.count1AreaMatch ??
            (fallbackGrid ? { cells: fallbackGrid.cells, gridLane: fallbackGrid.gridLane } : null);
        this.retainedAreaCols.clear();
        for (const col of Object.keys(this.mode2AreaMatches)) {
            this.retainedAreaCols.add(col);
        }
        for (const m of [
            ...Object.values(this.mode0SplitAreaMatches),
            ...Object.values(this.mode0PlainAreaMatches),
        ]) {
            if (m.splitColumn) this.retainedAreaCols.add(m.splitColumn);
            for (const cCol of Object.keys(m.colorSumLaneByColumn)) {
                this.retainedAreaCols.add(cCol);
            }
        }
        this.placeLane = params.placeLaneIndex;
        this.rowIdLane = params.rowIdLaneIndex;
        this.allColLanes = params.lanes
            .filter((l) => l.kind === 'columns')
            .map((l) => l.index)
            .sort((a, b) => a - b);
        const mode2AreaColumns = Array.from(this.retainedAreaCols);
        const hasAreaGrids = mode2AreaColumns.length > 0 || this.count1AreaMatch !== null;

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
            worker.postMessage(
                { action: 'init_lanes', lanes: workerLanes, mode2AreaColumns, hasAreaGrids },
                transfers
            );
        }
    }

    public get isLanesArchive(): boolean {
        return this.v02Lanes !== null;
    }

    public get hasPendingColumnAppends(): boolean {
        if (this.appendCtrls.size > 0) return true;
        if (!this.v02Lanes) return false;
        for (const key of this.currentlyVisibleIds) {
            if (this.loadingTiles.has(key)) return true;
            if (!this.activeTiles.has(key)) continue;
            const resident = this.tileCols.get(key);
            for (const col of this.requestedColumns) {
                if (
                    col === 'xy_u16' ||
                    col === 'x_u16' ||
                    col === 'y_u16' ||
                    !this.colToLane.has(col) ||
                    resident?.has(col)
                ) {
                    continue;
                }
                const bo = this.colBackoff.get(`${key}\0${col}`);
                if (!bo || bo.attempts < MAX_TILE_FAILURE_ATTEMPTS) {
                    return true;
                }
            }
        }
        return false;
    }

    public get hasInflightColumnAppends(): boolean {
        return this.hasPendingColumnAppends;
    }

    private clearDeadTiles(): void {
        if (this.deadTiles.size > 0) {
            this.deadTiles.clear();
            this.deadTileTimestamps.clear();
            this.emittedZeroTilesError = false;
            this.cacheChanged = true;
        }
    }

    public resetFailedColumns(cols?: ReadonlyArray<string>): void {
        if (!cols) {
            this.colBackoff.clear();
            this.clearDeadTiles();
            clearExhaustedAreaBackoff(this, undefined, true);
            return;
        }
        if (cols.length > 0) {
            this.clearDeadTiles();
        }
        const target = new Set(cols);
        for (const bKey of Array.from(this.colBackoff.keys())) {
            const sep = bKey.indexOf('\0');
            if (sep >= 0 && target.has(bKey.slice(sep + 1))) {
                this.colBackoff.delete(bKey);
            }
        }
        resetAreaBackoffForCols(this, (col) => target.has(col), true);
    }

    public getLastColumnLoadError(cols: ReadonlyArray<string>): Error {
        for (const col of cols) {
            for (const [bKey, bo] of this.colBackoff.entries()) {
                if (bKey.endsWith(`\0${col}`) && bo.lastError) {
                    return new Error(
                        `Failed to load column '${col}' across visible tiles: ${bo.lastError.message}`
                    );
                }
            }
        }
        const label =
            cols.filter((c) => c !== 'xy_u16' && c !== 'x_u16' && c !== 'y_u16').join(', ') ||
            'requested columns';
        return new Error(`Failed to load column '${label}' across visible tiles.`);
    }

    public dropEvictedTileColumn(tileKey: string, colName: string): void {
        this.tileCols.get(tileKey)?.delete(colName);
        const cMap = this.tileAreaColBytes.get(tileKey);
        if (cMap?.delete(colName)) {
            if (cMap.size === 0) this.tileAreaColBytes.delete(tileKey);
            this.allWorkers[0]?.postMessage({
                action: 'drop_tile_column',
                key: tileKey,
                colName,
            });
        }
        const tile = this.activeTiles.get(tileKey);
        const pendingBuf = tile?.appendedColumns?.[colName];
        if (tile && pendingBuf) {
            this.recycleColumnBuffers({ [colName]: pendingBuf });
            delete tile.appendedColumns![colName];
            if (Object.keys(tile.appendedColumns!).length === 0) {
                delete tile.appendedColumns;
                tile.needsColumnAppend = false;
            }
        }
    }

    public get isAreaRpcInFlight(): boolean {
        return this.areaResolveInFlight || this.areaQueuedJob !== null;
    }

    public get isAreaBoundsPending(): boolean {
        return (
            this.loadingTiles.size === 0 &&
            this.areaFetchInflight.size === 0 &&
            !this.hasPendingColumnAppends &&
            this.isAreaRpcInFlight &&
            this.areaLastBoundsSig !== '' &&
            this.areaResolvedBoundsSig !== this.areaLastBoundsSig
        );
    }

    public get hasPendingAreaWork(): boolean {
        if (
            this.areaResolveInFlight ||
            this.areaQueuedJob !== null ||
            this.areaWakeupTimer !== null ||
            this.areaCoalesceTimer !== null ||
            this.areaFetchInflight.size > 0
        ) {
            return true;
        }
        if (this.areaActivePairKey) {
            const counts = getAreaBackoffCounts(this, this.areaActivePairKey);
            if (counts.retryReadyCount > 0 || counts.waitingCount > 0) return true;
        }
        return false;
    }

    public get hasAnyAreaGrids(): boolean {
        if (!this.v02Lanes) return false;
        return Boolean(
            this.count1AreaMatch ||
                Object.keys(this.mode2AreaMatches).length > 0 ||
                Object.keys(this.mode0PlainAreaMatches).length > 0 ||
                Object.keys(this.mode0SplitAreaMatches).length > 0
        );
    }

    public get isViewportDepthComplete(): boolean {
        return this.visibleDepthComplete;
    }

    public get isAreaResolvedBoundsStale(): boolean {
        return (
            this.areaLastBoundsSig !== '' &&
            this.areaResolvedBoundsSig !== this.areaLastBoundsSig
        );
    }

    public get activeAreaPairKey(): string {
        return this.areaActivePairKey;
    }

    public get hasExhaustedAreaFailureForActivePair(): boolean {
        if (!this.areaActivePairKey) return false;
        return (
            this.areaStickyFailedPairs.has(this.areaActivePairKey) ||
            getExhaustedAreaKeys(this, this.areaActivePairKey).length > 0
        );
    }

    public resolveExpectedAreaPairKey(params: {
        areaKind: 'mode0_split' | 'mode2' | null;
        sizeField: string;
        reqPow10: number;
        colorField: string;
        colorScale?: string | ReadonlyArray<number>;
        isCategoricalColor: boolean;
        sampleGain: false | 'tile' | 'local';
    }): string {
        if (!params.areaKind || !this.v02Lanes) return '';
        if (params.areaKind === 'mode2') {
            const m = this.getMode2AreaMatch(params.colorField);
            return m ? `${m.gridLane}:${m.sumLane}` : '';
        }
        const sm = this.getMode0SplitAreaMatch(
            params.sizeField,
            params.reqPow10,
            params.colorField
        );
        if (!sm) return '';
        const gainMode =
            sm.pow10 === 0 && (params.sampleGain === 'local' || params.sampleGain === 'tile')
                ? params.sampleGain
                : false;
        const constantColor =
            !params.isCategoricalColor && isConstantColorScale(params.colorScale);
        const cLane =
            !gainMode &&
            params.colorField &&
            !constantColor &&
            Object.prototype.hasOwnProperty.call(sm.colorSumLaneByColumn, params.colorField)
                ? sm.colorSumLaneByColumn[params.colorField]
                : -1;
        return `s0:${sm.gridLane}:${sm.fluxSumLane}:${cLane}`;
    }

    public hasExhaustedAreaFailureForExpectedPair(expectedPairKey: string): boolean {
        if (!expectedPairKey || expectedPairKey !== this.areaActivePairKey) return false;
        return (
            this.areaStickyFailedPairs.has(expectedPairKey) ||
            getExhaustedAreaKeys(this, expectedPairKey).length > 0
        );
    }

    public getMode2AreaMatch(colorField: string): Mode2AreaGridMatch | null {
        if (!colorField || !this.v02Lanes) return null;
        return Object.prototype.hasOwnProperty.call(this.mode2AreaMatches, colorField)
            ? this.mode2AreaMatches[colorField]
            : null;
    }

    public getMode0SplitAreaMatch(
        sizeField: string,
        reqPow10?: number,
        colorField = ''
    ): Mode0SplitAreaGridMatch | null {
        if (!this.v02Lanes) return null;
        if (!sizeField) {
            if (reqPow10 !== undefined && Math.abs(reqPow10) > 1e-6) return null;
            const own = colorField ? this.getMode2AreaMatch(colorField) : null;
            const anyGrid =
                own ??
                this.count1AreaMatch ??
                Object.values(this.mode2AreaMatches)[0] ??
                Object.values(this.mode0PlainAreaMatches)[0] ??
                Object.values(this.mode0SplitAreaMatches)[0] ??
                null;
            return anyGrid
                ? {
                      cells: anyGrid.cells,
                      gridLane: anyGrid.gridLane,
                      splitColumn: '',
                      splitStep: 0,
                      fluxSumLane: -1,
                      pow10: 0,
                      colorSumLaneByColumn: own ? { [colorField]: own.sumLane } : {},
                  }
                : null;
        }
        const wantPlain = reqPow10 !== undefined && Math.abs(reqPow10) <= 1e-6;
        const m = wantPlain
            ? (Object.prototype.hasOwnProperty.call(this.mode0PlainAreaMatches, sizeField)
                  ? this.mode0PlainAreaMatches[sizeField]
                  : Object.prototype.hasOwnProperty.call(this.mode0SplitAreaMatches, sizeField)
                    ? this.mode0SplitAreaMatches[sizeField]
                    : null)
            : Object.prototype.hasOwnProperty.call(this.mode0SplitAreaMatches, sizeField)
              ? this.mode0SplitAreaMatches[sizeField]
              : null;
        if (!m) return null;
        if (reqPow10 !== undefined && Math.abs(m.pow10 - reqPow10) > 1e-6) return null;
        return m;
    }

    public clearMode2AreaActiveResult(): void {
        this.areaResolveGeneration++;
        this.areaActivePairKey = '';
        this.areaLatestSpec = null;
        this.areaQueuedJob = null;
        this.areaLastResolvedSig = '';
        this.areaLastBoundsSig = '';
        this.areaResolvedBoundsSig = '';
        this.areaResolvedHasGain = false;
        abortAreaPieceFetches(this);
        this.areaPendingPieces.clear();
        if (this.areaResolvedData !== null) {
            this.areaResolvedData = null;
            this.onAreaDataUpdated?.(null);
        }
    }

    public syncMode2AreaGrids(spec: Mode2AreaSyncSpec | Mode0AreaSyncSpec | null): void {
        syncAreaGridsImpl(this, spec);
    }

    public async queryCategoryCounts(
        field: string,
        categories: ReadonlyArray<string>,
        totalCounts: number[] | null,
        totalNullCount: number | null
    ): Promise<CategoryCountsSummary> {
        const cats = [...categories];
        const mk = (ok: boolean, r?: any): CategoryCountsSummary => ({
            field,
            categories: cats,
            totalCounts,
            totalNullCount,
            hasGroupsLane: ok,
            loadedCounts: ok ? r.loadedCounts : null,
            loadedNullCount: ok ? r.loadedNullCount : null,
            loadedTiles: ok ? r.loadedTiles : null,
        });
        const gLane = this.v02Lanes ? this.groupsLanes.get(field) : undefined;
        if (this.destroyed || gLane === undefined || this.allWorkers.length === 0) {
            return mk(false);
        }

        const loadedTiles = Array.from(this.activeTiles.keys())
            .map((tileKey) => ({ tileKey, tileId: parseKeyTileId(tileKey).tileId }))
            .sort((a, b) => a.tileId - b.tileId);

        const warm = await this.sendWarmRpc(
            {
                action: 'query_group_counts',
                laneIndex: gLane,
                buffer: null,
                numCategories: cats.length,
                loadedTiles,
            },
            this.allWorkers[0]
        );
        if (!warm.missed && warm.hit) return mk(true, warm.hit);

        const rawBuf = await this.fetchSingleV02Piece(
            0,
            0,
            gLane,
            '__groups__',
            600,
            undefined,
            true,
            true
        );
        if (!rawBuf || this.destroyed) return mk(false);
        const copy = rawBuf.slice(0);
        const res = await this.sendRpc(
            {
                action: 'query_group_counts',
                laneIndex: gLane,
                buffer: copy,
                numCategories: cats.length,
                loadedTiles,
            },
            [copy],
            this.allWorkers[0]
        );
        return mk(true, res);
    }

    public async computeTopTileColumnQuantiles(
        columnName: string,
        signal?: AbortSignal
    ): Promise<Record<string, [number, number] | null>> {
        if (this.destroyed || this.allWorkers.length === 0) return {};
        const laneIdx = this.v02Lanes ? this.colToLane.get(columnName) : 0;
        if (laneIdx === undefined) return {};
        const rawBuf = await this.fetchSingleV02Piece(
            0,
            0,
            laneIdx,
            '0/0/0',
            1_000_000,
            signal,
            true,
            true
        );
        if (!rawBuf || this.destroyed) {
            return { [columnName]: null };
        }
        const copy = rawBuf.slice(0);
        try {
            const res = await this.sendRpc(
                {
                    action: 'compute_top_tile_quantiles',
                    buffers: [copy],
                    ...(this.v02Lanes ? { laneIndices: [laneIdx] } : {}),
                    colOrigins: this.colOrigins,
                },
                [copy],
                undefined,
                signal
            );
            return res?.quantiles && typeof res.quantiles === 'object' ? res.quantiles : {};
        } catch (err: any) {
            if (err?.name !== 'AbortError' && !signal?.aborted) {
                this.evictPickPiece('0/0/0', laneIdx);
            }
            throw err;
        }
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
        const buf = toArrayBuffer(rawItem);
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

    private evictPickPiece(tileKey: string, laneIndex: number): void {
        const pieceKey = `${tileKey}:${laneIndex}`;
        const evicted = this.pickCache.get(pieceKey);
        if (evicted) {
            this.pickCache.delete(pieceKey);
            this.pickCacheBytes = Math.max(0, this.pickCacheBytes - evicted.byteLength);
        }
    }

    public clearRawPickTileCache(notifyWorkers = true, clearRowIds = false): void {
        this.pickCache.clear();
        this.pickCacheBytes = 0;
        this.workerRowKey.clear();
        if (clearRowIds) {
            this.userFilterGeneration++;
            this.egoFilterGeneration++;
            this.clearRowIndexMaps();
            this.inflightTileIndex.clear();
            this.hasActiveRowIdFilter = false;
            this.hasActiveEgoFilter = false;
            this.retainedFilterBytes = 0;
        }
        for (const inflight of this.inflightPieces.values()) {
            inflight.controller.abort();
        }
        this.inflightPieces.clear();
        if (notifyWorkers) {
            this.postAllWorkers({ action: 'clear_row_cache', clearRowIds });
        }
    }

    private clearRowIndexMaps(): void {
        this.indexedRowIdTileKeys.clear();
        this.indexedCatTileKeys.clear();
        this.tileIndexWorker.clear();
        this.tileRowIndexBytes.clear();
    }

    private postAllWorkers(msg: Record<string, unknown>, skip?: Worker): void {
        for (const w of this.allWorkers) {
            if (w !== skip) w.postMessage(msg);
        }
    }

    private dropWorkerTileIndex(key: string): void {
        if (
            !this.indexedRowIdTileKeys.has(key) &&
            !this.indexedCatTileKeys.has(key) &&
            !this.tileIndexWorker.has(key) &&
            !this.tileRowIndexBytes.has(key)
        ) {
            return;
        }
        this.indexedRowIdTileKeys.delete(key);
        this.indexedCatTileKeys.delete(key);
        this.tileIndexWorker.delete(key);
        this.tileRowIndexBytes.delete(key);
        this.postAllWorkers({ action: 'drop_row_index', key });
    }

    public setRetainRowIds(enabled: boolean): void {
        if (this.destroyed || this.retainRowIds === enabled) return;
        this.retainRowIds = enabled;
        if (!enabled && !this.hasActiveRowIdFilter && !this.hasActiveEgoFilter) {
            this.clearRowIndexMaps();
        }
        this.postAllWorkers({ action: 'set_retain_row_ids', enabled });
    }

    public setCategoryColumns(categories: Record<string, string[]>): void {
        if (this.destroyed) return;
        const categoryDicts: Record<string, string[]> = {};
        for (const [colName, dict] of Object.entries(categories)) {
            if (Array.isArray(dict) && dict.length > 0 && dict.length <= 512) {
                categoryDicts[colName] = dict;
            }
        }
        const nextCatCols = Object.keys(categoryDicts);
        if (nextCatCols.some((c) => !this.catCols.includes(c))) {
            this.indexedCatTileKeys.clear();
        }
        this.catCols = nextCatCols;
        this.postAllWorkers({ action: 'set_category_columns', categoryDicts });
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

    private runTier(items: PendingPieceReq[], isTier0: boolean): Promise<void> {
        return execPieceTier(this, this.sharedCache, this.coreSource, items, isTier0);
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
        if (signal?.aborted) return Promise.reject(abortErr());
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
                if (signal?.aborted) throw abortErr();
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

    private colsToLanes(cols: Iterable<string>, set = new Set<number>()): number[] {
        for (const col of cols) {
            if (col === 'xy_u16' || col === 'x_u16' || col === 'y_u16') continue;
            const lIdx = this.colToLane.get(col);
            if (lIdx !== undefined) set.add(lIdx);
        }
        return Array.from(set).sort((a, b) => a - b);
    }

    private indexLanes(needCategories: boolean): number[] {
        const set = new Set<number>();
        if (this.placeLane >= 0) set.add(this.placeLane);
        if (this.rowIdLane >= 0) set.add(this.rowIdLane);
        if (needCategories) {
            this.colsToLanes(this.catCols, set);
        }
        return Array.from(set).sort((a, b) => a - b);
    }

    private loadLanes(
        cols: ReadonlyArray<string> = this.requestedColumns,
        withRowFilter = this.hasActiveRowIdFilter,
        withEgoFilter = this.hasActiveEgoFilter
    ): number[] {
        const set = new Set<number>();
        if (this.placeLane >= 0) set.add(this.placeLane);
        this.colsToLanes(cols, set);
        if (withRowFilter || withEgoFilter) {
            if (this.rowIdLane >= 0) set.add(this.rowIdLane);
            if (withRowFilter) this.colsToLanes(this.catCols, set);
        }
        return Array.from(set).sort((a, b) => a - b);
    }

    private isTileIndexed(key: string, needCategories: boolean): boolean {
        if (!this.indexedRowIdTileKeys.has(key)) return false;
        if (needCategories && this.catCols.length > 0 && !this.indexedCatTileKeys.has(key)) {
            return false;
        }
        return true;
    }

    private hasUnindexedActiveTiles(needCategories: boolean): boolean {
        for (const k of this.activeTiles.keys()) {
            if (!this.isTileIndexed(k, needCategories)) return true;
        }
        return false;
    }

    private async indexSingleTile(key: string, needCategories: boolean): Promise<void> {
        while (!this.destroyed && this.activeTiles.has(key)) {
            const wantCats = needCategories && this.catCols.length > 0;
            if (this.isTileIndexed(key, wantCats)) return;

            const existing = this.inflightTileIndex.get(key);
            if (existing) {
                await existing.promise;
                if (!wantCats || existing.withCats) {
                    if (this.isTileIndexed(key, wantCats)) return;
                }
                continue;
            }

            const forceReindex = wantCats && this.indexedRowIdTileKeys.has(key);
            const jobPromise = (async () => {
                const { z, tileId } = parseKeyTileId(key);
                const laneIndices = this.v02Lanes ? this.indexLanes(wantCats) : undefined;
                const rawSlices = await this.requestPieces(
                    z,
                    tileId,
                    key,
                    laneIndices ?? [0],
                    z <= 2 ? 400 : 200,
                    undefined,
                    true,
                    true
                );
                if (
                    !rawSlices ||
                    rawSlices.every((s) => !s) ||
                    this.destroyed ||
                    !this.activeTiles.has(key)
                ) {
                    return;
                }

                const { copies, transfers } = prepareSliceTransfers(rawSlices);
                const existingOwner = this.tileIndexWorker.get(key);
                const res = await this.sendRpc(
                    {
                        action: 'index_tile_rowids',
                        key,
                        buffers: copies,
                        laneIndices,
                        forceReindex,
                        needCategories: wantCats,
                    },
                    transfers,
                    existingOwner
                );
                if (this.destroyed) return;
                if (this.activeTiles.has(key)) {
                    this.indexedRowIdTileKeys.add(key);
                    if (!this.v02Lanes || wantCats || Boolean(res.rowIndexHasAllCats)) {
                        this.indexedCatTileKeys.add(key);
                    }
                    if (typeof res.rowIndexBytes === 'number' && res.rowIndexBytes > 0) {
                        this.tileRowIndexBytes.set(key, res.rowIndexBytes);
                    }
                    const tile = this.activeTiles.get(key);
                    if (tile) {
                        if (
                            this.hasActiveRowIdFilter &&
                            Array.isArray(res.slices) &&
                            res.slices.length > 0
                        ) {
                            tile.rowMaskSlices = res.slices;
                            if (res.catBitsets) tile.rowMaskCatBitsets = res.catBitsets;
                        }
                        if (
                            this.hasActiveEgoFilter &&
                            Array.isArray(res.egoSlices) &&
                            res.egoSlices.length > 0
                        ) {
                            tile.egoRowMaskSlices = res.egoSlices;
                        }
                    }
                } else {
                    this.dropWorkerTileIndex(key);
                }
            })();

            const entry = { promise: jobPromise, withCats: wantCats };
            this.inflightTileIndex.set(key, entry);
            try {
                await jobPromise;
            } finally {
                if (this.inflightTileIndex.get(key) === entry) {
                    this.inflightTileIndex.delete(key);
                }
            }
            return;
        }
    }

    private async ensureActiveTilesIndexed(needCategories: boolean): Promise<void> {
        if (this.destroyed) return;
        const wantCats = needCategories && this.catCols.length > 0;
        const targetKeys: string[] = [];
        for (const key of this.activeTiles.keys()) {
            if (!this.isTileIndexed(key, wantCats) || this.inflightTileIndex.has(key)) {
                targetKeys.push(key);
            }
        }
        if (targetKeys.length === 0) return;

        const concurrency = Math.max(1, Math.min(6, targetKeys.length));
        let cursor = 0;
        await Promise.all(
            Array.from({ length: concurrency }, async () => {
                while (cursor < targetKeys.length && !this.destroyed) {
                    const key = targetKeys[cursor++];
                    await this.indexSingleTile(key, wantCats);
                }
            })
        );
    }

    private enqueueFilterOp<T>(fn: () => Promise<T>): Promise<T> {
        const run = this.filterOpQueue.then(fn, fn);
        this.filterOpQueue = run.then(
            () => undefined,
            () => undefined
        );
        return run;
    }

    private clearMasks(ego: boolean): void {
        for (const tile of this.activeTiles.values()) {
            if (ego) delete tile.egoRowMaskSlices;
            else {
                delete tile.rowMaskSlices;
                delete tile.rowMaskCatBitsets;
            }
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
        const myGen = ++this.userFilterGeneration;
        if (ids === null) {
            this.hasActiveRowIdFilter = false;
            this.clearMasks(false);
        }
        return this.enqueueFilterOp(() =>
            this.execRowIdFilter(false, ids, probeRowIds, myGen)
        );
    }

    private async clearWorkerFilter(
        action: 'set_rowid_filter' | 'set_ego_rowid_filter'
    ): Promise<boolean> {
        const responses = await Promise.all(
            this.allWorkers.map((w) => this.sendRpc({ action, hasFilter: false }, [], w))
        );
        return responses.some((r) => Boolean(r?.hasAnyActiveFilter));
    }

    private async execRowIdFilter(
        isEgo: boolean,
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
        const action = isEgo ? 'set_ego_rowid_filter' : 'set_rowid_filter';
        const isStale = () =>
            this.destroyed ||
            myGen !== (isEgo ? this.egoFilterGeneration : this.userFilterGeneration);
        const emptyRes = () => ({
            masks: result,
            catBitsets,
            probeMatches: null,
            hasEffectiveMask: false,
            inputRowCount: 0,
        });
        if (isStale()) return emptyRes();

        if (ids === null) {
            if (isEgo) this.hasActiveEgoFilter = false;
            else {
                this.hasActiveRowIdFilter = false;
                this.retainedFilterBytes = 0;
            }
            this.clearMasks(isEgo);
            const hasAny = await this.clearWorkerFilter(action);
            if (isStale()) return emptyRes();
            this.clearMasks(isEgo);
            if (
                !hasAny &&
                !this.retainRowIds &&
                !this.hasActiveRowIdFilter &&
                !this.hasActiveEgoFilter
            ) {
                this.clearRowIndexMaps();
            }
            return emptyRes();
        }

        const needCats = !isEgo && this.catCols.length > 0;
        const rawU32 = !isEgo && ids instanceof Uint32Array ? ids : null;
        const rawU64 = ids instanceof BigUint64Array ? ids : null;
        const rawItems = !rawU32 && !rawU64 ? Array.from(ids) : null;
        let inputRowCount = rawU32?.length ?? rawU64?.length ?? 0;
        this.setRetainRowIds(true);
        await this.ensureActiveTilesIndexed(needCats);
        if (isStale()) return emptyRes();
        if (isEgo) this.hasActiveEgoFilter = true;
        else {
            this.hasActiveRowIdFilter = true;
            this.retainedFilterBytes =
                (rawU32?.byteLength ?? rawU64?.byteLength ?? 0) * this.allWorkers.length;
        }

        let probeMatches: Uint8Array | null = null;
        const workerResponses = await Promise.all(
            this.allWorkers.map(async (worker, workerIdx) => {
                const u32Copy = rawU32 ? (rawU32.slice().buffer as ArrayBuffer) : null;
                const u64Copy = rawU64 ? (rawU64.slice().buffer as ArrayBuffer) : null;
                const probeCopy =
                    !isEgo && workerIdx === 0 && probeRowIds && probeRowIds.length > 0
                        ? (probeRowIds.slice().buffer as ArrayBuffer)
                        : null;
                const transfers: ArrayBuffer[] = [];
                if (u32Copy) transfers.push(u32Copy);
                if (u64Copy) transfers.push(u64Copy);
                if (probeCopy) transfers.push(probeCopy);
                const res = await this.sendRpc(
                    {
                        action,
                        hasFilter: true,
                        isSorted: false,
                        ...(u32Copy ? { u32Buffer: u32Copy } : {}),
                        ...(rawItems ? { rawItems } : {}),
                        u64Buffer: u64Copy,
                        ...(probeCopy ? { probeRowIdsBuffer: probeCopy } : {}),
                    },
                    transfers,
                    worker
                );
                if (!isEgo && workerIdx === 0) {
                    if (typeof res.parsedCount === 'number' && rawItems) {
                        inputRowCount = res.parsedCount;
                    }
                    if (typeof res.parsedBytes === 'number' && rawItems) {
                        this.retainedFilterBytes = res.parsedBytes * this.allWorkers.length;
                    }
                    if (res.probeMaskBuffer instanceof ArrayBuffer) {
                        probeMatches = new Uint8Array(res.probeMaskBuffer);
                    }
                }
                return (res?.masks ?? []) as {
                    key: string;
                    slices: ArrayBuffer[];
                    catBitsets?: Record<string, Uint32Array>;
                }[];
            })
        );
        if (isStale()) return emptyRes();

        for (const masks of workerResponses) {
            for (const m of masks) {
                result.set(m.key, m.slices);
                if (!isEgo && m.catBitsets) catBitsets.set(m.key, m.catBitsets);
                const tile = this.activeTiles.get(m.key);
                if (tile && !tile.uploadedToGpu) {
                    if (isEgo) tile.egoRowMaskSlices = m.slices;
                    else {
                        tile.rowMaskSlices = m.slices;
                        if (m.catBitsets) tile.rowMaskCatBitsets = m.catBitsets;
                        else delete tile.rowMaskCatBitsets;
                    }
                }
            }
        }
        if (this.hasUnindexedActiveTiles(needCats)) {
            await this.ensureActiveTilesIndexed(needCats);
            if (isStale()) return emptyRes();
            for (const [k, tile] of this.activeTiles.entries()) {
                const slices = isEgo ? tile.egoRowMaskSlices : tile.rowMaskSlices;
                if (!result.has(k) && slices) {
                    result.set(k, slices);
                    if (!isEgo && tile.rowMaskCatBitsets) catBitsets.set(k, tile.rowMaskCatBitsets);
                    if (tile.uploadedToGpu) {
                        if (isEgo) delete tile.egoRowMaskSlices;
                        else {
                            delete tile.rowMaskSlices;
                            delete tile.rowMaskCatBitsets;
                        }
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
        const myGen = ++this.egoFilterGeneration;
        if (egoIds === null) {
            this.hasActiveEgoFilter = false;
            this.clearMasks(true);
        }
        return this.enqueueFilterOp(() => this.execRowIdFilter(true, egoIds, null, myGen));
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
        const emptySel = (truncated = false) => ({
            rowIds: [] as number[],
            rowIdsBigInt: [] as bigint[],
            totalMatched: 0,
            truncated,
        });
        if (this.destroyed) return emptySel();
        const cap =
            maxCount !== undefined && Number.isFinite(maxCount) && maxCount >= 0
                ? Math.trunc(maxCount)
                : Infinity;
        if (cap === 0) return emptySel(true);

        this.setRetainRowIds(true);
        await this.ensureActiveTilesIndexed(false);
        if (this.destroyed) return emptySel();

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
        if (this.destroyed || this.allWorkers.length === 0) return emptySel();
        const xfers = results.map((r) => r.idsBuffer).filter((b) => b.byteLength > 0);
        return this.sendRpc(
            { action: 'merge_selection_chunks', results, cap },
            xfers,
            this.allWorkers[0]
        );
    }

    public setRootBounds(rootBounds: BoundingBox): void {
        this.rootBounds = rootBounds;
    }

    public setColOrigins(origins: Record<string, number>): void {
        this.colOrigins = { ...origins };
    }

    private recycleColumnBuffers(columns: Record<string, ArrayBuffer> | undefined): void {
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
            this.recycleColumnBuffers(tile.columns);
            tile.columns = {};
        }
        if (tile.appendedColumns) {
            this.recycleColumnBuffers(tile.appendedColumns);
            delete tile.appendedColumns;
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
        workerAreaRetainedBytes: number;
        totalRetainedCpuBytes: number;
    } {
        let uploadedTileCount = 0;
        let retainedTileColumnArrays = 0;
        let retainedTileCpuBytes = 0;
        for (const tile of this.activeTiles.values()) {
            if (tile.uploadedToGpu) uploadedTileCount++;
            for (const srcCols of [tile.columns, tile.appendedColumns]) {
                if (!srcCols) continue;
                for (const k of Object.keys(srcCols)) {
                    const b = srcCols[k];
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
        let workerAreaRetainedBytes = this.workerDecodedAreaGridBytes;
        for (const b of this.tileAreaXyBytes.values()) {
            workerAreaRetainedBytes += b;
        }
        for (const cMap of this.tileAreaColBytes.values()) {
            for (const b of cMap.values()) {
                workerAreaRetainedBytes += b;
            }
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
            workerAreaRetainedBytes,
            totalRetainedCpuBytes:
                retainedTileCpuBytes +
                pooledColumnBytes +
                this.pickCacheBytes +
                workerRowIndexBytes +
                workerAreaRetainedBytes +
                this.retainedFilterBytes,
        };
    }

    private recycleAbortedTask(payload: any) {
        if (payload?.pooledColumns) {
            this.recycleColumnBuffers(payload.pooledColumns);
        }
    }

    private dispatchToWorker(payload: any, transfer: any[], abortSignal?: AbortSignal) {
        if (this.destroyed || abortSignal?.aborted) {
            this.recycleAbortedTask(payload);
            return;
        }
        let worker: Worker | undefined;
        if (this.idleWorkers.length > 0) {
            // Keep Worker 0 available for `resolve_area_grids` RPCs when non-0 idle workers exist
            const nonZeroIdx =
                this.allWorkers.length > 1
                    ? this.idleWorkers.findIndex((w) => w !== this.allWorkers[0])
                    : -1;
            worker =
                nonZeroIdx >= 0
                    ? this.idleWorkers.splice(nonZeroIdx, 1)[0]
                    : this.idleWorkers.shift();
        }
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

    private pumpWorkerQueue(worker: Worker) {
        if (this.destroyed) return;
        while (this.pendingTasks.length > 0) {
            const task = this.pendingTasks.shift()!;
            if (task.abortSignal?.aborted) {
                this.recycleAbortedTask(task.payload);
                continue;
            }
            if (task.payload.reqId) {
                const req = this.resolvers.get(task.payload.reqId);
                if (req) req.tWorkerStart = performance.now();
            }
            worker.postMessage(task.payload, task.transfer);
            return;
        }
        if (worker === this.allWorkers[0] && this.allWorkers.length > 1) {
            this.idleWorkers.push(worker);
        } else {
            this.idleWorkers.unshift(worker);
        }
    }

    private dropTile(key: string): void {
        const tile = this.activeTiles.get(key);
        if (tile) {
            this.recycleColumnBuffers(tile.columns);
            this.recycleColumnBuffers(tile.appendedColumns);
            tile.columns = {};
            delete tile.appendedColumns;
        }
        this.appendCtrls.get(key)?.ctrl.abort();
        this.appendCtrls.delete(key);
        this.tileCols.delete(key);
        const keyPrefix = `${key}\0`;
        for (const bKey of Array.from(this.colBackoff.keys())) {
            if (bKey.startsWith(keyPrefix)) this.colBackoff.delete(bKey);
        }
        const hadArea =
            this.tileAreaXyBytes.delete(key) || this.tileAreaColBytes.delete(key);
        if (hadArea) {
            this.allWorkers[0]?.postMessage({ action: 'drop_tile', key });
        }
        this.dropWorkerTileIndex(key);
        this.activeTiles.delete(key);
        this.lastSeenTimestamp.delete(key);
    }

    private pruneInactiveColumnState(
        nextSet: Set<string>,
        resetExhausted: ReadonlySet<string> | boolean = false
    ): void {
        for (const pooledCol of Array.from(this.colPool.keys())) {
            if (!nextSet.has(pooledCol)) {
                this.colPool.delete(pooledCol);
            }
        }
        const resetAll = resetExhausted === true;
        const resetSet = typeof resetExhausted === 'object' ? resetExhausted : null;
        if (resetAll || (resetSet && resetSet.size > 0)) {
            this.clearDeadTiles();
        }
        for (const bKey of Array.from(this.colBackoff.keys())) {
            const sep = bKey.indexOf('\0');
            const col = sep >= 0 ? bKey.slice(sep + 1) : '';
            if (!nextSet.has(col)) {
                this.colBackoff.delete(bKey);
            } else if (
                (resetAll || resetSet?.has(col)) &&
                (this.colBackoff.get(bKey)?.attempts ?? 0) >= MAX_TILE_FAILURE_ATTEMPTS
            ) {
                this.colBackoff.delete(bKey);
            }
        }
        resetAreaBackoffForCols(
            this,
            (col) => !nextSet.has(col) || resetAll || Boolean(resetSet?.has(col)),
            false
        );
    }

    public setRequestedColumns(
        cols: string[],
        resetExhaustedFailures: ReadonlyArray<string> | boolean = false
    ) {
        const normalized = cols.includes('xy_u16') ? [...cols] : ['xy_u16', ...cols];
        const nextSet = new Set(normalized);
        const resetPolicy: ReadonlySet<string> | boolean = Array.isArray(resetExhaustedFailures)
            ? new Set(resetExhaustedFailures)
            : Boolean(resetExhaustedFailures);
        if (this.v02Lanes) {
            const changed =
                normalized.length !== this.requestedColumns.length ||
                normalized.some((c, i) => c !== this.requestedColumns[i]);
            this.pruneInactiveColumnState(nextSet, resetPolicy);
            this.requestedColumns = normalized;
            for (const [key, entry] of Array.from(this.appendCtrls.entries())) {
                if (!this.currentlyVisibleIds.has(key) || !this.activeTiles.has(key)) {
                    entry.ctrl.abort();
                    this.appendCtrls.delete(key);
                }
            }
            let rank = this.currentlyVisibleIds.size;
            for (const key of this.currentlyVisibleIds) {
                if (this.activeTiles.has(key)) {
                    this.ensureTileColumns(key, Math.max(1, rank--));
                }
            }
            if (
                changed &&
                this.activeTiles.size === 0 &&
                this.loadingTiles.size === 0 &&
                this.backoff.size === 0
            ) {
                this.cacheChanged = true;
            }
            return;
        }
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
        this.pruneInactiveColumnState(nextSet, true);

        // F-09: Notify GPU store to unload every active tile BEFORE recycling/clearing buffers!
        this.requestedColumns = normalized;
        this.emittedZeroTilesError = false;
        if (this.onTileUnloaded) {
            for (const key of this.activeTiles.keys()) {
                this.onTileUnloaded(key);
            }
        }

        for (const key of Array.from(this.activeTiles.keys())) {
            this.dropTile(key);
        }
        this.backoff.clear();
        this.colBackoff.clear();
        this.cacheChanged = true;
        this.loadingTiles.clear();
        this.abortPendingWork();
        this.clearRawPickTileCache(true, false);
    }

    private recordTileColumnFailure(
        key: string,
        cols: ReadonlyArray<string>,
        rawErr: unknown
    ): void {
        if (this.destroyed || cols.length === 0) return;
        const err = rawErr instanceof Error ? rawErr : new Error(String(rawErr));
        const now = performance.now();
        const exhaustedCols: string[] = [];
        const retryByDelay = new Map<
            number,
            {
                cols: string[];
                entries: Array<{
                    bKey: string;
                    entry: { attempts: number; nextRetryAt: number; lastError: Error };
                }>;
            }
        >();
        for (const col of cols) {
            const bKey = `${key}\0${col}`;
            const prev = this.colBackoff.get(bKey);
            const attempts = (prev?.attempts ?? 0) + 1;
            if (attempts >= MAX_TILE_FAILURE_ATTEMPTS) {
                exhaustedCols.push(col);
                this.colBackoff.set(bKey, {
                    attempts,
                    nextRetryAt: Infinity,
                    lastError: err,
                });
            } else {
                const delayMs = Math.min(
                    16_000,
                    BASE_RETRY_DELAY_MS * Math.pow(2, attempts - 1)
                );
                const entry = {
                    attempts,
                    nextRetryAt: now + delayMs,
                    lastError: err,
                };
                this.colBackoff.set(bKey, entry);
                let bucket = retryByDelay.get(delayMs);
                if (!bucket) {
                    bucket = { cols: [], entries: [] };
                    retryByDelay.set(delayMs, bucket);
                }
                bucket.cols.push(col);
                bucket.entries.push({ bKey, entry });
            }
        }
        if (exhaustedCols.length > 0) {
            console.warn(`[ArrowTiles] Column ${exhaustedCols.join(',')} on ${key} failed:`, err);
            this.cacheChanged = true;
        }
        for (const [delayMs, bucket] of retryByDelay.entries()) {
            console.warn(
                `[ArrowTiles] Retry column ${bucket.cols.join(',')} on ${key} in ${delayMs}ms:`,
                err
            );
            const timer = setTimeout(() => {
                this.retryTimers.delete(timer);
                if (!this.destroyed) {
                    let wokeAny = false;
                    for (const item of bucket.entries) {
                        if (
                            this.colBackoff.get(item.bKey) === item.entry &&
                            item.entry.attempts < MAX_TILE_FAILURE_ATTEMPTS &&
                            item.entry.nextRetryAt !== Infinity
                        ) {
                            item.entry.nextRetryAt = 0;
                            wokeAny = true;
                        }
                    }
                    if (wokeAny) {
                        this.cacheChanged = true;
                    }
                }
            }, delayMs);
            this.retryTimers.add(timer);
        }
    }

    private attachDecodedAppendColumns(
        key: string,
        newCols: Record<string, ArrayBuffer>
    ): void {
        const tile = this.activeTiles.get(key);
        if (!tile) {
            this.recycleColumnBuffers(newCols);
            return;
        }
        let resSet = this.tileCols.get(key);
        if (!resSet) {
            resSet = new Set<string>();
            this.tileCols.set(key, resSet);
        }
        for (const col of Object.keys(newCols)) {
            resSet.add(col);
            this.colBackoff.delete(`${key}\0${col}`);
        }
        const areaCols = this.pendingAppendAreaCols.get(newCols);
        if (areaCols) {
            this.pendingAppendAreaCols.delete(newCols);
            commitAreaTileColumns(this, key, tile.numRows, undefined, areaCols);
        }
        if (!tile.uploadedToGpu && tile.needsUpdate) {
            tile.columns = { ...tile.columns, ...newCols };
        } else {
            tile.appendedColumns = { ...(tile.appendedColumns ?? {}), ...newCols };
            tile.needsColumnAppend = true;
        }
        this.cacheChanged = true;
        if (this.onTileLoaded) this.onTileLoaded(tile);
    }

    private ensureTileColumns(key: string, priority: number): void {
        if (this.destroyed || !this.v02Lanes || !this.activeTiles.has(key)) return;
        const resident = this.tileCols.get(key);
        const now = performance.now();
        const missingReady: string[] = [];
        for (const c of this.requestedColumns) {
            if (
                c === 'xy_u16' ||
                c === 'x_u16' ||
                c === 'y_u16' ||
                !this.colToLane.has(c) ||
                resident?.has(c)
            ) {
                continue;
            }
            const bo = this.colBackoff.get(`${key}\0${c}`);
            if (bo && (bo.attempts >= MAX_TILE_FAILURE_ATTEMPTS || now < bo.nextRetryAt)) {
                continue;
            }
            missingReady.push(c);
        }
        if (missingReady.length === 0) {
            const old = this.appendCtrls.get(key);
            if (old) {
                old.ctrl.abort();
                this.appendCtrls.delete(key);
            }
            return;
        }
        const sig = missingReady.slice().sort().join(',');
        const cur = this.appendCtrls.get(key);
        if (cur && cur.sig === sig) return;
        if (cur) {
            cur.ctrl.abort();
            this.appendCtrls.delete(key);
        }

        const ctrl = new AbortController();
        this.appendCtrls.set(key, { ctrl, sig });
        const laneToCols = new Map<number, string[]>();
        for (const col of missingReady) {
            const lIdx = this.colToLane.get(col)!;
            let list = laneToCols.get(lIdx);
            if (!list) {
                list = [];
                laneToCols.set(lIdx, list);
            }
            list.push(col);
        }
        const laneToDecodeCols = new Map<number, string[]>();
        for (const [lIdx, trigCols] of laneToCols.entries()) {
            const allMissingInLane = [...trigCols];
            for (const c of this.requestedColumns) {
                if (
                    c !== 'xy_u16' &&
                    c !== 'x_u16' &&
                    c !== 'y_u16' &&
                    !resident?.has(c) &&
                    this.colToLane.get(c) === lIdx &&
                    !allMissingInLane.includes(c)
                ) {
                    allMissingInLane.push(c);
                }
            }
            laneToDecodeCols.set(lIdx, allMissingInLane);
        }
        const laneIndices = Array.from(laneToCols.keys()).sort((a, b) => a - b);
        const { z, tileId } = parseKeyTileId(key);
        const t0 = performance.now();
        const wasWarm = this.directoryWarm;

        void (async () => {
            try {
                const settled = await Promise.allSettled(
                    laneIndices.map((lIdx) =>
                        this.fetchSingleV02Piece(
                            z,
                            tileId,
                            lIdx,
                            key,
                            priority,
                            ctrl.signal,
                            true,
                            true
                        )
                    )
                );
                if (this.destroyed || ctrl.signal.aborted || !this.activeTiles.has(key)) return;

                const readyLanes: {
                    laneIdx: number;
                    buf: ArrayBuffer;
                    triggerCols: string[];
                    decodeCols: string[];
                }[] = [];
                for (let i = 0; i < laneIndices.length; i++) {
                    const lIdx = laneIndices[i];
                    const colsForLane = laneToCols.get(lIdx)!;
                    const outcome = settled[i];
                    if (outcome.status === 'rejected') {
                        if (outcome.reason?.name === 'AbortError' || ctrl.signal.aborted) {
                            return;
                        }
                        this.evictPickPiece(key, lIdx);
                        this.recordTileColumnFailure(key, colsForLane, outcome.reason);
                    } else if (!outcome.value) {
                        const laneName = this.v02Lanes?.[lIdx]?.name ?? String(lIdx);
                        this.recordTileColumnFailure(
                            key,
                            colsForLane,
                            new Error(
                                `ArrowTiles v0.2 tile ${key} is missing piece for column '${colsForLane.join(', ')}' (lane '${laneName}')`
                            )
                        );
                    } else {
                        readyLanes.push({
                            laneIdx: lIdx,
                            buf: outcome.value,
                            triggerCols: colsForLane,
                            decodeCols: laneToDecodeCols.get(lIdx) ?? colsForLane,
                        });
                    }
                }
                if (readyLanes.length === 0) return;

                const tNetEnd = performance.now();
                const batchLanes = readyLanes.map((r) => r.laneIdx);
                const batchBufs = readyLanes.map((r) => r.buf);
                const batchCols = readyLanes.flatMap((r) => r.decodeCols);
                try {
                    const newCols = (await this.parseInWorker(
                        key,
                        batchBufs,
                        t0,
                        tNetEnd,
                        wasWarm,
                        ctrl.signal,
                        batchLanes,
                        batchCols,
                        true
                    )) as unknown as Record<string, ArrayBuffer>;
                    if (this.destroyed || ctrl.signal.aborted || !this.activeTiles.has(key)) {
                        this.recycleColumnBuffers(newCols);
                        return;
                    }
                    this.attachDecodedAppendColumns(key, newCols);
                } catch (batchErr: any) {
                    if (
                        this.destroyed ||
                        ctrl.signal.aborted ||
                        batchErr?.name === 'AbortError'
                    ) {
                        return;
                    }
                    if (readyLanes.length === 1) {
                        const fl0 = readyLanes[0];
                        this.evictPickPiece(key, fl0.laneIdx);
                        this.recordTileColumnFailure(key, fl0.triggerCols, batchErr);
                        return;
                    }
                    for (const fl of readyLanes) {
                        if (
                            this.destroyed ||
                            ctrl.signal.aborted ||
                            !this.activeTiles.has(key)
                        ) {
                            return;
                        }
                        try {
                            const singleCols = (await this.parseInWorker(
                                key,
                                [fl.buf],
                                t0,
                                performance.now(),
                                wasWarm,
                                ctrl.signal,
                                [fl.laneIdx],
                                fl.decodeCols,
                                true
                            )) as unknown as Record<string, ArrayBuffer>;
                            if (
                                this.destroyed ||
                                ctrl.signal.aborted ||
                                !this.activeTiles.has(key)
                            ) {
                                this.recycleColumnBuffers(singleCols);
                                return;
                            }
                            this.attachDecodedAppendColumns(key, singleCols);
                        } catch (singleErr: any) {
                            if (
                                this.destroyed ||
                                ctrl.signal.aborted ||
                                singleErr?.name === 'AbortError'
                            ) {
                                return;
                            }
                            this.evictPickPiece(key, fl.laneIdx);
                            this.recordTileColumnFailure(key, fl.triggerCols, singleErr);
                        }
                    }
                }
            } finally {
                if (this.appendCtrls.get(key)?.ctrl === ctrl) {
                    this.appendCtrls.delete(key);
                    if (this.appendCtrls.size === 0 && !this.destroyed) {
                        this.cacheChanged = true;
                    }
                }
            }
        })();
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
            columns?: ReadonlyArray<string> | 'all';
            fallbackXY?: { xU16: number; yU16: number };
        }
    ): Promise<DecodedTileRow | null> {
        if (this.destroyed || rowIndex < 0) return null;
        if (signal?.aborted) throw abortErr('Hover decode aborted');

        const tileKey = `${z}/${x}/${y}`;
        let laneIndices: number[] | undefined;
        let fullWorkerCacheKey: string | undefined;
        if (this.v02Lanes) {
            const isScopedHover = options?.mode === 'hover' && options.columns !== 'all';
            if (isScopedHover) {
                const set = new Set<number>();
                if (this.rowIdLane >= 0) set.add(this.rowIdLane);
                if (
                    this.placeLane >= 0 &&
                    (!options?.fallbackXY ||
                        this.pickCache.has(`${tileKey}:${this.placeLane}`))
                ) {
                    set.add(this.placeLane);
                }
                laneIndices = this.colsToLanes(options?.columns ?? this.requestedColumns, set);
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
            const warm = await this.sendWarmRpc(
                {
                    action: 'decode_row',
                    key: matchedKey,
                    buffers: null,
                    rowIndex,
                    categories,
                    fallbackXY: options?.fallbackXY,
                },
                warmWorker,
                signal
            );
            if (!warm.missed) return warm.hit;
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
        const { copies, transfers } = prepareSliceTransfers(rawSlices);
        return this.sendRpc(
            {
                action: 'decode_row',
                key: workerCacheKey,
                buffers: copies,
                laneIndices,
                rowIndex,
                categories,
                fallbackXY: options?.fallbackXY,
            },
            transfers,
            undefined,
            signal
        ).catch((err) => {
            if (err?.name !== 'AbortError' && !signal?.aborted) {
                for (const lIdx of laneIndices ?? [0]) {
                    this.evictPickPiece(tileKey, lIdx);
                }
            }
            throw err;
        });
    }

    public destroy() {
        if (this.destroyed) return;
        this.destroyed = true;
        resetAllAreaState(this, false);
        this.fastFetch?.abortPrefetch();
        this.clearRawPickTileCache(false, true);
        this.abortPendingWork();
        for (const [, rpcReq] of this.rowDecodeResolvers) {
            rpcReq.reject(new Error('PMTilesClient destroyed'));
        }
        this.rowDecodeResolvers.clear();
        for (const worker of this.allWorkers) {
            worker.terminate();
        }
        this.allWorkers = [];
        this.idleWorkers = [];
        this.pendingTasks = [];
        this.activeTiles.clear();
        this.tileCols.clear();
        this.loadingTiles.clear();
        this.colPool.clear();
        this.backoff.clear();
        this.colBackoff.clear();
        this.deadTiles.clear();
        this.deadTileTimestamps.clear();
        this.tileIndexWorker.clear();
        this.visibleDepthComplete = false;
    }

    private handleWorkerMessage(e: MessageEvent, worker: Worker) {
        if (this.destroyed) return;
        const data = e.data;
        const act = data.action;
        if (
            act &&
            act !== 'decode' &&
            act !== 'decode_append' &&
            act !== 'decode_row'
        ) {
            if (act === 'index_tile_rowids' && !data.error && typeof data.key === 'string') {
                this.tileIndexWorker.set(data.key, worker);
                this.postAllWorkers({ action: 'drop_row_index', key: data.key }, worker);
            }
            const resolver = this.rowDecodeResolvers.get(data.id);
            const wasFromIdlePool = resolver
                ? Boolean(resolver.fromIdlePool)
                : act === 'index_tile_rowids' ||
                  act === 'decompress' ||
                  act === 'get_schema' ||
                  act === 'inspect_archive_metadata' ||
                  act === 'compute_top_tile_quantiles';
            if (resolver) {
                this.rowDecodeResolvers.delete(data.id);
                if (data.cacheMiss && resolver.onCacheMiss) resolver.onCacheMiss();
                else if (data.error) resolver.reject(new Error(data.error));
                else resolver.resolve(data);
            }
            if (wasFromIdlePool) {
                this.pumpWorkerQueue(worker);
            }
            return;
        }

        if (data.action === 'decode_append') {
            const req = this.resolvers.get(data.reqId);
            if (req) {
                this.resolvers.delete(data.reqId);
                if (req.signal && req.onAbort) {
                    req.signal.removeEventListener('abort', req.onAbort);
                }
                if (data.error || !data.columns) {
                    req.reject(new Error(data.error || 'Column append failed'));
                } else {
                    if (data.dictionaries && this.onDictionariesLoaded) {
                        this.onDictionariesLoaded(data.dictionaries);
                    }
                    if (data.topTileQuantiles && typeof data.topTileQuantiles === 'object') {
                        this.onTopTileQuantiles?.(data.topTileQuantiles);
                    }
                    if (data.areaColBuffers && typeof data.areaColBuffers === 'object') {
                        this.pendingAppendAreaCols.set(data.columns, data.areaColBuffers);
                    }
                    req.resolve(data.columns);
                }
            } else {
                this.recycleColumnBuffers(data.columns);
            }
            this.pumpWorkerQueue(worker);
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
            this.pumpWorkerQueue(worker);
            return;
        }

        const resolverKey = data.reqId || data.key;
        if (data.error) {
            console.error('Worker error:', data.error);
        }
        const req = this.resolvers.get(resolverKey);
        if (req) {
            this.resolvers.delete(resolverKey);
            if (req.signal && req.onAbort) {
                req.signal.removeEventListener('abort', req.onAbort);
            }
            if (data.error || !data.columns?.xy_u16) {
                req.reject(new Error(data.error || 'No xBuffer/yBuffer'));
            } else {
                const numRows = data.numRows;
                if (data.dictionaries && this.onDictionariesLoaded) {
                    this.onDictionariesLoaded(data.dictionaries);
                }
                if (data.topTileQuantiles && typeof data.topTileQuantiles === 'object') {
                    this.onTopTileQuantiles?.(data.topTileQuantiles);
                }
                if (typeof data.rowIndexBytes === 'number' && data.rowIndexBytes > 0) {
                    this.indexedRowIdTileKeys.add(data.key);
                    if (!this.v02Lanes || Boolean(data.rowIndexHasAllCats)) {
                        this.indexedCatTileKeys.add(data.key);
                    }
                    this.tileIndexWorker.set(data.key, worker);
                    this.tileRowIndexBytes.set(data.key, data.rowIndexBytes);
                    this.postAllWorkers({ action: 'drop_row_index', key: data.key }, worker);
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
                    ...(this.hasActiveEgoFilter &&
                    Array.isArray(data.egoRowMaskSlices) &&
                    data.egoRowMaskSlices.length > 0
                        ? { egoRowMaskSlices: data.egoRowMaskSlices }
                        : {}),
                    ...(data.areaXyBuffer instanceof ArrayBuffer
                        ? { _areaXyBuffer: data.areaXyBuffer }
                        : {}),
                    ...(data.areaColBuffers && typeof data.areaColBuffers === 'object'
                        ? { _areaColBuffers: data.areaColBuffers }
                        : {}),
                };
                req.resolve(tileData);

                const ft = this.fetchTelemetry;
                const netMs = Math.max(0, req.tNetEnd - req.t0);
                const workerMs =
                    typeof data.decodeMs === 'number' && Number.isFinite(data.decodeMs)
                        ? Math.max(0, data.decodeMs)
                        : Math.max(0, performance.now() - (req.tWorkerStart || req.tNetEnd));
                const totalMs = netMs + workerMs;
                if (data.wasWarm && req.wasDirectoryWarm) {
                    if (ft.steadyTotals.push(totalMs) > 50) ft.steadyTotals.shift();
                } else {
                    ft.coldBootMs = Math.max(ft.coldBootMs, totalMs);
                }
                ft.net.push(netMs);
                if (ft.worker.push(workerMs) > 50) {
                    ft.net.shift();
                    ft.worker.shift();
                }
                const sloSrc =
                    ft.steadyTotals.length > 0
                        ? ft.steadyTotals
                        : ft.net.map((n, i) => n + (ft.worker[i] ?? 0));
                const sorted = [...sloSrc].sort((a, b) => a - b);
                ft.p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] ?? 0;
                ft.isSloViolated = ft.steadyTotals.length > 0 && ft.p95 > ft.sloBudgetMs;
            }
        } else {
            // Request was aborted before worker responded — drop any cached row index on that worker
            if (typeof data.key === 'string') {
                worker.postMessage({
                    action: this.activeTiles.has(data.key) ? 'drop_row_index' : 'drop_tile',
                    key: data.key,
                });
                this.dropWorkerTileIndex(data.key);
            }
            this.recycleColumnBuffers(data.columns);
        }
        this.pumpWorkerQueue(worker);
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
            if (this.deadTiles.has(key)) {
                const deadAt = this.deadTileTimestamps.get(key) ?? now;
                if (now - deadAt < DEAD_TILE_RECOVERY_COOLDOWN_MS) {
                    continue;
                }
                this.deadTiles.delete(key);
                this.deadTileTimestamps.delete(key);
                this.emittedZeroTilesError = false;
            }

            this.currentlyVisibleIds.add(key);
            this.lastSeenTimestamp.set(key, now);
            const queuePriority = budget - i;

            if (this.v02Lanes && this.activeTiles.has(key)) {
                this.ensureTileColumns(key, queuePriority);
            } else if (!this.activeTiles.has(key) && !this.loadingTiles.has(key)) {
                const backoff = this.backoff.get(key);
                if (backoff && now < backoff.nextRetryAt) {
                    continue;
                }
                const abortController = new AbortController();
                this.loadingTiles.add(key);
                this.loadCtrls.set(key, abortController);
                this.loadTile(cz, x, y, key, abortController, queuePriority);
            }
        }

        for (const key of Array.from(this.loadingTiles)) {
            if (!this.currentlyVisibleIds.has(key)) {
                this.loadCtrls.get(key)?.abort();
                this.loadCtrls.delete(key);
                this.loadingTiles.delete(key);
            }
        }
        for (const [key, entry] of Array.from(this.appendCtrls.entries())) {
            if (!this.currentlyVisibleIds.has(key)) {
                entry.ctrl.abort();
                this.appendCtrls.delete(key);
            }
        }

        this.enforceCacheLimits();
        this.visibleDepthComplete =
            effectiveZ >= this.archiveMaxZoom &&
            candidateTiles.length <= budget &&
            this.deadTiles.size === 0;
        if (selectedTiles.length > 0 && this.currentlyVisibleIds.size === 0) {
            this.emitZeroVisibleTilesErrorIfAllDead(true);
        }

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
                this.dropTile(key);
            }
        }

        let evicted = 0;
        let totalTiles = this.activeTiles.size + this.loadingTiles.size;
        const hasByteCap = Number.isFinite(this.maxCacheBytes) && Boolean(this.getTileGpuBytes);
        const subtracted = this.areaResolvedData?.subtractedTileKeys;
        while (
            totalTiles > this.maxCacheSize ||
            (hasByteCap && this.getTileGpuBytes!() > this.maxCacheBytes)
        ) {
            let oldestKey: string | null = null;
            let oldestTime = Infinity;

            for (const key of this.activeTiles.keys()) {
                if (
                    !this.currentlyVisibleIds.has(key) &&
                    !subtracted?.has(key) &&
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
                this.dropTile(oldestKey);
                if (this.onTileUnloaded) this.onTileUnloaded(oldestKey);
                totalTiles--;
                evicted++;
            } else {
                break;
            }
        }
        return evicted;
    }

    private parseInWorker(
        key: string,
        dataArray: (Uint8Array | ArrayBuffer | null)[],
        t0: number,
        tNetEnd: number,
        wasDirectoryWarm: boolean,
        signal: AbortSignal,
        laneIndices?: ReadonlyArray<number>,
        explicitCols?: ReadonlyArray<string>,
        isAppend = false,
        retainRowIdsOverride?: boolean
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
                reject(abortErr());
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

            const { copies, transfers: transferables } = prepareSliceTransfers(dataArray);

            const colsToDecode = explicitCols ? [...explicitCols] : this.requestedColumns;
            const pooledColumns: Record<string, ArrayBuffer> = {};
            for (const col of colsToDecode) {
                const p = this.colPool.get(col)?.pop();
                if (p) {
                    pooledColumns[col] = p;
                    transferables.push(p);
                }
            }

            const shouldRetainRowIds =
                !isAppend &&
                (retainRowIdsOverride !== undefined
                    ? retainRowIdsOverride
                    : this.v02Lanes
                      ? this.hasActiveRowIdFilter || this.hasActiveEgoFilter
                      : this.retainRowIds ||
                        this.hasActiveRowIdFilter ||
                        this.hasActiveEgoFilter);

            const payload = {
                action: isAppend ? 'decode_append' : 'decode',
                reqId,
                key,
                buffers: copies,
                laneIndices,
                requestedColumns: colsToDecode,
                pooledColumns,
                colOrigins: this.colOrigins,
                retainRowIds: shouldRetainRowIds,
                ...(this.enableTopTileQuantiles && key === '0/0/0'
                    ? { computeTopTileQuantiles: true }
                    : {}),
            };
            this.dispatchToWorker(payload, transferables, signal);
        });
    }

    private commitLoadedTile(key: string, tileData: TileData, priority: number): void {
        this.backoff.delete(key);
        this.emittedZeroTilesError = false;
        const areaXy = tileData._areaXyBuffer;
        const areaCols = tileData._areaColBuffers;
        delete tileData._areaXyBuffer;
        delete tileData._areaColBuffers;
        if (areaXy || areaCols) {
            commitAreaTileColumns(this, key, tileData.numRows, areaXy, areaCols);
        }
        this.activeTiles.set(key, tileData);
        if (this.v02Lanes) {
            this.tileCols.set(key, new Set(Object.keys(tileData.columns)));
            if (this.currentlyVisibleIds.has(key)) {
                this.ensureTileColumns(key, priority);
            }
        }
        this.cacheChanged = true;
        if (this.onTileLoaded) this.onTileLoaded(tileData);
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
            const colsSnap = [...this.requestedColumns];
            const tileId = zxyToTileId(z, x, y);

            if (!this.v02Lanes) {
                const payloads = await this.requestPieces(
                    z,
                    tileId,
                    key,
                    [0],
                    priority,
                    abortController.signal,
                    true,
                    true
                );
                if (this.destroyed || abortController.signal.aborted) return;
                const tNetEnd = performance.now();
                if (payloads[0]) {
                    let tileData: TileData;
                    try {
                        tileData = await this.parseInWorker(
                            key,
                            payloads,
                            t0,
                            tNetEnd,
                            wasDirectoryWarm,
                            abortController.signal,
                            undefined,
                            colsSnap,
                            false
                        );
                    } catch (err: any) {
                        if (err?.name !== 'AbortError' && !abortController.signal.aborted) {
                            this.evictPickPiece(key, 0);
                        }
                        throw err;
                    }
                    if (this.destroyed || abortController.signal.aborted) {
                        this.recycleColumnBuffers(tileData.columns);
                        return;
                    }
                    this.commitLoadedTile(key, tileData, priority);
                } else {
                    this.backoff.delete(key);
                    this.knownEmptyTiles.add(key);
                }
                return;
            }

            // v0.2 lanes path:
            // - Genuinely empty tile iff every requested piece is null (`knownEmptyTiles`)
            // - Missing piece in directory (some null, some non-null) -> failed tile with warning!
            // - Network / decode failure on an attribute lane while `placeLane` (`xy_u16`) succeeded ->
            //   keep `xy_u16` alive in `activeTiles` and count failure per (tile, column) in `colBackoff`!
            const withRowFilter = this.hasActiveRowIdFilter;
            const withEgoFilter = this.hasActiveEgoFilter;
            const laneIndices = this.loadLanes(colsSnap, withRowFilter, withEgoFilter);
            const isAttrForLane = (lIdx: number) =>
                colsSnap.filter(
                    (c) =>
                        c !== 'xy_u16' &&
                        c !== 'x_u16' &&
                        c !== 'y_u16' &&
                        this.colToLane.get(c) === lIdx
                );
            const parseBasePlaceTile = (placeBuf: ArrayBuffer | null) =>
                this.parseInWorker(
                    key,
                    [placeBuf],
                    t0,
                    tNetEnd,
                    wasDirectoryWarm,
                    abortController.signal,
                    [this.placeLane],
                    ['xy_u16'],
                    false,
                    false
                );
            const settled = await Promise.allSettled(
                laneIndices.map((lIdx) =>
                    this.fetchSingleV02Piece(
                        z,
                        tileId,
                        lIdx,
                        key,
                        priority,
                        abortController.signal,
                        true,
                        true
                    )
                )
            );
            if (this.destroyed || abortController.signal.aborted) return;
            const tNetEnd = performance.now();

            const hasRejection = settled.some((r) => r.status === 'rejected');
            if (!hasRejection) {
                const payloads = settled.map(
                    (r) => (r as PromiseFulfilledResult<ArrayBuffer | null>).value
                );
                if (payloads.every((p) => !p)) {
                    this.backoff.delete(key);
                    this.knownEmptyTiles.add(key);
                    return;
                }
                const missingIdx = payloads.findIndex((p) => !p);
                if (missingIdx >= 0) {
                    const mLane = laneIndices[missingIdx];
                    const mName = this.v02Lanes[mLane]?.name ?? String(mLane);
                    throw new Error(
                        `ArrowTiles v0.2 tile ${key} is missing piece for lane '${mName}'`
                    );
                }
                let tileData: TileData;
                try {
                    tileData = await this.parseInWorker(
                        key,
                        payloads,
                        t0,
                        tNetEnd,
                        wasDirectoryWarm,
                        abortController.signal,
                        laneIndices,
                        colsSnap,
                        false,
                        withRowFilter || withEgoFilter
                    );
                } catch (decodeErr: any) {
                    if (
                        this.destroyed ||
                        abortController.signal.aborted ||
                        decodeErr?.name === 'AbortError'
                    ) {
                        return;
                    }
                    const placePos = laneIndices.indexOf(this.placeLane);
                    if (placePos < 0 || laneIndices.length <= 1) {
                        for (const lIdx of laneIndices) this.evictPickPiece(key, lIdx);
                        throw decodeErr;
                    }
                    let baseTile: TileData;
                    try {
                        baseTile = await parseBasePlaceTile(payloads[placePos]);
                    } catch (placeErr: any) {
                        for (const lIdx of laneIndices) this.evictPickPiece(key, lIdx);
                        throw placeErr;
                    }
                    if (this.destroyed || abortController.signal.aborted) {
                        this.recycleColumnBuffers(baseTile.columns);
                        return;
                    }
                    for (let i = 0; i < laneIndices.length; i++) {
                        const lIdx = laneIndices[i];
                        if (lIdx === this.placeLane) continue;
                        const laneCols = isAttrForLane(lIdx);
                        if (laneCols.length === 0) {
                            this.evictPickPiece(key, lIdx);
                            continue;
                        }
                        try {
                            const extraCols = (await this.parseInWorker(
                                key,
                                [payloads[i]],
                                t0,
                                performance.now(),
                                wasDirectoryWarm,
                                abortController.signal,
                                [lIdx],
                                laneCols,
                                true
                            )) as unknown as Record<string, ArrayBuffer>;
                            if (this.destroyed || abortController.signal.aborted) {
                                this.recycleColumnBuffers(baseTile.columns);
                                this.recycleColumnBuffers(extraCols);
                                return;
                            }
                            const extraAreaCols = this.pendingAppendAreaCols.get(extraCols);
                            if (extraAreaCols) {
                                this.pendingAppendAreaCols.delete(extraCols);
                                baseTile._areaColBuffers = {
                                    ...(baseTile._areaColBuffers ?? {}),
                                    ...extraAreaCols,
                                };
                            }
                            baseTile.columns = { ...baseTile.columns, ...extraCols };
                        } catch (laneErr: any) {
                            if (
                                this.destroyed ||
                                abortController.signal.aborted ||
                                laneErr?.name === 'AbortError'
                            ) {
                                this.recycleColumnBuffers(baseTile.columns);
                                return;
                            }
                            this.evictPickPiece(key, lIdx);
                            this.recordTileColumnFailure(key, laneCols, laneErr);
                        }
                    }
                    this.commitLoadedTile(key, baseTile, priority);
                    return;
                }
                if (this.destroyed || abortController.signal.aborted) {
                    this.recycleColumnBuffers(tileData.columns);
                    return;
                }
                this.commitLoadedTile(key, tileData, priority);
                return;
            }

            // At least one lane fetch rejected: check if any was an abort, or if `placeLane` itself failed
            for (const r of settled) {
                if (r.status === 'rejected' && r.reason?.name === 'AbortError') return;
            }
            const placePos = laneIndices.indexOf(this.placeLane);
            if (placePos < 0 || settled[placePos].status === 'rejected') {
                const errReason =
                    placePos >= 0 && settled[placePos].status === 'rejected'
                        ? (settled[placePos] as PromiseRejectedResult).reason
                        : (settled.find((r) => r.status === 'rejected') as PromiseRejectedResult)
                              .reason;
                throw errReason;
            }
            const placeBuf = (settled[placePos] as PromiseFulfilledResult<ArrayBuffer | null>)
                .value;
            if (!placeBuf) {
                const hasAnyPresent = settled.some(
                    (r) => r.status === 'fulfilled' && Boolean(r.value)
                );
                if (!hasAnyPresent) {
                    this.backoff.delete(key);
                    this.knownEmptyTiles.add(key);
                    return;
                }
                const placeName = this.v02Lanes[this.placeLane]?.name ?? String(this.placeLane);
                throw new Error(
                    `ArrowTiles v0.2 tile ${key} is missing piece for lane '${placeName}'`
                );
            }

            const baseTile = await parseBasePlaceTile(placeBuf);
            if (this.destroyed || abortController.signal.aborted) {
                this.recycleColumnBuffers(baseTile.columns);
                return;
            }
            for (let i = 0; i < laneIndices.length; i++) {
                if (settled[i].status === 'rejected') {
                    const failedLane = laneIndices[i];
                    this.evictPickPiece(key, failedLane);
                    const failedCols = isAttrForLane(failedLane);
                    if (failedCols.length > 0) {
                        this.recordTileColumnFailure(
                            key,
                            failedCols,
                            (settled[i] as PromiseRejectedResult).reason
                        );
                    }
                }
            }
            this.commitLoadedTile(key, baseTile, priority);
        } catch (e: any) {
            if (this.destroyed || e?.name === 'AbortError' || abortController.signal.aborted) {
                return;
            }
            const prev = this.backoff.get(key);
            const attempts = (prev?.attempts ?? 0) + 1;
            if (attempts >= MAX_TILE_FAILURE_ATTEMPTS) {
                this.backoff.delete(key);
                this.deadTiles.add(key);
                this.deadTileTimestamps.set(key, performance.now());
                console.warn(`[ArrowTiles] Tile ${key} failed ${attempts}x:`, e);
                const recTimer = setTimeout(() => {
                    this.retryTimers.delete(recTimer);
                    if (!this.destroyed && this.deadTiles.has(key)) {
                        this.cacheChanged = true;
                    }
                }, DEAD_TILE_RECOVERY_COOLDOWN_MS + 25);
                this.retryTimers.add(recTimer);
            } else {
                const delayMs = Math.min(16_000, BASE_RETRY_DELAY_MS * Math.pow(2, attempts - 1));
                const entry = {
                    attempts,
                    nextRetryAt: performance.now() + delayMs,
                };
                this.backoff.set(key, entry);
                console.warn(`[ArrowTiles] Retry tile ${key} in ${delayMs}ms:`, e);
                const timer = setTimeout(() => {
                    this.retryTimers.delete(timer);
                    if (
                        !this.destroyed &&
                        this.backoff.get(key) === entry &&
                        entry.attempts < MAX_TILE_FAILURE_ATTEMPTS &&
                        entry.nextRetryAt !== Infinity
                    ) {
                        entry.nextRetryAt = 0;
                        this.cacheChanged = true;
                    }
                }, delayMs);
                this.retryTimers.add(timer);
            }
        } finally {
            if (this.loadCtrls.get(key) === abortController) {
                this.loadingTiles.delete(key);
                this.loadCtrls.delete(key);
            }
            this.emitZeroVisibleTilesErrorIfAllDead(false);
        }
    }

    private emitZeroVisibleTilesErrorIfAllDead(allCandidatesAlreadyDead: boolean): void {
        if (
            this.destroyed ||
            this.emittedZeroTilesError ||
            this.activeTiles.size > 0 ||
            this.loadingTiles.size > 0
        ) {
            return;
        }
        if (!allCandidatesAlreadyDead) {
            if (this.currentlyVisibleIds.size === 0) return;
            for (const visKey of this.currentlyVisibleIds) {
                if (!this.deadTiles.has(visKey)) return;
            }
        }
        this.emittedZeroTilesError = true;
        this.onError?.(
            new Error(
                `Failed to load any visible tiles after ${MAX_TILE_FAILURE_ATTEMPTS} attempts.`
            )
        );
    }
}

async function execPieceTier(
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

function resetAreaBackoffForCols(
    c: PMTilesClient,
    shouldReset: (col: string) => boolean,
    clearAll: boolean
): void {
    if (c.count1AreaMatch) {
        clearExhaustedAreaBackoff(c, `s0:${c.count1AreaMatch.gridLane}:-1:-1`, clearAll);
    }
    for (const [col, m] of Object.entries(c.mode2AreaMatches)) {
        if (shouldReset(col)) {
            clearExhaustedAreaBackoff(c, `${m.gridLane}:${m.sumLane}`, clearAll);
            clearExhaustedAreaBackoff(c, `s0:${m.gridLane}:-1:${m.sumLane}`, clearAll);
            clearExhaustedAreaBackoff(c, `s0:${m.gridLane}:-1:-1`, clearAll);
        }
    }
    for (const sm of [
        ...Object.values(c.mode0SplitAreaMatches),
        ...Object.values(c.mode0PlainAreaMatches),
    ]) {
        const hitSplit = Boolean(sm.splitColumn && shouldReset(sm.splitColumn));
        if (hitSplit) {
            clearExhaustedAreaBackoff(c, `s0:${sm.gridLane}:${sm.fluxSumLane}:-1`, clearAll);
        }
        for (const [cCol, cLane] of Object.entries(sm.colorSumLaneByColumn)) {
            if (hitSplit || shouldReset(cCol)) {
                clearExhaustedAreaBackoff(
                    c,
                    `s0:${sm.gridLane}:${sm.fluxSumLane}:${cLane}`,
                    clearAll
                );
            }
        }
    }
}

function clearExhaustedAreaBackoff(
    c: PMTilesClient,
    pairKey?: string,
    clearAllAttempts = false
): void {
    const pruneMap = (bMap: Map<string, { attempts: number; nextRetryAt: number }>) => {
        let changed = false;
        if (clearAllAttempts) {
            if (bMap.size > 0) {
                bMap.clear();
                changed = true;
            }
            return changed;
        }
        for (const [k, entry] of Array.from(bMap.entries())) {
            if (entry.attempts >= MAX_TILE_FAILURE_ATTEMPTS) {
                bMap.delete(k);
                changed = true;
            }
        }
        return changed;
    };
    let anyChanged = false;
    if (pairKey !== undefined) {
        if (c.areaStickyFailedPairs.delete(pairKey)) anyChanged = true;
    } else if (c.areaStickyFailedPairs.size > 0) {
        c.areaStickyFailedPairs.clear();
        anyChanged = true;
    }
    const targets =
        pairKey !== undefined ? [[pairKey, c.areaBackoffByPair.get(pairKey)] as const] : Array.from(c.areaBackoffByPair.entries());
    for (const [pk, bMap] of targets) {
        if (bMap) {
            if (pruneMap(bMap)) anyChanged = true;
            if (bMap.size === 0) c.areaBackoffByPair.delete(pk);
        }
    }
    if (anyChanged) {
        c.areaLastResolvedSig = '';
        c.cacheChanged = true;
    }
}

function buildAreaFullSig(c: PMTilesClient, pairKey: string, baseSig: string): {
    fullSig: string;
    pendingCount: number;
    retryReadyCount: number;
} {
    const absentCount = c.areaAbsentByPair.get(pairKey)?.size ?? 0;
    const { exhaustedCount, retryReadyCount } = getAreaBackoffCounts(c, pairKey);
    const pendingCount = c.areaPendingPieces.get(pairKey)?.size ?? 0;
    return {
        fullSig: `${baseSig}|${absentCount}|${exhaustedCount}|${pendingCount}|${retryReadyCount}`,
        pendingCount,
        retryReadyCount,
    };
}

function getExhaustedAreaKeys(c: PMTilesClient, pairKey: string): string[] {
    const bMap = c.areaBackoffByPair.get(pairKey);
    if (!bMap || bMap.size === 0) return [];
    const out: string[] = [];
    for (const [k, entry] of bMap.entries()) {
        if (entry.attempts >= MAX_TILE_FAILURE_ATTEMPTS) out.push(k);
    }
    return out;
}

function getAreaBackoffCounts(
    c: PMTilesClient,
    pairKey: string
): { exhaustedCount: number; retryReadyCount: number; waitingCount: number } {
    const bMap = c.areaBackoffByPair.get(pairKey);
    if (!bMap || bMap.size === 0) {
        return { exhaustedCount: 0, retryReadyCount: 0, waitingCount: 0 };
    }
    let exhaustedCount = 0;
    let retryReadyCount = 0;
    let waitingCount = 0;
    for (const entry of bMap.values()) {
        if (entry.attempts >= MAX_TILE_FAILURE_ATTEMPTS) exhaustedCount++;
        else if (entry.nextRetryAt <= 0) retryReadyCount++;
        else waitingCount++;
    }
    return { exhaustedCount, retryReadyCount, waitingCount };
}

function commitAreaTileColumns(
    c: PMTilesClient,
    key: string,
    numRows: number,
    xyBuffer: ArrayBuffer | undefined,
    colBuffers: Record<string, ExtractedAreaColumnBuffer> | undefined
): void {
    if (
        c.destroyed ||
        c.allWorkers.length === 0 ||
        (!c.count1AreaMatch && c.retainedAreaCols.size === 0)
    ) {
        return;
    }
    const transfers: ArrayBuffer[] = [];
    if (xyBuffer && xyBuffer.byteLength > 0) {
        c.tileAreaXyBytes.set(key, xyBuffer.byteLength);
        transfers.push(xyBuffer);
    }
    let filteredCols: Record<string, ExtractedAreaColumnBuffer> | undefined;
    if (colBuffers) {
        let colMap = c.tileAreaColBytes.get(key);
        for (const [col, spec] of Object.entries(colBuffers)) {
            if (!spec?.buffer || spec.buffer.byteLength <= 0 || !c.retainedAreaCols.has(col)) {
                continue;
            }
            if (!colMap) {
                colMap = new Map();
                c.tileAreaColBytes.set(key, colMap);
            }
            colMap.set(col, spec.buffer.byteLength);
            if (!filteredCols) filteredCols = {};
            filteredCols[col] = spec;
            transfers.push(spec.buffer);
        }
    }
    if (transfers.length > 0) {
        c.allWorkers[0].postMessage(
            {
                action: 'store_area_tile_cols',
                key,
                numRows,
                ...(xyBuffer ? { xyBuffer } : {}),
                ...(filteredCols ? { colBuffers: filteredCols } : {}),
            },
            transfers
        );
    }
}

function clearAreaTimers(c: PMTilesClient): void {
    if (c.areaWakeupTimer !== null) {
        clearTimeout(c.areaWakeupTimer);
        c.areaWakeupTimer = null;
    }
    if (c.areaCoalesceTimer !== null) {
        clearTimeout(c.areaCoalesceTimer);
        c.areaCoalesceTimer = null;
    }
    c.areaNewlySettledCount = 0;
}

function abortAreaPieceFetches(c: PMTilesClient): void {
    clearAreaTimers(c);
    for (const ctrl of c.areaFetchCtrls) ctrl.abort();
    c.areaFetchCtrls.clear();
    c.areaFetchInflight.clear();
}

function resetAllAreaState(c: PMTilesClient, notifyWorker: boolean): void {
    c.clearMode2AreaActiveResult();
    c.tileAreaXyBytes.clear();
    c.tileAreaColBytes.clear();
    c.workerDecodedAreaGridBytes = 0;
    c.areaAbsentByPair.clear();
    c.areaBackoffByPair.clear();
    c.areaStickyFailedPairs.clear();
    c.areaPendingPieces.clear();
    if (notifyWorker && c.allWorkers.length > 0) {
        c.allWorkers[0].postMessage({
            action: 'clear_row_cache',
            clearArea: true,
            clearAreaRows: true,
        });
    }
}

function flushAreaResolveNow(c: PMTilesClient): void {
    clearAreaTimers(c);
    if (c.destroyed || !c.areaLatestSpec || c.areaLatestSpec.pairKey !== c.areaActivePairKey) {
        return;
    }
    c.areaQueuedJob = c.areaLatestSpec;
    if (!c.areaResolveInFlight) void pumpAreaResolveLoop(c);
}

function scheduleAreaPieceWakeup(c: PMTilesClient, pairKey: string, gen: number): void {
    if (c.destroyed || gen !== c.areaResolveGeneration || pairKey !== c.areaActivePairKey) return;
    c.areaNewlySettledCount++;
    if (c.areaFetchInflight.size === 0 || c.areaNewlySettledCount >= AREA_PROGRESSIVE_BATCH_SIZE) {
        flushAreaResolveNow(c);
        return;
    }
    if (c.areaWakeupTimer === null) {
        c.areaWakeupTimer = setTimeout(() => {
            c.areaWakeupTimer = null;
            if (!c.destroyed && gen === c.areaResolveGeneration && pairKey === c.areaActivePairKey) {
                flushAreaResolveNow(c);
            }
        }, AREA_PROGRESSIVE_WAKEUP_MS);
    }
}

function recordAreaPieceFailure(
    c: PMTilesClient,
    pairKey: string,
    tileKey: string,
    rawErr: unknown,
    gen: number
): boolean {
    if (c.destroyed || gen !== c.areaResolveGeneration) return false;
    let bMap = c.areaBackoffByPair.get(pairKey);
    if (!bMap) {
        bMap = new Map();
        c.areaBackoffByPair.set(pairKey, bMap);
    }
    const prev = bMap.get(tileKey);
    const attempts = (prev?.attempts ?? 0) + 1;
    const exhausted = attempts >= MAX_TILE_FAILURE_ATTEMPTS;
    const delayMs = exhausted
        ? DEAD_TILE_RECOVERY_COOLDOWN_MS + 25
        : Math.min(16_000, BASE_RETRY_DELAY_MS * Math.pow(2, attempts - 1));
    const entry = { attempts, nextRetryAt: exhausted ? Infinity : performance.now() + delayMs };
    bMap.set(tileKey, entry);
    if (exhausted) {
        console.warn(`[ArrowTiles] Area piece ${tileKey} failed:`, rawErr);
        c.areaLastResolvedSig = '';
    }
    const timer = setTimeout(() => {
        c.retryTimers.delete(timer);
        const curMap = c.areaBackoffByPair.get(pairKey);
        if (c.destroyed || curMap?.get(tileKey) !== entry) return;
        if (exhausted) {
            curMap.delete(tileKey);
            if (curMap.size === 0) c.areaBackoffByPair.delete(pairKey);
        } else {
            entry.nextRetryAt = 0;
        }
        c.areaLastResolvedSig = '';
        c.cacheChanged = true;
        if (c.areaActivePairKey === pairKey && c.areaLatestSpec) flushAreaResolveNow(c);
    }, delayMs);
    c.retryTimers.add(timer);
    return exhausted;
}

function syncAreaGridsImpl(
    c: PMTilesClient,
    spec: Mode2AreaSyncSpec | Mode0AreaSyncSpec | null
): void {
    if (!spec || c.destroyed || !c.v02Lanes || c.allWorkers.length === 0 || c.archiveMaxZoom <= 0) {
        c.clearMode2AreaActiveResult();
        return;
    }

    let areaKind: 'mode2' | 'mode0_split' = 'mode2';
    let cells = 32;
    let column = '';
    let laneIndices: number[] = [];
    let pairKey = '';
    let rpcExtras: Record<string, any> = {};
    let evalSig = '';

    if (spec.areaKind === 'mode0_split') {
        const sMatch = c.getMode0SplitAreaMatch(spec.sizeField, spec.reqPow10, spec.colorField);
        if (!sMatch) {
            c.clearMode2AreaActiveResult();
            return;
        }
        areaKind = 'mode0_split';
        cells = sMatch.cells;
        column = sMatch.splitColumn;
        const gainMode: false | 'tile' | 'local' =
            sMatch.pow10 === 0 && (spec.sampleGain === 'local' || spec.sampleGain === 'tile')
                ? spec.sampleGain
                : false;
        const isCatColor =
            spec.isCategoricalColor !== undefined
                ? Boolean(spec.isCategoricalColor)
                : Boolean(spec.colorField && c.catCols.includes(spec.colorField));
        const constantColor = !isCatColor && isConstantColorScale(spec.colorScale);
        const cLane =
            !gainMode &&
            !constantColor &&
            spec.colorField &&
            Object.prototype.hasOwnProperty.call(sMatch.colorSumLaneByColumn, spec.colorField)
                ? sMatch.colorSumLaneByColumn[spec.colorField]
                : -1;
        // If colour is categorical or lacks a matching colour sum lane (`cLane < 0`) with a non-constant scale,
        // smooth filled cells cannot reconstruct unloaded cell hues accurately; only run when `sampleGain` is active!
        if (
            cLane < 0 &&
            !gainMode &&
            spec.colorField &&
            (isCatColor || !constantColor)
        ) {
            c.clearMode2AreaActiveResult();
            return;
        }
        laneIndices =
            sMatch.fluxSumLane < 0
                ? cLane >= 0
                    ? [sMatch.gridLane, cLane]
                    : [sMatch.gridLane]
                : cLane >= 0
                  ? [sMatch.gridLane, sMatch.fluxSumLane, cLane]
                  : [sMatch.gridLane, sMatch.fluxSumLane];
        pairKey = `s0:${sMatch.gridLane}:${sMatch.fluxSumLane}:${cLane}`;
        const linPal = spec.linearPalette !== false;
        rpcExtras = {
            areaKind,
            gridLane: sMatch.gridLane,
            sumLane: sMatch.fluxSumLane,
            colorFluxSumLane: cLane,
            colName: column,
            splitStep: sMatch.splitStep,
            pow10: sMatch.pow10,
            gainMode,
            linearPalette: linPal,
            isCategoricalColor: isCatColor,
            hasColorField: Boolean(spec.colorField) && !constantColor,
            colorColumn: cLane >= 0 ? spec.colorField : '',
            colorMin: spec.colorMin,
            colorMax: spec.colorMax,
            invertColorScale: spec.invertColorScale,
            colorScale: spec.colorScale,
            brightCompression: spec.brightCompression,
            cap: spec.cap,
            g: spec.g,
            ex: spec.ex,
            baseSigma: spec.baseSigma,
            deepSigmaAdd: spec.deepSigmaAdd,
            brightGrow: spec.brightGrow ?? 0,
            maxSigma: spec.maxSigma ?? 4,
        };
        const scaleSig = Array.isArray(spec.colorScale)
            ? spec.colorScale.join(',')
            : spec.colorScale;
        evalSig = `${column}:${gainMode || 0}:${linPal ? 1 : 0}:${isCatColor ? 1 : 0}:${spec.colorField}:${spec.colorMin}:${spec.colorMax}:${spec.invertColorScale ? 1 : 0}:${scaleSig}:${spec.brightCompression ? 1 : 0}:${spec.cap.toFixed(4)}:${spec.g.toFixed(4)}:${spec.ex.toFixed(4)}:${spec.baseSigma}:${spec.deepSigmaAdd}:${spec.brightGrow ?? 0}:${spec.maxSigma ?? 4}`;
    } else {
        const match = c.getMode2AreaMatch(spec.colorField);
        if (!match) {
            c.clearMode2AreaActiveResult();
            return;
        }
        cells = match.cells;
        column = match.column;
        laneIndices = [match.gridLane, match.sumLane];
        pairKey = `${match.gridLane}:${match.sumLane}`;
        rpcExtras = {
            areaKind,
            gridLane: match.gridLane,
            sumLane: match.sumLane,
            colName: column,
            colOrigin: spec.colOrigin,
        };
        evalSig = `${column}:${spec.colOrigin}`;
    }

    const minU = Math.max(0.0, spec.normBounds.minU);
    const maxU = Math.min(1.0, spec.normBounds.maxU);
    const minV = Math.max(0.0, spec.normBounds.minV);
    const maxV = Math.min(1.0, spec.normBounds.maxV);
    if (minU >= maxU || minV >= maxV) {
        c.clearMode2AreaActiveResult();
        return;
    }

    const maxScreenTiles = Math.min(
        160,
        Math.max(8, Math.floor((8 * 1024 * 1024) / Math.max(12_288, cells * cells * 12)))
    );
    let candZ = Math.max(0, Math.min(c.archiveMaxZoom - 1, Math.trunc(spec.targetAreaZ)));
    let tx0 = 0;
    let tx1 = 0;
    let ty0 = 0;
    let ty1 = 0;
    while (true) {
        const nSide = 2 ** candZ;
        tx0 = Math.max(0, Math.floor(minU * nSide));
        tx1 = Math.min(nSide - 1, Math.floor(Math.min(0.999999999999, maxU) * nSide));
        ty0 = Math.max(0, Math.floor(minV * nSide));
        ty1 = Math.min(nSide - 1, Math.floor(Math.min(0.999999999999, maxV) * nSide));
        if (candZ <= 0 || Math.max(1, tx1 - tx0 + 1) * Math.max(1, ty1 - ty0 + 1) <= maxScreenTiles) {
            break;
        }
        candZ--;
    }
    const invSide = 1.0 / 2 ** candZ;
    const quantizedNormBounds = {
        minU: tx0 * invSide,
        maxU: (tx1 + 1) * invSide,
        minV: ty0 * invSide,
        maxV: (ty1 + 1) * invSide,
    };

    const renderedSorted = [...spec.renderedPointKeys].sort();
    const wantGain = Boolean(rpcExtras.gainMode);
    if (pairKey !== c.areaActivePairKey || (c.areaResolvedData !== null && wantGain !== c.areaResolvedHasGain)) {
        const pairChanged = pairKey !== c.areaActivePairKey;
        c.areaResolveGeneration++;
        c.areaActivePairKey = pairKey;
        c.areaLatestSpec = null;
        c.areaQueuedJob = null;
        c.areaLastResolvedSig = '';
        c.areaLastBoundsSig = '';
        c.areaResolvedBoundsSig = '';
        if (pairChanged) {
            abortAreaPieceFetches(c);
            c.areaPendingPieces.clear();
            clearExhaustedAreaBackoff(c, pairKey, false);
        }
        if (c.areaResolvedData !== null) {
            c.areaResolvedData = null;
            c.onAreaDataUpdated?.(null);
        }
    }
    const boundsSig = `${pairKey}:${evalSig}|${candZ}:${tx0},${tx1},${ty0},${ty1}`;
    const baseSig = `${boundsSig}|${renderedSorted.join(',')}|${c.knownEmptyTiles.size}`;
    const { fullSig, pendingCount, retryReadyCount } = buildAreaFullSig(c, pairKey, baseSig);
    if (fullSig === c.areaLastResolvedSig && pendingCount === 0 && retryReadyCount === 0) {
        c.areaLastBoundsSig = boundsSig;
        c.areaQueuedJob = null;
        return;
    }

    c.areaLatestSpec = {
        areaKind,
        cells,
        column,
        laneIndices,
        pairKey,
        rpcExtras,
        candZ,
        quantizedNormBounds,
        renderedSorted,
        boundsSig,
        baseSig,
    };

    const boundsChanged = boundsSig !== c.areaLastBoundsSig;
    c.areaLastBoundsSig = boundsSig;

    let droppedSubtractedTile = false;
    const prevSubtracted = c.areaResolvedData?.subtractedTileKeys;
    if (prevSubtracted && prevSubtracted.size > 0) {
        const nextSet = new Set(renderedSorted);
        for (const k of prevSubtracted) {
            if (!nextSet.has(k)) {
                droppedSubtractedTile = true;
                break;
            }
        }
    }

    const allDownloadsIdle =
        c.loadingTiles.size === 0 && c.areaFetchInflight.size === 0 && !c.hasPendingColumnAppends;
    if (
        boundsChanged ||
        c.areaResolvedData === null ||
        droppedSubtractedTile ||
        retryReadyCount > 0 ||
        allDownloadsIdle
    ) {
        flushAreaResolveNow(c);
    } else if (c.areaCoalesceTimer === null) {
        c.areaCoalesceTimer = setTimeout(() => {
            c.areaCoalesceTimer = null;
            if (!c.destroyed && c.areaLatestSpec?.pairKey === c.areaActivePairKey) {
                flushAreaResolveNow(c);
            }
        }, AREA_POINT_COALESCE_MS);
    }
}

function ensureAreaPieceFetched(
    c: PMTilesClient,
    pairKey: string,
    laneIndices: ReadonlyArray<number>,
    coord: AreaTileCoord,
    gen: number
): Promise<void> {
    if (
        c.areaAbsentByPair.get(pairKey)?.has(coord.key) ||
        c.areaPendingPieces.get(pairKey)?.has(coord.key)
    ) {
        return Promise.resolve();
    }
    const bo = c.areaBackoffByPair.get(pairKey)?.get(coord.key);
    if (bo && (bo.attempts >= MAX_TILE_FAILURE_ATTEMPTS || performance.now() < bo.nextRetryAt)) {
        return Promise.resolve();
    }

    const fetchKey = `${pairKey}:${coord.key}`;
    const existing = c.areaFetchInflight.get(fetchKey);
    if (existing) return existing;

    if (bo) bo.nextRetryAt = performance.now() + 60_000;

    const ctrl = new AbortController();
    c.areaFetchCtrls.add(ctrl);
    const tileId = zxyToTileId(coord.z, coord.tx, coord.ty);
    const areaBasePrio = Math.max(260, c.maxCacheSize + 20);
    const prio =
        coord.z <= 2 ? areaBasePrio + 190 : Math.max(areaBasePrio, areaBasePrio + 120 - coord.z * 12);

    let settledMeaningfully = false;
    const p = Promise.all(
        laneIndices.map((lIdx) =>
            c.fetchSingleV02Piece(coord.z, tileId, lIdx, null, prio, ctrl.signal, false, false)
        )
    )
        .then((bufs: (ArrayBuffer | null)[]) => {
            if (c.destroyed || ctrl.signal.aborted || gen !== c.areaResolveGeneration) return;
            if (bufs.every((b) => !b)) {
                c.areaBackoffByPair.get(pairKey)?.delete(coord.key);
                let set = c.areaAbsentByPair.get(pairKey);
                if (!set) {
                    set = new Set();
                    c.areaAbsentByPair.set(pairKey, set);
                }
                set.add(coord.key);
                settledMeaningfully = true;
                return;
            }
            if (bufs.some((b) => !b)) {
                settledMeaningfully = recordAreaPieceFailure(
                    c,
                    pairKey,
                    coord.key,
                    new Error(`Incomplete area piece ${coord.key}`),
                    gen
                );
                return;
            }
            let pMap = c.areaPendingPieces.get(pairKey);
            if (!pMap) {
                pMap = new Map();
                c.areaPendingPieces.set(pairKey, pMap);
            }
            pMap.set(
                coord.key,
                bufs.map((b) => b!.slice(0))
            );
            settledMeaningfully = true;
        })
        .catch((err: any) => {
            if (
                c.destroyed ||
                ctrl.signal.aborted ||
                err?.name === 'AbortError' ||
                gen !== c.areaResolveGeneration
            ) {
                return;
            }
            settledMeaningfully = recordAreaPieceFailure(c, pairKey, coord.key, err, gen);
        })
        .finally(() => {
            c.areaFetchCtrls.delete(ctrl);
            if (c.areaFetchInflight.get(fetchKey) === p) c.areaFetchInflight.delete(fetchKey);
            if (settledMeaningfully) scheduleAreaPieceWakeup(c, pairKey, gen);
        });

    c.areaFetchInflight.set(fetchKey, p);
    return p;
}

async function pumpAreaResolveLoop(c: PMTilesClient): Promise<void> {
    if (c.areaResolveInFlight) return;
    c.areaResolveInFlight = true;
    try {
        while (!c.destroyed && c.areaQueuedJob && c.allWorkers.length > 0) {
            const job = c.areaQueuedJob;
            c.areaQueuedJob = null;
            const myGen = c.areaResolveGeneration;
            if (job.pairKey !== c.areaActivePairKey) continue;

            const newPieces: { key: string; buffers: ArrayBuffer[] }[] = [];
            const transfers: ArrayBuffer[] = [];
            const pendingMap = c.areaPendingPieces.get(job.pairKey);
            if (pendingMap && pendingMap.size > 0) {
                for (const [k, bufs] of pendingMap.entries()) {
                    newPieces.push({ key: k, buffers: bufs });
                    transfers.push(...bufs);
                }
                pendingMap.clear();
            }

            let res: any;
            try {
                res = await c.sendRpc(
                    {
                        action: 'resolve_area_grids',
                        cells: job.cells,
                        ...job.rpcExtras,
                        newPieces,
                        normBounds: job.quantizedNormBounds,
                        targetAreaZ: job.candZ,
                        archiveMaxZoom: c.archiveMaxZoom,
                        absentAreaKeys: Array.from(c.areaAbsentByPair.get(job.pairKey) ?? []),
                        failedAreaKeys: getExhaustedAreaKeys(c, job.pairKey),
                        renderedPointKeys: job.renderedSorted,
                        knownEmptyPointKeys: Array.from(c.knownEmptyTiles),
                    },
                    transfers,
                    c.allWorkers[0]
                );
            } catch (err: any) {
                if (c.destroyed || myGen !== c.areaResolveGeneration) break;
                let anyExhausted = false;
                for (const np of newPieces) {
                    if (recordAreaPieceFailure(c, job.pairKey, np.key, err, myGen)) {
                        anyExhausted = true;
                    }
                }
                if (anyExhausted && !c.areaQueuedJob && c.areaActivePairKey === job.pairKey) {
                    c.areaQueuedJob = c.areaLatestSpec ?? job;
                }
                continue;
            }

            if (c.destroyed || myGen !== c.areaResolveGeneration || job.pairKey !== c.areaActivePairKey) {
                break;
            }
            if (typeof res.decodedGridBytes === 'number') {
                c.workerDecodedAreaGridBytes = res.decodedGridBytes;
            }
            if (Array.isArray(res.acceptedPieceKeys) && res.acceptedPieceKeys.length > 0) {
                const bMap = c.areaBackoffByPair.get(job.pairKey);
                if (bMap) {
                    for (const k of res.acceptedPieceKeys) bMap.delete(k);
                    if (bMap.size === 0) c.areaBackoffByPair.delete(job.pairKey);
                }
            }
            let anyCorruptExhausted = false;
            if (Array.isArray(res.corruptPieces) && res.corruptPieces.length > 0) {
                for (const cp of res.corruptPieces) {
                    if (
                        cp &&
                        typeof cp.key === 'string' &&
                        recordAreaPieceFailure(
                            c,
                            job.pairKey,
                            cp.key,
                            new Error(String(cp.error ?? 'Corrupt area piece')),
                            myGen
                        )
                    ) {
                        anyCorruptExhausted = true;
                    }
                }
            }

            const fullyCovered = Boolean(res.fullyCovered);
            if (res.hasFailedUncovered) {
                c.areaStickyFailedPairs.add(job.pairKey);
            } else if (fullyCovered) {
                c.areaStickyFailedPairs.delete(job.pairKey);
            }
            const hasFailedUncovered =
                !fullyCovered &&
                (Boolean(res.hasFailedUncovered) || c.areaStickyFailedPairs.has(job.pairKey));
            const hasGain = Boolean(job.rpcExtras.gainMode);
            c.areaLastResolvedSig = buildAreaFullSig(c, job.pairKey, job.baseSig).fullSig;
            c.areaResolvedBoundsSig = job.boundsSig;
            c.areaResolvedHasGain = hasGain;

            c.areaResolvedData = {
                areaKind: job.areaKind,
                column: job.column,
                colorColumn: String(job.rpcExtras.colorColumn ?? ''),
                hasGain,
                fullyCovered,
                hasFailedUncovered,
                cells: job.cells,
                cellsStride: job.areaKind === 'mode0_split' ? 4 : 2,
                regions: Array.isArray(res.regions) ? res.regions : [],
                cellsBuffer:
                    res.cellsBuffer instanceof ArrayBuffer
                        ? new Float32Array(res.cellsBuffer)
                        : new Float32Array(0),
                subtractedTileKeys: new Set(job.renderedSorted),
            };
            c.onAreaDataUpdated?.(c.areaResolvedData);

            const canQueueCurrent = () =>
                !c.destroyed &&
                myGen === c.areaResolveGeneration &&
                c.areaActivePairKey === job.pairKey;
            const neededTiles: AreaTileCoord[] = Array.isArray(res.neededTiles)
                ? res.neededTiles
                : [];
            if (neededTiles.length > 0) {
                const tier0 = neededTiles.filter((t) => t.z <= 2);
                const tier1 = neededTiles.filter((t) => t.z > 2);
                if (tier0.length > 0) {
                    await Promise.all(
                        tier0.map((nt) =>
                            ensureAreaPieceFetched(c, job.pairKey, job.laneIndices, nt, myGen)
                        )
                    );
                    if (canQueueCurrent() && !c.areaQueuedJob) {
                        c.areaQueuedJob = c.areaLatestSpec ?? job;
                    }
                }
                if (tier1.length > 0 && canQueueCurrent()) {
                    for (const nt of tier1) {
                        void ensureAreaPieceFetched(c, job.pairKey, job.laneIndices, nt, myGen);
                    }
                }
            }
            if (anyCorruptExhausted && canQueueCurrent() && !c.areaQueuedJob) {
                c.areaQueuedJob = c.areaLatestSpec ?? job;
            }
        }
    } finally {
        c.areaResolveInFlight = false;
        if (!c.destroyed && c.areaQueuedJob) void pumpAreaResolveLoop(c);
    }
}
