import { PMTilesClient } from '../PMTilesClient.ts';
import type {
    BoundingBox,
    DecodedTileRow,
    Mode0AreaSyncSpec,
    Mode2AreaSyncSpec,
    ResolvedMode2AreaData,
    TileData,
} from '../PMTilesClient.ts';
import type { AnyColorScaleName } from '../core/TileGpuStore.ts';
import type {
    Mode0SplitAreaGridMatch,
    Mode2AreaGridMatch,
    ValidatedV02Catalog,
} from '../workerCodec.ts';
import type {
    CategoryCountsSummary,
    DatasetMetadataSummary,
    DeepgraphPreset,
    DeepgraphPresetInput,
    TileSource,
} from './types.ts';

export interface EmbeddedViewConfig {
    mode?: string;
    colorField?: string;
    colorMin?: number;
    colorMax?: number;
    sizeField?: string;
    sizeMin?: number;
    sizeMax?: number;
    colorScale?: AnyColorScaleName;
    preserveAspect: boolean;
    xField?: string;
    yField?: string;
}

export class DatasetSession {
    public readonly tileClient: PMTilesClient;
    public readonly summary: DatasetMetadataSummary;
    public readonly embeddedView: EmbeddedViewConfig;
    public readonly preset?: DeepgraphPreset;
    public readonly colOrigins: Record<string, number>;
    public readonly keepColumns: readonly string[];
    public readonly v02Catalog: ValidatedV02Catalog | null;
    public readonly isRandomPriority: boolean;
    public onTopTileQuantilesUpdated: ((changedColumns: string[]) => void) | null = null;
    private readonly topTileQuantiles = new Map<string, [number, number] | null>();
    private readonly inflightTopTileQuantiles = new Map<string, Promise<void>>();

    private constructor(
        tileClient: PMTilesClient,
        summary: DatasetMetadataSummary,
        embeddedView: EmbeddedViewConfig,
        colOrigins: Record<string, number>,
        keepColumns: readonly string[],
        preset?: DeepgraphPreset,
        v02Catalog: ValidatedV02Catalog | null = null
    ) {
        this.tileClient = tileClient;
        this.summary = summary;
        this.embeddedView = embeddedView;
        this.colOrigins = colOrigins;
        this.keepColumns = keepColumns;
        this.preset = preset;
        this.v02Catalog = v02Catalog;
        const rawPrio = (summary.rawMetadata as Record<string, any> | undefined)?.priority;
        this.isRandomPriority = Boolean(
            rawPrio && typeof rawPrio === 'object' && rawPrio.kind === 'random'
        );
        if (this.hasAnyAreaGrids && this.isRandomPriority) {
            this.tileClient.enableTopTileQuantiles = true;
            this.tileClient.onTopTileQuantiles = (quantiles) => {
                this.recordTopTileQuantiles(quantiles, true);
            };
        }
    }

    public hasTopTileQuantiles(columnName: string): boolean {
        return this.topTileQuantiles.has(columnName);
    }

    public getTopTileQuantiles(columnName: string): [number, number] | null | undefined {
        return this.topTileQuantiles.get(columnName);
    }

    public recordTopTileQuantiles(
        quantiles: Record<string, [number, number] | null>,
        notify = false
    ): string[] {
        const changed: string[] = [];
        for (const [colName, rawPair] of Object.entries(quantiles)) {
            if (this.topTileQuantiles.has(colName)) continue;
            let resolved: [number, number] | null = null;
            if (
                Array.isArray(rawPair) &&
                rawPair.length >= 2 &&
                Number.isFinite(rawPair[0]) &&
                Number.isFinite(rawPair[1])
            ) {
                let lo = rawPair[0];
                let hi = rawPair[1];
                const st = this.summary.stats[colName];
                if (
                    st &&
                    st.type !== 'categorical' &&
                    Number.isFinite(st.min) &&
                    Number.isFinite(st.max)
                ) {
                    const sLo = Math.min(st.min, st.max);
                    const sHi = Math.max(st.min, st.max);
                    lo = Math.max(sLo, Math.min(sHi, lo));
                    hi = Math.max(sLo, Math.min(sHi, hi));
                }
                const cOrig =
                    typeof this.colOrigins[colName] === 'number' &&
                    Number.isFinite(this.colOrigins[colName])
                        ? this.colOrigins[colName]
                        : 0;
                const shiftedScale = Math.max(1.0, Math.abs(lo - cOrig), Math.abs(hi - cOrig));
                const absScale = Math.max(1.0, Math.abs(lo), Math.abs(hi));
                const minSpan = Math.max(1e-12 * shiftedScale, 4 * Number.EPSILON * absScale);
                if (hi - lo > minSpan) {
                    resolved = [lo, hi];
                }
            }
            this.topTileQuantiles.set(colName, resolved);
            changed.push(colName);
        }
        if (notify && changed.length > 0) {
            this.onTopTileQuantilesUpdated?.(changed);
        }
        return changed;
    }

    public async ensureTopTileColumnQuantiles(
        columnName: string,
        signal?: AbortSignal,
        notify = false
    ): Promise<void> {
        if (
            !columnName ||
            columnName === 'x_u16' ||
            columnName === 'y_u16' ||
            this.topTileQuantiles.has(columnName) ||
            Boolean(this.summary.categories[columnName])
        ) {
            return;
        }
        const st = this.summary.stats[columnName];
        if (!st || st.type === 'categorical') return;

        if (!signal) {
            const existing = this.inflightTopTileQuantiles.get(columnName);
            if (existing) {
                await existing;
                return;
            }
        }

        const run = async () => {
            try {
                const res = await this.tileClient.computeTopTileColumnQuantiles(
                    columnName,
                    signal
                );
                if (Object.prototype.hasOwnProperty.call(res, columnName)) {
                    this.recordTopTileQuantiles(res, notify);
                } else {
                    this.recordTopTileQuantiles({ ...res, [columnName]: null }, notify);
                }
            } catch (err: any) {
                if (signal?.aborted || err?.name === 'AbortError') {
                    throw err;
                }
                // Non-abort fetch/decode failure on 0/0/0: lock fallback to [stats.min, stats.max]
                // so load() still succeeds and colour range never shifts mid-session.
                this.recordTopTileQuantiles({ [columnName]: null }, notify);
            }
        };

        if (signal) {
            await run();
            return;
        }
        const p = run().finally(() => {
            this.inflightTopTileQuantiles.delete(columnName);
        });
        this.inflightTopTileQuantiles.set(columnName, p);
        await p;
    }

    public get isLanesArchive(): boolean {
        return this.v02Catalog !== null;
    }

    public static async open(
        source: TileSource,
        options: {
            preset?: DeepgraphPresetInput;
            maxTileCache?: number;
            maxTileCacheBytes?: number | null;
            keepColumns?: ReadonlyArray<string>;
            getLiveTileGpuBytes?: () => number;
            signal?: AbortSignal;
            onDictionariesLoaded?: (dicts: Record<string, string[]>) => void;
            onTileUnloaded?: (tileId: string) => void;
            onError?: (err: Error) => void;
        } = {}
    ): Promise<DatasetSession> {
        const {
            preset: presetInput,
            maxTileCache = 250,
            maxTileCacheBytes,
            keepColumns: explicitKeepColumns,
            getLiveTileGpuBytes,
            signal,
            onDictionariesLoaded,
            onTileUnloaded,
            onError,
        } = options;

        if (signal?.aborted) {
            throw new DOMException('Dataset load aborted', 'AbortError');
        }

        const initialBounds: BoundingBox = { minX: -1.0, maxX: 1.0, minY: -1.0, maxY: 1.0 };
        const tileClient = new PMTilesClient(
            source,
            [],
            initialBounds,
            maxTileCache,
            null,
            14,
            maxTileCacheBytes,
            getLiveTileGpuBytes
        );

        let onAbort: (() => void) | null = null;
        const abortPromise = signal
            ? new Promise<never>((_, reject) => {
                  onAbort = () => {
                      tileClient.destroy();
                      reject(new DOMException('Dataset load aborted', 'AbortError'));
                  };
                  if (signal.aborted) {
                      onAbort();
                  } else {
                      signal.addEventListener('abort', onAbort, { once: true });
                  }
              })
            : null;

        const openWork = async (): Promise<DatasetSession> => {
            const { header: archiveHeader, metadata } = await tileClient.getHeaderAndMetadata();
            const rawMeta: any = metadata || {};
            const parsedStatsRaw = rawMeta.stats
                ? typeof rawMeta.stats === 'string'
                    ? JSON.parse(rawMeta.stats)
                    : rawMeta.stats
                : undefined;

            let preset: DeepgraphPreset | undefined;
            let presetErr: unknown;
            let hasPresetErr = false;
            try {
                preset =
                    typeof presetInput === 'function' ? presetInput(rawMeta, source) : presetInput;
            } catch (e) {
                presetErr = e;
                hasPresetErr = true;
            }

            const inspected = await tileClient.inspectMetadataInWorker(rawMeta, parsedStatsRaw, {
                headerMaxZoom: archiveHeader.maxZoom,
                presetName: preset?.name,
                fallbackStats: preset?.fallbackStats,
                fallbackRootBounds: preset?.fallbackRootBounds,
                discretePatternSource: preset?.discreteCategoryPattern?.source,
                discretePatternFlags: preset?.discreteCategoryPattern?.flags,
                presetKeepColumns: preset?.keepColumns ? Array.from(preset.keepColumns) : undefined,
                explicitKeepColumns: explicitKeepColumns
                    ? Array.from(explicitKeepColumns)
                    : undefined,
            });
            if (hasPresetErr) throw presetErr;

            const { isLegacyV00, v02Catalog, sessionData: sd } = inspected;
            if (isLegacyV00) {
                console.warn('[ArrowTiles] Legacy v0.0 archive compatibility mode.');
            }

            const schemaBuffer = inspected.schemaBuffer
                ? new Uint8Array(inspected.schemaBuffer)
                : null;
            const categories = sd.categories;

            if (v02Catalog) {
                if (v02Catalog.skippedLanes.length > 0) {
                    console.warn(
                        `[ArrowTiles] Skipping ${v02Catalog.skippedLanes.length} unknown v0.2 lane(s): ${v02Catalog.skippedLanes
                            .map((l) => `#${l.index} '${l.name}' (kind='${l.kind}')`)
                            .join(', ')}`
                    );
                }
                tileClient.configureV02Lanes({
                    lanes: v02Catalog.lanes,
                    columnToLane: v02Catalog.columnToLane,
                    placeLaneIndex: v02Catalog.placeLaneIndex,
                    rowIdLaneIndex: v02Catalog.rowIdLaneIndex,
                    groupsColumnToLane: v02Catalog.groupsColumnToLane,
                    count1AreaMatch: v02Catalog.count1AreaMatch,
                    mode2AreaMatches: v02Catalog.mode2AreaMatches,
                    mode0SplitAreaMatches: v02Catalog.mode0SplitAreaMatches,
                    mode0PlainAreaMatches: v02Catalog.mode0PlainAreaMatches,
                    archiveMaxZoom: sd.archiveMaxZoom,
                    rootBounds: sd.rootBounds,
                });
            } else {
                tileClient.configureArchive(
                    schemaBuffer,
                    sd.archiveMaxZoom,
                    sd.rootBounds,
                    isLegacyV00
                );
            }

            if (onDictionariesLoaded) {
                tileClient.onDictionariesLoaded = (dicts) => {
                    let changed = false;
                    for (const [col, list] of Object.entries(dicts)) {
                        const cur = categories[col];
                        if (!cur) {
                            categories[col] = [...list];
                            changed = true;
                        } else {
                            for (const v of list) {
                                if (cur.length < 512 && !cur.includes(v)) {
                                    cur.push(v);
                                    changed = true;
                                }
                            }
                        }
                    }
                    if (changed) {
                        tileClient.setCategoryColumns(categories);
                        onDictionariesLoaded(categories);
                    }
                };
            }
            if (onTileUnloaded) {
                tileClient.onTileUnloaded = onTileUnloaded;
            }
            if (onError) {
                tileClient.onError = onError;
            }

            tileClient.setCategoryColumns(categories);
            tileClient.setColOrigins(sd.colOrigins);

            const { embeddedView, colOrigins, keepColumns, ...summaryBase } = sd;
            const summary: DatasetMetadataSummary = {
                ...summaryBase,
                isLegacyV00,
                categories,
                rawMetadata: rawMeta,
            };

            return new DatasetSession(
                tileClient,
                summary,
                embeddedView,
                colOrigins,
                keepColumns,
                preset,
                v02Catalog
            );
        };

        try {
            if (abortPromise) {
                const workPromise = openWork();
                void workPromise.catch(() => {
                    // Suppress late rejection after abort already destroyed tileClient
                });
                return await Promise.race([workPromise, abortPromise]);
            }
            return await openWork();
        } catch (err) {
            tileClient.destroy();
            throw err;
        } finally {
            if (signal && onAbort) {
                signal.removeEventListener('abort', onAbort);
            }
        }
    }

    public get archiveMaxZoom(): number {
        return this.tileClient.archiveMaxZoom;
    }

    public get currentMaxZ(): number {
        return this.tileClient.currentMaxZ;
    }

    public get cacheChanged(): boolean {
        return this.tileClient.cacheChanged;
    }

    public set cacheChanged(val: boolean) {
        this.tileClient.cacheChanged = val;
    }

    public setRequestedColumns(
        cols: string[],
        resetExhaustedFailures: ReadonlyArray<string> | boolean = false
    ): void {
        this.tileClient.setRequestedColumns(cols, resetExhaustedFailures);
    }

    public resetFailedColumns(cols?: ReadonlyArray<string>): void {
        this.tileClient.resetFailedColumns(cols);
    }

    public getLastColumnLoadError(cols: ReadonlyArray<string>): Error {
        return this.tileClient.getLastColumnLoadError(cols);
    }

    public setRetainRowIds(enabled: boolean): void {
        this.tileClient.setRetainRowIds(enabled);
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
        return this.tileClient.setRowIdFilter(ids, probeRowIds);
    }

    public setEgoRowIdFilter(
        egoIds: BigUint64Array | null
    ): Promise<{ masks: Map<string, ArrayBuffer[]>; hasEffectiveMask: boolean }> {
        return this.tileClient.setEgoRowIdFilter(egoIds);
    }

    public probeRowIdsInFilter(probeRowIds: BigUint64Array): Promise<Uint8Array | null> {
        return this.tileClient.probeRowIdsInActiveFilter(probeRowIds);
    }

    public queryLoadedSpatialSelection(
        spec: {
            rect?: { minX: number; maxX: number; minY: number; maxY: number } | null;
            lasso?: ReadonlyArray<readonly [number, number]> | null;
            effectiveFlipY: boolean;
        },
        maxCount?: number
    ): Promise<{
        rowIds: number[];
        rowIdsBigInt: bigint[];
        totalMatched: number;
        truncated: boolean;
    }> {
        return this.tileClient.queryLoadedSpatialSelection(
            {
                rect: spec.rect,
                lasso: spec.lasso,
                dataBounds: this.summary.dataBounds,
                rootBounds: this.summary.rootBounds,
                effectiveFlipY: spec.effectiveFlipY,
            },
            maxCount
        );
    }

    public releaseTileCpuBuffers(tile: TileData): void {
        this.tileClient.releaseTileCpuBuffers(tile);
    }

    public getCpuMemoryStats() {
        return this.tileClient.getCpuMemoryStats();
    }

    public async decodeTileRow(
        z: number,
        x: number,
        y: number,
        rowIndex: number,
        categories: Record<string, string[]>,
        signal?: AbortSignal,
        options?: {
            mode?: 'hover' | 'full';
            columns?: ReadonlyArray<string> | 'all';
            fallbackXY?: { xU16: number; yU16: number };
        }
    ): Promise<DecodedTileRow | null> {
        return this.tileClient.decodeTileRow(z, x, y, rowIndex, categories, signal, options);
    }

    public getVisibleTiles(
        frustumBox: BoundingBox,
        targetZ: number,
        flipY: boolean,
        isSpatialX: boolean,
        isSpatialY: boolean
    ): TileData[] {
        return this.tileClient.getVisibleTiles(
            frustumBox,
            targetZ,
            flipY,
            isSpatialX,
            isSpatialY
        );
    }

    public enforceCacheLimits(): number {
        return this.tileClient.enforceCacheLimits();
    }

    public get hasPendingColumnAppends(): boolean {
        return this.tileClient.hasPendingColumnAppends;
    }

    public get hasInflightColumnAppends(): boolean {
        return this.tileClient.hasInflightColumnAppends;
    }

    public dropEvictedTileColumn(tileKey: string, colName: string): void {
        this.tileClient.dropEvictedTileColumn(tileKey, colName);
    }

    public get hasPendingAreaWork(): boolean {
        return this.tileClient.hasPendingAreaWork;
    }

    public get isViewportDepthComplete(): boolean {
        return this.tileClient.isViewportDepthComplete;
    }

    public get isAreaResolvedBoundsStale(): boolean {
        return this.tileClient.isAreaResolvedBoundsStale;
    }

    public get activeAreaPairKey(): string {
        return this.tileClient.activeAreaPairKey;
    }

    public get hasExhaustedAreaFailureForActivePair(): boolean {
        return this.tileClient.hasExhaustedAreaFailureForActivePair;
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
        return this.tileClient.resolveExpectedAreaPairKey(params);
    }

    public hasExhaustedAreaFailureForExpectedPair(expectedPairKey: string): boolean {
        return this.tileClient.hasExhaustedAreaFailureForExpectedPair(expectedPairKey);
    }

    public get isAreaBoundsPending(): boolean {
        return this.tileClient.isAreaBoundsPending;
    }

    public get hasAnyAreaGrids(): boolean {
        return this.tileClient.hasAnyAreaGrids;
    }

    public getMode2AreaMatch(colorField: string): Mode2AreaGridMatch | null {
        return this.tileClient.getMode2AreaMatch(colorField);
    }

    public getMode0SplitAreaMatch(
        sizeField: string,
        reqPow10?: number,
        colorField = ''
    ): Mode0SplitAreaGridMatch | null {
        return this.tileClient.getMode0SplitAreaMatch(sizeField, reqPow10, colorField);
    }

    public setAreaDataListener(
        cb: ((data: ResolvedMode2AreaData | null) => void) | null
    ): void {
        this.tileClient.onAreaDataUpdated = cb;
    }

    public syncMode2AreaGrids(spec: Mode2AreaSyncSpec | Mode0AreaSyncSpec | null): void {
        this.tileClient.syncMode2AreaGrids(spec);
    }

    public clearMode2AreaActiveResult(): void {
        this.tileClient.clearMode2AreaActiveResult();
    }

    public getCategoryCounts(
        field: string,
        fallbackCategories?: ReadonlyArray<string>
    ): Promise<CategoryCountsSummary | null> {
        const cats = this.summary.categories[field] ?? fallbackCategories;
        if (!cats || cats.length === 0) return Promise.resolve(null);
        const st = this.summary.stats[field];
        const totalCounts =
            st && st.type === 'categorical' && Array.isArray(st.counts) ? [...st.counts] : null;
        const totalNullCount =
            st && typeof st.null_count === 'number' ? st.null_count : null;
        return this.tileClient.queryCategoryCounts(field, cats, totalCounts, totalNullCount);
    }

    public getFetchTelemetry(): {
        net: number[];
        worker: number[];
        coldBootMs: number;
        p95: number;
        sloBudgetMs: number;
        isSloViolated: boolean;
    } | null {
        return this.tileClient.fetchTelemetry ?? null;
    }

    public destroy(): void {
        this.tileClient.destroy();
    }
}
