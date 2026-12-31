import {
    cloneOpticalTone,
    cloneZoomReveal,
    DEFAULT_MAX_DISC_PIXELS,
    formatColorHexCss,
    normalizeMaxDiscPixels,
    parseColorHex24,
    resolveEffectiveSampleGain,
    srgbRelativeLuminance,
    type AnyColorScaleName,
    type TileGpuStore,
} from '../core/TileGpuStore.ts';
import type { DatasetSession } from './DatasetSession.ts';
import type {
    AggregationStrategy,
    ColorChannelEncoding,
    DeepgraphEncoding,
    DeepgraphPreset,
    OpticalToneMapping,
    PointShape,
    RenderPipelineMode,
    ViewOptionsPatch,
    ViewStateSnapshot,
    ZoomRevealSpec,
} from './types.ts';

function normalizeSpatialField(
    raw: string | null | undefined,
    defaultSpatial: 'x_u16' | 'y_u16'
): string | null {
    if (
        raw === null ||
        raw === undefined ||
        raw === '' ||
        raw === defaultSpatial ||
        raw === '$spatial_x' ||
        raw === '$spatial_y'
    ) {
        return null;
    }
    return raw;
}

const AUTO_DOMAIN_COLOR_SNAPSHOTS = new WeakMap<
    object,
    { field: string; domain: [number, number] }
>();

function hasClassicModeEncoding(
    enc: DeepgraphEncoding | ViewOptionsPatch | undefined
): boolean {
    if (!enc) return false;
    if (enc.pipeline === 'cartesian') return true;
    if (enc.aggregation !== undefined) return true;
    if ('size' in enc && enc.size !== undefined && enc.size !== null) return true;
    if ('sizeField' in enc && Boolean(enc.sizeField)) return true;
    if (enc.pointShape === 'disc') return true;
    if (enc.maxDiscPixels !== undefined) return true;
    if (enc.pointOpacity !== undefined && enc.pointOpacity !== 'auto') return true;
    if (enc.smoothingKernel !== undefined) return true;
    if (enc.zoomBalance !== undefined) return true;
    return false;
}

function prefersPointsAggregation(
    enc: DeepgraphEncoding | ViewOptionsPatch | undefined
): boolean {
    if (!enc) return false;
    if (enc.pointShape === 'disc') return true;
    if (enc.maxDiscPixels !== undefined) return true;
    if (enc.pointOpacity !== undefined && enc.pointOpacity !== 'auto') return true;
    if ('size' in enc && enc.size !== undefined && enc.size !== null) return true;
    if ('sizeField' in enc && Boolean(enc.sizeField)) return true;
    if (enc.zoomBalance !== undefined) return true;
    return false;
}

export interface FormatColorBoundOptions {
    fieldType?: string;
    domainSpan?: number;
}

function formatTemporalBoundUtc(
    val: number,
    fieldType: string,
    domainSpan?: number
): string | null {
    if (!Number.isFinite(val) || Math.abs(val) > 8.64e15) return null;
    const isDate32 = fieldType === 'date32';
    const ms = isDate32 ? Math.round(val / 86_400_000) * 86_400_000 : Math.round(val);
    const d = new Date(ms);
    if (Number.isNaN(d.getTime())) return null;
    const iso = d.toISOString();
    const tIdx = iso.indexOf('T');
    if (tIdx < 0) return null;
    const datePart = iso.slice(0, tIdx);
    if (isDate32) return datePart;

    const span =
        domainSpan !== undefined && Number.isFinite(domainSpan) && domainSpan > 0
            ? domainSpan
            : 0;
    if (span >= 2 * 86_400_000 || (span === 0 && ms % 86_400_000 === 0)) {
        return datePart;
    }
    const timePart = iso.slice(tIdx + 1, -1);
    if (span >= 60_000 || (span === 0 && ms % 60_000 === 0)) {
        return `${datePart} ${timePart.slice(0, 5)}`;
    }
    if (span >= 1_000 || (span === 0 && ms % 1_000 === 0)) {
        return `${datePart} ${timePart.slice(0, 8)}`;
    }
    return `${datePart} ${timePart}`;
}

export function formatColorBoundValue(val: number, options?: FormatColorBoundOptions): string {
    if (!Number.isFinite(val)) return String(val);
    const ft = options?.fieldType;
    if (ft === 'date32' || ft === 'date64' || ft === 'timestamp') {
        const formatted = formatTemporalBoundUtc(val, ft, options?.domainSpan);
        if (formatted !== null) return formatted;
    }
    if (val === 0) return '0';
    const span =
        options?.domainSpan !== undefined &&
        Number.isFinite(options.domainSpan) &&
        options.domainSpan > 0
            ? options.domainSpan
            : 0;
    const abs = Math.abs(val);
    const rounded = Math.round(val);
    const intSnapTol = Math.min(1e-9 * Math.abs(rounded), span > 0 ? 1e-3 * span : Infinity);
    if (rounded !== 0 && Math.abs(val - rounded) <= intSnapTol) {
        return String(rounded);
    }
    if (abs >= 1000) {
        const dec =
            span > 0 && span < 1
                ? Math.min(8, Math.max(1, Math.ceil(-Math.log10(span)) + 1))
                : 1;
        return String(Number(val.toFixed(dec)));
    }
    if (abs >= 1) {
        const dec =
            span > 0 && span < 0.1
                ? Math.min(8, Math.max(2, Math.ceil(-Math.log10(span)) + 1))
                : 2;
        return String(Number(val.toFixed(dec)));
    }
    const sig =
        span > 0 && span < abs
            ? Math.min(8, Math.max(3, Math.ceil(Math.log10(abs / span)) + 2))
            : 3;
    if (abs >= 1e-7) {
        const exp = Math.floor(Math.log10(abs));
        const dec = Math.min(14, Math.max(0, sig - 1 - exp));
        return val
            .toFixed(dec)
            .replace(/(\.\d*?[1-9])0+$/, '$1')
            .replace(/\.0+$/, '');
    }
    return val
        .toExponential(sig - 1)
        .replace(/(\.\d*?[1-9])0+(e[+-]?\d+)$/i, '$1$2')
        .replace(/\.0+(e[+-]?\d+)$/i, '$1')
        .replace(/e\+/i, 'e');
}

export class ViewState {
    private pipeline: RenderPipelineMode = 'cartesian';
    private detailOffset = 2;
    private aggregation: AggregationStrategy = 'mean_field';

    // `null` = archive spatial position (`x_u16` / `y_u16` internally)
    private xField: string | null = null;
    private yField: string | null = null;
    private xTransform: 'literal' | 'linear' = 'linear';
    private yTransform: 'literal' | 'linear' = 'linear';
    private customXDomain?: [number, number];
    private customYDomain?: [number, number];
    private customXRange?: [number, number];
    private customYRange?: [number, number];

    private colorField = '';
    private colorMin = 0.0;
    private colorMax = 100.0;
    private colorScale: AnyColorScaleName = 'viridis';
    private invertScale = false;
    private pointShape: PointShape = 'soft';
    private maxDiscPixels: number | null = DEFAULT_MAX_DISC_PIXELS;
    private lightBackground = false;
    private backgroundColorHex: number | null = null;
    private smoothingKernel = 1;
    private sizeField = '';
    private sizeMin = 0.0;
    private sizeMax = 100.0;
    private sizeRange: [number, number] = [0.5, 3.0];
    private sizeZoomReveal: ZoomRevealSpec | null = null;
    private flipY = false;
    private pointSize = 1.0;
    private zoomBalance = 0.22;
    private pointOpacity: 'auto' | number = 'auto';
    private exposure: 'auto' | number = 'auto';
    private opticalTone: OpticalToneMapping | null = null;
    private autoDefaultDensityLook = false;
    private hasUserColorDomain = false;
    private isSessionRandomPriority = false;
    private boundSession: DatasetSession | null = null;
    private lastKnownStats: Record<string, { type?: string; min?: number; max?: number }> = {};
    private lastKnownCategories: Record<string, string[]> = {};

    constructor(initialDetailOffset = 2) {
        this.detailOffset = initialDetailOffset;
    }

    /** Single canonical flipY truth across all pipelines. */
    public get effectiveFlipY(): boolean {
        return this.flipY;
    }

    public get isSpatialX(): boolean {
        return this.xField === null || this.xField === 'x_u16' || this.xField === 'y_u16';
    }

    public get isSpatialY(): boolean {
        return this.yField === null || this.yField === 'y_u16' || this.yField === 'x_u16';
    }

    public get hasCustomWorldScale(): boolean {
        return (
            (!this.isSpatialX &&
                (this.xTransform === 'literal' || this.customXRange !== undefined)) ||
            (!this.isSpatialY &&
                (this.yTransform === 'literal' || this.customYRange !== undefined))
        );
    }

    public get currentDetailOffset(): number {
        return this.detailOffset;
    }

    public get isAutoDefaultDensityLook(): boolean {
        return this.autoDefaultDensityLook;
    }

    private getActiveStatsMap(): Record<string, { type?: string; min?: number; max?: number }> {
        return (
            (this.boundSession?.summary.stats as
                | Record<string, { type?: string; min?: number; max?: number }>
                | undefined) ?? this.lastKnownStats
        );
    }

    private getActiveCategoriesMap(): Record<string, string[]> {
        return this.boundSession?.summary.categories ?? this.lastKnownCategories;
    }

    public isAutoPercentileColorEligible(): boolean {
        if (!this.autoDefaultDensityLook || this.hasUserColorDomain) return false;
        const cf = this.colorField;
        if (!cf || cf === 'x_u16' || cf === 'y_u16') return false;
        const cats = this.getActiveCategoriesMap();
        if (cats[cf]?.length) return false;
        const stats = this.getActiveStatsMap();
        const cStat = stats[cf];
        if (
            !cStat ||
            cStat.type === 'categorical' ||
            !Number.isFinite(cStat.min) ||
            !Number.isFinite(cStat.max)
        ) {
            return false;
        }
        if (this.pipeline !== 'optical') return false;
        const fm = this.opticalTone?.fluxModel;
        if (!fm) return false;
        const pow10 = Number.isFinite(fm.pow10) ? fm.pow10! : 0.0;
        if (pow10 === 0 && this.sizeField) {
            if (cats[this.sizeField]?.length) return false;
            const sStat = stats[this.sizeField];
            if (
                sStat &&
                sStat.type !== 'categorical' &&
                Number.isFinite(sStat.min) &&
                sStat.min! < 0
            ) {
                return false;
            }
        }
        const effGain = resolveEffectiveSampleGain(
            pow10,
            fm.sampleGain,
            this.isSessionRandomPriority
        );
        return effGain !== false;
    }

    public needsTopTileColorQuantiles(session: DatasetSession = this.boundSession!): boolean {
        if (!session || !this.isAutoPercentileColorEligible()) return false;
        return typeof session.hasTopTileQuantiles === 'function'
            ? !session.hasTopTileQuantiles(this.colorField)
            : false;
    }

    public syncAutoColorDomain(): boolean {
        if (!this.autoDefaultDensityLook || this.hasUserColorDomain) return false;
        const cf = this.colorField;
        if (!cf || cf === 'x_u16' || cf === 'y_u16') return false;
        const cats = this.getActiveCategoriesMap();
        if (cats[cf]?.length) return false;
        const stats = this.getActiveStatsMap();
        const cStat = stats[cf];
        if (
            !cStat ||
            cStat.type === 'categorical' ||
            !Number.isFinite(cStat.min) ||
            !Number.isFinite(cStat.max)
        ) {
            return false;
        }

        let targetMin = cStat.min!;
        let targetMax = cStat.max!;
        if (this.isAutoPercentileColorEligible()) {
            const q = this.boundSession?.getTopTileQuantiles?.(cf);
            if (q && Number.isFinite(q[0]) && Number.isFinite(q[1]) && q[1] > q[0]) {
                targetMin = q[0];
                targetMax = q[1];
            }
        }

        if (this.colorMin !== targetMin || this.colorMax !== targetMax) {
            this.colorMin = targetMin;
            this.colorMax = targetMax;
            return true;
        }
        return false;
    }

    public initFromSession(
        session: DatasetSession,
        preset?: DeepgraphPreset,
        encodingOverride?: DeepgraphEncoding
    ): void {
        const { summary, embeddedView } = session;
        const schemaFields = summary.schemaFields;
        const hasPayloadCols = schemaFields.length > 0;
        const defaultField = hasPayloadCols ? schemaFields[0] : '';

        const rawPrio = (summary.rawMetadata as Record<string, any> | undefined)?.priority;
        const isRandomPriority =
            typeof (session as any).isRandomPriority === 'boolean'
                ? Boolean(session.isRandomPriority)
                : Boolean(rawPrio && typeof rawPrio === 'object' && rawPrio.kind === 'random');
        const hasAnyAreaGrids = Boolean((session as any).hasAnyAreaGrids);
        const hasPresetModeOverride =
            preset?.renderPipeline !== undefined ||
            preset?.defaultEncoding?.pipeline !== undefined ||
            preset?.defaultEncoding?.opticalTone !== undefined ||
            hasClassicModeEncoding(preset?.defaultEncoding);
        const hasUserModeOverride =
            encodingOverride?.pipeline !== undefined ||
            encodingOverride?.opticalTone === null ||
            hasClassicModeEncoding(encodingOverride);
        const wouldAutoDensityWithoutUser =
            hasAnyAreaGrids && isRandomPriority && !hasPresetModeOverride;

        this.boundSession = session;
        this.lastKnownStats = summary.stats as Record<
            string,
            { type?: string; min?: number; max?: number }
        >;
        this.lastKnownCategories = summary.categories;
        this.isSessionRandomPriority = isRandomPriority;
        this.autoDefaultDensityLook = wouldAutoDensityWithoutUser && !hasUserModeOverride;

        this.pipeline = this.autoDefaultDensityLook
            ? 'optical'
            : (preset?.renderPipeline ?? 'cartesian');
        this.xField = normalizeSpatialField(embeddedView.xField, 'x_u16');
        this.yField = normalizeSpatialField(embeddedView.yField, 'y_u16');
        this.xTransform = 'linear';
        this.yTransform = 'linear';
        this.customXDomain = undefined;
        this.customYDomain = undefined;
        this.customXRange = undefined;
        this.customYRange = undefined;

        const statNum = (f: string, k: 'min' | 'max'): number | undefined => {
            const s = summary.stats[f];
            return s && s.type !== 'categorical' && Number.isFinite(s[k]) ? s[k] : undefined;
        };
        const rawEmbeddedColor = embeddedView.colorField || '';
        const initialColorField =
            !hasPayloadCols && (rawEmbeddedColor === 'x_u16' || rawEmbeddedColor === 'y_u16')
                ? ''
                : rawEmbeddedColor || defaultField;
        const rawEmbeddedSize = embeddedView.sizeField || '';
        const initialSizeField =
            !hasPayloadCols && (rawEmbeddedSize === 'x_u16' || rawEmbeddedSize === 'y_u16')
                ? ''
                : rawEmbeddedSize || defaultField;
        const cMinStat = initialColorField ? statNum(initialColorField, 'min') : undefined;
        const cMaxStat = initialColorField ? statNum(initialColorField, 'max') : undefined;

        this.colorField = initialColorField;
        this.colorMin = initialColorField ? (embeddedView.colorMin ?? cMinStat ?? 0.0) : 0.0;
        this.colorMax = initialColorField ? (embeddedView.colorMax ?? cMaxStat ?? 100.0) : 0.0;
        if (this.autoDefaultDensityLook && initialColorField) {
            if (
                embeddedView.colorMin !== undefined &&
                embeddedView.colorMax !== undefined &&
                cMinStat !== undefined &&
                cMaxStat !== undefined
            ) {
                const tol = 1e-6 * Math.max(1.0, Math.abs(cMinStat), Math.abs(cMaxStat));
                const matchesStats =
                    Math.abs(embeddedView.colorMin - cMinStat) <= tol &&
                    Math.abs(embeddedView.colorMax - cMaxStat) <= tol;
                this.hasUserColorDomain = !matchesStats;
            } else {
                this.hasUserColorDomain =
                    embeddedView.colorMin !== undefined || embeddedView.colorMax !== undefined;
            }
        } else {
            this.hasUserColorDomain = false;
        }
        this.colorScale = embeddedView.colorScale || 'viridis';
        this.invertScale = false;
        this.pointShape = 'soft';
        this.maxDiscPixels = DEFAULT_MAX_DISC_PIXELS;
        this.lightBackground = false;
        this.backgroundColorHex = null;
        this.smoothingKernel = 1;
        this.sizeField = this.autoDefaultDensityLook ? '' : initialSizeField;
        this.sizeMin = embeddedView.sizeMin ?? statNum(initialSizeField, 'min') ?? 0.0;
        this.sizeMax = embeddedView.sizeMax ?? statNum(initialSizeField, 'max') ?? 100.0;
        this.sizeRange = [0.5, 3.0];
        this.sizeZoomReveal = null;
        this.pointSize = 1.0;
        this.zoomBalance = 0.22;
        this.pointOpacity = 'auto';
        this.exposure = 'auto';
        this.opticalTone = this.autoDefaultDensityLook ? { fluxModel: {} } : null;
        this.flipY = summary.isLegacyV00;

        // Precedence: `options.encoding` > `preset.defaultEncoding` > archive `metadata.view` > `stats`
        if (preset?.defaultEncoding) {
            this.applyEncoding(preset.defaultEncoding, summary.stats, summary.categories, true);
        }

        if (preset?.defaultEncoding?.aggregation === undefined) {
            const isInitialCategorical = Boolean(summary.categories[this.colorField]);
            this.aggregation = isInitialCategorical ? 'points' : 'mean_field';
            if (
                wouldAutoDensityWithoutUser &&
                hasUserModeOverride &&
                encodingOverride?.aggregation === undefined &&
                encodingOverride?.pipeline !== 'optical' &&
                encodingOverride?.opticalTone === undefined
            ) {
                if (
                    encodingOverride?.smoothingKernel !== undefined &&
                    encodingOverride.pointShape !== 'disc'
                ) {
                    this.aggregation = 'mean_field';
                } else if (prefersPointsAggregation(encodingOverride)) {
                    this.aggregation = 'points';
                }
            }
        }

        if (encodingOverride) {
            this.applyEncoding(encodingOverride, summary.stats, summary.categories, true);
        }
        this.syncAutoColorDomain();
    }

    private applyCommonOpts(
        o: Partial<
            Pick<
                DeepgraphEncoding,
                | 'flipY'
                | 'pointShape'
                | 'maxDiscPixels'
                | 'backgroundColor'
                | 'lightBackground'
                | 'smoothingKernel'
                | 'pointSize'
                | 'zoomBalance'
                | 'pointOpacity'
                | 'exposure'
                | 'opticalTone'
            >
        >
    ): void {
        if (o.flipY !== undefined) this.flipY = o.flipY;
        if (o.pointShape === 'disc' || o.pointShape === 'soft') this.pointShape = o.pointShape;
        if (o.maxDiscPixels !== undefined) {
            this.maxDiscPixels = normalizeMaxDiscPixels(o.maxDiscPixels);
        }
        if (o.backgroundColor !== undefined) {
            this.backgroundColorHex = parseColorHex24(o.backgroundColor);
            if (o.lightBackground === undefined) {
                this.lightBackground =
                    this.backgroundColorHex !== null
                        ? srgbRelativeLuminance(this.backgroundColorHex) > 0.42
                        : false;
            }
        }
        if (o.lightBackground !== undefined) this.lightBackground = o.lightBackground;
        if (o.smoothingKernel !== undefined) this.smoothingKernel = o.smoothingKernel;
        if (o.pointSize !== undefined && Number.isFinite(o.pointSize)) {
            this.pointSize = Math.max(0.1, o.pointSize);
        }
        if (o.zoomBalance !== undefined && Number.isFinite(o.zoomBalance)) {
            this.zoomBalance = Math.max(0.0, Math.min(1.0, o.zoomBalance));
        }
        if (o.pointOpacity !== undefined) {
            this.pointOpacity =
                o.pointOpacity === 'auto'
                    ? 'auto'
                    : Math.max(0.004, Math.min(1.0, o.pointOpacity));
        }
        if (o.exposure !== undefined) {
            this.exposure =
                o.exposure === 'auto' ? 'auto' : Math.max(0.05, Math.min(16.0, o.exposure));
        }
        if (o.opticalTone !== undefined) {
            this.opticalTone = cloneOpticalTone(o.opticalTone);
        }
    }

    public applyEncoding(
        encoding: DeepgraphEncoding,
        stats?: Record<string, { type?: string; min?: number; max?: number }>,
        categories?: Record<string, string[]>,
        isInitialOverride = false
    ): void {
        if (stats) this.lastKnownStats = stats;
        if (categories) this.lastKnownCategories = categories;
        const effStats = stats ?? this.getActiveStatsMap();
        const effCategories = categories ?? this.getActiveCategoriesMap();

        if (encoding.pipeline !== undefined) {
            this.pipeline = encoding.pipeline;
        }
        const applyAxis = (
            spec: DeepgraphEncoding['x'],
            def: 'x_u16' | 'y_u16',
            curF: string | null,
            curT: 'literal' | 'linear',
            curD: [number, number] | undefined,
            curR: [number, number] | undefined
        ): [
            string | null,
            'literal' | 'linear',
            [number, number] | undefined,
            [number, number] | undefined,
        ] => {
            if (spec === null || typeof spec === 'string') {
                const next = normalizeSpatialField(spec, def);
                const clr = next !== curF || spec === null;
                return [next, 'linear', clr ? undefined : curD, clr ? undefined : curR];
            }
            const next =
                spec!.field === undefined ? curF : normalizeSpatialField(spec!.field, def);
            const chg = next !== curF;
            return [
                next,
                spec!.transform !== undefined ? spec!.transform : curT,
                spec!.domain !== undefined
                    ? [spec!.domain[0], spec!.domain[1]]
                    : chg
                      ? undefined
                      : curD,
                spec!.range !== undefined
                    ? [spec!.range[0], spec!.range[1]]
                    : chg
                      ? undefined
                      : curR,
            ];
        };
        if (encoding.x !== undefined) {
            [this.xField, this.xTransform, this.customXDomain, this.customXRange] = applyAxis(
                encoding.x,
                'x_u16',
                this.xField,
                this.xTransform,
                this.customXDomain,
                this.customXRange
            );
        }
        if (encoding.y !== undefined) {
            [this.yField, this.yTransform, this.customYDomain, this.customYRange] = applyAxis(
                encoding.y,
                'y_u16',
                this.yField,
                this.yTransform,
                this.customYDomain,
                this.customYRange
            );
        }

        const statBounds = (f: string): [number, number] | null => {
            const st = effStats?.[f];
            return st &&
                st.type !== 'categorical' &&
                Number.isFinite(st.min) &&
                Number.isFinite(st.max)
                ? [st.min!, st.max!]
                : null;
        };

        if (encoding.color !== undefined) {
            const c = encoding.color;
            if (c === null) {
                this.colorField = '';
                this.hasUserColorDomain = false;
            } else {
                const obj = typeof c === 'string' ? null : c;
                const nextF = typeof c === 'string' ? c : c.field;
                const chg = nextF !== this.colorField;
                const prevMin = this.colorMin;
                const prevMax = this.colorMax;
                const wasUserDomain = this.hasUserColorDomain;
                this.colorField = nextF;
                if (obj?.scale !== undefined) {
                    this.colorScale = Array.isArray(obj.scale) ? [...obj.scale] : obj.scale;
                }
                if (obj?.invert !== undefined) this.invertScale = obj.invert;
                if (!nextF) {
                    this.hasUserColorDomain = false;
                } else if (obj?.domain) {
                    [this.colorMin, this.colorMax] = obj.domain;
                    const autoSnap = AUTO_DOMAIN_COLOR_SNAPSHOTS.get(obj);
                    const isUnmodifiedAutoSnapshot =
                        autoSnap !== undefined &&
                        autoSnap.field === nextF &&
                        autoSnap.domain[0] === obj.domain[0] &&
                        autoSnap.domain[1] === obj.domain[1];
                    const isClonedIdempotentSnapshot =
                        !wasUserDomain &&
                        !chg &&
                        !isInitialOverride &&
                        obj.domain[0] === prevMin &&
                        obj.domain[1] === prevMax &&
                        'pipeline' in encoding &&
                        'pointShape' in encoding &&
                        'zoomBalance' in encoding &&
                        'smoothingKernel' in encoding;
                    if (isUnmodifiedAutoSnapshot) {
                        this.hasUserColorDomain = false;
                    } else if (!isClonedIdempotentSnapshot) {
                        this.hasUserColorDomain = true;
                    }
                } else if (
                    !obj ||
                    chg ||
                    (obj !== null && 'domain' in obj && obj.domain === undefined)
                ) {
                    this.hasUserColorDomain = false;
                    const b = statBounds(nextF);
                    if (b) [this.colorMin, this.colorMax] = b;
                }
            }
            if (
                encoding.aggregation === undefined &&
                effCategories?.[this.colorField] &&
                this.aggregation === 'mean_field'
            ) {
                this.aggregation = 'points';
            }
        }

        if (encoding.size !== undefined) {
            const s = encoding.size;
            if (s === null) {
                this.sizeField = '';
                this.sizeZoomReveal = null;
            } else {
                const obj = typeof s === 'string' ? null : s;
                const nextF = typeof s === 'string' ? s : s.field;
                const chg = nextF !== this.sizeField;
                this.sizeField = nextF;
                if (obj?.domain) [this.sizeMin, this.sizeMax] = obj.domain;
                else if (!obj || chg) {
                    const b = statBounds(nextF);
                    if (b) [this.sizeMin, this.sizeMax] = b;
                }
                if (obj?.range) this.sizeRange = [obj.range[0], obj.range[1]];
                if (obj?.zoomReveal !== undefined) {
                    this.sizeZoomReveal = cloneZoomReveal(obj.zoomReveal);
                } else if (chg) {
                    this.sizeZoomReveal = null;
                }
            }
        }

        if (encoding.aggregation !== undefined) {
            this.aggregation = encoding.aggregation;
            if (encoding.pipeline === undefined && this.pipeline === 'optical') {
                this.pipeline = 'cartesian';
            }
        } else if (
            encoding.pointShape === 'disc' &&
            encoding.smoothingKernel === undefined
        ) {
            this.aggregation = 'points';
        }
        if (
            this.autoDefaultDensityLook &&
            this.pipeline === 'optical' &&
            encoding.pipeline === undefined &&
            encoding.opticalTone === undefined &&
            hasClassicModeEncoding(encoding)
        ) {
            this.pipeline = 'cartesian';
            if (encoding.aggregation === undefined) {
                if (
                    encoding.smoothingKernel !== undefined &&
                    encoding.pointShape !== 'disc'
                ) {
                    this.aggregation = 'mean_field';
                } else if (prefersPointsAggregation(encoding)) {
                    this.aggregation = 'points';
                }
            }
        }
        this.applyCommonOpts(encoding);
        this.syncAutoColorDomain();
    }

    public patch(patch: ViewOptionsPatch): void {
        if (patch.pipeline !== undefined) this.pipeline = patch.pipeline;
        if (patch.detailOffset !== undefined) this.detailOffset = patch.detailOffset;
        if (patch.aggregation !== undefined) {
            this.aggregation = patch.aggregation;
        } else if (patch.pointShape === 'disc' && patch.smoothingKernel === undefined) {
            this.aggregation = 'points';
        }
        if (
            this.autoDefaultDensityLook &&
            this.pipeline === 'optical' &&
            patch.pipeline === undefined &&
            patch.opticalTone === undefined &&
            hasClassicModeEncoding(patch)
        ) {
            this.pipeline = 'cartesian';
            if (patch.aggregation === undefined) {
                if (patch.smoothingKernel !== undefined && patch.pointShape !== 'disc') {
                    this.aggregation = 'mean_field';
                } else if (prefersPointsAggregation(patch)) {
                    this.aggregation = 'points';
                }
            }
        }
        if (patch.xField !== undefined) {
            const nextX = normalizeSpatialField(patch.xField, 'x_u16');
            if (nextX !== this.xField) {
                this.customXDomain = undefined;
                this.customXRange = undefined;
            }
            this.xField = nextX;
        }
        if (patch.yField !== undefined) {
            const nextY = normalizeSpatialField(patch.yField, 'y_u16');
            if (nextY !== this.yField) {
                this.customYDomain = undefined;
                this.customYRange = undefined;
            }
            this.yField = nextY;
        }
        const colorFieldChanged =
            patch.colorField !== undefined && patch.colorField !== this.colorField;
        if (patch.colorField !== undefined) this.colorField = patch.colorField;
        const hasExplicitPatchColorBounds =
            patch.colorMin !== undefined || patch.colorMax !== undefined;
        if (patch.colorMin !== undefined) this.colorMin = patch.colorMin;
        if (patch.colorMax !== undefined) this.colorMax = patch.colorMax;
        if (hasExplicitPatchColorBounds) {
            this.hasUserColorDomain = true;
        } else if (colorFieldChanged) {
            this.hasUserColorDomain = false;
            if (this.autoDefaultDensityLook) {
                const st = this.getActiveStatsMap()[this.colorField];
                if (
                    st &&
                    st.type !== 'categorical' &&
                    Number.isFinite(st.min) &&
                    Number.isFinite(st.max)
                ) {
                    this.colorMin = st.min!;
                    this.colorMax = st.max!;
                }
            }
        }
        if (patch.colorScale !== undefined) {
            this.colorScale = Array.isArray(patch.colorScale)
                ? [...patch.colorScale]
                : patch.colorScale;
        }
        if (patch.invertScale !== undefined) this.invertScale = patch.invertScale;
        if (patch.sizeField !== undefined) this.sizeField = patch.sizeField;
        if (patch.sizeMin !== undefined) this.sizeMin = patch.sizeMin;
        if (patch.sizeMax !== undefined) this.sizeMax = patch.sizeMax;
        if (patch.sizeRange !== undefined) {
            this.sizeRange = [patch.sizeRange[0], patch.sizeRange[1]];
        }
        if (patch.sizeZoomReveal !== undefined) {
            this.sizeZoomReveal = cloneZoomReveal(patch.sizeZoomReveal);
        }
        this.applyCommonOpts(patch);
        this.syncAutoColorDomain();
    }

    public resolveAxisMapping(session: DatasetSession): {
        internalXField: string;
        internalYField: string;
        xDomain: [number, number];
        yDomain: [number, number];
        xRange: [number, number];
        yRange: [number, number];
        dataXSpan: [number, number];
        dataYSpan: [number, number];
    } {
        const rb = session.summary.rootBounds;
        const db = session.summary.dataBounds;
        const effFlip = this.effectiveFlipY;

        const internalXField = this.xField ?? 'x_u16';
        const internalYField = this.yField ?? 'y_u16';

        const defDom = (f: string): [number, number] => {
            if (f === 'x_u16' || f === 'y_u16') return [0, 1];
            const cats = session.summary.categories[f];
            if (cats && cats.length > 0) return [0, Math.max(1, cats.length - 1)];
            const st = session.summary.stats[f];
            return st &&
                st.type !== 'categorical' &&
                Number.isFinite(st.min) &&
                Number.isFinite(st.max)
                ? [st.min!, st.max!]
                : [0, 1];
        };

        const xDomain = this.customXDomain ?? defDom(internalXField);
        const yDomain = this.customYDomain ?? defDom(internalYField);

        const isSpatialX = internalXField === 'x_u16' || internalXField === 'y_u16';
        const isSpatialY = internalYField === 'y_u16' || internalYField === 'x_u16';

        const defaultXRange: [number, number] =
            !isSpatialX && this.xTransform === 'literal'
                ? [xDomain[0], xDomain[1]]
                : [rb.minX, rb.maxX];
        // Top-down v0.1 spatial `y_u16` has 0 = max_y (top) and 1 = min_y (bottom);
        // Cartesian data columns have domMin at bottom (minY) unless `flipY: true`.
        const defaultYRange: [number, number] = isSpatialY
            ? effFlip
                ? [rb.minY, rb.maxY]
                : [rb.maxY, rb.minY]
            : this.yTransform === 'literal'
              ? this.flipY
                  ? [yDomain[1], yDomain[0]]
                  : [yDomain[0], yDomain[1]]
              : this.flipY
                ? [rb.maxY, rb.minY]
                : [rb.minY, rb.maxY];

        const xRange: [number, number] = this.customXRange
            ? [this.customXRange[0], this.customXRange[1]]
            : defaultXRange;
        const yRange: [number, number] = this.customYRange
            ? (isSpatialY ? effFlip : this.flipY)
                ? [this.customYRange[1], this.customYRange[0]]
                : [this.customYRange[0], this.customYRange[1]]
            : defaultYRange;

        const dataXSpan: [number, number] = isSpatialX
            ? db
                ? [db.min_x, db.max_x]
                : [rb.minX, rb.maxX]
            : xDomain;
        const dataYSpan: [number, number] = isSpatialY
            ? db
                ? [db.max_y, db.min_y]
                : session.summary.isLegacyV00 && effFlip
                  ? [rb.minY, rb.maxY]
                  : [rb.maxY, rb.minY]
            : yDomain;

        return {
            internalXField,
            internalYField,
            xDomain,
            yDomain,
            xRange,
            yRange,
            dataXSpan,
            dataYSpan,
        };
    }

    private exportVisualBase() {
        return {
            pipeline: this.pipeline,
            pointShape: this.pointShape,
            maxDiscPixels: this.maxDiscPixels,
            lightBackground: this.lightBackground,
            backgroundColor:
                this.backgroundColorHex !== null
                    ? formatColorHexCss(this.backgroundColorHex)
                    : null,
            smoothingKernel: this.smoothingKernel,
            flipY: this.flipY,
            pointSize: this.pointSize,
            zoomBalance: this.zoomBalance,
            pointOpacity: this.pointOpacity,
            exposure: this.exposure,
        };
    }

    public toEncoding(): DeepgraphEncoding {
        const base = this.exportVisualBase();
        const colorEnc: ColorChannelEncoding = {
            field: this.colorField,
            scale: Array.isArray(this.colorScale) ? [...this.colorScale] : this.colorScale,
            domain: [this.colorMin, this.colorMax],
            invert: this.invertScale,
        };
        if (!this.hasUserColorDomain) {
            AUTO_DOMAIN_COLOR_SNAPSHOTS.set(colorEnc, {
                field: this.colorField,
                domain: [this.colorMin, this.colorMax],
            });
        }
        const out: DeepgraphEncoding = {
            ...base,
            color: colorEnc,
            size: this.sizeField
                ? {
                      field: this.sizeField,
                      domain: [this.sizeMin, this.sizeMax],
                      range: [this.sizeRange[0], this.sizeRange[1]],
                      ...(this.sizeZoomReveal
                          ? { zoomReveal: cloneZoomReveal(this.sizeZoomReveal) }
                          : {}),
                  }
                : null,
            ...(this.pipeline === 'cartesian' ? { aggregation: this.aggregation } : {}),
            ...(this.opticalTone ? { opticalTone: cloneOpticalTone(this.opticalTone) } : {}),
        };
        const encAxis = (
            f: string | null,
            tr: 'literal' | 'linear',
            dom?: [number, number],
            rng?: [number, number]
        ) =>
            f !== null || tr !== 'linear' || dom !== undefined || rng !== undefined
                ? {
                      field: f,
                      transform: tr,
                      ...(dom ? { domain: [...dom] as [number, number] } : {}),
                      ...(rng ? { range: [...rng] as [number, number] } : {}),
                  }
                : undefined;
        const ex = encAxis(this.xField, this.xTransform, this.customXDomain, this.customXRange);
        const ey = encAxis(this.yField, this.yTransform, this.customYDomain, this.customYRange);
        if (ex) out.x = ex;
        if (ey) out.y = ey;
        return out;
    }

    private computeColorClampMetadata(): {
        colorMinClamped: boolean;
        colorMaxClamped: boolean;
        formatColorDomainBounds: [string, string];
    } {
        const cats = this.getActiveCategoriesMap();
        const stats = this.getActiveStatsMap();
        const fieldTypes = this.boundSession?.summary.fieldTypes;
        const cf = this.colorField;
        const isCat = Boolean(cf && cats[cf]?.length);
        const st = cf && !isCat ? stats[cf] : undefined;
        const fieldType = cf && !isCat ? fieldTypes?.[cf] : undefined;
        const lo = Math.min(this.colorMin, this.colorMax);
        const hi = Math.max(this.colorMin, this.colorMax);
        const domainSpan = hi - lo;
        let colorMinClamped = false;
        let colorMaxClamped = false;
        if (
            st &&
            st.type !== 'categorical' &&
            Number.isFinite(st.min) &&
            Number.isFinite(st.max)
        ) {
            const statLo = Math.min(st.min!, st.max!);
            const statHi = Math.max(st.min!, st.max!);
            const clampTol = Math.max(
                1e-30,
                1e-9 * Math.max(Math.abs(statLo), Math.abs(statHi), statHi - statLo)
            );
            colorMinClamped = statLo < lo - clampTol;
            colorMaxClamped = statHi > hi + clampTol;
        }
        const fmtOpts: FormatColorBoundOptions = { fieldType, domainSpan };
        const loFormatted = formatColorBoundValue(lo, fmtOpts);
        const hiFormatted = formatColorBoundValue(hi, fmtOpts);
        const loText = colorMinClamped ? `${loFormatted} or less` : loFormatted;
        const hiText = colorMaxClamped ? `${hiFormatted} and more` : hiFormatted;
        const formatColorDomainBounds: [string, string] =
            this.colorMin <= this.colorMax ? [loText, hiText] : [hiText, loText];
        return {
            colorMinClamped,
            colorMaxClamped,
            formatColorDomainBounds,
        };
    }

    public snapshot(): ViewStateSnapshot {
        const clampMeta = this.computeColorClampMetadata();
        return {
            ...this.exportVisualBase(),
            detailOffset: this.detailOffset,
            aggregation: this.aggregation,
            xField: this.xField,
            yField: this.yField,
            xTransform: this.xTransform,
            yTransform: this.yTransform,
            xDomain: this.customXDomain ? [...this.customXDomain] : undefined,
            yDomain: this.customYDomain ? [...this.customYDomain] : undefined,
            xRange: this.customXRange ? ([...this.customXRange] as [number, number]) : undefined,
            yRange: this.customYRange ? ([...this.customYRange] as [number, number]) : undefined,
            colorField: this.colorField,
            colorMin: this.colorMin,
            colorMax: this.colorMax,
            ...clampMeta,
            colorScale: Array.isArray(this.colorScale) ? [...this.colorScale] : this.colorScale,
            invertScale: this.invertScale,
            sizeField: this.sizeField,
            sizeMin: this.sizeMin,
            sizeMax: this.sizeMax,
            sizeRange: [this.sizeRange[0], this.sizeRange[1]],
            sizeZoomReveal: cloneZoomReveal(this.sizeZoomReveal),
            effectiveFlipY: this.effectiveFlipY,
            opticalTone: cloneOpticalTone(this.opticalTone),
        };
    }

    private computeMode2EncRange(
        session: DatasetSession,
        cOrig: number
    ): { mode2EncMin: number; mode2EncSpan: number } {
        const cMinShifted = this.colorMin - cOrig;
        const cMaxShifted = this.colorMax - cOrig;
        const cLo = Math.min(cMinShifted, cMaxShifted);
        const cHi = Math.max(cMinShifted, cMaxShifted);
        const absCSpan = Math.max(1e-30, cHi - cLo);
        let encLo = cLo - absCSpan;
        let encHi = cHi + absCSpan;
        if (this.colorField && this.colorField !== 'x_u16' && this.colorField !== 'y_u16') {
            const st = session.summary.stats[this.colorField];
            if (
                st &&
                st.type !== 'categorical' &&
                Number.isFinite(st.min) &&
                Number.isFinite(st.max)
            ) {
                const statLo = Math.min(st.min - cOrig, st.max - cOrig);
                const statHi = Math.max(st.min - cOrig, st.max - cOrig);
                encLo = Math.min(cLo, Math.max(cLo - 128.0 * absCSpan, statLo));
                encHi = Math.max(cHi, Math.min(cHi + 128.0 * absCSpan, statHi));
            }
        }
        return {
            mode2EncMin: encLo,
            mode2EncSpan: Math.max(1e-30, encHi - encLo),
        };
    }

    public syncResolvedColorDomainToTileStore(
        tileStore: TileGpuStore,
        session: DatasetSession
    ): boolean {
        const origins = session.colOrigins ?? {};
        const cOrig =
            this.colorField !== 'x_u16' && this.colorField !== 'y_u16'
                ? (origins[this.colorField] ?? 0)
                : 0;
        const { mode2EncMin, mode2EncSpan } = this.computeMode2EncRange(session, cOrig);
        return (
            tileStore.updateResolvedColorDomain?.(
                this.colorField,
                [this.colorMin - cOrig, this.colorMax - cOrig],
                mode2EncMin,
                mode2EncSpan
            ) ?? false
        );
    }

    public syncToTileStore(
        tileStore: TileGpuStore,
        session: DatasetSession,
        animateAxes = true,
        resetExhaustedFailures: ReadonlyArray<string> | boolean = false
    ): void {
        const isOptical = this.pipeline === 'optical';
        const isColorCategorical = Boolean(
            tileStore.categoricalDictionaries?.[this.colorField]
        );
        const numStats: Record<string, { min: number; max: number }> = {};
        for (const [k, st] of Object.entries(session.summary.stats)) {
            if (st && st.type !== 'categorical' && Number.isFinite(st.min) && Number.isFinite(st.max)) {
                numStats[k] = { min: st.min, max: st.max };
            }
        }
        const hasNumericColorStats =
            this.colorField === 'x_u16' ||
            this.colorField === 'y_u16' ||
            Boolean(numStats[this.colorField]);
        const computeMode = isOptical
            ? 0
            : Boolean(this.colorField) &&
                !isColorCategorical &&
                hasNumericColorStats &&
                this.aggregation === 'mean_field'
              ? 2
              : 1;

        const mapped = this.resolveAxisMapping(session);
        const origins = session.colOrigins ?? {};
        tileStore.colOrigins = { ...origins };
        tileStore.numericStats = numStats;
        tileStore.hasLoadedStats = true;
        tileStore.archiveTotalRows = session.summary.totalRows ?? 0;
        const rawPrio = (session.summary.rawMetadata as Record<string, any> | undefined)?.priority;
        tileStore.isRandomPriority = Boolean(
            rawPrio && typeof rawPrio === 'object' && rawPrio.kind === 'random'
        );
        const orig = (f: string): number =>
            f !== 'x_u16' && f !== 'y_u16' ? (origins[f] ?? 0) : 0;
        const xOrig = orig(mapped.internalXField);
        const yOrig = orig(mapped.internalYField);
        const cOrig = orig(this.colorField);
        const sOrig = orig(this.sizeField);

        const { mode2EncMin, mode2EncSpan } = this.computeMode2EncRange(session, cOrig);

        const nextConfig = {
            x: {
                field: mapped.internalXField,
                transform: this.xTransform,
                domain: [mapped.xDomain[0] - xOrig, mapped.xDomain[1] - xOrig] as [number, number],
                range: mapped.xRange,
            },
            y: {
                field: mapped.internalYField,
                transform: this.yTransform,
                domain: [mapped.yDomain[0] - yOrig, mapped.yDomain[1] - yOrig] as [number, number],
                range: mapped.yRange,
            },
            color: {
                field: this.colorField,
                range: this.colorScale,
                domain: [this.colorMin - cOrig, this.colorMax - cOrig] as [number, number],
            },
            size: {
                field: this.sizeField,
                domain: [this.sizeMin - sOrig, this.sizeMax - sOrig] as [number, number],
                range: [this.sizeRange[0], this.sizeRange[1]] as [number, number],
                zoomReveal: cloneZoomReveal(this.sizeZoomReveal),
            },
        };

        const activeCols = tileStore.updateEncoding(nextConfig, animateAxes, {
            isOpticalPipeline: isOptical,
            computeMode,
            invertColorScale: this.invertScale,
            mode2EncMin,
            mode2EncSpan,
            pointShape: this.pointShape,
            maxDiscPixels: this.maxDiscPixels,
            lightBackground: this.lightBackground,
            backgroundColorHex: this.backgroundColorHex,
            kernelRadius: this.smoothingKernel,
            pointSize: this.pointSize,
            zoomBalance: this.zoomBalance,
            pointOpacity: this.pointOpacity,
            exposure: this.exposure,
            opticalTone: this.opticalTone,
        });
        session.setRequestedColumns(activeCols, resetExhaustedFailures);
    }
}
