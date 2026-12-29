import {
    cloneOpticalTone,
    cloneZoomReveal,
    DEFAULT_MAX_DISC_PIXELS,
    formatColorHexCss,
    normalizeMaxDiscPixels,
    parseColorHex24,
    srgbRelativeLuminance,
    type AnyColorScaleName,
    type TileGpuStore,
} from '../core/TileGpuStore.ts';
import type { DatasetSession } from './DatasetSession.ts';
import type {
    AggregationStrategy,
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

    public initFromSession(
        session: DatasetSession,
        preset?: DeepgraphPreset,
        encodingOverride?: DeepgraphEncoding
    ): void {
        const { summary, embeddedView } = session;
        const schemaFields = summary.schemaFields;
        const defaultField = schemaFields.length > 0 ? schemaFields[0] : 'x_u16';

        this.pipeline = preset?.renderPipeline ?? 'cartesian';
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
        const initialColorField = embeddedView.colorField || defaultField;
        const initialSizeField = embeddedView.sizeField || defaultField;

        this.colorField = initialColorField;
        this.colorMin = embeddedView.colorMin ?? statNum(initialColorField, 'min') ?? 0.0;
        this.colorMax = embeddedView.colorMax ?? statNum(initialColorField, 'max') ?? 100.0;
        this.colorScale = embeddedView.colorScale || 'viridis';
        this.invertScale = false;
        this.pointShape = 'soft';
        this.maxDiscPixels = DEFAULT_MAX_DISC_PIXELS;
        this.lightBackground = false;
        this.backgroundColorHex = null;
        this.smoothingKernel = 1;
        this.sizeField = initialSizeField;
        this.sizeMin = embeddedView.sizeMin ?? statNum(initialSizeField, 'min') ?? 0.0;
        this.sizeMax = embeddedView.sizeMax ?? statNum(initialSizeField, 'max') ?? 100.0;
        this.sizeRange = [0.5, 3.0];
        this.sizeZoomReveal = null;
        this.pointSize = 1.0;
        this.zoomBalance = 0.22;
        this.pointOpacity = 'auto';
        this.exposure = 'auto';
        this.opticalTone = null;
        this.flipY = summary.isLegacyV00;

        // Precedence: `options.encoding` > `preset.defaultEncoding` > archive `metadata.view` > `stats`
        if (preset?.defaultEncoding) {
            this.applyEncoding(preset.defaultEncoding, summary.stats, summary.categories);
        }

        if (preset?.defaultEncoding?.aggregation === undefined) {
            const isInitialCategorical = Boolean(summary.categories[this.colorField]);
            this.aggregation =
                this.pipeline === 'cartesian' && isInitialCategorical ? 'points' : 'mean_field';
        }

        if (encodingOverride) {
            this.applyEncoding(encodingOverride, summary.stats, summary.categories);
        }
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
        categories?: Record<string, string[]>
    ): void {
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
            const st = stats?.[f];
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
            } else {
                const obj = typeof c === 'string' ? null : c;
                const nextF = typeof c === 'string' ? c : c.field;
                const chg = nextF !== this.colorField;
                this.colorField = nextF;
                if (obj?.scale !== undefined) {
                    this.colorScale = Array.isArray(obj.scale) ? [...obj.scale] : obj.scale;
                }
                if (obj?.invert !== undefined) this.invertScale = obj.invert;
                if (obj?.domain) [this.colorMin, this.colorMax] = obj.domain;
                else if (!obj || chg) {
                    const b = statBounds(nextF);
                    if (b) [this.colorMin, this.colorMax] = b;
                }
            }
            if (
                encoding.aggregation === undefined &&
                categories?.[this.colorField] &&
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
        }
        this.applyCommonOpts(encoding);
    }

    public patch(patch: ViewOptionsPatch): void {
        if (patch.pipeline !== undefined) this.pipeline = patch.pipeline;
        if (patch.detailOffset !== undefined) this.detailOffset = patch.detailOffset;
        if (patch.aggregation !== undefined) this.aggregation = patch.aggregation;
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
        if (patch.colorField !== undefined) this.colorField = patch.colorField;
        if (patch.colorMin !== undefined) this.colorMin = patch.colorMin;
        if (patch.colorMax !== undefined) this.colorMax = patch.colorMax;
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
        const out: DeepgraphEncoding = {
            ...base,
            color: {
                field: this.colorField,
                scale: Array.isArray(this.colorScale) ? [...this.colorScale] : this.colorScale,
                domain: [this.colorMin, this.colorMax],
                invert: this.invertScale,
            },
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

    public snapshot(): ViewStateSnapshot {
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
        const computeMode = isOptical
            ? 0
            : !isColorCategorical && this.aggregation === 'mean_field'
              ? 2
              : 1;

        const mapped = this.resolveAxisMapping(session);
        const origins = session.colOrigins ?? {};
        tileStore.colOrigins = { ...origins };
        const numStats: Record<string, { min: number; max: number }> = {};
        for (const [k, st] of Object.entries(session.summary.stats)) {
            if (st && st.type !== 'categorical' && Number.isFinite(st.min) && Number.isFinite(st.max)) {
                numStats[k] = { min: st.min, max: st.max };
            }
        }
        tileStore.numericStats = numStats;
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

        const cMinShifted = this.colorMin - cOrig;
        const cMaxShifted = this.colorMax - cOrig;
        const cLo = Math.min(cMinShifted, cMaxShifted);
        const cHi = Math.max(cMinShifted, cMaxShifted);
        const absCSpan = Math.max(1e-6, cHi - cLo);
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
                encLo = Math.min(cLo, Math.max(cLo - 32.0 * absCSpan, statLo));
                encHi = Math.max(cHi, Math.min(cHi + 32.0 * absCSpan, statHi));
            }
        }
        const mode2EncMin = encLo;
        const mode2EncSpan = Math.max(1e-6, encHi - encLo);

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
