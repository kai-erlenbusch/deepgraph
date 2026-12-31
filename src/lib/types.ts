/** Axis-aligned 2D bounding box in world or data space. */
export interface BoundingBox {
    minX: number;
    maxX: number;
    minY: number;
    maxY: number;
}

/**
 * Custom random-access byte-range source (compatible with PMTiles `Source`, e.g. Jupyter/Colab
 * `anywidget` `CommRangeSource` or custom authenticated storage adapters).
 */
export interface CustomRangeSource {
    /** Stable cache key identifying this archive instance (or provide `getKey()`). */
    key?: string;
    /** Optional PMTiles `Source`-compatible key getter. */
    getKey?(): string;
    /**
     * Optional cap on automatic PMTiles leaf-directory prefetch size in bytes
     * (`1 MiB` default on `CustomRangeSource`, or `0` to disable prefetching).
     */
    maxLeafPrefetchBytes?: number;
    /** Fetch `[offset, offset + length)` bytes from the archive. */
    getBytes(
        offset: number,
        length: number,
        signal?: AbortSignal,
        etag?: string
    ): Promise<{ data: ArrayBuffer; etag?: string; expires?: string; cacheControl?: string }>;
}

/** Input source accepted by `Deepgraph.create({ url })` and `plot.load(source)`. */
export type TileSource = string | File | CustomRangeSource;

/** Standard built-in color scales. */
export type ColorScaleName =
    | 'viridis'
    | 'plasma'
    | 'magma'
    | 'inferno'
    | 'turbo'
    | 'rdbu'
    | 'coolwarm'
    | 'jet';

/** Custom 24-bit `0xRRGGBB` color ramp stops (`2..16` stops evaluated directly on the GPU). */
export type CustomColorStops = ReadonlyArray<number>;

/** Spatial/pixel aggregation mode in the Cartesian pipeline. */
export type AggregationStrategy = 'points' | 'mean_field';

/** Rendered point profile in `Mode 1` (`'points'`): `'soft'` radial density kernel (`'soft'` default) or `'disc'` flat-core 1px SDF circle. */
export type PointShape = 'soft' | 'disc';

/** Rendering shader pipeline: standard Cartesian plot or calibrated optical flux. */
export type RenderPipelineMode = 'cartesian' | 'optical';

/** Active pointer drag behavior on the canvas (`'pan'` default; `Shift+drag` triggers `shiftDragMode`). */
export type InteractionMode = 'pan' | 'brush' | 'lasso';

/** 2D axis-aligned rectangle brush in active **data coordinates** (`xField`/`yField` or spatial `dataBounds`). */
export interface RectBrushClause {
    minX: number;
    maxX: number;
    minY: number;
    maxY: number;
}

/** Closed 2D polygon lasso (`>= 3` vertices) in active **data coordinates**. */
export interface LassoPolygonClause {
    /** Data-space `[x, y]` vertices; simplified via Ramer-Douglas-Peucker to `<= 64` GPU vertices. */
    points: ReadonlyArray<readonly [number, number]>;
}

/** Zero-SQL GPU Fast-Path filter evaluated directly in `ComputeRasterizer` & `PickingLayer`. */
export interface DeepgraphFilter {
    /** 2D rectangle brush in current active X/Y data coordinates. */
    rect?: RectBrushClause | null;
    /** 2D freehand polygon lasso in current active X/Y data coordinates. */
    lasso?: LassoPolygonClause | null;
    /** Numeric `[min, max]` intervals keyed by GPU-resident column (`color`, `size`, `x`, `y`, plus up to 2 spatial extra columns). */
    ranges?: Record<string, readonly [number, number]>;
    /** Allowed category labels or integer codes keyed by categorical column (`<= 512` codes on GPU fast path). */
    categories?: Record<string, ReadonlyArray<string | number>>;
    /**
     * Opacity multiplier for unselected context points in Optical (`Mode 0`) and Point (`Mode 1`) pipelines
     * (`0.0` default = hard cull; e.g. `0.08` renders dimmed background context via a 2-pass resolve while `PickingLayer` skips unselected points).
     * Mean-field (`Mode 2`) always hard-culls unselected rows so averages remain unbiased.
     */
    unselectedOpacity?: number;
}

/** Geometric selection predicate emitted on `'brush'` (live drag) and `'select'` (committed `pointerup` / `click` / `clearSelection`). */
export interface SelectionGeometryClause {
    kind: 'point' | 'rect' | 'lasso' | 'none';
    xField: string | null;
    yField: string | null;
    rect?: RectBrushClause;
    lasso?: LassoPolygonClause;
}

/** Cross-filter evaluation policy for curved graph/ego arcs (`EdgeOverlay`). */
export type EdgeFilterMode = 'auto' | 'both' | 'either' | 'ignore';

/** Interactive click focus behavior for 1-hop ego neighborhoods (`'arcs'` default, or `'isolate'` to ghost unconnected nodes/links). */
export type EgoFocusMode = 'arcs' | 'isolate';

/** Render-order placement of an `EdgeOverlay` layer relative to point glyphs (`'auto'` default: `'below'` in `'disc'` point mode, `'above'` otherwise). */
export type EdgeLayerPlacement = 'auto' | 'below' | 'above';

/** Endpoint color resolution mode for `EdgeOverlay` connectors (`'uniform'` default). */
export type EdgeColorMode = 'uniform' | 'source' | 'target' | 'gradient';

/** Collision-culled screen-space pill label specification (`LabelOverlay`). */
export interface LabelSpec {
    /** Optional unique node or cluster identifier (`row_id` or string key). */
    id?: string | number | bigint;
    /** Display text inside the pill. */
    text: string;
    /** Spatial X data coordinate. */
    x: number;
    /** Spatial Y data coordinate. */
    y: number;
    /** Optional per-column coordinates so labels interpolate smoothly across 2s chart axis transitions. */
    attributes?: Record<string, unknown>;
    /** Higher priority wins greedy screen-space collision culling (`0` default). */
    priority?: number;
    /** Optional `0xRRGGBB` pill/swatch accent color. */
    colorHex?: number;
    /** Semantic pill role (`'cluster'` centered overview pill vs. `'node'` above-node callout). */
    kind?: 'cluster' | 'node';
    /** Optional `[minMag, maxMag]` visibility window in relative magnification (`1.0` = `fitView()`). */
    zoomRange?: [number, number];
}

/** Visual & collision-culling configuration for `LabelOverlay`. */
export interface LabelStyleOptions {
    /** Maximum visible pills after greedy AABB collision culling (`28` default). */
    maxVisible?: number;
    /** Minimum CSS pixel clearance between rendered pills (`6` default). */
    collisionPaddingPx?: number;
    /** Base pill font size in CSS pixels (`11.5` default). */
    fontSizePx?: number;
    /** Automatically display callout pills for the clicked hub and top 1-hop neighbors (`true` default when `labelField` is set). */
    autoFocusLabels?: boolean;
    /** Attribute column name used to extract focus callout text on click (e.g. `'label'`, `'title'`). */
    labelField?: string | null;
    /** Maximum 1-hop neighbor callout pills emitted during click focus (`18` default). */
    maxFocusNeighbors?: number;
}

/** Curved quadratic Bézier graph/kNN arc specification (`EdgeOverlay`). */
export interface EdgeSpec {
    sourceRowId?: number | bigint | string;
    targetRowId?: number | bigint | string;
    /** Data-space source/target coordinates (renders edges even when endpoints reside in unloaded deep tiles). */
    source?: { x: number; y: number };
    target?: { x: number; y: number };
    /** Optional per-column values so edges interpolate smoothly across 2-second chart axis transitions. */
    sourceAttributes?: Record<string, unknown>;
    targetAttributes?: Record<string, unknown>;
    weight?: number;
    /** Optional per-edge curvature override (`EdgeStyleOptions.curvature` default). */
    curvature?: number;
    colorHex?: number;
    directed?: boolean;
}

/**
 * Zero-object-allocation columnar batch of curved quadratic Bézier graph/kNN arcs (`<= 100,000` edges).
 * Accepted directly by `DeepgraphOptions.edges` and `plot.setEdges(...)`.
 */
export interface ColumnarEdgeBatch {
    count: number;
    /** Interleaved `[srcX0, srcY0, srcX1, srcY1, ...]` (`length >= count * 2`). */
    sourceXY: Float32Array | Float64Array;
    /** Interleaved `[dstX0, dstY0, dstX1, dstY1, ...]` (`length >= count * 2`). */
    targetXY: Float32Array | Float64Array;
    /** Optional exact 64-bit or 32-bit source `row_id`s (`length >= count`). */
    sourceRowIds?: BigUint64Array | BigInt64Array | Uint32Array;
    /** Optional exact 64-bit or 32-bit target `row_id`s (`length >= count`). */
    targetRowIds?: BigUint64Array | BigInt64Array | Uint32Array;
    /**
     * Optional per-edge bitmask flags (`length >= count`):
     * - `bit 0 (1)`: `hasSourceRowId`
     * - `bit 1 (2)`: `hasTargetRowId`
     * - `bit 2 (4)`: `hasDirectedOverride`
     * - `bit 3 (8)`: `directedOverrideValue`
     * - `bit 4 (16)`: `hasColorOverride`
     */
    endpointFlags?: Uint8Array;
    /** Optional per-edge weights (`length >= count`; `NaN` uses default weight). */
    weights?: Float32Array | Float64Array;
    /** Optional per-edge curvatures (`length >= count`; `NaN` falls back to `EdgeStyleOptions.curvature`). */
    curvatures?: Float32Array;
    /** Optional per-edge `0xRRGGBB` colors (`length >= count`; honored when `endpointFlags` omits or sets `bit 4`). */
    colorHexes?: Uint32Array;
    /** Optional columnar source endpoint attributes for non-spatial chart axes and attribute filters. */
    sourceAttributes?: Record<
        string,
        Float32Array | Float64Array | Int32Array | Uint32Array | ReadonlyArray<string | number | null>
    >;
    /** Optional columnar target endpoint attributes for non-spatial chart axes and attribute filters. */
    targetAttributes?: Record<
        string,
        Float32Array | Float64Array | Int32Array | Uint32Array | ReadonlyArray<string | number | null>
    >;
    /** `true` when upstream transport capped an input edge set to `count`. */
    truncated?: boolean;
}

/** Visual styling options for curved quadratic Bézier graph arcs (`EdgeOverlay`). */
export interface EdgeStyleOptions {
    /** Base stroke width in CSS pixels (`1.35` default) or `[minPx, maxPx]` mapped across `weightDomain`. */
    width?: number | [number, number];
    weightDomain?: [number, number];
    /** Signed normal bow ratio relative to chord length (`0.18` default; `0` = straight segments). */
    curvature?: number;
    /** Base edge opacity (`0.40` default for static edges, `0.80` for hover arcs, `0.86` for click-pinned arcs). */
    opacity?: number;
    /** Default `0xRRGGBB` edge tint when `EdgeSpec.colorHex` is omitted (`0x8a94a6` slate-grey default for static edges, `0x7dd3fc` for hover arcs, `0xfbbf24` for pinned arcs). */
    colorHex?: number;
    /** Taper alpha & brightness from source -> target (`true` default). */
    directed?: boolean;
    /** Optional subtle animated pulse along directed arcs (`false` default — stationary frames remain `0.0000%` shimmer!). */
    animatePulse?: boolean;
    /** Cross-filter policy (`'auto'` default). */
    filterMode?: EdgeFilterMode;
    /**
     * Render-order placement relative to foreground point glyphs (`'auto'` default):
     * - `'auto'`: draws `'below'` opaque node circles when `aggregation === 'points'` and `pointShape === 'disc'`, and `'above'` otherwise.
     * - `'below'`: composites connectors strictly behind foreground points (`0 B` extra textures).
     * - `'above'`: composites connectors on top of points (e.g. foreground vector overlays or streamlines).
     */
    layer?: EdgeLayerPlacement;
    /**
     * Connector coloring policy (`'uniform'` default):
     * - `'uniform'`: uses per-edge `colorHex` override or `EdgeStyleOptions.colorHex`.
     * - `'source'` / `'target'`: inherits the active `color` channel color of the source or target endpoint.
     * - `'gradient'`: smoothly interpolates RGB along the ribbon from source endpoint color to target endpoint color (`48 B` stride preserved).
     */
    colorMode?: EdgeColorMode;
    /**
     * Optional screen-space CSS-pixel length fade `[nearCssPx, farCssPx]` for static background edges (`null` / off by default).
     * Static edges with chord length `<= nearCssPx` keep `100%` of their opacity and fade smoothly to `lengthFadeMinAlpha`
     * (`0.15` default) at `>= farCssPx`. Never applied to hovered or click-pinned ego-network arcs.
     */
    lengthFade?: [number, number] | null;
    /** Minimum opacity multiplier (`0..1`, `0.15` default) at `>= lengthFade[1]` CSS pixels when `lengthFade` is enabled. */
    lengthFadeMinAlpha?: number;
}

/** Async or synchronous 1-hop ego-network / kNN edge resolver invoked on point hover or click. */
export type EgoEdgeResolver = (
    hit: PointHitEvent,
    trigger: 'hover' | 'click',
    signal: AbortSignal
) => Promise<EdgeSpec[]> | EdgeSpec[];

export interface AxisChannelEncoding {
    /** Column name for chart mode, or `null` / omitted to use the archive's spatial quadtree positions. */
    field?: string | null;
    transform?: 'literal' | 'linear';
    domain?: [number, number];
    range?: [number, number];
}

export interface ColorChannelEncoding {
    field: string;
    scale?: ColorScaleName | CustomColorStops;
    domain?: [number, number];
    invert?: boolean;
}

export interface ZoomRevealConfig {
    /** Normalized `[overviewMinT, deepMinT]` thresholds in `size.domain` units (`t = (val - domain[0]) / (domain[1] - domain[0])`). */
    thresholds: [number, number];
    /** Optional `[startLogZoom, endLogZoom]` or 3-knot `[startLogZoom, midLogZoom, endLogZoom]` schedule (`[1.0, 5.0]` default). */
    logZoomStops?: [number, number] | [number, number, number];
    /** Optional progress `[0..1]` at the middle knot when `logZoomStops` has 3 knots (`0.5` default). */
    midProgress?: number;
    /** Normalized `[0..1]` opacity feather width above the active cutoff (`0.05` default). */
    feather?: number;
}

export type ZoomRevealSpec = [number, number] | ZoomRevealConfig;

/**
 * Physical linear-flux point & `"area"` emission model for `pipeline: 'optical'`.
 * Maps active `size` channel values `v` to linear weight (`v` when `pow10` is omitted/`0`,
 * `10^(pow10 * v)` when `pow10` is non-zero, or `1` per row when no `size` column is active;
 * `SPEC.md §7.5.6`), with optional zoom-dependent bright-point knee compression and
 * energy-conserving Gaussian spread splatting.
 */
export interface OpticalFluxModel {
    /**
     * Base-10 exponent factor matching `.arrowtiles` `weight.pow10` (e.g. `-0.4` for inverse log scales,
     * `1.0` for base-10 log values). When omitted or `0`, the value itself is the linear weight (`SPEC.md §7.5.6`),
     * and without a `size` column every row counts `1`.
     */
    pow10?: number;
    /**
     * Plain linear weights only (`pow10` omitted or `0`): positive reference value mapped to unit display flux (`1.0`).
     * Controls fixed-point `u32` accumulation precision without changing auto-exposed appearance; derived automatically
     * from `stats` and `totalRows` when omitted.
     */
    unit?: number;
    /**
     * Plain linear weights only (`pow10` omitted or `0`): scale loaded points to represent unloaded rows in their cell/tile
     * instead of drawing smooth filled cells. When omitted, defaults automatically to `'local'` on random-order archives
     * (`metadata.priority.kind === 'random'`) and `false` on column-ordered archives.
     */
    sampleGain?: boolean | 'tile' | 'local';
    /** Whether to compress bright-point linear flux above the zoom-dependent knee (`true` default when `pow10` is non-zero). */
    brightCompression?: boolean;
    /** Optional zoom-dependent bright-point knee in `size` column units (`cap = clamp(base + log10ZoomSlope * log10(relZoom), limit)`). */
    brightKnee?: {
        base: number;
        log10ZoomSlope?: number;
        limit?: number;
        exponent?: number;
        deepZoomLog10Range?: [number, number];
        minGate?: number;
    };
    /** Energy-conserving Gaussian point-spread kernel (`sigma` in backing pixels). */
    spread?: {
        baseSigma?: number;
        deepSigmaAdd?: number;
        brightGrow?: number;
        maxSigma?: number;
    };
}

/**
 * Lupton-style luminance-preserving `arcsinh` stretch & live GPU screen-percentile auto-exposure
 * for `pipeline: 'optical'` when `fluxModel` is active.
 */
export interface OpticalArcsinhStretch {
    /** Post-`arcsinh` contrast gamma (`2.1` default when `arcsinhStretch` is active). */
    gamma?: number;
    /** Luminance-preserving chromaticity power (`1.0` default = exact linear colour ratios). */
    saturation?: number;
    /**
     * Convert sRGB palette & colour-ramp values to linear light before additive flux accumulation
     * (`true` default so `saturation = 1.0` reproduces exact legend sRGB colours; set `false` to
     * accumulate raw palette RGB channels directly).
     */
    linearPalette?: boolean;
    /** Multiplier on the 4th-percentile scene background luminance `lo` (`0.8` default). */
    blackPoint?: number;
    /** Minimum white-point dynamic range in multiples of `(median - lo)` (`4.0` default). */
    whiteRange?: number;
    /** Weight of the 99.7th-percentile raw peak luminance in white-point `w` (`0.6` default). */
    peakWeight?: number;
    /** Median stretch gain `k = min(stretchK / (median - lo), maxK / w)` (`0.4` default). */
    stretchK?: number;
    /** Ceiling on `k * w` to prevent noise amplification in sparse fields (`60.0` default). */
    maxK?: number;
    /** Post-gamma output scale before the soft highlight knee (`0.68` default). */
    topScale?: number;
    /** Soft exponential highlight shoulder threshold in `[0.5..0.98]` (`0.8` default). */
    highlightKnee?: number;
}

/**
 * Optional high-dynamic-range contrast & zoom-exposure transfer profile for `pipeline: 'optical'`.
 * All `t` thresholds are normalized `[0..1]` positions within `size.domain`.
 * When `fluxModel` is provided, activates physical `4 × atomic<u32>` linear-flux accumulation,
 * `"area"` grid rendering (`v0.2`), and live GPU screen-percentile Lupton `arcsinh` stretch.
 * When `fluxModel` is omitted, `'optical'` mode runs the `v0.1` 16-bit ACES additive pipeline.
 */
export interface OpticalToneMapping {
    overviewContrast?: {
        logZoomFade: [number, number];
        sizeRamp: [number, number];
        sizeGain: [number, number];
        opacityRamp: [number, number];
        opacityGain: [number, number];
    };
    deepHighlightBoost?: {
        logZoomRange: [number, number];
        minT: number;
        slope: number;
    };
    autoExposure?: {
        midZoomDip?: {
            logZoomRange: [number, number];
            minExposure: number;
        };
        deepLifts?: ReadonlyArray<{
            logZoomRange: [number, number];
            gain: number;
            power?: number;
        }>;
    };
    /** Optional physical linear-flux & Gaussian spread emission model (`Mode 0` linear light + `v0.2` `"area"` grids). */
    fluxModel?: OpticalFluxModel | null;
    /** Optional Lupton `arcsinh` tone-stretch & live GPU screen auto-exposure parameters when `fluxModel` is set. */
    arcsinhStretch?: OpticalArcsinhStretch | null;
}

export interface SizeChannelEncoding {
    field: string;
    /**
     * Data `[start, end]` mapped linearly to `[0..1]` size/intensity.
     * Ascending `[min, max]` makes larger values bigger/brighter;
     * reversed `[max, min]` makes smaller values bigger/brighter.
     */
    domain?: [number, number];
    range?: [number, number];
    /**
     * Optional zoom-progressive low-end reveal (`[overviewMinT, deepMinT]` or `ZoomRevealConfig`)
     * in normalized `domain` units (`t = (val - domain[0]) / (domain[1] - domain[0])`) for
     * `'optical'` mode. When omitted (default), 100% of finite rows render at all zooms.
     */
    zoomReveal?: ZoomRevealSpec | null;
}

/**
 * Public declarative encoding specification (`Deepgraph.create` & `plot.setEncoding`).
 * - Omitting `x`/`y` on `create`/`load` uses the archive's spatial positions.
 * - Passing `x: null` or `y: null` in `setEncoding` resets an axis back to archive spatial positions.
 */
export interface DeepgraphEncoding {
    pipeline?: RenderPipelineMode;
    x?: string | null | AxisChannelEncoding;
    y?: string | null | AxisChannelEncoding;
    color?: string | null | ColorChannelEncoding;
    size?: string | null | SizeChannelEncoding;
    flipY?: boolean;
    aggregation?: AggregationStrategy;
    /** Point glyph profile in `'points'` mode (`'soft'` default, or `'disc'` for crisp circular node discs up to `20 CSS px`). */
    pointShape?: PointShape;
    /**
     * Painted-pixel area ceiling per frame (`12_000_000` default) for `pointShape: 'disc'` in `'points'` mode.
     * When estimated visible painted disc pixels exceed this budget, discs shrink proportionally across
     * rendering, highlight rings, and GPU picking; set `null` (or `<= 0`) to disable.
     */
    maxDiscPixels?: number | null;
    lightBackground?: boolean;
    /** Optional explicit canvas clear color (`0xRRGGBB` integer or `'#RRGGBB'` CSS hex; `null` uses `lightBackground` default). */
    backgroundColor?: number | string | null;
    smoothingKernel?: number;
    /** User multiplier on rendered point diameter (`1.0` default). */
    pointSize?: number;
    /** Continuous log-zoom point growth exponent in `pow(zoom, zoomBalance)` (`0.22` default). */
    zoomBalance?: number;
    /** Per-point opacity override (`0..1`), or `'auto'` (`'auto'` default) for zoom-adaptive opacity. */
    pointOpacity?: 'auto' | number;
    /** Tone-mapping exposure multiplier, or `'auto'` (`'auto'` default). */
    exposure?: 'auto' | number;
    /** Optional HDR overview/deep-zoom transfer profile for `pipeline: 'optical'`. */
    opticalTone?: OpticalToneMapping | null;
}

export interface NumericColumnStat {
    type?: 'numeric';
    min: number;
    max: number;
    null_count?: number;
}

export interface CategoricalColumnStat {
    type: 'categorical';
    categories: string[];
    /** Whole-table row count per category (`v0.2` `SPEC.md` §7.6). */
    counts?: number[];
    null_count?: number;
}

export type ColumnStat = NumericColumnStat | CategoricalColumnStat;

/**
 * Additional payload fields to decode into `hit.attributes` on `'hover'` for `.arrowtiles v0.2`
 * (`lanes`) archives (`null` / omitted = active visual/filter/label columns only; `'all'` = every
 * `"columns"` lane, matching `'click'` and `.arrowtiles v0.1`).
 */
export type HoverFieldsOption = ReadonlyArray<string> | 'all' | null;

/** Domain-agnostic dataset preset passed directly or resolved from archive metadata on `load()`. */
export interface DeepgraphPreset {
    name?: string;
    /** Default root world bounds when archive metadata omits `bounds` (e.g. legacy v0.0 files). */
    fallbackRootBounds?: BoundingBox;
    /** Fallback per-column numeric bounds merged beneath archive `metadata.stats`. */
    fallbackStats?: Record<string, { min: number; max: number }>;
    /** Initial shader pipeline mode (`'cartesian'` default, or `'optical'` for additive optical accumulation). */
    renderPipeline?: RenderPipelineMode;
    /** Default declarative encoding applied over archive `metadata.view`. */
    defaultEncoding?: DeepgraphEncoding;
    /** Regex matching discrete small-integer (`0..255`) columns to auto-register as categorical. */
    discreteCategoryPattern?: RegExp;
    /**
     * Optional payload columns to decode and retain in GPU tile buffers from the initial tile fetch
     * (filtered against archive `schemaFields` so absent column names allocate `0` buffers), enabling
     * instant `0`-download view switches and layout morphs.
     */
    keepColumns?: ReadonlyArray<string>;
    /** Optional default payload columns (`string[]` or `'all'`) decoded on `'hover'` for `v0.2` `lanes` archives. */
    hoverFields?: HoverFieldsOption;
}

export type DeepgraphPresetResolver = (
    rawMetadata: Record<string, unknown>,
    source: TileSource
) => DeepgraphPreset | undefined;

export type DeepgraphPresetInput = DeepgraphPreset | DeepgraphPresetResolver;

/** Low-level shader & viewport parameters controlled via `setViewOptions`. */
export interface ViewOptionsPatch {
    pipeline?: RenderPipelineMode;
    detailOffset?: number;
    aggregation?: AggregationStrategy;
    /** Column name or `null` for spatial X. */
    xField?: string | null;
    /** Column name or `null` for spatial Y. */
    yField?: string | null;
    colorField?: string;
    colorMin?: number;
    colorMax?: number;
    colorScale?: ColorScaleName | CustomColorStops;
    invertScale?: boolean;
    pointShape?: PointShape;
    maxDiscPixels?: number | null;
    lightBackground?: boolean;
    backgroundColor?: number | string | null;
    smoothingKernel?: number;
    sizeField?: string;
    sizeMin?: number;
    sizeMax?: number;
    sizeRange?: [number, number];
    sizeZoomReveal?: ZoomRevealSpec | null;
    flipY?: boolean;
    pointSize?: number;
    zoomBalance?: number;
    pointOpacity?: 'auto' | number;
    exposure?: 'auto' | number;
    opticalTone?: OpticalToneMapping | null;
}

export interface ViewStateSnapshot {
    pipeline: RenderPipelineMode;
    detailOffset: number;
    aggregation: AggregationStrategy;
    /** `null` when using the archive's spatial X coordinate. */
    xField: string | null;
    /** `null` when using the archive's spatial Y coordinate. */
    yField: string | null;
    xTransform: 'literal' | 'linear';
    yTransform: 'literal' | 'linear';
    xDomain?: [number, number];
    yDomain?: [number, number];
    xRange?: [number, number];
    yRange?: [number, number];
    colorField: string;
    colorMin: number;
    colorMax: number;
    /** `true` when numeric `stats[colorField].min < min(colorMin, colorMax) - 1e-9` (values at or below the low bound clamp to the end colour). */
    colorMinClamped: boolean;
    /** `true` when numeric `stats[colorField].max > max(colorMin, colorMax) + 1e-9` (values at or above the high bound clamp to the end colour, e.g. `"606 and more"`). */
    colorMaxClamped: boolean;
    /** Formatted `[colorMinLabel, colorMaxLabel]` legend labels for numeric `colorField` (e.g. `["5 or less", "606 and more"]`). */
    formatColorDomainBounds: [string, string];
    colorScale: ColorScaleName | CustomColorStops;
    invertScale: boolean;
    pointShape: PointShape;
    maxDiscPixels: number | null;
    lightBackground: boolean;
    backgroundColor: string | null;
    smoothingKernel: number;
    sizeField: string;
    sizeMin: number;
    sizeMax: number;
    sizeRange: [number, number];
    sizeZoomReveal: ZoomRevealSpec | null;
    flipY: boolean;
    effectiveFlipY: boolean;
    pointSize: number;
    zoomBalance: number;
    pointOpacity: 'auto' | number;
    exposure: 'auto' | number;
    opticalTone: OpticalToneMapping | null;
}

/** Per-tile own-row category breakdown decoded from a `v0.2` `"groups"` summary lane. */
export interface LoadedTileCategoryCounts {
    /** Tile key (`"z/x/y"`). */
    tileKey: string;
    /** PMTiles Hilbert `tile_id` (`0 <= tileId < 2^41`). */
    tileId: number;
    /** Per-category own-row counts aligned 1:1 with `categories` (`length === categories.length`). */
    counts: number[];
    /** Own-row NULL count for this tile (`0` when none). */
    nullCount: number;
}

/** Whole-table and loaded-tile category count summary returned by `plot.getCategoryCounts(field)`. */
export interface CategoryCountsSummary {
    /** Categorical column name. */
    field: string;
    /** Ordered category labels (`stats[field].categories`). */
    categories: string[];
    /** Whole-table per-category row counts from `stats[field].counts` (`null` if absent, e.g. `v0.1`). */
    totalCounts: number[] | null;
    /** Whole-table NULL count from `stats[field].null_count` (`null` if absent). */
    totalNullCount: number | null;
    /** Whether a `v0.2` `"groups"` summary lane exists for `field`. */
    hasGroupsLane: boolean;
    /** Summed own-row per-category counts across currently loaded tiles (`null` if no `"groups"` lane). */
    loadedCounts: number[] | null;
    /** Summed own-row NULL count across currently loaded tiles (`null` if no `"groups"` lane). */
    loadedNullCount: number | null;
    /** Per-loaded-tile own-row counts from `groups[field].lane` (`null` if no `"groups"` lane). */
    loadedTiles: LoadedTileCategoryCounts[] | null;
}

export interface DatasetMetadataSummary {
    format: string;
    version: string;
    tiling: string;
    isLegacyV00: boolean;
    archiveMaxZoom: number;
    totalRows?: number;
    droppedRows?: number;
    droppedColumns?: string[];
    rootBounds: BoundingBox;
    dataBounds?: { min_x: number; max_x: number; min_y: number; max_y: number };
    /** User payload columns available for visual encoding (excludes internal `x_u16`, `y_u16`, `z`, `row_id`). */
    schemaFields: string[];
    /** Arrow schema type strings keyed by column name (e.g. `'float32'`, `'date32'`, `'timestamp'`). */
    fieldTypes?: Record<string, string>;
    presetName?: string;
    stats: Record<string, ColumnStat>;
    categories: Record<string, string[]>;
    /** Size/weight columns summarized by `v0.2` split-flux `"area"` grids (`[]` on `v0.1` or unsplit archives). */
    splitAreaColumns?: string[];
    pyramidSummary: string;
    rawMetadata: Record<string, unknown>;
}

export interface TelemetrySnapshot {
    fps: number;
    cameraZoom: number;
    currentZ: number;
    pyramidSummary: string;
    activeTiles: number;
    /** Live tile-slot `GPUBuffer` VRAM in MiB. */
    estimatedVramMB: number;
    /** Total live library-owned `GPUBuffer` bytes (tile slots + rasterizer + picking + overlay) in MiB. */
    totalGpuMB: number;
    /** Total retained/pooled CPU `ArrayBuffer` bytes in MiB. */
    cpuPoolMB: number;
    activePoints: number;
    loadedPoints: number;
    /** Number of active rendered static graph arcs (`slot 0`). */
    activeStaticEdges: number;
    /** Number of active rendered ego-network arcs across pinned (`slot 1`) + hover (`slot 2`). */
    activeEgoEdges: number;
    /** Live `EdgeOverlay` `GPUBuffer` bytes in MiB. */
    edgeGpuMB: number;
    /** `true` when static or ego edge inputs exceeded the `100,000`-edge per-layer cap. */
    edgesTruncated: boolean;
    netLatencyMs: number;
    workerLatencyMs: number;
    coldBootMs: number;
    sloP95Ms: number;
    sloBudgetMs: number;
    isSloViolated: boolean;
    cullMs: number;
    uploadMs: number;
    renderMs: number;
    totalFrameMs: number;
}

/** Point hit payload emitted by `'click'`, `'hover'`, and `plot.pickAt(...)` via the GPU `PickingLayer`. */
export interface PointHitEvent {
    /** Row identifier (`0 .. N-1` exact IEEE-754 integer for all standard archives up to `2^53 - 1`). */
    rowId: number;
    /** Exact 64-bit `BigInt` row identifier populated when `--id-col` exceeds `Number.MAX_SAFE_INTEGER` (`2^53 - 1`). */
    rowIdBigInt?: bigint;
    screenX: number;
    screenY: number;
    dataX: number;
    dataY: number;
    /** Archive spatial X coordinate (invariant when non-spatial chart axes are active). */
    spatialX: number;
    /** Archive spatial Y coordinate (invariant when non-spatial chart axes are active). */
    spatialY: number;
    attributes: Record<string, unknown>;
}

export interface PointSelectEvent {
    points: PointHitEvent[];
    /** Geometric predicate over active X/Y data coordinates for querying all `N` rows in DuckDB/Mosaic/Marimo. */
    clause?: SelectionGeometryClause;
    /** Loaded-tile `row_id`s matching a committed brush/lasso when `enableRowIdIndex` is active. */
    rowIds?: number[];
    rowIdsBigInt?: bigint[];
    /** Total matched rows across loaded visible tiles prior to any `maxSelectedRowIds` cap. */
    totalMatched?: number;
    /** `true` when `rowIds` was capped by `maxSelectedRowIds`. */
    rowIdsTruncated?: boolean;
}

/** Optional sidecar hook (`D8(2)`) to enrich picked `rowId`s with cold/dropped columns (e.g. from Parquet). */
export type RowAttributeResolver = (
    rowId: number,
    retainedAttributes: Record<string, unknown>,
    rowIdBigInt?: bigint,
    signal?: AbortSignal
) => Promise<Record<string, unknown>> | Record<string, unknown>;

export interface DeepgraphOptions {
    /** Initial `.arrowtiles` URL, local `File`, or `CustomRangeSource` to load immediately on creation. */
    url?: TileSource;
    /** Initial visual channel encoding. */
    encoding?: DeepgraphEncoding;
    /** Dataset preset object or `(rawMetadata, source) => DeepgraphPreset | undefined` resolver. */
    preset?: DeepgraphPresetInput;
    /** Initial Z-level overfetch offset relative to `floor(log2(zoom))` (default `2`). */
    detailOffset?: number;
    /** Maximum decoded tiles retained in the client LRU cache (default `250`, minimum `32`). */
    maxTileCache?: number;
    /**
     * Maximum live tile-slot GPU buffer bytes retained in VRAM (`512 * 1024 * 1024` = `512 MiB` default;
     * whichever of `maxTileCache` or `maxTileCacheBytes` is reached first evicts oldest off-screen `Z >= 3`
     * tiles while always protecting on-screen and `Z = 0..2` foundation tiles; `null` disables the byte cap).
     */
    maxTileCacheBytes?: number | null;
    /** Optional payload columns to retain in GPU tile buffers across view switches (merged with `preset.keepColumns` and filtered against `schemaFields`). */
    keepColumns?: ReadonlyArray<string>;
    /** Optional WebGPU adapter power preference (`'high-performance'` default, or `'low-power'` to prefer integrated GPUs). */
    powerPreference?: 'high-performance' | 'low-power';
    /** Initial pointer drag mode (`'pan'` default). */
    interactionMode?: InteractionMode;
    /** Drag mode triggered when holding `Shift` while in `'pan'` mode (`'brush'` default). */
    shiftDragMode?: 'brush' | 'lasso' | 'none';
    /** Retain compact per-tile `row_id` arrays in workers for `setFilteredRowIds` / `getSelectedRowIds` (`false` default; auto-enabled on demand). */
    enableRowIdIndex?: boolean;
    /** Optional cap on `rowIds` / `rowIdsBigInt` materialized per committed brush/lasso (`undefined` = unlimited; `0` skips loaded-tile `row_id` extraction). */
    maxSelectedRowIds?: number;
    /** Initial declarative GPU cross-filter. */
    filter?: DeepgraphFilter | null;
    /** Initial static curved graph/kNN edges (`EdgeOverlay`, object array or `ColumnarEdgeBatch`). */
    edges?: ReadonlyArray<EdgeSpec> | ColumnarEdgeBatch;
    /** Initial visual styling for static `EdgeOverlay` arcs (`slot 0`, plus shared geometry defaults). */
    edgeStyle?: EdgeStyleOptions;
    /** Optional visual styling override for hover-preview ego-network arcs (`slot 2`). */
    hoverEdgeStyle?: EdgeStyleOptions;
    /** Optional visual styling override for click-pinned ego-network arcs (`slot 1`). */
    pinnedEdgeStyle?: EdgeStyleOptions;
    /** Optional async/sync resolver for 1-hop ego-network / kNN arcs on hover or click. */
    resolveEdges?: EgoEdgeResolver;
    /** Whether `resolveEdges` runs on `'hover'` as well as `'click'` (`true` default when `resolveEdges` is set). */
    resolveEdgesOnHover?: boolean;
    /**
     * Click behavior for 1-hop ego neighborhoods (`'arcs'` default):
     * - `'arcs'`: pins 1-hop arcs and neighbor rings without dimming the rest of the dataset.
     * - `'isolate'`: keeps `[clickedHub, ...all1HopNeighbors]` and 1-hop spokes at `100%` brightness while ghosting unconnected nodes and static links to `focusUnselectedOpacity` (`0.12` default).
     */
    egoFocusMode?: EgoFocusMode;
    /** Context opacity (`0..1`, `0.12` default) for unconnected nodes and static edges during `'isolate'` ego focus. */
    focusUnselectedOpacity?: number;
    /** Initial collision-culled overview / node pill labels (`LabelOverlay`). */
    labels?: ReadonlyArray<LabelSpec>;
    /** Initial visual & collision-culling options for `LabelOverlay` pills and click-focus callouts. */
    labelStyle?: LabelStyleOptions;
    /**
     * Additional payload fields (`string[]` or `'all'`) to decode into `hit.attributes` on `'hover'`
     * for `.arrowtiles v0.2` (`lanes`) archives (`null` / omitted decodes only active visual, filter,
     * and label columns so hovering downloads zero unused attribute lanes, while `'click'` and
     * `plot.pickAt(...)` always decode all known `"columns"` lanes).
     */
    hoverFields?: HoverFieldsOption;
    /** Optional async resolver for dropped/sidecar columns on point inspect (`D8(2)`). */
    resolveRowAttributes?: RowAttributeResolver;
    /**
     * Whether `resolveRowAttributes` should also run on `'hover'` picks (`false` default).
     * By default, `resolveRowAttributes` runs only on `'click'` and `plot.pickAt(...)` to avoid
     * firing sidecar/backend requests during rapid pointer movement.
     */
    resolveRowAttributesOnHover?: boolean;
    /**
     * Optional static fallback preview (image URL or `{ src, alt?, message? }`) rendered inside
     * `container` with a short message when WebGPU is unavailable or fails to initialize, before
     * `Deepgraph.create(...)` rejects.
     */
    fallbackImage?: string | { src: string; alt?: string; message?: string };
}

export interface LoadDatasetOptions {
    preset?: DeepgraphPresetInput;
    encoding?: DeepgraphEncoding;
    keepColumns?: ReadonlyArray<string>;
    hoverFields?: HoverFieldsOption;
}

/** Viewport state expressed in **data coordinates** (`dataBounds` when spatial, active axis `domain` on chart axes). */
export interface ViewportState {
    x: number;
    y: number;
    zoom: number;
}

/** Accuracy tier of the currently rendered density / aggregation picture (`plot.getDensityInfo()`). */
export type DensityAccuracy = 'exact' | 'estimate' | 'loaded_only';

/** Machine-readable reason explaining the active `DensityAccuracy` tier. */
export type DensityReason =
    | 'all_rows_loaded'
    | 'area_counts_and_sums'
    | 'row_filter'
    | 'missing_column_sums'
    | 'clipped_color_domain'
    | 'no_dataset'
    | 'area_loading'
    | 'area_failed'
    | 'non_spatial_axes'
    | 'no_area_summaries'
    | 'points_mode'
    | 'row_filter_uncorrected'
    | 'missing_summary_lane';

/** Summary of how accurately the current picture represents all rows in the archive (`plot.getDensityInfo()` & `'density'` event). */
export interface DensityInfo {
    kind: DensityAccuracy;
    reason: DensityReason;
    message: string;
    loadedRows: number;
    totalRows: number | null;
}

export interface DeepgraphEventMap {
    click: PointHitEvent | null;
    hover: PointHitEvent | null;
    select: PointSelectEvent;
    brush: SelectionGeometryClause;
    telemetry: TelemetrySnapshot;
    density: DensityInfo;
    load: DatasetMetadataSummary;
    error: Error;
}

export interface DeepgraphPlot {
    load(source: TileSource, options?: LoadDatasetOptions): Promise<DatasetMetadataSummary>;
    setEncoding(encoding: DeepgraphEncoding): void;
    getEncoding(): DeepgraphEncoding;
    setViewOptions(patch: ViewOptionsPatch): void;
    getViewState(): ViewStateSnapshot;
    /** Reports whether the current picture uses exact archive area counts/sums, a count-scaled estimate, or loaded rows only. */
    getDensityInfo(): DensityInfo;
    getMetadata(): DatasetMetadataSummary | null;
    getCategories(field: string): string[] | undefined;
    getCategoryCounts(field: string): Promise<CategoryCountsSummary | null>;
    getCategoryColorHex(index: number): number;
    /** Returns the current viewport center `(x, y)` in **data coordinates** and camera `zoom`. */
    getViewport(): ViewportState;
    /** Pans/zooms the viewport using **data coordinates** `(x, y)` and magnification `zoom`. */
    setViewport(viewport: Partial<ViewportState>): void;
    /** Resets the viewport to frame the full active dataset bounds. */
    fitView(): void;
    /** Programmatically picks the highest-priority rendered point within a `9x9 CSS px` window around `(cssX, cssY)`. */
    pickAt(cssX: number, cssY: number): Promise<PointHitEvent | null>;
    /** Sets the active left-drag pointer mode (`'pan'`, `'brush'`, or `'lasso'`). */
    setInteractionMode(mode: InteractionMode): void;
    /** Returns the active left-drag pointer mode. */
    getInteractionMode(): InteractionMode;
    /** Applies or clears a zero-SQL GPU cross-filter (`rect`, `lasso`, `ranges`, `categories`, `unselectedOpacity`). */
    setFilter(filter: DeepgraphFilter | null): void;
    /** Returns a snapshot of the active declarative `DeepgraphFilter`, or `null` when unfiltered. */
    getFilter(): DeepgraphFilter | null;
    /** Returns `true` when `filter` can execute 100% on the GPU uniform fast path (`<= 6` GPU-resident range slots, `<= 2` categorical columns with `< 512` codes). */
    canApplyFilterOnGpu(filter: DeepgraphFilter | null): boolean;
    /** Filters visible points by exact `row_id` membership compiled off-main-thread into `@binding(11)` `32 KiB` slot bitmasks (`null` clears). */
    setFilteredRowIds(
        ids: Iterable<number | bigint | string> | Uint32Array | BigUint64Array | null
    ): Promise<void>;
    /** Clears any active interactive brush/lasso, selected point rings, and ego-graph arcs. */
    clearSelection(): void;
    /** Queries loaded tiles in workers for `row_id`s matching the active selection/filter. */
    getSelectedRowIds(maxCount?: number): Promise<{
        rowIds: number[];
        rowIdsBigInt: bigint[];
        totalMatched: number;
        truncated: boolean;
    }>;
    /** Replaces the static curved graph/kNN edge layer (`<= 100,000` instanced quadratic Bézier arcs). */
    setEdges(edges: ReadonlyArray<EdgeSpec> | ColumnarEdgeBatch, style?: EdgeStyleOptions): void;
    /** Updates visual styling for static graph arcs (and uncustomized geometry defaults). */
    setEdgeStyle(style: EdgeStyleOptions): void;
    /** Updates visual styling for hover-preview ego-network arcs (`slot 2`). */
    setHoverEdgeStyle(style: EdgeStyleOptions): void;
    /** Updates visual styling for click-pinned ego-network arcs (`slot 1`). */
    setPinnedEdgeStyle(style: EdgeStyleOptions): void;
    /** Switches 1-hop click behavior between `'arcs'` overlay and `'isolate'` subgraph dimming. */
    setEgoFocusMode(mode: EgoFocusMode, options?: { focusUnselectedOpacity?: number }): void;
    /** Replaces the collision-culled pill label layer (`null` or `[]` clears). */
    setLabels(labels: ReadonlyArray<LabelSpec> | null, style?: LabelStyleOptions): void;
    /** Updates visual & collision-culling options for `LabelOverlay`. */
    setLabelStyle(style: LabelStyleOptions): void;
    /** Sets additional payload fields (`string[]`, `'all'`, or `null` for active-only default) decoded on `'hover'` for `v0.2` `lanes` archives. */
    setHoverFields(fields: HoverFieldsOption): void;
    /** Returns the configured `'hover'` payload fields (`string[]`, `'all'`, or `null` when using the active-only default). */
    getHoverFields(): ReadonlyArray<string> | 'all' | null;
    on<K extends keyof DeepgraphEventMap>(
        event: K,
        handler: (payload: DeepgraphEventMap[K]) => void
    ): () => void;
    off<K extends keyof DeepgraphEventMap>(
        event: K,
        handler: (payload: DeepgraphEventMap[K]) => void
    ): void;
    destroy(): void;
}

/** Static factory & WebGPU capability probe exported as `Deepgraph` from `src/index.ts`. */
export interface DeepgraphStatic {
    create(container: HTMLElement, options?: DeepgraphOptions): Promise<DeepgraphPlot>;
    isSupported(): boolean;
}
