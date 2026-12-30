# Deepgraph Public JavaScript / TypeScript API (`v0.2.0`)

> **Status:** `v0.2.0` (`npm install deepgraph`; license: `CC-BY-NC-4.0` + commercial license via `erlenbusch@uchicago.edu`).

`Deepgraph` is an embeddable WebGPU compute spatial-pyramid, embedding, and ego-network library for streaming multi-million to billion-point **`.arrowtiles` (`v0.1` and `v0.2` `lanes`)** archives over HTTP Range requests, local `File` handles, or custom byte-range transports (`CustomRangeSource`). Node coordinates come from `.arrowtiles` pyramids, precomputed 2D embeddings (UMAP, NCVis, t-SNE, PCA), or chart axes; browser-resident $O(V + E)$ force-directed layout simulation is intentionally out of scope.

The core library exports **only** `Deepgraph` (`create`, `isSupported`) and pure TypeScript interfaces from `src/index.ts`. It is **100% data-agnostic** (`0` domain-specific column names, projections, or raw-WGSL injection hooks), has **zero dependency on `lil-gui`**, never reads `window.location` or URL query parameters, and never mutates DOM elements outside the host `container` element passed to `Deepgraph.create(...)`.

---

## 1. Quick Start

```ts
import { Deepgraph } from 'deepgraph';

if (!Deepgraph.isSupported()) {
  throw new Error('WebGPU is required');
}

// Host container should have explicit non-zero CSS dimensions (e.g. width: 100%; height: 600px)
const container = document.getElementById('plot')!;

const plot = await Deepgraph.create(container, {
  url: 'https://cdn.example.com/embeddings.arrowtiles',
  encoding: {
    // Omitting x/y uses the archive's spatial quadtree positions automatically
    color: { field: 'clusters_14', scale: 'viridis' },
    size: { field: 'num_of_tokens', domain: [0, 4096], range: [0.5, 3.0] },
  },
});

// Switch to custom 2D chart axes (smooth 2-second WGSL transition), then reset back to spatial positions:
plot.setEncoding({ x: 'num_of_tokens', y: 'turn', color: 'model' });
plot.setEncoding({ x: null, y: null });

// Subscribe to point interactions (9x9 CSS px GPU PickingLayer) & frame telemetry
const offClick = plot.on('click', (hit) => {
  if (!hit) return;
  console.log('Clicked row_id:', hit.rowId, hit.attributes);
});

// Clean up all WebGPU buffers (accumBuffer, slot GPUBuffers, uniforms), Web Workers, and DOM canvas
plot.destroy();
offClick();
```

---

## 2. Static Methods & Factory Options

### `Deepgraph.isSupported() => boolean`

Synchronously checks whether `navigator.gpu` is available in the current browser environment before creating a plot.

### `Deepgraph.create(container, options?) => Promise<DeepgraphPlot>`

Creates a WebGPU canvas inside `container` (which **should have explicit non-zero CSS `width` and `height`**, observed automatically via `ResizeObserver`), initializes the Web Worker pool, and optionally loads an initial `.arrowtiles` source. If `options.url` fails validation, `create()` automatically cleans up all allocated resources before rejecting.

```ts
interface CustomRangeSource {
  key?: string;
  getKey?(): string;
  maxLeafPrefetchBytes?: number;
  getBytes(
    offset: number,
    length: number,
    signal?: AbortSignal,
    etag?: string
  ): Promise<{ data: ArrayBuffer; etag?: string; cacheControl?: string; expires?: string }>;
}

type TileSource = string | File | CustomRangeSource;

type DeepgraphPresetResolver = (
  rawMetadata: Record<string, unknown>,
  source: TileSource
) => DeepgraphPreset | undefined;

interface DeepgraphOptions {
  /** Optional initial `.arrowtiles` URL, browser `File`, or `CustomRangeSource` transport. */
  url?: TileSource;
  /** Initial visual channel encoding (overrides archive `metadata.view` defaults). */
  encoding?: DeepgraphEncoding;
  /** Optional domain preset object OR `(rawMetadata, source) => DeepgraphPreset | undefined` resolver. */
  preset?: DeepgraphPreset | DeepgraphPresetResolver;
  /** Quadtree Z-level overfetch offset relative to `floor(log2(zoom))` (default: `2`). */
  detailOffset?: number;
  /** Maximum decoded tiles retained in the client LRU cache (default: `250`, clamped to `>= 32`). */
  maxTileCache?: number;
  /** Maximum live tile-slot GPU buffer bytes retained in VRAM (default: `512 * 1024 * 1024` = `512 MiB`; whichever of `maxTileCache` or `maxTileCacheBytes` is reached first evicts oldest off-screen `Z >= 3` tiles while always protecting on-screen and `Z = 0..2` foundation tiles; `null` disables the byte cap). */
  maxTileCacheBytes?: number | null;
  /** Optional payload columns to decode and retain in GPU tile buffers across view switches (merged with `preset.keepColumns` and filtered against archive `schemaFields`). */
  keepColumns?: ReadonlyArray<string>;
  /** WebGPU adapter power preference (`'high-performance'` default, or `'low-power'` to prefer integrated GPUs). */
  powerPreference?: 'high-performance' | 'low-power';
  /** Initial canvas left-drag mode (`'pan'` default, `'brush'` 2D box/spotlight lens, or `'lasso'` freehand polygon). */
  interactionMode?: 'pan' | 'brush' | 'lasso';
  /** Temporary drag mode activated when holding `Shift` while left-dragging (`'brush'` default, `'lasso'`, or `'none'`). */
  shiftDragMode?: 'brush' | 'lasso' | 'none';
  /** Eagerly retain per-tile `(row_id, x_u16, y_u16)` indexes in Web Workers for `getSelectedRowIds()` (`false` default; enabled automatically on `setFilteredRowIds`). */
  enableRowIdIndex?: boolean;
  /** Optional cap on `rowIds` / `rowIdsBigInt` materialized per committed brush/lasso (`undefined` = unlimited; `0` skips loaded-tile `row_id` extraction). */
  maxSelectedRowIds?: number;
  /** Initial zero-SQL GPU cross-filter (`rect`, `lasso`, `ranges`, `categories`, `unselectedOpacity`). */
  filter?: DeepgraphFilter | null;
  /** Initial static curved quadratic Bézier graph/kNN arcs (`<= 100,000` `EdgeSpec[]` or `ColumnarEdgeBatch`). */
  edges?: ReadonlyArray<EdgeSpec> | ColumnarEdgeBatch;
  /** Initial visual styling for static `EdgeOverlay` arcs (`slot 0`, defaults: `colorHex: 0x8a94a6`, `opacity: 0.40`, `lengthFade: null`). */
  edgeStyle?: EdgeStyleOptions;
  /** Optional distinct visual styling for hover-preview ego-network arcs (`slot 2`, defaults: `colorHex: 0x7dd3fc`, `opacity: 0.80`). */
  hoverEdgeStyle?: EdgeStyleOptions;
  /** Optional distinct visual styling for click-pinned ego-network arcs (`slot 1`, defaults: `colorHex: 0xfbbf24`, `opacity: 0.86`). */
  pinnedEdgeStyle?: EdgeStyleOptions;
  /** Click behavior for 1-hop ego neighborhoods (`'arcs'` overlay default, or `'isolate'` to ghost unconnected nodes & static links). */
  egoFocusMode?: 'arcs' | 'isolate';
  /** Context opacity (`0..1`, `0.12` default) for unconnected nodes and static edges during `'isolate'` ego focus. */
  focusUnselectedOpacity?: number;
  /** Initial collision-culled overview / node pill labels (`LabelOverlay`). */
  labels?: ReadonlyArray<LabelSpec>;
  /** Initial visual & collision-culling options for `LabelOverlay` pills and click-focus callouts. */
  labelStyle?: LabelStyleOptions;
  /** Optional async or sync 1-hop ego-network / kNN resolver `(hit, trigger, signal) => Promise<EdgeSpec[]> | EdgeSpec[]`. */
  resolveEdges?: EgoEdgeResolver;
  /** Whether `resolveEdges` runs on `'hover'` as well as `'click'` (`true` default). */
  resolveEdgesOnHover?: boolean;
  /**
   * Additional payload fields (`string[]`, `'all'`, or `null`) to decode into `hit.attributes` on `'hover'`
   * for `.arrowtiles v0.2` (`lanes`) archives (`null` / omitted decodes only active visual, filter, and
   * label columns so pointer movement downloads zero unused attribute lanes, while `'click'` and
   * `plot.pickAt(...)` always decode all known `"columns"` lanes).
   */
  hoverFields?: ReadonlyArray<string> | 'all' | null;
  /**
   * Optional async resolver (`D8(2)`) invoked on `'click'` and `plot.pickAt(...)` by default
   * to enrich `{ rowId, attributes }` with cold or dropped free-text columns (e.g. querying a
   * `row_id`-sorted Parquet sidecar). Receives an `AbortSignal` that aborts if superseded by a
   * newer hover, `pointerleave`, `load()`, or `destroy()`.
   */
  resolveRowAttributes?: (
    rowId: number,
    retainedAttributes: Record<string, unknown>,
    rowIdBigInt?: bigint,
    signal?: AbortSignal
  ) => Promise<Record<string, unknown>> | Record<string, unknown>;
  /**
   * Whether `resolveRowAttributes` should also run on `'hover'` picks (`false` default).
   * Keep `false` when `resolveRowAttributes` queries a remote backend or sidecar file so rapid
   * pointer movement never triggers sidecar query storms.
   */
  resolveRowAttributesOnHover?: boolean;
}
```

---

## 3. Declarative Encoding (`DeepgraphEncoding`)

- **Spatial Coordinates by Default:** Omitting `x` and `y` on `create()` / `load()` uses the archive's built-in spatial quadtree coordinates. Calling `plot.setEncoding({ x: null, y: null })` transitions any custom chart axis back to spatial positions without exposing internal tile column names.
- **Multiscale Zoom-Adaptive Density & Optical RGB / Log-Density Resolve (`Phase 8b`):**
  - **Optical Additive RGB (`pipeline: 'optical'`):** Supports two data-agnostic accumulation & tone-mapping paths:
    - **Baseline 16-bit ACES Optical (`opticalTone.fluxModel` omitted):** Evaluates per-point RGB from any `ColorScaleName` (including `'turbo'`) or `CustomColorStops` (`2..16` `0xRRGGBB` stops) + signed `size.domain` (`[min, max]` ascending or `[max, min]` reversed, with optional `size.zoomReveal`), applies `three_aces_filmic` + `linear_to_srgb`, and accumulates 16-bit integer channels (`word0 = R16 | (G16 << 16)`, `word1 = B16 | (fluxTickets16 << 16)`, scale `1.0 = 1024.0`, flux-proportional atomic ticket `ceil(max(rU, gU, bU) / 16) <= 3,840`) resolved via `min(ch, 1024u) / 1024.0` (`0.0000%` stationary shimmer).
    - **Physical Linear-Flux + Lupton `arcsinh` + `"area"` Residual / Sample Gain (`opticalTone.fluxModel` set):** Accumulates additive linear light into `4 × atomic<u32>` (`16 B/px`) storage buffers with energy-conserving Gaussian spread splatting and self-computed live GPU screen-percentile Lupton `arcsinh` stretch (`[4%, 50%, 99.7%]` `(lo, k, w)`, `0` `mapAsync` stalls, `linearPalette: true` by default so categorical swatches match exact legend sRGB colours and numeric ramps evaluate on the flux-weighted mean value). Supports three light weighting modes (`SPEC.md §7.5.6`):
      1. **Every row counts `1` (`size: null`):** Reuses row counts (`n`) and colour sums from any `.arrowtiles v0.2` `"area"` grid — works out of the box with every archive built with `--area auto`.
      2. **Plain numeric weight (`size` column, `pow10` omitted or `0`, requires `stats[size].min >= 0`):** Linear weight equals the column value itself (`unit` auto-derived from `stats` and `totalRows` when omitted). *Archive requirement:* light from a numeric column requires stored sums of that column in `"area"` (`--area auto` only adds the default colour column). On random-order archives (`metadata.priority.kind === 'random'`), `sampleGain` defaults to `'local'` (5×5 smoothed per-cell gain rescaled to exact region totals so categorical and numeric views keep crisp point grain with zero overview squares).
      3. **Logarithmic weight (`size` column and non-zero `pow10`):** Maps `v` to `10^(pow10 * v)` with optional zoom-dependent bright-point knee compression and `grid.split` `"area"` residual subtraction (`Float64`, nullable `range: Int16` guard, atomic `subtractedTileKeys` handover).
  - **Log-Density Points (`'points'` / `D10`):** Both categorical and generic numeric `'points'` modes accumulate into the same `2 × u32` compute buffer and resolve via `log2(1 + count)` brightness with a continuous zoom-adaptive `refCount` (`96 → 1.15` across `Z=0..12+`): categorical Mode 1 packs `word0 = rSum_u16 | (wRgbSum_u16 << 16)` and `word1 = gSum_u16 | (bSum_u16 << 16)` (`Q = 12.0`, `64/64` unique palette colors, `wRgbSum < 5,120` = `2,560` center hits with `0.0000%` shimmer), while numeric Mode 1 accumulates an order-independent `1,024`-level normalized value sum (`word1 = Σ(tU * wVal)`, `prevW < 1,048,576`) and evaluates the colormap on the exact mean scalar in Resolve (`0.0000%` stationary shimmer, `1,024` levels, preventing dense cores from saturating to white).
  - **Continuous Log-Zoom Point Sizing & `'auto'` Exposure/Opacity Semantics:** Rendered point diameter scales smoothly past `zoom = 64` via `pointSize` (`1.0` default) and `zoomBalance` (`0.22` default). When `exposure: 'auto'` or `pointOpacity: 'auto'` is active, gain follows a deterministic `log2(zoom)` curve — preserving the baseline optical exposure/opacity across `Z=0..7` (`zoom <= 36`) and ramping exposure smoothly above `zoom > 36` so deep-zoom starfields (`Z >= 8`) and faint extragalactic overdensities remain crisp without pan-induced brightness pumping.

```ts
type ColorScaleName =
  | 'viridis' | 'plasma' | 'magma' | 'inferno' | 'turbo'
  | 'rdbu' | 'coolwarm' | 'jet';

/** 2..16 RGB hex stops (`0xRRGGBB`) interpolated smoothly on GPU. */
type CustomColorStops = ReadonlyArray<number>;

type AggregationStrategy = 'points' | 'mean_field';

interface DeepgraphEncoding {
  /** Rendering pipeline (`'cartesian'` default, or `'optical'` for 16-bit additive RGB splatting). */
  pipeline?: 'cartesian' | 'optical';
  /** Column name for chart mode, `null` to reset to archive spatial X, or full axis descriptor. */
  x?: string | null | {
    field?: string | null;
    transform?: 'literal' | 'linear';
    domain?: [number, number];
    range?: [number, number];
  };
  /** Column name for chart mode, `null` to reset to archive spatial Y, or full axis descriptor. */
  y?: string | null | {
    field?: string | null;
    transform?: 'literal' | 'linear';
    domain?: [number, number];
    range?: [number, number];
  };
  color?: string | null | {
    field: string;
    scale?: ColorScaleName | CustomColorStops;
    domain?: [number, number];
    invert?: boolean;
  };
  size?: string | null | {
    field: string;
    /** Signed `[start, end]` mapped to `[0..1]` (`[max, min]` reverses polarity so smaller values render larger/brighter). */
    domain?: [number, number];
    range?: [number, number];
    /** Optional `[overviewMinT, deepMinT]` or `ZoomRevealConfig` zoom-progressive low-end reveal in `'optical'` mode (`null`/omitted renders 100% of finite rows). */
    zoomReveal?: [number, number] | ZoomRevealConfig | null;
  };
  /** Optional HDR overview/deep-zoom contrast & exposure curve for `pipeline: 'optical'` (`null`/omitted uses neutral linear sizing and unit exposure). */
  opticalTone?: OpticalToneMapping | null;
  /** Invert the Y axis (`true` for inverted-magnitude / HR diagrams). */
  flipY?: boolean;
  /** Spatial/pixel aggregation mode (`'points'` log-density or `'mean_field'` per-pixel mean). */
  aggregation?: AggregationStrategy;
  /** Point glyph profile in `'points'` mode: `'soft'` radial density kernel (`'soft'` default) or `'disc'` flat-opaque 1px SDF circular node (`<= 20 CSS px`). */
  pointShape?: 'soft' | 'disc';
  /** Painted-pixel area ceiling per frame (`12_000_000` default) for `pointShape: 'disc'` in `'points'` mode (`null` or `<= 0` disables). */
  maxDiscPixels?: number | null;
  /** Explicit 24-bit canvas background color (`0xRRGGBB` or `'#RRGGBB'`, e.g. `'#121621'` slate dark or `'#f8f9fb'` paper light; auto-derives `lightBackground` contrast). */
  backgroundColor?: number | string | null;
  /** Switch canvas background + blending to high-contrast light mode (`false` default). */
  lightBackground?: boolean;
  /** Pixel kernel radius (`0..2`) for `'mean_field'` aggregation. */
  smoothingKernel?: number;
  /** User multiplier on rendered point diameter (`1.0` default). */
  pointSize?: number;
  /** Continuous log-zoom point growth exponent in `pow(zoom, zoomBalance)` (`0.22` default). */
  zoomBalance?: number;
  /** Per-point opacity override (`0..1`), or `'auto'` (`'auto'` default) for zoom-adaptive opacity. */
  pointOpacity?: 'auto' | number;
  /** Tone-mapping exposure multiplier, or `'auto'` (`'auto'` default). */
  exposure?: 'auto' | number;
}

interface OpticalFluxModel {
  pow10?: number;
  unit?: number;
  sampleGain?: boolean | 'tile' | 'local';
  brightCompression?: boolean;
  brightKnee?: {
    base: number;
    log10ZoomSlope?: number;
    limit?: number;
    exponent?: number;
    deepZoomLog10Range?: [number, number];
    minGate?: number;
  };
  spread?: {
    baseSigma?: number;
    deepSigmaAdd?: number;
    brightGrow?: number;
    maxSigma?: number;
  };
}

interface OpticalArcsinhStretch {
  gamma?: number;
  saturation?: number;
  linearPalette?: boolean;
  blackPoint?: number;
  whiteRange?: number;
  peakWeight?: number;
  stretchK?: number;
  maxK?: number;
  topScale?: number;
  highlightKnee?: number;
}
```

### Graph Edges & Screen-Space Pill Labels (`EdgeStyleOptions`, `LabelSpec`, `LabelStyleOptions`)

```ts
interface EdgeStyleOptions {
  width?: number | [number, number];
  weightDomain?: [number, number];
  curvature?: number;
  /** Base opacity (`0.40` default for static edges, `0.80` for hover arcs, `0.86` for click-pinned arcs). */
  opacity?: number;
  /** Default `0xRRGGBB` tint (`0x8a94a6` slate-grey default for static edges, `0x7dd3fc` for hover arcs, `0xfbbf24` for pinned arcs). */
  colorHex?: number;
  directed?: boolean;
  animatePulse?: boolean;
  filterMode?: 'auto' | 'both' | 'either' | 'ignore';
  layer?: 'auto' | 'below' | 'above';
  colorMode?: 'uniform' | 'source' | 'target' | 'gradient';
  /** Opt-in screen-space CSS-pixel length fade `[nearCssPx, farCssPx]` for static background edges (`null` / off by default; never fades hover or click-pinned ego arcs). */
  lengthFade?: [number, number] | null;
  /** Minimum opacity multiplier (`0..1`, `0.15` default) at `>= lengthFade[1]` CSS pixels. */
  lengthFadeMinAlpha?: number;
}

interface LabelSpec {
  id?: number | bigint | string;
  text: string;
  x: number;
  y: number;
  attributes?: Record<string, unknown>;
  priority?: number;
  colorHex?: number;
  kind?: 'cluster' | 'node';
  zoomRange?: [number, number];
}

interface LabelStyleOptions {
  maxVisible?: number;
  collisionPaddingPx?: number;
  fontSizePx?: number;
  autoFocusLabels?: boolean;
  labelField?: string | null;
  maxFocusNeighbors?: number;
}
```

---

## 4. Instance Methods (`DeepgraphPlot`)

| Method | Signature | Description |
| :--- | :--- | :--- |
| **`load`** | `load(source: TileSource, opts?: LoadDatasetOptions): Promise<DatasetMetadataSummary>` | Disposes previous dataset GPU buffers, validates the `.arrowtiles` (`v0.1`, `v0.2`, or legacy `v0.0`) archive using a single `PMTiles` instance and monotonic load-generation token (rejecting superseded in-flight loads with `DOMException(..., 'AbortError')`), resolves `opts.preset`, and streams active columns lazily. |
| **`setEncoding`** | `setEncoding(encoding: DeepgraphEncoding): void` | Updates visual channel mappings, axis/color/size domains, `flipY`, or aggregation mode. Axis changes animate smoothly over 2 seconds in WGSL; domain/scale tweaks apply in `0 ms` via GPU uniforms. |
| **`getEncoding`** | `getEncoding(): DeepgraphEncoding` | Returns a copy of the active declarative encoding. |
| **`setViewOptions`** | `setViewOptions(patch: ViewOptionsPatch): void` | Low-level pipeline (`'cartesian' \| 'optical'`), channel/domain, multiscale (`pointSize`, `zoomBalance`, `pointOpacity`, `exposure`), and `detailOffset` controls. |
| **`getViewState`** | `getViewState(): ViewStateSnapshot` | Returns a read-only snapshot of active view parameters (including canonical `effectiveFlipY`, `pointSize`, `zoomBalance`, `pointOpacity`, and `exposure`). |
| **`getDensityInfo`** | `getDensityInfo(): DensityInfo` | Reports whether the active picture represents all archive rows (`'exact'` — either `'all_rows_loaded'` when every row of the dataset is loaded and drawn, or `'area_counts_and_sums'` once covering `"area"` grids are active on screen), a count-scaled Horvitz–Thompson estimate under a row filter or unsummarized `size` column (`'estimate'` — `'row_filter'` or `'missing_column_sums'`, gated on `"area"` grids being active on screen), or loaded rows only (`'loaded_only'` — `'no_dataset'`, `'area_loading'`, `'area_failed'`, `'no_area_summaries'`, `'non_spatial_axes'`, `'points_mode'`, `'row_filter_uncorrected'`, or `'missing_summary_lane'`), alongside `message`, `loadedRows`, and `totalRows`. |
| **`getMetadata`** | `getMetadata(): DatasetMetadataSummary \| null` | Returns parsed archive metadata (`format`, `version`, `tiling`, `archiveMaxZoom`, `totalRows`, `droppedColumns`, `schemaFields`, `stats`, `categories`, `dataBounds`, `areaColumns`, `splitAreaColumns`, `groupsColumns`). |
| **`getCategories`** | `getCategories(field: string): string[] \| undefined` | Returns ordered category labels (`0..K-1`) for a categorical column. |
| **`getCategoryCounts`** | `getCategoryCounts(field: string): Promise<CategoryCountsSummary \| null>` | Returns whole-table (`stats[field].counts`) and per-loaded-tile own-row category counts (`groups[field].lane` on `v0.2` archives). |
| **`getCategoryColorHex`** | `getCategoryColorHex(index: number): number` | Returns the deterministic 24-bit RGB hex color (`0xRRGGBB`) for category `index` (`0..63` palette + golden-ratio HSV above `64`). |
| **`getViewport`** | `getViewport(): { x: number; y: number; zoom: number }` | Returns current viewport center `(x, y)` in **data coordinates** (`dataBounds` when spatial, active axis `domain` on chart axes) and camera `zoom`. |
| **`setViewport`** | `setViewport(vp: { x?: number; y?: number; zoom?: number }): void` | Pans/zooms the viewport using **data coordinates** `(x, y)` and magnification `zoom`. |
| **`fitView`** | `fitView(): void` | Resets camera center and zoom to frame the full active dataset bounds. |
| **`pickAt`** | `pickAt(cssX: number, cssY: number): Promise<PointHitEvent \| null>` | Dispatches a `9×9 CSS px` GPU picking pass around `(cssX, cssY)` (`1 KB` `slotBestHit` buffer, breaking ties by coarser zoom `z` then `rawRowIdx`)—plus symmetric distance-aware hit-testing against visible 1-hop `HighlightOverlay` neighbor markers (including unloaded deep-pyramid neighbors)—and decodes `row_id` + retained/sidecar columns on demand (skipping filtered-out and dimmed context points). |
| **`setInteractionMode` / `getInteractionMode`** | `setInteractionMode(mode: 'pan' \| 'brush' \| 'lasso'): void` | Switches left-drag canvas pointer mode (`'pan'` default; `Shift+drag` triggers `shiftDragMode`, and dragging inside an active `'brush'` rectangle translates it smoothly as a spotlight lens). |
| **`setFilter` / `getFilter`** | `setFilter(filter: DeepgraphFilter \| null): void` | Applies or clears a zero-SQL GPU cross-filter (`rect`, `lasso`, `ranges`, `categories`, `unselectedOpacity`) evaluated at `60–180 FPS` inside `@binding(10)` uniforms (using a 2-pass premultiplied resolve when `unselectedOpacity > 0` in Mode `0`/`1`, and hard-culling Mode `2` mean fields). **Note (`v0.2.0`):** omitting `unselectedOpacity` on a `setFilter(...)` call resets unselected points and static edges to the `0` (hard-hide) default rather than inheriting a prior filter's fade opacity. |
| **`canApplyFilterOnGpu`** | `canApplyFilterOnGpu(filter: DeepgraphFilter \| null): boolean` | Returns `true` when `filter` fits completely within the GPU uniform fast path (`<= 6` GPU-resident range slots including up to `2` idle spatial slots, and `<= 2` categorical columns with `< 512` codes). |
| **`setFilteredRowIds`** | `setFilteredRowIds(ids: Iterable<number \| bigint \| string> \| Uint32Array \| BigUint64Array \| null): Promise<void>` | Compiles per-slot `32 KiB` (`262,144`-bit, `vec4<u32>`-aligned) `@binding(11)` visibility bitmasks in Web Workers (`0` main-thread $O(N)$ loops; lazily allocated and `.destroy()`ed when cleared). |
| **`clearSelection`** | `clearSelection(): void` | Clears any active interactive `rect`/`lasso` selection, selected/neighbor point rings, and click-pinned + hover ego-graph arcs. |
| **`getSelectedRowIds`** | `getSelectedRowIds(maxCount?: number): Promise<{ rowIds: number[]; rowIdsBigInt: bigint[]; totalMatched: number; truncated: boolean }>` | Queries loaded visible spatial tiles in Web Workers (intersected with any active `setFilteredRowIds` bitmask, capped to `maxCount` / `options.maxSelectedRowIds` without main-thread `Set<bigint>` allocation) for `row_id`s matching the active spatial brush/lasso or clicked point. On non-spatial chart axes (or to query all `N` rows including unloaded deep tiles), evaluate `PointSelectEvent.clause` in DuckDB/Mosaic. |
| **`setEdges` / `setEdgeStyle` / `setHoverEdgeStyle` / `setPinnedEdgeStyle`** | `setEdges(edges: ReadonlyArray<EdgeSpec> \| ColumnarEdgeBatch, style?: EdgeStyleOptions): void` | Renders up to `100,000` anti-aliased curved quadratic Bézier arcs per layer across 3 independent dynamic-uniform slots (`static`, `pinnedEgo`, `hoverEgo` — `3 × 256 B = 768 B`) using 34-vertex `triangle-strip` ribbons (`0` storage buffers, `layer: 'auto' \| 'below' \| 'above'` zero-extra-texture node layering, `colorMode: 'uniform' \| 'source' \| 'target' \| 'gradient'` `48 B`-stride endpoint color interpolation, opt-in static `lengthFade`, `@binding(1)` 180 FPS brush/lasso cross-filtering, and up to `2,048` 1-hop neighbor click-to-hop targets). **Note (`v0.2.0`):** passing `style` to `setEdges(edges, style)` styles static edges (`slot 0`) only, whereas `setEdgeStyle(style)` updates static edges and propagates shared geometric/layer defaults (`width`, `weightDomain`, `curvature`, `directed`, `animatePulse`, `filterMode`, `layer`, `colorMode`) to hover/pinned ego arcs not explicitly overridden via `hoverEdgeStyle`/`setHoverEdgeStyle` or `pinnedEdgeStyle`/`setPinnedEdgeStyle`. |
| **`setEgoFocusMode`** | `setEgoFocusMode(mode: 'arcs' \| 'isolate', opts?: { focusUnselectedOpacity?: number }): void` | Switches 1-hop click focus between `'arcs'` overlay and `'isolate'` subgraph isolation (retaining dual worker `userFilter` + `egoFilter` slots with `O(1)` uniform static-edge dimming, two-tier `+2048u` single-click focus hopping, and two-band contrast halo rings). |
| **`setLabels` / `setLabelStyle`** | `setLabels(labels: ReadonlyArray<LabelSpec> \| null, style?: LabelStyleOptions): void` | Updates the zero-mutation `0×0`-anchored screen-space pill `LabelOverlay` inside `container` (`0` mutations to `container.style`, pre-clamped greedy AABB collision culling with `0` pairwise overlaps, active filter & `row_id` membership evaluation, off-screen frustum rejection, 2-second chart transition interpolation, and automatic `labelField` click-focus callouts). |
| **`setHoverFields` / `getHoverFields`** | `setHoverFields(fields: ReadonlyArray<string> \| 'all' \| null): void` | Configures which extra payload fields are decoded into `hit.attributes` on `'hover'` for `.arrowtiles v0.2` (`lanes`) archives (`['model', 'language']`, `'all'` for every `"columns"` lane, or `null` for the active-columns-only default). |
| **`on` / `off`** | `on(event, handler): () => void` / `off(event, handler): void` | Subscribes or unsubscribes from typed events (`click`, `hover`, `select`, `brush`, `telemetry`, `density`, `load`, `error`). `on(...)` returns an unsubscribe function. |
| **`destroy`** | `destroy(): void` | Cancels any in-flight `load()`, terminates Web Workers, destroys all `TileGpuStore`, `ComputeRasterizer`, `FilterGpuResources`, `PickingLayer`, `EdgeOverlay`, `SelectionOverlay`, and `HighlightOverlay` `GPUBuffer`s, unconfigures the WebGPU swapchain context, calls `device.destroy()`, removes `ResizeObserver` & pointer/wheel listeners, and removes `<canvas>` and `.dg-label-anchor` (`LabelOverlay`) from `container`. |

---

## 5. Events (`plot.on(...)`)

| Event | Payload Type | Semantics |
| :--- | :--- | :--- |
| `'load'` | `DatasetMetadataSummary` | Fired when `load(...)` completes (and refreshed internally if a legacy `v0.0` tile provides lazy category dictionaries). |
| `'telemetry'` | `TelemetrySnapshot` | Fired every `~250 ms`, also while idle (nothing is redrawn when nothing changes; `fps` and timings then repeat the last measured values), with frame timings, active tile/point counts, `activeStaticEdges`, `activeEgoEdges`, `edgeGpuMB`, `edgesTruncated`, live tile VRAM bytes, `cpuPoolMB` (including retained `EdgeOverlay` CPU buffers), `coldBootMs`, and steady-state `sloP95Ms`. |
| `'density'` | `DensityInfo` | Fired whenever `DensityInfo.kind` or `DensityInfo.reason` changes across `load`, `"area"` summary settlement (`'area_loading' -> 'exact' \| 'estimate'`), `"area"` retry exhaustion (`'area_loading' -> 'area_failed'`) and `15 s` automatic self-heal recovery (`'area_failed' -> 'exact' \| 'estimate'`), full dataset tile upload (`'all_rows_loaded'`), `setEncoding`, `setViewOptions`, `setFilter`, `setFilteredRowIds`, or axis transition completion (deduplicated so stationary frames, background retry attempts on a dead server, and panning/zooming never re-emit duplicate adjacent states). |
| `'error'` | `Error` | Fired on uncaptured WebGPU device errors, point-decode / `resolveRowAttributes` exceptions, total tile/column load failures (when no visible tile could load after retry exhaustion), or fatal render-loop errors. |
| `'click'` | `PointHitEvent \| null` | Triggered on `< 4 CSS px` pointer clicks via the `9×9 CSS px` GPU `PickingLayer` (or symmetric distance-aware click-to-hop on a highlighted 1-hop neighbor marker, including unloaded deep-pyramid neighbors), returning `{ rowId: number, rowIdBigInt?: bigint, screenX, screenY, dataX, dataY, spatialX, spatialY, attributes }` (with **all** known `"columns"` lanes decoded on both `v0.1` and `v0.2` archives) or `null` on empty space. |
| `'hover'` | `PointHitEvent \| null` | Throttled (`45 ms`), single-in-flight pointer-hover hit event (dispatched when at least one `'hover'` listener is attached, `resolveEdgesOnHover` is active, or 1-hop neighbor markers are rendered). Renders the cyan hover ring immediately from GPU winner coordinates (`0 ms` network wait), deduplicates repeated hovers over the same point, reuses a byte-capped (`<= 256` pieces / `<= 24 MiB`) compressed-piece LRU + 1-tile worker Arrow `Table` cache (`O(1)` consecutive intra-tile lookups), cancels stale decodes via `AbortSignal`, and clears automatically (`hover: null`) on `pointerleave`. **Payload fields (`v0.1` vs. `v0.2`):** on `.arrowtiles v0.1` (monolithic single-table tiles), `hit.attributes` includes all schema payload columns because the full tile piece is already fetched; on `.arrowtiles v0.2` (`lanes` archives), `'hover'` by default decodes only the active visual, filter, and `labelField` columns (plus any columns sharing their lane) so moving the pointer across tiles downloads zero unused attribute lanes. Applications with hover cards that need extra fields on `v0.2` can specify `hoverFields: ['model', 'language', ...]` (or `hoverFields: 'all'`) in `DeepgraphOptions`, `LoadDatasetOptions`, or `DeepgraphPreset`, or update them dynamically via `plot.setHoverFields(...)`. |
| `'select'` | `PointSelectEvent` | Emitted on committed point click, `pointerup` after `'brush'`/`'lasso'` drag, or brush clear (`{ points, clause?: SelectionGeometryClause, rowIds?, rowIdsBigInt?, totalMatched?, rowIdsTruncated? }`). |
| `'brush'` | `SelectionGeometryClause` | Throttled (`16 ms`) live selection geometry (`kind: 'rect' \| 'lasso' \| 'none'`, `xField`, `yField`, `rect`, `lasso`) emitted during interactive drag. |

---

## 5b. Hybrid UW Mosaic Integration (`deepgraph/mosaic`)

`deepgraph/mosaic` is an optional peer-dependency subpath (`@uwdata/mosaic-core`, `@uwdata/mosaic-sql`) that adds `0 B` to `deepgraph` and `deepgraph/standalone`:

```ts
import { Deepgraph } from 'deepgraph';
import { DeepgraphMosaicClient, buildLassoDuckDbSql } from 'deepgraph/mosaic';
import { Selection, coordinator } from '@uwdata/mosaic-core';

const brush = Selection.crossfilter();
const client = new DeepgraphMosaicClient({
  plot,
  table: 'conversations',
  rowIdColumn: 'row_id',
  xColumn: 'x_umap',
  yColumn: 'y_umap',
  as: brush,
  filterBy: brush,
  coordinator: coordinator(),
  unselectedOpacity: 0.08,
});
```

- **Path A (`0` SQL queries, `< 0.25 ms`):** Interval, categorical (`<= 512` codes), and 2D brush/lasso predicates targeting GPU-resident columns (`canApplyFilterOnGpu(filter) === true`) execute directly on `@binding(10)` uniforms with zero database round-trips.
- **Path B (DuckDB `row_id` Escape Hatch):** Cold/text columns (`ILIKE`), `OR`-unions, or high-cardinality predicates automatically query `SELECT row_id FROM <table> WHERE <predicate>` through the Mosaic `Coordinator` and compile `@binding(11)` `32 KiB` worker bitmasks.
- **Outbound Lasso Pushdown:** `buildLassoDuckDbSql(xCol, yCol, points)` simplifies $> 64$-vertex freehand lassos via Ramer–Douglas–Peucker (`simplifyRdpPolygon`, matching WebGPU's `<= 64`-vertex polygon) and emits an axis-aligned `BETWEEN` zonemap pushdown guard plus a division-free inline SQL even-odd polygon test (requiring zero DuckDB C++ extensions).

---

## 6. Dataset Presets (`DeepgraphPreset`)

Applications can supply default fallback bounds, fallback column stats, initial `renderPipeline` (`'cartesian' | 'optical'`), and `defaultEncoding` via `DeepgraphPreset` (with deterministic precedence `options.encoding > preset.defaultEncoding > metadata.view > archive stats`):

```ts
const skySurveyPreset: DeepgraphPreset = {
  name: 'sky-survey',
  fallbackRootBounds: { minX: -2.0, maxX: 2.0, minY: -1.0, maxY: 1.0 },
  renderPipeline: 'optical',
  keepColumns: [
    'phot_g_mean_mag',
    'bp_rp',
    'parallax',
    'pmra',
    'pmdec',
    'radial_velocity',
    'teff_gspphot',
  ],
  defaultEncoding: {
    flipY: false,
    color: {
      field: 'bp_rp',
      scale: [0x1122aa, 0x55aadd, 0xffffff, 0xff9900, 0xcc2200],
      domain: [-5.0, 5.0],
    },
    size: {
      field: 'phot_g_mean_mag',
      domain: [21.0, 0.0],
      zoomReveal: [7 / 21, -1 / 21],
    },
  },
};
```

---

## 7. Packaging, Runtime Dependencies & Worker / WASM Resolution (`Phase 8`)

### Package Entry Points (`package.json`)

- **`"exports"`:**
  - **`"."`** (`import { Deepgraph } from 'deepgraph'`): `{ "types": "./dist/index.d.ts", "import": "./dist/index.js" }` — **Bundler entry** externalizing main-thread runtime dependencies (`pmtiles`, `p-queue`, `fflate`, `@uwdata/flechette`, `@bokuweb/zstd-wasm`) with **`0 B` main-thread Arrow parser weight** while keeping `dist/assets/pmtiles.worker-*.js` (`@uwdata/flechette` + base64 `zstd.wasm`) self-contained.
  - **`"./standalone"`** (`import { Deepgraph } from 'deepgraph/standalone'`): `{ "types": "./dist/index.d.ts", "import": "./dist/standalone.js" }` — **Single-file zero-build standalone entry** bundling all runtime dependencies AND inlining the Web Worker as a cached `Blob` URL (`URL.createObjectURL`), working directly from `<script type="module">` HTML pages ([`examples/embed.html`](../examples/embed.html)), `blob:` URLs, `esm.sh`, and Jupyter `anywidget` notebooks.
  - **`"./mosaic"`** (`import { DeepgraphMosaicClient, buildLassoDuckDbSql } from 'deepgraph/mosaic'`): `{ "types": "./dist/mosaic.d.ts", "import": "./dist/mosaic.js" }` — **Optional UW Mosaic adapter** externalizing `@uwdata/mosaic-core` and `@uwdata/mosaic-sql` with structural TypeScript declarations (`0` leaked `@duckdb/duckdb-wasm` or `@uwdata/flechette` `.d.ts` imports).
- **`"main"` / `"module"`:** `"./dist/index.js"` (`"type": "module"`, `"sideEffects": false`)
- **`"types"`:** `"./dist/index.d.ts"` (emitted with `"rootDir": "./src"` and `"stripInternal": true`, rewritten to `.js` relative specifiers so standard downstream TypeScript projects pass `tsc --noEmit` under both `bundler` and `nodenext` without `allowImportingTsExtensions` or `@webgpu/types`)
- **`"license"`:** `"CC-BY-NC-4.0"` (free for non-commercial use; commercial use requires a separate license via `erlenbusch@uchicago.edu` — see `LICENSE` and `NOTICE`; `"name": "deepgraph"`, `"files": ["dist", "docs/API.md", "LICENSE", "NOTICE"]`)

### Build & Verification Commands

| Script | Output / Check |
| :--- | :--- |
| `npm run build` / `npm run build:lib` | Builds the externalized bundler entry (`dist/index.js` + self-contained `dist/assets/pmtiles.worker-*.js`), single-file standalone entry (`dist/standalone.js` with cached `Blob` worker), and optional UW Mosaic adapter (`dist/mosaic.js`), and emits verified TypeScript declarations (`dist/index.d.ts`, `dist/lib/types.d.ts`, `dist/mosaic.d.ts`). |
| `npm run verify:types` | Runs external consumer `tsc --noEmit` under both `"moduleResolution": "bundler"` and `"moduleResolution": "nodenext"` (`allowImportingTsExtensions` disabled, `skipLibCheck: false`, `types: []`, testing `"."`, `"./standalone"`, and `"./mosaic"` without requiring `@uwdata/mosaic-*` installed) **plus** a real `vite build` consumer application. |
| `npm run test:unit` | Runs fast Node.js (`node:test`) unit tests covering `@uwdata/flechette` worker IPC codecs (`Utf8View`, `Decimal128`, `Timestamp`, `Date32`, `Float16`, `Dictionary`, `BigInt > 2^53-1`, `1D RTO` `colOrigins`, Zstd bomb rejection), `ViewState`, Ramer–Douglas–Peucker lasso simplification, `32 KiB` `u32`/`u64` bitmask slicing, and `DeepgraphMosaicClient` Path A/Path B + division-free DuckDB SQL. |
| `npm run build:demo` | Builds the standalone interactive `lil-gui` demo application into `dist-demo/` (`copyPublicDir: false`). |
| `npm run test:e2e` | Runs the 10 fast Playwright WebGPU specs (`library-embed`, `phase8b-hdr-density`, `picking-layer`, `brush-mosaic`, `ego-edges`, `network-aesthetics`, `view-transitions`, `marimo-anywidget`, `idle-redraw`, `reference-images`) on Intel iGPU against `< 5 MiB` sample archives in sibling `../arrowtiles/samples/`. |
| `npm run test:e2e:heavy` | Runs the 5-gate VRAM & LRU lifecycle stress suite (`gpu-vram-lifecycle.spec.ts`) against local `public/gaia_full.arrowtiles` (or `DEEPGRAPH_GAIA_FILE`) and `../arrowtiles/samples/lmsys_d7_proportional_25k.arrowtiles`. |

### Bundled vs. Externalized Dependencies & Zero-Config Worker / WASM Loading

- **Zero Demo Dependencies in `dist/`:** `lil-gui` (`MIT`) is a `devDependency` used exclusively by `apps/gaia/` (`0 B` in `dist/`).
- **Clean Bundler Deduplication (`dist/index.js`) + Single-File Standalone (`dist/standalone.js`):** Downstream bundlers consume `dist/index.js` (`pmtiles` `BSD-3-Clause`, `p-queue` `MIT`, `fflate` `MIT`, `@uwdata/flechette` `BSD-3-Clause`, `@bokuweb/zstd-wasm` `MIT`) with zero main-thread Arrow parser weight, while zero-build HTML pages, CDNs, and `anywidget` notebooks import `dist/standalone.js`.
- **Self-Contained Worker + Inlined `zstd.wasm`:**
  1. `dist/index.js` instantiates its Web Worker pool via `new Worker(new URL("assets/pmtiles.worker-*.js", import.meta.url), { type: "module" })` (`0` bare specifiers, inlined `data:application/wasm;base64,...` `zstd.wasm`), while `dist/standalone.js` inlines that worker directly as a cached `Blob` URL (`0` secondary network asset fetches).
  2. Consumers never hit broken `/assets/*.wasm` 404s or need custom worker/WASM bundler plugins.
