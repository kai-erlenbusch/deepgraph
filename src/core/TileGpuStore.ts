import type { TileData } from '../PMTilesClient.ts';
import type {
    BoundingBox,
    ColorScaleName,
    CustomColorStops,
    OpticalToneMapping,
    PointShape,
    ZoomRevealSpec,
} from '../lib/types.ts';
import {
    FILTER_FLAG_HAS_CAT0,
    FILTER_FLAG_HAS_CAT1,
    FILTER_FLAG_HAS_LASSO,
    FILTER_FLAG_HAS_RECT,
    GLOBAL_FILTER_UNIFORM_BYTES,
    MAX_GPU_CATEGORY_CODES,
    packGlobalFilterUniforms,
    pointInPolygon2D,
    type AxisProjectionContext,
    type FilterGpuResources,
} from './FilterGpuResources.ts';
import type { Camera2D } from './Renderer.ts';
import {
    isNeutralSingleColorConfig,
    tileKeyOverlapsNormBounds,
    type NormAreaBounds,
} from './areaDensityPlan.ts';

export const DEFAULT_MAX_DISC_PIXELS = 12_000_000;
const MAX_TILE_SAMPLE_ROWS = 256;
/** Wall-clock duration (`ms`) to finish easing `currentDiscScaleFactor` to `lastTargetDiscScaleFactor` once view/tiles stop changing. */
const DISC_SCALE_SETTLE_MS = 280;

export function normalizeMaxDiscPixels(raw: number | null | undefined): number | null {
    if (raw === null) return null;
    if (raw === undefined) return DEFAULT_MAX_DISC_PIXELS;
    if (typeof raw !== 'number' || !Number.isFinite(raw) || raw <= 0) return null;
    return Math.max(10_000, raw);
}

export function pcgHash01(vIn: number): number {
    const state = (Math.imul(vIn >>> 0, 747796405) + 2891336453) >>> 0;
    const shift = ((state >>> 28) + 4) >>> 0;
    const word = Math.imul((state >>> shift) ^ state, 277803737) >>> 0;
    const res = ((word >>> 22) ^ word) >>> 0;
    return res / 4294967295.0;
}

export function smoothstep01(edge0: number, edge1: number, x: number): number {
    const t = Math.max(0.0, Math.min(1.0, (x - edge0) / Math.max(1e-6, edge1 - edge0)));
    return t * t * (3.0 - 2.0 * t);
}

export function computeRtcAxis(
    axis: InternalAxisConfig,
    tileOffsetX: number,
    tileOffsetY: number,
    tileScale: number,
    isYAxis: boolean,
    camLeftOrTop: number
): { base: number; step: number } {
    const isSpatial = axis.field === 'x_u16' || axis.field === 'y_u16';
    const domSpan = axis.domain[1] - axis.domain[0];
    const safeDomSpan = Math.abs(domSpan) < 1e-12 ? 1.0 : domSpan;
    if (!isSpatial) {
        const worldSpan = axis.range[1] - axis.range[0];
        if (Math.abs(worldSpan) < 1e-12) {
            return {
                base: isYAxis ? camLeftOrTop - axis.range[0] : axis.range[0] - camLeftOrTop,
                step: 0.0,
            };
        }
        const worldScale = worldSpan / safeDomSpan;
        const camAnchorData = axis.domain[0] + (camLeftOrTop - axis.range[0]) / worldScale;
        return {
            base: camAnchorData,
            step: isYAxis ? -worldScale : worldScale,
        };
    }
    const isY16 = axis.field === 'y_u16';
    const tileOff = isY16 ? tileOffsetY : tileOffsetX;
    const worldScale = (axis.range[1] - axis.range[0]) / safeDomSpan;
    const worldTile0 = axis.range[0] + (tileOff - axis.domain[0]) * worldScale;
    if (isYAxis) {
        return {
            base: camLeftOrTop - worldTile0,
            step: -tileScale * worldScale,
        };
    }
    return {
        base: worldTile0 - camLeftOrTop,
        step: tileScale * worldScale,
    };
}

export function resolveEncodingFlags(tileStore: TileGpuStore, scaleId = 0) {
    const computeMode = tileStore.computeMode;
    const isOptical = computeMode === 0;
    const cfg = tileStore.currentConfig;
    const prevCfg = tileStore.previousConfig;
    const xAxis = cfg.x;
    const yAxis = cfg.y;
    const colorField = cfg.color.field;
    const sizeField = cfg.size.field;
    const isXSpatial = xAxis.field === 'x_u16' || xAxis.field === 'y_u16';
    const isYSpatial = yAxis.field === 'y_u16' || yAxis.field === 'x_u16';
    const isXLiteral = !isXSpatial && xAxis.transform === 'literal';
    const isYLiteral = !isYSpatial && yAxis.transform === 'literal';
    const xIsY16 = xAxis.field === 'y_u16';
    const yIsX16 = yAxis.field === 'x_u16';
    const isTransitioning = tileStore.isTransitioning;
    const prevIsXSpatial = prevCfg.x.field === 'x_u16' || prevCfg.x.field === 'y_u16';
    const prevIsYSpatial = prevCfg.y.field === 'y_u16' || prevCfg.y.field === 'x_u16';
    const prevIsXLiteral = !prevIsXSpatial && prevCfg.x.transform === 'literal';
    const prevIsYLiteral = !prevIsYSpatial && prevCfg.y.transform === 'literal';
    const prevXIsY16 = prevCfg.x.field === 'y_u16';
    const prevYIsX16 = prevCfg.y.field === 'x_u16';
    const dict = colorField ? tileStore.categoricalDictionaries[colorField] : undefined;
    const dictLen = dict ? dict.length : 0;
    const isCategorical = dictLen > 0;
    const colorSrc = colorField === 'x_u16' ? 1 : colorField === 'y_u16' ? 2 : 0;
    const sizeSrc = sizeField === 'x_u16' ? 1 : sizeField === 'y_u16' ? 2 : 0;
    const isDiscShape = !isOptical && computeMode === 1 && tileStore.pointShape === 'disc';
    const isNeutralColor = tileStore.isNeutralColorActive();
    const flags =
        (isXSpatial ? 1 : 0) |
        (isYSpatial ? 2 : 0) |
        (isCategorical ? 4 : 0) |
        (scaleId << 8) |
        (xIsY16 ? 4096 : 0) |
        (yIsX16 ? 8192 : 0) |
        (colorSrc << 14) |
        (sizeSrc << 16);
    const baseExtraFlags =
        ((tileStore.hasZoomReveal && !tileStore.isLinearFluxMode0 ? 4 : 0) |
            (isDiscShape ? 8 : 0) |
            (isNeutralColor ? 256 : 0) |
            (isTransitioning ? 65536 : 0) |
            (prevIsXSpatial ? 131072 : 0) |
            (prevIsYSpatial ? 262144 : 0) |
            (prevXIsY16 ? 524288 : 0) |
            (prevYIsX16 ? 1048576 : 0) |
            (isXLiteral ? 1 << 21 : 0) |
            (isYLiteral ? 1 << 22 : 0) |
            (prevIsXLiteral ? 1 << 23 : 0) |
            (prevIsYLiteral ? 1 << 24 : 0)) >>>
        0;
    return [
        computeMode,
        isOptical,
        cfg,
        prevCfg,
        xAxis,
        yAxis,
        colorField,
        sizeField,
        isXSpatial,
        isYSpatial,
        isTransitioning,
        prevIsXSpatial,
        prevIsYSpatial,
        dictLen,
        isCategorical,
        colorSrc,
        sizeSrc,
        isDiscShape,
        flags,
        baseExtraFlags,
    ] as const;
}

export function packSlotDomainRangeUniforms(
    uF32: Float32Array,
    base: number,
    cfg: InternalEncodingConfig,
    prevCfg: InternalEncodingConfig
): void {
    uF32[base + 16] = cfg.x.domain[0];
    uF32[base + 17] = cfg.x.domain[1];
    uF32[base + 18] = cfg.x.range[0];
    uF32[base + 19] = cfg.x.range[1];
    uF32[base + 20] = cfg.y.domain[0];
    uF32[base + 21] = cfg.y.domain[1];
    uF32[base + 22] = cfg.y.range[0];
    uF32[base + 23] = cfg.y.range[1];
    uF32[base + 24] = cfg.color.domain[0];
    uF32[base + 25] = cfg.color.domain[1];
    uF32[base + 26] = cfg.size.domain[0];
    uF32[base + 27] = cfg.size.domain[1];
    uF32[base + 28] = cfg.size.range[0];
    uF32[base + 29] = cfg.size.range[1];
    uF32[base + 44] = prevCfg.x.domain[0];
    uF32[base + 45] = prevCfg.x.domain[1];
    uF32[base + 46] = prevCfg.x.range[0];
    uF32[base + 47] = prevCfg.x.range[1];
    uF32[base + 48] = prevCfg.y.domain[0];
    uF32[base + 49] = prevCfg.y.domain[1];
    uF32[base + 50] = prevCfg.y.range[0];
    uF32[base + 51] = prevCfg.y.range[1];
}

function projectSampleNonSpatialRtc(
    val: number,
    domMin: number,
    domMax: number,
    rtcAnchorOrOffset: number,
    rtcScale: number,
    isLiteral: boolean
): number {
    if (Math.abs(rtcScale) < 1e-20) {
        return rtcAnchorOrOffset;
    }
    let v = val;
    if (!isLiteral) {
        const lo = Math.min(domMin, domMax);
        const hi = Math.max(domMin, domMax);
        v = Math.max(lo, Math.min(hi, val));
    }
    return (v - rtcAnchorOrOffset) * rtcScale;
}

export type BuiltinColorScaleName = ColorScaleName;

export type AnyColorScaleName = BuiltinColorScaleName | CustomColorStops;

/** Parses `0xRRGGBB` numbers or `'#RGB'` / `'#RRGGBB'` / `'0xRRGGBB'` strings into a 24-bit integer, or `null`. */
export function parseColorHex24(input: number | string | null | undefined): number | null {
    if (input === null || input === undefined) return null;
    if (typeof input === 'number') {
        if (!Number.isFinite(input)) return null;
        return Math.max(0, Math.min(0xffffff, Math.trunc(input))) >>> 0;
    }
    if (typeof input === 'string') {
        const s = input.trim();
        if (!s) return null;
        const hexBody = s.startsWith('#')
            ? s.slice(1)
            : s.startsWith('0x') || s.startsWith('0X')
              ? s.slice(2)
              : s;
        if (/^[0-9a-fA-F]{3}$/.test(hexBody)) {
            const r = hexBody[0];
            const g = hexBody[1];
            const b = hexBody[2];
            return parseInt(`${r}${r}${g}${g}${b}${b}`, 16) >>> 0;
        }
        if (/^[0-9a-fA-F]{6}$/.test(hexBody)) {
            return parseInt(hexBody, 16) >>> 0;
        }
    }
    return null;
}

export function formatColorHexCss(rgb24: number): string {
    return '#' + (Math.max(0, Math.min(0xffffff, Math.trunc(rgb24))) >>> 0).toString(16).padStart(6, '0');
}

/** WCAG 2.1 sRGB relative luminance in `[0..1]`. */
export function srgbRelativeLuminance(rgb24: number): number {
    const lin = (c8: number): number => {
        const s = (c8 & 255) / 255.0;
        return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    const r = lin((rgb24 >>> 16) & 255);
    const g = lin((rgb24 >>> 8) & 255);
    const b = lin(rgb24 & 255);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** Resolves linear `[0..1]` sRGB floats matching `ComputeRasterizer`'s exact dark/light defaults when `backgroundColorHex` is `null`. */
export function resolveBackgroundRgb(
    lightBackground: boolean,
    backgroundColorHex: number | null | undefined
): [number, number, number] {
    if (backgroundColorHex !== null && backgroundColorHex !== undefined && Number.isFinite(backgroundColorHex)) {
        const c = Math.max(0, Math.min(0xffffff, Math.trunc(backgroundColorHex))) >>> 0;
        return [((c >>> 16) & 255) / 255.0, ((c >>> 8) & 255) / 255.0, (c & 255) / 255.0];
    }
    return lightBackground
        ? [0.975, 0.978, 0.985]
        : [17.0 / 255.0, 17.0 / 255.0, 17.0 / 255.0];
}

function cloneNumberPair(pair: readonly [number, number]): [number, number] {
    return [Number(pair[0]), Number(pair[1])];
}

export function cloneZoomReveal(zr: ZoomRevealSpec | null | undefined): ZoomRevealSpec | null {
    if (!zr) return null;
    if (Array.isArray(zr)) return cloneNumberPair(zr);
    return {
        thresholds: cloneNumberPair(zr.thresholds),
        ...(zr.logZoomStops
            ? {
                  logZoomStops: zr.logZoomStops.map(Number) as
                      | [number, number]
                      | [number, number, number],
              }
            : {}),
        ...(zr.midProgress !== undefined ? { midProgress: Number(zr.midProgress) } : {}),
        ...(zr.feather !== undefined ? { feather: Number(zr.feather) } : {}),
    };
}

function clonePlainConfigValue(val: any): any {
    if (val === null || val === undefined) return val;
    if (typeof val === 'number') return Number(val);
    if (typeof val === 'boolean') return Boolean(val);
    if (Array.isArray(val)) return val.map(clonePlainConfigValue);
    if (typeof val === 'object') {
        const out: Record<string, any> = {};
        for (const [k, v] of Object.entries(val)) {
            if (v !== undefined) out[k] = clonePlainConfigValue(v);
        }
        return out;
    }
    return val;
}

export function derivePlainFluxUnit(
    stat: { min: number; max: number } | undefined,
    totalRows: number,
    relZoom: number
): number {
    const rawPeak =
        (0.001 * Math.max(0, totalRows)) / (57_344.0 * Math.max(1.0, relZoom) ** 1.5);
    const peakFactor = rawPeak > 1.0 ? 2 ** Math.ceil(Math.log2(rawPeak)) : 1.0;
    if (!stat || !Number.isFinite(stat.max) || stat.max <= 0) {
        return peakFactor;
    }
    const sMax = stat.max;
    const sMinPos =
        stat.min > 0 && Number.isFinite(stat.min)
            ? stat.min
            : Math.min(1.0, sMax * 1e-3);
    const wRef = Math.max(sMax / 32_768.0, Math.sqrt(sMinPos * sMax));
    return Math.max(
        1e-30,
        Math.min(wRef * peakFactor, Math.max(sMax / 32_768.0, 4_096.0 * sMinPos))
    );
}

export function cloneOpticalTone(
    ot: OpticalToneMapping | null | undefined
): OpticalToneMapping | null {
    if (!ot) return null;
    return clonePlainConfigValue(ot) as OpticalToneMapping;
}

export interface InternalAxisConfig {
    field: string;
    transform: 'literal' | 'linear';
    domain: [number, number];
    range: [number, number];
}

export interface InternalEncodingConfig {
    x: InternalAxisConfig;
    y: InternalAxisConfig;
    color: { field: string; range: AnyColorScaleName; domain: [number, number] };
    size: {
        field: string;
        domain: [number, number];
        range: [number, number];
        zoomReveal: ZoomRevealSpec | null;
    };
}

function sanitizeCustomColorStops(input: AnyColorScaleName): number[] {
    if (!Array.isArray(input)) return [];
    const out: number[] = [];
    for (let i = 0; i < input.length && out.length < 16; i++) {
        const v = Number(input[i]);
        if (Number.isFinite(v)) {
            out.push(Math.max(0, Math.min(0xffffff, Math.trunc(v))) >>> 0);
        }
    }
    return out.length >= 2 ? out : [];
}

export type Rgb3 = readonly [number, number, number];

export const RAMP5_STOPS: Record<string, readonly [Rgb3, Rgb3, Rgb3, Rgb3, Rgb3]> = {
    plasma: [[0.05, 0.03, 0.528], [0.494, 0.012, 0.658], [0.798, 0.28, 0.47], [0.973, 0.58, 0.254], [0.94, 0.975, 0.131]],
    magma: [[0.001, 0.0, 0.014], [0.316, 0.071, 0.485], [0.716, 0.215, 0.475], [0.987, 0.535, 0.382], [0.987, 0.991, 0.75]],
    inferno: [[0.001, 0.0, 0.014], [0.341, 0.062, 0.429], [0.735, 0.216, 0.33], [0.978, 0.557, 0.035], [0.988, 0.998, 0.645]],
    rdbu: [[0.035, 0.188, 0.42], [0.259, 0.573, 0.776], [0.965, 0.965, 0.965], [0.937, 0.396, 0.282], [0.502, 0.0, 0.149]],
    coolwarm: [[0.23, 0.299, 0.754], [0.553, 0.69, 0.996], [0.865, 0.865, 0.865], [0.957, 0.604, 0.482], [0.706, 0.016, 0.15]],
    jet: [[0.05, 0.05, 0.65], [0.0, 0.65, 0.95], [0.35, 0.9, 0.35], [0.98, 0.75, 0.05], [0.8, 0.05, 0.05]],
    viridis: [[0.267, 0.005, 0.329], [0.23, 0.322, 0.546], [0.128, 0.567, 0.551], [0.369, 0.789, 0.383], [0.993, 0.906, 0.144]],
};

export const TURBO_POLY = [
    [0.13572138, 4.6153926, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
    [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
    [0.1066733, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973],
] as const;

function ramp5Cpu(t: number, [c1, c2, c3, c4, c5]: readonly [Rgb3, Rgb3, Rgb3, Rgb3, Rgb3]): [number, number, number] {
    const s1 = smoothstep01(0.0, 0.25, t);
    const s2 = smoothstep01(0.25, 0.50, t);
    const s3 = smoothstep01(0.50, 0.75, t);
    const s4 = smoothstep01(0.75, 1.00, t);
    let r = c1[0] + (c2[0] - c1[0]) * s1;
    let g = c1[1] + (c2[1] - c1[1]) * s1;
    let b = c1[2] + (c2[2] - c1[2]) * s1;
    r += (c3[0] - r) * s2;
    g += (c3[1] - g) * s2;
    b += (c3[2] - b) * s2;
    r += (c4[0] - r) * s3;
    g += (c4[1] - g) * s3;
    b += (c4[2] - b) * s3;
    r += (c5[0] - r) * s4;
    g += (c5[1] - g) * s4;
    b += (c5[2] - b) * s4;
    return [r, g, b];
}

/** Evaluates `ComputeRasterizer`'s continuous color ramps & custom stop arrays (`0xRRGGBB`). */
export function evaluateColorRampHex24(
    rawT: number,
    scale: AnyColorScaleName | undefined,
    customStops: ReadonlyArray<number>
): number {
    const t = Math.max(0.0, Math.min(1.0, rawT));
    let rgb: [number, number, number];

    if (Array.isArray(scale) && customStops.length >= 2) {
        const nStops = Math.min(customStops.length, 16);
        const scaled = t * (nStops - 1);
        const idx0 = Math.min(Math.floor(scaled), nStops - 2);
        const localT = smoothstep01(0.0, 1.0, Math.max(0.0, Math.min(1.0, scaled - idx0)));
        const h0 = customStops[idx0] >>> 0;
        const h1 = customStops[idx0 + 1] >>> 0;
        const r0 = ((h0 >>> 16) & 255) / 255.0;
        const g0 = ((h0 >>> 8) & 255) / 255.0;
        const b0 = (h0 & 255) / 255.0;
        rgb = [
            r0 + (((h1 >>> 16) & 255) / 255.0 - r0) * localT,
            g0 + (((h1 >>> 8) & 255) / 255.0 - g0) * localT,
            b0 + ((h1 & 255) / 255.0 - b0) * localT,
        ];
    } else if (scale === 'turbo') {
        rgb = TURBO_POLY.map(([c0, c1, c2, c3, c4, c5]) =>
            Math.max(0.0, Math.min(1.0, c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * c5))))))
        ) as [number, number, number];
    } else {
        rgb = ramp5Cpu(t, RAMP5_STOPS[scale as string] ?? RAMP5_STOPS.viridis);
    }

    const r8 = Math.max(0, Math.min(255, Math.round(rgb[0] * 255)));
    const g8 = Math.max(0, Math.min(255, Math.round(rgb[1] * 255)));
    const b8 = Math.max(0, Math.min(255, Math.round(rgb[2] * 255)));
    return ((r8 << 16) | (g8 << 8) | b8) >>> 0;
}

export const DEFAULT_CATEGORICAL_PALETTE: readonly number[] = [
    // 0..9: Tableau 10
    0x4e79a7, 0xf28e2c, 0xe15759, 0x76b7b2, 0x59a14f,
    0xedc949, 0xaf7aa1, 0xff9da7, 0x9c755f, 0xbab0ab,
    // 10..19: Tableau 20 light companions
    0xa0cbe8, 0xffbe7d, 0xff9d9a, 0x86bcb6, 0x8cd17d,
    0xf1ce63, 0xd4a6c8, 0xfabfd2, 0xd7b5a6, 0x79706e,
    // 20..31: Glasbey / Kelly high-contrast accents
    0x1f77b4, 0xd62728, 0x2ca02c, 0x9467bd, 0x8c564b,
    0xe377c2, 0xbcbd22, 0x17becf, 0x393b79, 0x637939,
    0x8c6d31, 0x843c39,
    // 32..63: 32 distinct perceptually spaced hues/tones
    0x7b4173, 0x3182bd, 0xe6550d, 0x31a354, 0x756bb1, 0x6baed6, 0xfd8d3c, 0x74c476,
    0x9e9ac8, 0x9ecae1, 0xfdae6b, 0xa1d99b, 0xbcbddc, 0xad494a, 0xd6616b, 0xe7969c,
    0xde9ed6, 0xce6dbd, 0xa55194, 0xbd9e39, 0xe7ba52, 0xe7cb94, 0xb5cf6b, 0xcedb9c,
    0x5254a3, 0x6b6ecf, 0x9c9ede, 0x00a087, 0x3c5488, 0xf39b7f, 0x8491b4, 0x91d1c2,
];

export interface GpuTileSlot {
    key: string;
    totalRows: number;
    activeRows: number;
    inView: boolean;
    visible: boolean;
    hasEverBeenVisible: boolean;
    tileOffsetX: number; // Float64 exact [0..1)
    tileOffsetY: number; // Float64 exact [0..1)
    tileScale: number;   // Float64 exact 2^-z
    spawnTime: number;
    buffers: Map<string, GPUBuffer>;
    sampleCount: number;
    sampleRevision: number;
    sampleRowIndices: Uint32Array | null;
    samplePackedXY: Uint32Array | null;
    sampleColumns: Map<string, Float32Array>;
}

/**
 * Direct WebGPU Tile Buffer Store (`D9` Compute-Only).
 *
 * Manages deterministic, exact-sized `GPUBuffer` lifecycles per tile and column
 * directly on `GPUDevice` without Three.js geometry or node-material wrappers.
 */
const AXIS_MOVE_MS = 2000;
const AXIS_SETTLE_MS = 250;

type AxisPair = Pick<InternalEncodingConfig, 'x' | 'y'>;

const copyAxes = (c: AxisPair): AxisPair => ({
    x: { ...c.x, domain: [...c.x.domain], range: [...c.x.range] },
    y: { ...c.y, domain: [...c.y.domain], range: [...c.y.range] },
});

const cloneEncodingCfg = (
    c: InternalEncodingConfig,
    colorRangeOverride?: AnyColorScaleName
): InternalEncodingConfig => ({
    ...copyAxes(c),
    color: {
        ...c.color,
        range:
            colorRangeOverride !== undefined
                ? colorRangeOverride
                : Array.isArray(c.color.range)
                  ? [...c.color.range]
                  : c.color.range,
        domain: [...c.color.domain],
    },
    size: {
        ...c.size,
        domain: [...c.size.domain],
        range: [...c.size.range],
        zoomReveal: cloneZoomReveal(c.size.zoomReveal),
    },
});

const axesDiffer = (a: AxisPair, b: AxisPair): boolean =>
    a.x.field !== b.x.field ||
    a.y.field !== b.y.field ||
    Math.sign(a.y.range[1] - a.y.range[0]) !== Math.sign(b.y.range[1] - b.y.range[0]);

const axesSameGeometry = (a: AxisPair, b: AxisPair): boolean =>
    !axesDiffer(a, b) &&
    a.x.transform === b.x.transform &&
    a.y.transform === b.y.transform &&
    a.x.domain[0] === b.x.domain[0] &&
    a.x.domain[1] === b.x.domain[1] &&
    a.y.domain[0] === b.y.domain[0] &&
    a.y.domain[1] === b.y.domain[1] &&
    a.x.range[0] === b.x.range[0] &&
    a.x.range[1] === b.x.range[1] &&
    a.y.range[0] === b.y.range[0] &&
    a.y.range[1] === b.y.range[1];

export function resolveEffectiveSampleGain(
    pow10: number,
    configured: boolean | 'tile' | 'local' | undefined,
    isRandomPriority: boolean
): false | 'tile' | 'local' {
    if (pow10 !== 0 || configured === false) return false;
    if (configured === 'tile') return 'tile';
    if (configured === true || configured === 'local') return 'local';
    return isRandomPriority ? 'local' : false;
}

export class TileGpuStore {
    public readonly maxSlots: number;
    private device: GPUDevice;
    public slots: (GpuTileSlot | null)[];
    public tileKeyToSlot = new Map<string, number>();

    public currentConfig: InternalEncodingConfig = {
        x: { field: 'x_u16', transform: 'linear', domain: [0, 1], range: [-1, 1] },
        y: { field: 'y_u16', transform: 'linear', domain: [0, 1], range: [1, -1] },
        color: { field: 'x_u16', range: 'viridis', domain: [0, 1] },
        size: { field: 'x_u16', domain: [0, 1], range: [0.5, 3.0], zoomReveal: null },
    };
    public previousConfig: InternalEncodingConfig = this.currentConfig;

    // 2-second WGSL axis transition state (`D9`)
    public isTransitioning = false;
    public transitionT = 1.0;
    private transitionStartMs = 0;
    private transitionDurationMs = AXIS_MOVE_MS;
    /** Target axes queued while a mid-flight move finishes its `<= 250 ms` settle (`null` when none). */
    public queuedAxes: AxisPair | null = null;
    /** Invoked when `queuedAxes` are promoted into `currentConfig` at the end of a short settle. */
    public onQueuedAxesApplied: (() => void) | null = null;

    // Shader mode & uniform state
    public computeMode = 1; // 0 = Additive Optical, 1 = Log-Density Points, 2 = Mean Field
    public isOpticalPipeline = false;
    /** Optional unmapped filter columns bound into idle `@binding(4)` / `@binding(5)` on spatial maps (`Step 3A`). */
    public filterExtraField1 = '';
    public filterExtraField2 = '';
    public kernelRadius = 1.0;
    public pointShape: PointShape = 'soft';
    public maxDiscPixels: number | null = DEFAULT_MAX_DISC_PIXELS;
    public currentDiscScaleFactor = 1.0;
    public lastTargetDiscScaleFactor = 1.0;
    public lastEstimatedUnscaledDiscPixels = 0;
    private lastDiscBudgetKey = '';
    private lastDiscHardSnapKey = '';
    private hasDiscBudgetHistory = false;
    private lastDiscCamX = 0;
    private lastDiscCamY = 0;
    private lastDiscLogZoom = 0;
    private discSettleStartScale = 1.0;
    private discSettleStartMs = 0;
    private tileClearGeneration = 0;
    private scratchSampleDiams = new Float32Array(MAX_TILE_SAMPLE_ROWS * 64);
    private scratchSampleWeights = new Float32Array(MAX_TILE_SAMPLE_ROWS * 64);
    public lightBackground = false;
    public backgroundColorHex: number | null = null;
    public invertColorScale = false;
    /** Unclamped `Mode 2` dynamic-range `[mode2EncMin, mode2EncMin + mode2EncSpan]` in `-colOrigins` units. */
    public mode2EncMin = 0.0;
    public mode2EncSpan = 1.0;

    // Phase 8b multiscale sizing & exposure state
    public pointSize = 1.0;
    public zoomBalance = 0.22;
    public pointOpacity: 'auto' | number = 'auto';
    public exposure: 'auto' | number = 'auto';

    public globalTimeSec = 0.0;
    public hasZoomReveal = false;
    public opticalIntensityCutoff = -1e9;
    public opticalInvFeather = 20.0;
    public opticalTone: OpticalToneMapping | null = null;
    public rootBounds: BoundingBox;
    public numericStats: Record<string, { min: number; max: number }> = {};
    public hasLoadedStats = false;
    public archiveTotalRows = 0;
    public isRandomPriority = false;

    public isNeutralColorActive(): boolean {
        const colorCfg = this.currentConfig.color;
        const cf = colorCfg.field;
        const dictLen = cf ? (this.categoricalDictionaries[cf]?.length ?? 0) : 0;
        return isNeutralSingleColorConfig({
            colorField: cf,
            colorScale: colorCfg.range,
            colorDomain: colorCfg.domain,
            hasNumericStats: this.hasLoadedStats ? Boolean(this.numericStats[cf]) : undefined,
            categoryCount: dictLen,
        });
    }

    private isLinearFluxEligibleFor(
        computeMode: number,
        opticalTone: OpticalToneMapping | null | undefined,
        sizeField: string
    ): boolean {
        const fm = opticalTone?.fluxModel;
        if (computeMode !== 0 || !fm) return false;
        const pow10 = Number.isFinite(fm.pow10) ? fm.pow10! : 0.0;
        if (pow10 === 0 && sizeField) {
            if (this.categoricalDictionaries[sizeField]?.length) return false;
            const st = this.numericStats[sizeField];
            if (st && Number.isFinite(st.min) && st.min < 0) return false;
        }
        return true;
    }

    public get isLinearFluxMode0(): boolean {
        return this.isLinearFluxEligibleFor(
            this.computeMode,
            this.opticalTone,
            this.currentConfig.size.field ?? ''
        );
    }

    public getEffectiveDensityTargetState(): {
        config: InternalEncodingConfig;
        drawnConfig: InternalEncodingConfig;
        computeMode: number;
        isOpticalPipeline: boolean;
        hasFluxModelConfig: boolean;
        fluxParams: { pow10: number; sampleGain: false | 'tile' | 'local' } | null;
        mode2EncMin: number;
        mode2EncSpan: number;
    } {
        const p = this.pendingLanes;
        const cfg = p?.targetConfig ?? this.currentConfig;
        const vp = p?.visualPatch ?? null;
        const computeMode =
            vp && typeof vp.computeMode === 'number' ? vp.computeMode : this.computeMode;
        const isOpticalPipeline =
            vp && typeof vp.isOpticalPipeline === 'boolean'
                ? vp.isOpticalPipeline
                : this.isOpticalPipeline;
        const mode2EncMin =
            vp && typeof vp.mode2EncMin === 'number' ? vp.mode2EncMin : this.mode2EncMin;
        const mode2EncSpan =
            vp && typeof vp.mode2EncSpan === 'number' ? vp.mode2EncSpan : this.mode2EncSpan;
        const opticalTone: OpticalToneMapping | null =
            vp && 'opticalTone' in vp ? (vp.opticalTone ?? null) : this.opticalTone;
        const fm = opticalTone?.fluxModel;
        const sf = cfg.size.field ?? '';
        let fluxParams: { pow10: number; sampleGain: false | 'tile' | 'local' } | null = null;
        if (fm && this.isLinearFluxEligibleFor(computeMode, opticalTone, sf)) {
            const pow10 = Number.isFinite(fm.pow10) ? fm.pow10! : 0.0;
            const sampleGain = resolveEffectiveSampleGain(
                pow10,
                fm.sampleGain,
                this.isRandomPriority
            );
            fluxParams = { pow10, sampleGain };
        }
        return {
            config: cfg,
            drawnConfig: this.currentConfig,
            computeMode,
            isOpticalPipeline,
            hasFluxModelConfig: Boolean(fm),
            fluxParams,
            mode2EncMin,
            mode2EncSpan,
        };
    }

    public evaluateLinearFluxZoomParams(relZoom: number): {
        pow10: number;
        brightCompression: boolean;
        cap: number;
        g: number;
        ex: number;
        fluxToU32Scale: number;
        baseSigma: number;
        deepSigmaAdd: number;
        brightGrow: number;
        maxSigma: number;
        sampleGain: false | 'tile' | 'local';
        linearPalette: boolean;
    } | null {
        const fm = this.opticalTone?.fluxModel;
        if (!fm || !this.isLinearFluxMode0) return null;
        const pow10 = Number.isFinite(fm.pow10) ? fm.pow10! : 0.0;
        const brightCompression = pow10 !== 0 ? fm.brightCompression !== false : false;
        const lz = Math.log10(Math.max(1.0, relZoom));
        const bk = fm.brightKnee;
        let cap = bk ? bk.base + (bk.log10ZoomSlope ?? 0.0) * lz : 0.0;
        if (bk?.limit !== undefined && Number.isFinite(bk.limit)) {
            cap = pow10 < 0 ? Math.min(cap, bk.limit) : Math.max(cap, bk.limit);
        }
        const [dz0, dz1] = bk?.deepZoomLog10Range ?? [1.6, 2.5];
        const g = smoothstep01(dz0, dz1, lz);
        const baseExp = bk?.exponent ?? 0.4;
        const minGate = bk?.minGate ?? 0.4;
        const ex = brightCompression ? baseExp * Math.max(g, minGate) : 1.0;
        const sampleGain = resolveEffectiveSampleGain(
            pow10,
            fm.sampleGain,
            this.isRandomPriority
        );
        if (pow10 === 0) {
            const sf = this.currentConfig.size.field;
            cap =
                sf && Number.isFinite(fm.unit) && fm.unit! > 0
                    ? fm.unit!
                    : derivePlainFluxUnit(
                          sf ? this.numericStats[sf] : undefined,
                          this.archiveTotalRows,
                          relZoom
                      );
        }
        const absLogKnee = Math.abs(pow10 * cap);
        const fluxToU32Scale = brightCompression
            ? absLogKnee <= 5.0
                ? 8_388_608.0
                : absLogKnee <= 6.8
                  ? 4_194_304.0
                  : 262_144.0
            : 65_536.0;
        const sp = fm.spread;
        return {
            pow10,
            brightCompression,
            cap,
            g,
            ex,
            fluxToU32Scale,
            baseSigma: Math.max(0.2, sp?.baseSigma ?? 0.42),
            deepSigmaAdd: Math.max(0.0, sp?.deepSigmaAdd ?? 0.25),
            brightGrow: Math.max(0.0, sp?.brightGrow ?? 0.12),
            maxSigma: Math.max(0.42, sp?.maxSigma ?? 4.0),
            sampleGain,
            linearPalette: this.opticalTone?.arcsinhStretch?.linearPalette !== false,
        };
    }

    public categoricalDictionaries: Record<string, string[]> = {};
    public colOrigins: Record<string, number> = {};
    public isLanesMode = false;
    private validSchemaColumns = new Set<string>();
    private keepColumns: string[] = [];
    private pendingLanes: {
        targetConfig: InternalEncodingConfig | null;
        animateAxes: boolean;
        visualPatch: Record<string, any> | null;
        extraFilterField1: string;
        extraFilterField2: string;
        requiredColumns: string[];
    } | null = null;
    private emittedZeroReadyErrorSig = '';
    public categoricalPalette: readonly number[] = DEFAULT_CATEGORICAL_PALETTE;
    public customColorStops: number[] = [];
    public paletteDirty = true;

    private onReleaseCpuTileBuffers?: (tile: TileData) => void;
    public onColumnEvictedFromSlot?: (tileKey: string, colName: string) => void;
    public onPendingLanesPromoted?: () => void;
    public onPendingLanesFailed?: (failedColumns: string[]) => void;
    public onRequestedColumnsChanged?: (cols: string[]) => void;
    public onSlotBindingsInvalidated?: (slot: number) => void;
    public onSlotDisposed?: (slot: number) => void;
    public onSlotMaskUploaded?: (
        slot: number,
        userMaskSlices: ReadonlyArray<ArrayBuffer> | undefined,
        egoMaskSlices: ReadonlyArray<ArrayBuffer> | undefined,
        userCatBitsets?: Record<string, Uint32Array>
    ) => void;

    /** @internal Diagnostic flag used strictly by the Phase 6 negative-control VRAM leak test. */
    public debugSkipBufferDestroy = false;
    private debugSkippedBuffers: GPUBuffer[] = [];

    constructor(
        device: GPUDevice,
        rootBounds: BoundingBox,
        maxSlots = 264,
        onReleaseCpuTileBuffers?: (tile: TileData) => void
    ) {
        this.device = device;
        this.maxSlots = Math.max(64, maxSlots);
        this.slots = new Array(this.maxSlots).fill(null);
        this.rootBounds = { ...rootBounds };
        this.onReleaseCpuTileBuffers = onReleaseCpuTileBuffers;
    }

    public setRootBounds(bounds: BoundingBox): void {
        this.rootBounds = { ...bounds };
    }

    public getCategoryColorHex(index: number): number {
        if (index < this.categoricalPalette.length) {
            return this.categoricalPalette[index];
        }
        // Deterministic golden-ratio HSV fallback for categories >= 64 (up to 65,535)
        const h = (((index * 0.61803398875) % 1.0) + 1.0) % 1.0;
        const s = 0.65;
        const v = 0.88;
        const i = Math.floor(h * 6.0);
        const f = h * 6.0 - i;
        const p = v * (1.0 - s);
        const q = v * (1.0 - f * s);
        const t = v * (1.0 - (1.0 - f) * s);
        let r = 0,
            g = 0,
            b = 0;
        switch (i % 6) {
            case 0: r = v; g = t; b = p; break;
            case 1: r = q; g = v; b = p; break;
            case 2: r = p; g = v; b = t; break;
            case 3: r = p; g = q; b = v; break;
            case 4: r = t; g = p; b = v; break;
            default: r = v; g = p; b = q; break;
        }
        return (
            ((Math.round(r * 255) & 255) << 16) |
            ((Math.round(g * 255) & 255) << 8) |
            (Math.round(b * 255) & 255)
        );
    }

    public clearDictionaries(): void {
        this.categoricalDictionaries = {};
        this.colOrigins = {};
        this.keepColumns = [];
        this.isLanesMode = false;
        this.validSchemaColumns.clear();
        this.pendingLanes = null;
        this.emittedZeroReadyErrorSig = '';
    }

    public setArchiveMode(isLanes: boolean, schemaFields: ReadonlyArray<string>): void {
        this.isLanesMode = isLanes;
        this.validSchemaColumns = new Set(schemaFields);
    }

    public get hasPendingLanesState(): boolean {
        return this.pendingLanes !== null;
    }

    public get pendingTargetConfig(): InternalEncodingConfig | null {
        return this.pendingLanes?.targetConfig ?? null;
    }

    private isPayloadColumn(field: string | undefined): field is string {
        if (!field || field === 'x_u16' || field === 'y_u16' || field === 'xy_u16') return false;
        return this.validSchemaColumns.size > 0 ? this.validSchemaColumns.has(field) : true;
    }

    public setKeepColumns(cols: ReadonlyArray<string>): void {
        this.keepColumns = [...cols];
    }

    public setDictionaries(dictionaries: Record<string, string[]>): void {
        for (const [colName, dict] of Object.entries(dictionaries)) {
            if (dict && dict.length > 0) {
                this.categoricalDictionaries[colName] = dict;
            }
        }
    }

    public getActiveColumns(config: InternalEncodingConfig = this.currentConfig): string[] {
        const cols = new Set<string>(['xy_u16']);
        for (const c of this.collectRequiredColumns(
            config,
            this.filterExtraField1,
            this.filterExtraField2
        )) {
            cols.add(c);
        }
        if (!this.isLanesMode) {
            for (const c of this.keepColumns) {
                if (this.isPayloadColumn(c)) cols.add(c);
            }
        }
        return Array.from(cols);
    }

    public getRequestedColumns(): string[] {
        const base = this.getActiveColumns(this.currentConfig);
        if (!this.pendingLanes) return base;
        const union = new Set<string>(base);
        for (const c of this.pendingLanes.requiredColumns) union.add(c);
        return Array.from(union);
    }

    private collectRequiredColumns(
        config: InternalEncodingConfig,
        extraFilter1: string,
        extraFilter2: string
    ): string[] {
        const out = new Set<string>();
        const add = (field: string | undefined) => {
            if (this.isPayloadColumn(field)) out.add(field);
        };
        add(config.x.field);
        add(config.y.field);
        add(config.color.field);
        add(config.size.field);
        add(extraFilter1);
        add(extraFilter2);
        if (this.isTransitioning) {
            add(this.previousConfig.x.field);
            add(this.previousConfig.y.field);
        }
        if (this.queuedAxes) {
            add(this.queuedAxes.x.field);
            add(this.queuedAxes.y.field);
        }
        return Array.from(out);
    }

    private visibleSlotsNeedColumns(requiredColumns: ReadonlyArray<string>): boolean {
        if (!this.isLanesMode || requiredColumns.length === 0) return false;
        for (let i = 0; i < this.maxSlots; i++) {
            const slot = this.slots[i];
            if (!slot || !(slot.inView ?? slot.visible) || slot.activeRows <= 0) continue;
            for (let k = 0; k < requiredColumns.length; k++) {
                if (!slot.buffers.has(requiredColumns[k])) return true;
            }
        }
        return false;
    }

    private applyVisualPatch(visualPatch: Record<string, any> | null | undefined): void {
        if (!visualPatch) return;
        const { opticalTone, ...rest } = visualPatch;
        Object.assign(this, rest);
        if ('opticalTone' in visualPatch) this.setOpticalTone(opticalTone);
    }

    public setFilterExtraColumns(
        nextExtra1: string,
        nextExtra2: string
    ): { changed: boolean; cols: string[] } {
        const currentExtra1 = this.pendingLanes
            ? this.pendingLanes.extraFilterField1
            : this.filterExtraField1;
        const currentExtra2 = this.pendingLanes
            ? this.pendingLanes.extraFilterField2
            : this.filterExtraField2;
        const changed = currentExtra1 !== nextExtra1 || currentExtra2 !== nextExtra2;
        if (!changed && !this.pendingLanes) {
            return { changed: false, cols: this.getRequestedColumns() };
        }
        if (changed) {
            this.emittedZeroReadyErrorSig = '';
        }
        const targetConfig = this.pendingLanes?.targetConfig ?? this.currentConfig;
        const requiredColumns = this.collectRequiredColumns(
            targetConfig,
            nextExtra1,
            nextExtra2
        );
        if (this.visibleSlotsNeedColumns(requiredColumns)) {
            this.pendingLanes = {
                targetConfig: this.pendingLanes?.targetConfig ?? null,
                animateAxes: this.pendingLanes?.animateAxes ?? true,
                visualPatch: this.pendingLanes?.visualPatch ?? null,
                extraFilterField1: nextExtra1,
                extraFilterField2: nextExtra2,
                requiredColumns,
            };
            return { changed: true, cols: this.getRequestedColumns() };
        }
        const previousPending = this.pendingLanes;
        this.pendingLanes = null;
        this.filterExtraField1 = nextExtra1;
        this.filterExtraField2 = nextExtra2;
        if (previousPending?.targetConfig) {
            this.updateEncoding(
                previousPending.targetConfig,
                previousPending.animateAxes,
                previousPending.visualPatch ?? undefined,
                true
            );
        } else {
            this.hideSlotsMissingAxes();
        }
        this.pruneUnusedColumnBuffers();
        if (previousPending) {
            this.onPendingLanesPromoted?.();
        }
        const cols = this.getRequestedColumns();
        this.onRequestedColumnsChanged?.(cols);
        return { changed: true, cols };
    }

    public pruneUnusedColumnBuffers(): void {
        if (!this.isLanesMode || this.isTransitioning || this.queuedAxes || this.pendingLanes) {
            return;
        }
        const keep = new Set<string>(this.getActiveColumns(this.currentConfig));
        for (let i = 0; i < this.keepColumns.length; i++) {
            const c = this.keepColumns[i];
            if (this.isPayloadColumn(c)) keep.add(c);
        }
        for (let slotIdx = 0; slotIdx < this.maxSlots; slotIdx++) {
            const slot = this.slots[slotIdx];
            if (!slot) continue;
            let invalidated = false;
            for (const [colName, buf] of Array.from(slot.buffers.entries())) {
                if (colName === 'xy_u16' || keep.has(colName)) continue;
                if (this.debugSkipBufferDestroy) this.debugSkippedBuffers.push(buf);
                else buf.destroy();
                slot.buffers.delete(colName);
                slot.sampleColumns.delete(colName);
                slot.sampleRevision = (slot.sampleRevision + 1) >>> 0;
                this.onColumnEvictedFromSlot?.(slot.key, colName);
                invalidated = true;
            }
            if (invalidated && this.onSlotBindingsInvalidated) {
                this.onSlotBindingsInvalidated(slotIdx);
            }
        }
    }

    public setOpticalTone(next: OpticalToneMapping | null): void {
        const cloned = cloneOpticalTone(next);
        const prevJson = JSON.stringify(this.opticalTone);
        const nextJson = JSON.stringify(cloned);
        if (prevJson !== nextJson) {
            this.opticalTone = cloned;
            this.paletteDirty = true;
        }
    }

    public resetTransition(): void {
        this.isTransitioning = false;
        this.transitionT = 1.0;
        this.transitionStartMs = 0;
        this.transitionDurationMs = AXIS_MOVE_MS;
        this.queuedAxes = null;
        this.pendingLanes = null;
        this.previousConfig = this.currentConfig;
    }

    private rawMoveProgress(nowMs: number): number {
        return Math.min(
            1.0,
            Math.max(0.0, (nowMs - this.transitionStartMs) / Math.max(1e-6, this.transitionDurationMs))
        );
    }

    private reverseMove(nowMs: number, durationMs = AXIS_MOVE_MS): void {
        const p = 1.0 - this.rawMoveProgress(nowMs);
        const from = this.currentConfig;
        this.currentConfig = { ...from, ...copyAxes(this.previousConfig) };
        this.previousConfig = from;
        this.transitionDurationMs = durationMs;
        this.transitionStartMs = nowMs - p * durationMs;
        this.transitionT = p * p * (3.0 - 2.0 * p);
    }

    private refreshPendingLanesRequiredColumns(): void {
        if (!this.pendingLanes) return;
        this.pendingLanes.requiredColumns = this.collectRequiredColumns(
            this.pendingLanes.targetConfig ?? this.currentConfig,
            this.pendingLanes.extraFilterField1,
            this.pendingLanes.extraFilterField2
        );
    }

    private advanceCompletedTransitions(nowMs: number): void {
        while (this.isTransitioning && this.rawMoveProgress(nowMs) >= 1.0) {
            if (this.queuedAxes) {
                const endMs = this.transitionStartMs + this.transitionDurationMs;
                const settled = this.currentConfig;
                this.previousConfig = settled;
                this.currentConfig = { ...settled, ...this.queuedAxes };
                this.queuedAxes = null;
                this.transitionStartMs = Math.min(nowMs, endMs);
                this.transitionDurationMs = AXIS_MOVE_MS;
                const nextP = this.rawMoveProgress(nowMs);
                this.transitionT = nextP * nextP * (3.0 - 2.0 * nextP);
                this.onQueuedAxesApplied?.();
                this.hideSlotsMissingAxes();
                this.refreshPendingLanesRequiredColumns();
                this.onRequestedColumnsChanged?.(this.getRequestedColumns());
            } else {
                this.isTransitioning = false;
                this.transitionT = 1.0;
                this.transitionDurationMs = AXIS_MOVE_MS;
                this.previousConfig = this.currentConfig;
                this.refreshPendingLanesRequiredColumns();
                this.pruneUnusedColumnBuffers();
                this.onRequestedColumnsChanged?.(this.getRequestedColumns());
                break;
            }
        }
    }

    public advanceTransitions(nowMs = performance.now()): void {
        if (this.isTransitioning) {
            this.advanceCompletedTransitions(nowMs);
        }
    }

    public hideSlotsMissingAxes(): void {
        for (let i = 0; i < this.maxSlots; i++) {
            const s = this.slots[i];
            if (s) {
                s.visible = (s.inView ?? s.visible) ? this.isSlotReadyForCurrentAxes(s) : false;
            }
        }
    }

    public updateResolvedColorDomain(
        colorField: string,
        shiftedDomain: [number, number],
        mode2EncMin: number,
        mode2EncSpan: number
    ): boolean {
        let updated = false;
        if (this.pendingLanes?.targetConfig?.color.field === colorField) {
            this.pendingLanes.targetConfig = {
                ...this.pendingLanes.targetConfig,
                color: {
                    ...this.pendingLanes.targetConfig.color,
                    domain: [shiftedDomain[0], shiftedDomain[1]],
                },
            };
            if (this.pendingLanes.visualPatch) {
                this.pendingLanes.visualPatch = {
                    ...this.pendingLanes.visualPatch,
                    mode2EncMin,
                    mode2EncSpan,
                };
            }
            updated = true;
        }
        if (this.currentConfig.color.field === colorField) {
            this.currentConfig = {
                ...this.currentConfig,
                color: {
                    ...this.currentConfig.color,
                    domain: [shiftedDomain[0], shiftedDomain[1]],
                },
            };
            if (!this.pendingLanes) {
                this.mode2EncMin = mode2EncMin;
                this.mode2EncSpan = mode2EncSpan;
            }
            updated = true;
        }
        return updated;
    }

    public updateEncoding(
        nextConfig: InternalEncodingConfig,
        animateAxes = true,
        visualPatch?: Record<string, any>,
        skipPendingCheck = false
    ): string[] {
        if (!skipPendingCheck) {
            this.emittedZeroReadyErrorSig = '';
        }
        if (!skipPendingCheck && this.isLanesMode) {
            const extra1 = this.pendingLanes
                ? this.pendingLanes.extraFilterField1
                : this.filterExtraField1;
            const extra2 = this.pendingLanes
                ? this.pendingLanes.extraFilterField2
                : this.filterExtraField2;
            const requiredColumns = this.collectRequiredColumns(nextConfig, extra1, extra2);
            if (this.visibleSlotsNeedColumns(requiredColumns)) {
                this.pendingLanes = {
                    targetConfig: nextConfig,
                    animateAxes,
                    visualPatch: visualPatch ?? null,
                    extraFilterField1: extra1,
                    extraFilterField2: extra2,
                    requiredColumns,
                };
                return this.getRequestedColumns();
            }
            this.pendingLanes = null;
            this.filterExtraField1 = extra1;
            this.filterExtraField2 = extra2;
        }
        this.applyVisualPatch(visualPatch);
        const nowMs = performance.now();
        this.advanceCompletedTransitions(nowMs);

        const waiting = this.queuedAxes;
        this.queuedAxes = null;
        if (animateAxes && this.isTransitioning && !waiting && this.rawMoveProgress(nowMs) <= 0.0) {
            // Transition started in this exact tick (`0` progress): collapse back to `previousConfig`
            // so back-to-back synchronous axis updates neither queue a settle nor request unused intermediate columns.
            this.currentConfig = { ...this.currentConfig, ...copyAxes(this.previousConfig) };
            this.isTransitioning = false;
            this.transitionT = 1.0;
            this.transitionDurationMs = AXIS_MOVE_MS;
        }
        if (
            this.isTransitioning &&
            waiting &&
            (!animateAxes ? !axesDiffer(waiting, nextConfig) : axesSameGeometry(waiting, nextConfig))
        ) {
            // Same waiting view while colour, size, or dictionary domain changed: keep waiting
            this.queuedAxes = copyAxes(nextConfig);
            nextConfig = { ...nextConfig, ...copyAxes(this.currentConfig) };
        } else if (
            animateAxes &&
            this.isTransitioning &&
            !axesSameGeometry(this.currentConfig, nextConfig)
        ) {
            if (axesSameGeometry(this.previousConfig, nextConfig)) {
                // Returning to the origin of the active move: reverse in place with zero jump
                this.reverseMove(nowMs, AXIS_MOVE_MS);
            } else {
                // Moving to a third view: settle at the nearer endpoint in <= 250 ms, then start
                this.queuedAxes = copyAxes(nextConfig);
                if (this.rawMoveProgress(nowMs) < 0.5) {
                    this.reverseMove(nowMs, this.transitionDurationMs);
                }
                const p = this.rawMoveProgress(nowMs);
                this.transitionDurationMs = Math.min(
                    this.transitionDurationMs,
                    AXIS_SETTLE_MS / Math.max(1e-6, 1.0 - p)
                );
                this.transitionStartMs = nowMs - p * this.transitionDurationMs;
                nextConfig = { ...nextConfig, ...copyAxes(this.currentConfig) };
            }
        } else if (
            animateAxes &&
            this.isTransitioning &&
            waiting &&
            axesSameGeometry(this.currentConfig, nextConfig)
        ) {
            const p = this.rawMoveProgress(nowMs);
            this.transitionDurationMs = AXIS_MOVE_MS;
            this.transitionStartMs = nowMs - p * AXIS_MOVE_MS;
        } else if (
            !animateAxes &&
            this.isTransitioning &&
            axesDiffer(waiting ?? this.currentConfig, nextConfig)
        ) {
            this.isTransitioning = false;
            this.transitionT = 1.0;
            this.transitionDurationMs = AXIS_MOVE_MS;
        }

        const prev = this.currentConfig;
        const axesChanged =
            animateAxes &&
            (this.isTransitioning
                ? !axesSameGeometry(prev, nextConfig)
                : axesDiffer(prev, nextConfig));

        if (axesChanged) {
            this.previousConfig = cloneEncodingCfg(prev);
            this.isTransitioning = true;
            this.transitionStartMs = nowMs;
            this.transitionDurationMs = AXIS_MOVE_MS;
            this.transitionT = 0.0;
        }

        const nextStops = sanitizeCustomColorStops(nextConfig.color.range);
        if (
            nextStops.length !== this.customColorStops.length ||
            nextStops.some((v, idx) => v !== this.customColorStops[idx])
        ) {
            this.customColorStops = nextStops;
            this.paletteDirty = true;
        }

        this.currentConfig = cloneEncodingCfg(
            nextConfig,
            Array.isArray(nextConfig.color.range)
                ? nextStops.length >= 2
                    ? nextStops
                    : 'viridis'
                : nextConfig.color.range
        );
        if (!this.isTransitioning) {
            this.previousConfig = this.currentConfig;
        }

        this.hideSlotsMissingAxes();
        this.pruneUnusedColumnBuffers();
        return this.getRequestedColumns();
    }

    public isSlotReadyForCurrentAxes(slot: GpuTileSlot): boolean {
        if (slot.activeRows <= 0 || !slot.buffers.has('xy_u16')) return false;
        const hasCol = (field: string | undefined): boolean =>
            !this.isPayloadColumn(field) || slot.buffers.has(field);
        if (!hasCol(this.currentConfig.x.field) || !hasCol(this.currentConfig.y.field)) {
            return false;
        }
        if (
            this.isTransitioning &&
            (!hasCol(this.previousConfig.x.field) || !hasCol(this.previousConfig.y.field))
        ) {
            return false;
        }
        if (
            this.isLanesMode &&
            (!hasCol(this.currentConfig.color.field) || !hasCol(this.currentConfig.size.field))
        ) {
            return false;
        }
        if (this.filterExtraField1 && !slot.buffers.has(this.filterExtraField1)) return false;
        if (this.filterExtraField2 && !slot.buffers.has(this.filterExtraField2)) return false;
        return true;
    }

    public updateFrameState(
        cameraZoom: number,
        nowMs = performance.now(),
        baseZoom = 1.0
    ): void {
        this.globalTimeSec = nowMs * 0.001;

        if (this.isTransitioning) {
            this.advanceCompletedTransitions(nowMs);
            if (this.isTransitioning) {
                const rawProgress = this.rawMoveProgress(nowMs);
                // Smoothstep cubic easing
                this.transitionT = rawProgress * rawProgress * (3.0 - 2.0 * rawProgress);
            }
        } else {
            this.transitionT = 1.0;
        }

        const zr = this.currentConfig.size.zoomReveal;
        const thresholds = Array.isArray(zr) ? zr : zr?.thresholds;
        if (
            !this.isLinearFluxMode0 &&
            thresholds &&
            Number.isFinite(thresholds[0]) &&
            Number.isFinite(thresholds[1])
        ) {
            const relZoom = (cameraZoom || 1.0) / Math.max(1e-30, baseZoom);
            const currentZoom = Math.log2(Math.max(0.1, relZoom));
            const stops = !Array.isArray(zr) && zr?.logZoomStops ? zr.logZoomStops : [1.0, 5.0];
            let p = 0.0;
            if (stops.length === 3) {
                const [z0, z1, z2] = stops;
                const midP = Math.max(
                    0.0,
                    Math.min(1.0, !Array.isArray(zr) && zr?.midProgress !== undefined ? zr.midProgress : 0.5)
                );
                if (currentZoom <= z0) {
                    p = 0.0;
                } else if (currentZoom <= z1) {
                    p = ((currentZoom - z0) / Math.max(1e-6, z1 - z0)) * midP;
                } else if (currentZoom <= z2) {
                    const t = (currentZoom - z1) / Math.max(1e-6, z2 - z1);
                    p = midP + t * (2.0 - t) * (1.0 - midP);
                } else {
                    p = 1.0;
                }
            } else {
                const [z0, z1] = stops;
                if (currentZoom <= z0) {
                    p = 0.0;
                } else if (currentZoom >= z1) {
                    p = 1.0;
                } else {
                    const t = (currentZoom - z0) / Math.max(1e-6, z1 - z0);
                    p = t * t * (3.0 - 2.0 * t);
                }
            }
            const feather =
                !Array.isArray(zr) && zr?.feather !== undefined && Number.isFinite(zr.feather)
                    ? Math.max(1e-4, zr.feather)
                    : 0.05;
            const nextInvFeather = 1.0 / feather;
            if (Math.abs(nextInvFeather - this.opticalInvFeather) > 1e-6) {
                this.opticalInvFeather = nextInvFeather;
                this.paletteDirty = true;
            }
            this.hasZoomReveal = true;
            this.opticalIntensityCutoff = thresholds[0] + p * (thresholds[1] - thresholds[0]);
        } else {
            this.hasZoomReveal = false;
            this.opticalIntensityCutoff = -1e9;
        }
    }

    public getActivePointsCount(): number {
        let sum = 0;
        for (let i = 0; i < this.maxSlots; i++) {
            const s = this.slots[i];
            if (s && s.visible) {
                sum += s.activeRows;
            }
        }
        return sum;
    }

    /**
     * Returns `true` when every row of the archive (`totalRows`) is resident in GPU tile slots,
     * ready for the active axes/channels, and zero in-view slots or row filters are held back.
     */
    public areAllArchiveRowsDrawn(
        totalRows: number | null | undefined,
        options?: {
            hasPendingRowIdFilter?: boolean;
            allowOffscreenReadySlots?: boolean;
            maxTileZoom?: number;
        }
    ): boolean {
        if (
            totalRows === null ||
            totalRows === undefined ||
            !Number.isFinite(totalRows) ||
            totalRows <= 0
        ) {
            return false;
        }
        if (this.hasPendingLanesState || options?.hasPendingRowIdFilter) {
            return false;
        }
        if (
            this.computeMode === 0 &&
            this.isOpticalPipeline &&
            this.hasZoomReveal &&
            this.opticalIntensityCutoff > 0.0
        ) {
            return false;
        }
        const allowOffscreen = Boolean(options?.allowOffscreenReadySlots);
        const maxTileZoom = options?.maxTileZoom;
        let readyRows = 0;
        for (let i = 0; i < this.maxSlots; i++) {
            const s = this.slots[i];
            if (!s || s.activeRows <= 0) continue;
            if (maxTileZoom !== undefined && Number.parseInt(s.key, 10) > maxTileZoom) {
                continue;
            }
            if (s.inView && !s.visible) {
                return false;
            }
            if (s.visible || (allowOffscreen && !s.inView && this.isSlotReadyForCurrentAxes(s))) {
                readyRows += s.activeRows;
            }
        }
        return readyRows >= totalRows;
    }

    /** Returns keys of all in-view slots that have finished uploading required axis/channel buffers. */
    public getReadyInViewTileKeys(): string[] {
        const keys: string[] = [];
        for (let i = 0; i < this.maxSlots; i++) {
            const s = this.slots[i];
            if (s && s.inView && s.activeRows > 0 && this.isSlotReadyForCurrentAxes(s)) {
                keys.push(s.key);
            }
        }
        return keys;
    }

    /**
     * Returns `true` when every tile in `areaData.subtractedTileKeys` that overlaps `clampedVisBounds`
     * is resident in GPU slots, ready for the active axes/channels, and (when `requireVisible`) drawn (`s.visible`).
     */
    public areAreaSubtractedTilesReady(
        areaData: { subtractedTileKeys: ReadonlySet<string> } | null | undefined,
        clampedVisBounds: NormAreaBounds,
        requireVisible = false
    ): boolean {
        if (!areaData) return false;
        if (
            clampedVisBounds.minU >= clampedVisBounds.maxU ||
            clampedVisBounds.minV >= clampedVisBounds.maxV
        ) {
            return true;
        }
        for (const key of areaData.subtractedTileKeys) {
            if (!tileKeyOverlapsNormBounds(key, clampedVisBounds)) continue;
            const slotIdx = this.tileKeyToSlot.get(key);
            const s = slotIdx !== undefined ? this.slots[slotIdx] : null;
            if (
                !s ||
                (requireVisible && !s.visible) ||
                s.activeRows <= 0 ||
                !this.isSlotReadyForCurrentAxes(s)
            ) {
                return false;
            }
        }
        return true;
    }

    /**
     * Atomically synchronizes `slot.visible` with the active `ResolvedAreaData` (`subtractedTileKeys`)
     * so newly uploaded point tiles and updated `"area"` residuals appear on the exact same frame
     * (`0` transient double-counting on zoom-in, `0` 1-frame missing-point dip on zoom-out, and
     * `fadeAlpha = 1.0` [`spawnTime = -1e9`] when promoting tiles out of `"area"`).
     */
    public applyAreaHandoverVisibility(
        areaData: {
            resolvedNormBounds?: NormAreaBounds;
            regions: ReadonlyArray<{
                normX0: number;
                normX1: number;
                normY0: number;
                normY1: number;
            }>;
            subtractedTileKeys: ReadonlySet<string>;
        } | null,
        areaEligible = false,
        clampedVisBounds?: NormAreaBounds
    ): void {
        const hasAreaHandover =
            areaEligible &&
            areaData !== null &&
            (areaData.regions.length > 0 || areaData.subtractedTileKeys.size > 0);
        let cov: NormAreaBounds | null = null;
        if (hasAreaHandover && areaData) {
            if (areaData.resolvedNormBounds) {
                cov = areaData.resolvedNormBounds;
            } else if (areaData.regions.length > 0) {
                let minU = 1.0;
                let maxU = 0.0;
                let minV = 1.0;
                let maxV = 0.0;
                for (let r = 0; r < areaData.regions.length; r++) {
                    const reg = areaData.regions[r];
                    if (reg.normX0 < minU) minU = reg.normX0;
                    if (reg.normX1 > maxU) maxU = reg.normX1;
                    if (reg.normY0 < minV) minV = reg.normY0;
                    if (reg.normY1 > maxV) maxV = reg.normY1;
                }
                cov = { minU, maxU, minV, maxV };
            } else {
                cov = { minU: 0.0, maxU: 1.0, minV: 0.0, maxV: 1.0 };
            }
        }
        const vis = clampedVisBounds ?? cov;
        const overlapsBox = (s: GpuTileSlot, b: NormAreaBounds | null): boolean => {
            if (!b || b.minU >= b.maxU || b.minV >= b.maxV) return false;
            const tx0 = s.tileOffsetX;
            const tx1 = tx0 + s.tileScale;
            const ty0 = s.tileOffsetY;
            const ty1 = ty0 + s.tileScale;
            return (
                tx1 > b.minU + 1e-12 &&
                tx0 < b.maxU - 1e-12 &&
                ty1 > b.minV + 1e-12 &&
                ty0 < b.maxV - 1e-12
            );
        };

        for (let i = 0; i < this.maxSlots; i++) {
            const s = this.slots[i];
            if (!s) continue;
            const ready = this.isSlotReadyForCurrentAxes(s);
            if (!ready) {
                s.visible = false;
                continue;
            }
            if (!hasAreaHandover) {
                s.visible = s.inView;
                if (s.visible && !s.hasEverBeenVisible) {
                    if (areaEligible) {
                        s.spawnTime = -1e9;
                    }
                    s.hasEverBeenVisible = true;
                }
                continue;
            }
            const isSubtracted = areaData!.subtractedTileKeys.has(s.key);
            if (s.inView) {
                if (isSubtracted || !overlapsBox(s, cov)) {
                    if (!s.hasEverBeenVisible) {
                        s.spawnTime = -1e9;
                        s.hasEverBeenVisible = true;
                    }
                    s.visible = true;
                } else {
                    s.visible = false;
                }
            } else {
                s.visible = isSubtracted && overlapsBox(s, cov) && overlapsBox(s, vis);
            }
        }
    }

    public getLiveTileGpuBytes(): number {
        let bytes = 0;
        for (let i = 0; i < this.maxSlots; i++) {
            const s = this.slots[i];
            if (!s) continue;
            for (const buf of s.buffers.values()) {
                bytes += buf.size;
            }
        }
        return bytes;
    }

    public getRetainedCpuBytes(): number {
        let bytes =
            this.scratchSampleDiams.byteLength + this.scratchSampleWeights.byteLength;
        for (let i = 0; i < this.maxSlots; i++) {
            const slot = this.slots[i];
            if (!slot) continue;
            if (slot.sampleRowIndices) bytes += slot.sampleRowIndices.byteLength;
            if (slot.samplePackedXY) bytes += slot.samplePackedXY.byteLength;
            for (const col of slot.sampleColumns.values()) {
                bytes += col.byteLength;
            }
        }
        return bytes;
    }

    private findFreeSlot(): number {
        for (let i = 0; i < this.maxSlots; i++) {
            if (!this.slots[i]) return i;
        }
        return -1;
    }

    private uploadColumnBuffer(
        slot: GpuTileSlot,
        colName: string,
        cpuBuf: ArrayBuffer,
        numRows: number
    ): void {
        const byteLength = Math.min(cpuBuf.byteLength, numRows * 4);
        if (byteLength <= 0) return;
        const alignedSize = Math.max(16, (byteLength + 3) & ~3);

        let gpuBuf = slot.buffers.get(colName);
        if (gpuBuf && gpuBuf.size !== alignedSize) {
            gpuBuf.destroy();
            gpuBuf = undefined;
        }
        if (!gpuBuf) {
            gpuBuf = this.device.createBuffer({
                label: `TileSlot_${slot.key}_${colName}`,
                size: alignedSize,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
            });
            slot.buffers.set(colName, gpuBuf);
        }

        const alignedWriteBytes = byteLength & ~3;
        if (alignedWriteBytes > 0) {
            this.device.queue.writeBuffer(gpuBuf, 0, cpuBuf, 0, alignedWriteBytes);
        }

        const elemCount = Math.floor(alignedWriteBytes / 4);
        if (slot.sampleCount > 0 && slot.sampleRowIndices && elemCount > 0) {
            const indices = slot.sampleRowIndices;
            const sampleLen = slot.sampleCount;
            if (colName === 'xy_u16') {
                const srcU32 = new Uint32Array(cpuBuf, 0, elemCount);
                const outXY =
                    slot.samplePackedXY && slot.samplePackedXY.length === sampleLen
                        ? slot.samplePackedXY
                        : new Uint32Array(sampleLen);
                for (let k = 0; k < sampleLen; k++) {
                    const idx = indices[k];
                    outXY[k] = idx < elemCount ? srcU32[idx] : 0;
                }
                slot.samplePackedXY = outXY;
            } else {
                const srcF32 = new Float32Array(cpuBuf, 0, elemCount);
                const existing = slot.sampleColumns.get(colName);
                const outCol =
                    existing && existing.length === sampleLen
                        ? existing
                        : new Float32Array(sampleLen);
                for (let k = 0; k < sampleLen; k++) {
                    const idx = indices[k];
                    outCol[k] = idx < elemCount ? srcF32[idx] : Number.NaN;
                }
                slot.sampleColumns.set(colName, outCol);
            }
            slot.sampleRevision = (slot.sampleRevision + 1) >>> 0;
        }
    }

    private ensureSlotSampleIndices(slot: GpuTileSlot, numRows: number): void {
        const n = Math.max(0, Math.trunc(numRows));
        const targetCount = Math.min(MAX_TILE_SAMPLE_ROWS, n);
        if (
            slot.sampleCount === targetCount &&
            slot.sampleRowIndices &&
            slot.sampleRowIndices.length === targetCount &&
            slot.totalRows === n
        ) {
            return;
        }
        slot.sampleCount = targetCount;
        slot.samplePackedXY = null;
        slot.sampleColumns.clear();
        if (targetCount <= 0) {
            slot.sampleRowIndices = null;
            return;
        }
        const indices = new Uint32Array(targetCount);
        for (let k = 0; k < targetCount; k++) {
            indices[k] = Math.min(n - 1, Math.floor(((k + 0.5) * n) / targetCount));
        }
        slot.sampleRowIndices = indices;
        slot.sampleRevision = (slot.sampleRevision + 1) >>> 0;
    }

    /**
     * Synchronizes visible tiles with GPU slots.
     * Note: Off-screen tiles remain cached in VRAM until `PMTilesClient` evicts them via `unloadTile(key)`,
     * allowing CPU `tile.columns` `ArrayBuffer`s to be released immediately after GPU upload (`0 MB` duplicate CPU retention).
     */
    public updateVisibleTiles(
        visibleTiles: TileData[],
        canForcePromotePending = false
    ): boolean {
        const frameStart = performance.now();
        let hasPendingUpdates = false;

        // Mark all slots invisible first; only currently visible tiles are dispatched this frame
        for (let i = 0; i < this.maxSlots; i++) {
            const s = this.slots[i];
            if (s) {
                s.inView = false;
                s.visible = false;
            }
        }

        let uploadedThisFrame = 0;
        const activeCols = this.getRequestedColumns();
        const laneRetainSet = this.isLanesMode ? new Set<string>(activeCols) : null;
        if (laneRetainSet) {
            laneRetainSet.add('xy_u16');
            for (const c of this.keepColumns) {
                if (this.isPayloadColumn(c)) laneRetainSet.add(c);
            }
        }

        for (const tile of visibleTiles) {
            let slotIdx = this.tileKeyToSlot.get(tile.key);
            const isNewSlot = slotIdx === undefined;
            const needsUpload =
                isNewSlot || Boolean(tile.needsUpdate) || Boolean(tile.needsColumnAppend);

            if (needsUpload && uploadedThisFrame >= 2 && performance.now() - frameStart > 8.0) {
                if (slotIdx !== undefined && this.slots[slotIdx]) {
                    const existingSlot = this.slots[slotIdx]!;
                    existingSlot.inView = true;
                    existingSlot.visible = this.isSlotReadyForCurrentAxes(existingSlot);
                }
                hasPendingUpdates = true;
                continue;
            }

            if (slotIdx === undefined) {
                slotIdx = this.findFreeSlot();
                if (slotIdx === -1) continue;
                this.slots[slotIdx] = {
                    key: tile.key,
                    totalRows: 0,
                    activeRows: 0,
                    inView: true,
                    visible: false,
                    hasEverBeenVisible: false,
                    tileOffsetX: 0,
                    tileOffsetY: 0,
                    tileScale: 1,
                    spawnTime: 0,
                    buffers: new Map(),
                    sampleCount: 0,
                    sampleRevision: 0,
                    sampleRowIndices: null,
                    samplePackedXY: null,
                    sampleColumns: new Map(),
                };
                this.tileKeyToSlot.set(tile.key, slotIdx);
                tile.needsUpdate = true;
            }

            const slot = this.slots[slotIdx]!;
            slot.inView = true;
            const uploadColMap = (
                map: Record<string, ArrayBuffer> | undefined,
                rows: number,
                skipExisting: boolean
            ) => {
                if (!map) return;
                for (const [col, cpuBuf] of Object.entries(map)) {
                    if (!cpuBuf || (skipExisting && slot.buffers.has(col))) continue;
                    if (laneRetainSet && !laneRetainSet.has(col)) {
                        if (!slot.buffers.has(col)) this.onColumnEvictedFromSlot?.(tile.key, col);
                        continue;
                    }
                    this.uploadColumnBuffer(slot, col, cpuBuf, rows);
                }
            };
            if (tile.needsUpdate) {
                const [zStr, txStr, tyStr] = tile.key.split('/');
                const scale = Math.pow(0.5, parseInt(zStr, 10));
                slot.tileOffsetX = parseInt(txStr, 10) * scale;
                slot.tileOffsetY = parseInt(tyStr, 10) * scale;
                slot.tileScale = scale;
                this.ensureSlotSampleIndices(slot, tile.numRows);
                slot.totalRows = tile.numRows;
                slot.activeRows = Math.max(0, tile.numRows);
                slot.hasEverBeenVisible = false;
                slot.spawnTime = performance.now() * 0.001;

                for (const col of activeCols) {
                    const cpuBuf = tile.columns?.[col];
                    if (cpuBuf) this.uploadColumnBuffer(slot, col, cpuBuf, tile.numRows);
                }
                uploadColMap(tile.columns, tile.numRows, true);
                uploadColMap(tile.appendedColumns, tile.numRows, false);

                if (this.onSlotMaskUploaded) {
                    if (isNewSlot) {
                        this.onSlotMaskUploaded(
                            slotIdx,
                            tile.rowMaskSlices ?? [],
                            tile.egoRowMaskSlices ?? [],
                            tile.rowMaskCatBitsets
                        );
                    } else if (tile.rowMaskSlices || tile.egoRowMaskSlices) {
                        this.onSlotMaskUploaded(
                            slotIdx,
                            tile.rowMaskSlices,
                            tile.egoRowMaskSlices,
                            tile.rowMaskCatBitsets
                        );
                    }
                }

                tile.needsUpdate = false;
                tile.needsColumnAppend = false;
                if (this.onReleaseCpuTileBuffers) {
                    this.onReleaseCpuTileBuffers(tile);
                }
                if (this.onSlotBindingsInvalidated) {
                    this.onSlotBindingsInvalidated(slotIdx);
                }
                uploadedThisFrame++;
            } else if (tile.needsColumnAppend) {
                // Blink-free incremental column append: preserve slot.spawnTime and slot.samplePackedXY!
                uploadColMap(tile.appendedColumns, slot.totalRows, false);
                tile.needsColumnAppend = false;
                if (this.onReleaseCpuTileBuffers) {
                    this.onReleaseCpuTileBuffers(tile);
                }
                if (this.onSlotBindingsInvalidated) {
                    this.onSlotBindingsInvalidated(slotIdx);
                }
                uploadedThisFrame++;
            }

            slot.visible = this.isSlotReadyForCurrentAxes(slot);
        }

        if (uploadedThisFrame > 0 && this.isLanesMode && !this.pendingLanes) {
            this.pruneUnusedColumnBuffers();
        }

        if (this.pendingLanes) {
            const requiredColumns = this.pendingLanes.requiredColumns;
            let allReady = true;
            let readySlotCount = 0;
            let nonEmptySlotCount = 0;
            for (const tile of visibleTiles) {
                const slotIdx = this.tileKeyToSlot.get(tile.key);
                const slot = slotIdx !== undefined ? this.slots[slotIdx] : null;
                if (!slot || slot.activeRows <= 0 || !slot.buffers.has('xy_u16')) continue;
                nonEmptySlotCount++;
                let slotHasAll = true;
                for (let k = 0; k < requiredColumns.length; k++) {
                    if (!slot.buffers.has(requiredColumns[k])) {
                        slotHasAll = false;
                        allReady = false;
                        break;
                    }
                }
                if (slotHasAll) readySlotCount++;
            }
            if (allReady || (canForcePromotePending && !hasPendingUpdates)) {
                const pending = this.pendingLanes;
                this.pendingLanes = null;
                if (!allReady && nonEmptySlotCount > 0 && readySlotCount === 0) {
                    this.pruneUnusedColumnBuffers();
                    this.onPendingLanesFailed?.(requiredColumns);
                    this.onRequestedColumnsChanged?.(this.getRequestedColumns());
                } else {
                    this.filterExtraField1 = pending.extraFilterField1;
                    this.filterExtraField2 = pending.extraFilterField2;
                    if (pending.targetConfig) {
                        this.updateEncoding(
                            pending.targetConfig,
                            pending.animateAxes,
                            pending.visualPatch ?? undefined,
                            true
                        );
                    }
                    for (const tile of visibleTiles) {
                        const slotIdx = this.tileKeyToSlot.get(tile.key);
                        const slot = slotIdx !== undefined ? this.slots[slotIdx] : null;
                        if (slot) slot.visible = this.isSlotReadyForCurrentAxes(slot);
                    }
                    this.pruneUnusedColumnBuffers();
                    this.onPendingLanesPromoted?.();
                    this.onRequestedColumnsChanged?.(this.getRequestedColumns());
                }
            }
        } else if (this.isLanesMode) {
            let nonEmptyVisibleCount = 0;
            let visibleReadyCount = 0;
            for (const tile of visibleTiles) {
                const slotIdx = this.tileKeyToSlot.get(tile.key);
                const slot = slotIdx !== undefined ? this.slots[slotIdx] : null;
                if (!slot || slot.activeRows <= 0 || !slot.buffers.has('xy_u16')) continue;
                nonEmptyVisibleCount++;
                if (slot.visible) visibleReadyCount++;
            }
            if (visibleReadyCount > 0) {
                this.emittedZeroReadyErrorSig = '';
            } else if (canForcePromotePending && !hasPendingUpdates && nonEmptyVisibleCount > 0) {
                const activeCols = this.getActiveColumns();
                const sig = activeCols.slice().sort().join('\0');
                if (this.emittedZeroReadyErrorSig !== sig) {
                    this.emittedZeroReadyErrorSig = sig;
                    this.onPendingLanesFailed?.(activeCols);
                }
            }
        }

        return hasPendingUpdates;
    }

    private freeSlot(slotIdx: number, honorDebugSkip: boolean): void {
        const slot = this.slots[slotIdx];
        if (!slot) return;
        for (const buf of slot.buffers.values()) {
            if (honorDebugSkip && this.debugSkipBufferDestroy) this.debugSkippedBuffers.push(buf);
            else buf.destroy();
        }
        slot.buffers.clear();
        slot.sampleColumns.clear();
        slot.sampleRowIndices = null;
        slot.samplePackedXY = null;
        this.slots[slotIdx] = null;
        this.onSlotDisposed?.(slotIdx);
    }

    public unloadTile(key: string): void {
        const slotIdx = this.tileKeyToSlot.get(key);
        if (slotIdx === undefined) return;
        this.tileKeyToSlot.delete(key);
        this.freeSlot(slotIdx, true);
    }

    /** @internal Reclaims buffers intentionally held during the negative-control VRAM leak test. */
    public flushDebugSkippedBuffers(): number {
        const count = this.debugSkippedBuffers.length;
        for (const buf of this.debugSkippedBuffers) {
            buf.destroy();
        }
        this.debugSkippedBuffers.length = 0;
        return count;
    }

    public clearAllTiles(): void {
        this.flushDebugSkippedBuffers();
        for (let i = 0; i < this.maxSlots; i++) {
            this.freeSlot(i, false);
        }
        this.tileKeyToSlot.clear();
        this.resetTransition();
        this.emittedZeroReadyErrorSig = '';
        this.tileClearGeneration = (this.tileClearGeneration + 1) >>> 0;
        this.currentDiscScaleFactor = 1.0;
        this.lastTargetDiscScaleFactor = 1.0;
        this.lastEstimatedUnscaledDiscPixels = 0;
        this.lastDiscBudgetKey = '';
        this.lastDiscHardSnapKey = '';
        this.hasDiscBudgetHistory = false;
        this.discSettleStartScale = 1.0;
        this.discSettleStartMs = 0;
    }

    /** `true` once `currentDiscScaleFactor` has converged to the exact `lastTargetDiscScaleFactor`. */
    public get isDiscScaleSettled(): boolean {
        return this.currentDiscScaleFactor === this.lastTargetDiscScaleFactor;
    }

    /**
     * Estimates visible painted `'disc'` backing-pixel area from the deterministic `<= 256`-row
     * per-slot CPU sample (excluding `0%`-hidden filtered rows) and solves for a smooth uniform
     * proportional scale factor `f in [0.08, 1.0]` shared across `ComputeRasterizer`,
     * `HighlightOverlay`, and `PickingLayer`.
     */
    public resolveDiscScaleFactor(params: {
        camera: Camera2D;
        screenWidth: number;
        screenHeight: number;
        dpr: number;
        logZoom: number;
        filterResources: FilterGpuResources | null;
        projCtx?: AxisProjectionContext;
        advance?: boolean;
    }): number {
        const shouldAdvance = params.advance !== false;
        const budget = this.maxDiscPixels;
        if (
            this.isOpticalPipeline ||
            this.computeMode !== 1 ||
            this.pointShape !== 'disc' ||
            budget === null ||
            !(budget > 0) ||
            !Number.isFinite(budget)
        ) {
            if (shouldAdvance) {
                this.currentDiscScaleFactor = 1.0;
                this.lastTargetDiscScaleFactor = 1.0;
                this.lastEstimatedUnscaledDiscPixels = 0;
                this.lastDiscBudgetKey = '';
                this.hasDiscBudgetHistory = false;
                this.discSettleStartScale = 1.0;
                this.discSettleStartMs = 0;
            }
            return 1.0;
        }

        const { camera, screenWidth, screenHeight, filterResources, projCtx } = params;
        const dpr = Math.max(1.0, params.dpr);
        const logZoom = Math.max(0.0, params.logZoom);
        const cfg = this.currentConfig;
        const prevCfg = this.previousConfig;
        const xAxis = cfg.x;
        const yAxis = cfg.y;
        const colorField = cfg.color.field;
        const sizeField = cfg.size.field;

        const camLeft = camera.position.x + camera.left / camera.zoom;
        const camRight = camera.position.x + camera.right / camera.zoom;
        const camBottom = camera.position.y + camera.bottom / camera.zoom;
        const camTop = camera.position.y + camera.top / camera.zoom;
        const camSpanX = Math.max(1e-12, camRight - camLeft);
        const camSpanY = Math.max(1e-12, camTop - camBottom);
        const invCamSpanX = 1.0 / camSpanX;
        const invCamSpanY = 1.0 / camSpanY;

        let visHash = 2166136261 >>> 0;
        let visSlotCount = 0;
        for (let s = 0; s < this.maxSlots; s++) {
            const slot = this.slots[s];
            if (!slot || !slot.visible || slot.activeRows <= 0 || slot.sampleCount <= 0) continue;
            visSlotCount++;
            visHash = Math.imul(visHash ^ s, 16777619) >>> 0;
            visHash = Math.imul(visHash ^ slot.activeRows, 16777619) >>> 0;
            visHash = Math.imul(visHash ^ slot.sampleRevision, 16777619) >>> 0;
        }

        if (visSlotCount === 0) {
            if (shouldAdvance) {
                this.currentDiscScaleFactor = 1.0;
                this.lastTargetDiscScaleFactor = 1.0;
                this.lastEstimatedUnscaledDiscPixels = 0;
                this.lastDiscBudgetKey = '';
                if (this.hasDiscBudgetHistory) {
                    this.lastDiscCamX = camera.position.x;
                    this.lastDiscCamY = camera.position.y;
                    this.lastDiscLogZoom = logZoom;
                }
                this.discSettleStartScale = 1.0;
                this.discSettleStartMs = 0;
            }
            return 1.0;
        }

        const filter = filterResources?.currentFilter ?? null;
        const hasUserMask = Boolean(filterResources?.hasUserSlotBitmask);
        const hasEgoMask = Boolean(filterResources?.hasEgoSlotBitmask);
        const userUnselOp = filterResources
            ? filterResources.getEffectiveUserUnselectedOpacity()
            : 0.0;
        const egoUnselOp = filterResources?.egoFocusUnselectedOpacity ?? null;
        const cullUserRejected = (Boolean(filter) || hasUserMask) && userUnselOp <= 0.001;
        const cullEgoRejected = hasEgoMask && egoUnselOp !== null && egoUnselOp <= 0.001;

        const rectSig =
            cullUserRejected && filter?.rect
                ? `${filter.rect.minX},${filter.rect.maxX},${filter.rect.minY},${filter.rect.maxY}`
                : '';
        const lassoSig =
            cullUserRejected && filter?.lasso?.points && filter.lasso.points.length >= 3
                ? `${filter.lasso.points.length}:${filter.lasso.points[0][0]},${filter.lasso.points[0][1]}:${filter.lasso.points[filter.lasso.points.length - 1][0]},${filter.lasso.points[filter.lasso.points.length - 1][1]}`
                : '';
        const filterSnapSig =
            cullUserRejected || cullEgoRejected
                ? `${cullUserRejected ? 1 : 0}:${cullEgoRejected ? 1 : 0}:${filterResources?.nonGeoFilterRevision ?? 0}:${filterResources?.maskContentGeneration ?? 0}:${rectSig}:${lassoSig}`
                : 'nocull';

        const dict = colorField ? this.categoricalDictionaries[colorField] : undefined;
        const isCategorical = Boolean(dict && dict.length > 0);
        const hardSnapKey = `${this.tileClearGeneration}|${budget}|${xAxis.field}:${xAxis.transform}:${xAxis.domain[0]},${xAxis.domain[1]}:${xAxis.range[0]},${xAxis.range[1]}|${yAxis.field}:${yAxis.transform}:${yAxis.domain[0]},${yAxis.domain[1]}:${yAxis.range[0]},${yAxis.range[1]}|${colorField}:${isCategorical ? dict!.length : 0}|${sizeField}|${cfg.size.domain[0]},${cfg.size.domain[1]}|${cfg.size.range[0]},${cfg.size.range[1]}|${this.pointSize}|${this.zoomBalance}|${dpr}|${filterSnapSig}`;
        const stateKey = `${hardSnapKey}|${camLeft},${camRight},${camBottom},${camTop}|${screenWidth}x${screenHeight}|${logZoom}|${this.isTransitioning ? this.transitionT : -1}|${visSlotCount}:${visHash}`;

        if (stateKey === this.lastDiscBudgetKey && this.hasDiscBudgetHistory) {
            if (shouldAdvance && this.currentDiscScaleFactor !== this.lastTargetDiscScaleFactor) {
                const elapsedMs = Math.max(0, performance.now() - this.discSettleStartMs);
                if (elapsedMs >= DISC_SCALE_SETTLE_MS) {
                    this.currentDiscScaleFactor = this.lastTargetDiscScaleFactor;
                } else {
                    const inv = 1.0 - elapsedMs / DISC_SCALE_SETTLE_MS;
                    const next =
                        this.discSettleStartScale +
                        (this.lastTargetDiscScaleFactor - this.discSettleStartScale) *
                            (1.0 - inv * inv * inv);
                    this.currentDiscScaleFactor =
                        Math.abs(this.lastTargetDiscScaleFactor - next) <= 1e-6
                            ? this.lastTargetDiscScaleFactor
                            : Math.max(0.08, Math.min(1.0, next));
                }
            }
            return this.currentDiscScaleFactor;
        }

        const projectSampleAxis = (
            axis: InternalAxisConfig,
            column: Float32Array | undefined,
            sampleIdx: number,
            rtc: { base: number; step: number },
            isY: boolean,
            subX: number,
            subY: number
        ): number => {
            const isSpatial = axis.field === 'x_u16' || axis.field === 'y_u16';
            if (isSpatial) {
                const swap = axis.field === (isY ? 'x_u16' : 'y_u16');
                return rtc.base + (swap ? (isY ? subX : subY) : isY ? subY : subX) * rtc.step;
            }
            const val = column![sampleIdx];
            return Number.isNaN(val)
                ? Number.NaN
                : projectSampleNonSpatialRtc(
                      val,
                      axis.domain[0],
                      axis.domain[1],
                      rtc.base,
                      rtc.step,
                      axis.transform === 'literal'
                  );
        };
        const isXSpatial = xAxis.field === 'x_u16' || xAxis.field === 'y_u16';
        const isYSpatial = yAxis.field === 'y_u16' || yAxis.field === 'x_u16';
        const isTransitioning = this.isTransitioning;
        const transitionT = this.transitionT;
        const prevIsXSpatial = prevCfg.x.field === 'x_u16' || prevCfg.x.field === 'y_u16';
        const prevIsYSpatial = prevCfg.y.field === 'y_u16' || prevCfg.y.field === 'x_u16';

        const colorSrc = colorField === 'x_u16' ? 1 : colorField === 'y_u16' ? 2 : 0;
        const sizeSrc = sizeField === 'x_u16' ? 1 : sizeField === 'y_u16' ? 2 : 0;

        const rawPointSizeScale = Math.max(0.1, this.pointSize);
        const zoomBalance = Math.max(0.0, Math.min(1.0, this.zoomBalance));
        const zoomGrowth = Math.pow(2.0, logZoom * zoomBalance);
        const baseMaxDiamCss =
            (2.25 + (6.5 - 2.25) * smoothstep01(2.5, 8.5, logZoom)) *
            Math.max(1.0, rawPointSizeScale);
        const discRequestedMaxCss =
            rawPointSizeScale * zoomGrowth * Math.max(cfg.size.range[0], cfg.size.range[1]);
        const unscaledMaxDiamCss = Math.min(20.0, Math.max(baseMaxDiamCss, discRequestedMaxCss));

        const sizeMin = cfg.size.domain[0];
        const rawSizeSpan = cfg.size.domain[1] - sizeMin;
        const safeSizeSpan = Math.abs(rawSizeSpan) < 1e-6 ? 1e-6 : rawSizeSpan;
        const sizeRangeMin = cfg.size.range[0];
        const sizeRangeSpan = cfg.size.range[1] - sizeRangeMin;

        const boundChannelCols: [string, string, string, string] = [
            colorSrc === 0 ? colorField : '',
            sizeSrc === 0 ? sizeField : '',
            isXSpatial ? this.filterExtraField1 : xAxis.field,
            isYSpatial ? this.filterExtraField2 : yAxis.field,
        ];
        let fFlags = 0;
        let rangeMask = 0;
        let catChans = 0;
        let fU32: Uint32Array | null = null;
        let fF32: Float32Array | null = null;
        let lassoRelPoly: [number, number][] | null = null;

        if (cullUserRejected && filter) {
            const fBuf = new ArrayBuffer(GLOBAL_FILTER_UNIFORM_BYTES);
            const resolvedProj: AxisProjectionContext = projCtx ?? {
                xAxis,
                yAxis,
                rootBounds: this.rootBounds,
                effectiveFlipY: false,
                colOrigins: this.colOrigins,
            };
            fFlags = packGlobalFilterUniforms(fBuf, {
                filter,
                hasSlotBitmask: hasUserMask,
                camLeft,
                camTop,
                projCtx: resolvedProj,
                boundChannelCols,
                categories: this.categoricalDictionaries,
            }).activeFlags;
            fU32 = new Uint32Array(fBuf);
            fF32 = new Float32Array(fBuf);
            rangeMask = fU32[2];
            catChans = fU32[3];
            if ((fFlags & FILTER_FLAG_HAS_LASSO) !== 0 && fU32[1] >= 3) {
                lassoRelPoly = Array.from(
                    { length: fU32[1] },
                    (_, i) => [fF32![72 + i * 2], fF32![72 + i * 2 + 1]] as [number, number]
                );
            }
        }

        const maxNeededSamples = visSlotCount * MAX_TILE_SAMPLE_ROWS;
        if (this.scratchSampleDiams.length < maxNeededSamples) {
            const cap = Math.max(maxNeededSamples, this.scratchSampleDiams.length * 2);
            this.scratchSampleDiams = new Float32Array(cap);
            this.scratchSampleWeights = new Float32Array(cap);
        }
        const diams = this.scratchSampleDiams;
        const weights = this.scratchSampleWeights;
        let sampleUsed = 0;

        for (let slotIdx = 0; slotIdx < this.maxSlots; slotIdx++) {
            const slot = this.slots[slotIdx];
            if (
                !slot ||
                !slot.visible ||
                slot.activeRows <= 0 ||
                slot.sampleCount <= 0 ||
                !slot.samplePackedXY ||
                !slot.sampleRowIndices
            ) {
                continue;
            }

            const sampleCount = slot.sampleCount;
            const rowWeight = slot.activeRows / sampleCount;
            const packedXY = slot.samplePackedXY;
            const rowIndices = slot.sampleRowIndices;
            const xCol = !isXSpatial ? slot.sampleColumns.get(xAxis.field) : undefined;
            const yCol = !isYSpatial ? slot.sampleColumns.get(yAxis.field) : undefined;
            if ((!isXSpatial && !xCol) || (!isYSpatial && !yCol)) continue;

            const prevXCol =
                isTransitioning && !prevIsXSpatial
                    ? slot.sampleColumns.get(prevCfg.x.field)
                    : undefined;
            const prevYCol =
                isTransitioning && !prevIsYSpatial
                    ? slot.sampleColumns.get(prevCfg.y.field)
                    : undefined;
            if (
                isTransitioning &&
                ((!prevIsXSpatial && !prevXCol) || (!prevIsYSpatial && !prevYCol))
            ) {
                continue;
            }

            const colorCol =
                colorSrc === 0 && colorField ? slot.sampleColumns.get(colorField) : undefined;
            const sizeCol =
                sizeSrc === 0 && sizeField ? slot.sampleColumns.get(sizeField) : undefined;
            const boundSampleCols = fF32
                ? [
                      colorCol,
                      sizeCol,
                      boundChannelCols[2] ? slot.sampleColumns.get(boundChannelCols[2]) : undefined,
                      boundChannelCols[3] ? slot.sampleColumns.get(boundChannelCols[3]) : undefined,
                  ]
                : null;

            const rtcX = computeRtcAxis(
                xAxis,
                slot.tileOffsetX,
                slot.tileOffsetY,
                slot.tileScale,
                false,
                camLeft
            );
            const rtcY = computeRtcAxis(
                yAxis,
                slot.tileOffsetX,
                slot.tileOffsetY,
                slot.tileScale,
                true,
                camTop
            );
            const prevRtcX = isTransitioning
                ? computeRtcAxis(
                      prevCfg.x,
                      slot.tileOffsetX,
                      slot.tileOffsetY,
                      slot.tileScale,
                      false,
                      camLeft
                  )
                : null;
            const prevRtcY = isTransitioning
                ? computeRtcAxis(
                      prevCfg.y,
                      slot.tileOffsetX,
                      slot.tileOffsetY,
                      slot.tileScale,
                      true,
                      camTop
                  )
                : null;

            for (let k = 0; k < sampleCount; k++) {
                const rawRowIdx = rowIndices[k];
                if (rawRowIdx >= slot.activeRows) continue;

                if (
                    cullEgoRejected &&
                    filterResources &&
                    !filterResources.isEgoSlotRowSelected(slotIdx, rawRowIdx)
                ) {
                    continue;
                }
                if (
                    cullUserRejected &&
                    hasUserMask &&
                    filterResources &&
                    !filterResources.isUserSlotRowSelected(slotIdx, rawRowIdx)
                ) {
                    continue;
                }

                const pxy = packedXY[k];
                const rawX = pxy & 0xffff;
                const rawY = pxy >>> 16;
                const subX = (rawX + (pcgHash01(rawRowIdx) - 0.5)) / 65535.0;
                const subY = (rawY + (pcgHash01(rawRowIdx + 12345) - 0.5)) / 65535.0;
                const globalX = slot.tileOffsetX + subX * slot.tileScale;
                const globalY = slot.tileOffsetY + subY * slot.tileScale;

                let relWorldX = projectSampleAxis(xAxis, xCol, k, rtcX, false, subX, subY);
                let fromTopY = projectSampleAxis(yAxis, yCol, k, rtcY, true, subX, subY);
                if (Number.isNaN(relWorldX) || Number.isNaN(fromTopY)) continue;

                if (fF32 && fU32 && boundSampleCols) {
                    if (
                        (fFlags & FILTER_FLAG_HAS_RECT) !== 0 &&
                        (relWorldX < fF32[4] ||
                            relWorldX > fF32[5] ||
                            fromTopY < fF32[6] ||
                            fromTopY > fF32[7])
                    ) {
                        continue;
                    }
                    if (
                        lassoRelPoly &&
                        (relWorldX < fF32[8] ||
                            relWorldX > fF32[9] ||
                            fromTopY < fF32[10] ||
                            fromTopY > fF32[11] ||
                            !pointInPolygon2D(relWorldX, fromTopY, lassoRelPoly))
                    ) {
                        continue;
                    }
                    if (rangeMask !== 0) {
                        let rangeOk = true;
                        for (let ch = 0; ch < 6; ch++) {
                            if ((rangeMask & (1 << ch)) === 0) continue;
                            const v =
                                ch === 4
                                    ? globalX
                                    : ch === 5
                                      ? globalY
                                      : (boundSampleCols[ch]?.[k] ?? Number.NaN);
                            if (
                                Number.isNaN(v) ||
                                v < fF32[16 + ch * 4] ||
                                v > fF32[16 + ch * 4 + 1]
                            ) {
                                rangeOk = false;
                                break;
                            }
                        }
                        if (!rangeOk) continue;
                    }
                    const checkCat = (flag: number, shift: number, maskBase: number): boolean => {
                        if ((fFlags & flag) === 0) return true;
                        const cv = boundSampleCols[(catChans >>> shift) & 0xff]?.[k] ?? Number.NaN;
                        if (Number.isNaN(cv) || cv < -0.25 || cv >= MAX_GPU_CATEGORY_CODES - 0.5) {
                            return false;
                        }
                        const code = Math.trunc(cv + 0.5);
                        return (
                            Math.abs(cv - code) <= 0.05 &&
                            ((fU32![maskBase + (code >>> 5)] >>> (code & 31)) & 1) !== 0
                        );
                    };
                    if (
                        !checkCat(FILTER_FLAG_HAS_CAT0, 0, 40) ||
                        !checkCat(FILTER_FLAG_HAS_CAT1, 8, 56)
                    ) {
                        continue;
                    }
                }

                if (!isCategorical && colorSrc === 0 && colorCol && Number.isNaN(colorCol[k])) {
                    continue;
                }

                if (isTransitioning && prevRtcX && prevRtcY) {
                    const prevRelX = projectSampleAxis(
                        prevCfg.x,
                        prevXCol,
                        k,
                        prevRtcX,
                        false,
                        subX,
                        subY
                    );
                    const prevFromTopY = projectSampleAxis(
                        prevCfg.y,
                        prevYCol,
                        k,
                        prevRtcY,
                        true,
                        subX,
                        subY
                    );
                    if (Number.isNaN(prevRelX) || Number.isNaN(prevFromTopY)) continue;
                    relWorldX = prevRelX + (relWorldX - prevRelX) * transitionT;
                    fromTopY = prevFromTopY + (fromTopY - prevFromTopY) * transitionT;
                }

                const ndcX = relWorldX * invCamSpanX;
                const ndcY = fromTopY * invCamSpanY;
                if (!(ndcX >= 0.0 && ndcX < 1.0 && ndcY >= 0.0 && ndcY < 1.0)) continue;

                let rawSize =
                    sizeSrc === 1 ? globalX : sizeSrc === 2 ? globalY : sizeCol ? sizeCol[k] : 0.0;
                if (!Number.isFinite(rawSize)) rawSize = 0.0;
                const sT = Math.max(0.0, Math.min(1.0, (rawSize - sizeMin) / safeSizeSpan));
                const mappedSize = sizeRangeMin + sizeRangeSpan * sT;
                const diamCss0 = Math.min(
                    rawPointSizeScale * zoomGrowth * mappedSize,
                    unscaledMaxDiamCss
                );
                diams[sampleUsed] = diamCss0 * dpr;
                weights[sampleUsed] = rowWeight;
                sampleUsed++;
            }
        }

        const subPivotPx = 1.35 * dpr;
        const evalPaintedPixels = (scale: number): number => {
            let total = 0.0;
            for (let j = 0; j < sampleUsed; j++) {
                const dPx = diams[j] * scale;
                if (dPx <= subPivotPx) {
                    total += weights[j];
                } else {
                    const radPx = Math.max(0.55, 0.5 * dPx);
                    const rPad = radPx + 0.5;
                    total += weights[j] * (Math.PI * rPad * rPad);
                }
            }
            return total;
        };

        const unscaledPixels = sampleUsed > 0 ? evalPaintedPixels(1.0) : 0.0;
        if (shouldAdvance) this.lastEstimatedUnscaledDiscPixels = unscaledPixels;

        let targetScale = 1.0;
        if (unscaledPixels > budget) {
            let lo = 0.08;
            let hi = 1.0;
            if (evalPaintedPixels(lo) < budget) {
                for (let it = 0; it < 8; it++) {
                    const mid = 0.5 * (lo + hi);
                    if (evalPaintedPixels(mid) > budget) hi = mid;
                    else lo = mid;
                }
            }
            targetScale = lo;
        }
        targetScale = Math.max(0.08, Math.min(1.0, targetScale));

        const camDiag = Math.max(1e-12, Math.hypot(camSpanX, camSpanY));
        const panFrac = this.hasDiscBudgetHistory
            ? Math.hypot(
                  camera.position.x - this.lastDiscCamX,
                  camera.position.y - this.lastDiscCamY
              ) / camDiag
            : 0.0;
        const dLogZoom = this.hasDiscBudgetHistory ? Math.abs(logZoom - this.lastDiscLogZoom) : 0.0;

        let nextScale: number;
        const prevScale = this.currentDiscScaleFactor;
        if (
            !this.hasDiscBudgetHistory ||
            hardSnapKey !== this.lastDiscHardSnapKey ||
            panFrac > 1.2 ||
            dLogZoom > 1.5
        ) {
            nextScale = targetScale;
        } else if (targetScale === 1.0 && prevScale > 0.985) {
            nextScale = 1.0;
        } else if (
            dLogZoom < 1e-5 &&
            Math.abs(targetScale - prevScale) / Math.max(0.05, prevScale) < 0.025
        ) {
            nextScale = prevScale;
        } else {
            const rate =
                targetScale < prevScale
                    ? 3.2 * panFrac + 2.8 * dLogZoom
                    : 1.2 * panFrac + 2.0 * dLogZoom;
            const minStep = targetScale < prevScale ? 0.16 : 0.06;
            const alpha = 1.0 - Math.exp(-Math.max(minStep, rate));
            nextScale = prevScale + (targetScale - prevScale) * alpha;
            if (targetScale === 1.0 && nextScale > 0.992) nextScale = 1.0;
        }

        const clampedNext =
            Math.abs(targetScale - nextScale) <= 1e-6
                ? targetScale
                : Math.max(0.08, Math.min(1.0, nextScale));
        if (!shouldAdvance) return clampedNext;

        this.lastTargetDiscScaleFactor = targetScale;
        this.currentDiscScaleFactor = clampedNext;
        this.discSettleStartScale = clampedNext;
        this.discSettleStartMs = performance.now();
        this.lastDiscBudgetKey = stateKey;
        this.lastDiscHardSnapKey = hardSnapKey;
        this.lastDiscCamX = camera.position.x;
        this.lastDiscCamY = camera.position.y;
        this.lastDiscLogZoom = logZoom;
        this.hasDiscBudgetHistory = true;
        return this.currentDiscScaleFactor;
    }

    public dispose(): void {
        this.clearAllTiles();
        this.clearDictionaries();
    }
}
