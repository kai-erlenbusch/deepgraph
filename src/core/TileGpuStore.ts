import type { TileData } from '../PMTilesClient.ts';
import type {
    BoundingBox,
    ColorScaleName,
    CustomColorStops,
    OpticalToneMapping,
    PointShape,
    ZoomRevealSpec,
} from '../lib/types.ts';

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

export function cloneZoomReveal(zr: ZoomRevealSpec | null | undefined): ZoomRevealSpec | null {
    if (!zr) return null;
    if (Array.isArray(zr)) {
        return [Number(zr[0]), Number(zr[1])];
    }
    return {
        thresholds: [Number(zr.thresholds[0]), Number(zr.thresholds[1])],
        ...(zr.logZoomStops
            ? {
                  logZoomStops:
                      zr.logZoomStops.length === 3
                          ? [
                                Number(zr.logZoomStops[0]),
                                Number(zr.logZoomStops[1]),
                                Number(zr.logZoomStops[2]),
                            ]
                          : [Number(zr.logZoomStops[0]), Number(zr.logZoomStops[1])],
              }
            : {}),
        ...(zr.midProgress !== undefined ? { midProgress: Number(zr.midProgress) } : {}),
        ...(zr.feather !== undefined ? { feather: Number(zr.feather) } : {}),
    };
}

export function cloneOpticalTone(
    ot: OpticalToneMapping | null | undefined
): OpticalToneMapping | null {
    if (!ot) return null;
    return {
        ...(ot.overviewContrast
            ? {
                  overviewContrast: {
                      logZoomFade: [
                          Number(ot.overviewContrast.logZoomFade[0]),
                          Number(ot.overviewContrast.logZoomFade[1]),
                      ],
                      sizeRamp: [
                          Number(ot.overviewContrast.sizeRamp[0]),
                          Number(ot.overviewContrast.sizeRamp[1]),
                      ],
                      sizeGain: [
                          Number(ot.overviewContrast.sizeGain[0]),
                          Number(ot.overviewContrast.sizeGain[1]),
                      ],
                      opacityRamp: [
                          Number(ot.overviewContrast.opacityRamp[0]),
                          Number(ot.overviewContrast.opacityRamp[1]),
                      ],
                      opacityGain: [
                          Number(ot.overviewContrast.opacityGain[0]),
                          Number(ot.overviewContrast.opacityGain[1]),
                      ],
                  },
              }
            : {}),
        ...(ot.deepHighlightBoost
            ? {
                  deepHighlightBoost: {
                      logZoomRange: [
                          Number(ot.deepHighlightBoost.logZoomRange[0]),
                          Number(ot.deepHighlightBoost.logZoomRange[1]),
                      ],
                      minT: Number(ot.deepHighlightBoost.minT),
                      slope: Number(ot.deepHighlightBoost.slope),
                  },
              }
            : {}),
        ...(ot.autoExposure
            ? {
                  autoExposure: {
                      ...(ot.autoExposure.midZoomDip
                          ? {
                                midZoomDip: {
                                    logZoomRange: [
                                        Number(ot.autoExposure.midZoomDip.logZoomRange[0]),
                                        Number(ot.autoExposure.midZoomDip.logZoomRange[1]),
                                    ],
                                    minExposure: Number(ot.autoExposure.midZoomDip.minExposure),
                                },
                            }
                          : {}),
                      ...(ot.autoExposure.deepLifts
                          ? {
                                deepLifts: ot.autoExposure.deepLifts.map((l) => ({
                                    logZoomRange: [
                                        Number(l.logZoomRange[0]),
                                        Number(l.logZoomRange[1]),
                                    ] as [number, number],
                                    gain: Number(l.gain),
                                    ...(l.power !== undefined ? { power: Number(l.power) } : {}),
                                })),
                            }
                          : {}),
                  },
              }
            : {}),
    };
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

function smoothstep01Cpu(edge0: number, edge1: number, x: number): number {
    const t = Math.max(0.0, Math.min(1.0, (x - edge0) / Math.max(1e-6, edge1 - edge0)));
    return t * t * (3.0 - 2.0 * t);
}

function ramp5Cpu(
    t: number,
    c1: readonly [number, number, number],
    c2: readonly [number, number, number],
    c3: readonly [number, number, number],
    c4: readonly [number, number, number],
    c5: readonly [number, number, number]
): [number, number, number] {
    const s1 = smoothstep01Cpu(0.0, 0.25, t);
    const s2 = smoothstep01Cpu(0.25, 0.50, t);
    const s3 = smoothstep01Cpu(0.50, 0.75, t);
    const s4 = smoothstep01Cpu(0.75, 1.00, t);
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
        const idx1 = idx0 + 1;
        const localT = smoothstep01Cpu(0.0, 1.0, Math.max(0.0, Math.min(1.0, scaled - idx0)));
        const h0 = customStops[idx0] >>> 0;
        const h1 = customStops[idx1] >>> 0;
        const r0 = ((h0 >>> 16) & 255) / 255.0;
        const g0 = ((h0 >>> 8) & 255) / 255.0;
        const b0 = (h0 & 255) / 255.0;
        const r1 = ((h1 >>> 16) & 255) / 255.0;
        const g1 = ((h1 >>> 8) & 255) / 255.0;
        const b1 = (h1 & 255) / 255.0;
        rgb = [r0 + (r1 - r0) * localT, g0 + (g1 - g0) * localT, b0 + (b1 - b0) * localT];
    } else {
        switch (scale) {
            case 'plasma':
                rgb = ramp5Cpu(t, [0.05, 0.03, 0.528], [0.494, 0.012, 0.658], [0.798, 0.28, 0.47], [0.973, 0.58, 0.254], [0.94, 0.975, 0.131]);
                break;
            case 'magma':
                rgb = ramp5Cpu(t, [0.001, 0.0, 0.014], [0.316, 0.071, 0.485], [0.716, 0.215, 0.475], [0.987, 0.535, 0.382], [0.987, 0.991, 0.75]);
                break;
            case 'inferno':
                rgb = ramp5Cpu(t, [0.001, 0.0, 0.014], [0.341, 0.062, 0.429], [0.735, 0.216, 0.33], [0.978, 0.557, 0.035], [0.988, 0.998, 0.645]);
                break;
            case 'rdbu':
                rgb = ramp5Cpu(t, [0.035, 0.188, 0.42], [0.259, 0.573, 0.776], [0.965, 0.965, 0.965], [0.937, 0.396, 0.282], [0.502, 0.0, 0.149]);
                break;
            case 'coolwarm':
                rgb = ramp5Cpu(t, [0.23, 0.299, 0.754], [0.553, 0.69, 0.996], [0.865, 0.865, 0.865], [0.957, 0.604, 0.482], [0.706, 0.016, 0.15]);
                break;
            case 'jet':
                rgb = ramp5Cpu(t, [0.05, 0.05, 0.65], [0.0, 0.65, 0.95], [0.35, 0.9, 0.35], [0.98, 0.75, 0.05], [0.8, 0.05, 0.05]);
                break;
            case 'turbo': {
                const x = t;
                const x2 = x * x;
                const x3 = x2 * x;
                const x4 = x2 * x2;
                const x5 = x3 * x2;
                rgb = [
                    Math.max(0.0, Math.min(1.0, 0.13572138 + 4.6153926 * x - 42.66032258 * x2 + 132.13108234 * x3 - 152.94239396 * x4 + 59.28637943 * x5)),
                    Math.max(0.0, Math.min(1.0, 0.09140261 + 2.19418839 * x + 4.84296658 * x2 - 14.18503333 * x3 + 4.27729857 * x4 + 2.82956604 * x5)),
                    Math.max(0.0, Math.min(1.0, 0.1066733 + 12.64194608 * x - 60.58204836 * x2 + 110.36276771 * x3 - 89.90310912 * x4 + 27.34824973 * x5)),
                ];
                break;
            }
            default:
                rgb = ramp5Cpu(t, [0.267, 0.005, 0.329], [0.23, 0.322, 0.546], [0.128, 0.567, 0.551], [0.369, 0.789, 0.383], [0.993, 0.906, 0.144]);
                break;
        }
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
    visible: boolean;
    tileOffsetX: number; // Float64 exact [0..1)
    tileOffsetY: number; // Float64 exact [0..1)
    tileScale: number;   // Float64 exact 2^-z
    spawnTime: number;
    buffers: Map<string, GPUBuffer>;
}

/**
 * Direct WebGPU Tile Buffer Store (`D9` Compute-Only).
 *
 * Manages deterministic, exact-sized `GPUBuffer` lifecycles per tile and column
 * directly on `GPUDevice` without Three.js geometry or node-material wrappers.
 */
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
    private readonly transitionDurationMs = 2000;

    // Shader mode & uniform state
    public computeMode = 1; // 0 = Additive Optical, 1 = Log-Density Points, 2 = Mean Field
    public isOpticalPipeline = false;
    /** Optional unmapped filter columns bound into idle `@binding(4)` / `@binding(5)` on spatial maps (`Step 3A`). */
    public filterExtraField1 = '';
    public filterExtraField2 = '';
    public kernelRadius = 1.0;
    public pointShape: PointShape = 'soft';
    public lightBackground = false;
    public backgroundColorHex: number | null = null;
    public invertColorScale = false;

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

    public categoricalDictionaries: Record<string, string[]> = {};
    public colOrigins: Record<string, number> = {};
    public categoricalPalette: readonly number[] = DEFAULT_CATEGORICAL_PALETTE;
    public customColorStops: number[] = [];
    public paletteDirty = true;

    private onReleaseCpuTileBuffers?: (tile: TileData) => void;
    public onSlotBindingsInvalidated?: (slot: number) => void;
    public onSlotDisposed?: (slot: number) => void;
    public onSlotMaskUploaded?: (
        slot: number,
        userMaskSlices: ReadonlyArray<ArrayBuffer> | undefined,
        egoMaskSlices: ReadonlyArray<ArrayBuffer> | undefined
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
        const addIfColumn = (f: string | undefined) => {
            if (f && f !== 'x_u16' && f !== 'y_u16' && f !== 'xy_u16') {
                cols.add(f);
            }
        };

        addIfColumn(config.x.field);
        addIfColumn(config.y.field);
        addIfColumn(config.color.field);
        addIfColumn(config.size.field);
        addIfColumn(this.filterExtraField1);
        addIfColumn(this.filterExtraField2);

        if (this.isTransitioning) {
            addIfColumn(this.previousConfig.x.field);
            addIfColumn(this.previousConfig.y.field);
        }

        return Array.from(cols);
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

    public updateEncoding(nextConfig: InternalEncodingConfig, animateAxes = true): string[] {
        const prev = this.currentConfig;
        const axesChanged =
            animateAxes &&
            (prev.x.field !== nextConfig.x.field ||
                prev.y.field !== nextConfig.y.field ||
                Math.sign(prev.y.range[1] - prev.y.range[0]) !==
                    Math.sign(nextConfig.y.range[1] - nextConfig.y.range[0]));

        if (axesChanged) {
            this.previousConfig = {
                x: { ...prev.x, domain: [...prev.x.domain], range: [...prev.x.range] },
                y: { ...prev.y, domain: [...prev.y.domain], range: [...prev.y.range] },
                color: {
                    ...prev.color,
                    range: Array.isArray(prev.color.range)
                        ? [...prev.color.range]
                        : prev.color.range,
                    domain: [...prev.color.domain],
                },
                size: {
                    ...prev.size,
                    domain: [...prev.size.domain],
                    range: [...prev.size.range],
                    zoomReveal: cloneZoomReveal(prev.size.zoomReveal),
                },
            };
            this.isTransitioning = true;
            this.transitionStartMs = performance.now();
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

        this.currentConfig = {
            x: { ...nextConfig.x, domain: [...nextConfig.x.domain], range: [...nextConfig.x.range] },
            y: { ...nextConfig.y, domain: [...nextConfig.y.domain], range: [...nextConfig.y.range] },
            color: {
                ...nextConfig.color,
                range: Array.isArray(nextConfig.color.range)
                    ? nextStops.length >= 2
                        ? nextStops
                        : 'viridis'
                    : nextConfig.color.range,
                domain: [...nextConfig.color.domain],
            },
            size: {
                ...nextConfig.size,
                domain: [...nextConfig.size.domain],
                range: [...nextConfig.size.range],
                zoomReveal: cloneZoomReveal(nextConfig.size.zoomReveal),
            },
        };

        for (let i = 0; i < this.maxSlots; i++) {
            const s = this.slots[i];
            if (s && s.visible && !this.isSlotReadyForCurrentAxes(s)) {
                s.visible = false;
            }
        }
        return this.getActiveColumns(this.currentConfig);
    }

    private isSlotReadyForCurrentAxes(slot: GpuTileSlot): boolean {
        if (slot.activeRows <= 0 || !slot.buffers.has('xy_u16')) return false;
        const xf = this.currentConfig.x.field;
        const yf = this.currentConfig.y.field;
        if (xf && xf !== 'x_u16' && xf !== 'y_u16' && !slot.buffers.has(xf)) return false;
        if (yf && yf !== 'y_u16' && yf !== 'x_u16' && !slot.buffers.has(yf)) return false;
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
            const rawProgress = Math.min(
                1.0,
                Math.max(0.0, (nowMs - this.transitionStartMs) / this.transitionDurationMs)
            );
            // Smoothstep cubic easing
            this.transitionT = rawProgress * rawProgress * (3.0 - 2.0 * rawProgress);
            if (rawProgress >= 1.0) {
                this.isTransitioning = false;
                this.transitionT = 1.0;
                this.previousConfig = this.currentConfig;
            }
        } else {
            this.transitionT = 1.0;
        }

        const zr = this.currentConfig.size.zoomReveal;
        const thresholds = Array.isArray(zr) ? zr : zr?.thresholds;
        if (thresholds && Number.isFinite(thresholds[0]) && Number.isFinite(thresholds[1])) {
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
    }

    /**
     * Synchronizes visible tiles with GPU slots.
     * Note: Off-screen tiles remain cached in VRAM until `PMTilesClient` evicts them via `unloadTile(key)`,
     * allowing CPU `tile.columns` `ArrayBuffer`s to be released immediately after GPU upload (`0 MB` duplicate CPU retention).
     */
    public updateVisibleTiles(visibleTiles: TileData[]): boolean {
        const frameStart = performance.now();
        let hasPendingUpdates = false;

        // Mark all slots invisible first; only currently visible tiles are dispatched this frame
        for (let i = 0; i < this.maxSlots; i++) {
            const s = this.slots[i];
            if (s) s.visible = false;
        }

        let uploadedThisFrame = 0;
        const activeCols = this.getActiveColumns(this.currentConfig);

        for (const tile of visibleTiles) {
            let slotIdx = this.tileKeyToSlot.get(tile.key);
            const isNewSlot = slotIdx === undefined;
            const needsUpload = isNewSlot || Boolean(tile.needsUpdate);

            if (needsUpload && uploadedThisFrame >= 2 && performance.now() - frameStart > 8.0) {
                if (slotIdx !== undefined && this.slots[slotIdx]) {
                    this.slots[slotIdx]!.visible = this.isSlotReadyForCurrentAxes(
                        this.slots[slotIdx]!
                    );
                }
                hasPendingUpdates = true;
                continue;
            }

            if (slotIdx === undefined) {
                slotIdx = this.findFreeSlot();
                if (slotIdx === -1) continue;

                const [zStr, txStr, tyStr] = tile.key.split('/');
                const z = parseInt(zStr, 10);
                const scale = Math.pow(0.5, z); // Exact IEEE-754 Float64 power-of-two!
                const tileOffsetX = parseInt(txStr, 10) * scale;
                const tileOffsetY = parseInt(tyStr, 10) * scale;

                const newSlot: GpuTileSlot = {
                    key: tile.key,
                    totalRows: tile.numRows,
                    activeRows: 0,
                    visible: false,
                    tileOffsetX,
                    tileOffsetY,
                    tileScale: scale,
                    spawnTime: performance.now() * 0.001,
                    buffers: new Map(),
                };
                this.slots[slotIdx] = newSlot;
                this.tileKeyToSlot.set(tile.key, slotIdx);
                tile.needsUpdate = true;
            }

            const slot = this.slots[slotIdx]!;
            if (tile.needsUpdate) {
                const [zStr, txStr, tyStr] = tile.key.split('/');
                const z = parseInt(zStr, 10);
                const scale = Math.pow(0.5, z);
                slot.tileOffsetX = parseInt(txStr, 10) * scale;
                slot.tileOffsetY = parseInt(tyStr, 10) * scale;
                slot.tileScale = scale;
                slot.totalRows = tile.numRows;
                slot.activeRows = Math.max(0, tile.numRows);
                slot.spawnTime = performance.now() * 0.001;

                for (const col of activeCols) {
                    const cpuBuf = tile.columns?.[col];
                    if (cpuBuf) {
                        this.uploadColumnBuffer(slot, col, cpuBuf, tile.numRows);
                    }
                }
                // Also upload any extra decoded columns present on `tile.columns` before releasing CPU RAM
                if (tile.columns) {
                    for (const [col, cpuBuf] of Object.entries(tile.columns)) {
                        if (!slot.buffers.has(col) && cpuBuf) {
                            this.uploadColumnBuffer(slot, col, cpuBuf, tile.numRows);
                        }
                    }
                }

                if (this.onSlotMaskUploaded) {
                    if (isNewSlot) {
                        this.onSlotMaskUploaded(
                            slotIdx,
                            tile.rowMaskSlices ?? [],
                            tile.egoRowMaskSlices ?? []
                        );
                    } else if (tile.rowMaskSlices || tile.egoRowMaskSlices) {
                        this.onSlotMaskUploaded(slotIdx, tile.rowMaskSlices, tile.egoRowMaskSlices);
                    }
                }

                tile.needsUpdate = false;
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

        return hasPendingUpdates;
    }

    public unloadTile(key: string): void {
        const slotIdx = this.tileKeyToSlot.get(key);
        if (slotIdx === undefined) return;
        const slot = this.slots[slotIdx];
        if (slot) {
            for (const buf of slot.buffers.values()) {
                if (this.debugSkipBufferDestroy) {
                    this.debugSkippedBuffers.push(buf);
                } else {
                    buf.destroy();
                }
            }
            slot.buffers.clear();
        }
        this.slots[slotIdx] = null;
        this.tileKeyToSlot.delete(key);
        if (this.onSlotDisposed) {
            this.onSlotDisposed(slotIdx);
        }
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
            const slot = this.slots[i];
            if (slot) {
                for (const buf of slot.buffers.values()) {
                    buf.destroy();
                }
                slot.buffers.clear();
                this.slots[i] = null;
                if (this.onSlotDisposed) {
                    this.onSlotDisposed(i);
                }
            }
        }
        this.tileKeyToSlot.clear();
    }

    public dispose(): void {
        this.clearAllTiles();
        this.clearDictionaries();
    }
}
