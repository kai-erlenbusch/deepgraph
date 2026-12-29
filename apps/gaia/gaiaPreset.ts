import type {
    CustomColorStops,
    DeepgraphPreset,
    DeepgraphPresetResolver,
    OpticalToneMapping,
    TileSource,
    ViewOptionsPatch,
    ZoomRevealConfig,
} from '../../src/index.ts';

/** 5-stop perceptual stellar blackbody ramp (`bp_rp` blue -> white -> gold -> red) over `[-5.0, 5.0]`. */
export const GAIA_BLACKBODY_STOPS: CustomColorStops = [
    0x1122aa,
    0x55aadd,
    0xffffff,
    0xff9900,
    0xcc2200,
];

/** 5-stop perceptual GSP-Phot effective-temperature (`teff_gspphot`) ramp. */
export const GAIA_TEFF_STOPS: CustomColorStops = [
    0x1c3da8,
    0x6b78c7,
    0xd4c2db,
    0xe08f9e,
    0xad2438,
];

/**
 * 3-knot zoom-progressive faint-star reveal for reversed `[21.0, 0.0]` apparent G-band magnitude
 * (`1/3` -> `G <= 14.0` at overview `logZoom <= 1.2`, ramping to `-1/21` -> `G <= 22.0` at `logZoom >= 4.5`).
 */
export const GAIA_ZOOM_REVEAL: ZoomRevealConfig = {
    thresholds: [7 / 21, -1 / 21],
    logZoomStops: [1.2, 2.5, 4.5],
    midProgress: 1.5 / 8.0,
    feather: 1 / 21,
};

/**
 * Multi-magnitude astronomical optical dynamic-range & exposure profile for Gaia all-sky splatting:
 * - compresses dense Galactic-bulge saturation at mid-zoom (`0.35`) while lifting faint extragalactic
 *   resolved fields (M31, M33, LMC/SMC) past `logZoom > 5.20`.
 */
export const GAIA_OPTICAL_TONE: OpticalToneMapping = {
    overviewContrast: {
        logZoomFade: [0.72, 1.18],
        sizeRamp: [8.6 / 21, 11.8 / 21],
        sizeGain: [0.96, 1.68],
        opacityRamp: [8.0 / 21, 11.5 / 21],
        opacityGain: [0.10, 1.24],
    },
    deepHighlightBoost: {
        logZoomRange: [5.20, 8.60],
        minT: 1.8 / 21,
        slope: 11.55,
    },
    autoExposure: {
        midZoomDip: {
            logZoomRange: [1.80, 4.80],
            minExposure: 0.35,
        },
        deepLifts: [
            { logZoomRange: [5.20, 5.62], gain: 0.28 },
            { logZoomRange: [6.50, 9.00], gain: 0.72, power: 1.20 },
        ],
    },
};

/**
 * True-Light physical linear-flux + live GPU Lupton `arcsinh` tone-mapping profile (`Column C` / `P0`)
 * for `.arrowtiles v0.2` Gaia archives with 2-magnitude split `"area"` grids (`SPEC.md §7.5.4`).
 */
export const GAIA_TRUE_LIGHT_OPTICAL_TONE: OpticalToneMapping = {
    fluxModel: {
        pow10: -0.4,
        brightCompression: true,
        brightKnee: {
            base: 6.5,
            log10ZoomSlope: 7.6,
            limit: 20.3,
            exponent: 0.4,
            deepZoomLog10Range: [1.6, 2.5],
            minGate: 0.4,
        },
        spread: {
            baseSigma: 0.42,
            deepSigmaAdd: 0.25,
            brightGrow: 0.12,
            maxSigma: 4.0,
        },
    },
    arcsinhStretch: {
        gamma: 2.1,
        saturation: 2.7,
        linearPalette: false,
        blackPoint: 0.8,
        whiteRange: 4.0,
        peakWeight: 0.6,
        stretchK: 0.4,
        maxK: 60.0,
        topScale: 0.68,
        highlightKnee: 0.8,
    },
};

export const GAIA_FALLBACK_STATS: Record<string, { min: number; max: number }> = {
    phot_g_mean_mag: { min: 0.0, max: 21.0 },
    abs_m: { min: -2.0, max: 18.0 },
    bp_rp: { min: -0.5, max: 4.0 },
    radial_velocity: { min: -150.0, max: 150.0 },
    teff_gspphot: { min: 3000.0, max: 10000.0 },
    parallax: { min: 0.0, max: 20.0 },
    pmra: { min: -100.0, max: 100.0 },
    pmdec: { min: -100.0, max: 100.0 },
};

export const GAIA_DEMO_PRESET: DeepgraphPreset = {
    name: 'gaia-dr3',
    fallbackRootBounds: { minX: -2.0, maxX: 2.0, minY: -1.0, maxY: 1.0 },
    fallbackStats: GAIA_FALLBACK_STATS,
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
        pipeline: 'optical',
        flipY: false,
        color: {
            field: 'bp_rp',
            scale: GAIA_BLACKBODY_STOPS,
            domain: [-5.0, 5.0],
        },
        size: {
            field: 'phot_g_mean_mag',
            domain: [21.0, 0.0],
            zoomReveal: GAIA_ZOOM_REVEAL,
        },
        opticalTone: GAIA_OPTICAL_TONE,
    },
};

export const GAIA_V02_DEMO_PRESET: DeepgraphPreset = {
    ...GAIA_DEMO_PRESET,
    defaultEncoding: {
        pipeline: 'optical',
        flipY: false,
        color: {
            field: 'bp_rp',
            scale: GAIA_BLACKBODY_STOPS,
            domain: [-5.0, 5.0],
        },
        size: {
            field: 'phot_g_mean_mag',
            domain: [21.0, 0.0],
            zoomReveal: null,
        },
        opticalTone: GAIA_TRUE_LIGHT_OPTICAL_TONE,
        exposure: 'auto',
    },
};

export function isGaiaSourceHint(source: TileSource): boolean {
    let rawName = '';
    if (typeof source === 'string') {
        rawName = source;
    } else if (typeof File !== 'undefined' && source instanceof File) {
        rawName = source.name;
    } else if ('name' in source && typeof (source as { name?: unknown }).name === 'string') {
        rawName = String((source as { name?: string }).name);
    } else {
        const custom = source as { key?: string; getKey?: () => string };
        rawName = custom.key ?? custom.getKey?.() ?? '';
    }
    return rawName.toLowerCase().includes('gaia');
}

export function isGaiaMetadata(rawMetadata: Record<string, any> | undefined): boolean {
    if (!rawMetadata) return false;
    const viewObj =
        typeof rawMetadata.view === 'object' && rawMetadata.view !== null
            ? rawMetadata.view
            : rawMetadata;
    if (viewObj?.mode === 'Gaia Baseline') return true;
    const stats = rawMetadata.stats;
    return Boolean(
        stats &&
            typeof stats === 'object' &&
            Object.prototype.hasOwnProperty.call(stats, 'phot_g_mean_mag') &&
            Object.prototype.hasOwnProperty.call(stats, 'bp_rp')
    );
}

export function hasGaiaV02SplitFluxArea(rawMetadata: Record<string, any> | undefined): boolean {
    const grids = rawMetadata?.area?.grids;
    if (!Array.isArray(grids)) return false;
    return grids.some(
        (g: any) =>
            g &&
            typeof g === 'object' &&
            g.split?.column === 'phot_g_mean_mag' &&
            Array.isArray(g.sums) &&
            g.sums.some(
                (s: any) =>
                    (s?.column === undefined || s?.column === null) &&
                    s?.weight?.column === 'phot_g_mean_mag'
            )
    );
}

/** Preset resolver invoked inside `DatasetSession.open()` right after reading archive metadata. */
export const resolveDemoPreset: DeepgraphPresetResolver = (rawMetadata, source) => {
    const meta = rawMetadata as Record<string, any>;
    if (isGaiaSourceHint(source) || isGaiaMetadata(meta)) {
        return hasGaiaV02SplitFluxArea(meta) ? GAIA_V02_DEMO_PRESET : GAIA_DEMO_PRESET;
    }
    return undefined;
};

export const GAIA_SCIENCE_LENS_NAMES = [
    'Sky in Colour (G, BP-RP)',
    'Effective Temperature (GSP-Phot Teff)',
    'Radial Velocities (Mean km/s)',
    'Apparent Color-Magnitude Diagram (BP-RP vs G)',
    'Custom Chart Mode',
] as const;

/**
 * Remaining ESA `iow_20230613` composite maps not yet materialized in the local 8-column `.arrowtiles`
 * build (columns exist in ESA DR3/DR4 catalogs; motion views additionally await app-level EdgeOverlay/LIC).
 */
export const GAIA_UNBUILT_ARCHIVE_VIEWS: ReadonlyArray<{
    label: string;
    requiredColumns: string;
}> = [
    { label: '1. Star Trails (+400 kyr)', requiredColumns: 'parallax_error + app EdgeOverlay trails' },
    { label: '2. Stellar Age (FLAME)', requiredColumns: 'astrophysical_parameters.age_flame' },
    { label: '3. Dust Reddening (G - G_RVS)', requiredColumns: 'gaia_source.grvs_mag' },
    { label: '4. RR Lyrae Metallicity', requiredColumns: 'vari_rrlyrae.metallicity' },
    { label: '5. Stellar Extinction (A0)', requiredColumns: 'gaia_source.azero_gspphot' },
    { label: '6. Interstellar Medium (DIB)', requiredColumns: 'astrophysical_parameters.dibew_gspspec' },
    { label: '8. Chemical Map [M/H]', requiredColumns: 'astrophysical_parameters.mh_gspspec' },
    { label: '9. 3D Motion Streamlines', requiredColumns: 'parallax_error + app streamlines / LIC' },
];

export interface ScienceLensApplication {
    modeLabel: 'Gaia Baseline' | 'Chart Mode';
    aggregationLabel?: 'Mean Field (Per-Pixel Mean)' | 'Additive Points';
    patch: ViewOptionsPatch;
    sliderColorBounds?: [number, number];
    sliderSizeBounds?: [number, number];
}

export function buildScienceLensPatch(
    lens: string,
    gaiaMagCol: string,
    currentAggregationLabel: string,
    useTrueLight = false
): ScienceLensApplication {
    if (lens === 'Sky in Colour (G, BP-RP)') {
        return {
            modeLabel: 'Gaia Baseline',
            sliderColorBounds: [-5.0, 5.0],
            sliderSizeBounds: [0.0, 21.0],
            patch: {
                pipeline: 'optical',
                xField: null,
                yField: null,
                flipY: false,
                colorField: 'bp_rp',
                colorScale: GAIA_BLACKBODY_STOPS,
                colorMin: -5.0,
                colorMax: 5.0,
                sizeField: gaiaMagCol,
                sizeMin: 21.0,
                sizeMax: 0.0,
                sizeZoomReveal: useTrueLight ? null : GAIA_ZOOM_REVEAL,
                opticalTone: useTrueLight ? GAIA_TRUE_LIGHT_OPTICAL_TONE : GAIA_OPTICAL_TONE,
                ...(useTrueLight ? { exposure: 'auto' as const } : {}),
                lightBackground: false,
                invertScale: false,
            },
        };
    }

    if (lens === 'Effective Temperature (GSP-Phot Teff)') {
        return {
            modeLabel: 'Chart Mode',
            aggregationLabel: 'Mean Field (Per-Pixel Mean)',
            sliderColorBounds: [3000.0, 10000.0],
            sliderSizeBounds: [0.0, 21.0],
            patch: {
                pipeline: 'cartesian',
                aggregation: 'mean_field',
                xField: null,
                yField: null,
                flipY: false,
                colorField: 'teff_gspphot',
                colorScale: GAIA_TEFF_STOPS,
                colorMin: 5400.0,
                colorMax: 7100.0,
                sizeField: gaiaMagCol,
                sizeMin: 0.0,
                sizeMax: 21.0,
                sizeZoomReveal: null,
                opticalTone: null,
                smoothingKernel: 1,
                invertScale: true,
                lightBackground: true,
            },
        };
    }

    if (lens === 'Radial Velocities (Mean km/s)') {
        return {
            modeLabel: 'Chart Mode',
            aggregationLabel: 'Mean Field (Per-Pixel Mean)',
            sliderColorBounds: [-150.0, 150.0],
            sliderSizeBounds: [0.0, 21.0],
            patch: {
                pipeline: 'cartesian',
                aggregation: 'mean_field',
                xField: null,
                yField: null,
                flipY: false,
                colorField: 'radial_velocity',
                colorScale: 'magma',
                colorMin: -42.0,
                colorMax: 42.0,
                sizeField: gaiaMagCol,
                sizeMin: 0.0,
                sizeMax: 21.0,
                sizeZoomReveal: null,
                opticalTone: null,
                smoothingKernel: 1,
                invertScale: false,
                lightBackground: false,
            },
        };
    }

    if (lens === 'Apparent Color-Magnitude Diagram (BP-RP vs G)') {
        return {
            modeLabel: 'Chart Mode',
            aggregationLabel: 'Additive Points',
            sliderColorBounds: [-1.0, 5.0],
            sliderSizeBounds: [0.0, 21.0],
            patch: {
                pipeline: 'cartesian',
                aggregation: 'points',
                xField: 'bp_rp',
                yField: gaiaMagCol,
                flipY: true,
                colorField: 'bp_rp',
                colorScale: 'coolwarm',
                colorMin: -0.5,
                colorMax: 3.5,
                sizeField: gaiaMagCol,
                sizeMin: 0.0,
                sizeMax: 20.0,
                sizeZoomReveal: null,
                opticalTone: null,
                invertScale: false,
                lightBackground: false,
            },
        };
    }

    // 'Custom Chart Mode'
    return {
        modeLabel: 'Chart Mode',
        patch: {
            pipeline: 'cartesian',
            aggregation:
                currentAggregationLabel === 'Mean Field (Per-Pixel Mean)'
                    ? 'mean_field'
                    : 'points',
            sizeZoomReveal: null,
            opticalTone: null,
        },
    };
}
