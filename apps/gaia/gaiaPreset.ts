import type {
    CustomColorStops,
    DeepgraphPreset,
    DeepgraphPresetResolver,
    TileSource,
    ViewOptionsPatch,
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
 * Normalized `[overviewMinT, deepMinT]` zoom-progressive faint-star reveal for reversed
 * `[21.0, 0.0]` apparent G-band magnitude (`1/3` -> `G <= 14.0` at overview, `-1/21` -> `G <= 22.0` at deep zoom).
 */
export const GAIA_ZOOM_REVEAL: [number, number] = [7 / 21, -1 / 21];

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
    defaultEncoding: {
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
    return viewObj?.mode === 'Gaia Baseline';
}

/** Preset resolver invoked inside `DatasetSession.open()` right after reading archive metadata. */
export const resolveDemoPreset: DeepgraphPresetResolver = (rawMetadata, source) => {
    if (isGaiaSourceHint(source) || isGaiaMetadata(rawMetadata as Record<string, any>)) {
        return GAIA_DEMO_PRESET;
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

export const GAIA_AWAITING_DR4_VIEWS: ReadonlyArray<{
    label: string;
    requiredColumns: string;
}> = [
    { label: 'Stellar Age (FLAME)', requiredColumns: 'age_flame (Gaia DR4)' },
    { label: 'Dust Reddening (G - G_RVS)', requiredColumns: 'phot_grvs_mean_mag (Gaia DR4)' },
    { label: 'RR Lyrae Metallicity', requiredColumns: 'vari_rrlyrae [Fe/H] (Gaia DR4)' },
    { label: 'Stellar Extinction (A0)', requiredColumns: 'azero_gspphot (Gaia DR4)' },
    { label: 'Interstellar Medium (DIB)', requiredColumns: 'dib_lambda / ew_dib (Gaia DR4)' },
    { label: 'Chemical Composition [M/H]', requiredColumns: 'mh_gspphot / fem_gspspec (Gaia DR4)' },
    { label: '<100 pc 6D Proper-Motion Arcs', requiredColumns: 'EdgeOverlay proper-motion arcs (Gaia DR4)' },
];

export interface ScienceLensApplication {
    modeLabel: 'Gaia Baseline' | 'Chart Mode';
    aggregationLabel?: 'Mean Field (HEALPix-style)' | 'Additive Points';
    patch: ViewOptionsPatch;
    sliderColorBounds?: [number, number];
    sliderSizeBounds?: [number, number];
}

export function buildScienceLensPatch(
    lens: string,
    gaiaMagCol: string,
    currentAggregationLabel: string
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
                sizeZoomReveal: GAIA_ZOOM_REVEAL,
                lightBackground: false,
                invertScale: false,
            },
        };
    }

    if (lens === 'Effective Temperature (GSP-Phot Teff)') {
        return {
            modeLabel: 'Chart Mode',
            aggregationLabel: 'Mean Field (HEALPix-style)',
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
                smoothingKernel: 1,
                invertScale: true,
                lightBackground: true,
            },
        };
    }

    if (lens === 'Radial Velocities (Mean km/s)') {
        return {
            modeLabel: 'Chart Mode',
            aggregationLabel: 'Mean Field (HEALPix-style)',
            sliderColorBounds: [-150.0, 150.0],
            sliderSizeBounds: [0.0, 21.0],
            patch: {
                pipeline: 'cartesian',
                aggregation: 'mean_field',
                xField: null,
                yField: null,
                flipY: false,
                colorField: 'radial_velocity',
                colorScale: 'rdbu',
                colorMin: -42.0,
                colorMax: 42.0,
                sizeField: gaiaMagCol,
                sizeMin: 0.0,
                sizeMax: 21.0,
                sizeZoomReveal: null,
                smoothingKernel: 1,
                invertScale: false,
                lightBackground: true,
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
                currentAggregationLabel === 'Mean Field (HEALPix-style)'
                    ? 'mean_field'
                    : 'points',
            sizeZoomReveal: null,
        },
    };
}
