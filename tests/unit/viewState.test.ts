import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { ViewState } from '../../src/lib/ViewState.ts';
import type { DatasetSession } from '../../src/lib/DatasetSession.ts';

function makeMockSession(overrides?: Partial<{
    rootBounds: { minX: number; maxX: number; minY: number; maxY: number };
    dataBounds: { min_x: number; max_x: number; min_y: number; max_y: number } | undefined;
    stats: Record<string, { min: number; max: number; null_count: number }>;
    categories: Record<string, string[]>;
    colOrigins: Record<string, number>;
    embeddedView: Record<string, unknown>;
}>): DatasetSession {
    const rootBounds = overrides?.rootBounds ?? { minX: 0, maxX: 100, minY: 0, maxY: 100 };
    const dataBounds =
        overrides && 'dataBounds' in overrides
            ? overrides.dataBounds
            : { min_x: 10, max_x: 90, min_y: 20, max_y: 80 };
    const stats = overrides?.stats ?? {
        cad_x: { min: -500, max: 1500, null_count: 0 },
        cad_y: { min: 100, max: 900, null_count: 0 },
        unix_ts: { min: 1_710_000_000.0, max: 1_710_003_600.0, null_count: 0 },
        bp_rp: { min: -0.5, max: 4.5, null_count: 0 },
    };
    const categories = overrides?.categories ?? {
        model: ['gpt-4', 'claude-3', 'llama-3', 'mixtral'],
    };
    const colOrigins = overrides?.colOrigins ?? {
        unix_ts: 1_710_000_000.0,
    };

    return {
        colOrigins,
        embeddedView: overrides?.embeddedView ?? {},
        setRequestedColumns: () => {},
        summary: {
            format: 'arrowtiles',
            version: '0.1',
            tiling: 'quadtree',
            archiveMaxZoom: 4,
            totalRows: 1000,
            isLegacyV00: false,
            droppedColumns: [],
            schemaFields: ['cad_x', 'cad_y', 'unix_ts', 'bp_rp', 'model'],
            rootBounds,
            dataBounds,
            stats,
            categories,
        },
    } as unknown as DatasetSession;
}

describe('ViewState — literal transform, spatial flipY, optical preservation & 1D RTO', () => {
    it('keeps literal custom axes non-spatial (world = data) instead of hijacking x_u16/y_u16', () => {
        const session = makeMockSession();
        const vs = new ViewState();
        vs.applyEncoding(
            {
                x: { field: 'cad_x', transform: 'literal' },
                y: { field: 'cad_y', transform: 'literal' },
            },
            session.summary.stats,
            session.summary.categories
        );

        assert.equal(vs.isSpatialX, false);
        assert.equal(vs.isSpatialY, false);
        assert.equal(vs.hasCustomWorldScale, true);

        const m = vs.resolveAxisMapping(session);
        assert.deepEqual(m.xRange, [-500, 1500]);
        assert.deepEqual(m.yRange, [100, 900]);
        assert.deepEqual(m.dataXSpan, [-500, 1500]);
        assert.deepEqual(m.dataYSpan, [100, 900]);
    });

    it('avoids double-negating spatial dataYSpan when flipY: true is set on spatial coordinates', () => {
        const session = makeMockSession();
        const vsNormal = new ViewState();
        const mNormal = vsNormal.resolveAxisMapping(session);
        // Normal spatial: yRange=[100, 0], dataYSpan=[max_y=80, min_y=20] -> world 100 maps to max_y=80 (top)
        assert.deepEqual(mNormal.yRange, [100, 0]);
        assert.deepEqual(mNormal.dataYSpan, [80, 20]);

        const vsFlipped = new ViewState();
        vsFlipped.applyEncoding({ flipY: true }, session.summary.stats, session.summary.categories);
        const mFlipped = vsFlipped.resolveAxisMapping(session);
        // Flipped spatial: yRange=[0, 100], dataYSpan=[80, 20] -> world 0 (bottom) maps to max_y=80, world 100 (top) maps to min_y=20!
        assert.deepEqual(mFlipped.yRange, [0, 100]);
        assert.deepEqual(mFlipped.dataYSpan, [80, 20]);

        // Verify setViewport / getViewport round-trip math on flipped spatial Y
        const targetY = 65;
        const ty = (targetY - mFlipped.dataYSpan[0]) / (mFlipped.dataYSpan[1] - mFlipped.dataYSpan[0]);
        const worldY = mFlipped.yRange[0] + ty * (mFlipped.yRange[1] - mFlipped.yRange[0]);
        const roundTripTy = (worldY - mFlipped.yRange[0]) / (mFlipped.yRange[1] - mFlipped.yRange[0]);
        const roundTripDataY =
            mFlipped.dataYSpan[0] + roundTripTy * (mFlipped.dataYSpan[1] - mFlipped.dataYSpan[0]);
        assert.ok(Math.abs(roundTripDataY - targetY) < 1e-12);
        // Since 65 > midpoint 50 and Y is flipped, worldY must be in bottom half (< 50)
        assert.ok(worldY < 50);
    });

    it('enforces options.encoding > preset.defaultEncoding > metadata.view precedence and preserves optical pipeline across color scales & reversed size domains', () => {
        const session = makeMockSession({
            embeddedView: {
                colorField: 'cad_x',
                colorScale: 'plasma',
                colorDomain: [-100, 100],
                sizeField: 'cad_y',
                sizeDomain: [0, 50],
                flipY: true,
            },
        });
        const customStops = [0x1122aa, 0xffffff, 0xcc2200] as const;
        const vs = new ViewState();
        vs.initFromSession(session, {
            name: 'custom-optical',
            renderPipeline: 'optical',
            defaultEncoding: {
                flipY: false,
                color: { field: 'bp_rp', scale: customStops, domain: [-5.0, 5.0] },
                size: { field: 'cad_y', domain: [21.0, 0.0], zoomReveal: [1 / 3, -1 / 21] },
            },
        });
        const snap0 = vs.snapshot();
        assert.equal(snap0.pipeline, 'optical');
        assert.equal(snap0.flipY, false);
        assert.equal(snap0.colorField, 'bp_rp');
        assert.deepEqual(snap0.colorScale, customStops);
        assert.equal(snap0.colorMin, -5.0);
        assert.equal(snap0.colorMax, 5.0);
        assert.equal(snap0.sizeMin, 21.0);
        assert.equal(snap0.sizeMax, 0.0);
        assert.deepEqual(snap0.sizeZoomReveal, [1 / 3, -1 / 21]);

        // Changing color.scale (including 'turbo' or 'viridis') preserves 'optical' pipeline!
        vs.applyEncoding(
            { color: { field: 'bp_rp', scale: 'turbo', domain: [0.0, 3.0] } },
            session.summary.stats
        );
        const snap1 = vs.snapshot();
        assert.equal(snap1.pipeline, 'optical');
        assert.equal(snap1.colorScale, 'turbo');
        assert.equal(snap1.colorMin, 0.0);
        assert.equal(snap1.colorMax, 3.0);

        // Round-tripping `setEncoding(getEncoding())` (`applyEncoding(toEncoding())`) stays in 'optical'
        // and preserves `ZoomRevealConfig` + `OpticalToneMapping` idempotently!
        vs.applyEncoding(
            {
                size: {
                    field: 'cad_y',
                    domain: [21.0, 0.0],
                    zoomReveal: {
                        thresholds: [1 / 3, -1 / 21],
                        logZoomStops: [1.2, 2.5, 4.5],
                        midProgress: 1.5 / 8.0,
                        feather: 1 / 21,
                    },
                },
                opticalTone: {
                    deepHighlightBoost: { logZoomRange: [5.2, 8.6], minT: 1.8 / 21, slope: 11.55 },
                },
            },
            session.summary.stats
        );
        const exportedEnc = vs.toEncoding();
        assert.equal(exportedEnc.pipeline, 'optical');
        assert.equal('aggregation' in exportedEnc, false);
        vs.applyEncoding(exportedEnc, session.summary.stats, session.summary.categories);
        const snapRoundTrip = vs.snapshot();
        assert.equal(snapRoundTrip.pipeline, 'optical');
        assert.deepEqual(snapRoundTrip.opticalTone, {
            deepHighlightBoost: { logZoomRange: [5.2, 8.6], minT: 1.8 / 21, slope: 11.55 },
        });
    });

    it('defaults categorical chart axes to [0, K-1] and keeps 1D RTO strictly internal to GPU config', () => {
        const session = makeMockSession();
        const vs = new ViewState();
        vs.applyEncoding(
            {
                x: 'model',
                y: 'unix_ts',
                color: { field: 'unix_ts', scale: 'viridis' },
            },
            session.summary.stats,
            session.summary.categories
        );

        // Public snapshot & resolved mapping stay 100% in unshifted user coordinates!
        const snap = vs.snapshot();
        const resolved = vs.resolveAxisMapping(session);
        assert.equal(snap.xDomain, undefined);
        assert.deepEqual(resolved.xDomain, [0, 3]);
        assert.deepEqual(resolved.yDomain, [1_710_000_000.0, 1_710_003_600.0]);
        assert.equal(snap.colorMin, 1_710_000_000.0);
        assert.equal(snap.colorMax, 1_710_003_600.0);

        // GPU TileStore config shifts unix_ts by -colOrigins.unix_ts -> [0, 3600]!
        let capturedNext: any = null;
        const mockStore = {
            computeMode: 1,
            categoricalDictionaries: session.summary.categories,
            colOrigins: {} as Record<string, number>,
            setOpticalTone: () => {},
            updateEncoding: (next: any) => {
                capturedNext = next;
                return ['xy_u16', 'model', 'unix_ts'];
            },
        };
        vs.syncToTileStore(mockStore as any, session, false);
        assert.deepEqual(capturedNext.x.domain, [0, 3]);
        assert.deepEqual(capturedNext.y.domain, [0, 3600]);
        assert.deepEqual(capturedNext.color.domain, [0, 3600]);
        assert.equal(mockStore.colOrigins.unix_ts, 1_710_000_000.0);
    });

    it('clears colorField and sizeField cleanly when encoding.color or encoding.size is null', () => {
        const session = makeMockSession();
        const vs = new ViewState();
        vs.applyEncoding(
            {
                color: { field: 'bp_rp', scale: 'viridis' },
                size: { field: 'cad_x' },
            },
            session.summary.stats,
            session.summary.categories
        );
        assert.equal(vs.snapshot().colorField, 'bp_rp');
        assert.equal(vs.snapshot().sizeField, 'cad_x');

        vs.applyEncoding(
            { color: null, size: null },
            session.summary.stats,
            session.summary.categories
        );
        assert.equal(vs.snapshot().colorField, '');
        assert.equal(vs.snapshot().sizeField, '');
    });

    it('round-trips pointShape and backgroundColor with idempotent sRGB luminance auto-derivation', () => {
        const session = makeMockSession();
        const vs = new ViewState();
        vs.initFromSession(session);

        // Default state: 'soft', null backgroundColor, dark background
        assert.equal(vs.snapshot().pointShape, 'soft');
        assert.equal(vs.snapshot().backgroundColor, null);
        assert.equal(vs.snapshot().lightBackground, false);

        // Paper-light background hex auto-derives lightBackground = true and stays idempotent across toEncoding()
        vs.applyEncoding({ pointShape: 'disc', backgroundColor: '#F8F9FB' });
        assert.equal(vs.snapshot().pointShape, 'disc');
        assert.equal(vs.snapshot().backgroundColor, '#f8f9fb');
        assert.equal(vs.snapshot().lightBackground, true);

        const exportedLight = vs.toEncoding();
        vs.applyEncoding(exportedLight);
        assert.equal(vs.snapshot().pointShape, 'disc');
        assert.equal(vs.snapshot().backgroundColor, '#f8f9fb');
        assert.equal(vs.snapshot().lightBackground, true);

        // Switching to deep slate-navy 0x121621 without lightBackground auto-flips lightBackground -> false
        vs.patch({ backgroundColor: 0x121621 });
        assert.equal(vs.snapshot().backgroundColor, '#121621');
        assert.equal(vs.snapshot().lightBackground, false);

        const exportedDark = vs.toEncoding();
        vs.applyEncoding(exportedDark);
        assert.equal(vs.snapshot().backgroundColor, '#121621');
        assert.equal(vs.snapshot().lightBackground, false);

        // Resetting backgroundColor to null without lightBackground resets to dark default
        vs.patch({ backgroundColor: null, pointShape: 'soft' });
        assert.equal(vs.snapshot().backgroundColor, null);
        assert.equal(vs.snapshot().lightBackground, false);
        assert.equal(vs.snapshot().pointShape, 'soft');
        assert.equal(vs.snapshot().maxDiscPixels, 12_000_000);

        // Configurable & disableable maxDiscPixels round-trips cleanly across toEncoding()
        vs.applyEncoding({ pointShape: 'disc', maxDiscPixels: 8_500_000 });
        assert.equal(vs.snapshot().maxDiscPixels, 8_500_000);
        const encCustomBudget = vs.toEncoding();
        vs.applyEncoding(encCustomBudget);
        assert.equal(vs.snapshot().maxDiscPixels, 8_500_000);

        vs.patch({ maxDiscPixels: null });
        assert.equal(vs.snapshot().maxDiscPixels, null);
        vs.applyEncoding(vs.toEncoding());
        assert.equal(vs.snapshot().maxDiscPixels, null);
    });
});
