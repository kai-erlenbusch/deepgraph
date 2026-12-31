import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { ViewState, formatColorBoundValue } from '../../src/lib/ViewState.ts';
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

    it('reverses or settles mid-flight axis transitions in TileGpuStore without position jumps across 800+ random changes', async () => {
        const prevUsage = (globalThis as any).GPUBufferUsage;
        if (!prevUsage) {
            (globalThis as any).GPUBufferUsage = { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4 };
        }
        const realNow = performance.now.bind(performance);
        let fakeNow = 10_000;
        (performance as any).now = () => fakeNow;
        try {
            const { TileGpuStore } = await import('../../src/core/TileGpuStore.ts');
            const fakeDevice: any = {
                createBuffer: ({ size }: { size: number }) => ({ size, destroy() {} }),
                queue: { writeBuffer() {} },
            };
            const store = new TileGpuStore(
                fakeDevice,
                { minX: -1, maxX: 1, minY: -1, maxY: 1 },
                8
            );
            const session = makeMockSession({
                rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
                dataBounds: undefined,
            });
            const vs = new ViewState();
            vs.initFromSession(session);
            vs.syncToTileStore(store, session, false);

            let seed = 7;
            const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
            const rows = Array.from({ length: 40 }, () => ({
                x_u16: rnd(),
                y_u16: rnd(),
                cad_x: -500 + rnd() * 2000,
                bp_rp: -0.5 + rnd() * 5.0,
                model: Math.floor(rnd() * 4),
            }));
            const views = [
                { x: null, y: null, flipY: false },
                {
                    x: { field: 'cad_x', domain: [-500, 1500] as [number, number] },
                    y: { field: 'model', domain: [-0.5, 3.5] as [number, number] },
                    flipY: true,
                },
                {
                    x: { field: 'model', domain: [-0.5, 3.5] as [number, number] },
                    y: { field: 'bp_rp', domain: [-0.5, 4.5] as [number, number] },
                    flipY: false,
                },
                {
                    x: null,
                    y: { field: 'bp_rp', domain: [-0.5, 4.5] as [number, number] },
                    flipY: false,
                },
            ];

            const projectAxis = (a: any, r: Record<string, number>) => {
                const u =
                    a.field === 'x_u16' || a.field === 'y_u16'
                        ? r[a.field]
                        : (r[a.field] - a.domain[0]) / (a.domain[1] - a.domain[0]);
                return a.range[0] + u * (a.range[1] - a.range[0]);
            };
            const samplePositions = () => {
                const t = store.isTransitioning ? store.transitionT : 1.0;
                return rows.map((r) => {
                    const ax0 = projectAxis(store.previousConfig.x, r);
                    const ax1 = projectAxis(store.currentConfig.x, r);
                    const ay0 = projectAxis(store.previousConfig.y, r);
                    const ay1 = projectAxis(store.currentConfig.y, r);
                    return [ax0 + (ax1 - ax0) * t, ay0 + (ay1 - ay0) * t] as const;
                });
            };
            const applyView = (enc: any, animate = true) => {
                vs.applyEncoding(enc, session.summary.stats, session.summary.categories);
                vs.syncToTileStore(store, session, animate);
            };

            // 1. Exact instant-continuity check at 25%, 45%, 65% for reversal AND third-view handoff
            for (const frac of [0.25, 0.45, 0.65]) {
                for (const targetIdx of [0, 2]) {
                    applyView(views[0], false);
                    store.resetTransition();
                    applyView(views[1], true);
                    fakeNow += 2000 * frac;
                    store.updateFrameState(1.0, fakeNow);
                    const before = samplePositions();
                    applyView(views[targetIdx], true);
                    const after = samplePositions();
                    for (let i = 0; i < before.length; i++) {
                        assert.ok(
                            Math.hypot(after[i][0] - before[i][0], after[i][1] - before[i][1]) <
                                1e-12,
                            `expected 0 jump at ${frac * 100}% -> view ${targetIdx}`
                        );
                    }
                    // Colour change while third view waits must preserve queuedAxes
                    if (targetIdx === 2) {
                        assert.ok(store.queuedAxes !== null);
                        const activeCols = store.getActiveColumns();
                        assert.ok(activeCols.includes('bp_rp'), 'waiting view column requested immediately');
                        applyView({ color: { field: 'bp_rp', scale: 'turbo' } }, true);
                        assert.ok(store.queuedAxes !== null, 'colour update keeps third view waiting');
                    }
                    const tChange = fakeNow;
                    while ((store.isTransitioning || store.queuedAxes) && fakeNow - tChange < 5000) {
                        fakeNow += 4;
                        store.updateFrameState(1.0, fakeNow);
                    }
                    assert.ok(fakeNow - tChange <= 2260, `took ${fakeNow - tChange} ms`);
                    const wantX = views[targetIdx].x?.field ?? 'x_u16';
                    const wantY = views[targetIdx].y?.field ?? 'y_u16';
                    assert.equal(store.currentConfig.x.field, wantX);
                    assert.equal(store.currentConfig.y.field, wantY);
                }
            }

            // 2. 200 random multi-click sequences (800+ view switches) stepped in 4 ms increments
            let jumps = 0;
            let biggestStep = 0;
            let wrongFinal = 0;
            let clicks = 0;
            let longestMs = 0;

            for (let q = 0; q < 200; q++) {
                let last = samplePositions();
                const n = 2 + Math.floor(rnd() * 6);
                let vIdx = 0;
                for (let k = 0; k < n; k++) {
                    vIdx = Math.floor(rnd() * views.length);
                    applyView(views[vIdx], true);
                    clicks++;
                    const immediate = samplePositions();
                    let stepMax = 0;
                    for (let r = 0; r < immediate.length; r++) {
                        stepMax = Math.max(
                            stepMax,
                            Math.hypot(immediate[r][0] - last[r][0], immediate[r][1] - last[r][1]) /
                                2
                        );
                    }
                    last = immediate;
                    const steps = 5 + Math.floor(rnd() * (k === n - 1 ? 1 : 400));
                    for (let s = 0; s < steps; s++) {
                        fakeNow += 4;
                        store.updateFrameState(1.0, fakeNow);
                        const cur = samplePositions();
                        for (let r = 0; r < cur.length; r++) {
                            stepMax = Math.max(
                                stepMax,
                                Math.hypot(cur[r][0] - last[r][0], cur[r][1] - last[r][1]) / 2
                            );
                        }
                        last = cur;
                    }
                    if (stepMax > 0.05) jumps++;
                    biggestStep = Math.max(biggestStep, stepMax);
                }
                const t0 = fakeNow;
                while ((store.isTransitioning || store.queuedAxes) && fakeNow - t0 < 9000) {
                    fakeNow += 4;
                    store.updateFrameState(1.0, fakeNow);
                    const cur = samplePositions();
                    for (let r = 0; r < cur.length; r++) {
                        biggestStep = Math.max(
                            biggestStep,
                            Math.hypot(cur[r][0] - last[r][0], cur[r][1] - last[r][1]) / 2
                        );
                    }
                    last = cur;
                }
                longestMs = Math.max(longestMs, fakeNow - t0);
                const wantX = views[vIdx].x?.field ?? 'x_u16';
                const wantY = views[vIdx].y?.field ?? 'y_u16';
                if (
                    store.currentConfig.x.field !== wantX ||
                    store.currentConfig.y.field !== wantY
                ) {
                    wrongFinal++;
                }
            }

            assert.ok(clicks >= 800);
            assert.equal(jumps, 0);
            assert.equal(wrongFinal, 0);
            assert.ok(biggestStep < 0.05, `expected <5% step, got ${(biggestStep * 100).toFixed(2)}%`);
            assert.ok(longestMs <= 2260, `expected <=2260 ms to rest, got ${longestMs} ms`);

            // 3. resetTransition() drops any waiting view and running transition cleanly
            applyView(views[0], false);
            store.resetTransition();
            applyView(views[1], true);
            fakeNow += 600;
            store.updateFrameState(1.0, fakeNow);
            applyView(views[2], true);
            assert.ok(store.queuedAxes !== null);
            store.resetTransition();
            assert.equal(store.queuedAxes, null);
            assert.equal(store.isTransitioning, false);
            assert.equal(store.transitionT, 1.0);

            // 4. Synchronous back-to-back axis switches in the same tick (`rawMoveProgress === 0`)
            //    must collapse directly from `previousConfig` without queuing a settle or requesting
            //    unused intermediate columns (`unix_ts`, `cad_y`), and `!animateAxes` snaps when axes differ.
            applyView(views[0], false);
            store.resetTransition();
            applyView(
                {
                    x: { field: 'unix_ts', domain: [1_710_000_000, 1_710_003_600] },
                    y: { field: 'cad_y', domain: [100, 900] },
                },
                true
            ); // intermediate at fakeNow (progress = 0)
            applyView(views[3], true); // immediate override `x: null, y: bp_rp` at exact same fakeNow
            assert.equal(store.queuedAxes, null, '0-progress override must not queue a settle');
            assert.equal(store.previousConfig.x.field, 'x_u16');
            assert.equal(store.currentConfig.y.field, 'bp_rp');
            assert.equal(
                store.getActiveColumns().includes('unix_ts'),
                false,
                'unrendered intermediate column unix_ts must not be requested'
            );
            assert.equal(
                store.getActiveColumns().includes('cad_y'),
                false,
                'unrendered intermediate column cad_y must not be requested'
            );

            // A -> B -> A at progress = 0 returns immediately to rest at A
            applyView(views[0], false);
            store.resetTransition();
            applyView(views[1], true);
            applyView(views[0], true);
            assert.equal(store.isTransitioning, false);
            assert.equal(store.queuedAxes, null);
            assert.equal(store.transitionT, 1.0);

            // Explicit non-animated update (`animateAxes = false`) to different axes while queuedAxes
            // is waiting snaps immediately instead of leaving a shortened settle running
            applyView(views[1], true);
            fakeNow += 400;
            store.updateFrameState(1.0, fakeNow);
            applyView(views[2], true);
            assert.ok(store.queuedAxes !== null);
            applyView(views[0], false);
            assert.equal(store.queuedAxes, null);
            assert.equal(store.isTransitioning, false);
            assert.equal(store.transitionT, 1.0);

            store.dispose();
        } finally {
            (performance as any).now = realNow;
            if (prevUsage === undefined) {
                delete (globalThis as any).GPUBufferUsage;
            } else {
                (globalThis as any).GPUBufferUsage = prevUsage;
            }
        }
    });

    it('enforces keepColumns in TileGpuStore and maxTileCacheBytes LRU eviction in PMTilesClient while protecting on-screen and Z0..Z2 tiles', async () => {
        const prevUsage = (globalThis as any).GPUBufferUsage;
        if (!prevUsage) {
            (globalThis as any).GPUBufferUsage = { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4 };
        }
        const prevWorker = (globalThis as any).Worker;
        (globalThis as any).Worker = class MockWorker {
            public onmessage: ((e: any) => void) | null = null;
            postMessage() {}
            terminate() {}
        };
        try {
            const { TileGpuStore } = await import('../../src/core/TileGpuStore.ts');
            const {
                PMTilesClient,
                DEFAULT_MAX_TILE_CACHE_BYTES,
                normalizeMaxTileCacheBytes,
            } = await import('../../src/PMTilesClient.ts');

            assert.equal(DEFAULT_MAX_TILE_CACHE_BYTES, 512 * 1024 * 1024);
            assert.equal(normalizeMaxTileCacheBytes(undefined), 512 * 1024 * 1024);
            assert.equal(normalizeMaxTileCacheBytes(null), Infinity);
            assert.equal(normalizeMaxTileCacheBytes(0), Infinity);
            assert.equal(normalizeMaxTileCacheBytes(-50), Infinity);
            assert.equal(normalizeMaxTileCacheBytes(100 * 1024 * 1024), 100 * 1024 * 1024);

            const fakeDevice: any = {
                createBuffer: ({ size }: { size: number }) => ({ size, destroy() {} }),
                queue: { writeBuffer() {} },
            };
            const store = new TileGpuStore(fakeDevice, { minX: -1, maxX: 1, minY: -1, maxY: 1 }, 8);
            store.setKeepColumns(['parallax', 'pmra', 'pmdec']);
            const cols = store.getActiveColumns();
            assert.ok(cols.includes('parallax'));
            assert.ok(cols.includes('pmra'));
            assert.ok(cols.includes('pmdec'));

            // Dataset swap (`clearDictionaries`) resets kept columns cleanly
            store.clearDictionaries();
            const colsAfterClear = store.getActiveColumns();
            assert.equal(colsAfterClear.includes('parallax'), false);
            store.dispose();

            // PMTilesClient byte-budget eviction test
            const perTileBytes = new Map<string, number>([
                ['0/0/0', 30], // Z0 foundation (protected)
                ['2/1/1', 30], // Z2 foundation (protected)
                ['4/2/2', 40], // Z4 on-screen (protected)
                ['4/0/0', 25], // Z4 off-screen oldest (t=100) -> evicted 1st
                ['4/0/1', 25], // Z4 off-screen middle (t=200) -> evicted 2nd
                ['4/0/2', 25], // Z4 off-screen newest (t=300) -> kept once <= 125 B
            ]);
            let liveBytes = Array.from(perTileBytes.values()).reduce((a, b) => a + b, 0); // 175 B
            const unloaded: string[] = [];

            const client = new PMTilesClient(
                { key: 'mock', getBytes: async () => ({ data: new ArrayBuffer(0) }) },
                [],
                { minX: -1, maxX: 1, minY: -1, maxY: 1 },
                250,
                null,
                14,
                125, // 125-byte GPU budget (well below 250-tile count limit)
                () => liveBytes
            );
            client.onTileUnloaded = (k) => {
                unloaded.push(k);
                liveBytes -= perTileBytes.get(k) ?? 0;
            };
            const cAny = client as any;
            const timestamps: Record<string, number> = {
                '0/0/0': 10,
                '2/1/1': 20,
                '4/2/2': 400,
                '4/0/0': 100,
                '4/0/1': 200,
                '4/0/2': 300,
            };
            for (const [k, ts] of Object.entries(timestamps)) {
                cAny.activeTiles.set(k, { key: k, columns: {}, numRows: 10, uploadedToGpu: true });
                cAny.lastSeenTimestamp.set(k, ts);
            }
            cAny.currentlyVisibleIds = new Set(['0/0/0', '4/2/2']);

            const evictedCount = client.enforceCacheLimits();
            assert.equal(evictedCount, 2);
            assert.deepEqual(unloaded, ['4/0/0', '4/0/1']);
            assert.equal(liveBytes, 125);
            assert.equal(cAny.activeTiles.has('4/0/2'), true);

            // Setting an even tighter cap (50 B) where protected tiles alone (`0/0/0` + `2/1/1` + `4/2/2` = 100 B)
            // exceed the cap evicts only the last off-screen Z4 tile (`4/0/2`) and terminates without dropping protected tiles!
            cAny.maxCacheBytes = 50;
            const evictedTight = client.enforceCacheLimits();
            assert.equal(evictedTight, 1);
            assert.deepEqual(unloaded, ['4/0/0', '4/0/1', '4/0/2']);
            assert.equal(liveBytes, 100);
            assert.deepEqual(Array.from(cAny.activeTiles.keys()).sort(), ['0/0/0', '2/1/1', '4/2/2']);
            assert.equal(client.enforceCacheLimits(), 0);

            client.destroy();
        } finally {
            if (prevWorker === undefined) {
                delete (globalThis as any).Worker;
            } else {
                (globalThis as any).Worker = prevWorker;
            }
            if (prevUsage === undefined) {
                delete (globalThis as any).GPUBufferUsage;
            } else {
                (globalThis as any).GPUBufferUsage = prevUsage;
            }
        }
    });

    it('enforces VRAM-only keepColumns, blink-free column append (preserving spawnTime & sXY), and pendingLanes anti-blank hold in TileGpuStore on v0.2 lanes archives', async () => {
        const prevUsage = (globalThis as any).GPUBufferUsage;
        if (!prevUsage) {
            (globalThis as any).GPUBufferUsage = { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4 };
        }
        try {
            const { TileGpuStore } = await import('../../src/core/TileGpuStore.ts');
            const destroyedLabels: string[] = [];
            const fakeDevice: any = {
                createBuffer: ({ size, label }: { size: number; label: string }) => ({
                    size,
                    label,
                    destroy() {
                        destroyedLabels.push(label);
                    },
                }),
                queue: { writeBuffer() {} },
            };
            const store = new TileGpuStore(fakeDevice, { minX: -1, maxX: 1, minY: -1, maxY: 1 }, 8);
            const evictedCols: [string, string][] = [];
            store.onColumnEvictedFromSlot = (tileKey, colName) => {
                evictedCols.push([tileKey, colName]);
            };

            // 1. In v0.2 lanes mode, keepColumns is a VRAM retention policy ONLY — never requested on Frame 1!
            store.setArchiveMode(true, ['sort_val', 'val_f32', 'val_f64', 'cat_group']);
            store.setKeepColumns(['val_f32']);
            store.updateEncoding(
                {
                    x: { field: 'x_u16', transform: 'linear', domain: [0, 1], range: [-1, 1] },
                    y: { field: 'y_u16', transform: 'linear', domain: [0, 1], range: [1, -1] },
                    color: { field: 'sort_val', range: 'viridis', domain: [0, 1] },
                    size: { field: 'x_u16', domain: [0, 1], range: [1, 3], zoomReveal: null },
                },
                false
            );
            assert.deepEqual(store.getActiveColumns().sort(), ['sort_val', 'xy_u16']);
            assert.equal(store.getActiveColumns().includes('val_f32'), false);

            // Upload initial tile 0/0/0 with xy_u16 + sort_val
            const xyBuf = new Uint32Array([0x00010002, 0x00030004, 0x00050006, 0x00070008]).buffer;
            const sortBuf = new Float32Array([0.1, 0.2, 0.3, 0.4]).buffer;
            const tile: any = {
                key: '0/0/0',
                numRows: 4,
                needsUpdate: true,
                columns: { xy_u16: xyBuf, sort_val: sortBuf },
            };
            store.updateVisibleTiles([tile]);
            const slotIdx = store.tileKeyToSlot.get('0/0/0')!;
            const slot = store.slots[slotIdx]!;
            assert.equal(slot.visible, true);
            const initialSpawnTime = slot.spawnTime;
            const initialSampleXY = slot.samplePackedXY;
            assert.ok(initialSampleXY !== null);

            // 2. Requesting an uncached column (`val_f32`) while tile 0/0/0 is visible holds drawn config
            // in `pendingLanes` so the shader never flashes blank or reads missing/garbage buffers!
            const reqAfterSwitch = store.updateEncoding(
                {
                    ...store.currentConfig,
                    color: { field: 'val_f32', range: 'plasma', domain: [0, 10] },
                },
                false
            );
            assert.equal(store.hasPendingLanesState, true);
            assert.equal(
                store.currentConfig.color.field,
                'sort_val',
                'drawn config must remain on sort_val while val_f32 lane is in flight'
            );
            assert.equal(reqAfterSwitch.includes('val_f32'), true);
            assert.equal(reqAfterSwitch.includes('sort_val'), true);

            // Mid-flight frame tick keeps slot visible with old config
            store.updateVisibleTiles([tile]);
            assert.equal(slot.visible, true);
            assert.equal(store.hasPendingLanesState, true);

            // 3. Deliver `val_f32` incrementally via `needsColumnAppend`:
            // preserves `slot.spawnTime` (0 fade blink!) and `slot.sXY`, promotes `pendingLanes`,
            // and destroys unkept `sort_val` while keeping `val_f32` (`keepColumns`)!
            tile.appendedColumns = { val_f32: new Float32Array([1, 2, 3, 4]).buffer };
            tile.needsColumnAppend = true;
            store.updateVisibleTiles([tile]);

            assert.equal(store.hasPendingLanesState, false);
            assert.equal(store.currentConfig.color.field, 'val_f32');
            assert.equal(slot.spawnTime, initialSpawnTime, 'spawnTime must NOT reset on column append');
            assert.equal(slot.samplePackedXY, initialSampleXY, 'samplePackedXY must NOT be reallocated on column append');
            assert.equal(slot.buffers.has('val_f32'), true);
            assert.equal(
                slot.buffers.has('sort_val'),
                false,
                'unkept inactive sort_val buffer must be pruned & destroyed once val_f32 promotes'
            );
            assert.deepEqual(evictedCols, [['0/0/0', 'sort_val']]);
            assert.ok(destroyedLabels.includes('TileSlot_0/0/0_sort_val'));

            // 4. Switch to `cat_group` and append it: `val_f32` MUST stay in VRAM because it is in `keepColumns`!
            store.updateEncoding(
                {
                    ...store.currentConfig,
                    color: { field: 'cat_group', range: 'viridis', domain: [0, 3] },
                },
                false
            );
            assert.equal(store.hasPendingLanesState, true);
            tile.appendedColumns = { cat_group: new Float32Array([0, 1, 2, 0]).buffer };
            tile.needsColumnAppend = true;
            store.updateVisibleTiles([tile]);

            assert.equal(store.hasPendingLanesState, false);
            assert.equal(store.currentConfig.color.field, 'cat_group');
            assert.equal(slot.buffers.has('cat_group'), true);
            assert.equal(
                slot.buffers.has('val_f32'),
                true,
                'keepColumns column val_f32 must remain cached in slot.buffers across view switch'
            );

            // Switching back to kept `val_f32` promotes IMMEDIATELY with `0` pendingLanes hold!
            store.updateEncoding(
                {
                    ...store.currentConfig,
                    color: { field: 'val_f32', range: 'plasma', domain: [0, 10] },
                },
                false
            );
            assert.equal(store.hasPendingLanesState, false);
            assert.equal(store.currentConfig.color.field, 'val_f32');

            // 5. Abandoned stale columns present on `tile.columns` / `tile.appendedColumns` (neither active nor kept)
            // are never uploaded/leaked into GPU VRAM in v0.2 lanes mode, and notify `onColumnEvictedFromSlot`!
            evictedCols.length = 0;
            const tile2: any = {
                key: '1/0/0',
                numRows: 4,
                needsUpdate: true,
                columns: {
                    xy_u16: new Uint32Array([1, 2, 3, 4]).buffer,
                    val_f32: new Float32Array([1, 2, 3, 4]).buffer,
                    sort_val: new Float32Array([9, 9, 9, 9]).buffer, // stale unkept column!
                },
            };
            store.updateVisibleTiles([tile, tile2]);
            const slot2 = store.slots[store.tileKeyToSlot.get('1/0/0')!]!;
            assert.equal(slot2.buffers.has('val_f32'), true);
            assert.equal(
                slot2.buffers.has('sort_val'),
                false,
                'stale unkept column on late-arriving tile must NOT allocate a GPUBuffer'
            );
            assert.deepEqual(evictedCols, [['1/0/0', 'sort_val']]);

            // 6. During a 2-second non-spatial axis transition (`isTransitioning === true`), a slot missing
            // `previousConfig.x.field` MUST report `visible = false` until the transition source column arrives!
            store.updateVisibleTiles([tile]); // only tile 0/0/0 visible first
            store.updateEncoding(
                {
                    ...store.currentConfig,
                    x: { field: 'sort_val', transform: 'linear', domain: [0, 1], range: [-1, 1] },
                },
                false
            );
            tile.appendedColumns = { sort_val: new Float32Array([0.1, 0.2, 0.3, 0.4]).buffer };
            tile.needsColumnAppend = true;
            store.updateVisibleTiles([tile]);
            assert.equal(store.currentConfig.x.field, 'sort_val');

            // Start animated transition `sort_val -> val_f64` while only tile 0/0/0 is visible
            store.updateEncoding(
                {
                    ...store.currentConfig,
                    x: { field: 'val_f64', transform: 'linear', domain: [0, 10], range: [-1, 1] },
                },
                true
            );
            tile.appendedColumns = { val_f64: new Float32Array([5, 6, 7, 8]).buffer };
            tile.needsColumnAppend = true;
            store.updateVisibleTiles([tile]);
            assert.equal(store.isTransitioning, true);
            assert.equal(store.previousConfig.x.field, 'sort_val');

            // Now pan so tile2 (`1/0/0`, which has `val_f64` appended, WITHOUT `sort_val`) enters visibleTiles:
            tile2.appendedColumns = { val_f64: new Float32Array([5, 6, 7, 8]).buffer };
            tile2.needsColumnAppend = true;
            store.updateVisibleTiles([tile, tile2]);
            assert.equal(slot.visible, true, 'tile 0/0/0 has both sort_val and val_f64 -> visible');
            assert.equal(
                slot2.visible,
                false,
                'tile 1/0/0 lacks transition source axis sort_val -> must stay hidden until appended'
            );
            tile2.appendedColumns = { sort_val: new Float32Array([0.1, 0.2, 0.3, 0.4]).buffer };
            tile2.needsColumnAppend = true;
            store.updateVisibleTiles([tile, tile2]);
            assert.equal(slot2.visible, true, 'tile 1/0/0 becomes visible once sort_val arrives');

            store.dispose();
        } finally {
            if (prevUsage === undefined) delete (globalThis as any).GPUBufferUsage;
            else (globalThis as any).GPUBufferUsage = prevUsage;
        }
    });

    it('shrinks requestedColumns across all 4 promotion/completion sites and preserves resident view on 0-tile column failure', async () => {
        const prevUsage = (globalThis as any).GPUBufferUsage;
        (globalThis as any).GPUBufferUsage = { STORAGE: 0x80, COPY_DST: 0x08, COPY_SRC: 0x04 };
        try {
            const { TileGpuStore } = await import('../../src/core/TileGpuStore.ts');
            const { planGpuFilterExecution } = await import('../../src/core/FilterGpuResources.ts');
            const mockDevice: any = {
                createBuffer: ({ size, label }: any) => ({
                    size,
                    label,
                    destroyed: false,
                    destroy() {
                        this.destroyed = true;
                    },
                }),
                queue: { writeBuffer: () => {} },
            };

            const store = new TileGpuStore(mockDevice, { minX: -1, maxX: 1, minY: -1, maxY: 1 }, 64);
            store.setArchiveMode(true, ['c1', 'c2', 'c3', 'ax1', 'ax2', 'ax3', 'f1', 'f2']);
            const reqHistory: string[][] = [];
            const failedCalls: string[][] = [];
            store.onRequestedColumnsChanged = (cols) => reqHistory.push([...cols].sort());
            store.onPendingLanesFailed = (cols) => failedCalls.push([...cols].sort());

            const mkBuf = () => new Float32Array([1, 2, 3, 4]).buffer;
            const tile: any = {
                key: '0/0/0',
                numRows: 4,
                needsUpdate: true,
                columns: { xy_u16: new Uint32Array([1, 2, 3, 4]).buffer, c1: mkBuf() },
            };
            store.updateEncoding(
                {
                    ...store.currentConfig,
                    color: { field: 'c1', range: 'viridis', domain: [0, 1] },
                    size: { field: 'x_u16', domain: [0, 1], range: [1, 2], zoomReveal: null },
                },
                false
            );
            store.updateVisibleTiles([tile]);
            reqHistory.length = 0;

            // Site 1: Colour change `c1 -> c2` promotes in `updateVisibleTiles` and shrinks `c1` from requestedColumns!
            store.updateEncoding(
                { ...store.currentConfig, color: { field: 'c2', range: 'plasma', domain: [0, 1] } },
                false
            );
            assert.equal(store.getRequestedColumns().includes('c1'), true);
            assert.equal(store.getRequestedColumns().includes('c2'), true);
            tile.appendedColumns = { c2: mkBuf() };
            tile.needsColumnAppend = true;
            store.updateVisibleTiles([tile]);
            assert.deepEqual(reqHistory[reqHistory.length - 1], ['c2', 'xy_u16']);

            // Site 2: Filter switched ON (`f1`) then OFF (`''`) shrinks `f1` immediately!
            reqHistory.length = 0;
            store.setFilterExtraColumns('f1', '');
            tile.appendedColumns = { f1: mkBuf() };
            tile.needsColumnAppend = true;
            store.updateVisibleTiles([tile]);
            assert.deepEqual(reqHistory[reqHistory.length - 1], ['c2', 'f1', 'xy_u16']);
            reqHistory.length = 0;
            store.setFilterExtraColumns('', '');
            assert.deepEqual(reqHistory[reqHistory.length - 1], ['c2', 'xy_u16']);

            // Item 5: While non-spatial chart axes `(ax1, ax2)` are loading in `pendingTargetConfig`,
            // planning a filter with 2 extra columns `(f1, f2)` MUST fail (`supported === false`)!
            store.updateEncoding(
                {
                    ...store.currentConfig,
                    x: { field: 'ax1', transform: 'linear', domain: [0, 1], range: [-1, 1] },
                    y: { field: 'ax2', transform: 'linear', domain: [0, 1], range: [-1, 1] },
                },
                true
            );
            assert.ok(store.pendingTargetConfig);
            const pTarget = store.pendingTargetConfig!;
            const targetPlan = planGpuFilterExecution(
                { ranges: { f1: [0, 1], f2: [0, 1] } },
                {
                    isXSpatial: pTarget.x.field === 'x_u16' || pTarget.x.field === 'y_u16',
                    isYSpatial: pTarget.y.field === 'y_u16' || pTarget.y.field === 'x_u16',
                    xField: pTarget.x.field,
                    yField: pTarget.y.field,
                    colorField: pTarget.color.field,
                    sizeField: pTarget.size.field,
                    schemaFields: ['c1', 'c2', 'c3', 'ax1', 'ax2', 'ax3', 'f1', 'f2'],
                    categories: {},
                }
            );
            assert.equal(targetPlan.supported, false);

            // Sites 3 & 4: Mid-flight `queuedAxes` promotion AND 2-second transition completion shrink old axes!
            tile.appendedColumns = { ax1: mkBuf(), ax2: mkBuf() };
            tile.needsColumnAppend = true;
            store.updateVisibleTiles([tile]);
            assert.equal(store.isTransitioning, true);
            await new Promise((r) => setTimeout(r, 25));
            const tStart = (store as any).transitionStartMs as number;
            // Queue a 3rd view `(ax3, y_u16)` mid-flight: `ax3` loads in `pendingLanes`, then enters `queuedAxes`!
            store.updateEncoding(
                {
                    ...store.currentConfig,
                    x: { field: 'ax3', transform: 'linear', domain: [0, 1], range: [-1, 1] },
                    y: { field: 'y_u16', transform: 'linear', domain: [0, 1], range: [1, -1] },
                },
                true
            );
            tile.appendedColumns = { ax3: mkBuf() };
            tile.needsColumnAppend = true;
            store.updateVisibleTiles([tile]);
            assert.ok(store.queuedAxes !== null);
            reqHistory.length = 0;
            // Advance past the <= 250 ms settle -> Site 3 (`queuedAxes` promoted) fires `onRequestedColumnsChanged`!
            store.advanceTransitions(tStart + 500);
            assert.equal(store.queuedAxes, null);
            assert.equal(store.isTransitioning, true);
            assert.ok(reqHistory.length >= 1);
            reqHistory.length = 0;
            // Advance past the 2000 ms transition -> Site 4 (transition completed) prunes old axes!
            store.advanceTransitions(tStart + 3000);
            assert.equal(store.isTransitioning, false);
            assert.deepEqual(reqHistory[reqHistory.length - 1], ['ax3', 'c2', 'xy_u16']);

            // 0-tile column failure: `c3` never arrives and `canForcePromotePending = true`
            // -> keeps `c2` drawn, shrinks `c3` out of `requestedColumns`, and fires `onPendingLanesFailed(['c3'])`!
            reqHistory.length = 0;
            failedCalls.length = 0;
            store.updateEncoding(
                { ...store.currentConfig, color: { field: 'c3', range: 'viridis', domain: [0, 1] } },
                false
            );
            assert.equal(store.hasPendingLanesState, true);
            store.updateVisibleTiles([tile], true);
            assert.equal(store.hasPendingLanesState, false);
            assert.equal(store.currentConfig.color.field, 'c2');
            assert.deepEqual(failedCalls, [['ax3', 'c3']]);
            assert.deepEqual(reqHistory[reqHistory.length - 1], ['ax3', 'c2', 'xy_u16']);

            // Initial-load 0-tile column failure (when `pendingLanes === null` because `updateEncoding` ran before
            // the first slot existed, and initial tiles uploaded only `xy_u16` after 4 failed column attempts):
            const coldStore = new TileGpuStore(mockDevice, { minX: -1, maxX: 1, minY: -1, maxY: 1 }, 64);
            coldStore.setArchiveMode(true, ['c1', 'c2']);
            const coldFailed: string[][] = [];
            coldStore.onPendingLanesFailed = (cols) => coldFailed.push([...cols].sort());
            coldStore.updateEncoding(
                { ...coldStore.currentConfig, color: { field: 'c1', range: 'viridis', domain: [0, 1] } },
                false
            );
            assert.equal(coldStore.hasPendingLanesState, false);
            const xyOnlyTile: any = {
                key: '0/0/0',
                numRows: 4,
                needsUpdate: true,
                columns: { xy_u16: new Uint32Array([1, 2, 3, 4]).buffer },
            };
            coldStore.updateVisibleTiles([xyOnlyTile], false); // retries still pending -> no error yet
            assert.equal(coldFailed.length, 0);
            coldStore.updateVisibleTiles([xyOnlyTile], true); // retries exhausted -> fires error once!
            assert.deepEqual(coldFailed, [['c1', 'xy_u16']]);
            coldStore.updateVisibleTiles([xyOnlyTile], true); // idempotent at rest!
            assert.equal(coldFailed.length, 1);
            coldStore.dispose();

            store.dispose();
        } finally {
            if (prevUsage === undefined) delete (globalThis as any).GPUBufferUsage;
            else (globalThis as any).GPUBufferUsage = prevUsage;
        }
    });

    it('supports any-number-as-light: size:null idempotency, negative-min rejection, billion-row u32-safe unit derivation & sampleGain defaults', async () => {
        const { ViewState } = await import('../../src/lib/ViewState.ts');
        const { TileGpuStore, derivePlainFluxUnit } = await import('../../src/core/TileGpuStore.ts');

        // 1. ViewState `size: null` idempotency across `applyEncoding` <-> `toEncoding` round-trips
        const vs = new ViewState(0);
        const mockSession: any = {
            embeddedView: { xField: null, yField: null, colorField: 'clusters_14', sizeField: '' },
            setRequestedColumns() {},
            summary: {
                totalRows: 2_835_490,
                rawMetadata: { priority: { kind: 'random', seed: 42 } },
                schemaFields: ['clusters_14', 'num_of_tokens', 'signed_metric'],
                categories: { clusters_14: ['A', 'B', 'C'] },
                stats: {
                    num_of_tokens: { min: 1, max: 8113, p05: 5, p95: 800 },
                    signed_metric: { min: -5.0, max: 100.0, p05: -2, p95: 80 },
                },
                rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
            },
            colOrigins: { num_of_tokens: 0, signed_metric: 0 },
            hasFlipYMetadata: false,
            effectiveFlipY: false,
            isLanesMode: true,
            isRandomPriority: true,
        };
        vs.initFromSession(mockSession);
        vs.applyEncoding(
            {
                pipeline: 'optical',
                color: { field: 'clusters_14' },
                size: null,
                opticalTone: { fluxModel: {} },
            },
            mockSession
        );
        const enc1 = vs.toEncoding();
        assert.equal(enc1.size, null, 'size: null must round-trip idempotently in toEncoding()');
        vs.applyEncoding(enc1, mockSession);
        assert.equal(vs.toEncoding().size, null);

        // 2. Billion-row `derivePlainFluxUnit` overflow/underflow verification (`10^9` rows, `[1, 8113]`):
        const uLmsys = derivePlainFluxUnit({ min: 1, max: 8113 }, 2_835_490, 1.0);
        assert.ok(uLmsys > 89 && uLmsys < 91, `expected ~90.07 unit for LMSys tokens, got ${uLmsys}`);
        const uCount1 = derivePlainFluxUnit(undefined, 2_835_490, 1.0);
        assert.equal(uCount1, 1.0);

        const uBillion = derivePlainFluxUnit({ min: 1, max: 8113 }, 1_000_000_000, 1.0);
        // At 10^9 rows (`25,000` loaded -> gain = 40,000):
        // - Even if 0.1% of 10^9 rows (`1,000,000` rows * mean weight `90`) hit a single pixel,
        //   fixed-point sum `flux / uBillion * 65536` MUST stay strictly `< 3,758,096,384` (no u32 overflow)!
        const peakPixelU32 = ((1_000_000 * 90) / uBillion) * 65_536;
        assert.ok(
            peakPixelU32 < 3_758_096_384,
            `Billion-row peak pixel u32=${peakPixelU32} must stay < LINEAR_FLUX_MAX_ACCUM`
        );
        // - CRITICAL: Stage-1 `splat_linear_flux_point` quantizes un-gained points to `u32` BEFORE
        //   `area_impl` multiplies by `gain` (`40,000`), so a single 1-token dot's pre-gain 2x2 bilinear
        //   tap (`0.25 * 65536 / uBillion`) MUST already register `>= 5u` (`> 0u` even on 0.19 linear sRGB channels)!
        const preGainBilinearTapU32 = Math.round(((1.0 / uBillion) * 65_536) * 0.25);
        assert.ok(
            preGainBilinearTapU32 >= 5,
            `Billion-row pre-gain 1-token bilinear tap u32=${preGainBilinearTapU32} must not underflow before gain`
        );
        const singleOneTokenU32 = ((1.0 * 40_000) / uBillion) * 65_536;
        assert.ok(
            singleOneTokenU32 >= 512,
            `Billion-row post-gain 1-token dot u32=${singleOneTokenU32} must not underflow`
        );

        // Zero-anchored power-law / outlier columns (`min === 0`, e.g. citations `0..500,000` or bytes `0..10,000,000`)
        // must preserve non-zero Stage-1 `u32` counts on small positive rows (`w = 1..10`) up to 10^9 rows without overflowing `sMax`!
        for (const totalRows of [1_000_000, 1_000_000_000]) {
            for (const sMax of [500_000, 10_000_000]) {
                const uSkew = derivePlainFluxUnit({ min: 0, max: sMax }, totalRows, 1.0);
                const tap1 = Math.round(((1.0 / uSkew) * 65_536) * 0.25);
                const tap10Dark = Math.round(((10.0 / uSkew) * 65_536) * 0.0762 * 0.25);
                const maxOutlierU32 = (sMax / uSkew) * 65_536;
                assert.ok(tap1 >= 4, `rows=${totalRows} min=0 max=${sMax}: w=1 bilinear tap=${tap1} must not underflow`);
                assert.ok(tap10Dark >= 2, `rows=${totalRows} min=0 max=${sMax}: w=10 dark channel tap=${tap10Dark} must not underflow`);
                assert.ok(maxOutlierU32 < 3_758_096_384 * 0.25, `rows=${totalRows} min=0 max=${sMax}: max outlier u32=${maxOutlierU32} must not overflow`);
            }
        }

        // 3. `TileGpuStore.isLinearFluxMode0` & `evaluateLinearFluxZoomParams`:
        const mockDevice: any = {
            createBuffer: ({ size }: any) => ({ size, destroy() {} }),
            queue: { writeBuffer: () => {} },
        };
        const store = new TileGpuStore(mockDevice, { minX: -1, maxX: 1, minY: -1, maxY: 1 }, 16);
        store.categoricalDictionaries.clusters_14 = ['A', 'B', 'C'];
        vs.syncToTileStore(store, mockSession, false);
        assert.equal(store.isLinearFluxMode0, true, 'count-1 (size: null) must enable linear-light Mode 0');
        const zpRandom = store.evaluateLinearFluxZoomParams(1.0)!;
        assert.ok(zpRandom);
        assert.equal(zpRandom.pow10, 0);
        assert.equal(zpRandom.sampleGain, 'local', 'random-priority archive defaults sampleGain to "local"');
        assert.equal(zpRandom.linearPalette, true, 'linearPalette defaults to true');

        // Column-sorted archive (`isRandomPriority = false`) defaults `sampleGain` to `false`:
        store.isRandomPriority = false;
        assert.equal(store.evaluateLinearFluxZoomParams(1.0)!.sampleGain, false);
        store.isRandomPriority = true;

        // Positive numeric column (`num_of_tokens`) enables linear-light Mode 0 with auto-derived `cap`:
        vs.applyEncoding({ size: { field: 'num_of_tokens' } }, mockSession);
        vs.syncToTileStore(store, mockSession, false);
        assert.equal(store.isLinearFluxMode0, true);
        assert.ok(Math.abs(store.evaluateLinearFluxZoomParams(1.0)!.cap - uLmsys) < 1e-6);

        // Negative-min column (`signed_metric`, `min = -5.0 < 0`) MUST reject linear-light Mode 0!
        vs.applyEncoding({ size: { field: 'signed_metric' } }, mockSession);
        vs.syncToTileStore(store, mockSession, false);
        assert.equal(
            store.isLinearFluxMode0,
            false,
            'columns with stats.min < 0 must reject linear-light Mode 0'
        );

        // Categorical column (`clusters_14`) in `size` MUST reject linear-light Mode 0!
        vs.applyEncoding({ size: { field: 'clusters_14' } }, mockSession);
        vs.syncToTileStore(store, mockSession, false);
        assert.equal(
            store.isLinearFluxMode0,
            false,
            'categorical size columns must reject linear-light Mode 0'
        );

        // Deep-zoom `absLogKnee > 6.8` uses `fluxToU32Scale === 262_144.0`, and `spread` neutral config works:
        vs.applyEncoding(
            {
                size: { field: 'num_of_tokens' },
                opticalTone: {
                    fluxModel: {
                        pow10: -0.4,
                        brightKnee: { base: 13.0, log10ZoomSlope: 2.0, limit: 22.0 },
                        spread: { baseSigma: 0.5, deepSigmaAdd: 0.2, brightGrow: 0.08, maxSigma: 1.1 },
                    },
                    arcsinhStretch: { linearPalette: false, saturation: 2.7 },
                },
            },
            mockSession
        );
        vs.syncToTileStore(store, mockSession, false);
        const zpDeep = store.evaluateLinearFluxZoomParams(10 ** 4)!; // log10(relZoom)=4 -> cap = 13 + 8 = 21 -> |(-0.4)*21| = 8.4 > 6.8
        assert.ok(zpDeep);
        assert.equal(zpDeep.fluxToU32Scale, 262_144);
        assert.equal(zpDeep.linearPalette, false);
        assert.equal(zpDeep.baseSigma, 0.5);
        assert.equal(zpDeep.brightGrow, 0.08);
        assert.equal(zpDeep.maxSigma, 1.1);
        store.dispose();
    });

    it('Part 3: auto-enables density look & 1%..99% domain on eligible random v0.2 archives while preserving v0.1, --area none, column-ordered, presets, user overrides & Rule 5 transitions', () => {
        const makeV02Session = (opts?: {
            hasAnyAreaGrids?: boolean;
            priorityKind?: 'random' | 'column';
            embeddedColorBounds?: [number, number];
            topQuantiles?: Record<string, [number, number] | null>;
        }): DatasetSession => {
            const qMap = new Map<string, [number, number] | null>(
                Object.entries(
                    opts?.topQuantiles ?? {
                        num_of_tokens: [5, 606],
                        turn: [1, 45],
                        mostly_zero: null,
                    }
                )
            );
            const [embMin, embMax] = opts?.embeddedColorBounds ?? [1, 8113];
            return {
                hasAnyAreaGrids: opts?.hasAnyAreaGrids ?? true,
                isRandomPriority: (opts?.priorityKind ?? 'random') === 'random',
                hasTopTileQuantiles: (c: string) => qMap.has(c),
                getTopTileQuantiles: (c: string) => qMap.get(c),
                colOrigins: {},
                // Mirrors `arrowtiles build_generic` auto-populated `metadata.view` (including `sizeField` & `[min, max]`!):
                embeddedView: {
                    mode: 'Chart Mode',
                    colorField: 'num_of_tokens',
                    colorMin: embMin,
                    colorMax: embMax,
                    colorScale: 'viridis',
                    sizeField: 'num_of_tokens',
                    sizeMin: 1,
                    sizeMax: 8113,
                    preserveAspect: true,
                },
                setRequestedColumns: () => {},
                summary: {
                    format: 'arrowtiles',
                    version: '0.2',
                    tiling: 'quadtree-2d',
                    archiveMaxZoom: 6,
                    totalRows: 2_835_490,
                    isLegacyV00: false,
                    schemaFields: ['num_of_tokens', 'turn', 'mostly_zero', 'clusters_14'],
                    rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
                    stats: {
                        num_of_tokens: { type: 'numeric', min: 1, max: 8113, null_count: 0 },
                        turn: { type: 'numeric', min: 1, max: 215, null_count: 0 },
                        mostly_zero: { type: 'numeric', min: 0, max: 500, null_count: 0 },
                        clusters_14: { type: 'categorical', categories: ['0', '1', '2'] },
                    },
                    categories: { clusters_14: ['0', '1', '2'] },
                    rawMetadata: {
                        priority: { kind: opts?.priorityKind ?? 'random', seed: 42 },
                    },
                },
            } as unknown as DatasetSession;
        };

        // 1. Eligible random v0.2 archive with area counts + zero options:
        //    Ignores `embeddedView.sizeField` & `[stats.min, stats.max]` `embeddedView.colorMin/Max`,
        //    starting in `pipeline: 'optical'`, `size: null`, `opticalTone: { fluxModel: {} }`, `[5, 606]`!
        const sessEligible = makeV02Session();
        const vs = new ViewState();
        vs.initFromSession(sessEligible);
        let snap = vs.snapshot();
        assert.equal(vs.isAutoDefaultDensityLook, true);
        assert.equal(snap.pipeline, 'optical');
        assert.equal(snap.sizeField, '');
        assert.deepEqual(snap.opticalTone, { fluxModel: {} });
        assert.equal(snap.colorField, 'num_of_tokens');
        assert.equal(snap.colorMin, 5);
        assert.equal(snap.colorMax, 606);
        assert.equal(snap.colorMinClamped, true);
        assert.equal(snap.colorMaxClamped, true);
        assert.deepEqual(snap.formatColorDomainBounds, ['5 or less', '606 and more']);

        // `setEncoding(getEncoding())` round-trip is 100% state-idempotent (keeps `[5, 606]` AND `!hasUserColorDomain`!),
        // including restoring an earlier `toEncoding()` snapshot AFTER switching modes or rolling back a failed column switch!
        const encRoundTrip = vs.toEncoding();
        assert.equal(encRoundTrip.size, null);
        vs.applyEncoding(encRoundTrip);
        snap = vs.snapshot();
        assert.equal(snap.colorMin, 5);
        assert.equal(snap.colorMax, 606);

        // Restoring `encRoundTrip` after switching to `mean_field` (`[1, 8113]`) OR after switching to `'turn'` (`chg === true`)
        // MUST preserve `!hasUserColorDomain` so Rule 5 continues to toggle `[5, 606] <-> [1, 8113]`!
        vs.applyEncoding({ pipeline: 'cartesian', aggregation: 'mean_field' });
        assert.deepEqual(vs.snapshot().opticalTone, { fluxModel: {} });
        assert.deepEqual([vs.snapshot().colorMin, vs.snapshot().colorMax], [1, 8113]);
        vs.applyEncoding(encRoundTrip);
        assert.deepEqual([vs.snapshot().colorMin, vs.snapshot().colorMax], [5, 606]);
        vs.applyEncoding({ color: 'turn' });
        assert.deepEqual([vs.snapshot().colorMin, vs.snapshot().colorMax], [1, 45]);
        vs.applyEncoding(encRoundTrip); // simulates `onPendingLanesFailed` rollback where `chg === true`!
        assert.deepEqual([vs.snapshot().colorMin, vs.snapshot().colorMax], [5, 606]);

        // Switching `'optical' -> 'cartesian' -> 'optical'` via `pipeline` alone preserves `opticalTone` & `[5, 606]`:
        vs.applyEncoding({ pipeline: 'cartesian' });
        assert.equal(vs.snapshot().pipeline, 'cartesian');
        assert.deepEqual(vs.snapshot().opticalTone, { fluxModel: {} });
        assert.deepEqual([vs.snapshot().colorMin, vs.snapshot().colorMax], [1, 8113]);
        vs.applyEncoding({ pipeline: 'optical' });
        assert.deepEqual(vs.snapshot().opticalTone, { fluxModel: {} });
        assert.deepEqual([vs.snapshot().colorMin, vs.snapshot().colorMax], [5, 606]);

        // Rule 5: Switching `sampleGain: 'local' -> false -> 'local'` toggles `[5, 606] <-> [1, 8113]`:
        vs.applyEncoding({ opticalTone: { fluxModel: { sampleGain: false } } });
        snap = vs.snapshot();
        assert.equal(snap.colorMin, 1);
        assert.equal(snap.colorMax, 8113);
        assert.equal(snap.colorMinClamped, false);
        assert.equal(snap.colorMaxClamped, false);
        assert.deepEqual(snap.formatColorDomainBounds, ['1', '8113']);

        vs.applyEncoding({ opticalTone: { fluxModel: { sampleGain: 'local' } } });
        snap = vs.snapshot();
        assert.equal(snap.colorMin, 5);
        assert.equal(snap.colorMax, 606);

        // Rule 5 + Fix 2 `opticalTone` preservation: switching `'optical' -> mean_field -> 'optical'`
        // keeps `opticalTone` in memory and switches domain `[5, 606] -> [1, 8113] -> [5, 606]`:
        vs.applyEncoding({ aggregation: 'mean_field' });
        snap = vs.snapshot();
        assert.equal(snap.pipeline, 'cartesian');
        assert.deepEqual(snap.opticalTone, { fluxModel: { sampleGain: 'local' } });
        assert.equal(snap.colorMin, 1);
        assert.equal(snap.colorMax, 8113);

        vs.applyEncoding({ pipeline: 'optical' });
        snap = vs.snapshot();
        assert.equal(snap.colorMin, 5);
        assert.equal(snap.colorMax, 606);

        // Rule 3: Switching to `mostly_zero` (`99.5%` zeros -> `null` quantile) falls back to `[0, 500]`:
        vs.applyEncoding({ color: 'mostly_zero' });
        snap = vs.snapshot();
        assert.equal(snap.colorMin, 0);
        assert.equal(snap.colorMax, 500);
        assert.equal(snap.colorMinClamped, false);
        assert.equal(snap.colorMaxClamped, false);
        assert.deepEqual(snap.formatColorDomainBounds, ['0', '500']);

        // Rule 4: User-specified `domain` or `patch({ colorMax })` ALWAYS wins across mode switches,
        // until switching to a different `colorField` without `domain` / `colorMin` / `colorMax`:
        vs.applyEncoding({ color: { field: 'num_of_tokens', domain: [10, 400] } });
        assert.deepEqual([vs.snapshot().colorMin, vs.snapshot().colorMax], [10, 400]);
        assert.deepEqual(vs.snapshot().formatColorDomainBounds, ['10 or less', '400 and more']);
        vs.applyEncoding({ opticalTone: { fluxModel: { sampleGain: false } } });
        assert.deepEqual([vs.snapshot().colorMin, vs.snapshot().colorMax], [10, 400]);
        vs.applyEncoding({ aggregation: 'mean_field' });
        assert.deepEqual([vs.snapshot().colorMin, vs.snapshot().colorMax], [10, 400]);

        // Switching to `'turn'` back in default optical look without domain resets `hasUserColorDomain` -> `[1, 45]`:
        vs.applyEncoding({
            pipeline: 'optical',
            color: 'turn',
            opticalTone: { fluxModel: {} },
        });
        snap = vs.snapshot();
        assert.deepEqual([snap.colorMin, snap.colorMax], [1, 45]);
        assert.equal(snap.colorMinClamped, false);
        assert.equal(snap.colorMaxClamped, true);
        assert.deepEqual(snap.formatColorDomainBounds, ['1', '45 and more']);

        // `patch({ colorMax: 100 })` also locks user domain, and `{ domain: undefined }` explicitly clears it on the same column:
        vs.patch({ colorMax: 100 });
        vs.patch({ pipeline: 'cartesian', aggregation: 'mean_field' });
        assert.deepEqual([vs.snapshot().colorMin, vs.snapshot().colorMax], [1, 100]);
        vs.applyEncoding({
            pipeline: 'optical',
            opticalTone: { fluxModel: {} },
            color: { field: 'turn', domain: undefined },
        });
        assert.deepEqual([vs.snapshot().colorMin, vs.snapshot().colorMax], [1, 45]);

        // 2. Non-eligible cases remain 100% classic behavior (`cartesian`, `embeddedView.sizeField` preserved, `[1, 8113]`):
        const assertClassicUnchanged = (
            s: DatasetSession,
            preset?: any,
            enc?: any,
            expectedPipeline: 'cartesian' | 'optical' = 'cartesian',
            expectedSizeField = 'num_of_tokens'
        ) => {
            const v = new ViewState();
            v.initFromSession(s, preset, enc);
            assert.equal(v.isAutoDefaultDensityLook, false);
            assert.equal(v.snapshot().pipeline, expectedPipeline);
            assert.equal(v.snapshot().sizeField, expectedSizeField);
            assert.deepEqual([v.snapshot().colorMin, v.snapshot().colorMax], [1, 8113]);
        };

        // (a) v0.1 / v0.2 `--area none` (`hasAnyAreaGrids: false`):
        assertClassicUnchanged(makeV02Session({ hasAnyAreaGrids: false }));
        // (b) Column-ordered archive (`priority.kind === 'column'`):
        assertClassicUnchanged(makeV02Session({ priorityKind: 'column' }));
        // (c) Preset setting `renderPipeline` or `defaultEncoding.size`:
        assertClassicUnchanged(
            makeV02Session(),
            { renderPipeline: 'optical' },
            undefined,
            'optical'
        );
        // (d) User `encodingOverride` setting `pipeline`, `aggregation`, or `size`:
        assertClassicUnchanged(makeV02Session(), undefined, { pipeline: 'cartesian' });
        assertClassicUnchanged(makeV02Session(), undefined, { aggregation: 'points' });
        assertClassicUnchanged(
            makeV02Session(),
            undefined,
            { size: { field: 'turn' } },
            'cartesian',
            'turn'
        );

        // (e) User `encodingOverride` setting ONLY non-mode fields (`exposure`, `backgroundColor`)
        //     KEEPS the new default density look + `[5, 606]`:
        const vsNonModeOverride = new ViewState();
        vsNonModeOverride.initFromSession(makeV02Session(), undefined, {
            exposure: 1.35,
            backgroundColor: '#ffffff',
        });
        assert.equal(vsNonModeOverride.isAutoDefaultDensityLook, true);
        assert.equal(vsNonModeOverride.snapshot().pipeline, 'optical');
        assert.equal(vsNonModeOverride.snapshot().sizeField, '');
        assert.equal(vsNonModeOverride.snapshot().exposure, 1.35);
        assert.equal(vsNonModeOverride.snapshot().lightBackground, true);
        assert.deepEqual(
            [vsNonModeOverride.snapshot().colorMin, vsNonModeOverride.snapshot().colorMax],
            [5, 606]
        );

        // (f) Explicit initial `domain: [1, 8113]` (even when combined with `pointSize` & `exposure`)
        //     ALWAYS wins as a user domain override instead of being mistaken for a `toEncoding()` round-trip:
        const vsExplicitFullDomain = new ViewState();
        vsExplicitFullDomain.initFromSession(makeV02Session(), undefined, {
            color: { field: 'num_of_tokens', domain: [1, 8113] },
            pointSize: 1.5,
            exposure: 1.2,
        });
        assert.equal(vsExplicitFullDomain.isAutoDefaultDensityLook, true);
        assert.deepEqual(
            [vsExplicitFullDomain.snapshot().colorMin, vsExplicitFullDomain.snapshot().colorMax],
            [1, 8113]
        );
    });

    it('Part 3 audit fixes (2026-12-30_07): Section 3 settings either work in default look or keep old look (`size: null` keeps new look), `opticalTone` survives `optical <-> cartesian`, and `(x, y)`-only tables clear `x_u16` colour fallback', () => {
        const makeV02Session = (extra?: { xyOnly?: boolean }) =>
            ({
                colOrigins: {},
                hasAnyAreaGrids: true,
                isRandomPriority: true,
                hasTopTileQuantiles: (f: string) => f === 'num_of_tokens',
                getTopTileQuantiles: (f: string) =>
                    f === 'num_of_tokens' ? ([5, 606] as [number, number]) : null,
                embeddedView: extra?.xyOnly
                    ? {
                          mode: 'Chart Mode',
                          colorField: 'x_u16',
                          colorMin: 0,
                          colorMax: 100,
                          sizeField: 'x_u16',
                          sizeMin: 0,
                          sizeMax: 100,
                          colorScale: 'viridis',
                          preserveAspect: true,
                      }
                    : {
                          mode: 'Chart Mode',
                          colorField: 'num_of_tokens',
                          colorMin: 1,
                          colorMax: 8113,
                          sizeField: 'num_of_tokens',
                          sizeMin: 1,
                          sizeMax: 8113,
                          colorScale: 'viridis',
                          preserveAspect: true,
                      },
                setRequestedColumns: () => {},
                summary: {
                    format: 'arrowtiles',
                    version: '0.2',
                    tiling: 'quadtree-2d',
                    archiveMaxZoom: 4,
                    totalRows: 10_000,
                    isLegacyV00: false,
                    droppedColumns: [],
                    schemaFields: extra?.xyOnly ? [] : ['num_of_tokens', 'turn', 'clusters_14'],
                    rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
                    stats: extra?.xyOnly
                        ? {}
                        : {
                              num_of_tokens: { type: 'numeric', min: 1, max: 8113 },
                              turn: { type: 'numeric', min: 1, max: 211 },
                              clusters_14: { type: 'categorical', categories: ['0', '1', '2'] },
                          },
                    categories: extra?.xyOnly ? {} : { clusters_14: ['0', '1', '2'] },
                    rawMetadata: { priority: { kind: 'random', seed: 42 } },
                },
            }) as unknown as DatasetSession;

        // 1. Settings that work in the new default look keep `isAutoDefaultDensityLook = true` & `pipeline = 'optical'`,
        //    including `size: null`!
        const defaultLookSettings: Record<string, any>[] = [
            { size: null },
            { x: 'turn', y: 'num_of_tokens' },
            { color: { field: 'num_of_tokens', scale: 'plasma', invert: true } },
            { color: null },
            { pointShape: 'soft' },
            { pointSize: 2.2 },
            { backgroundColor: '#121621' },
            { lightBackground: true },
            { flipY: true },
            { exposure: 1.4 },
            { pointOpacity: 'auto' },
        ];
        for (const enc of defaultLookSettings) {
            const vs = new ViewState();
            vs.initFromSession(makeV02Session(), undefined, enc);
            assert.equal(
                vs.isAutoDefaultDensityLook,
                true,
                `Expected default look for ${JSON.stringify(enc)}`
            );
            assert.equal(vs.snapshot().pipeline, 'optical');
            assert.deepEqual(vs.snapshot().opticalTone, { fluxModel: {} });
        }

        // 1b. `opticalTone` passed at `create()` (`initFromSession`) keeps the new default look with that tone,
        //     whereas `opticalTone: null` explicitly opts out to classic `'cartesian'`:
        const customCreateTone = {
            fluxModel: { sampleGain: 'local' as const },
            arcsinhStretch: { saturation: 1.25 },
        };
        const vsToneAtCreate = new ViewState();
        vsToneAtCreate.initFromSession(makeV02Session(), undefined, {
            opticalTone: customCreateTone,
        });
        assert.equal(vsToneAtCreate.isAutoDefaultDensityLook, true);
        assert.equal(vsToneAtCreate.snapshot().pipeline, 'optical');
        assert.equal(vsToneAtCreate.snapshot().sizeField, '');
        assert.deepEqual(vsToneAtCreate.snapshot().opticalTone, customCreateTone);
        assert.deepEqual(
            [vsToneAtCreate.snapshot().colorMin, vsToneAtCreate.snapshot().colorMax],
            [5, 606]
        );

        const vsNullToneAtCreate = new ViewState();
        vsNullToneAtCreate.initFromSession(makeV02Session(), undefined, {
            opticalTone: null,
        });
        assert.equal(vsNullToneAtCreate.isAutoDefaultDensityLook, false);
        assert.equal(vsNullToneAtCreate.snapshot().pipeline, 'cartesian');
        assert.equal(vsNullToneAtCreate.snapshot().opticalTone, null);

        // 2. Classic multiscale / Cartesian settings keep the old Cartesian look (and choose the
        //    matching `'points'` vs `'mean_field'` aggregation when `aggregation` is omitted):
        const classicPointsSettings: Record<string, any>[] = [
            { pointShape: 'disc' },
            { maxDiscPixels: 4_000_000 },
            { pointOpacity: 0.1 },
            { size: { field: 'turn', range: [1, 4] } },
            { zoomBalance: 0.5 },
            { aggregation: 'points' },
        ];
        for (const enc of classicPointsSettings) {
            const vs = new ViewState();
            vs.initFromSession(makeV02Session(), undefined, enc);
            assert.equal(
                vs.isAutoDefaultDensityLook,
                false,
                `Expected classic look for ${JSON.stringify(enc)}`
            );
            assert.equal(vs.snapshot().pipeline, 'cartesian');
            assert.equal(vs.snapshot().aggregation, 'points');
            assert.deepEqual([vs.snapshot().colorMin, vs.snapshot().colorMax], [1, 8113]);
        }

        const vsKernel = new ViewState();
        vsKernel.initFromSession(makeV02Session(), undefined, { smoothingKernel: 2 });
        assert.equal(vsKernel.isAutoDefaultDensityLook, false);
        assert.equal(vsKernel.snapshot().pipeline, 'cartesian');
        assert.equal(vsKernel.snapshot().aggregation, 'mean_field');
        assert.equal(vsKernel.snapshot().smoothingKernel, 2);

        // Applying `{ pointShape: 'disc' }`, `{ pointOpacity: 0.15 }`, or `{ smoothingKernel: 2 }` AFTER
        // starting in the default look also transitions cleanly to `'cartesian'` while preserving `opticalTone`:
        const vsDynamic = new ViewState();
        vsDynamic.initFromSession(makeV02Session());
        assert.equal(vsDynamic.snapshot().pipeline, 'optical');
        vsDynamic.applyEncoding({ pointShape: 'disc' });
        assert.equal(vsDynamic.snapshot().pipeline, 'cartesian');
        assert.equal(vsDynamic.snapshot().aggregation, 'points');
        assert.equal(vsDynamic.snapshot().pointShape, 'disc');

        // 3. Fix 2 (`optical -> cartesian -> optical` preserves `opticalTone` on BOTH v0.2 and v0.1!):
        vsDynamic.applyEncoding({ pipeline: 'optical' });
        assert.equal(vsDynamic.snapshot().pipeline, 'optical');
        assert.deepEqual(vsDynamic.snapshot().opticalTone, { fluxModel: {} });
        assert.deepEqual([vsDynamic.snapshot().colorMin, vsDynamic.snapshot().colorMax], [5, 606]);

        const v01Tone = {
            overviewContrast: {
                logZoomFade: [1.0, 4.0] as [number, number],
                sizeRamp: [0.1, 0.9] as [number, number],
                sizeGain: [0.8, 1.4] as [number, number],
                opacityRamp: [0.0, 1.0] as [number, number],
                opacityGain: [0.5, 1.2] as [number, number],
            },
        };
        const vsV01 = new ViewState();
        vsV01.initFromSession(makeMockSession(), {
            name: 'v01-tone',
            renderPipeline: 'optical',
            defaultEncoding: {
                color: { field: 'bp_rp', domain: [-0.5, 4.5] },
                opticalTone: v01Tone,
            },
        });
        assert.deepEqual(vsV01.snapshot().opticalTone, v01Tone);
        vsV01.applyEncoding({ pipeline: 'cartesian' });
        assert.equal(vsV01.snapshot().pipeline, 'cartesian');
        assert.deepEqual(vsV01.snapshot().opticalTone, v01Tone);
        vsV01.applyEncoding({ pipeline: 'optical' });
        assert.equal(vsV01.snapshot().pipeline, 'optical');
        assert.deepEqual(vsV01.snapshot().opticalTone, v01Tone);

        // Explicit `opticalTone: null` still clears `opticalTone`:
        vsV01.applyEncoding({ opticalTone: null });
        assert.equal(vsV01.snapshot().opticalTone, null);

        // 4. Fix 3 (`(x, y)`-only table with `arrowtiles build_generic` `x_u16` `[0, 100]` fallback):
        const vsXyOnly = new ViewState();
        vsXyOnly.initFromSession(makeV02Session({ xyOnly: true }));
        assert.equal(vsXyOnly.isAutoDefaultDensityLook, true);
        assert.equal(vsXyOnly.snapshot().pipeline, 'optical');
        assert.equal(vsXyOnly.snapshot().colorField, '');
        assert.equal(vsXyOnly.snapshot().sizeField, '');

        // In Cartesian mode with `colorField === ''`, `syncToTileStore` uses `computeMode = 1` (not `2`!)
        let syncedMode = -1;
        vsXyOnly.applyEncoding({ pipeline: 'cartesian', aggregation: 'mean_field' });
        vsXyOnly.syncToTileStore(
            {
                categoricalDictionaries: {},
                colOrigins: {},
                updateEncoding: (_cfg: any, _anim: boolean, patch: any) => {
                    syncedMode = patch.computeMode;
                    return ['xy_u16'];
                },
            } as any,
            makeV02Session({ xyOnly: true }),
            false
        );
        assert.equal(syncedMode, 1);
    });

    it('formats Arrow date32, date64, timestamp, ~0.00001, and <1e-12 legend bounds cleanly with clamping labels', () => {
        // Direct formatter edge cases: dates, multi-day/intra-day/sub-second timestamps, ~0.00001, <1e-12, narrow spans, 0/-0
        assert.equal(formatColorBoundValue(0), '0');
        assert.equal(formatColorBoundValue(-0), '0');
        assert.equal(formatColorBoundValue(0.00001), '0.00001');
        assert.equal(formatColorBoundValue(-0.0000125), '-0.0000125');
        assert.equal(formatColorBoundValue(0.0000005), '0.0000005');
        assert.equal(
            formatColorBoundValue(0.00001001, { domainSpan: 0.00000008 }),
            '0.00001001'
        );
        assert.equal(
            formatColorBoundValue(0.00001009, { domainSpan: 0.00000008 }),
            '0.00001009'
        );
        assert.equal(formatColorBoundValue(1.25e-12), '1.25e-12');
        assert.equal(formatColorBoundValue(1e-13), '1e-13');

        // 1577851200000 = 2020-01-01T04:00:00.000Z (e.g. Date32 1% quantile interpolated 1/6 day past 2020-01-01)
        assert.equal(
            formatColorBoundValue(1577851200000, {
                fieldType: 'date32',
                domainSpan: 365 * 86_400_000,
            }),
            '2020-01-01'
        );
        assert.equal(
            formatColorBoundValue(1577851200000, {
                fieldType: 'timestamp',
                domainSpan: 365 * 86_400_000,
            }),
            '2020-01-01'
        );
        assert.equal(
            formatColorBoundValue(1577851200000, {
                fieldType: 'timestamp',
                domainSpan: 36 * 3_600_000,
            }),
            '2020-01-01 04:00'
        );
        assert.equal(
            formatColorBoundValue(1577851205000, {
                fieldType: 'timestamp',
                domainSpan: 45_000,
            }),
            '2020-01-01 04:00:05'
        );
        assert.equal(
            formatColorBoundValue(1577851205125, {
                fieldType: 'timestamp',
                domainSpan: 500,
            }),
            '2020-01-01 04:00:05.125'
        );
        // Large integer column without temporal fieldType stays numeric:
        assert.equal(formatColorBoundValue(1577851200000), '1577851200000');

        // Full ViewState integration across date32, timestamp, ~0.00001, and <1e-12 columns:
        const quantiles: Record<string, [number, number] | null> = {
            order_date: [1577851200000, 1702598400000], // 2020-01-01 (+4h interp) .. 2023-12-15
            event_ts: [1577851200000, 1577982600000], // 2020-01-01 04:00 .. 2020-01-02 16:30 (36.5h span)
            multi_year_ts: [1577851200000, 1694736000000], // 2020-01-01 .. 2023-09-15 (>2d span)
            trace_conc: [0.0000025, 0.0000275],
            femto_signal: [1.2e-13, 8.5e-12],
        };
        const temporalSession = {
            colOrigins: {
                order_date: 1559347200000,
                event_ts: 1577836800000,
                multi_year_ts: 1559347200000,
            },
            embeddedView: {},
            isRandomPriority: true,
            hasAnyAreaGrids: true,
            hasTopTileQuantiles: (c: string) => c in quantiles,
            getTopTileQuantiles: (c: string) => quantiles[c] ?? null,
            setRequestedColumns: () => {},
            summary: {
                format: 'arrowtiles',
                version: '0.2',
                tiling: 'quadtree-2d',
                archiveMaxZoom: 3,
                totalRows: 5000,
                isLegacyV00: false,
                schemaFields: [
                    'order_date',
                    'event_ts',
                    'multi_year_ts',
                    'trace_conc',
                    'femto_signal',
                ],
                fieldTypes: {
                    order_date: 'date32',
                    event_ts: 'timestamp',
                    multi_year_ts: 'timestamp',
                    trace_conc: 'float32',
                    femto_signal: 'float64',
                },
                rootBounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
                stats: {
                    order_date: {
                        type: 'numeric',
                        min: 1559347200000, // 2019-06-01
                        max: 1726358400000, // 2024-09-15
                        null_count: 0,
                    },
                    event_ts: {
                        type: 'numeric',
                        min: 1577836800000, // 2020-01-01 00:00
                        max: 1577995200000, // 2020-01-02 20:00
                        null_count: 0,
                    },
                    multi_year_ts: {
                        type: 'numeric',
                        min: 1559347200000,
                        max: 1726358400000,
                        null_count: 0,
                    },
                    trace_conc: {
                        type: 'numeric',
                        min: 0.0000004,
                        max: 0.00015,
                        null_count: 0,
                    },
                    femto_signal: {
                        type: 'numeric',
                        min: 1e-14,
                        max: 5e-11,
                        null_count: 0,
                    },
                },
                categories: {},
                rawMetadata: { priority: { kind: 'random', seed: 42 } },
            },
        } as unknown as DatasetSession;

        const vs = new ViewState();
        vs.initFromSession(temporalSession);
        assert.deepEqual(vs.snapshot().formatColorDomainBounds, [
            '2020-01-01 or less',
            '2023-12-15 and more',
        ]);

        vs.applyEncoding({ color: 'event_ts' });
        assert.deepEqual(vs.snapshot().formatColorDomainBounds, [
            '2020-01-01 04:00 or less',
            '2020-01-02 16:30 and more',
        ]);

        vs.applyEncoding({ color: 'multi_year_ts' });
        assert.deepEqual(vs.snapshot().formatColorDomainBounds, [
            '2020-01-01 or less',
            '2023-09-15 and more',
        ]);

        vs.applyEncoding({ color: 'trace_conc' });
        assert.equal(vs.snapshot().colorMinClamped, true);
        assert.equal(vs.snapshot().colorMaxClamped, true);
        assert.deepEqual(vs.snapshot().formatColorDomainBounds, [
            '0.0000025 or less',
            '0.0000275 and more',
        ]);

        vs.applyEncoding({ color: 'femto_signal' });
        assert.equal(vs.snapshot().colorMinClamped, true);
        assert.equal(vs.snapshot().colorMaxClamped, true);
        assert.deepEqual(vs.snapshot().formatColorDomainBounds, [
            '1.2e-13 or less',
            '8.5e-12 and more',
        ]);
    });
});
