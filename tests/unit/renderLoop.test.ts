import assert from 'node:assert/strict';
import { test } from 'node:test';
import { RenderLoop } from '../../src/lib/RenderLoop.ts';

function setup() {
    let raf: (() => void) | null = null;
    const pending: Array<() => void> = [];
    const c = {
        draws: 0,
        telemetry: 0,
        errors: [] as Error[],
        session: {
            cacheChanged: false,
            archiveMaxZoom: 2,
            currentMaxZ: 0,
            summary: { pyramidSummary: '' },
            getVisibleTiles: (_box: unknown, z: number) => (c.levels.push(z), []),
            getCpuMemoryStats: () => ({ totalRetainedCpuBytes: 0 }),
            getFetchTelemetry: () => null,
        },
        store: {
            maxSlots: 1,
            slots: [null] as any[],
            isTransitioning: false,
            computeMode: 0,
            lightBackground: false,
            updateVisibleTiles: () => false,
            updateFrameState: () => {},
            getActivePointsCount: () => 0,
            getLiveTileGpuBytes: () => 0,
        },
        renderer: {
            camera: { position: { x: 0, y: 0 }, zoom: 1, left: -1, right: 1, top: 1, bottom: -1 },
            canvas: { width: 10, height: 10 },
            baseZoom: 1,
            device: {
                queue: { onSubmittedWorkDone: () => new Promise<void>((r) => pending.push(r)) },
            },
            updateCameraUniforms: () => {},
            setAnimationLoop: (cb: (() => void) | null) => (raf = cb),
        },
        edges: {
            isPulseAnimated: false,
            hasLayersForPlacement: () => false,
            getLiveGpuBytes: () => 0,
            getRetainedCpuBytes: () => 0,
        },
        levels: [] as number[],
        loop: null as unknown as RenderLoop,
        async tick(gpuDone = true) {
            raf?.();
            if (gpuDone) pending.splice(0).forEach((r) => r());
            await new Promise((r) => setImmediate(r));
        },
    };
    c.loop = new RenderLoop({
        rendererWrapper: c.renderer,
        tileStore: c.store,
        computeRasterizer: {
            render: () => (c.draws++, true),
            getLiveGpuBytes: () => 0,
        },
        edgeOverlay: c.edges,
        selectionOverlay: {},
        highlightOverlay: {},
        getActiveFilter: () => null,
        isMarkerVisible: () => true,
        getProjectionContexts: () => ({ current: {}, previous: null }),
        getExtraGpuBytes: () => 0,
        viewState: { currentDetailOffset: 0 },
        getSession: () => c.session,
        onTelemetry: () => c.telemetry++,
        onError: (e: Error) => c.errors.push(e),
    } as any);
    c.loop.start();
    return c;
}

test('RenderLoop draws only when something changed', async () => {
    const c = setup();
    try {
        for (let i = 0; i < 5; i++) await c.tick();
        assert.equal(c.draws, 1, 'idle ticks must not draw');
        const changes: Array<[string, () => void]> = [
            ['camera pan', () => (c.renderer.camera.position.x = 1)],
            ['camera zoom', () => (c.renderer.camera.zoom = 2)],
            ['base zoom', () => (c.renderer.baseZoom = 2)],
            ['canvas resize', () => (c.renderer.canvas.height = 20)],
            ['new tile data', () => (c.session.cacheChanged = true)],
            ['markDirty', () => c.loop.markDirty()],
            ['resetViewCache', () => c.loop.resetViewCache()],
        ];
        for (const [name, change] of changes) {
            const before: number = c.draws;
            change();
            for (let i = 0; i < 3; i++) await c.tick();
            assert.equal(c.draws, before + 1, name);
        }
        assert.deepEqual(c.errors, []);
    } finally {
        c.loop.stop();
    }
});

test('RenderLoop keeps drawing while something animates', async () => {
    const c = setup();
    try {
        await c.tick();
        const animations: Array<[string, (on: boolean) => void]> = [
            ['axis transition', (on) => (c.store.isTransitioning = on)],
            ['edge pulse', (on) => (c.edges.isPulseAnimated = on)],
            ['tile fade-in', (on) => (c.store.slots[0] = on ? { visible: true, spawnTime: performance.now() * 0.001 } : null)],
        ];
        for (const [name, set] of animations) {
            const before: number = c.draws;
            set(true);
            for (let i = 0; i < 3; i++) await c.tick();
            assert.equal(c.draws, before + 3, name);
            set(false);
            for (let i = 0; i < 3; i++) await c.tick();
            assert.equal(c.draws, before + 3, `${name} stopped`);
        }
    } finally {
        c.loop.stop();
    }
});

test('RenderLoop never queues more than two frames on a slow GPU, and keeps the latest change', async () => {
    const c = setup();
    try {
        for (let i = 0; i < 6; i++) {
            c.renderer.camera.position.x = i + 1;
            await c.tick(false);
        }
        assert.equal(c.draws, 2);
        await c.tick();
        await c.tick();
        assert.equal(c.draws, 3, 'the last camera position is drawn once the GPU catches up');
    } finally {
        c.loop.stop();
    }
});

test('RenderLoop reports telemetry while idle and still draws when animation frames stop', async () => {
    const c = setup();
    try {
        await c.tick();
        await new Promise((r) => setTimeout(r, 330));
        assert.ok(c.telemetry >= 1);
        const before: number = c.draws;
        c.loop.markDirty();
        await new Promise((r) => setTimeout(r, 60));
        assert.equal(c.draws, before + 1, 'the hidden-window timer draws the change once');
    } finally {
        c.loop.stop();
    }
});

test('RenderLoop redraws once without a duplicate follow-up tick when devicePixelRatio resizes the canvas', async () => {
    const prevDpr = (globalThis as any).devicePixelRatio;
    (globalThis as any).devicePixelRatio = 1;
    const c = setup();
    c.renderer.updateCameraUniforms = () => {
        const dpr = (globalThis as any).devicePixelRatio || 1;
        c.renderer.canvas.width = 10 * dpr;
        c.renderer.canvas.height = 10 * dpr;
    };
    try {
        await c.tick();
        const before: number = c.draws;
        (globalThis as any).devicePixelRatio = 2;
        for (let i = 0; i < 4; i++) await c.tick();
        assert.equal(c.draws, before + 1, 'DPR resize draws once and settles cleanly');
        assert.equal(c.renderer.canvas.width, 20);
        assert.equal(c.renderer.canvas.height, 20);
    } finally {
        c.loop.stop();
        if (prevDpr === undefined) {
            delete (globalThis as any).devicePixelRatio;
        } else {
            (globalThis as any).devicePixelRatio = prevDpr;
        }
    }
});

test('RenderLoop keeps drawing while disc scale is settling and stops once settled', async () => {
    const c = setup();
    try {
        await c.tick();
        const before: number = c.draws;
        (c.store as any).isDiscScaleSettled = false;
        for (let i = 0; i < 4; i++) await c.tick();
        assert.equal(c.draws, before + 4, 'settling disc scale keeps drawing');
        (c.store as any).isDiscScaleSettled = true;
        for (let i = 0; i < 4; i++) await c.tick();
        assert.equal(c.draws, before + 4, 'converged disc scale draws 0 idle frames');
    } finally {
        c.loop.stop();
    }
});

test('TileGpuStore.resolveDiscScaleFactor invalidates empty-region & axis-domain caches, ignores empty-string filter keys, and keeps advance: false side-effect-free', async () => {
    const prevUsage = (globalThis as any).GPUBufferUsage;
    if (!prevUsage) {
        (globalThis as any).GPUBufferUsage = { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4 };
    }
    try {
        const { TileGpuStore } = await import('../../src/core/TileGpuStore.ts');
        const fakeDevice: any = {
            createBuffer: ({ size }: { size: number }) => ({ size, destroy() {} }),
            queue: { writeBuffer() {} },
        };
        const store = new TileGpuStore(fakeDevice, { minX: 0, maxX: 1, minY: 0, maxY: 1 }, 8);
        store.computeMode = 1;
        store.pointShape = 'disc';
        store.maxDiscPixels = 50_000;

        const n = 5000;
        const xy = new Uint32Array(n);
        const sz = new Float32Array(n);
        for (let i = 0; i < n; i++) {
            xy[i] = ((i * 13) & 0xffff) | (((i * 29) & 0xffff) << 16);
            sz[i] = 100;
        }
        store.updateEncoding(
            {
                x: { field: 'x_u16', transform: 'linear', domain: [0, 1], range: [0, 1] },
                y: { field: 'y_u16', transform: 'linear', domain: [0, 1], range: [0, 1] },
                color: { field: '', range: 'viridis', domain: [0, 1] },
                size: { field: 'deg', domain: [0, 100], range: [16, 16], zoomReveal: null },
            },
            false
        );
        const tile: any = {
            key: '0/0/0',
            z: 0,
            x: 0,
            y: 0,
            numRows: n,
            needsUpdate: true,
            columns: { xy_u16: xy.buffer, deg: sz.buffer },
        };
        store.updateVisibleTiles([tile]);

        const camCrowded: any = {
            position: { x: 0.5, y: 0.5 },
            left: -0.5,
            right: 0.5,
            bottom: -0.5,
            top: 0.5,
            zoom: 1,
        };

        // 1. `advance: false` on a cold cache miss must NOT mutate `lastEstimatedUnscaledDiscPixels` or `currentDiscScaleFactor`
        const previewScale = store.resolveDiscScaleFactor({
            camera: camCrowded,
            screenWidth: 800,
            screenHeight: 600,
            dpr: 1,
            logZoom: 4,
            filterResources: null,
            advance: false,
        });
        assert.ok(previewScale < 0.3, `expected shrunken preview scale, got ${previewScale}`);
        assert.equal(store.lastEstimatedUnscaledDiscPixels, 0);
        assert.equal(store.currentDiscScaleFactor, 1.0);

        const s1 = store.resolveDiscScaleFactor({
            camera: camCrowded,
            screenWidth: 800,
            screenHeight: 600,
            dpr: 1,
            logZoom: 4,
            filterResources: null,
        });
        assert.equal(s1, previewScale);
        assert.ok(store.lastEstimatedUnscaledDiscPixels > 50_000);

        // 2. Visiting an empty viewport (`visSlotCount === 0`) and jumping straight back to `camCrowded` must recompute `s1` (not stick at `1.0`!)
        store.updateVisibleTiles([]);
        const camEmpty: any = { ...camCrowded, position: { x: 5.0, y: 5.0 } };
        const sEmpty = store.resolveDiscScaleFactor({
            camera: camEmpty,
            screenWidth: 800,
            screenHeight: 600,
            dpr: 1,
            logZoom: 4,
            filterResources: null,
        });
        assert.equal(sEmpty, 1.0);
        store.updateVisibleTiles([tile]);
        const sReturn = store.resolveDiscScaleFactor({
            camera: camCrowded,
            screenWidth: 800,
            screenHeight: 600,
            dpr: 1,
            logZoom: 4,
            filterResources: null,
        });
        assert.equal(sReturn, s1);

        // 3. Empty-string filter keys (`""`) must NOT match idle `""` slots in `boundChannelCols`
        const fakeFilterRes: any = {
            currentFilter: { ranges: { '': [10, 20] }, categories: { '': ['only'] } },
            hasUserSlotBitmask: false,
            hasEgoSlotBitmask: false,
            getEffectiveUserUnselectedOpacity: () => 0.0,
            egoFocusUnselectedOpacity: null,
            nonGeoFilterRevision: 1,
            maskContentGeneration: 0,
        };
        const sWithEmptyKey = store.resolveDiscScaleFactor({
            camera: camCrowded,
            screenWidth: 800,
            screenHeight: 600,
            dpr: 1,
            logZoom: 4,
            filterResources: fakeFilterRes,
        });
        assert.equal(sWithEmptyKey, s1);

        // 4. In-place chart axis `domain`/`range`/`transform` update on the same `field` (`isTransitioning === false`) must invalidate `hardSnapKey`
        store.updateEncoding(
            {
                x: { field: 'deg', transform: 'literal', domain: [0, 1], range: [999, 1000] },
                y: { field: 'deg', transform: 'literal', domain: [0, 1], range: [999, 1000] },
                color: { field: '', range: 'viridis', domain: [0, 1] },
                size: { field: 'deg', domain: [0, 100], range: [16, 16], zoomReveal: null },
            },
            false
        );
        const sOffscreen = store.resolveDiscScaleFactor({
            camera: camCrowded,
            screenWidth: 800,
            screenHeight: 600,
            dpr: 1,
            logZoom: 4,
            filterResources: null,
        });
        assert.equal(sOffscreen, 1.0);

        store.updateEncoding(
            {
                x: { field: 'deg', transform: 'linear', domain: [0, 200], range: [0, 1] },
                y: { field: 'deg', transform: 'linear', domain: [0, 200], range: [0, 1] },
                color: { field: '', range: 'viridis', domain: [0, 1] },
                size: { field: 'deg', domain: [0, 100], range: [16, 16], zoomReveal: null },
            },
            false
        );
        const sOnscreen = store.resolveDiscScaleFactor({
            camera: camCrowded,
            screenWidth: 800,
            screenHeight: 600,
            dpr: 1,
            logZoom: 4,
            filterResources: null,
        });
        assert.equal(sOnscreen, s1);
        store.dispose();
    } finally {
        if (prevUsage === undefined) {
            delete (globalThis as any).GPUBufferUsage;
        } else {
            (globalThis as any).GPUBufferUsage = prevUsage;
        }
    }
});

test('RenderLoop promotes queuedAxes BEFORE getVisibleTiles and updateVisibleTiles on the handover frame', async () => {
    const c = setup();
    try {
        await c.tick();
        const callOrder: string[] = [];
        const observedCullArgs: Array<[boolean, boolean, boolean]> = [];

        (c.loop as any).viewState.effectiveFlipY = true;
        (c.loop as any).viewState.isSpatialX = true;
        (c.loop as any).viewState.isSpatialY = true;

        // Settling chart axes (`isSpatialX=false, isSpatialY=false, flipY=false`) waiting to promote to spatial (`queuedAxes`)
        (c.store as any).isTransitioning = true;
        (c.store as any).currentConfig = {
            x: { field: 'col_a', range: [-1, 1] },
            y: { field: 'col_b', range: [-1, 1] },
        };
        (c.store as any).queuedAxes = {
            x: { field: 'x_u16', range: [-1, 1] },
            y: { field: 'y_u16', range: [-1, 1] },
        };
        (c.store as any).advanceTransitions = () => {
            callOrder.push('advanceTransitions');
            if ((c.store as any).queuedAxes) {
                (c.store as any).currentConfig = (c.store as any).queuedAxes;
                (c.store as any).queuedAxes = null;
                c.session.cacheChanged = true;
            }
        };
        (c.session as any).getVisibleTiles = (
            _box: unknown,
            _z: number,
            flipY: boolean,
            spX: boolean,
            spY: boolean
        ) => {
            callOrder.push('getVisibleTiles');
            observedCullArgs.push([flipY, spX, spY]);
            return [];
        };
        c.store.updateVisibleTiles = () => {
            callOrder.push('updateVisibleTiles');
            return false;
        };
        c.store.updateFrameState = () => {
            callOrder.push('updateFrameState');
        };

        await c.tick();
        assert.deepEqual(callOrder, [
            'advanceTransitions',
            'getVisibleTiles',
            'updateVisibleTiles',
            'updateFrameState',
        ]);
        assert.deepEqual(observedCullArgs, [[true, true, true]]);

        // Synchronous `session.cacheChanged = true` inside `updateVisibleTiles` (e.g. `onPendingLanesPromoted`
        // or `onPendingLanesFailed`) must NOT be clobbered after `updateVisibleTiles` returns:
        (c.store as any).isTransitioning = false;
        callOrder.length = 0;
        let triggerSyncCacheInvalidation = true;
        c.store.updateVisibleTiles = () => {
            callOrder.push('updateVisibleTiles');
            if (triggerSyncCacheInvalidation) {
                triggerSyncCacheInvalidation = false;
                c.session.cacheChanged = true;
            }
            return false;
        };
        c.session.cacheChanged = true;
        await c.tick();
        assert.equal(
            c.session.cacheChanged,
            true,
            'RenderLoop must preserve cacheChanged = true set synchronously inside updateVisibleTiles'
        );
        await c.tick();
        assert.equal(c.session.cacheChanged, false);
        assert.equal(
            callOrder.filter((s) => s === 'getVisibleTiles').length,
            2,
            'preserved cacheChanged must drive a follow-up getVisibleTiles + updateVisibleTiles tick without camHash change'
        );
    } finally {
        c.loop.stop();
    }
});

test('RenderLoop keeps sampleGain: "local" active via count-1 area grid under row filters & unsummarized size columns while disabling Mode 2 and smooth Mode 0', () => {
    const syncSpecs: any[] = [];
    let activeFilter: any = null;
    let hasSlotBitmask = false;
    let clearedCount = 0;

    const store: any = {
        maxSlots: 1,
        slots: [null],
        isTransitioning: false,
        queuedAxes: null,
        hasPendingLanesState: false,
        computeMode: 0,
        isOpticalPipeline: true,
        categoricalDictionaries: { dept: ['Electronics', 'Home'] },
        colOrigins: {},
        invertColorScale: false,
        currentConfig: {
            x: { field: 'x_u16', domain: [0, 1], range: [-1, 1] },
            y: { field: 'y_u16', domain: [0, 1], range: [-1, 1] },
            color: { field: 'dept', domain: [0, 1], range: 'viridis' },
            size: { field: 'revenue', domain: [0, 1000], range: [1, 4] },
        },
        sampleGainVal: 'local' as false | 'local',
        pow10Val: 0,
        evaluateLinearFluxZoomParams() {
            return {
                pow10: this.pow10Val,
                brightCompression: false,
                cap: 10,
                g: 0,
                ex: 1,
                fluxToU32Scale: 65536,
                baseSigma: 0.42,
                deepSigmaAdd: 0.25,
                brightGrow: 0,
                maxSigma: 4,
                sampleGain: this.sampleGainVal,
                linearPalette: true,
            };
        },
        getReadyInViewTileKeys: () => ['0/0/0'],
        applyAreaHandoverVisibility: () => {},
    };

    const session: any = {
        getMode2AreaMatch: (cf: string) =>
            cf === 'revenue' ? { cells: 32, gridLane: 4, sumLane: 5, column: 'revenue' } : null,
        getMode0SplitAreaMatch: (sf: string, reqPow10?: number) => {
            if (sf === '') {
                return reqPow10 === 0
                    ? {
                          cells: 32,
                          gridLane: 4,
                          splitColumn: '',
                          splitStep: 0,
                          fluxSumLane: -1,
                          pow10: 0,
                          colorSumLaneByColumn: {},
                      }
                    : null;
            }
            if (sf === 'revenue' && reqPow10 === 0) {
                return {
                    cells: 32,
                    gridLane: 4,
                    splitColumn: 'revenue',
                    splitStep: 0,
                    fluxSumLane: 5,
                    pow10: 0,
                    colorSumLaneByColumn: {},
                };
            }
            return null; // e.g. unsummarized 'items'!
        },
        syncMode2AreaGrids: (spec: any) => syncSpecs.push(spec),
        clearMode2AreaActiveResult: () => clearedCount++,
    };

    const loop = new RenderLoop({
        rendererWrapper: {
            camera: { position: { x: 0, y: 0 }, zoom: 1, left: -1, right: 1, top: 1, bottom: -1 },
            canvas: { width: 800, height: 600 },
            baseZoom: 1,
        },
        tileStore: store,
        computeRasterizer: {
            getActiveAreaData: () => null,
            clearAreaGridData: () => {},
            getLiveGpuBytes: () => 0,
        },
        edgeOverlay: { isPulseAnimated: false },
        selectionOverlay: {},
        highlightOverlay: {},
        getHasActiveSlotBitmask: () => hasSlotBitmask,
        getActiveFilter: () => activeFilter,
        isMarkerVisible: () => true,
        getProjectionContexts: () => ({ current: {}, previous: null }),
        getExtraGpuBytes: () => 0,
        viewState: { currentDetailOffset: 0 },
        getSession: () => session,
        onTelemetry: () => {},
        onError: () => {},
    } as any);

    const cam = { position: { x: 0, y: 0 }, zoom: 1, left: -1, right: 1, top: 1, bottom: -1 };
    const callSync = () => (loop as any).syncMode2AreaState(session, cam, 0, 1, activeFilter);

    // 1. Unfiltered summarized `revenue` -> uses `'revenue'` sum grid
    syncSpecs.length = 0;
    callSync();
    assert.equal(syncSpecs.length, 1);
    assert.equal(syncSpecs[0].sizeField, 'revenue');

    // 2. Row filter (`ranges`) on `items` while `size = 'revenue'` -> switches `sizeField` to `''` (count-1 Horvitz-Thompson gain)!
    activeFilter = { ranges: { items: [1, 3] } };
    syncSpecs.length = 0;
    callSync();
    assert.equal(syncSpecs.length, 1);
    assert.equal(syncSpecs[0].sizeField, '');

    // 3. `categories` filter -> keeps `sampleGain: 'local'` active via `sizeField: ''`
    activeFilter = { categories: { dept: ['Electronics'] } };
    syncSpecs.length = 0;
    callSync();
    assert.equal(syncSpecs.length, 1);
    assert.equal(syncSpecs[0].sizeField, '');

    // 4. `setFilteredRowIds` GPU bitmask -> keeps `sampleGain: 'local'` active via `sizeField: ''`
    activeFilter = null;
    hasSlotBitmask = true;
    syncSpecs.length = 0;
    callSync();
    assert.equal(syncSpecs.length, 1);
    assert.equal(syncSpecs[0].sizeField, '');

    // 5. Unfiltered unsummarized `size = 'items'` -> switches `sizeField` to `''` (count-1 gain)!
    hasSlotBitmask = false;
    store.currentConfig.size.field = 'items';
    syncSpecs.length = 0;
    callSync();
    assert.equal(syncSpecs.length, 1);
    assert.equal(syncSpecs[0].sizeField, '');

    // 6. Smooth Mode 0 (`sampleGain: false`) under row filter -> strictly disabled!
    store.currentConfig.color.field = 'revenue';
    store.currentConfig.size.field = 'revenue';
    store.sampleGainVal = false;
    activeFilter = { ranges: { items: [1, 3] } };
    syncSpecs.length = 0;
    const beforeClear = clearedCount;
    callSync();
    assert.equal(syncSpecs.length, 0);
    assert.equal(clearedCount, beforeClear + 1);

    // 7. Mode 2 mean-field under row filter -> strictly disabled!
    store.computeMode = 2;
    store.isOpticalPipeline = false;
    store.evaluateLinearFluxZoomParams = () => null;
    syncSpecs.length = 0;
    callSync();
    assert.equal(syncSpecs.length, 0);
    assert.equal(clearedCount, beforeClear + 2);
});
