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
            animateFlow: false,
            lightBackground: false,
            trailTimeKyr: 0,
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
        edges: { isPulseAnimated: false, getLiveGpuBytes: () => 0, getRetainedCpuBytes: () => 0 },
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
        viewState: { currentDetailOffset: 0, isFlowAnimated: false },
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
            ['3D motion flow', (on) => Object.assign(c.store, { computeMode: on ? 4 : 0, animateFlow: on })],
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
