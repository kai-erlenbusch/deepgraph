import { test, expect } from '@playwright/test';
import { Table, tableFromArrays, tableToIPC } from '@uwdata/flechette';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const hasRealLmsys25k =
    fs.existsSync(path.resolve(rootDir, '..', 'arrowtiles', 'samples', 'lmsys_d7_proportional_25k.arrowtiles')) ||
    fs.existsSync(path.resolve(rootDir, '..', 'duckdb-arrowtiles', 'samples', 'lmsys_d7_proportional_25k.arrowtiles'));

/**
 * Reference images & algorithmic monotonicity guards across non-astronomy (LMSys + synthetic
 * straddling-30) and Gaia sample archives.
 * Images depend on the GPU and driver: refresh deliberately with `--update-snapshots`.
 */
const allowDgpu = process.env.DEEPGRAPH_ALLOW_DGPU === '1';

function pushVarint(out: number[], val: number): void {
    let v = Math.trunc(val);
    while (v >= 0x80) {
        out.push((v & 0x7f) | 0x80);
        v = Math.floor(v / 128);
    }
    out.push(v);
}

/**
 * Builds a self-contained single-tile (`0/0/0`) PMTiles v3 `.arrowtiles` `v0.1` archive in Node
 * memory so tests can verify arbitrary numeric domains (e.g. `size` straddling `30` over `[1..100]`)
 * without external binary fixtures.
 */
function buildSingleTileArrowtilesBytes(
    xs: number[],
    ys: number[],
    metrics: number[],
    colors: number[]
): number[] {
    const n = xs.length;
    const xU16 = new Uint16Array(n);
    const yU16 = new Uint16Array(n);
    const zU8 = new Uint8Array(n);
    const rowId = new Uint32Array(n);
    const metricF32 = new Float32Array(n);
    const colorF32 = new Float32Array(n);
    for (let i = 0; i < n; i++) {
        xU16[i] = Math.max(0, Math.min(65535, Math.round((xs[i] / 100) * 65535)));
        yU16[i] = Math.max(0, Math.min(65535, Math.round((ys[i] / 100) * 65535)));
        zU8[i] = 0;
        rowId[i] = i + 1;
        metricF32[i] = metrics[i];
        colorF32[i] = colors[i];
    }

    const table = tableFromArrays({
        row_id: rowId,
        x_u16: xU16,
        y_u16: yU16,
        z: zU8,
        metric: metricF32,
        color_val: colorF32,
    });
    const fullTileIpc = tableToIPC(table, { format: 'stream' })!;
    const emptySchemaStream = tableToIPC(new Table(table.schema, []), { format: 'stream' })!;
    const schemaOnlyBytes = emptySchemaStream.subarray(0, emptySchemaStream.byteLength - 8);
    const arrowSchemaBase64 = Buffer.from(schemaOnlyBytes).toString('base64');

    const metadataJson = JSON.stringify({
        format: 'arrowtiles',
        version: '0.1',
        tiling: 'quadtree-2d',
        bounds: { min_x: 0, max_x: 100, min_y: 0, max_y: 100 },
        total_rows: n,
        arrow_schema: arrowSchemaBase64,
        stats: {
            metric: { type: 'numeric', min: 1, max: 100, null_count: 0 },
            color_val: { type: 'numeric', min: 0, max: 1, null_count: 0 },
        },
    });
    const metaBytes = Buffer.from(metadataJson, 'utf-8');

    const dir: number[] = [];
    pushVarint(dir, 1); // numEntries = 1
    pushVarint(dir, 0); // tileId delta = 0 (0/0/0)
    pushVarint(dir, 1); // runLength = 1
    pushVarint(dir, fullTileIpc.byteLength); // length
    pushVarint(dir, 1); // offset + 1 (offset = 0)
    const dirBytes = Uint8Array.from(dir);

    const header = new Uint8Array(127);
    const dv = new DataView(header.buffer);
    const magic = [0x50, 0x4d, 0x54, 0x69, 0x6c, 0x65, 0x73]; // "PMTiles"
    for (let i = 0; i < 7; i++) header[i] = magic[i];
    header[7] = 3; // PMTiles v3

    const rootDirOffset = 127;
    const rootDirLength = dirBytes.byteLength;
    const jsonMetadataOffset = rootDirOffset + rootDirLength;
    const jsonMetadataLength = metaBytes.byteLength;
    const tileDataOffset = jsonMetadataOffset + jsonMetadataLength;
    const tileDataLength = fullTileIpc.byteLength;

    dv.setBigUint64(8, BigInt(rootDirOffset), true);
    dv.setBigUint64(16, BigInt(rootDirLength), true);
    dv.setBigUint64(24, BigInt(jsonMetadataOffset), true);
    dv.setBigUint64(32, BigInt(jsonMetadataLength), true);
    dv.setBigUint64(40, 0n, true);
    dv.setBigUint64(48, 0n, true);
    dv.setBigUint64(56, BigInt(tileDataOffset), true);
    dv.setBigUint64(64, BigInt(tileDataLength), true);
    dv.setBigUint64(72, 1n, true); // numAddressedTiles
    dv.setBigUint64(80, 1n, true); // numTileEntries
    dv.setBigUint64(88, 1n, true); // numTileContents
    header[96] = 1; // clustered = true
    header[97] = 1; // internalCompression = None
    header[98] = 1; // tileCompression = None
    header[99] = 0; // tileType = Unknown
    header[100] = 0; // minZoom = 0
    header[101] = 0; // maxZoom = 0

    const total = new Uint8Array(tileDataOffset + tileDataLength);
    total.set(header, 0);
    total.set(dirBytes, rootDirOffset);
    total.set(metaBytes, jsonMetadataOffset);
    total.set(fullTileIpc, tileDataOffset);
    return Array.from(total);
}

test('LMSys views match their reference images', async ({ page }) => {
    test.skip(allowDgpu, 'Reference images are recorded on the integrated GPU');
    test.setTimeout(90000);
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => {
        if (m.type() === 'error') errors.push(m.text());
    });
    await page.route('**/__lmsys_reference.html', (route) =>
        route.fulfill({
            contentType: 'text/html; charset=utf-8',
            body: '<!doctype html><body style="margin:0;background:#111"><div id="stage" style="width:480px;height:270px"></div></body>',
        })
    );
    await page.goto('/__lmsys_reference.html');

    const adapterVendor = await page.evaluate(async () => {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'low-power' });
        return String((adapter as any)?.info?.vendor ?? '').toLowerCase();
    });
    test.skip(adapterVendor !== 'intel', 'Exact PNG reference snapshots are recorded on Intel iGPU');

    await page.evaluate(async () => {
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
        const { Deepgraph } = await import('/src/index.ts');
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: '/samples/lmsys_sample.arrowtiles',
            powerPreference: 'low-power',
            encoding: {
                color: { field: 'model' },
                size: { field: 'num_of_tokens', domain: [1, 2048], range: [1.0, 4.0] },
                aggregation: 'points',
            },
        });
        (window as any).__lmsysRef = { plot, diag: (plot as any)[INTERNAL_DIAGNOSTICS]() };
    });

    const lmsysConfigs = [
        {
            file: 'lmsys-categorical-model-points.png',
            patch: {
                pipeline: 'cartesian' as const,
                aggregation: 'points' as const,
                colorField: 'model',
                sizeField: 'num_of_tokens',
                sizeMin: 1,
                sizeMax: 2048,
                sizeRange: [1.0, 4.0] as [number, number],
                lightBackground: false,
            },
        },
        {
            file: 'lmsys-numeric-tokens-points.png',
            patch: {
                pipeline: 'cartesian' as const,
                aggregation: 'points' as const,
                colorField: 'num_of_tokens',
                colorScale: 'plasma' as const,
                colorMin: 0,
                colorMax: 2048,
                sizeField: 'num_of_tokens',
                sizeMin: 1,
                sizeMax: 2048,
                sizeRange: [1.0, 4.0] as [number, number],
                lightBackground: false,
            },
        },
        {
            file: 'lmsys-numeric-tokens-mean-field.png',
            patch: {
                pipeline: 'cartesian' as const,
                aggregation: 'mean_field' as const,
                colorField: 'num_of_tokens',
                colorScale: 'viridis' as const,
                colorMin: 0,
                colorMax: 2048,
                smoothingKernel: 1,
                lightBackground: false,
            },
        },
    ];

    for (const cfg of lmsysConfigs) {
        await page.evaluate((patch) => {
            const { plot } = (window as any).__lmsysRef;
            plot.setViewOptions(patch);
            plot.fitView();
        }, cfg.patch);
        await page.waitForTimeout(250);
        await expect
            .poll(() =>
                page.evaluate(() => {
                    const d = (window as any).__lmsysRef.diag;
                    const tm = d.getTileManager();
                    const shown = d.tileStore.slots.filter((s: any) => s?.visible && s.activeRows > 0);
                    return (
                        !d.tileStore.isTransitioning &&
                        shown.length > 0 &&
                        shown.every((s: any) => d.tileStore.globalTimeSec - s.spawnTime >= 0.4) &&
                        tm.loadingTiles.size === 0 &&
                        tm.queue.size === 0 &&
                        tm.queue.pending === 0
                    );
                })
            )
            .toBe(true);
        expect.soft(await page.locator('#stage canvas').first().screenshot()).toMatchSnapshot(cfg.file, {
            threshold: 0,
            maxDiffPixelRatio: 0,
        });
    }

    const teardownStats = await page.evaluate(async () => {
        const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
        (window as any).__lmsysRef.plot.destroy();
        return getGpuStats();
    });
    expect(teardownStats.liveDevices).toBe(0);
    expect(teardownStats.liveBuffers).toBe(0);
    expect(teardownStats.liveTextures).toBe(0);
    expect(teardownStats.liveBytes).toBe(0);
    expect(errors).toEqual([]);
});

test('synthetic size domain [1..100] straddling 30 renders strictly monotonically across cartesian & optical modes', async ({
    page,
}) => {
    test.setTimeout(60000);
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => {
        if (m.type() === 'error') errors.push(m.text());
    });
    await page.route('**/__straddle30.html', (route) =>
        route.fulfill({
            contentType: 'text/html; charset=utf-8',
            body: '<!doctype html><body style="margin:0;background:#111"><div id="stage" style="width:500px;height:200px"></div></body>',
        })
    );
    await page.goto('/__straddle30.html');

    const xs = [10, 30, 50, 70, 90];
    const ys = [50, 50, 50, 50, 50];
    const metrics = [10, 25, 30, 35, 80];
    const colors = [0.6, 0.6, 0.6, 0.6, 0.6];
    const archiveBytes = buildSingleTileArrowtilesBytes(xs, ys, metrics, colors);

    const bandEnergies = await page.evaluate(async (bytes: number[]) => {
        const { installGpuStatsInstrumentation, getGpuStats } = await import(
            '/tests/helpers/gpuStats.ts'
        );
        installGpuStatsInstrumentation();
        const { Deepgraph } = await import('/src/index.ts');
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');

        const file = new File([new Uint8Array(bytes)], 'synthetic_straddle30.arrowtiles', {
            type: 'application/octet-stream',
        });
        const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: file,
            powerPreference: 'low-power',
            encoding: {
                color: { field: 'color_val', scale: 'viridis', domain: [0, 1] },
                size: { field: 'metric', domain: [1, 100], range: [0.25, 2.15] },
                aggregation: 'points',
                pointSize: 10.0,
            },
        });
        plot.fitView();
        const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
        const waitTileReady = async () => {
            const deadline = performance.now() + 8000;
            while (performance.now() < deadline) {
                await new Promise((r) => setTimeout(r, 40));
                const tm = diag.getTileManager();
                const shown = diag.tileStore.slots.filter((s: any) => s?.visible && s.activeRows > 0);
                if (
                    !diag.tileStore.isTransitioning &&
                    shown.length === 1 &&
                    diag.tileStore.globalTimeSec - shown[0].spawnTime >= 0.4 &&
                    tm.loadingTiles.size === 0 &&
                    tm.queue.size === 0 &&
                    tm.queue.pending === 0
                ) {
                    break;
                }
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        };

        const measurePointEnergies = async () => {
            const canvas = document.querySelector('#stage canvas') as HTMLCanvasElement;
            const b64 = canvas.toDataURL('image/png');
            const res = await fetch(b64);
            const bmp = await createImageBitmap(await res.blob());
            const oc = new OffscreenCanvas(bmp.width, bmp.height);
            const ctx = oc.getContext('2d')!;
            ctx.drawImage(bmp, 0, 0);
            const img = ctx.getImageData(0, 0, bmp.width, bmp.height).data;

            const cam = diag.camera;
            const rb = diag.tileStore.rootBounds;
            const camLeft = cam.position.x + cam.left / cam.zoom;
            const camRight = cam.position.x + cam.right / cam.zoom;
            const camBottom = cam.position.y + cam.bottom / cam.zoom;
            const camTop = cam.position.y + cam.top / cam.zoom;
            const energies: number[] = [];
            const centerSpacingPx =
                ((0.2 * (rb.maxX - rb.minX)) / Math.max(1e-9, camRight - camLeft)) * bmp.width;
            const rad = Math.max(4, Math.floor(centerSpacingPx * 0.45));
            for (let k = 0; k < 5; k++) {
                const u = [0.1, 0.3, 0.5, 0.7, 0.9][k];
                const wx = rb.minX + u * (rb.maxX - rb.minX);
                const wy = rb.minY + 0.5 * (rb.maxY - rb.minY);
                const sx = Math.round(((wx - camLeft) / (camRight - camLeft)) * bmp.width);
                const sy = Math.round(((camTop - wy) / (camTop - camBottom)) * bmp.height);
                let sum = 0;
                for (
                    let py = Math.max(0, sy - rad);
                    py <= Math.min(bmp.height - 1, sy + rad);
                    py++
                ) {
                    for (
                        let px = Math.max(0, sx - rad);
                        px <= Math.min(bmp.width - 1, sx + rad);
                        px++
                    ) {
                        const idx = (py * bmp.width + px) * 4;
                        const dr = Math.max(0, img[idx] - 17);
                        const dg = Math.max(0, img[idx + 1] - 17);
                        const db = Math.max(0, img[idx + 2] - 17);
                        const e = dr + dg + db;
                        if (e > 9) {
                            sum += e;
                        }
                    }
                }
                energies.push(sum);
            }
            return energies;
        };

        await waitTileReady();
        const cartesianEnergies = await measurePointEnergies();

        // Switch to 'optical' mode with default zoomReveal (null): zero points culled,
        // no rawSize > 30 discontinuity, strict monotonic growth across 10, 25, 30, 35, 80!
        plot.setViewOptions({
            pipeline: 'optical',
            colorScale: 'turbo',
            pointSize: 8.0,
            pointOpacity: 0.85,
            sizeMin: 1,
            sizeMax: 100,
            sizeZoomReveal: null,
        });
        await waitTileReady();
        const opticalEnergies = await measurePointEnergies();

        // Round-tripping `setEncoding(getEncoding())` MUST stay in 'optical' mode with 0 energy drift!
        plot.setEncoding(plot.getEncoding());
        await waitTileReady();
        const roundTripPipeline = plot.getViewState().pipeline;
        const roundTripOpticalEnergies = await measurePointEnergies();

        // A `zoomReveal` threshold far below `t >= 0` (`[-1.0, -1.0]`, hiding nothing) MUST NOT
        // alter brightness (`0.000%` energy change on dataset-neutral default optical mode)!
        plot.setViewOptions({
            sizeZoomReveal: [-1.0, -1.0],
        });
        await waitTileReady();
        const noOpRevealEnergies = await measurePointEnergies();

        // Opt-in zoomReveal: [0.32, 0.0] at overview zoom=1 culls t < 0.32 (10, 25, 30 -> t <= 0.293)
        // while rendering 35 (t = 0.343) and 80 (t = 0.798) monotonically!
        plot.setViewOptions({
            sizeZoomReveal: [0.32, 0.0],
        });
        await waitTileReady();
        const revealEnergies = await measurePointEnergies();

        plot.destroy();
        return {
            cartesianEnergies,
            opticalEnergies,
            roundTripPipeline,
            roundTripOpticalEnergies,
            noOpRevealEnergies,
            revealEnergies,
            stats: getGpuStats(),
        };
    }, archiveBytes);

    expect(errors).toEqual([]);
    expect(bandEnergies.stats.liveDevices).toBe(0);
    expect(bandEnergies.stats.liveBuffers).toBe(0);
    expect(bandEnergies.stats.liveTextures).toBe(0);
    expect(bandEnergies.stats.liveBytes).toBe(0);
    expect(bandEnergies.roundTripPipeline).toBe('optical');
    expect(bandEnergies.roundTripOpticalEnergies).toEqual(bandEnergies.opticalEnergies);
    expect(bandEnergies.noOpRevealEnergies).toEqual(bandEnergies.opticalEnergies);

    const [c10, c25, c30, c35, c80] = bandEnergies.cartesianEnergies;
    expect(c10).toBeGreaterThan(0);
    expect(c25).toBeGreaterThan(c10);
    expect(c30).toBeGreaterThan(c25);
    expect(c35).toBeGreaterThan(c30);
    expect(c80).toBeGreaterThan(c35);

    const [o10, o25, o30, o35, o80] = bandEnergies.opticalEnergies;
    expect(o10).toBeGreaterThan(0);
    expect(o25).toBeGreaterThan(o10);
    expect(o30).toBeGreaterThan(o25);
    expect(o35).toBeGreaterThan(o30);
    expect(o80).toBeGreaterThan(o35);

    const [r10, r25, r30, r35, r80] = bandEnergies.revealEnergies;
    expect(r10).toBe(0);
    expect(r25).toBe(0);
    expect(r30).toBe(0);
    expect(r35).toBeGreaterThan(0);
    expect(r80).toBeGreaterThan(r35);
});

test('every Gaia view matches its reference image', async ({ page }) => {
    test.skip(allowDgpu, 'Reference images are recorded on the integrated GPU');
    test.setTimeout(120000);
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => {
        if (m.type() === 'error') errors.push(m.text());
    });
    await page.route('**/__reference.html', (route) =>
        route.fulfill({
            contentType: 'text/html; charset=utf-8',
            body: '<!doctype html><body style="margin:0;background:#111"><div id="stage" style="width:480px;height:270px"></div></body>',
        })
    );
    await page.goto('/__reference.html');

    const adapterVendor = await page.evaluate(async () => {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'low-power' });
        return String((adapter as any)?.info?.vendor ?? '').toLowerCase();
    });
    test.skip(adapterVendor !== 'intel', 'Exact PNG reference snapshots are recorded on Intel iGPU');

    const views = await page.evaluate(async () => {
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
        const { Deepgraph } = await import('/src/index.ts');
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const gaia = await import('/apps/gaia/gaiaPreset.ts');
        const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: '/samples/gaia_sample.arrowtiles',
            preset: gaia.resolveDemoPreset,
            powerPreference: 'low-power',
        });
        (window as any).__ref = { plot, gaia, diag: (plot as any)[INTERNAL_DIAGNOSTICS]() };
        return [...gaia.GAIA_SCIENCE_LENS_NAMES].filter((n) => n !== 'Custom Chart Mode');
    });
    expect(views).toHaveLength(4);

    for (const view of views) {
        await page.evaluate((name) => {
            const { plot, gaia } = (window as any).__ref;
            plot.setViewOptions(
                gaia.buildScienceLensPatch(name, 'phot_g_mean_mag', 'Log-Density Points').patch
            );
            plot.fitView();
        }, view);
        await page.waitForTimeout(250);
        await expect
            .poll(
                () =>
                    page.evaluate(() => {
                        const d = (window as any).__ref.diag;
                        const tm = d.getTileManager();
                        const shown = d.tileStore.slots.filter(
                            (s: any) => s?.visible && s.activeRows > 0
                        );
                        return (
                            !d.tileStore.isTransitioning &&
                            shown.length > 0 &&
                            shown.every((s: any) => d.tileStore.globalTimeSec - s.spawnTime >= 0.4) &&
                            tm.loadingTiles.size === 0 &&
                            tm.queue.size === 0 &&
                            tm.queue.pending === 0
                        );
                    }),
                { timeout: 10000 }
            )
            .toBe(true);
        await page.evaluate(
            () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))
        );
        const file =
            view
                .toLowerCase()
                .replace(/[^a-z0-9]+/g, '-')
                .replace(/^-|-$/g, '') + '.png';
        expect.soft(await page.locator('#stage canvas').first().screenshot()).toMatchSnapshot(file, {
            threshold: 0,
            maxDiffPixelRatio: 0,
        });
    }

    const teardownStats = await page.evaluate(async () => {
        const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
        (window as any).__ref.plot.destroy();
        return getGpuStats();
    });
    expect(teardownStats.liveDevices).toBe(0);
    expect(teardownStats.liveBuffers).toBe(0);
    expect(teardownStats.liveTextures).toBe(0);
    expect(teardownStats.liveBytes).toBe(0);
    expect(errors).toEqual([]);
});

test('LMSys 25k real UMAP clusters match their reference image', async ({ page }) => {
    test.skip(allowDgpu, 'Reference images are recorded on the integrated GPU');
    test.skip(!hasRealLmsys25k, 'Local lmsys_d7_proportional_25k.arrowtiles fixture is not present');
    test.setTimeout(90000);
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => {
        if (m.type() === 'error') errors.push(m.text());
    });
    await page.route('**/__lmsys_real_clusters.html', (route) =>
        route.fulfill({
            contentType: 'text/html; charset=utf-8',
            body: '<!doctype html><body style="margin:0;background:#111"><div id="stage" style="width:480px;height:270px"></div></body>',
        })
    );
    await page.goto('/__lmsys_real_clusters.html');

    const adapterVendor = await page.evaluate(async () => {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'low-power' });
        return String((adapter as any)?.info?.vendor ?? '').toLowerCase();
    });
    test.skip(adapterVendor !== 'intel', 'Exact PNG reference snapshots are recorded on Intel iGPU');

    await page.evaluate(async () => {
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
        const { Deepgraph } = await import('/src/index.ts');
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: '/samples/lmsys_d7_proportional_25k.arrowtiles',
            powerPreference: 'low-power',
            encoding: {
                pipeline: 'cartesian',
                color: { field: 'clusters_14' },
                size: { field: 'num_of_tokens', domain: [1, 2048], range: [0.8, 3.2] },
                aggregation: 'points',
            },
        });
        plot.fitView();
        (window as any).__lmsysReal = { plot, diag: (plot as any)[INTERNAL_DIAGNOSTICS]() };
    });

    await page.waitForTimeout(300);
    await expect
        .poll(
            () =>
                page.evaluate(() => {
                    const d = (window as any).__lmsysReal.diag;
                    const tm = d.getTileManager();
                    const shown = d.tileStore.slots.filter((s: any) => s?.visible && s.activeRows > 0);
                    return (
                        !d.tileStore.isTransitioning &&
                        shown.length >= 5 &&
                        shown.every((s: any) => d.tileStore.globalTimeSec - s.spawnTime >= 0.4) &&
                        tm.loadingTiles.size === 0 &&
                        tm.queue.size === 0 &&
                        tm.queue.pending === 0
                    );
                }),
            { timeout: 25000 }
        )
        .toBe(true);
    await page.evaluate(
        () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))
    );

    expect(await page.locator('#stage canvas').first().screenshot()).toMatchSnapshot(
        'lmsys-25k-real-clusters-points.png',
        {
            threshold: 0,
            maxDiffPixelRatio: 0,
        }
    );

    const teardownStats = await page.evaluate(async () => {
        const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
        (window as any).__lmsysReal.plot.destroy();
        return getGpuStats();
    });
    expect(teardownStats.liveDevices).toBe(0);
    expect(teardownStats.liveBuffers).toBe(0);
    expect(teardownStats.liveTextures).toBe(0);
    expect(teardownStats.liveBytes).toBe(0);
    expect(errors).toEqual([]);
});
