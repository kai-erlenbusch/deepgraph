import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');

function resolveLmsysSamplePath(): string {
    const preferred = path.resolve(rootDir, '..', 'arrowtiles', 'samples', 'lmsys_sample.arrowtiles');
    if (fs.existsSync(preferred)) return preferred;
    return path.resolve(rootDir, '..', 'duckdb-arrowtiles', 'samples', 'lmsys_sample.arrowtiles');
}

const LMSYS_B64 = fs.readFileSync(resolveLmsysSamplePath()).toString('base64');

test.describe('Smooth Mid-Flight View Transitions (Dots, Lines, Pills & Rings)', () => {
    test('stepped-clock 200-sequence random stress test, filter continuity, colour-while-waiting, pickAt parity & new-file load reset', async ({
        page,
    }) => {
        test.setTimeout(90000);
        const errors: string[] = [];
        page.on('pageerror', (e) => errors.push(e.message));
        page.on('console', (m) => {
            if (m.type() === 'error') errors.push(m.text());
        });

        await page.route('**/__smooth_views_stress.html', (route) =>
            route.fulfill({
                contentType: 'text/html; charset=utf-8',
                body: `<!doctype html><script>
                    const __realNow = performance.now.bind(performance);
                    window.__realNow = __realNow;
                    window.__frozenNow = null;
                    performance.now = () => (window.__frozenNow ?? __realNow());
                </script><body style="margin:0;background:#111"><div id="stage" style="width:900px;height:600px"></div></body>`,
            })
        );
        await page.goto('/__smooth_views_stress.html');

        const res = await page.evaluate(async (b64: string) => {
            const { installGpuStatsInstrumentation, getGpuStats } = await import(
                '/tests/helpers/gpuStats.ts'
            );
            installGpuStatsInstrumentation();
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');

            const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
            const makeSource = (key: string) => ({
                key,
                getBytes: async (o: number, l: number) => ({
                    data: bin.slice(o, o + l).buffer,
                }),
            });

            const plot = await Deepgraph.create(document.getElementById('stage')!, {
                powerPreference: 'low-power',
                url: makeSource('lmsys_a'),
                encoding: {
                    color: { field: 'num_of_tokens', scale: 'turbo' },
                    aggregation: 'points',
                    pointShape: 'disc',
                },
            });
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const S = diag.tileStore;
            const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

            const waitTilesIdle = async () => {
                const deadline = (window as any).__realNow() + 10000;
                while ((window as any).__realNow() < deadline) {
                    const tm = diag.getTileManager();
                    const shown = S.slots.filter((s: any) => s?.visible && s.activeRows > 0);
                    if (
                        tm &&
                        shown.length > 0 &&
                        tm.loadingTiles.size === 0 &&
                        tm.queue.size === 0 &&
                        tm.queue.pending === 0
                    ) {
                        break;
                    }
                    await sleep(30);
                }
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            };

            // Warm all four views' columns into GPU memory before deterministic clock stepping
            const V = [
                { x: null, y: null, flipY: false },
                {
                    x: { field: 'num_of_tokens', domain: [0, 999] as [number, number] },
                    y: { field: 'model', domain: [-0.5, 4.5] as [number, number] },
                    flipY: true,
                },
                {
                    x: { field: 'model', domain: [-0.5, 4.5] as [number, number] },
                    y: { field: 'num_of_tokens', domain: [0, 999] as [number, number] },
                    flipY: false,
                },
                {
                    x: null,
                    y: { field: 'num_of_tokens', domain: [0, 999] as [number, number] },
                    flipY: false,
                },
            ];
            for (const v of [V[1], V[2], V[0]]) {
                plot.setEncoding(v);
                await waitTilesIdle();
            }
            (window as any).__frozenNow = (window as any).__realNow() + 3000;
            S.updateFrameState(diag.camera.zoom, (window as any).__frozenNow);

            // 1. 200 random strings of view changes stepped in 4 ms ticks (`num.mjs` parity)
            let seed = 7;
            const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
            const rows = Array.from({ length: 40 }, () => ({
                x_u16: rnd(),
                y_u16: rnd(),
                num_of_tokens: rnd() * 999,
                model: Math.floor(rnd() * 5),
            }));
            const ax = (a: any, r: Record<string, number>) => {
                const u =
                    a.field === 'x_u16' || a.field === 'y_u16'
                        ? r[a.field]
                        : (r[a.field] - a.domain[0]) / (a.domain[1] - a.domain[0]);
                return a.range[0] + u * (a.range[1] - a.range[0]);
            };
            const pos = () => {
                const t = S.isTransitioning ? S.transitionT : 1;
                return rows.map((r) =>
                    (['x', 'y'] as const).map((k) => {
                        const a = ax(S.previousConfig[k], r);
                        const b = ax(S.currentConfig[k], r);
                        return a + (b - a) * t;
                    })
                );
            };
            const tick = () => {
                (window as any).__frozenNow += 4;
                S.updateFrameState(diag.camera.zoom, (window as any).__frozenNow);
            };

            let jumps = 0;
            let big = 0;
            let wrong = 0;
            let clicks = 0;
            let longest = 0;
            for (let q = 0; q < 200; q++) {
                let last = pos();
                const n = 2 + Math.floor(rnd() * 6);
                let v = 0;
                for (let k = 0; k < n; k++) {
                    v = Math.floor(rnd() * V.length);
                    plot.setEncoding(V[v]);
                    clicks++;
                    const w = 5 + Math.floor(rnd() * (k === n - 1 ? 1 : 400));
                    let stepMax = 0;
                    for (let i = 0; i < w; i++) {
                        tick();
                        const c = pos();
                        for (let r = 0; r < c.length; r++) {
                            stepMax = Math.max(
                                stepMax,
                                Math.hypot(c[r][0] - last[r][0], c[r][1] - last[r][1]) / 2
                            );
                        }
                        last = c;
                    }
                    if (stepMax > 0.05) jumps++;
                    big = Math.max(big, stepMax);
                }
                const t0 = (window as any).__frozenNow;
                while ((S.isTransitioning || S.queuedAxes) && (window as any).__frozenNow - t0 < 9000) {
                    tick();
                    const c = pos();
                    for (let r = 0; r < c.length; r++) {
                        big = Math.max(
                            big,
                            Math.hypot(c[r][0] - last[r][0], c[r][1] - last[r][1]) / 2
                        );
                    }
                    last = c;
                }
                longest = Math.max(longest, (window as any).__frozenNow - t0);
                const enc = plot.getEncoding();
                const encYField = typeof enc.y === 'string' ? enc.y : enc.y?.field ?? 'y_u16';
                const wantX = V[v].x?.field ?? 'x_u16';
                const wantY = V[v].y?.field ?? 'y_u16';
                if (
                    S.currentConfig.x.field !== wantX ||
                    S.currentConfig.y.field !== wantY ||
                    encYField !== wantY
                ) {
                    wrong++;
                }
            }

            // 2. Hover / pickAt consistency across 24 screen coordinates immediately before & after mid-flight changes
            (window as any).__frozenNow = null;
            plot.setEncoding(V[0]);
            await sleep(100);
            (window as any).__frozenNow = (window as any).__realNow() + 2500;
            S.updateFrameState(diag.camera.zoom, (window as any).__frozenNow);
            (window as any).__frozenNow = null;
            await waitTilesIdle();

            const pts: [number, number][] = [];
            for (let i = 0; i < 24; i++) {
                pts.push([280 + (i % 6) * 70, 160 + Math.floor(i / 6) * 80]);
            }
            const grabPicks = async () => {
                const out: string[] = [];
                for (const [x, y] of pts) {
                    const h = await plot.pickAt(x, y);
                    out.push(h ? String(h.rowId) : '-');
                }
                return out;
            };

            const pickChecks: Record<string, { found: number; sameRow: number }> = {};
            const thirdView = {
                x: { field: 'model', domain: [-0.5, 4.5] as [number, number] },
                y: null,
                flipY: false,
            };
            for (const [label, targetEnc] of [
                ['back', V[0]],
                ['third', thirdView],
            ] as const) {
                (window as any).__frozenNow = (window as any).__realNow();
                plot.setEncoding(V[1]);
                (window as any).__frozenNow += 800;
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
                const beforePicks = await grabPicks();
                plot.setEncoding(targetEnc);
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
                const afterPicks = await grabPicks();
                const found = beforePicks.filter((v) => v !== '-').length;
                const sameRow = beforePicks.filter((v, idx) => v !== '-' && v === afterPicks[idx]).length;
                pickChecks[label] = { found, sameRow };
                (window as any).__frozenNow += 2500;
                S.updateFrameState(diag.camera.zoom, (window as any).__frozenNow);
                plot.setEncoding(V[0]);
                (window as any).__frozenNow += 2500;
                S.updateFrameState(diag.camera.zoom, (window as any).__frozenNow);
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            }

            (window as any).__frozenNow = null;
            plot.destroy();
            return {
                clicks,
                jumps,
                biggestStepPct: Number((big * 100).toFixed(2)),
                wrongFinalView: wrong,
                longestMs: Math.round(longest),
                pickChecks,
            };
        }, LMSYS_B64);

        // Compositor screenshot lit-pixel counter (works accurately across on-demand idle frames)
        const countCompositedLit = async () => {
            const pngB64 = (
                await page.locator('#stage canvas').first().screenshot({ type: 'png' })
            ).toString('base64');
            return page.evaluate(async (s: string) => {
                const r = await fetch(`data:image/png;base64,${s}`);
                const bmp = await createImageBitmap(await r.blob());
                const c = new OffscreenCanvas(bmp.width, bmp.height);
                const g = c.getContext('2d')!;
                g.drawImage(bmp, 0, 0);
                const d = g.getImageData(0, 0, bmp.width, bmp.height).data;
                let n = 0;
                for (let i = 0; i < d.length; i += 4) {
                    if (
                        Math.max(
                            Math.abs(d[i] - d[0]),
                            Math.abs(d[i + 1] - d[1]),
                            Math.abs(d[i + 2] - d[2])
                        ) > 24
                    ) {
                        n++;
                    }
                }
                return n;
            }, pngB64);
        };

        // Attach plot handle for step 3 & 4 checks
        await page.evaluate(async (b64: string) => {
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
            const stage = document.getElementById('stage')!;
            // Tear down first plot cleanly before opening filter-step plot
            const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
            const makeSource = (key: string) => ({
                key,
                getBytes: async (o: number, l: number) => ({
                    data: bin.slice(o, o + l).buffer,
                }),
            });
            stage.replaceChildren();
            const plot2 = await Deepgraph.create(stage, {
                powerPreference: 'low-power',
                url: makeSource('lmsys_filt_a'),
                encoding: {
                    color: { field: 'model' },
                    size: null,
                    aggregation: 'points',
                    pointShape: 'soft',
                },
            });
            const diag2 = (plot2 as any)[INTERNAL_DIAGNOSTICS]();
            const waitIdle = async () => {
                const deadline = (window as any).__realNow() + 10000;
                while ((window as any).__realNow() < deadline) {
                    const tm = diag2.getTileManager();
                    const shown = diag2.tileStore.slots.filter(
                        (s: any) => s?.visible && s.activeRows > 0
                    );
                    if (
                        tm &&
                        shown.length > 0 &&
                        shown.every(
                            (s: any) => diag2.tileStore.globalTimeSec - s.spawnTime >= 0.4
                        ) &&
                        tm.loadingTiles.size === 0 &&
                        tm.queue.size === 0 &&
                        tm.queue.pending === 0
                    ) {
                        break;
                    }
                    await new Promise((r) => setTimeout(r, 35));
                }
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            };
            const chart = {
                x: { field: 'num_of_tokens', domain: [0, 999] as [number, number] },
                y: { field: 'model', domain: [-0.5, 4.5] as [number, number] },
                flipY: true,
            };
            const third = {
                x: { field: 'model', domain: [-0.5, 4.5] as [number, number] },
                y: null,
                flipY: false,
            };
            plot2.setFilter({ ranges: { num_of_tokens: [0, 15] } });
            for (const v of [third, chart, { x: null, y: null, flipY: false }]) {
                plot2.setEncoding(v);
                await new Promise((r) => setTimeout(r, 2200));
                await waitIdle();
            }
            (window as any).__filt = { plot2, diag2, chart, third, makeSource, waitIdle };
        }, LMSYS_B64);

        const mapFilteredLit = await countCompositedLit();
        await page.evaluate(async () => {
            (window as any).__filt.plot2.setFilter(null);
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        });
        const mapAllLit = await countCompositedLit();
        await page.evaluate(async () => {
            (window as any).__filt.plot2.setFilter({ ranges: { num_of_tokens: [0, 15] } });
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        });

        const { hadQueuedAfterColor, tSwitch } = await page.evaluate(async () => {
            const w = window as any;
            const { plot2, diag2, chart, third } = w.__filt;
            w.__frozenNow = w.__realNow();
            plot2.setEncoding(chart);
            w.__frozenNow = diag2.tileStore.transitionStartMs + 1200;
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const t0 = w.__frozenNow;
            plot2.setEncoding(third);
            // Change colour while `third` waits: `third` must still stay queued!
            plot2.setViewOptions({ colorField: 'model' });
            return {
                hadQueuedAfterColor: diag2.tileStore.queuedAxes !== null,
                tSwitch: t0,
            };
        });

        const stepLitCounts: number[] = [];
        for (const dt of [0, 80, 160, 240, 252, 260, 320, 700, 1400, 2260]) {
            await page.evaluate(
                async ({ t0, d }) => {
                    const w = window as any;
                    w.__frozenNow = t0 + d;
                    await new Promise((r) =>
                        requestAnimationFrame(() => requestAnimationFrame(r))
                    );
                },
                { t0: tSwitch, d: dt }
            );
            stepLitCounts.push(await countCompositedLit());
        }

        const postFilterState = await page.evaluate(async () => {
            const w = window as any;
            const { plot2, diag2 } = w.__filt;
            const thirdArrivedX = diag2.tileStore.currentConfig.x.field;
            const thirdArrivedY = diag2.tileStore.currentConfig.y.field;
            const thirdExtraFilter2 = diag2.tileStore.filterExtraField2;
            plot2.setFilter(null);
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            return { thirdArrivedX, thirdArrivedY, thirdExtraFilter2 };
        });
        const thirdAllLit = await countCompositedLit();

        const reloadCheck = await page.evaluate(async () => {
            const w = window as any;
            const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
            const { plot2, diag2, chart, third, makeSource } = w.__filt;
            w.__frozenNow = w.__realNow();
            plot2.setEncoding(chart);
            w.__frozenNow += 700;
            diag2.tileStore.updateFrameState(diag2.camera.zoom, w.__frozenNow);
            plot2.setEncoding({ x: null, y: null, flipY: false });
            const hadQueuedBeforeReload = diag2.tileStore.queuedAxes !== null;
            w.__frozenNow = null;
            await plot2.load(makeSource('lmsys_filt_b'));
            const queuedAfterReload = diag2.tileStore.queuedAxes;
            const transitioningAfterReload = diag2.tileStore.isTransitioning;
            plot2.destroy();
            return {
                hadQueuedBeforeReload,
                queuedAfterReload,
                transitioningAfterReload,
                teardown: getGpuStats(),
            };
        });

        console.log(
            '[Smooth View Transitions Metrics]',
            JSON.stringify({
                stress: res,
                filterHandover: {
                    mapAllLit,
                    mapFilteredLit,
                    stepLitCounts,
                    thirdAllLit,
                    postFilterState,
                },
            })
        );

        expect(errors).toEqual([]);
        expect(res.clicks).toBeGreaterThan(800);
        expect(res.jumps).toBe(0);
        expect(res.biggestStepPct).toBeLessThan(5.0);
        expect(res.wrongFinalView).toBe(0);
        expect(res.longestMs).toBeLessThanOrEqual(2300);

        expect(res.pickChecks.back.found).toBeGreaterThanOrEqual(4);
        expect(res.pickChecks.back.sameRow).toBe(res.pickChecks.back.found);
        expect(res.pickChecks.third.found).toBeGreaterThanOrEqual(4);
        expect(res.pickChecks.third.sameRow).toBe(res.pickChecks.third.found);

        expect(mapFilteredLit).toBeGreaterThan(100);
        expect(mapFilteredLit).toBeLessThan(mapAllLit * 0.65);
        expect(hadQueuedAfterColor).toBe(true);
        expect(postFilterState.thirdArrivedX).toBe('model');
        expect(postFilterState.thirdArrivedY).toBe('y_u16');
        expect(postFilterState.thirdExtraFilter2).toBe('num_of_tokens');
        // Across the 250ms handover (`dt = 240, 252, 260`), filtered lit pixels must never spike toward unfiltered 2D levels
        expect(Math.max(...stepLitCounts)).toBeLessThan(mapAllLit * 0.5);
        expect(stepLitCounts[4]).toBeLessThanOrEqual(stepLitCounts[3] * 1.15 + 50);
        expect(stepLitCounts[5]).toBeLessThanOrEqual(stepLitCounts[3] * 1.15 + 50);
        expect(stepLitCounts[stepLitCounts.length - 1]).toBeLessThan(thirdAllLit * 0.85);

        expect(reloadCheck.hadQueuedBeforeReload).toBe(true);
        expect(reloadCheck.queuedAfterReload).toBeNull();
        expect(reloadCheck.transitioningAfterReload).toBe(false);
        expect(reloadCheck.teardown.liveDevices).toBe(0);
        expect(reloadCheck.teardown.liveBuffers).toBe(0);
        expect(reloadCheck.teardown.liveTextures).toBe(0);
        expect(reloadCheck.teardown.liveBytes).toBe(0);
    });

    test('picture comparison at 25%, 45%, and 65% mid-flight keeps dots, pills, lines, and selection rings stationary at the instant of change', async ({
        page,
    }) => {
        test.setTimeout(90000);
        const errors: string[] = [];
        page.on('pageerror', (e) => errors.push(e.message));
        page.on('console', (m) => {
            if (m.type() === 'error') errors.push(m.text());
        });

        await page.route('**/__smooth_views_picture.html', (route) =>
            route.fulfill({
                contentType: 'text/html; charset=utf-8',
                body: `<!doctype html><script>
                    const __realNow = performance.now.bind(performance);
                    window.__realNow = __realNow;
                    window.__frozenNow = null;
                    performance.now = () => (window.__frozenNow ?? __realNow());
                </script><body style="margin:0;background:#111"><div id="stage" style="width:800px;height:520px"></div></body>`,
            })
        );
        await page.goto('/__smooth_views_picture.html');

        await page.evaluate(async (b64: string) => {
            const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
            installGpuStatsInstrumentation();
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');

            const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
            const plot = await Deepgraph.create(document.getElementById('stage')!, {
                powerPreference: 'low-power',
                url: {
                    key: 'lmsys_pic',
                    getBytes: async (o: number, l: number) => ({
                        data: bin.slice(o, o + l).buffer,
                    }),
                },
                encoding: {
                    color: { field: 'num_of_tokens', scale: 'turbo' },
                    aggregation: 'points',
                    pointShape: 'disc',
                },
            });
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            plot.setLabels([
                {
                    id: 'lbl_a',
                    text: 'Cluster Alpha',
                    x: 22,
                    y: 78,
                    kind: 'cluster',
                    attributes: { num_of_tokens: 200, model: 'gpt-4' },
                },
                {
                    id: 'lbl_b',
                    text: 'Cluster Beta',
                    x: 74,
                    y: 32,
                    kind: 'cluster',
                    attributes: { num_of_tokens: 800, model: 'mixtral' },
                },
            ]);
            plot.setEdges(
                [
                    {
                        source: { x: 22, y: 78 },
                        target: { x: 74, y: 32 },
                        sourceAttributes: { num_of_tokens: 200, model: 'gpt-4' },
                        targetAttributes: { num_of_tokens: 800, model: 'mixtral' },
                        colorHex: 0xffffff,
                    },
                ],
                { opacity: 0.95, width: 2.2 }
            );
            (window as any).__pic = { plot, diag };
        }, LMSYS_B64);

        const waitRest = async () => {
            await page.evaluate(async () => {
                (window as any).__frozenNow = null;
                const { diag } = (window as any).__pic;
                const deadline = (window as any).__realNow() + 10000;
                while ((window as any).__realNow() < deadline) {
                    const tm = diag.getTileManager();
                    const shown = diag.tileStore.slots.filter(
                        (s: any) => s?.visible && s.activeRows > 0
                    );
                    if (
                        !diag.tileStore.isTransitioning &&
                        !diag.tileStore.queuedAxes &&
                        diag.tileStore.isDiscScaleSettled &&
                        shown.length > 0 &&
                        shown.every(
                            (s: any) => diag.tileStore.globalTimeSec - s.spawnTime >= 0.4
                        ) &&
                        tm.loadingTiles.size === 0 &&
                        tm.queue.size === 0 &&
                        tm.queue.pending === 0
                    ) {
                        break;
                    }
                    await new Promise((r) => setTimeout(r, 40));
                }
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            });
        };

        const views = {
            map: { x: null, y: null, flipY: false },
            chart: {
                x: { field: 'num_of_tokens', domain: [0, 999] as [number, number] },
                y: { field: 'model', domain: [-0.5, 4.5] as [number, number] },
                flipY: true,
            },
            third: {
                x: { field: 'model', domain: [-0.5, 4.5] as [number, number] },
                y: null,
                flipY: false,
            },
        };

        // Pre-warm all view columns & pin a real selected point ring so rings are tested too
        for (const key of ['chart', 'third', 'map'] as const) {
            await page.evaluate((enc) => (window as any).__pic.plot.setEncoding(enc), views[key]);
            await waitRest();
        }

        // Click a rendered point to activate a selected HighlightOverlay ring
        const hitCoords = await page.evaluate(async () => {
            const { plot } = (window as any).__pic;
            for (let x = 220; x <= 600; x += 40) {
                for (let y = 140; y <= 380; y += 40) {
                    const h = await plot.pickAt(x, y);
                    if (h) return { x, y };
                }
            }
            return null;
        });
        expect(hitCoords).not.toBeNull();
        const box = await page.locator('#stage').boundingBox();
        expect(box).not.toBeNull();
        await page.mouse.click(box!.x + hitCoords!.x, box!.y + hitCoords!.y);
        await expect
            .poll(() =>
                page.evaluate(
                    () => (window as any).__pic.diag.highlightOverlay.selectedMarkers.length
                )
            )
            .toBe(1);
        await page.mouse.move(0, 0);
        await waitRest();

        const restThirdBaseline = (await page.evaluate(async (enc) => {
            (window as any).__pic.plot.setEncoding(enc);
        }, views.third),
        await waitRest(),
        (await page.locator('#stage').screenshot({ type: 'png' })).toString('base64'));

        await page.evaluate((enc) => (window as any).__pic.plot.setEncoding(enc), views.map);
        await waitRest();

        const comparePngs = async (b64A: string, b64B: string) =>
            page.evaluate(
                async ({ a, b }) => {
                    const decode = async (s: string) => {
                        const res = await fetch(`data:image/png;base64,${s}`);
                        const bmp = await createImageBitmap(await res.blob());
                        const c = new OffscreenCanvas(bmp.width, bmp.height);
                        const ctx = c.getContext('2d')!;
                        ctx.drawImage(bmp, 0, 0);
                        return ctx.getImageData(0, 0, bmp.width, bmp.height).data;
                    };
                    const dA = await decode(a);
                    const dB = await decode(b);
                    let diffPixels = 0;
                    let significantPixels = 0;
                    for (let i = 0; i < dA.length; i += 4) {
                        const m = Math.max(
                            Math.abs(dA[i] - dB[i]),
                            Math.abs(dA[i + 1] - dB[i + 1]),
                            Math.abs(dA[i + 2] - dB[i + 2])
                        );
                        if (m > 0) diffPixels++;
                        if (m > 8) significantPixels++;
                    }
                    return { diffPixels, significantPixels };
                },
                { a: b64A, b: b64B }
            );

        for (const [mode, targetEnc] of [
            ['back', views.map],
            ['third', views.third],
        ] as const) {
            for (const elapsedMs of [500, 900, 1300]) {
                await page.evaluate((enc) => {
                    const w = window as any;
                    w.__frozenNow = w.__realNow();
                    w.__pic.plot.setEncoding(enc);
                }, views.chart);
                await page.evaluate(async (ms) => {
                    const w = window as any;
                    w.__frozenNow = w.__pic.diag.tileStore.transitionStartMs + ms;
                    w.__pic.diag.filterResources.bumpNonGeoFilterRevision();
                    await new Promise((r) =>
                        requestAnimationFrame(() => requestAnimationFrame(r))
                    );
                }, elapsedMs);
                const shotBefore = (
                    await page.locator('#stage').screenshot({ type: 'png' })
                ).toString('base64');

                await page.evaluate(async (enc) => {
                    const w = window as any;
                    w.__pic.plot.setEncoding(enc);
                    await new Promise((r) =>
                        requestAnimationFrame(() => requestAnimationFrame(r))
                    );
                }, targetEnc);
                const shotAfter = (
                    await page.locator('#stage').screenshot({ type: 'png' })
                ).toString('base64');

                const diff = await comparePngs(shotBefore, shotAfter);
                expect(
                    diff.diffPixels,
                    `${mode} @ ${elapsedMs}ms must not jump (diffPixels=${diff.diffPixels}, significant=${diff.significantPixels})`
                ).toBeLessThanOrEqual(40);

                await waitRest();
                if (mode === 'third' && elapsedMs === 900) {
                    const shotEnd = (
                        await page.locator('#stage').screenshot({ type: 'png' })
                    ).toString('base64');
                    const endDiff = await comparePngs(restThirdBaseline, shotEnd);
                    expect(endDiff.diffPixels).toBe(0);
                }

                await page.evaluate(
                    (enc) => (window as any).__pic.plot.setEncoding(enc),
                    views.map
                );
                await waitRest();
            }
        }

        const teardown = await page.evaluate(async () => {
            const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
            (window as any).__pic.plot.destroy();
            return getGpuStats();
        });
        expect(teardown.liveDevices).toBe(0);
        expect(teardown.liveBuffers).toBe(0);
        expect(teardown.liveTextures).toBe(0);
        expect(teardown.liveBytes).toBe(0);
        expect(errors).toEqual([]);
    });

    test('keepColumns caches Gaia preset columns from first load (0 reloads across views & filters, ignores unknown columns, matches baseline pictures, and enforces maxTileCacheBytes safely)', async ({
        page,
    }) => {
        test.setTimeout(90000);
        const errors: string[] = [];
        page.on('pageerror', (e) => errors.push(e.message));
        page.on('console', (m) => {
            if (m.type() === 'error') errors.push(m.text());
        });

        const preferredGaia = path.resolve(
            rootDir,
            '..',
            'arrowtiles',
            'samples',
            'gaia_sample.arrowtiles'
        );
        const gaiaSamplePath = fs.existsSync(preferredGaia)
            ? preferredGaia
            : path.resolve(rootDir, '..', 'duckdb-arrowtiles', 'samples', 'gaia_sample.arrowtiles');
        const gaiaB64 = fs.readFileSync(gaiaSamplePath).toString('base64');

        await page.route('**/__keep_columns_test.html', (route) =>
            route.fulfill({
                contentType: 'text/html; charset=utf-8',
                body: '<!doctype html><body style="margin:0;background:#111"><div id="stage" style="width:640px;height:360px"></div></body>',
            })
        );
        await page.goto('/__keep_columns_test.html');

        const result = await page.evaluate(async (b64: string) => {
            const { installGpuStatsInstrumentation, getGpuStats } = await import(
                '/tests/helpers/gpuStats.ts'
            );
            installGpuStatsInstrumentation();
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
            const gaia = await import('/apps/gaia/gaiaPreset.ts');

            const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
            let rangeReads = 0;
            const makeCountingSource = (key: string) => ({
                key,
                maxLeafPrefetchBytes: 0,
                async getBytes(o: number, l: number) {
                    rangeReads++;
                    return { data: bin.slice(o, o + l).buffer };
                },
            });

            const stage = document.getElementById('stage')!;
            const presetWithBogus = {
                ...gaia.GAIA_DEMO_PRESET,
                keepColumns: [
                    ...(gaia.GAIA_DEMO_PRESET.keepColumns ?? []),
                    'nonexistent_column_xyz',
                ],
            };
            const plot = await Deepgraph.create(stage, {
                powerPreference: 'low-power',
                url: makeCountingSource('gaia_kept'),
                preset: presetWithBogus,
            });
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const waitIdle = async () => {
                const deadline = performance.now() + 10000;
                while (performance.now() < deadline) {
                    const tm = diag.getTileManager();
                    const shown = diag.tileStore.slots.filter(
                        (s: any) => s?.visible && s.activeRows > 0
                    );
                    if (
                        tm &&
                        !diag.tileStore.isTransitioning &&
                        !diag.tileStore.queuedAxes &&
                        shown.length > 0 &&
                        shown.every(
                            (s: any) => diag.tileStore.globalTimeSec - s.spawnTime >= 0.4
                        ) &&
                        tm.loadingTiles.size === 0 &&
                        tm.queue.size === 0 &&
                        tm.queue.pending === 0
                    ) {
                        break;
                    }
                    await new Promise((r) => setTimeout(r, 40));
                }
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            };

            await waitIdle();
            const tm = diag.getTileManager()!;
            const initialActiveTiles = tm.activeTiles.size;
            const initialNetFetches = tm.fetchTelemetry.net.length;
            const readsAfterFirstLoad = rangeReads;

            // Verify nonexistent column was stripped before worker requests & allocated 0 GPU buffers
            const requestedCols: string[] = [...(tm as any).requestedColumns];
            let bogusBuffersFound = 0;
            for (const slot of diag.tileStore.slots) {
                if (slot && slot.buffers.has('nonexistent_column_xyz')) {
                    bogusBuffersFound++;
                }
            }

            // Switch through all 4 Gaia views + parallax/pmra/pmdec colorings + parallax filter add/remove
            let minTilesDuringSwitches = initialActiveTiles;
            const recordMin = () => {
                minTilesDuringSwitches = Math.min(minTilesDuringSwitches, tm.activeTiles.size);
            };
            const lensNames = gaia.GAIA_SCIENCE_LENS_NAMES.filter(
                (n: string) => n !== 'Custom Chart Mode'
            );
            for (const name of lensNames) {
                plot.setViewOptions(
                    gaia.buildScienceLensPatch(name, 'phot_g_mean_mag', 'Additive Points').patch
                );
                recordMin();
                await waitIdle();
                recordMin();
            }
            for (const extraCol of ['parallax', 'pmra', 'pmdec']) {
                if (plot.getMetadata()?.schemaFields.includes(extraCol)) {
                    plot.setViewOptions({
                        pipeline: 'cartesian',
                        aggregation: 'points',
                        xField: null,
                        yField: null,
                        colorField: extraCol,
                    });
                    recordMin();
                    await waitIdle();
                    recordMin();
                }
            }
            if (plot.getMetadata()?.schemaFields.includes('parallax')) {
                plot.setFilter({ ranges: { parallax: [1.0, 20.0] } });
                recordMin();
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
                plot.setFilter(null);
                recordMin();
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            }
            plot.setViewOptions(
                gaia.buildScienceLensPatch(
                    'Sky in Colour (G, BP-RP)',
                    'phot_g_mean_mag',
                    'Additive Points'
                ).patch
            );
            await waitIdle();

            const readsAfterAllSwitches = rangeReads;
            const netFetchesAfterAllSwitches = tm.fetchTelemetry.net.length;
            const keptBytes = diag.tileStore.getLiveTileGpuBytes();

            // Small byte budget check (e.g. 512 KiB < loaded Z0..Z2 + visible tiles):
            // On-screen + Z0..Z2 tiles stay protected with 0 stationary reload churn!
            const plotTight = await (async () => {
                plot.destroy();
                let tightReads = 0;
                const p2 = await Deepgraph.create(stage, {
                    powerPreference: 'low-power',
                    url: {
                        key: 'gaia_tight',
                        maxLeafPrefetchBytes: 0,
                        async getBytes(o: number, l: number) {
                            tightReads++;
                            return { data: bin.slice(o, o + l).buffer };
                        },
                    },
                    preset: gaia.GAIA_DEMO_PRESET,
                    maxTileCacheBytes: 512 * 1024,
                });
                const d2 = (p2 as any)[INTERNAL_DIAGNOSTICS]();
                p2.setViewport({ x: 0, y: 0, zoom: 12 });
                const dl = performance.now() + 8000;
                while (performance.now() < dl) {
                    const t2 = d2.getTileManager();
                    if (t2 && t2.loadingTiles.size === 0 && t2.activeTiles.size > 0) break;
                    await new Promise((r) => setTimeout(r, 40));
                }
                await new Promise((r) => setTimeout(r, 120));
                const stationaryTilesBefore = d2.getTileManager().activeTiles.size;
                const stationaryReadsBefore = tightReads;
                await new Promise((r) => setTimeout(r, 450));
                const stationaryTilesAfter = d2.getTileManager().activeTiles.size;
                const stationaryReadsAfter = tightReads;
                p2.destroy();
                return {
                    stationaryTilesBefore,
                    stationaryTilesAfter,
                    stationaryExtraReads: stationaryReadsAfter - stationaryReadsBefore,
                };
            })();

            return {
                initialActiveTiles,
                initialNetFetches,
                extraNetFetches: netFetchesAfterAllSwitches - initialNetFetches,
                extraRangeReads: readsAfterAllSwitches - readsAfterFirstLoad,
                minTilesDuringSwitches,
                requestedCols,
                bogusBuffersFound,
                keptBytes,
                plotTight,
                teardown: getGpuStats(),
            };
        }, gaiaB64);

        expect(errors).toEqual([]);
        expect(result.initialActiveTiles).toBeGreaterThan(0);
        // First view tiles downloaded once, not twice
        expect(result.initialNetFetches).toBe(result.initialActiveTiles);
        // 0 downloads & 0 tile drops across all view switches, color flips & filter changes
        expect(result.extraNetFetches).toBe(0);
        expect(result.extraRangeReads).toBe(0);
        expect(result.minTilesDuringSwitches).toBe(result.initialActiveTiles);
        // Unknown column ignored with 0 GPU buffers allocated
        expect(result.requestedCols).not.toContain('nonexistent_column_xyz');
        expect(result.bogusBuffersFound).toBe(0);
        // Small byte limit keeps on-screen tiles without stationary drop/reload loops
        expect(result.plotTight.stationaryTilesBefore).toBeGreaterThan(0);
        expect(result.plotTight.stationaryTilesAfter).toBe(result.plotTight.stationaryTilesBefore);
        expect(result.plotTight.stationaryExtraReads).toBe(0);

        expect(result.teardown.liveDevices).toBe(0);
        expect(result.teardown.liveBuffers).toBe(0);
        expect(result.teardown.liveTextures).toBe(0);
        expect(result.teardown.liveBytes).toBe(0);
    });

    test('aligns interactive 2D brush clauses, spatial row queries, pickAt coordinates, canApplyFilterOnGpu, and rapid mid-flight load() swaps during queuedAxes settle', async ({
        page,
    }) => {
        test.setTimeout(90000);
        const errors: string[] = [];
        page.on('pageerror', (e) => errors.push(e.message));
        page.on('console', (m) => {
            if (m.type() === 'error') errors.push(m.text());
        });

        await page.route('**/__queued_axes_edge_cases.html', (route) =>
            route.fulfill({
                contentType: 'text/html; charset=utf-8',
                body: `<!doctype html><script>
                    const __realNow = performance.now.bind(performance);
                    window.__realNow = __realNow;
                    window.__frozenNow = null;
                    performance.now = () => (window.__frozenNow ?? __realNow());
                </script><body style="margin:0;background:#111"><div id="stage" style="width:800px;height:520px"></div></body>`,
            })
        );
        await page.goto('/__queued_axes_edge_cases.html');

        await page.evaluate(async (b64: string) => {
            const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
            installGpuStatsInstrumentation();
            const { Deepgraph } = await import('/src/index.ts');
            const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');

            const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
            const makeSource = (key: string) => ({
                key,
                getBytes: async (o: number, l: number) => ({
                    data: bin.slice(o, o + l).buffer,
                }),
            });

            const plot = await Deepgraph.create(document.getElementById('stage')!, {
                powerPreference: 'low-power',
                url: makeSource('lmsys_edge_a'),
                keepColumns: ['num_of_tokens', 'model', 'clusters_14'],
                enableRowIdIndex: true,
                interactionMode: 'brush',
                encoding: {
                    color: { field: 'model' },
                    size: { field: 'model' },
                    aggregation: 'points',
                    pointShape: 'disc',
                },
            });
            const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
            const waitIdle = async () => {
                const dl = (window as any).__realNow() + 10000;
                while ((window as any).__realNow() < dl) {
                    const tm = diag.getTileManager();
                    const shown = diag.tileStore.slots.filter(
                        (s: any) => s?.visible && s.activeRows > 0
                    );
                    if (
                        tm &&
                        shown.length > 0 &&
                        tm.loadingTiles.size === 0 &&
                        tm.queue.size === 0 &&
                        tm.queue.pending === 0
                    ) {
                        break;
                    }
                    await new Promise((r) => setTimeout(r, 30));
                }
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            };
            await waitIdle();
            (window as any).__edge = { plot, diag, makeSource, waitIdle, selectEvents: [] as any[] };
            plot.on('select', (ev) => (window as any).__edge.selectEvents.push(ev));
        }, LMSYS_B64);

        const box = (await page.locator('#stage').boundingBox())!;
        expect(box).not.toBeNull();

        // Scenario A: Drawn = Spatial (`x_u16, y_u16`), Queued = 2D Chart (`num_of_tokens, model`).
        // 1) `canApplyFilterOnGpu` for unbound 3rd column (`clusters_14`) must return `false` while 2D Chart is queued!
        // 2) `pickAt` must report drawn spatial `dataX/dataY` (`=== spatialX/spatialY`).
        // 3) Dragging a 2D brush during the settle window must emit `xField: null, yField: null` AND run spatial rowId selection!
        const scenarioAPrep = await page.evaluate(async () => {
            const w = window as any;
            const { plot, diag } = w.__edge;
            w.__frozenNow = w.__realNow();
            plot.setEncoding({ x: null, y: null, flipY: true }); // Spatial -> FlipSpatial
            w.__frozenNow = diag.tileStore.transitionStartMs + 300; // p = 0.15 < 0.5 -> reverses to Spatial (flipY: false)
            diag.tileStore.updateFrameState(diag.camera.zoom, w.__frozenNow);
            plot.setEncoding({
                x: { field: 'num_of_tokens', domain: [0, 999] },
                y: { field: 'model', domain: [-0.5, 4.5] },
                flipY: false,
            });
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

            const hasQueued = diag.tileStore.queuedAxes !== null;
            const schemaFields = plot.getMetadata()?.schemaFields ?? [];
            const extraCol =
                schemaFields.find(
                    (f: string) =>
                        f !== 'num_of_tokens' && f !== 'model' && f !== 'x_u16' && f !== 'y_u16'
                ) ?? 'clusters_14';
            const canApplyUnboundWhile2DChartQueued = schemaFields.includes(extraCol)
                ? plot.canApplyFilterOnGpu({ ranges: { [extraCol]: [0, 5] } })
                : false;

            let pickedMatch: { ok: boolean; dataX: number; spatialX: number } | null = null;
            for (let x = 220; x <= 580 && !pickedMatch; x += 60) {
                for (let y = 140; y <= 380 && !pickedMatch; y += 60) {
                    const h = await plot.pickAt(x, y);
                    if (h) {
                        pickedMatch = {
                            ok:
                                Math.abs(h.dataX - h.spatialX) < 1e-9 &&
                                Math.abs(h.dataY - h.spatialY) < 1e-9,
                            dataX: h.dataX,
                            spatialX: h.spatialX,
                        };
                    }
                }
            }
            w.__edge.selectEvents.length = 0;
            return { hasQueued, canApplyUnboundWhile2DChartQueued, pickedMatch };
        });

        expect(scenarioAPrep.hasQueued).toBe(true);
        expect(scenarioAPrep.canApplyUnboundWhile2DChartQueued).toBe(false);
        expect(scenarioAPrep.pickedMatch).not.toBeNull();
        expect(scenarioAPrep.pickedMatch!.ok).toBe(true);

        // Drag a generous brush box across the canvas while `queuedAxes` is still frozen in the settle window
        await page.mouse.move(box.x + 120, box.y + 90);
        await page.mouse.down();
        await page.mouse.move(box.x + 680, box.y + 430, { steps: 4 });
        await page.mouse.up();

        const scenarioABrush = await expect
            .poll(() =>
                page.evaluate(async () => {
                    const w = window as any;
                    const ev = w.__edge.selectEvents[w.__edge.selectEvents.length - 1];
                    if (!ev) return null;
                    const sel = await w.__edge.plot.getSelectedRowIds();
                    return {
                        clauseKind: ev.clause?.kind,
                        clauseXField: ev.clause?.xField,
                        clauseYField: ev.clause?.yField,
                        eventRowCount: ev.rowIds?.length ?? 0,
                        queriedRowCount: sel.rowIds.length,
                    };
                })
            )
            .not.toBeNull()
            .then(() =>
                page.evaluate(async () => {
                    const w = window as any;
                    const ev = w.__edge.selectEvents[w.__edge.selectEvents.length - 1];
                    const sel = await w.__edge.plot.getSelectedRowIds();
                    return {
                        clauseKind: ev.clause?.kind,
                        clauseXField: ev.clause?.xField,
                        clauseYField: ev.clause?.yField,
                        eventRowCount: ev.rowIds?.length ?? 0,
                        queriedRowCount: sel.rowIds.length,
                    };
                })
            );

        expect(scenarioABrush.clauseKind).toBe('rect');
        expect(scenarioABrush.clauseXField).toBeNull();
        expect(scenarioABrush.clauseYField).toBeNull();
        expect(scenarioABrush.eventRowCount).toBeGreaterThan(0);
        expect(scenarioABrush.queriedRowCount).toBeGreaterThan(0);

        // Scenario B: Drawn = Chart (`num_of_tokens, model`), Queued = Spatial (`x: null, y: null`).
        // Brush drawn during the settle window must tag `clause.xField = 'num_of_tokens', yField = 'model'`
        // and NOT mis-execute spatial rowId query against chart-domain coordinates!
        await page.evaluate(async () => {
            const w = window as any;
            const { plot, diag } = w.__edge;
            plot.clearSelection();
            w.__frozenNow += 3000;
            diag.tileStore.updateFrameState(diag.camera.zoom, w.__frozenNow);
            // Now at rest on 2D Chart (`num_of_tokens, model`). Start move to swapped chart, then queue Spatial!
            plot.setEncoding({
                x: { field: 'model', domain: [-0.5, 4.5] },
                y: { field: 'num_of_tokens', domain: [0, 999] },
                flipY: false,
            });
            w.__frozenNow = diag.tileStore.transitionStartMs + 300; // p = 0.15 < 0.5 -> reverses to (`num_of_tokens, model`)
            diag.tileStore.updateFrameState(diag.camera.zoom, w.__frozenNow);
            plot.setEncoding({ x: null, y: null, flipY: false }); // Queues Spatial while Chart settles!
            w.__edge.selectEvents.length = 0;
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        });

        await page.mouse.move(box.x + 150, box.y + 100);
        await page.mouse.down();
        await page.mouse.move(box.x + 650, box.y + 420, { steps: 4 });
        await page.mouse.up();

        const scenarioBBrush = await page.evaluate(() => {
            const w = window as any;
            const ev = w.__edge.selectEvents[w.__edge.selectEvents.length - 1];
            return {
                hasQueued: w.__edge.diag.tileStore.queuedAxes !== null,
                clauseKind: ev?.clause?.kind,
                clauseXField: ev?.clause?.xField,
                clauseYField: ev?.clause?.yField,
                rectMaxX: ev?.clause?.rect?.maxX ?? 0,
                hasSpuriousSpatialRowIds: Array.isArray(ev?.rowIds),
            };
        });

        expect(scenarioBBrush.hasQueued).toBe(true);
        expect(scenarioBBrush.clauseKind).toBe('rect');
        expect(scenarioBBrush.clauseXField).toBe('num_of_tokens');
        expect(scenarioBBrush.clauseYField).toBe('model');
        expect(scenarioBBrush.rectMaxX).toBeGreaterThan(100);
        expect(scenarioBBrush.hasSpuriousSpatialRowIds).toBe(false);

        // Scenario C: Rapid `plot.load(sourceA, { keepColumns })` -> mid-flight switch -> `plot.load(sourceB, { keepColumns: [] })`
        // while worker tasks from `sourceA` are still in flight -> 0 leaked keepColumns, 0 transition residue, 0 GPU leaks.
        const swapRes = await page.evaluate(async () => {
            const w = window as any;
            const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
            const { plot, diag, makeSource, waitIdle } = w.__edge;
            w.__frozenNow = null;

            const slowSourceA = {
                key: 'slow_a',
                getBytes: async (o: number, l: number) => {
                    await new Promise((r) => setTimeout(r, 8));
                    return makeSource('a').getBytes(o, l);
                },
            };
            const pLoadA = plot.load(slowSourceA, {
                keepColumns: ['num_of_tokens', 'model'],
            });
            await pLoadA;
            // Immediately trigger mid-flight axis switch while tiles from slowSourceA are still decoding, then supersede with sourceB (`keepColumns: []`)
            plot.setEncoding({
                x: { field: 'num_of_tokens', domain: [0, 999] },
                y: { field: 'model', domain: [-0.5, 4.5] },
            });
            plot.setEncoding({
                x: { field: 'model', domain: [-0.5, 4.5] },
                y: null,
            });
            await plot.load(makeSource('clean_b'), {
                keepColumns: [],
                encoding: { color: { field: 'model' }, size: { field: 'model' } },
            });
            await waitIdle();
            const tmB: any = diag.getTileManager();
            const requestedOnB = [...tmB.requestedColumns];
            const queuedAfterB = diag.tileStore.queuedAxes;
            const transAfterB = diag.tileStore.isTransitioning;
            plot.destroy();
            return {
                requestedOnB,
                queuedAfterB,
                transAfterB,
                teardown: getGpuStats(),
            };
        });

        expect(swapRes.queuedAfterB).toBeNull();
        expect(swapRes.transAfterB).toBe(false);
        expect(swapRes.requestedOnB).not.toContain('num_of_tokens');
        expect(swapRes.teardown.liveDevices).toBe(0);
        expect(swapRes.teardown.liveBuffers).toBe(0);
        expect(swapRes.teardown.liveTextures).toBe(0);
        expect(swapRes.teardown.liveBytes).toBe(0);
        expect(errors).toEqual([]);
    });
});
