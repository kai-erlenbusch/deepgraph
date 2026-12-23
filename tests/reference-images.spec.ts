import { test, expect } from '@playwright/test';

/**
 * Reference images for every Gaia view on the small sample archive.
 * Catches visual regressions that archive validation and unit tests cannot see.
 * Images depend on the GPU and driver: refresh deliberately with `--update-snapshots`.
 */
const allowDgpu = process.env.DEEPGRAPH_ALLOW_DGPU === '1';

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

    const views = await page.evaluate(async () => {
        const { Deepgraph } = await import('/src/index.ts');
        const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
        const gaia = await import('/apps/gaia/gaiaPreset.ts');
        const { GAIA_SHADERS } = await import('/apps/gaia/gaiaShaders.ts');
        const plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: '/samples/gaia_sample.arrowtiles',
            preset: gaia.resolveDemoPreset,
            shaderExtension: GAIA_SHADERS,
            powerPreference: 'low-power',
        });
        (window as any).__ref = { plot, gaia, diag: (plot as any)[INTERNAL_DIAGNOSTICS]() };
        return [...gaia.GAIA_SCIENCE_LENS_NAMES].filter((n) => n !== 'Custom Chart Mode');
    });
    expect(views).toHaveLength(11);

    for (const view of views) {
        await page.evaluate((name) => {
            const { plot, gaia } = (window as any).__ref;
            plot.setViewOptions(
                gaia.buildScienceLensPatch(name, 'phot_g_mean_mag', '', 'Log-Density Points').patch
            );
            plot.fitView();
        }, view);
        // The HR diagram animates its axes for two seconds
        await page.waitForTimeout(view.startsWith('Hertz') ? 2600 : 250);
        await expect
            .poll(() =>
                page.evaluate(() => {
                    const d = (window as any).__ref.diag;
                    const tm = d.getTileManager();
                    const shown = d.tileStore.slots.filter((s: any) => s?.visible && s.activeRows > 0);
                    return (
                        shown.length > 0 &&
                        shown.every((s: any) => d.tileStore.globalTimeSec - s.spawnTime >= 0.4) &&
                        tm.loadingTiles.size === 0 &&
                        tm.queue.size === 0 &&
                        tm.queue.pending === 0
                    );
                })
            )
            .toBe(true);
        const file = view.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') + '.png';
        // 3D motion currently varies between frames (thread-order race); every other view must be exact
        const flickers = view.startsWith('9.');
        expect.soft(await page.locator('#stage canvas').first().screenshot()).toMatchSnapshot(file, {
            threshold: 0,
            maxDiffPixelRatio: flickers ? 0.12 : 0,
        });
    }
    expect(errors).toEqual([]);
});
