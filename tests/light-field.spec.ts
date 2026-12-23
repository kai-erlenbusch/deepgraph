import { test, expect } from '@playwright/test';

const LIGHT = '/samples/gaia_sample.light.pmtiles';

test('light file: draws, holds still, survives view changes, and is freed', async ({ page }) => {
    const errors: string[] = [];
    const warnings: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => {
        if (m.type() === 'error') errors.push(m.text());
        if (m.type() === 'warning') warnings.push(m.text());
    });
    await page.route('**/__light.html', (route) =>
        route.fulfill({
            contentType: 'text/html; charset=utf-8',
            body: '<!doctype html><body style="margin:0"><div id="stage" style="width:480px;height:270px"></div></body>',
        })
    );
    await page.goto('/__light.html');
    const probe = await page.request.get(LIGHT, { headers: { Range: 'bytes=0-6' } });
    test.skip(
        (await probe.body()).toString('latin1').slice(0, 7) !== 'PMTiles',
        'build it with arrowtiles/scripts/build_light.py'
    );

    await page.evaluate(async (light) => {
        const w = window as any;
        const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
        installGpuStatsInstrumentation();
        const { Deepgraph } = await import('/src/index.ts');
        const { resolveDemoPreset } = await import('/apps/gaia/gaiaPreset.ts');
        const { GAIA_SHADERS } = await import('/apps/gaia/gaiaShaders.ts');
        w.plot = await Deepgraph.create(document.getElementById('stage')!, {
            powerPreference: 'low-power',
            shaderExtension: GAIA_SHADERS,
        });
        w.open = (l?: string) =>
            w.plot.load('/samples/gaia_sample.arrowtiles', { preset: resolveDemoPreset, light: l });
        await w.open(light);
    }, LIGHT);

    const field = () =>
        page.evaluate(() => {
            const r = (window as any).plot.computeRasterizer;
            return r.lightField ? { loading: r.lightField.isLoading, fading: r.lightField.isFading } : null;
        });
    const canvas = page.locator('#stage canvas').first();
    const settled = async () => {
        await page.waitForTimeout(700);
        await expect.poll(field, { timeout: 15000 }).toEqual({ loading: false, fading: false });
        await page.waitForTimeout(300);
        return canvas.screenshot();
    };
    const first = await settled();
    expect(first.length).toBeGreaterThan(20000);
    await page.evaluate(() => (window as any).plot.renderLoop.markDirty());
    await page.waitForTimeout(200);
    expect((await canvas.screenshot()).equals(first)).toBe(true);

    // Filters: hidden, dimmed and removed again
    for (const unselectedOpacity of [0, 0.3]) {
        await page.evaluate(
            (o) =>
                (window as any).plot.setFilter({ ranges: { bp_rp: [-1, 0.8] }, unselectedOpacity: o }),
            unselectedOpacity
        );
        await page.waitForTimeout(300);
        expect((await canvas.screenshot()).equals(first)).toBe(false);
    }
    await page.evaluate(() => (window as any).plot.setFilter(null));
    expect((await settled()).equals(first)).toBe(true);
    expect(errors).toEqual([]);

    // A missing light file falls back to the plain sky, with a warning
    await page.evaluate(() => (window as any).open('/samples/missing.light.pmtiles'));
    await page.waitForTimeout(500);
    expect(await field()).toBeNull();
    expect(warnings.some((w) => w.includes('without the light file'))).toBe(true);

    const left = await page.evaluate(async (light) => {
        const w = window as any;
        await w.open(light);
        await new Promise((r) => setTimeout(r, 500));
        w.plot.destroy();
        await new Promise((r) => setTimeout(r, 200));
        return w.__gpuStats ?? null;
    }, LIGHT);
    expect(left?.liveBytes).toBe(0);
    expect(left?.liveDevices).toBe(0);
});
