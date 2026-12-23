import { test, expect } from '@playwright/test';

test('draws nothing while idle, and redraws after a change or resize', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.route('**/__idle.html', (route) =>
        route.fulfill({
            contentType: 'text/html; charset=utf-8',
            body: '<!doctype html><body style="margin:0"><div id="stage" style="width:480px;height:270px"></div></body>',
        })
    );
    await page.goto('/__idle.html');
    await page.evaluate(async () => {
        const w = window as any;
        w.draws = 0;
        const begin = GPUCommandEncoder.prototype.beginComputePass;
        GPUCommandEncoder.prototype.beginComputePass = function (d) {
            if (/Splat/.test(d?.label ?? '')) w.draws++;
            return begin.call(this, d);
        };
        const { Deepgraph } = await import('/src/index.ts');
        w.plot = await Deepgraph.create(document.getElementById('stage')!, {
            url: '/samples/gaia_sample.arrowtiles',
            powerPreference: 'low-power',
        });
    });
    const drawsDuring = (ms: number) =>
        page.evaluate(async (t) => {
            const before = (window as any).draws;
            await new Promise((r) => setTimeout(r, t));
            return (window as any).draws - before;
        }, ms);

    await expect.poll(() => page.evaluate(() => (window as any).draws)).toBeGreaterThan(0);
    await expect.poll(() => drawsDuring(700), { timeout: 15000 }).toBe(0);

    const zoomed = await page.evaluate(async () => {
        const w = window as any;
        const before = w.draws;
        w.plot.setViewport({ zoom: w.plot.getViewport().zoom * 1.05 });
        await new Promise((r) => setTimeout(r, 300));
        return w.draws - before;
    });
    expect(zoomed).toBeGreaterThan(0);
    await expect.poll(() => drawsDuring(700), { timeout: 15000 }).toBe(0);

    // Resizing clears the canvas, so an idle view must be drawn again
    const resized = await page.evaluate(async () => {
        const w = window as any;
        const before = w.draws;
        document.getElementById('stage')!.style.width = '640px';
        await new Promise((r) => setTimeout(r, 500));
        return w.draws - before;
    });
    expect(resized).toBeGreaterThan(0);
    const canvas = page.locator('#stage canvas').first();
    expect((await canvas.screenshot()).length).toBeGreaterThan(20000);
    expect(errors).toEqual([]);
});
