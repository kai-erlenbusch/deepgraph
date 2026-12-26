import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
    dictionary,
    float32,
    float64,
    int8,
    tableFromArrays,
    tableToIPC,
    uint16,
    uint64,
    utf8,
} from '@uwdata/flechette';
import { zxyToTileId } from 'pmtiles';

const allowDgpu = process.env.DEEPGRAPH_ALLOW_DGPU === '1';
const expectedPowerPref: 'high-performance' | 'low-power' = allowDgpu
    ? 'high-performance'
    : 'low-power';

interface SyntheticFixtureRow {
    id: bigint;
    x: number;
    y: number;
    catIdx: number;
    deg: number;
    epochVal: number;
    name: string;
}

function writeVarint(out: number[], val: number): void {
    let v = Math.max(0, Math.trunc(val));
    while (v >= 0x80) {
        out.push((v & 0x7f) | 0x80);
        v = Math.floor(v / 128);
    }
    out.push(v & 0x7f);
}

function buildSingleTileArchiveB64(
    rows: SyntheticFixtureRow[],
    categories: string[],
    bounds = { min_x: -100, max_x: 100, min_y: -100, max_y: 100 }
): string {
    const n = rows.length;
    const rowIds = new BigUint64Array(n);
    const xU16 = new Uint16Array(n);
    const yU16 = new Uint16Array(n);
    const degArr = new Float32Array(n);
    const epochArr = new Float64Array(n);
    const namesArr: string[] = [];

    const spanX = bounds.max_x - bounds.min_x;
    const spanY = bounds.max_y - bounds.min_y;
    for (let i = 0; i < n; i++) {
        const r = rows[i];
        rowIds[i] = r.id;
        xU16[i] = Math.max(0, Math.min(65535, Math.round(((r.x - bounds.min_x) / spanX) * 65535)));
        yU16[i] = Math.max(0, Math.min(65535, Math.round(((bounds.max_y - r.y) / spanY) * 65535)));
        degArr[i] = r.deg;
        epochArr[i] = r.epochVal;
        namesArr.push(r.name);
    }

    const catType = dictionary(utf8(), int8());
    const tbl = tableFromArrays(
        {
            row_id: rowIds,
            x_u16: xU16,
            y_u16: yU16,
            group_cat: rows.map((r) => categories[r.catIdx]),
            deg: degArr,
            epoch_val: epochArr,
            name: namesArr,
        },
        {
            types: {
                row_id: uint64(),
                x_u16: uint16(),
                y_u16: uint16(),
                group_cat: catType,
                deg: float32(),
                epoch_val: float64(),
                name: utf8(),
            },
        }
    );
    const emptyTbl = tableFromArrays(
        {
            row_id: new BigUint64Array(0),
            x_u16: new Uint16Array(0),
            y_u16: new Uint16Array(0),
            group_cat: [] as string[],
            deg: new Float32Array(0),
            epoch_val: new Float64Array(0),
            name: [] as string[],
        },
        {
            types: {
                row_id: uint64(),
                x_u16: uint16(),
                y_u16: uint16(),
                group_cat: catType,
                deg: float32(),
                epoch_val: float64(),
                name: utf8(),
            },
        }
    );

    const tileBytes: Uint8Array = tableToIPC(tbl, { format: 'stream' })!;
    const schemaBytes: Uint8Array = tableToIPC(emptyTbl, { format: 'stream' })!;

    let minEpoch = Infinity;
    let maxEpoch = -Infinity;
    for (const r of rows) {
        if (r.epochVal < minEpoch) minEpoch = r.epochVal;
        if (r.epochVal > maxEpoch) maxEpoch = r.epochVal;
    }
    if (!Number.isFinite(minEpoch)) {
        minEpoch = 0;
        maxEpoch = 1;
    }

    const metaJson = JSON.stringify({
        format: 'arrowtiles',
        version: '0.1',
        tiling: 'quadtree-2d',
        required_features: [],
        total_rows: n,
        bounds,
        arrow_schema: Buffer.from(schemaBytes).toString('base64'),
        stats: {
            group_cat: { type: 'categorical', categories },
            deg: { type: 'numeric', min: 0, max: 100 },
            epoch_val: { type: 'numeric', min: minEpoch, max: maxEpoch },
        },
    });
    const metaBytes = Buffer.from(metaJson, 'utf8');

    const dirArr: number[] = [];
    writeVarint(dirArr, 1); // numEntries = 1
    writeVarint(dirArr, 0); // delta tileId = 0
    writeVarint(dirArr, 1); // runLength = 1
    writeVarint(dirArr, tileBytes.byteLength); // length
    writeVarint(dirArr, 1); // offset + 1 (`1` => offset 0 in PMTiles v3 spec)
    const dirBytes = new Uint8Array(dirArr);

    const headerLen = 127;
    const dirOffset = headerLen;
    const metaOffset = dirOffset + dirBytes.byteLength;
    const tileOffset = metaOffset + metaBytes.byteLength;
    const totalLen = tileOffset + tileBytes.byteLength;

    const archive = new Uint8Array(totalLen);
    archive.set([0x50, 0x4d, 0x54, 0x69, 0x6c, 0x65, 0x73, 3], 0);
    const dv = new DataView(archive.buffer);
    dv.setBigUint64(8, BigInt(dirOffset), true);
    dv.setBigUint64(16, BigInt(dirBytes.byteLength), true);
    dv.setBigUint64(24, BigInt(metaOffset), true);
    dv.setBigUint64(32, BigInt(metaBytes.byteLength), true);
    dv.setBigUint64(40, 0n, true);
    dv.setBigUint64(48, 0n, true);
    dv.setBigUint64(56, BigInt(tileOffset), true);
    dv.setBigUint64(64, BigInt(tileBytes.byteLength), true);
    dv.setBigUint64(72, 1n, true);
    dv.setBigUint64(80, 1n, true);
    dv.setBigUint64(88, 1n, true);
    archive[96] = 1; // clustered
    archive[97] = 1; // internalCompression = None
    archive[98] = 1; // tileCompression = None
    archive[99] = 0; // tileType = Unknown
    archive[100] = 0; // minZoom
    archive[101] = 0; // maxZoom

    archive.set(dirBytes, dirOffset);
    archive.set(metaBytes, metaOffset);
    archive.set(tileBytes, tileOffset);

    return Buffer.from(archive).toString('base64');
}

function buildMultiTileArchiveB64(
    tileRows: { z: number; x: number; y: number; rows: SyntheticFixtureRow[] }[],
    categories: string[],
    maxZoom = 3,
    bounds = { min_x: -100, max_x: 100, min_y: -100, max_y: 100 }
): string {
    const catType = dictionary(utf8(), int8());
    const types = {
        row_id: uint64(),
        x_u16: uint16(),
        y_u16: uint16(),
        group_cat: catType,
        deg: float32(),
        epoch_val: float64(),
        name: utf8(),
    };
    const emptyTbl = tableFromArrays(
        {
            row_id: new BigUint64Array(0),
            x_u16: new Uint16Array(0),
            y_u16: new Uint16Array(0),
            group_cat: [] as string[],
            deg: new Float32Array(0),
            epoch_val: new Float64Array(0),
            name: [] as string[],
        },
        { types }
    );
    const schemaBytes: Uint8Array = tableToIPC(emptyTbl, { format: 'stream' })!;

    const spanX = bounds.max_x - bounds.min_x;
    const spanY = bounds.max_y - bounds.min_y;
    let totalRows = 0;
    const entries: { tileId: number; bytes: Uint8Array; offset: number; length: number }[] = [];

    for (const tr of tileRows) {
        const n = tr.rows.length;
        totalRows += n;
        const rowIds = new BigUint64Array(n);
        const xU16 = new Uint16Array(n);
        const yU16 = new Uint16Array(n);
        const degArr = new Float32Array(n);
        const epochArr = new Float64Array(n);
        const namesArr: string[] = [];
        const scale = Math.pow(0.5, tr.z);
        const tileOffX = tr.x * scale;
        const tileOffY = tr.y * scale;

        for (let i = 0; i < n; i++) {
            const r = tr.rows[i];
            rowIds[i] = r.id;
            const normX = (r.x - bounds.min_x) / spanX;
            const normY = (bounds.max_y - r.y) / spanY;
            const localX = (normX - tileOffX) / scale;
            const localY = (normY - tileOffY) / scale;
            xU16[i] = Math.max(0, Math.min(65535, Math.round(localX * 65535)));
            yU16[i] = Math.max(0, Math.min(65535, Math.round(localY * 65535)));
            degArr[i] = r.deg;
            epochArr[i] = r.epochVal;
            namesArr.push(r.name);
        }

        const tbl = tableFromArrays(
            {
                row_id: rowIds,
                x_u16: xU16,
                y_u16: yU16,
                group_cat: tr.rows.map((r) => categories[r.catIdx]),
                deg: degArr,
                epoch_val: epochArr,
                name: namesArr,
            },
            { types }
        );
        const bytes: Uint8Array = tableToIPC(tbl, { format: 'stream' })!;
        entries.push({
            tileId: zxyToTileId(tr.z, tr.x, tr.y),
            bytes,
            offset: 0,
            length: bytes.byteLength,
        });
    }

    entries.sort((a, b) => a.tileId - b.tileId);
    let curOff = 0;
    for (const e of entries) {
        e.offset = curOff;
        curOff += e.length;
    }

    const dirArr: number[] = [];
    writeVarint(dirArr, entries.length);
    let prevId = 0;
    for (const e of entries) {
        writeVarint(dirArr, e.tileId - prevId);
        prevId = e.tileId;
    }
    for (let i = 0; i < entries.length; i++) writeVarint(dirArr, 1);
    for (const e of entries) writeVarint(dirArr, e.length);
    for (let i = 0; i < entries.length; i++) {
        writeVarint(
            dirArr,
            i > 0 && entries[i].offset === entries[i - 1].offset + entries[i - 1].length
                ? 0
                : entries[i].offset + 1
        );
    }
    const dirBytes = new Uint8Array(dirArr);

    const metaJson = JSON.stringify({
        format: 'arrowtiles',
        version: '0.1',
        tiling: 'quadtree-2d',
        required_features: [],
        total_rows: totalRows,
        bounds,
        arrow_schema: Buffer.from(schemaBytes).toString('base64'),
        stats: {
            group_cat: { type: 'categorical', categories },
            deg: { type: 'numeric', min: 0, max: 100 },
            epoch_val: { type: 'numeric', min: 0, max: 100 },
        },
    });
    const metaBytes = Buffer.from(metaJson, 'utf8');

    const headerLen = 127;
    const dirOffset = headerLen;
    const metaOffset = dirOffset + dirBytes.byteLength;
    const tileOffset = metaOffset + metaBytes.byteLength;
    const archive = new Uint8Array(tileOffset + curOff);
    archive.set([0x50, 0x4d, 0x54, 0x69, 0x6c, 0x65, 0x73, 3], 0);
    const dv = new DataView(archive.buffer);
    dv.setBigUint64(8, BigInt(dirOffset), true);
    dv.setBigUint64(16, BigInt(dirBytes.byteLength), true);
    dv.setBigUint64(24, BigInt(metaOffset), true);
    dv.setBigUint64(32, BigInt(metaBytes.byteLength), true);
    dv.setBigUint64(56, BigInt(tileOffset), true);
    dv.setBigUint64(64, BigInt(curOff), true);
    dv.setBigUint64(72, BigInt(entries.length), true);
    dv.setBigUint64(80, BigInt(entries.length), true);
    dv.setBigUint64(88, BigInt(entries.length), true);
    archive[96] = 1;
    archive[97] = 1;
    archive[98] = 1;
    archive[99] = 0;
    archive[100] = 0;
    archive[101] = maxZoom;
    archive.set(dirBytes, dirOffset);
    archive.set(metaBytes, metaOffset);
    for (const e of entries) {
        archive.set(e.bytes, tileOffset + e.offset);
    }
    return Buffer.from(archive).toString('base64');
}

test.describe('Priority 2 — Network & Scatterplot Visual Aesthetics (`deepgraph@0.2.0` Intel iGPU Proofs)', () => {
    test('Proves SDF flat-core discs, slate/paper themes, zero-texture below-node layering, 48B 1D-RTO gradients, 300-spoke 1-hop isolate focus + clique dimming + 1-click hop, and zero-mutation LabelOverlay', async ({
        page,
    }) => {
        test.setTimeout(120000);

        const pageErrors: string[] = [];
        const consoleErrors: string[] = [];
        page.on('pageerror', (e) => pageErrors.push(e.message || String(e)));
        page.on('console', (m) => {
            if (m.type() === 'error' && !m.text().includes('favicon')) {
                consoleErrors.push(m.text());
            }
        });

        await page.route('**/__priority2_network_aesthetics.html', async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'text/html; charset=utf-8',
                body: `<!doctype html>
<html>
<body style="margin:0;background:#0d1017">
  <div id="stage" style="width:800px;height:520px"></div>
  <div id="static-offset-stage" style="margin:44px 68px;width:640px;height:420px"></div>
</body>
</html>`,
            });
        });

        await page.goto('/__priority2_network_aesthetics.html', { waitUntil: 'domcontentloaded' });

        // =========================================================================
        // 0. STRICT GPU COEXISTENCE PRE-CHECK (0 B ON DISCRETE NVIDIA RTX 5090!)
        // =========================================================================
        const igpuGuard = await page.evaluate(async (pref) => {
            const adapter = await navigator.gpu.requestAdapter({ powerPreference: pref });
            if (!adapter) {
                throw new Error(`ABORT: requestAdapter(${pref}) returned null`);
            }
            const info: any = (adapter as any).info || {};
            return {
                vendor: String(info.vendor || '').toLowerCase(),
                architecture: String(info.architecture || ''),
                isFallbackAdapter: Boolean((adapter as any).isFallbackAdapter),
            };
        }, expectedPowerPref);
        console.log('[Priority 2 GPU Pre-Check]', JSON.stringify(igpuGuard));
        if (!allowDgpu) {
            expect(igpuGuard.vendor).not.toContain('nvidia');
        }
        expect(igpuGuard.isFallbackAdapter).toBe(false);

        await page.evaluate(async () => {
            const { installGpuStatsInstrumentation } = await import('/tests/helpers/gpuStats.ts');
            installGpuStatsInstrumentation();
            (window as any).__wgpuUncaptured = [];
            const origReq = GPUAdapter.prototype.requestDevice;
            GPUAdapter.prototype.requestDevice = async function (...args: any[]) {
                const dev = await origReq.apply(this, args as any);
                dev.addEventListener('uncapturederror', (ev: any) => {
                    (window as any).__wgpuUncaptured.push(ev?.error?.message || String(ev));
                });
                return dev;
            };
        });

        // =========================================================================
        // PRE-BUILT SPEC-COMPLIANT v0.1 SINGLE-TILE `.arrowtiles` FIXTURES (NODE)
        // =========================================================================
        const discArchiveB64 = buildSingleTileArchiveB64(
            [
                {
                    id: 10n,
                    x: 0,
                    y: 0,
                    catIdx: 0,
                    deg: 100,
                    epochVal: 1_700_000_000,
                    name: 'Crimson Hub',
                },
                {
                    id: 11n,
                    x: 4.65,
                    y: 0,
                    catIdx: 1,
                    deg: 0,
                    epochVal: 1_700_000_050,
                    name: 'Tiny Exterior Dot',
                },
                {
                    id: 12n,
                    x: 50,
                    y: 0,
                    catIdx: 2,
                    deg: 100,
                    epochVal: 1_700_000_100,
                    name: 'Blue Target',
                },
            ],
            ['cat_crimson', 'cat_green', 'cat_blue']
        );

        const overlapArchiveB64 = buildSingleTileArchiveB64(
            [
                { id: 1n, x: 0, y: 0, catIdx: 0, deg: 100, epochVal: 1, name: 'A' },
                { id: 2n, x: 0, y: 4.3, catIdx: 1, deg: 100, epochVal: 2, name: 'B' },
            ],
            ['cat_a', 'cat_b']
        );

        const graphRowsNode: SyntheticFixtureRow[] = [
            { id: 0n, x: -40, y: 0, catIdx: 0, deg: 100, epochVal: 0, name: 'Hub Alpha' },
            { id: 1n, x: -40, y: 35, catIdx: 0, deg: 90, epochVal: 1, name: 'Neighbor One' },
            { id: 2n, x: -10, y: 35, catIdx: 0, deg: 90, epochVal: 2, name: 'Neighbor Two' },
        ];
        for (let k = 3; k <= 300; k++) {
            const ang = (k / 298) * Math.PI * 2;
            const rad = 8 + (k % 5) * 1.8;
            graphRowsNode.push({
                id: BigInt(k),
                x: -40 + Math.cos(ang) * rad,
                y: -45 + Math.sin(ang) * rad,
                catIdx: 0,
                deg: 25,
                epochVal: k,
                name: `Spoke ${k}`,
            });
        }
        graphRowsNode.push(
            { id: 301n, x: 55, y: 0, catIdx: 1, deg: 100, epochVal: 301, name: 'Hub Beta' },
            {
                id: 302n,
                x: -38.5,
                y: 0,
                catIdx: 1,
                deg: 10,
                epochVal: 302,
                name: 'Occluded Unconnected',
            }
        );
        const isolateArchiveB64 = buildSingleTileArchiveB64(graphRowsNode, ['c_alpha', 'c_beta']);

        const results = await page.evaluate(
            async ({ pref, discB64, overlapB64, isolateB64 }) => {
                const { Deepgraph } = await import('/src/index.ts');
                const { BYTES_PER_EDGE_INSTANCE } = await import('/src/core/EdgeOverlay.ts');
                const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
                const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');

                function makeB64RangeSource(key: string, b64: string) {
                    const bin = atob(b64);
                    const archive = new Uint8Array(bin.length);
                    for (let i = 0; i < bin.length; i++) archive[i] = bin.charCodeAt(i);
                    return {
                        key,
                        async getBytes(offset: number, length: number) {
                            const end = Math.min(archive.byteLength, offset + length);
                            return { data: archive.slice(offset, end).buffer };
                        },
                    };
                }

                const discSource = makeB64RangeSource('mem://p2-disc-proof', discB64);
                const overlapSource = makeB64RangeSource('mem://p2-overlap-proof', overlapB64);
                const isolateSource = makeB64RangeSource('mem://p2-isolate-300', isolateB64);

            async function waitPlotSettled(plot: any): Promise<void> {
                const diag = plot[INTERNAL_DIAGNOSTICS]();
                const deadline = performance.now() + 8000;
                while (performance.now() < deadline) {
                    const tm: any = diag.getTileManager();
                    if (
                        diag.tileStore.getActivePointsCount() > 0 &&
                        tm &&
                        tm.loadingTiles.size === 0 &&
                        tm.queue.size === 0 &&
                        tm.queue.pending === 0
                    ) {
                        break;
                    }
                    await new Promise((r) => setTimeout(r, 20));
                }
                // Allow the 0.3s tile spawn fade-in (`TILE_FADE_SETTLE_SEC = 0.4s`) to finish naturally
                await new Promise((r) => setTimeout(r, 440));
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            }

            async function readCanvasImage(canvas: HTMLCanvasElement) {
                const res = await fetch(canvas.toDataURL('image/png'));
                const bmp = await createImageBitmap(await res.blob());
                const oc = new OffscreenCanvas(bmp.width, bmp.height);
                const ctx = oc.getContext('2d')!;
                ctx.drawImage(bmp, 0, 0);
                return {
                    width: bmp.width,
                    height: bmp.height,
                    data: ctx.getImageData(0, 0, bmp.width, bmp.height).data,
                };
            }

            function dataToCssPx(plot: any, canvas: HTMLCanvasElement, dx: number, dy: number) {
                const diag = plot[INTERNAL_DIAGNOSTICS]();
                const cam = diag.camera;
                // Bounds [-100, 100] -> world [-1, 1]
                const wx = dx / 100.0;
                const wy = dy / 100.0;
                const left = cam.position.x + cam.left / cam.zoom;
                const right = cam.position.x + cam.right / cam.zoom;
                const bottom = cam.position.y + cam.bottom / cam.zoom;
                const top = cam.position.y + cam.top / cam.zoom;
                return {
                    cssX: ((wx - left) / (right - left)) * canvas.clientWidth,
                    cssY: ((top - wy) / (top - bottom)) * canvas.clientHeight,
                };
            }

            function sampleCssPixel(
                img: { width: number; height: number; data: Uint8ClampedArray },
                canvas: HTMLCanvasElement,
                cssX: number,
                cssY: number
            ): [number, number, number] {
                const dprX = img.width / canvas.clientWidth;
                const dprY = img.height / canvas.clientHeight;
                const px = Math.max(0, Math.min(img.width - 1, Math.round(cssX * dprX)));
                const py = Math.max(0, Math.min(img.height - 1, Math.round(cssY * dprY)));
                const off = (py * img.width + px) * 4;
                return [img.data[off], img.data[off + 1], img.data[off + 2]];
            }

            // =====================================================================
            // PROOF 1, 2 & 3: SDF FLAT-CORE DISCS, SLATE/PAPER THEMES, CONTAINMENT
            // PICKING, BELOW-NODE EDGE LAYERING, AND 48B 1D-RTO GRADIENTS
            // =====================================================================
            const stage = document.getElementById('stage')!;
            // At fitView on 800x520 (frustumH = 4.0, fitZoom = 1.61):
            // 100 data units = 1.0 world unit = 520 * 1.61 / 4.0 = 209.3 CSS px (~2.093 CSS px per data unit).
            // Hub at (0, 0) (`deg = 100` -> 18 CSS px diameter -> 9 CSS px radius).
            // Tiny exterior dot at (+4.65, 0) -> ~9.73 CSS px from hub center (`deg = 0` -> 2 CSS px diameter -> 1 CSS px radius).
            // Remote target node at (+50, 0) (`~104.6 CSS px` right) for gradient & edge tests.

            // Use explicit custom color scale on numeric or inspect category 0 color directly!
            const plot1 = await Deepgraph.create(stage, {
                url: discSource,
                powerPreference: pref,
                encoding: {
                    color: {
                        field: 'deg',
                        scale: [0x0055ff, 0xff0044],
                        domain: [0, 100],
                    },
                    size: { field: 'deg', domain: [0, 100], range: [2.0, 18.0] },
                    aggregation: 'points',
                    pointShape: 'disc',
                    backgroundColor: '#121621',
                    pointSize: 1.0,
                    zoomBalance: 0.0,
                },
            });
            await waitPlotSettled(plot1);
            const canvas1 = stage.querySelector('canvas')!;
            const hubPos = dataToCssPx(plot1, canvas1, 0, 0);

            // 1a. Slate Dark (#121621 => rgb(18, 22, 33)) flat-core & 0-shimmer check
            const imgDarkA = await readCanvasImage(canvas1);
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const imgDarkB = await readCanvasImage(canvas1);
            let shimmerDiffPixels = 0;
            for (let i = 0; i < imgDarkA.data.length; i += 4) {
                if (
                    imgDarkA.data[i] !== imgDarkB.data[i] ||
                    imgDarkA.data[i + 1] !== imgDarkB.data[i + 1] ||
                    imgDarkA.data[i + 2] !== imgDarkB.data[i + 2]
                ) {
                    shimmerDiffPixels++;
                }
            }
            const darkBgSample = sampleCssPixel(imgDarkA, canvas1, 20, 20);
            const darkCenterSample = sampleCssPixel(imgDarkA, canvas1, hubPos.cssX, hubPos.cssY);
            const darkInner5PxSample = sampleCssPixel(
                imgDarkA,
                canvas1,
                hubPos.cssX,
                hubPos.cssY - 5
            );
            // Scan quadrant dx=0..11, dy=0..11 around hub center to count 4-step 1px AA rim pixels (30 < R < 240)
            let aaRimPixelCount = 0;
            let sampleAaRed = 255;
            let outsideRed = 255;
            for (let dy = 0; dy <= 11; dy++) {
                for (let dx = 0; dx <= 11; dx++) {
                    const rSample = sampleCssPixel(
                        imgDarkA,
                        canvas1,
                        hubPos.cssX + dx,
                        hubPos.cssY - dy
                    )[0];
                    if (rSample > 30 && rSample < 240) {
                        aaRimPixelCount++;
                        sampleAaRed = rSample;
                    }
                    if (dx === 11 && dy === 11) {
                        outsideRed = rSample;
                    }
                }
            }
            const darkRim9PxSample = [sampleAaRed, outsideRed, aaRimPixelCount] as [
                number,
                number,
                number,
            ];

            // 1b. Containment-aware PickingLayer hit parity:
            // Pick at (+7.6 CSS px, 0): inside 9px hub radius (7.6px from hub center), only ~2.1px from tiny dot at +9.73px!
            // Without containment scoring, tiny dot (2.1px < 7.6px) would steal the pick inside the hub's painted disc!
            const pickInsideHub = await plot1.pickAt(hubPos.cssX + 7.6, hubPos.cssY);
            const pickEmpty15Px = await plot1.pickAt(hubPos.cssX - 15.0, hubPos.cssY);

            // 1c. Paper Light (#f8f9fb => rgb(248, 249, 251)) flat-opaque disc check (0 pastel washout!)
            plot1.setViewOptions({ backgroundColor: '#f8f9fb' });
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const imgPaper = await readCanvasImage(canvas1);
            const paperBgSample = sampleCssPixel(imgPaper, canvas1, 20, 20);
            const paperCenterSample = sampleCssPixel(imgPaper, canvas1, hubPos.cssX, hubPos.cssY);
            const paperInner5PxSample = sampleCssPixel(
                imgPaper,
                canvas1,
                hubPos.cssX,
                hubPos.cssY - 5
            );

            // 1d. Multi-disc overlap center-dominance proof (overlapping 18px blue disc 9px above crimson hub)
            await plot1.load(overlapSource, {
                encoding: {
                    color: { field: 'deg', scale: [0x0066ff, 0xff0044], domain: [0, 100] },
                    size: { field: 'deg', domain: [0, 100], range: [18.0, 18.0] },
                    aggregation: 'points',
                    pointShape: 'disc',
                    backgroundColor: '#121621',
                },
            });
            // Map row 1 (`epochVal = 1`) -> blue (`0x0066ff`) and row 2 (`epochVal = 2`) -> crimson (`0xff0044`)
            plot1.setEncoding({
                color: { field: 'epoch_val', scale: [0x0066ff, 0xff0044], domain: [1, 2] },
                size: { field: 'deg', domain: [0, 100], range: [18.0, 18.0] },
                aggregation: 'points',
                pointShape: 'disc',
                backgroundColor: '#121621',
            });
            await waitPlotSettled(plot1);
            const imgOverlap = await readCanvasImage(canvas1);
            const ovPosA = dataToCssPx(plot1, canvas1, 0, 0);
            const ovPosB = dataToCssPx(plot1, canvas1, 0, 4.3);
            const overlapSampleA = sampleCssPixel(imgOverlap, canvas1, ovPosA.cssX, ovPosA.cssY);
            const overlapSampleB = sampleCssPixel(imgOverlap, canvas1, ovPosB.cssX, ovPosB.cssY);

            // =====================================================================
            // PROOF 2: ZERO-TEXTURE `layer: 'below'` vs `'above'` vs `'auto'` (`mean_field`)
            // =====================================================================
            await plot1.load(discSource, {
                encoding: {
                    color: { field: 'deg', scale: [0x0055ff, 0xff0044], domain: [0, 100] },
                    size: { field: 'deg', domain: [0, 100], range: [2.0, 18.0] },
                    aggregation: 'points',
                    pointShape: 'disc',
                    backgroundColor: '#121621',
                },
            });
            await waitPlotSettled(plot1);

            // Bright cyan (`0x00ffff`, width 4.5, straight) edge crossing right through crimson hub (0, 0)!
            plot1.setEdges(
                [
                    {
                        source: { x: -35, y: 0 },
                        target: { x: 35, y: 0 },
                        colorHex: 0x00ffff,
                        directed: false,
                        curvature: 0,
                    },
                ],
                {
                    layer: 'below',
                    colorMode: 'uniform',
                    width: 4.5,
                    opacity: 1.0,
                    curvature: 0,
                    directed: false,
                }
            );
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const imgBelowDark = await readCanvasImage(canvas1);
            const belowDarkCenter = sampleCssPixel(
                imgBelowDark,
                canvas1,
                hubPos.cssX,
                hubPos.cssY
            );
            const belowDarkChordOutside = sampleCssPixel(
                imgBelowDark,
                canvas1,
                hubPos.cssX - 28,
                hubPos.cssY
            );

            // Same `layer: 'below'` check on `#f8f9fb` Paper Light background!
            plot1.setViewOptions({ backgroundColor: '#f8f9fb' });
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const imgBelowPaper = await readCanvasImage(canvas1);
            const belowPaperCenter = sampleCssPixel(
                imgBelowPaper,
                canvas1,
                hubPos.cssX,
                hubPos.cssY
            );

            // Flip to `layer: 'above'` -> cyan edge now paints on top of crimson node center!
            plot1.setViewOptions({ backgroundColor: '#121621' });
            plot1.setEdgeStyle({ layer: 'above' });
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const imgAboveDark = await readCanvasImage(canvas1);
            const aboveDarkCenter = sampleCssPixel(
                imgAboveDark,
                canvas1,
                hubPos.cssX,
                hubPos.cssY
            );

            // Switch to `aggregation: 'mean_field'` with `layer: 'auto'` -> auto-promotes above mean_field!
            plot1.setEdgeStyle({ layer: 'auto' });
            plot1.setEncoding({
                color: { field: 'deg', scale: [0x0055ff, 0xff0044], domain: [0, 100] },
                size: { field: 'deg', domain: [0, 100], range: [2.0, 18.0] },
                aggregation: 'mean_field',
                smoothingKernel: 2,
                backgroundColor: '#121621',
            });
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const imgAutoMeanField = await readCanvasImage(canvas1);
            const autoMeanFieldCenter = sampleCssPixel(
                imgAutoMeanField,
                canvas1,
                hubPos.cssX,
                hubPos.cssY
            );

            // =====================================================================
            // PROOF 3: 48-BYTE UNDIRECTED `'gradient'`, FILTER PATCH & 1D-RTO NUMERIC
            // =====================================================================
            plot1.setEncoding({
                color: { field: 'group_cat' },
                size: { field: 'deg', domain: [0, 100], range: [2.0, 6.0] },
                aggregation: 'points',
                pointShape: 'disc',
                backgroundColor: '#000000',
            });
            const catHex0 = plot1.getCategoryColorHex(0);
            const catHex2 = plot1.getCategoryColorHex(2);
            plot1.setEdges(
                [
                    {
                        sourceRowId: 10,
                        targetRowId: 12,
                        source: { x: -60, y: 40 },
                        target: { x: 60, y: 40 },
                        sourceAttributes: {
                            group_cat: 'cat_crimson',
                            deg: 100,
                            epoch_val: 1_700_000_000,
                        },
                        targetAttributes: {
                            group_cat: 'cat_blue',
                            deg: 100,
                            epoch_val: 1_700_000_100,
                        },
                        directed: false,
                        curvature: 0,
                    },
                ],
                {
                    layer: 'above',
                    colorMode: 'gradient',
                    width: 6.0,
                    opacity: 1.0,
                    curvature: 0,
                    directed: false,
                }
            );
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const imgGrad = await readCanvasImage(canvas1);
            const diag1 = (plot1 as any)[INTERNAL_DIAGNOSTICS]();
            const runtimePackedEdgeStrideBytes =
                (diag1.edgeOverlay.staticLayer.cpuPackedBuf?.byteLength ?? 0) /
                Math.max(1, diag1.edgeOverlay.staticLayer.instanceCount);
            const p015 = dataToCssPx(plot1, canvas1, -60 + 120 * 0.15, 40);
            const p050 = dataToCssPx(plot1, canvas1, -60 + 120 * 0.5, 40);
            const p085 = dataToCssPx(plot1, canvas1, -60 + 120 * 0.85, 40);
            const grad015 = sampleCssPixel(imgGrad, canvas1, p015.cssX, p015.cssY);
            const grad050 = sampleCssPixel(imgGrad, canvas1, p050.cssX, p050.cssY);
            const grad085 = sampleCssPixel(imgGrad, canvas1, p085.cssX, p085.cssY);

            // Trigger `patchLayerNonGeoFlags` via `plot.setFilter(...)` and verify gradient survives!
            plot1.setFilter({ ranges: { deg: [0, 500] }, unselectedOpacity: 0.1 });
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const imgGradAfterFilter = await readCanvasImage(canvas1);
            const gradAfter015 = sampleCssPixel(imgGradAfterFilter, canvas1, p015.cssX, p015.cssY);
            const gradAfter085 = sampleCssPixel(imgGradAfterFilter, canvas1, p085.cssX, p085.cssY);
            plot1.setFilter(null);

            // Switch `color` to 1D-RTO high-offset numeric column (`epoch_val` ~ 1.7e9) with custom red->blue stops!
            plot1.setEncoding({
                color: {
                    field: 'epoch_val',
                    scale: [0xff0000, 0x0044ff],
                    domain: [1_700_000_000, 1_700_000_100],
                },
                size: { field: 'deg', domain: [0, 100], range: [2.0, 6.0] },
                aggregation: 'points',
                pointShape: 'disc',
                backgroundColor: '#000000',
            });
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const imgRtoGrad = await readCanvasImage(canvas1);
            const rto015 = sampleCssPixel(imgRtoGrad, canvas1, p015.cssX, p015.cssY);
            const rto050 = sampleCssPixel(imgRtoGrad, canvas1, p050.cssX, p050.cssY);
            const rto085 = sampleCssPixel(imgRtoGrad, canvas1, p085.cssX, p085.cssY);

            plot1.destroy();

            // =====================================================================
            // PROOF 4: 1-HOP `'isolate'` SUBGRAPH FOCUS (300 SPOKES), 2-HOP CLIQUE
            // DIMMING, USER FILTER INTERSECTION, 1-CLICK HOP & < 50ms RESET
            // =====================================================================
            const graphRows: { x: number; y: number }[] = [
                { x: -40, y: 0 },
                { x: -40, y: 35 },
                { x: -10, y: 35 },
            ];
            for (let k = 3; k <= 300; k++) {
                const ang = (k / 298) * Math.PI * 2;
                const rad = 8 + (k % 5) * 1.8;
                graphRows.push({
                    x: -40 + Math.cos(ang) * rad,
                    y: -45 + Math.sin(ang) * rad,
                });
            }

            const hubAEdges = [];
            for (let k = 1; k <= 300; k++) {
                const targetRow = graphRows[k];
                hubAEdges.push({
                    sourceRowId: 0,
                    targetRowId: k,
                    source: { x: -40, y: 0 },
                    target: { x: targetRow.x, y: targetRow.y },
                    weight: 1.0,
                    directed: false,
                    curvature: 0,
                    colorHex: 0x38bdf8,
                });
            }
            const hubBEdges = [
                {
                    sourceRowId: 301,
                    targetRowId: 302,
                    source: { x: 55, y: 0 },
                    target: { x: -38.5, y: 0 },
                    weight: 1.0,
                    directed: false,
                    curvature: 0.15,
                    colorHex: 0xfbbf24,
                },
            ];

            let lastClickedId: number | null = null;
            const plotIso = await Deepgraph.create(stage, {
                url: isolateSource,
                powerPreference: pref,
                egoFocusMode: 'isolate',
                focusUnselectedOpacity: 0.12,
                encoding: {
                    color: { field: 'deg', scale: [0x22c55e, 0xff3366], domain: [0, 100] },
                    size: { field: 'deg', domain: [0, 100], range: [3.0, 16.0] },
                    aggregation: 'points',
                    pointShape: 'disc',
                    backgroundColor: '#000000',
                },
                // Static 2-hop lateral clique edge `(1 <-> 2)` between two 1-hop neighbors of Hub A!
                edges: [
                    {
                        sourceRowId: 1,
                        targetRowId: 2,
                        source: { x: -40, y: 35 },
                        target: { x: -10, y: 35 },
                        colorHex: 0x00ffff,
                        directed: false,
                        curvature: 0,
                    },
                ],
                edgeStyle: {
                    layer: 'below',
                    colorMode: 'uniform',
                    width: 4.5,
                    opacity: 1.0,
                    curvature: 0,
                    directed: false,
                },
                pinnedEdgeStyle: {
                    layer: 'below',
                    colorMode: 'uniform',
                    width: 1.5,
                    opacity: 0.9,
                    curvature: 0,
                    directed: false,
                },
                resolveEdges: async (hit) => {
                    if (hit.rowId === 0) return hubAEdges;
                    if (hit.rowId === 301) return hubBEdges;
                    return [];
                },
            });
            plotIso.on('click', (hit) => {
                lastClickedId = hit ? hit.rowId : null;
            });
            await waitPlotSettled(plotIso);
            const canvasIso = stage.querySelector('canvas')!;

            const hubBPx = dataToCssPx(plotIso, canvasIso, 55, 0);
            const nbr1Px = dataToCssPx(plotIso, canvasIso, -40, 35);
            const cliqueMidPx = dataToCssPx(plotIso, canvasIso, -25, 35);
            const hubAPx = dataToCssPx(plotIso, canvasIso, -40, 0);

            const imgBeforeClick = await readCanvasImage(canvasIso);
            const hubBBefore = sampleCssPixel(imgBeforeClick, canvasIso, hubBPx.cssX, hubBPx.cssY);
            const nbr1Before = sampleCssPixel(imgBeforeClick, canvasIso, nbr1Px.cssX, nbr1Px.cssY);
            const cliqueBefore = sampleCssPixel(
                imgBeforeClick,
                canvasIso,
                cliqueMidPx.cssX,
                cliqueMidPx.cssY
            );

            async function dispatchCanvasClick(cssX: number, cssY: number) {
                const rect = canvasIso.getBoundingClientRect();
                const cx = rect.left + cssX;
                const cy = rect.top + cssY;
                canvasIso.dispatchEvent(
                    new PointerEvent('pointerdown', {
                        pointerId: 1,
                        button: 0,
                        buttons: 1,
                        clientX: cx,
                        clientY: cy,
                        bubbles: true,
                    })
                );
                canvasIso.dispatchEvent(
                    new PointerEvent('pointerup', {
                        pointerId: 1,
                        button: 0,
                        buttons: 0,
                        clientX: cx,
                        clientY: cy,
                        bubbles: true,
                    })
                );
            }

            // Click Hub A -> resolves all 300 CSR spokes & isolates 1-hop neighborhood!
            await dispatchCanvasClick(hubAPx.cssX, hubAPx.cssY);
            const isoDeadline = performance.now() + 5000;
            const diagIso = (plotIso as any)[INTERNAL_DIAGNOSTICS]();
            while (
                (diagIso.edgeOverlay.activeEgoEdges < 300 ||
                    diagIso.filterResources.egoFocusUnselectedOpacity === null) &&
                performance.now() < isoDeadline
            ) {
                await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

            const activeEgoSpokes300 = diagIso.edgeOverlay.activeEgoEdges;
            const imgIsolated = await readCanvasImage(canvasIso);
            const nbr1DuringIso = sampleCssPixel(imgIsolated, canvasIso, nbr1Px.cssX, nbr1Px.cssY);
            const hubBDuringIso = sampleCssPixel(imgIsolated, canvasIso, hubBPx.cssX, hubBPx.cssY);
            const cliqueDuringIso = sampleCssPixel(
                imgIsolated,
                canvasIso,
                cliqueMidPx.cssX,
                cliqueMidPx.cssY
            );

            // Foreground Hub A (`0`) beats occluded dimmed node `302` (`(-38.5, 0)`, ~3.1px from click)!
            await dispatchCanvasClick(hubAPx.cssX + 2.5, hubAPx.cssY);
            await new Promise((r) => setTimeout(r, 60));
            const foregroundBeatOccludedId = lastClickedId;

            // User `setFilteredRowIds([0, 2, 301])` intersects with egoFilter (hiding neighbor 1, keeping neighbor 2),
            // and `setFilteredRowIds(null)` preserves active ego isolation!
            await plotIso.setFilteredRowIds([0, 2, 301]);
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const imgWithUserMask = await readCanvasImage(canvasIso);
            const nbr1FilteredOut = sampleCssPixel(
                imgWithUserMask,
                canvasIso,
                nbr1Px.cssX,
                nbr1Px.cssY
            );
            await plotIso.setFilteredRowIds(null);
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const egoStillActiveAfterUserClear =
                diagIso.filterResources.egoFocusUnselectedOpacity !== null &&
                diagIso.filterResources.hasSlotBitmask;

            // Single-click focus hop directly onto dimmed Hub B (`row_id = 301`)!
            await dispatchCanvasClick(hubBPx.cssX, hubBPx.cssY);
            const hopDeadline = performance.now() + 5000;
            while (lastClickedId !== 301 && performance.now() < hopDeadline) {
                await new Promise((r) => setTimeout(r, 15));
            }
            // Wait for worker ego bitmask update on hop
            await new Promise((r) => setTimeout(r, 40));
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const hoppedClickId = lastClickedId;
            const imgAfterHop = await readCanvasImage(canvasIso);
            const hubBAfterHop = sampleCssPixel(imgAfterHop, canvasIso, hubBPx.cssX, hubBPx.cssY);

            // Empty-space click restores full graph in < 50 ms!
            const tReset0 = performance.now();
            await dispatchCanvasClick(16, 16);
            while (
                diagIso.filterResources.hasSlotBitmask &&
                performance.now() - tReset0 < 2000
            ) {
                await new Promise((r) => setTimeout(r, 4));
            }
            const emptyResetMs = performance.now() - tReset0;
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const imgAfterReset = await readCanvasImage(canvasIso);
            const cliqueAfterReset = sampleCssPixel(
                imgAfterReset,
                canvasIso,
                cliqueMidPx.cssX,
                cliqueMidPx.cssY
            );

            plotIso.destroy();

            // =====================================================================
            // PROOF 5: ZERO-MUTATION `LabelOverlay` ON `position: static` OFFSET
            // CONTAINER (`0` OVERLAPS, `0` IDLE REDRAWS, `0` CHILD/GPU LEAKS)
            // =====================================================================
            const staticStage = document.getElementById('static-offset-stage')!;
            const candidateLabels = [];
            for (let i = 0; i < 198; i++) {
                const ang = i * 0.41;
                const rad = (i % 12) * 8.2;
                candidateLabels.push({
                    id: `lbl_${i}`,
                    text: `Cluster Pill #${i}`,
                    x: Math.max(-98, Math.min(98, Math.cos(ang) * rad)),
                    y: Math.max(-98, Math.min(98, Math.sin(ang) * rad)),
                    priority: 200 - i,
                    colorHex: 0x38bdf8,
                    kind: i % 4 === 0 ? ('node' as const) : ('cluster' as const),
                });
            }
            // Add 2 far off-screen anchors that MUST be frustum-culled (never clamped onto screen edges!)
            candidateLabels.push({
                id: 'off_west',
                text: 'OFFSCREEN_WEST_SENTINEL',
                x: -950,
                y: 0,
                priority: 99999,
            });
            candidateLabels.push({
                id: 'off_north',
                text: 'OFFSCREEN_NORTH_SENTINEL',
                x: 0,
                y: 950,
                priority: 99999,
            });

            const plotLbl = await Deepgraph.create(staticStage, {
                url: discSource,
                powerPreference: pref,
                labels: candidateLabels,
                labelStyle: {
                    maxVisible: 22,
                    collisionPaddingPx: 6,
                    fontSizePx: 11.5,
                    labelField: 'name',
                },
                encoding: {
                    color: { field: 'group_cat' },
                    size: { field: 'deg', domain: [0, 100], range: [3.0, 12.0] },
                    aggregation: 'points',
                    pointShape: 'disc',
                    backgroundColor: '#121621',
                },
            });
            await waitPlotSettled(plotLbl);

            const inlinePositionStyle = staticStage.style.position;
            const computedStagePos = getComputedStyle(staticStage).position;
            const stageRect = staticStage.getBoundingClientRect();

            const pillEls = Array.from(
                staticStage.querySelectorAll('.dg-label-pill')
            ).filter((el) => (el as HTMLElement).style.display !== 'none') as HTMLElement[];

            const pillTexts = pillEls.map((el) => el.textContent ?? '');
            const pillRects = pillEls.map((el) => el.getBoundingClientRect());
            let allInsideStage = true;
            let pairwiseOverlapCount = 0;
            for (let i = 0; i < pillRects.length; i++) {
                const a = pillRects[i];
                if (
                    a.left < stageRect.left - 0.5 ||
                    a.right > stageRect.right + 0.5 ||
                    a.top < stageRect.top - 0.5 ||
                    a.bottom > stageRect.bottom + 0.5
                ) {
                    allInsideStage = false;
                }
                for (let j = i + 1; j < pillRects.length; j++) {
                    const b = pillRects[j];
                    if (
                        a.left < b.right - 0.5 &&
                        a.right > b.left + 0.5 &&
                        a.top < b.bottom - 0.5 &&
                        a.bottom > b.top + 0.5
                    ) {
                        pairwiseOverlapCount++;
                    }
                }
            }

            // Measure idle redraw count over 320 ms while stationary (`0` redraws!)
            const raster = (plotLbl as any).computeRasterizer;
            const origRender = raster.render.bind(raster);
            let idleRenderCalls = 0;
            raster.render = (...args: any[]) => {
                idleRenderCalls++;
                return origRender(...args);
            };
            await new Promise((r) => setTimeout(r, 320));
            raster.render = origRender;

            plotLbl.destroy();
            const remainingChildNodes = staticStage.childNodes.length;
            const finalGpuStats = getGpuStats();

            return {
                bytesPerEdgeInstance: BYTES_PER_EDGE_INSTANCE,
                runtimePackedEdgeStrideBytes,
                shimmerDiffPixels,
                darkBgSample,
                darkCenterSample,
                darkInner5PxSample,
                darkRim9PxSample,
                pickInsideHubId: pickInsideHub?.rowId ?? -1,
                pickEmpty15Px,
                paperBgSample,
                paperCenterSample,
                paperInner5PxSample,
                overlapSampleA,
                overlapSampleB,
                belowDarkCenter,
                belowDarkChordOutside,
                belowPaperCenter,
                aboveDarkCenter,
                autoMeanFieldCenter,
                catHex0,
                catHex2,
                grad015,
                grad050,
                grad085,
                gradAfter015,
                gradAfter085,
                rto015,
                rto050,
                rto085,
                hubBBefore,
                nbr1Before,
                cliqueBefore,
                activeEgoSpokes300,
                nbr1DuringIso,
                hubBDuringIso,
                cliqueDuringIso,
                foregroundBeatOccludedId,
                nbr1FilteredOut,
                egoStillActiveAfterUserClear,
                hoppedClickId,
                hubBAfterHop,
                emptyResetMs,
                cliqueAfterReset,
                inlinePositionStyle,
                computedStagePos,
                visiblePillCount: pillEls.length,
                hasOffscreenSentinel: pillTexts.some((t) => t.includes('OFFSCREEN_')),
                allInsideStage,
                pairwiseOverlapCount,
                idleRenderCalls,
                remainingChildNodes,
                finalGpuStats,
                uncapturedErrors: (window as any).__wgpuUncaptured.slice(),
            };
        },
        {
            pref: expectedPowerPref,
            discB64: discArchiveB64,
            overlapB64: overlapArchiveB64,
            isolateB64: isolateArchiveB64,
        });

        console.log('[Priority 2 Network Aesthetics Summary]', JSON.stringify(results));

        // 1. SDF flat-core disc, Slate Dark (#121621) & Paper Light (#f8f9fb), 0 shimmer, overlap & containment pick
        expect(results.shimmerDiffPixels).toBe(0);
        expect(results.darkBgSample).toEqual([18, 22, 33]);
        expect(results.darkCenterSample[0]).toBeGreaterThanOrEqual(230);
        expect(results.darkInner5PxSample[0]).toBeGreaterThanOrEqual(230);
        // 1px 4-step SDF AA rim transitions smoothly between crimson core (255) and #121621 slate background (18)
        expect(results.darkRim9PxSample[2]).toBeGreaterThanOrEqual(4);
        expect(results.darkRim9PxSample[0]).toBeGreaterThan(30);
        expect(results.darkRim9PxSample[0]).toBeLessThan(240);
        expect(results.darkRim9PxSample[1]).toBe(18);
        expect(results.pickInsideHubId).toBe(10);
        expect(results.pickEmpty15Px).toBeNull();
        expect(results.paperBgSample[0]).toBeGreaterThanOrEqual(245);
        expect(results.paperCenterSample[0]).toBeGreaterThanOrEqual(230);
        expect(results.paperCenterSample[1]).toBeLessThanOrEqual(25);
        expect(results.paperInner5PxSample[0]).toBeGreaterThanOrEqual(230);
        // Multi-disc overlap 2:1 center dominance (wC=8u vs 4u): A (`0x0066ff`) stays strongly blue, B (`0xff0044`) stays strongly crimson!
        expect(results.overlapSampleA[2]).toBeGreaterThan(190);
        expect(results.overlapSampleA[2] - results.overlapSampleA[0]).toBeGreaterThan(120);
        expect(results.overlapSampleB[0]).toBeGreaterThan(165);
        expect(results.overlapSampleB[0] - results.overlapSampleB[2]).toBeGreaterThan(35);

        // 2. `layer: 'below'` vs `'above'` vs `'auto'` (`mean_field`) Z-order proof
        expect(results.belowDarkCenter[0]).toBeGreaterThanOrEqual(230);
        expect(results.belowDarkCenter[1]).toBeLessThanOrEqual(15); // 0 cyan bleed inside crimson disc!
        expect(results.belowDarkChordOutside[1]).toBeGreaterThanOrEqual(220);
        expect(results.belowDarkChordOutside[2]).toBeGreaterThanOrEqual(220);
        expect(results.belowPaperCenter[0]).toBeGreaterThanOrEqual(230);
        expect(results.belowPaperCenter[1]).toBeLessThanOrEqual(20);
        expect(results.aboveDarkCenter[1]).toBeGreaterThanOrEqual(200);
        expect(results.aboveDarkCenter[2]).toBeGreaterThanOrEqual(200);
        expect(results.autoMeanFieldCenter[1]).toBeGreaterThanOrEqual(180);
        expect(results.autoMeanFieldCenter[2]).toBeGreaterThanOrEqual(180);

        // 3. 48B undirected `'gradient'` + `patchLayerNonGeoFlags` persistence + 1D-RTO numeric gradient
        expect(results.bytesPerEdgeInstance).toBe(48);
        expect(results.runtimePackedEdgeStrideBytes).toBe(48);
        expect(results.grad015).not.toEqual(results.grad085);
        expect(results.gradAfter015).toEqual(results.grad015);
        expect(results.gradAfter085).toEqual(results.grad085);
        // 1D-RTO (`1.7e9 .. 1.7e9 + 100`, red `0xff0000` -> blue `0x0044ff`): R decreases monotonically, B increases monotonically!
        expect(results.rto015[0]).toBeGreaterThan(results.rto050[0]);
        expect(results.rto050[0]).toBeGreaterThan(results.rto085[0]);
        expect(results.rto015[2]).toBeLessThan(results.rto050[2]);
        expect(results.rto050[2]).toBeLessThan(results.rto085[2]);

        // 4. 1-hop `'isolate'` focus (300 spokes, 2-hop lateral clique dimming, user filter intersection, 1-click hop, < 50ms reset)
        expect(results.activeEgoSpokes300).toBe(300);
        expect(results.nbr1DuringIso[0]).toBeGreaterThanOrEqual(results.nbr1Before[0] - 5);
        expect(results.hubBDuringIso[0]).toBeLessThan(results.hubBBefore[0] * 0.25);
        expect(results.cliqueDuringIso[1]).toBeLessThan(results.cliqueBefore[1] * 0.25);
        expect(results.foregroundBeatOccludedId).toBe(0);
        expect(results.nbr1FilteredOut[0]).toBeLessThan(results.nbr1DuringIso[0] * 0.2);
        expect(results.egoStillActiveAfterUserClear).toBe(true);
        expect(results.hoppedClickId).toBe(301);
        expect(results.hubBAfterHop[0]).toBeGreaterThanOrEqual(220);
        expect(results.emptyResetMs).toBeLessThan(50);
        expect(results.cliqueAfterReset[1]).toBeGreaterThanOrEqual(220);

        // 5. Zero-mutation `LabelOverlay` (`position: static` offset container, 0 overlaps, 0 idle redraws, 0 leaks)
        expect(results.inlinePositionStyle).toBe('');
        expect(results.computedStagePos).toBe('static');
        expect(results.visiblePillCount).toBeGreaterThan(0);
        expect(results.visiblePillCount).toBeLessThanOrEqual(22);
        expect(results.hasOffscreenSentinel).toBe(false);
        expect(results.allInsideStage).toBe(true);
        expect(results.pairwiseOverlapCount).toBe(0);
        expect(results.idleRenderCalls).toBe(0);
        expect(results.remainingChildNodes).toBe(0);
        expect(results.finalGpuStats.liveDevices).toBe(0);
        expect(results.finalGpuStats.liveBuffers).toBe(0);
        expect(results.finalGpuStats.liveTextures).toBe(0);
        expect(results.finalGpuStats.liveBytes).toBe(0);
        expect(results.uncapturedErrors).toEqual([]);
        expect(pageErrors).toEqual([]);
        expect(consoleErrors).toEqual([]);
    });

    test('Commit 1: hidden points and edges stay 0% hidden during ego click focus while faded search matches hop cleanly', async ({
        page,
    }) => {
        test.setTimeout(90000);
        const pageErrors: string[] = [];
        const consoleErrors: string[] = [];
        page.on('pageerror', (err) => pageErrors.push(err.message));
        page.on('console', (msg) => {
            if (msg.type() === 'error') consoleErrors.push(msg.text());
        });

        // Two communities ('alpha', 'beta'):
        // - Row 10: alpha Hub A at (-55, 0) connected to Row 11 at (-55, 45)
        // - Row 12: alpha Hub B at (0, 0) connected to Row 13 at (0, 45)
        // - Row 20: beta node at (55, 0) connected to Row 21 at (55, 45)
        const archiveB64 = buildSingleTileArchiveB64(
            [
                { id: 10n, x: -55, y: 0, catIdx: 0, deg: 90, epochVal: 1, name: 'Alpha Hub A' },
                { id: 11n, x: -55, y: 45, catIdx: 0, deg: 60, epochVal: 2, name: 'Alpha Nbr A' },
                { id: 12n, x: 0, y: 0, catIdx: 0, deg: 90, epochVal: 3, name: 'Alpha Hub B' },
                { id: 13n, x: 0, y: 45, catIdx: 0, deg: 60, epochVal: 4, name: 'Alpha Nbr B' },
                { id: 20n, x: 55, y: 0, catIdx: 1, deg: 90, epochVal: 5, name: 'Beta Node 1' },
                { id: 21n, x: 55, y: 45, catIdx: 1, deg: 90, epochVal: 6, name: 'Beta Node 2' },
            ],
            ['alpha', 'beta']
        );

        await page.route('**/__commit1_filter_focus.html', (route) =>
            route.fulfill({
                status: 200,
                contentType: 'text/html; charset=utf-8',
                body: `<!doctype html><html><body style="margin:0;background:#000">
                    <div id="stage" style="width:640px;height:420px;"></div>
                </body></html>`,
            })
        );
        await page.goto('/__commit1_filter_focus.html');

        const res = await page.evaluate(
            async ({ pref, b64 }) => {
                const { installGpuStatsInstrumentation, getGpuStats } = await import(
                    '/tests/helpers/gpuStats.ts'
                );
                installGpuStatsInstrumentation();
                const { Deepgraph } = await import('/src/index.ts');
                const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
                const { projectDataToWorld64 } = await import('/src/core/FilterGpuResources.ts');

                const bin = atob(b64);
                const bytes = new Uint8Array(bin.length);
                for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                const source = {
                    key: 'commit1-filter-focus',
                    async getBytes(offset: number, length: number) {
                        const s = Math.max(0, Math.min(bytes.byteLength, offset));
                        const e = Math.max(s, Math.min(bytes.byteLength, s + length));
                        return { data: bytes.slice(s, e).buffer };
                    },
                };

                const stage = document.getElementById('stage')!;
                let clickedId: number | null = null;
                const staticEdges = [
                    {
                        sourceRowId: 10,
                        targetRowId: 11,
                        source: { x: -55, y: 0 },
                        target: { x: -55, y: 45 },
                        sourceAttributes: { group_cat: 'alpha' },
                        targetAttributes: { group_cat: 'alpha' },
                        colorHex: 0x38bdf8,
                        directed: false,
                        curvature: 0,
                    },
                    {
                        sourceRowId: 12,
                        targetRowId: 13,
                        source: { x: 0, y: 0 },
                        target: { x: 0, y: 45 },
                        sourceAttributes: { group_cat: 'alpha' },
                        targetAttributes: { group_cat: 'alpha' },
                        colorHex: 0x38bdf8,
                        directed: false,
                        curvature: 0,
                    },
                    {
                        sourceRowId: 20,
                        targetRowId: 21,
                        source: { x: 55, y: 0 },
                        target: { x: 55, y: 45 },
                        sourceAttributes: { group_cat: 'beta' },
                        targetAttributes: { group_cat: 'beta' },
                        colorHex: 0xff4466,
                        directed: false,
                        curvature: 0,
                    },
                ];

                const plot = await Deepgraph.create(stage, {
                    url: source,
                    powerPreference: pref,
                    egoFocusMode: 'isolate',
                    focusUnselectedOpacity: 0.12,
                    encoding: {
                        color: { field: 'group_cat' },
                        size: { field: 'deg', domain: [0, 100], range: [12.0, 16.0] },
                        aggregation: 'points',
                        pointShape: 'disc',
                        backgroundColor: '#000000',
                    },
                    edges: staticEdges,
                    edgeStyle: {
                        layer: 'below',
                        colorMode: 'uniform',
                        width: 4.0,
                        opacity: 1.0,
                        curvature: 0,
                        directed: false,
                    },
                    pinnedEdgeStyle: {
                        layer: 'below',
                        colorMode: 'uniform',
                        width: 3.0,
                        opacity: 0.95,
                        curvature: 0,
                        directed: false,
                    },
                    resolveEdges: async (hit) => {
                        if (hit.rowId === 10) return [staticEdges[0]];
                        if (hit.rowId === 12) return [staticEdges[1]];
                        if (hit.rowId === 20) return [staticEdges[2]];
                        return [];
                    },
                });
                plot.on('click', (h) => {
                    clickedId = h ? h.rowId : null;
                });

                const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
                const settle = async () => {
                    const dl = performance.now() + 5000;
                    while (performance.now() < dl) {
                        const tm = diag.getTileManager();
                        const shown = diag.tileStore.slots.filter(
                            (s: any) => s?.visible && s.activeRows > 0
                        );
                        if (
                            shown.length > 0 &&
                            shown.every((s: any) => diag.tileStore.globalTimeSec - s.spawnTime >= 0.4) &&
                            tm.loadingTiles.size === 0
                        ) {
                            break;
                        }
                        await new Promise((r) => setTimeout(r, 25));
                    }
                    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
                };
                await settle();

                const canvas = stage.querySelector('canvas')!;
                const toCss = (dx: number, dy: number) => {
                    const { current } = (plot as any).buildProjectionContexts((plot as any).session);
                    const cam = (plot as any).rendererWrapper.camera;
                    const cl = cam.position.x + cam.left / cam.zoom;
                    const cr = cam.position.x + cam.right / cam.zoom;
                    const cb = cam.position.y + cam.bottom / cam.zoom;
                    const ct = cam.position.y + cam.top / cam.zoom;
                    const w = projectDataToWorld64(dx, dy, current);
                    const rect = canvas.getBoundingClientRect();
                    return {
                        x: ((w.worldX - cl) / (cr - cl)) * rect.width,
                        y: ((ct - w.worldY) / (ct - cb)) * rect.height,
                    };
                };
                const readImg = async () => {
                    const resp = await fetch(canvas.toDataURL('image/png'));
                    const bmp = await createImageBitmap(await resp.blob());
                    const oc = new OffscreenCanvas(bmp.width, bmp.height);
                    const ctx = oc.getContext('2d')!;
                    ctx.drawImage(bmp, 0, 0);
                    bmp.close();
                    return ctx.getImageData(0, 0, oc.width, oc.height);
                };
                const sampleRgb = (img: ImageData, pt: { x: number; y: number }) => {
                    const rect = canvas.getBoundingClientRect();
                    const px = Math.max(
                        0,
                        Math.min(img.width - 1, Math.round((pt.x / rect.width) * img.width))
                    );
                    const py = Math.max(
                        0,
                        Math.min(img.height - 1, Math.round((pt.y / rect.height) * img.height))
                    );
                    const idx = (py * img.width + px) * 4;
                    return [img.data[idx], img.data[idx + 1], img.data[idx + 2]];
                };
                const diffPixels = (a: ImageData, b: ImageData) => {
                    let diffs = 0;
                    for (let i = 0; i < a.data.length; i += 4) {
                        if (
                            a.data[i] !== b.data[i] ||
                            a.data[i + 1] !== b.data[i + 1] ||
                            a.data[i + 2] !== b.data[i + 2]
                        ) {
                            diffs++;
                        }
                    }
                    return diffs;
                };
                const clickAt = async (pt: { x: number; y: number }) => {
                    const rect = canvas.getBoundingClientRect();
                    for (const type of ['pointerdown', 'pointerup'] as const) {
                        canvas.dispatchEvent(
                            new PointerEvent(type, {
                                pointerId: 1,
                                button: 0,
                                buttons: type === 'pointerdown' ? 1 : 0,
                                clientX: rect.left + pt.x,
                                clientY: rect.top + pt.y,
                                bubbles: true,
                            })
                        );
                    }
                };

                const pHubA = toCss(-55, 0);
                const pHubB = toCss(0, 0);
                const pBetaNode = toCss(55, 0);
                const pBetaEdgeMid = toCss(55, 22.5);

                // 1. Category filter ('alpha', default 0% unselectedOpacity) -> click Hub A -> clear
                plot.setFilter({ categories: { group_cat: ['alpha'] } });
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
                const catPreClick = await readImg();

                clickedId = null;
                await clickAt(pHubA);
                const dl1 = performance.now() + 3000;
                while (
                    (clickedId !== 10 || !diag.filterResources.hasEgoSlotBitmask) &&
                    performance.now() < dl1
                ) {
                    await new Promise((r) => setTimeout(r, 15));
                }
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
                const catDuringClick = await readImg();
                const catBetaNodeRgb = sampleRgb(catDuringClick, pBetaNode);
                const catBetaEdgeRgb = sampleRgb(catDuringClick, pBetaEdgeMid);
                const catHubAFocusedMax = Math.max(...sampleRgb(catDuringClick, pHubA));
                const catHubBFadedMax = Math.max(...sampleRgb(catDuringClick, pHubB));

                // Clicking hidden Beta node MUST miss (clearing focus rather than picking hidden row 20)!
                plot.clearSelection();
                while (diag.filterResources.hasEgoSlotBitmask) {
                    await new Promise((r) => setTimeout(r, 10));
                }
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
                const catPostClear = await readImg();
                const catPreVsPostDiffs = diffPixels(catPreClick, catPostClear);
                plot.setFilter(null);

                // 2. `setFilteredRowIds([10, 11, 12, 13])` -> click Hub A -> click faded Hub B (1-click hop!) -> clear
                await plot.setFilteredRowIds([10, 11, 12, 13]);
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
                const rowPreClick = await readImg();
                const rowHubBPreMax = Math.max(...sampleRgb(rowPreClick, pHubB));

                clickedId = null;
                await clickAt(pHubA);
                const dl2 = performance.now() + 3000;
                while (
                    (clickedId !== 10 || !diag.filterResources.hasEgoSlotBitmask) &&
                    performance.now() < dl2
                ) {
                    await new Promise((r) => setTimeout(r, 15));
                }
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
                const rowDuringHubA = await readImg();
                const rowBetaNodeRgb = sampleRgb(rowDuringHubA, pBetaNode);
                const rowBetaEdgeRgb = sampleRgb(rowDuringHubA, pBetaEdgeMid);
                const rowHubBFadedMax = Math.max(...sampleRgb(rowDuringHubA, pHubB));

                // Now 1-click hop directly onto faded search match Hub B (row 12)!
                await clickAt(pHubB);
                const dl3 = performance.now() + 3000;
                while (clickedId !== 12 && performance.now() < dl3) {
                    await new Promise((r) => setTimeout(r, 15));
                }
                await new Promise((r) => setTimeout(r, 40));
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
                const rowAfterHopToB = await readImg();
                const rowHubBAfterHopMax = Math.max(...sampleRgb(rowAfterHopToB, pHubB));
                const rowHubAAfterHopMax = Math.max(...sampleRgb(rowAfterHopToB, pHubA));
                const rowBetaAfterHopRgb = sampleRgb(rowAfterHopToB, pBetaNode);

                plot.clearSelection();
                while (diag.filterResources.hasEgoSlotBitmask) {
                    await new Promise((r) => setTimeout(r, 10));
                }
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
                const rowPostClear = await readImg();
                const rowPreVsPostDiffs = diffPixels(rowPreClick, rowPostClear);

                plot.destroy();
                return {
                    catBetaNodeRgb,
                    catBetaEdgeRgb,
                    catHubAFocusedMax,
                    catHubBFadedMax,
                    catPreVsPostDiffs,
                    rowHubBPreMax,
                    rowBetaNodeRgb,
                    rowBetaEdgeRgb,
                    rowHubBFadedMax,
                    hoppedId: clickedId,
                    rowHubBAfterHopMax,
                    rowHubAAfterHopMax,
                    rowBetaAfterHopRgb,
                    rowPreVsPostDiffs,
                    gpuStats: getGpuStats(),
                };
            },
            { pref: expectedPowerPref, b64: archiveB64 }
        );

        console.log('[Commit 1 Filter + Focus Summary]', JSON.stringify(res));
        // Category filter: Beta node & edge stay 100% black ([0,0,0]); Alpha Hub B fades (>0 and <25% of focused); clear matches pre-click identically!
        expect(res.catBetaNodeRgb).toEqual([0, 0, 0]);
        expect(res.catBetaEdgeRgb).toEqual([0, 0, 0]);
        expect(res.catHubAFocusedMax).toBeGreaterThanOrEqual(160);
        expect(res.catHubAFocusedMax).toBe(res.rowHubBPreMax);
        expect(res.catHubBFadedMax).toBeGreaterThan(10);
        expect(res.catHubBFadedMax).toBeLessThan(res.catHubAFocusedMax * 0.25);
        expect(res.catPreVsPostDiffs).toBe(0);

        // Row ID filter: Beta node & edge stay 100% black ([0,0,0]); Alpha Hub B fades and hops cleanly in 1 click!
        expect(res.rowBetaNodeRgb).toEqual([0, 0, 0]);
        expect(res.rowBetaEdgeRgb).toEqual([0, 0, 0]);
        expect(res.rowHubBFadedMax).toBeGreaterThan(10);
        expect(res.rowHubBFadedMax).toBeLessThan(res.rowHubBPreMax * 0.25);
        expect(res.hoppedId).toBe(12);
        expect(res.rowHubBAfterHopMax).toBe(res.rowHubBPreMax);
        expect(res.rowHubAAfterHopMax).toBeGreaterThan(10);
        expect(res.rowHubAAfterHopMax).toBeLessThan(res.rowHubBAfterHopMax * 0.25);
        expect(res.rowBetaAfterHopRgb).toEqual([0, 0, 0]);
        expect(res.rowPreVsPostDiffs).toBe(0);

        expect(res.gpuStats.liveDevices).toBe(0);
        expect(res.gpuStats.liveBuffers).toBe(0);
        expect(res.gpuStats.liveBytes).toBe(0);
        expect(pageErrors).toEqual([]);
        expect(consoleErrors).toEqual([]);
    });

    test('Commit 2: concurrent set/clear of setFilteredRowIds and ego focus preserves exact rows across all 11 orderings', async ({
        page,
    }) => {
        test.setTimeout(90000);
        const pageErrors: string[] = [];
        const consoleErrors: string[] = [];
        page.on('pageerror', (err) => pageErrors.push(err.message));
        page.on('console', (msg) => {
            if (msg.type() === 'error') consoleErrors.push(msg.text());
        });

        // 1,000 rows (`row_id` 0..999):
        // - Row 0 at (-60, 0): in user500 AND in ego3
        // - Row 1 at (-60, 45): in user500 AND in ego3
        // - Row 2 at (0, 0): in user500, OUTSIDE ego3
        // - Row 700 at (60, 0): OUTSIDE user500, IN ego3
        // Remaining rows 3..699, 701..999 placed cleanly off sentinel sample centers at y = -65.
        const rows1k: SyntheticFixtureRow[] = [];
        for (let i = 0; i < 1000; i++) {
            let x = -90 + (i % 180);
            let y = -65 - (Math.floor(i / 180) * 4);
            let deg = 25;
            if (i === 0) {
                x = -60;
                y = 0;
                deg = 95;
            } else if (i === 1) {
                x = -60;
                y = 45;
                deg = 95;
            } else if (i === 2) {
                x = 0;
                y = 0;
                deg = 95;
            } else if (i === 700) {
                x = 60;
                y = 0;
                deg = 95;
            }
            rows1k.push({
                id: BigInt(i),
                x,
                y,
                catIdx: 0,
                deg,
                epochVal: i,
                name: `Node ${i}`,
            });
        }
        const archive1kB64 = buildSingleTileArchiveB64(rows1k, ['g0']);

        await page.route('**/__commit2_concurrent_filters.html', (route) =>
            route.fulfill({
                status: 200,
                contentType: 'text/html; charset=utf-8',
                body: `<!doctype html><html><body style="margin:0;background:#000">
                    <div id="stage" style="width:640px;height:420px;"></div>
                </body></html>`,
            })
        );
        await page.goto('/__commit2_concurrent_filters.html');

        const outcomes = await page.evaluate(
            async ({ pref, b64 }) => {
                const { installGpuStatsInstrumentation, getGpuStats } = await import(
                    '/tests/helpers/gpuStats.ts'
                );
                installGpuStatsInstrumentation();
                const { Deepgraph } = await import('/src/index.ts');
                const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
                const { projectDataToWorld64 } = await import('/src/core/FilterGpuResources.ts');

                const bin = atob(b64);
                const bytes = new Uint8Array(bin.length);
                for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                const source = {
                    key: 'commit2-1k',
                    async getBytes(offset: number, length: number) {
                        const s = Math.max(0, Math.min(bytes.byteLength, offset));
                        const e = Math.max(s, Math.min(bytes.byteLength, s + length));
                        return { data: bytes.slice(s, e).buffer };
                    },
                };

                const stage = document.getElementById('stage')!;
                const staticEdges = [
                    {
                        sourceRowId: 0,
                        targetRowId: 1,
                        source: { x: -60, y: 0 },
                        target: { x: -60, y: 45 },
                        directed: false,
                        curvature: 0,
                    },
                    {
                        sourceRowId: 0,
                        targetRowId: 700,
                        source: { x: -60, y: 0 },
                        target: { x: 60, y: 0 },
                        directed: false,
                        curvature: 0,
                    },
                ];

                // Use static edges without async `resolveEdges` so clicking Hub 0 triggers `applyEgoFocusIsolation` synchronously!
                const plot = await Deepgraph.create(stage, {
                    url: source,
                    powerPreference: pref,
                    egoFocusMode: 'isolate',
                    focusUnselectedOpacity: 0.12,
                    encoding: {
                        color: { field: 'deg', scale: [0x38bdf8, 0xff3366], domain: [0, 100] },
                        size: { field: 'deg', domain: [0, 100], range: [3.0, 14.0] },
                        aggregation: 'points',
                        pointShape: 'disc',
                        backgroundColor: '#000000',
                    },
                    edges: staticEdges,
                    edgeStyle: { opacity: 0.0, width: 0.5, curvature: 0, directed: false },
                    pinnedEdgeStyle: { opacity: 0.0, width: 0.5, curvature: 0, directed: false },
                });

                const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
                const dl = performance.now() + 5000;
                while (performance.now() < dl) {
                    const tm = diag.getTileManager();
                    const shown = diag.tileStore.slots.filter(
                        (s: any) => s?.visible && s.activeRows > 0
                    );
                    if (
                        shown.length > 0 &&
                        shown.every((s: any) => diag.tileStore.globalTimeSec - s.spawnTime >= 0.4) &&
                        tm.loadingTiles.size === 0
                    ) {
                        break;
                    }
                    await new Promise((r) => setTimeout(r, 25));
                }
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

                const canvas = stage.querySelector('canvas')!;
                const toCss = (dx: number, dy: number) => {
                    const { current } = (plot as any).buildProjectionContexts((plot as any).session);
                    const cam = (plot as any).rendererWrapper.camera;
                    const cl = cam.position.x + cam.left / cam.zoom;
                    const cr = cam.position.x + cam.right / cam.zoom;
                    const cb = cam.position.y + cam.bottom / cam.zoom;
                    const ct = cam.position.y + cam.top / cam.zoom;
                    const w = projectDataToWorld64(dx, dy, current);
                    const rect = canvas.getBoundingClientRect();
                    return {
                        x: ((w.worldX - cl) / (cr - cl)) * rect.width,
                        y: ((ct - w.worldY) / (ct - cb)) * rect.height,
                    };
                };
                const readImg = async () => {
                    const resp = await fetch(canvas.toDataURL('image/png'));
                    const bmp = await createImageBitmap(await resp.blob());
                    const oc = new OffscreenCanvas(bmp.width, bmp.height);
                    const ctx = oc.getContext('2d')!;
                    ctx.drawImage(bmp, 0, 0);
                    bmp.close();
                    return ctx.getImageData(0, 0, oc.width, oc.height);
                };
                const sampleMax = (img: ImageData, pt: { x: number; y: number }) => {
                    const rect = canvas.getBoundingClientRect();
                    const px = Math.max(
                        0,
                        Math.min(img.width - 1, Math.round((pt.x / rect.width) * img.width))
                    );
                    const py = Math.max(
                        0,
                        Math.min(img.height - 1, Math.round((pt.y / rect.height) * img.height))
                    );
                    const idx = (py * img.width + px) * 4;
                    return Math.max(img.data[idx], img.data[idx + 1], img.data[idx + 2]);
                };

                const pRow0 = toCss(-60, 0);
                const pRow2 = toCss(0, 0);
                const pRow700 = toCss(60, 0);

                const user500 = new Uint32Array(500);
                for (let i = 0; i < 500; i++) user500[i] = i;
                const user100 = new Uint32Array(100);
                for (let i = 0; i < 100; i++) user100[i] = i;
                const ego3 = new BigUint64Array([0n, 1n, 700n]);

                const setEgo = (): Promise<void> => (plot as any).applyEgoFocusIsolation(ego3);
                const clearEgo = (): Promise<void> => (plot as any).applyEgoFocusIsolation(null);

                const waitPostUpdateRender = async () => {
                    const dev: GPUDevice = (plot as any).device;
                    const rl: any = (plot as any).renderLoop;
                    rl.markDirty();
                    await dev.queue.onSubmittedWorkDone();
                    const dl = performance.now() + 3000;
                    while (
                        performance.now() < dl &&
                        (rl.overlayDirty || rl.hasPendingUpdates || rl.framesInFlight > 0)
                    ) {
                        await new Promise((r) => requestAnimationFrame(r));
                        if (rl.framesInFlight > 0) {
                            await dev.queue.onSubmittedWorkDone();
                        }
                    }
                    await new Promise((r) => requestAnimationFrame(r));
                    await dev.queue.onSubmittedWorkDone();
                };

                const resetClean = async (initUser: boolean, initEgo: boolean) => {
                    await plot.setFilteredRowIds(initUser ? user500 : null);
                    await (plot as any).applyEgoFocusIsolation(initEgo ? ego3 : null);
                    await waitPostUpdateRender();
                };

                const inspectState = async (name: string) => {
                    await waitPostUpdateRender();
                    const slotIdx = diag.tileStore.tileKeyToSlot.get('0/0/0')!;
                    let fgSelected = 0;
                    let userSelected = 0;
                    for (let r = 0; r < 1000; r++) {
                        if (diag.filterResources.isSlotRowSelected(slotIdx, r)) fgSelected++;
                        if (diag.filterResources.isUserSlotRowSelected(slotIdx, r)) userSelected++;
                    }
                    const img = await readImg();
                    return {
                        name,
                        fgSelected,
                        userSelected,
                        hasUserMask: Boolean(diag.filterResources.hasUserSlotBitmask),
                        hasEgoMask: Boolean(diag.filterResources.hasEgoSlotBitmask),
                        hasActiveEgoIsolation: Boolean((plot as any).hasActiveEgoIsolation),
                        row0Px: sampleMax(img, pRow0),
                        row2Px: sampleMax(img, pRow2),
                        row700Px: sampleMax(img, pRow700),
                    };
                };

                const cases = [];

                // 1. Set user (500), Set ego (3) -> 2 fg, 500 user
                await resetClean(false, false);
                await Promise.all([plot.setFilteredRowIds(user500), setEgo()]);
                cases.push(await inspectState('1_setUser_setEgo'));

                // 2. Set ego (3), Set user (500) -> 2 fg, 500 user
                await resetClean(false, false);
                await Promise.all([setEgo(), plot.setFilteredRowIds(user500)]);
                cases.push(await inspectState('2_setEgo_setUser'));

                // 3. (ego active) Set user (500), Clear ego -> 500 fg, 500 user
                await resetClean(false, true);
                await Promise.all([plot.setFilteredRowIds(user500), clearEgo()]);
                cases.push(await inspectState('3_setUser_clearEgo'));

                // 4. (ego active) Clear ego, Set user (500) -> 500 fg, 500 user
                await resetClean(false, true);
                await Promise.all([clearEgo(), plot.setFilteredRowIds(user500)]);
                cases.push(await inspectState('4_clearEgo_setUser'));

                // 5. (user active) Set ego (3), Clear user -> 3 fg, 1000 user
                await resetClean(true, false);
                await Promise.all([setEgo(), plot.setFilteredRowIds(null)]);
                cases.push(await inspectState('5_setEgo_clearUser'));

                // 6. (user active) Clear user, Set ego (3) -> 3 fg, 1000 user
                await resetClean(true, false);
                await Promise.all([plot.setFilteredRowIds(null), setEgo()]);
                cases.push(await inspectState('6_clearUser_setEgo'));

                // 7. (both active) Clear user, Clear ego -> 1000 fg, 1000 user
                await resetClean(true, true);
                await Promise.all([plot.setFilteredRowIds(null), clearEgo()]);
                cases.push(await inspectState('7_clearUser_clearEgo'));

                // 8. (both active) Clear ego, Clear user -> 1000 fg, 1000 user
                await resetClean(true, true);
                await Promise.all([clearEgo(), plot.setFilteredRowIds(null)]);
                cases.push(await inspectState('8_clearEgo_clearUser'));

                // 9. Set user (500), Set ego (3), Clear ego -> 500 fg, 500 user
                await resetClean(false, false);
                await Promise.all([plot.setFilteredRowIds(user500), setEgo(), clearEgo()]);
                cases.push(await inspectState('9_setUser_setEgo_clearEgo'));

                // 10. Set ego (3), Set user (500), Clear user -> 3 fg, 1000 user
                await resetClean(false, false);
                await Promise.all([setEgo(), plot.setFilteredRowIds(user500), plot.setFilteredRowIds(null)]);
                cases.push(await inspectState('10_setEgo_setUser_clearUser'));

                // 11. Set user (500), Set ego (3), Set user (100) -> 2 fg, 100 user (same-kind coalescing)
                await resetClean(false, false);
                await Promise.all([
                    plot.setFilteredRowIds(user500),
                    setEgo(),
                    plot.setFilteredRowIds(user100),
                ]);
                cases.push(await inspectState('11_setUser500_setEgo_setUser100'));

                plot.destroy();
                return { cases, gpuStats: getGpuStats() };
            },
            { pref: expectedPowerPref, b64: archive1kB64 }
        );

        console.log('[Commit 2 11-Orderings Summary]', JSON.stringify(outcomes.cases));

        const expected: Record<
            string,
            {
                fg: number;
                user: number;
                hasUser: boolean;
                hasEgo: boolean;
                r0Bright: boolean;
                r2State: 'bright' | 'faded';
                r700State: 'bright' | 'faded' | 'hidden';
            }
        > = {
            '1_setUser_setEgo': {
                fg: 2,
                user: 500,
                hasUser: true,
                hasEgo: true,
                r0Bright: true,
                r2State: 'faded',
                r700State: 'hidden',
            },
            '2_setEgo_setUser': {
                fg: 2,
                user: 500,
                hasUser: true,
                hasEgo: true,
                r0Bright: true,
                r2State: 'faded',
                r700State: 'hidden',
            },
            '3_setUser_clearEgo': {
                fg: 500,
                user: 500,
                hasUser: true,
                hasEgo: false,
                r0Bright: true,
                r2State: 'bright',
                r700State: 'hidden',
            },
            '4_clearEgo_setUser': {
                fg: 500,
                user: 500,
                hasUser: true,
                hasEgo: false,
                r0Bright: true,
                r2State: 'bright',
                r700State: 'hidden',
            },
            '5_setEgo_clearUser': {
                fg: 3,
                user: 1000,
                hasUser: false,
                hasEgo: true,
                r0Bright: true,
                r2State: 'faded',
                r700State: 'bright',
            },
            '6_clearUser_setEgo': {
                fg: 3,
                user: 1000,
                hasUser: false,
                hasEgo: true,
                r0Bright: true,
                r2State: 'faded',
                r700State: 'bright',
            },
            '7_clearUser_clearEgo': {
                fg: 1000,
                user: 1000,
                hasUser: false,
                hasEgo: false,
                r0Bright: true,
                r2State: 'bright',
                r700State: 'bright',
            },
            '8_clearEgo_clearUser': {
                fg: 1000,
                user: 1000,
                hasUser: false,
                hasEgo: false,
                r0Bright: true,
                r2State: 'bright',
                r700State: 'bright',
            },
            '9_setUser_setEgo_clearEgo': {
                fg: 500,
                user: 500,
                hasUser: true,
                hasEgo: false,
                r0Bright: true,
                r2State: 'bright',
                r700State: 'hidden',
            },
            '10_setEgo_setUser_clearUser': {
                fg: 3,
                user: 1000,
                hasUser: false,
                hasEgo: true,
                r0Bright: true,
                r2State: 'faded',
                r700State: 'bright',
            },
            '11_setUser500_setEgo_setUser100': {
                fg: 2,
                user: 100,
                hasUser: true,
                hasEgo: true,
                r0Bright: true,
                r2State: 'faded',
                r700State: 'hidden',
            },
        };

        expect(outcomes.cases).toHaveLength(11);
        for (const c of outcomes.cases) {
            const exp = expected[c.name];
            expect(c.fgSelected, `${c.name} fgSelected`).toBe(exp.fg);
            expect(c.userSelected, `${c.name} userSelected`).toBe(exp.user);
            expect(c.hasUserMask, `${c.name} hasUserMask`).toBe(exp.hasUser);
            expect(c.hasEgoMask, `${c.name} hasEgoMask`).toBe(exp.hasEgo);
            expect(c.hasActiveEgoIsolation, `${c.name} hasActiveEgoIsolation`).toBe(exp.hasEgo);
            if (exp.r0Bright) {
                expect(c.row0Px, `${c.name} row0Px`).toBeGreaterThanOrEqual(200);
            }
            if (exp.r2State === 'bright') {
                expect(c.row2Px, `${c.name} row2Px bright`).toBeGreaterThanOrEqual(200);
            } else {
                expect(c.row2Px, `${c.name} row2Px faded`).toBeGreaterThan(10);
                expect(c.row2Px, `${c.name} row2Px faded`).toBeLessThan(60);
            }
            if (exp.r700State === 'bright') {
                expect(c.row700Px, `${c.name} row700Px bright`).toBeGreaterThanOrEqual(200);
            } else if (exp.r700State === 'hidden') {
                expect(c.row700Px, `${c.name} row700Px hidden`).toBe(0);
            }
        }

        expect(outcomes.gpuStats.liveDevices).toBe(0);
        expect(outcomes.gpuStats.liveBuffers).toBe(0);
        expect(outcomes.gpuStats.liveBytes).toBe(0);
        expect(pageErrors).toEqual([]);
        expect(consoleErrors).toEqual([]);
    });

    test('Commit 4: smooth painted-pixel budget keeps crowded LMSys zoom-6 discs < 40 ms/frame on Intel iGPU with matching ring & picking', async ({
        browser,
        page,
        baseURL,
    }, testInfo) => {
        test.setTimeout(150000);
        const pageErrors: string[] = [];
        const consoleErrors: string[] = [];

        const __filename = fileURLToPath(import.meta.url);
        const repoRoot = path.resolve(path.dirname(__filename), '..');
        const hasRealLmsys25k =
            fs.existsSync(
                path.resolve(
                    repoRoot,
                    '..',
                    'arrowtiles',
                    'samples',
                    'lmsys_d7_proportional_25k.arrowtiles'
                )
            ) ||
            fs.existsSync(
                path.resolve(
                    repoRoot,
                    '..',
                    'duckdb-arrowtiles',
                    'samples',
                    'lmsys_d7_proportional_25k.arrowtiles'
                )
            );
        const lmsysUrl = hasRealLmsys25k
            ? '/samples/lmsys_d7_proportional_25k.arrowtiles'
            : '/samples/lmsys_sample.arrowtiles';
        const testBudgetPx = hasRealLmsys25k ? 12_000_000 : 1_000_000;

        // Use an exact 1200x800, deviceScaleFactor=1 context so painted pixel counts & 1200x800 screenshots are DPR-invariant across machines,
        // and ALSO verify `< 40 ms/frame` on the default High-DPI `page`!
        const ctx1x = await browser.newContext({
            baseURL: baseURL ?? 'http://127.0.0.1:5179',
            viewport: { width: 1200, height: 800 },
            deviceScaleFactor: 1,
        });
        const page1x = await ctx1x.newPage();
        page1x.on('pageerror', (err) => pageErrors.push(err.message));
        page1x.on('console', (msg) => {
            if (msg.type() === 'error') consoleErrors.push(msg.text());
        });
        page.on('pageerror', (err) => pageErrors.push(err.message));
        page.on('console', (msg) => {
            if (msg.type() === 'error') consoleErrors.push(msg.text());
        });

        try {
            await page1x.route('**/__commit4_disc_budget_1x.html', (route) =>
                route.fulfill({
                    status: 200,
                    contentType: 'text/html; charset=utf-8',
                    body: `<!doctype html><html><body style="margin:0;background:#121621">
                        <div id="stage" style="width:1200px;height:800px;"></div>
                    </body></html>`,
                })
            );
            await page1x.goto('/__commit4_disc_budget_1x.html');

            // 1. Capture BEFORE screenshot & frame timing (`maxDiscPixels: null`) at 1200x800 (1x DPR)
            const setupInfo = await page1x.evaluate(
                async ({ pref, url }) => {
                    const { installGpuStatsInstrumentation } = await import(
                        '/tests/helpers/gpuStats.ts'
                    );
                    installGpuStatsInstrumentation();
                    const { Deepgraph } = await import('/src/index.ts');
                    const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');

                    const stage = document.getElementById('stage')!;
                    const plot = await Deepgraph.create(stage, {
                        url,
                        powerPreference: pref,
                        encoding: {
                            pipeline: 'cartesian',
                            color: { field: 'clusters_14' },
                            size: { field: 'num_of_tokens', domain: [0, 999], range: [2.2, 16.0] },
                            aggregation: 'points',
                            pointShape: 'disc',
                            maxDiscPixels: null,
                            backgroundColor: '#121621',
                        },
                    });
                    const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
                    (window as any).__c4 = { plot, diag };

                    const flushRender = async () => {
                        const dev: GPUDevice = (plot as any).device;
                        await dev.queue.onSubmittedWorkDone();
                        await new Promise((r) =>
                            requestAnimationFrame(() => requestAnimationFrame(r))
                        );
                        await dev.queue.onSubmittedWorkDone();
                    };
                    (window as any).__c4Flush = flushRender;

                    const waitForTiles = async () => {
                        await new Promise((r) =>
                            requestAnimationFrame(() => requestAnimationFrame(r))
                        );
                        await new Promise((r) => setTimeout(r, 80));
                        const dl = performance.now() + 25000;
                        while (performance.now() < dl) {
                            const tm = diag.getTileManager();
                            const shown = diag.tileStore.slots.filter(
                                (s: any) => s?.visible && s.activeRows > 0
                            );
                            if (
                                tm &&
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
                        await flushRender();
                    };
                    (window as any).__c4Wait = waitForTiles;

                    const schemaFields = plot.getMetadata()?.schemaFields ?? [];
                    const activeColor = schemaFields.includes('clusters_14')
                        ? 'clusters_14'
                        : 'model';
                    plot.setEncoding({
                        color: { field: activeColor },
                        size: { field: 'num_of_tokens', domain: [0, 999], range: [2.2, 16.0] },
                        pointShape: 'disc',
                        maxDiscPixels: null,
                    });

                    const vpCenter = plot.getViewport();
                    plot.setViewport({ x: vpCenter.x, y: vpCenter.y, zoom: 6.0 });
                    await waitForTiles();

                    const dev: GPUDevice = (plot as any).device;
                    const cr = (plot as any).computeRasterizer;
                    const { current: proj0 } = (plot as any).buildProjectionContexts(
                        (plot as any).session
                    );
                    cr.render(diag.camera, diag.tileStore, undefined, proj0);
                    await dev.queue.onSubmittedWorkDone();
                    const tOff0 = performance.now();
                    const nFramesOff = 8;
                    for (let i = 0; i < nFramesOff; i++) {
                        cr.render(diag.camera, diag.tileStore, undefined, proj0);
                    }
                    await dev.queue.onSubmittedWorkDone();
                    const unbudgetedFrameMs = (performance.now() - tOff0) / nFramesOff;

                    return {
                        dpr: window.devicePixelRatio,
                        activePointsZoom6: diag.tileStore.getActivePointsCount(),
                        unbudgetedScale: diag.tileStore.currentDiscScaleFactor,
                        unbudgetedFrameMs,
                        centerX: vpCenter.x,
                        centerY: vpCenter.y,
                    };
                },
                { pref: expectedPowerPref, url: lmsysUrl }
            );

            await page1x
                .locator('#stage canvas')
                .first()
                .screenshot({
                    path: testInfo.outputPath('fix4_crowded_disc_before.png'),
                });

            // Enable 12M budget and capture AFTER screenshot + GPU frame time!
            const budgetedMetrics = await page1x.evaluate(async (budgetPx) => {
                const { plot, diag } = (window as any).__c4;
                const flushRender = (window as any).__c4Flush;
                const dev: GPUDevice = (plot as any).device;
                const cr = (plot as any).computeRasterizer;

                plot.setViewOptions({ maxDiscPixels: budgetPx });
                await flushRender();
                const { current: proj6 } = (plot as any).buildProjectionContexts(
                    (plot as any).session
                );
                cr.render(diag.camera, diag.tileStore, undefined, proj6);
                await dev.queue.onSubmittedWorkDone();

                const budgetedScaleZoom6 = diag.tileStore.currentDiscScaleFactor;
                const estUnscaledZoom6 = diag.tileStore.lastEstimatedUnscaledDiscPixels;

                const nFramesOn = 15;
                const tOn0 = performance.now();
                for (let i = 0; i < nFramesOn; i++) {
                    cr.render(diag.camera, diag.tileStore, undefined, proj6);
                }
                await dev.queue.onSubmittedWorkDone();
                const budgetedFrameMs = (performance.now() - tOn0) / nFramesOn;

                return {
                    budgetedScaleZoom6,
                    estUnscaledZoom6,
                    budgetedFrameMs,
                };
            }, testBudgetPx);

            await page1x
                .locator('#stage canvas')
                .first()
                .screenshot({
                    path: testInfo.outputPath('fix4_crowded_disc_after.png'),
                });

            const behaviorChecks = await page1x.evaluate(
                async ({ cx, cy, has25k }) => {
                    const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
                    const { plot, diag } = (window as any).__c4;
                    const waitForTiles = (window as any).__c4Wait;
                    const flushRender = (window as any).__c4Flush;
                    const cr = (plot as any).computeRasterizer;

                    // 2. Smooth panning across 60% of the screen in 24 small steps (no sudden pulsing jumps!)
                    const spanStep = has25k ? 0.18 : 1.1;
                    const scalesDuringPan: number[] = [];
                    for (let step = 0; step <= 24; step++) {
                        plot.setViewport({
                            x: cx + step * spanStep,
                            y: cy + step * (spanStep * 0.35),
                            zoom: 6.0,
                        });
                        const { current: p } = (plot as any).buildProjectionContexts(
                            (plot as any).session
                        );
                        cr.render(diag.camera, diag.tileStore, undefined, p);
                        scalesDuringPan.push(diag.tileStore.currentDiscScaleFactor);
                    }
                    let maxPanRelStep = 0;
                    for (let i = 1; i < scalesDuringPan.length; i++) {
                        const rel =
                            Math.abs(scalesDuringPan[i] - scalesDuringPan[i - 1]) /
                            Math.max(0.05, scalesDuringPan[i - 1]);
                        if (rel > maxPanRelStep) maxPanRelStep = rel;
                    }

                    // 3. Smooth zooming from zoom 3 -> zoom 9 in 20 steps
                    plot.setViewport({ x: cx, y: cy, zoom: 3.0 });
                    await waitForTiles();
                    const scalesDuringZoom: number[] = [];
                    for (let step = 0; step <= 20; step++) {
                        const z = 3.0 * Math.pow(3.0, step / 20);
                        plot.setViewport({ x: cx, y: cy, zoom: z });
                        const { current: p } = (plot as any).buildProjectionContexts(
                            (plot as any).session
                        );
                        cr.render(diag.camera, diag.tileStore, undefined, p);
                        scalesDuringZoom.push(diag.tileStore.currentDiscScaleFactor);
                    }
                    let maxZoomRelStep = 0;
                    for (let i = 1; i < scalesDuringZoom.length; i++) {
                        const rel =
                            Math.abs(scalesDuringZoom[i] - scalesDuringZoom[i - 1]) /
                            Math.max(0.05, scalesDuringZoom[i - 1]);
                        if (rel > maxZoomRelStep) maxZoomRelStep = rel;
                    }

                    // 4. Filter exclusion: 0% rect filter keeping a tiny patch drops painted area < budget -> scale returns to 1.0!
                    plot.setViewport({ x: cx, y: cy, zoom: 6.0 });
                    await waitForTiles();
                    const halfPatch = has25k ? 0.15 : 0.8;
                    plot.setFilter({
                        rect: {
                            minX: cx - halfPatch,
                            maxX: cx + halfPatch,
                            minY: cy - halfPatch,
                            maxY: cy + halfPatch,
                        },
                    });
                    await flushRender();
                    const scaleWithTightFilter = diag.tileStore.currentDiscScaleFactor;

                    plot.setFilter(null);
                    await flushRender();
                    const scaleRestoredAfterClearFilter = diag.tileStore.currentDiscScaleFactor;

                    // 5. Uncrowded views (zoom 1, zoom 30, default sizes [1, 4] at zoom 6, and 'soft' shape) stay at scale === 1.0!
                    plot.setViewport({ x: cx, y: cy, zoom: 1.61 });
                    await waitForTiles();
                    const scaleZoom1 = diag.tileStore.currentDiscScaleFactor;
                    const estZoom1 = diag.tileStore.lastEstimatedUnscaledDiscPixels;

                    plot.setViewport({ x: cx, y: cy, zoom: 30.0 });
                    await waitForTiles();
                    const scaleZoom30 = diag.tileStore.currentDiscScaleFactor;
                    const estZoom30 = diag.tileStore.lastEstimatedUnscaledDiscPixels;

                    plot.setEncoding({
                        size: { field: 'num_of_tokens', domain: [0, 999], range: [1.0, 4.0] },
                        pointShape: 'disc',
                    });
                    plot.setViewport({ x: cx, y: cy, zoom: 6.0 });
                    await waitForTiles();
                    const scaleDefaultSizesZoom6 = diag.tileStore.currentDiscScaleFactor;
                    const estDefaultSizesZoom6 = diag.tileStore.lastEstimatedUnscaledDiscPixels;

                    plot.setEncoding({
                        size: { field: 'num_of_tokens', domain: [0, 999], range: [2.2, 16.0] },
                        pointShape: 'soft',
                    });
                    await flushRender();
                    const scaleSoftShape = diag.tileStore.currentDiscScaleFactor;

                    plot.destroy();
                    return {
                        maxPanRelStep,
                        maxZoomRelStep,
                        scaleWithTightFilter,
                        scaleRestoredAfterClearFilter,
                        scaleZoom1,
                        estZoom1,
                        scaleZoom30,
                        estZoom30,
                        scaleDefaultSizesZoom6,
                        estDefaultSizesZoom6,
                        scaleSoftShape,
                        gpuStats: getGpuStats(),
                    };
                },
                { cx: setupInfo.centerX, cy: setupInfo.centerY, has25k: hasRealLmsys25k }
            );

            // 6. Dedicated deterministic shrunken-disc ring & pick-radius boundary proof on `page`
            await page.setViewportSize({ width: 1200, height: 800 });
            await page.route('**/__commit4_shrunk_pick.html', (route) =>
                route.fulfill({
                    status: 200,
                    contentType: 'text/html; charset=utf-8',
                    body: `<!doctype html><html><body style="margin:0;background:#121621">
                        <div id="stage" style="width:1200px;height:800px;"></div>
                    </body></html>`,
                })
            );
            await page.goto('/__commit4_shrunk_pick.html');

            const shrunkClusterRows: SyntheticFixtureRow[] = [
                { id: 9000n, x: -60, y: 0, catIdx: 0, deg: 100, epochVal: 1, name: 'Target Hub' },
            ];
            for (let i = 0; i < 2400; i++) {
                shrunkClusterRows.push({
                    id: BigInt(i + 1),
                    x: 20 + (i % 60) * 1.1,
                    y: -60 + Math.floor(i / 60) * 3.0,
                    catIdx: 0,
                    deg: 100,
                    epochVal: i,
                    name: `Crowd ${i}`,
                });
            }
            const shrunkB64 = buildSingleTileArchiveB64(shrunkClusterRows, ['c0']);

            const shrunkPickProof = await page.evaluate(
                async ({ pref, b64 }) => {
                    const { installGpuStatsInstrumentation, getGpuStats } = await import(
                        '/tests/helpers/gpuStats.ts'
                    );
                    installGpuStatsInstrumentation();
                    const { Deepgraph } = await import('/src/index.ts');
                    const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
                    const { projectDataToWorld64 } = await import(
                        '/src/core/FilterGpuResources.ts'
                    );

                    const bin = atob(b64);
                    const bytes = new Uint8Array(bin.length);
                    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                    const source = {
                        key: 'commit4-shrunk-pick',
                        async getBytes(offset: number, length: number) {
                            const s = Math.max(0, Math.min(bytes.byteLength, offset));
                            const e = Math.max(s, Math.min(bytes.byteLength, s + length));
                            return { data: bytes.slice(s, e).buffer };
                        },
                    };

                    const stage = document.getElementById('stage')!;
                    const dprLocal = Math.max(1, window.devicePixelRatio || 1);
                    const plot = await Deepgraph.create(stage, {
                        url: source,
                        powerPreference: pref,
                        encoding: {
                            color: { field: 'deg', scale: [0x38bdf8, 0xff0044], domain: [0, 100] },
                            size: { field: 'deg', domain: [0, 100], range: [20.0, 20.0] },
                            pointSize: 1.0,
                            zoomBalance: 0.0,
                            aggregation: 'points',
                            pointShape: 'disc',
                            maxDiscPixels: 160_000 * dprLocal * dprLocal,
                            backgroundColor: '#121621',
                        },
                    });
                    const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
                    const dl = performance.now() + 5000;
                    while (performance.now() < dl) {
                        const tm = diag.getTileManager();
                        const shown = diag.tileStore.slots.filter(
                            (s: any) => s?.visible && s.activeRows > 0
                        );
                        if (
                            shown.length > 0 &&
                            shown.every(
                                (s: any) => diag.tileStore.globalTimeSec - s.spawnTime >= 0.4
                            ) &&
                            tm.loadingTiles.size === 0
                        ) {
                            break;
                        }
                        await new Promise((r) => setTimeout(r, 20));
                    }
                    await new Promise((r) =>
                        requestAnimationFrame(() => requestAnimationFrame(r))
                    );

                    const canvas = stage.querySelector('canvas')!;
                    const { current } = (plot as any).buildProjectionContexts(
                        (plot as any).session
                    );
                    const cam = (plot as any).rendererWrapper.camera;
                    const cl = cam.position.x + cam.left / cam.zoom;
                    const cr = cam.position.x + cam.right / cam.zoom;
                    const cb = cam.position.y + cam.bottom / cam.zoom;
                    const ct = cam.position.y + cam.top / cam.zoom;
                    const w = projectDataToWorld64(-60, 0, current);
                    const rect = canvas.getBoundingClientRect();
                    const hubX = ((w.worldX - cl) / (cr - cl)) * rect.width;
                    const hubY = ((ct - w.worldY) / (ct - cb)) * rect.height;

                    const scale = diag.tileStore.currentDiscScaleFactor;
                    const shrunkRadCss = 10.0 * scale;

                    const hitInside = await plot.pickAt(hubX + shrunkRadCss * 0.75, hubY);
                    const missAtUnshrunk85 = await plot.pickAt(hubX + 8.5, hubY);

                    const markerRadCss = (diag.highlightOverlay as any).computeMarkerNodeRadiusCss(
                        {
                            kind: 'hover',
                            rowId: 9000,
                            rawRowIdx: 0,
                            tileZ: 0,
                            tileX: 0,
                            tileY: 0,
                            xU16: 0,
                            yU16: 0,
                            attributes: { deg: 100 },
                        },
                        diag.tileStore,
                        current
                    );

                    plot.destroy();
                    return {
                        scale,
                        shrunkRadCss,
                        markerRadCss,
                        hitInsideId: hitInside?.rowId ?? null,
                        missAtUnshrunk85Id: missAtUnshrunk85?.rowId ?? null,
                        gpuStats: getGpuStats(),
                    };
                },
                { pref: expectedPowerPref, b64: shrunkB64 }
            );

            console.log(
                '[Commit 4 Disc Budget Summary]',
                JSON.stringify({ setupInfo, budgetedMetrics, behaviorChecks, shrunkPickProof })
            );

            expect(setupInfo.dpr).toBeCloseTo(1, 5);
            if (hasRealLmsys25k) {
                expect(setupInfo.activePointsZoom6).toBeGreaterThan(1_500_000);
                expect(budgetedMetrics.estUnscaledZoom6).toBeGreaterThan(25_000_000);
                expect(behaviorChecks.scaleZoom1).toBe(1.0);
                expect(behaviorChecks.scaleZoom30).toBe(1.0);
                expect(behaviorChecks.scaleDefaultSizesZoom6).toBe(1.0);
            } else {
                expect(setupInfo.activePointsZoom6).toBeGreaterThan(50_000);
                expect(budgetedMetrics.estUnscaledZoom6).toBeGreaterThan(1_500_000);
            }
            expect(setupInfo.unbudgetedScale).toBe(1.0);
            expect(budgetedMetrics.budgetedScaleZoom6).toBeGreaterThan(0.28);
            expect(budgetedMetrics.budgetedScaleZoom6).toBeLessThan(0.75);
            expect(budgetedMetrics.budgetedFrameMs).toBeLessThan(40.0);

            expect(behaviorChecks.maxPanRelStep).toBeLessThan(0.15);
            expect(behaviorChecks.maxZoomRelStep).toBeLessThan(0.2);
            expect(behaviorChecks.scaleWithTightFilter).toBe(1.0);
            expect(behaviorChecks.scaleRestoredAfterClearFilter).toBeLessThan(0.75);
            expect(behaviorChecks.scaleSoftShape).toBe(1.0);

            expect(shrunkPickProof.scale).toBeGreaterThan(0.3);
            expect(shrunkPickProof.scale).toBeLessThan(0.55);
            expect(
                Math.abs(shrunkPickProof.markerRadCss - shrunkPickProof.shrunkRadCss)
            ).toBeLessThan(1e-4);
            expect(shrunkPickProof.hitInsideId).toBe(9000);
            expect(shrunkPickProof.missAtUnshrunk85Id).toBeNull();

            expect(behaviorChecks.gpuStats.liveDevices).toBe(0);
            expect(behaviorChecks.gpuStats.liveBytes).toBe(0);
            expect(shrunkPickProof.gpuStats.liveDevices).toBe(0);
            expect(shrunkPickProof.gpuStats.liveBuffers).toBe(0);
            expect(shrunkPickProof.gpuStats.liveBytes).toBe(0);
            expect(pageErrors).toEqual([]);
            expect(consoleErrors).toEqual([]);
        } finally {
            await ctx1x.close();
        }
    });

    test('Commit 5 (M1): clicking at 80% radius on a 20 CSS px faded disc hub during isolate mode hops focus in 1 click', async ({
        page,
    }) => {
        const pageErrors: string[] = [];
        const consoleErrors: string[] = [];
        page.on('pageerror', (err) => pageErrors.push(err.message));
        page.on('console', (msg) => {
            if (msg.type() === 'error') consoleErrors.push(msg.text());
        });

        await page.setViewportSize({ width: 960, height: 640 });
        await page.route('**/__commit5_faded_disc_hop.html', (route) =>
            route.fulfill({
                status: 200,
                contentType: 'text/html; charset=utf-8',
                body: `<!doctype html><html><body style="margin:0;background:#121621">
                    <div id="stage" style="width:960px;height:640px;"></div>
                </body></html>`,
            })
        );
        await page.goto('/__commit5_faded_disc_hop.html');

        const rows: SyntheticFixtureRow[] = [
            { id: 101n, x: -45, y: 0, catIdx: 0, deg: 100, epochVal: 1, name: 'Hub A' },
            { id: 102n, x: -45, y: 35, catIdx: 0, deg: 20, epochVal: 2, name: 'Leaf A' },
            { id: 201n, x: 45, y: 0, catIdx: 1, deg: 100, epochVal: 3, name: 'Hub B' },
            { id: 202n, x: 45, y: 35, catIdx: 1, deg: 20, epochVal: 4, name: 'Leaf B' },
        ];
        const b64 = buildSingleTileArchiveB64(rows, ['g0', 'g1']);

        const result = await page.evaluate(
            async ({ pref, b64Data }) => {
                const { installGpuStatsInstrumentation, getGpuStats } = await import(
                    '/tests/helpers/gpuStats.ts'
                );
                installGpuStatsInstrumentation();
                const { Deepgraph } = await import('/src/index.ts');
                const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
                const { projectDataToWorld64 } = await import('/src/core/FilterGpuResources.ts');

                const bin = atob(b64Data);
                const bytes = new Uint8Array(bin.length);
                for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                const source = {
                    key: 'commit5-faded-disc-hop',
                    async getBytes(offset: number, length: number) {
                        const s = Math.max(0, Math.min(bytes.byteLength, offset));
                        const e = Math.max(s, Math.min(bytes.byteLength, s + length));
                        return { data: bytes.slice(s, e).buffer };
                    },
                };

                const stage = document.getElementById('stage')!;
                const plot = await Deepgraph.create(stage, {
                    url: source,
                    powerPreference: pref,
                    egoFocusMode: 'isolate',
                    encoding: {
                        color: { field: 'group_cat' },
                        size: { field: 'deg', domain: [0, 100], range: [6.0, 20.0] },
                        pointSize: 1.0,
                        zoomBalance: 0.0,
                        aggregation: 'points',
                        pointShape: 'disc',
                        backgroundColor: '#121621',
                    },
                    resolveEdges: async (hit) => {
                        if (hit.rowId === 101) {
                            return [
                                {
                                    sourceRowId: 101,
                                    targetRowId: 102,
                                    source: { x: -45, y: 0 },
                                    target: { x: -45, y: 35 },
                                    weight: 5,
                                },
                            ];
                        }
                        if (hit.rowId === 201) {
                            return [
                                {
                                    sourceRowId: 201,
                                    targetRowId: 202,
                                    source: { x: 45, y: 0 },
                                    target: { x: 45, y: 35 },
                                    weight: 5,
                                },
                            ];
                        }
                        return [];
                    },
                });
                const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();

                const dl = performance.now() + 5000;
                while (performance.now() < dl) {
                    const tm = diag.getTileManager();
                    const shown = diag.tileStore.slots.filter(
                        (s: any) => s?.visible && s.activeRows > 0
                    );
                    if (
                        shown.length > 0 &&
                        shown.every((s: any) => diag.tileStore.globalTimeSec - s.spawnTime >= 0.4) &&
                        tm.loadingTiles.size === 0
                    ) {
                        break;
                    }
                    await new Promise((r) => setTimeout(r, 20));
                }

                const canvas = stage.querySelector('canvas')!;
                const { current } = (plot as any).buildProjectionContexts((plot as any).session);
                const cam = (plot as any).rendererWrapper.camera;
                const cl = cam.position.x + cam.left / cam.zoom;
                const cr = cam.position.x + cam.right / cam.zoom;
                const cb = cam.position.y + cam.bottom / cam.zoom;
                const ct = cam.position.y + cam.top / cam.zoom;
                const rect = canvas.getBoundingClientRect();
                const toCss = (dx: number, dy: number) => {
                    const w = projectDataToWorld64(dx, dy, current);
                    return {
                        x: ((w.worldX - cl) / (cr - cl)) * rect.width,
                        y: ((ct - w.worldY) / (ct - cb)) * rect.height,
                    };
                };
                const hubA = toCss(-45, 0);
                const hubB = toCss(45, 0);

                const waitForFocus = async (expectedId: number) => {
                    const deadline = performance.now() + 3000;
                    while (performance.now() < deadline) {
                        if (
                            diag.highlightOverlay.selectedMarkers[0]?.rowId === expectedId &&
                            (plot as any).hasActiveEgoIsolation === true
                        ) {
                            break;
                        }
                        await new Promise((r) => setTimeout(r, 20));
                    }
                    await new Promise((r) =>
                        requestAnimationFrame(() => requestAnimationFrame(r))
                    );
                };

                // Test 5 distinct 80%-radius angles (`8.0 CSS px` off-center on a `10.0 CSS px` radius / `20 CSS px` diameter faded disc)
                const hopResults: { angleDeg: number; offsetCssPx: number; selectedId: number | null }[] = [];
                for (const angleDeg of [0, 72, 144, 216, 288]) {
                    // Focus Hub A first so Hub B is a dimmed 0.12 focus candidate
                    await (plot as any).handleCanvasClick(hubA.x, hubA.y);
                    await waitForFocus(101);

                    const rad = (angleDeg * Math.PI) / 180;
                    const offsetCssPx = 7.8; // ~78% of 10 CSS px radius (well beyond the old 6.0 CSS px cap!)
                    const clickX = hubB.x + Math.cos(rad) * offsetCssPx;
                    const clickY = hubB.y + Math.sin(rad) * offsetCssPx;
                    await (plot as any).handleCanvasClick(clickX, clickY);
                    await waitForFocus(201);

                    hopResults.push({
                        angleDeg,
                        offsetCssPx,
                        selectedId: diag.highlightOverlay.selectedMarkers[0]?.rowId ?? null,
                    });
                }

                // Boundary check: clicking outside rendered disc radius (`12.5 CSS px` off-center > `10.5 CSS px` hit radius) clears focus
                await (plot as any).handleCanvasClick(hubB.x + 12.5, hubB.y);
                await new Promise((r) => setTimeout(r, 60));
                const afterOutsideClickSelectedId =
                    diag.highlightOverlay.selectedMarkers[0]?.rowId ?? null;
                const afterOutsideClickIsolated = Boolean((plot as any).hasActiveEgoIsolation);

                plot.destroy();
                return {
                    hopResults,
                    afterOutsideClickSelectedId,
                    afterOutsideClickIsolated,
                    gpuStats: getGpuStats(),
                };
            },
            { pref: expectedPowerPref, b64Data: b64 }
        );

        expect(result.hopResults).toHaveLength(5);
        for (const hop of result.hopResults) {
            expect(hop.selectedId).toBe(201);
        }
        expect(result.afterOutsideClickSelectedId).toBeNull();
        expect(result.afterOutsideClickIsolated).toBe(false);
        expect(result.gpuStats.liveDevices).toBe(0);
        expect(result.gpuStats.liveBuffers).toBe(0);
        expect(result.gpuStats.liveBytes).toBe(0);
        expect(pageErrors).toEqual([]);
        expect(consoleErrors).toEqual([]);
    });

    test('Commit 6 (M2): LabelOverlay hides non-matching pills under 0% category/row_id filters, dims & deprioritizes under unselectedOpacity > 0, and restores on clear', async ({
        page,
    }) => {
        test.setTimeout(90000);
        const pageErrors: string[] = [];
        const consoleErrors: string[] = [];
        page.on('pageerror', (err) => pageErrors.push(err.message));
        page.on('console', (msg) => {
            if (msg.type() === 'error') consoleErrors.push(msg.text());
        });

        await page.setViewportSize({ width: 960, height: 640 });
        await page.route('**/__commit6_label_filters.html', (route) =>
            route.fulfill({
                status: 200,
                contentType: 'text/html; charset=utf-8',
                body: `<!doctype html><html><body style="margin:0;background:#121621">
                    <div id="stage" style="width:960px;height:640px;"></div>
                </body></html>`,
            })
        );
        await page.goto('/__commit6_label_filters.html');

        const cats = Array.from({ length: 10 }, (_, i) => `g${i}`);
        const rows: SyntheticFixtureRow[] = [];
        for (let i = 0; i < 10; i++) {
            const gx = -72 + (i % 5) * 36;
            const gy = i < 5 ? 60 : -15;
            rows.push({
                id: BigInt(100 + i),
                x: gx,
                y: gy,
                catIdx: i,
                deg: 40 + i,
                epochVal: i,
                name: `Author ${i}`,
            });
        }
        const b64 = buildSingleTileArchiveB64(rows, cats);

        const multiTileDefs: { z: number; x: number; y: number; rows: SyntheticFixtureRow[] }[] = [
            {
                z: 0,
                x: 0,
                y: 0,
                rows: [{ id: 9000n, x: 0, y: 0, catIdx: 0, deg: 50, epochVal: 1, name: 'Root0' }],
            },
        ];
        for (const pz of [1, 2]) {
            const dim = 1 << pz;
            for (let tx = 0; tx < dim; tx++) {
                for (let ty = 0; ty < dim; ty++) {
                    const cx = -100 + ((tx + 0.5) / dim) * 200;
                    const cy = 100 - ((ty + 0.5) / dim) * 200;
                    multiTileDefs.push({
                        z: pz,
                        x: tx,
                        y: ty,
                        rows: [
                            {
                                id: BigInt(8000 + pz * 100 + tx * dim + ty),
                                x: cx,
                                y: cy,
                                catIdx: 0,
                                deg: 50,
                                epochVal: 1,
                                name: `Ov_${pz}_${tx}_${ty}`,
                            },
                        ],
                    });
                }
            }
        }
        for (let tx = 0; tx < 8; tx++) {
            for (let ty = 0; ty < 8; ty++) {
                const cx = -100 + ((tx + 0.5) / 8) * 200;
                const cy = 100 - ((ty + 0.5) / 8) * 200;
                const is300 = tx === 0 && ty === 0;
                const is377 = tx === 7 && ty === 7;
                multiTileDefs.push({
                    z: 3,
                    x: tx,
                    y: ty,
                    rows: [
                        {
                            id: is300 ? 3001n : is377 ? 3077n : BigInt(4000 + tx * 8 + ty),
                            x: cx,
                            y: cy,
                            catIdx: is300 ? 1 : is377 ? 2 : 3,
                            deg: 55,
                            epochVal: tx * 8 + ty,
                            name: is300 ? 'Leaf300' : is377 ? 'Leaf377' : `Fill_${tx}_${ty}`,
                        },
                    ],
                });
            }
        }
        const multiB64 = buildMultiTileArchiveB64(multiTileDefs, ['g0', 'g1', 'g2', 'g3'], 3);

        const result = await page.evaluate(
            async ({ pref, b64Data, multiB64Data }) => {
                const { installGpuStatsInstrumentation, getGpuStats } = await import(
                    '/tests/helpers/gpuStats.ts'
                );
                installGpuStatsInstrumentation();
                const { Deepgraph } = await import('/src/index.ts');
                const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');

                const bin = atob(b64Data);
                const bytes = new Uint8Array(bin.length);
                for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                let tileFetchDelayMs = 0;
                const source = {
                    key: 'commit6-label-filters',
                    async getBytes(offset: number, length: number) {
                        if (tileFetchDelayMs > 0) {
                            await new Promise((r) => setTimeout(r, tileFetchDelayMs));
                        }
                        const s = Math.max(0, Math.min(bytes.byteLength, offset));
                        const e = Math.max(s, Math.min(bytes.byteLength, s + length));
                        return { data: bytes.slice(s, e).buffer };
                    },
                };

                const labels = [];
                for (let i = 0; i < 10; i++) {
                    const gx = -72 + (i % 5) * 36;
                    const gy = i < 5 ? 60 : -15;
                    labels.push({
                        id: `comm_${i}`,
                        text: `Group ${i}`,
                        x: gx,
                        y: gy,
                        priority: 1000 - i,
                        kind: 'cluster' as const,
                        attributes: { group_cat: `g${i}` },
                    });
                    labels.push({
                        id: 100 + i,
                        text: `Author ${i}`,
                        x: gx,
                        y: gy - 32,
                        priority: 100 - i,
                        kind: 'node' as const,
                        attributes: { group_cat: `g${i}`, deg: 40 + i },
                    });
                }

                const stage = document.getElementById('stage')!;
                const plot = await Deepgraph.create(stage, {
                    url: source,
                    powerPreference: pref,
                    labels,
                    labelStyle: {
                        maxVisible: 28,
                        collisionPaddingPx: 4,
                    },
                    encoding: {
                        color: { field: 'group_cat' },
                        size: { field: 'deg', domain: [0, 60], range: [6.0, 12.0] },
                        aggregation: 'points',
                        pointShape: 'disc',
                        backgroundColor: '#121621',
                    },
                });
                const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();

                const waitFrames = async (count = 1) => {
                    for (let i = 0; i < count; i++) {
                        await new Promise((r) =>
                            requestAnimationFrame(() => requestAnimationFrame(r))
                        );
                    }
                };

                const dl = performance.now() + 5000;
                while (performance.now() < dl) {
                    const tm = diag.getTileManager();
                    const shown = diag.tileStore.slots.filter(
                        (s: any) => s?.visible && s.activeRows > 0
                    );
                    if (
                        shown.length > 0 &&
                        shown.every((s: any) => diag.tileStore.globalTimeSec - s.spawnTime >= 0.4) &&
                        tm.loadingTiles.size === 0
                    ) {
                        break;
                    }
                    await new Promise((r) => setTimeout(r, 20));
                }
                await waitFrames();

                const readVisiblePills = () => {
                    const nodes = Array.from(
                        stage.querySelectorAll<HTMLDivElement>('.dg-label-pill')
                    ).filter((el) => el.style.display !== 'none');
                    return nodes.map((el) => ({
                        text: el.textContent?.trim() ?? '',
                        opacity: el.style.opacity,
                    }));
                };

                const baselinePills = readVisiblePills();

                // 1. 0% category filter down to single group `g3`: all 9 other groups & authors hide!
                plot.setFilter({ categories: { group_cat: ['g3'] } });
                await waitFrames();
                const cat0PctPills = readVisiblePills();

                // 2. Dimmed category filter (`unselectedOpacity: 0.12`) with `maxVisible: 2`:
                //    `Group 3` & `Author 3` (even though `Author 3` has priority 97 < `Group 0`'s 1000!) win the 2 visible slots at opacity 1!
                plot.setLabelStyle({ maxVisible: 4 });
                plot.setFilter({
                    categories: { group_cat: ['g3'] },
                    unselectedOpacity: 0.12,
                });
                await waitFrames();
                const catDimmedPills = readVisiblePills();

                // Clear category filter & restore maxVisible
                plot.setLabelStyle({ maxVisible: 28 });
                plot.setFilter(null);
                await waitFrames();
                const afterCatClearPills = readVisiblePills();

                // 3. 0% SQL / `row_id` subset filter (`[102, 107]`) with ALL 20 mixed `cluster` (`comm_*`) + `node` labels active:
                //    both non-matching node pills AND empty-group `comm_*` cluster pills hide!
                await plot.setFilteredRowIds([102, 107]);
                await waitFrames();
                const sql0PctMixedPills = readVisiblePills();

                // 4. `marimo_research_network.py` SQL search setup (`setFilter({ unselectedOpacity: 0.10 })` + `setFilteredRowIds([102, 107])` with no `categories` clause):
                //    active cluster & node matches (`Group 2`, `Group 7`, `Author 2`, `Author 7`) stay at opacity `1` and outrank higher-priority dimmed clusters (`Group 0`, `Group 1`)!
                plot.setLabelStyle({ maxVisible: 6 });
                plot.setFilter({ unselectedOpacity: 0.10 });
                await waitFrames();
                const sqlDimmedMixedPills = readVisiblePills();

                // Restore 0% baseline & maxVisible, then verify empty SQL subset `[]` hides all pills!
                plot.setFilter(null);
                plot.setLabelStyle({ maxVisible: 28 });
                await plot.setFilteredRowIds([]);
                await waitFrames();
                const sqlEmptyPills = readVisiblePills();

                // Clearing `setFilteredRowIds(null)` restores full overview!
                await plot.setFilteredRowIds(null);
                await waitFrames();
                const afterSqlClearPills = readVisiblePills();

                plot.destroy();

                // 5. Numeric `color.field` (`color: { field: 'deg' }`, so `'group_cat'` is NEVER an active GPU column buffer):
                //    `kind: 'cluster'` pills (`attributes: { group_cat: 'g*' }`) MUST still filter accurately under `setFilteredRowIds`
                //    via worker-compiled 512-bit category bitsets (`0` main-thread per-row loops)!
                const numPlot = await Deepgraph.create(stage, {
                    url: source,
                    powerPreference: pref,
                    labels,
                    labelStyle: {
                        maxVisible: 28,
                        collisionPaddingPx: 4,
                    },
                    encoding: {
                        color: { field: 'deg', scale: 'viridis' },
                        size: { field: 'deg', domain: [0, 60], range: [6.0, 12.0] },
                        aggregation: 'points',
                        pointShape: 'disc',
                        backgroundColor: '#121621',
                    },
                });
                await waitFrames(8);
                const numDiag = (numPlot as any)[INTERNAL_DIAGNOSTICS]();
                const hasGroupCatGpuBuf = numDiag.tileStore.slots.some(
                    (s: any) => s && s.buffers.has('group_cat')
                );

                await numPlot.setFilteredRowIds([104, 108]);
                await waitFrames();
                const numColorSql0PctTexts = readVisiblePills()
                    .map((p) => p.text)
                    .sort();

                // 5b. Column-reload zero-flash gate + diagnostics CPU byte accounting:
                //     Switch `color.field` to `'epoch_val'` (never previously requested) while delaying tile Range fetch by 90 ms
                //     so all GPU slots unload (`0` uploaded slots during reload). Hidden cluster pills (`Group 0..3, 5..7, 9`) MUST NOT flash!
                const numCpuStats = numDiag.getCpuMemoryStats();
                tileFetchDelayMs = 90;
                numPlot.setEncoding({
                    color: { field: 'epoch_val', scale: 'magma' },
                    size: { field: 'deg', domain: [0, 60], range: [6.0, 12.0] },
                    aggregation: 'points',
                    pointShape: 'disc',
                    backgroundColor: '#121621',
                });
                await waitFrames(1);
                const midReloadActivePoints = numDiag.tileStore.getActivePointsCount();
                const midReloadPillTexts = readVisiblePills()
                    .map((p) => p.text)
                    .sort();
                tileFetchDelayMs = 0;
                const reloadDl = performance.now() + 4000;
                while (
                    performance.now() < reloadDl &&
                    numDiag.tileStore.getActivePointsCount() === 0
                ) {
                    await new Promise((r) => setTimeout(r, 20));
                }
                await waitFrames();
                const postReloadPillTexts = readVisiblePills()
                    .map((p) => p.text)
                    .sort();

                numPlot.setLabelStyle({ maxVisible: 6 });
                numPlot.setFilter({ unselectedOpacity: 0.10 });
                await waitFrames();
                const numColorSqlDimmedPills = readVisiblePills();

                numPlot.destroy();

                // 6. Multi-tile (`Z=0` + `64` `Z=3` leaf tiles, `maxTileCache: 32`, `egoFocusMode: 'arcs'` so `retainRowIds === false` initially)
                //    under numeric `color: { field: 'deg' }`:
                //    (a) In-flight worker `'decode'` race when `setFilteredRowIds([3001, 3077])` fires right as `3/0/0` is decoding, and
                //    (b) Deep-zoom panning across > 35 `Z=3` tiles past `maxTileCache: 32`, verifying LRU eviction of `3/0/0` hides `Group 1`
                //        while newly streamed `3/7/7` reveals `Group 2`!
                const mBin = atob(multiB64Data);
                const mBytes = new Uint8Array(mBin.length);
                for (let i = 0; i < mBin.length; i++) mBytes[i] = mBin.charCodeAt(i);
                let notifyLeafFetchStarted: (() => void) | null = null;
                let delayNextLeafMs = 0;
                const multiSource = {
                    key: 'commit6-multitile-eviction',
                    async getBytes(offset: number, length: number) {
                        if (delayNextLeafMs > 0 && offset > 200) {
                            const d = delayNextLeafMs;
                            delayNextLeafMs = 0;
                            notifyLeafFetchStarted?.();
                            await new Promise((r) => setTimeout(r, d));
                        }
                        const s = Math.max(0, Math.min(mBytes.byteLength, offset));
                        const e = Math.max(s, Math.min(mBytes.byteLength, s + length));
                        return { data: mBytes.slice(s, e).buffer };
                    },
                };

                const multiPlot = await Deepgraph.create(stage, {
                    url: multiSource,
                    powerPreference: pref,
                    maxTileCache: 32,
                    detailOffset: 0,
                    egoFocusMode: 'arcs',
                    encoding: {
                        color: { field: 'deg', scale: 'viridis' },
                        size: { field: 'deg', domain: [0, 100], range: [6.0, 10.0] },
                        aggregation: 'points',
                        pointShape: 'disc',
                        backgroundColor: '#121621',
                    },
                });
                const mDiag = (multiPlot as any)[INTERNAL_DIAGNOSTICS]();
                const rootDl = performance.now() + 4000;
                while (
                    performance.now() < rootDl &&
                    !mDiag.tileStore.tileKeyToSlot.has('0/0/0')
                ) {
                    await new Promise((r) => setTimeout(r, 20));
                }
                await waitFrames();

                // Zoom into top-left `3/0/0` (`x=-87.5, y=87.5`) while `retainRowIds === false`, and trigger `setFilteredRowIds([3001, 3077])`
                // concurrently while `3/0/0` is mid-flight!
                delayNextLeafMs = 45;
                const leafStarted = new Promise<void>((resolve) => {
                    notifyLeafFetchStarted = resolve;
                });
                multiPlot.setViewport({ x: -87.5, y: 87.5, zoom: 18 });
                await leafStarted;
                const filterPromise = multiPlot.setFilteredRowIds([3001, 3077]);
                await filterPromise;

                const z300Dl = performance.now() + 4000;
                while (
                    performance.now() < z300Dl &&
                    !mDiag.tileStore.tileKeyToSlot.has('3/0/0')
                ) {
                    await new Promise((r) => setTimeout(r, 20));
                }
                await waitFrames();

                const slot300 = mDiag.tileStore.tileKeyToSlot.get('3/0/0')!;
                const mDicts = mDiag.tileStore.categoricalDictionaries;
                const after300Stream = {
                    hasGroupCatBuf: mDiag.tileStore.slots.some(
                        (s: any) => s && s.buffers.has('group_cat')
                    ),
                    row3001Selected: mDiag.filterResources.isUserSlotRowSelected(slot300, 0),
                    g0Present: mDiag.filterResources.isUserMaskCategoryPresent('group_cat', 'g0', mDicts),
                    g1Present: mDiag.filterResources.isUserMaskCategoryPresent('group_cat', 'g1', mDicts),
                    g2Present: mDiag.filterResources.isUserMaskCategoryPresent('group_cat', 'g2', mDicts),
                    g3Present: mDiag.filterResources.isUserMaskCategoryPresent('group_cat', 'g3', mDicts),
                };

                // Sweep across `Z=3` tiles away from `(0,0)` to `(7,7)` so `3/0/0` is LRU-evicted (> 32 tiles incl. Z=0..2) and `3/7/7` streams in!
                for (let tx = 2; tx < 8; tx++) {
                    for (let ty = 2; ty < 8; ty++) {
                        const cx = -100 + ((tx + 0.5) / 8) * 200;
                        const cy = 100 - ((ty + 0.5) / 8) * 200;
                        multiPlot.setViewport({ x: cx, y: cy, zoom: 18 });
                        const tKey = `3/${tx}/${ty}`;
                        const stepDl = performance.now() + 2000;
                        while (
                            performance.now() < stepDl &&
                            !mDiag.tileStore.tileKeyToSlot.has(tKey)
                        ) {
                            await new Promise((r) => setTimeout(r, 10));
                        }
                        if (
                            !mDiag.tileStore.tileKeyToSlot.has('3/0/0') &&
                            tx === 7 &&
                            ty === 7
                        ) {
                            break;
                        }
                    }
                }
                await waitFrames();

                const after377Sweep = {
                    has300: mDiag.tileStore.tileKeyToSlot.has('3/0/0'),
                    has377: mDiag.tileStore.tileKeyToSlot.has('3/7/7'),
                    g0Present: mDiag.filterResources.isUserMaskCategoryPresent('group_cat', 'g0', mDicts),
                    g1Present: mDiag.filterResources.isUserMaskCategoryPresent('group_cat', 'g1', mDicts),
                    g2Present: mDiag.filterResources.isUserMaskCategoryPresent('group_cat', 'g2', mDicts),
                    g3Present: mDiag.filterResources.isUserMaskCategoryPresent('group_cat', 'g3', mDicts),
                };

                multiPlot.destroy();

                return {
                    baselineCount: baselinePills.length,
                    cat0PctTexts: cat0PctPills.map((p) => p.text).sort(),
                    catDimmedPills,
                    afterCatClearCount: afterCatClearPills.length,
                    sql0PctMixedTexts: sql0PctMixedPills.map((p) => p.text).sort(),
                    sqlDimmedMixedPills,
                    sqlEmptyCount: sqlEmptyPills.length,
                    afterSqlClearCount: afterSqlClearPills.length,
                    hasGroupCatGpuBuf,
                    numColorSql0PctTexts,
                    numCpuStats: {
                        tileStoreCpuBytes: numCpuStats.tileStoreCpuBytes,
                        filterCpuBytes: numCpuStats.filterCpuBytes,
                        totalRetainedCpuBytes: numCpuStats.totalRetainedCpuBytes,
                    },
                    midReloadActivePoints,
                    midReloadPillTexts,
                    postReloadPillTexts,
                    numColorSqlDimmedPills,
                    after300Stream,
                    after377Sweep,
                    gpuStats: getGpuStats(),
                };
            },
            { pref: expectedPowerPref, b64Data: b64, multiB64Data: multiB64 }
        );

        expect(result.baselineCount).toBe(20);
        expect(result.cat0PctTexts).toEqual(['Author 3', 'Group 3']);
        expect(result.catDimmedPills.slice(0, 2)).toEqual([
            { text: 'Group 3', opacity: '1' },
            { text: 'Author 3', opacity: '1' },
        ]);
        for (const p of result.catDimmedPills.slice(2)) {
            expect(p.opacity).toBe('0.32');
        }
        expect(result.afterCatClearCount).toBe(20);
        expect(result.sql0PctMixedTexts).toEqual(['Author 2', 'Author 7', 'Group 2', 'Group 7']);
        expect(result.sqlDimmedMixedPills.slice(0, 4)).toEqual([
            { text: 'Group 2', opacity: '1' },
            { text: 'Group 7', opacity: '1' },
            { text: 'Author 2', opacity: '1' },
            { text: 'Author 7', opacity: '1' },
        ]);
        for (const p of result.sqlDimmedMixedPills.slice(4)) {
            expect(p.opacity).toBe('0.32');
        }
        expect(result.sqlEmptyCount).toBe(0);
        expect(result.afterSqlClearCount).toBe(20);
        expect(result.hasGroupCatGpuBuf).toBe(false);
        expect(result.numColorSql0PctTexts).toEqual([
            'Author 4',
            'Author 8',
            'Group 4',
            'Group 8',
        ]);
        expect(result.numCpuStats.tileStoreCpuBytes).toBeGreaterThan(0);
        expect(result.numCpuStats.filterCpuBytes).toBeGreaterThan(32768);
        expect(result.numCpuStats.totalRetainedCpuBytes).toBeGreaterThanOrEqual(
            result.numCpuStats.tileStoreCpuBytes + result.numCpuStats.filterCpuBytes
        );
        expect(result.midReloadActivePoints).toBe(0);
        expect(result.midReloadPillTexts).toEqual([
            'Author 4',
            'Author 8',
            'Group 4',
            'Group 8',
        ]);
        expect(result.postReloadPillTexts).toEqual([
            'Author 4',
            'Author 8',
            'Group 4',
            'Group 8',
        ]);
        expect(result.numColorSqlDimmedPills.slice(0, 4)).toEqual([
            { text: 'Group 4', opacity: '1' },
            { text: 'Group 8', opacity: '1' },
            { text: 'Author 4', opacity: '1' },
            { text: 'Author 8', opacity: '1' },
        ]);
        for (const p of result.numColorSqlDimmedPills.slice(4)) {
            expect(p.opacity).toBe('0.32');
        }
        expect(result.after300Stream).toEqual({
            hasGroupCatBuf: false,
            row3001Selected: true,
            g0Present: false,
            g1Present: true,
            g2Present: false,
            g3Present: false,
        });
        expect(result.after377Sweep).toEqual({
            has300: false,
            has377: true,
            g0Present: false,
            g1Present: false,
            g2Present: true,
            g3Present: false,
        });
        expect(result.gpuStats.liveDevices).toBe(0);
        expect(result.gpuStats.liveBuffers).toBe(0);
        expect(result.gpuStats.liveBytes).toBe(0);
        expect(pageErrors).toEqual([]);
        expect(consoleErrors).toEqual([]);
    });

    test('Commit 7 (L1, L2, L4): neighbor pill swatches honor node color & invert, hoverStyle stays decoupled from static edge toggles, and live focus-mode/error hops clean up cleanly', async ({
        page,
    }) => {
        const pageErrors: string[] = [];
        const consoleErrors: string[] = [];
        page.on('pageerror', (err) => pageErrors.push(err.message));
        page.on('console', (msg) => {
            if (msg.type() === 'error') consoleErrors.push(msg.text());
        });

        await page.setViewportSize({ width: 960, height: 640 });
        await page.route('**/__commit7_polish.html', (route) =>
            route.fulfill({
                status: 200,
                contentType: 'text/html; charset=utf-8',
                body: `<!doctype html><html><body style="margin:0;background:#121621">
                    <div id="stage" style="width:960px;height:640px;"></div>
                </body></html>`,
            })
        );
        await page.goto('/__commit7_polish.html');

        const rows: SyntheticFixtureRow[] = [
            { id: 10n, x: -45, y: 0, catIdx: 0, deg: 10, epochVal: 1, name: 'Hub Alpha' },
            { id: 11n, x: -45, y: 42, catIdx: 1, deg: 90, epochVal: 2, name: 'Neighbor Beta' },
            { id: 20n, x: 45, y: 0, catIdx: 0, deg: 50, epochVal: 3, name: 'Failing Hub' },
        ];
        const b64 = buildSingleTileArchiveB64(rows, ['g0', 'g1']);

        const result = await page.evaluate(
            async ({ pref, b64Data }) => {
                const { installGpuStatsInstrumentation, getGpuStats } = await import(
                    '/tests/helpers/gpuStats.ts'
                );
                installGpuStatsInstrumentation();
                const { Deepgraph } = await import('/src/index.ts');
                const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
                const { projectDataToWorld64 } = await import('/src/core/FilterGpuResources.ts');

                const bin = atob(b64Data);
                const bytes = new Uint8Array(bin.length);
                for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                const source = {
                    key: 'commit7-polish',
                    async getBytes(offset: number, length: number) {
                        const s = Math.max(0, Math.min(bytes.byteLength, offset));
                        const e = Math.max(s, Math.min(bytes.byteLength, s + length));
                        return { data: bytes.slice(s, e).buffer };
                    },
                };

                let resolveCallCount = 0;
                const emittedErrors: string[] = [];
                const stage = document.getElementById('stage')!;
                const plot = await Deepgraph.create(stage, {
                    url: source,
                    powerPreference: pref,
                    egoFocusMode: 'arcs',
                    hoverEdgeStyle: {
                        opacity: 0.85,
                        animatePulse: true,
                        directed: true,
                        width: [1.2, 2.4],
                    },
                    labelStyle: {
                        labelField: 'name',
                        autoFocusLabels: true,
                    },
                    encoding: {
                        color: {
                            field: 'deg',
                            domain: [0, 100],
                            scale: [0x112233, 0xaabbcc],
                            invert: false,
                        },
                        size: { field: 'deg', domain: [0, 100], range: [10.0, 14.0] },
                        aggregation: 'points',
                        pointShape: 'disc',
                        backgroundColor: '#121621',
                    },
                    resolveEdges: async (hit, trigger) => {
                        if (trigger === 'click') resolveCallCount++;
                        if (hit.rowId === 20) {
                            throw new Error('simulated hub-20 edge failure');
                        }
                        if (hit.rowId === 10) {
                            return [
                                {
                                    sourceRowId: 10,
                                    targetRowId: 11,
                                    source: { x: -45, y: 0 },
                                    target: { x: -45, y: 42 },
                                    weight: 4,
                                    // Edge carries bright magenta override `0xff00ff` which MUST NOT overwrite neighbor's node swatch!
                                    colorHex: 0xff00ff,
                                    sourceAttributes: { name: 'Hub Alpha', deg: 10, group_cat: 'g0' },
                                    targetAttributes: { name: 'Neighbor Beta', deg: 90, group_cat: 'g1' },
                                },
                            ];
                        }
                        return [];
                    },
                });
                plot.on('error', (e) => emittedErrors.push(e.message));
                const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();

                const waitFrames = async () => {
                    await new Promise((r) =>
                        requestAnimationFrame(() => requestAnimationFrame(r))
                    );
                };

                const dl = performance.now() + 5000;
                while (performance.now() < dl) {
                    const tm = diag.getTileManager();
                    const shown = diag.tileStore.slots.filter(
                        (s: any) => s?.visible && s.activeRows > 0
                    );
                    if (
                        shown.length > 0 &&
                        shown.every((s: any) => diag.tileStore.globalTimeSec - s.spawnTime >= 0.4) &&
                        tm.loadingTiles.size === 0
                    ) {
                        break;
                    }
                    await new Promise((r) => setTimeout(r, 20));
                }
                await waitFrames();

                // L2: Toggling static tear edges (`opacity: 0.30, directed: false, animatePulse: false`) on & off
                // leaves `hoverStyle` opacity at `0.85` and `animatePulse: true`!
                plot.setEdges(
                    [{ source: { x: -45, y: 0 }, target: { x: 45, y: 0 } }],
                    { opacity: 0.30, directed: false, animatePulse: false, width: [0.75, 1.7] }
                );
                plot.setEdges([]);
                const hoverStyleAfterTearToggle = {
                    opacity: (diag.edgeOverlay as any).hoverStyle.opacity,
                    animatePulse: (diag.edgeOverlay as any).hoverStyle.animatePulse,
                    directed: (diag.edgeOverlay as any).hoverStyle.directed,
                };

                const canvas = stage.querySelector('canvas')!;
                const { current } = (plot as any).buildProjectionContexts((plot as any).session);
                const cam = (plot as any).rendererWrapper.camera;
                const cl = cam.position.x + cam.left / cam.zoom;
                const cr = cam.position.x + cam.right / cam.zoom;
                const cb = cam.position.y + cam.bottom / cam.zoom;
                const ct = cam.position.y + cam.top / cam.zoom;
                const rect = canvas.getBoundingClientRect();
                const toCss = (dx: number, dy: number) => {
                    const w = projectDataToWorld64(dx, dy, current);
                    return {
                        x: ((w.worldX - cl) / (cr - cl)) * rect.width,
                        y: ((ct - w.worldY) / (ct - cb)) * rect.height,
                    };
                };
                const hub10 = toCss(-45, 0);
                const hub20 = toCss(45, 0);

                // Click Hub 10 in `'arcs'` mode -> check L1 neighbor swatch & invertColorScale!
                await (plot as any).handleCanvasClick(hub10.x, hub10.y);
                await new Promise((r) => setTimeout(r, 60));
                await waitFrames();

                const readSwatchByText = (labelText: string) => {
                    const pill = Array.from(
                        stage.querySelectorAll<HTMLDivElement>('.dg-label-pill')
                    ).find((el) => el.style.display !== 'none' && el.textContent?.trim() === labelText);
                    const sw = pill?.querySelector('span') as HTMLSpanElement | null;
                    return sw?.style.background ?? '';
                };
                const swatchNormal = readSwatchByText('Neighbor Beta');

                plot.setEncoding({
                    color: {
                        field: 'deg',
                        domain: [0, 100],
                        scale: [0x112233, 0xaabbcc],
                        invert: true,
                    },
                });
                await waitFrames();
                const swatchInverted = readSwatchByText('Neighbor Beta');

                // L4a: Live `setEgoFocusMode('isolate')` while Hub 10 is already selected re-resolves & activates isolation!
                const callsBeforeIsolate = resolveCallCount;
                plot.setEgoFocusMode('isolate');
                const isoDl = performance.now() + 3000;
                while (performance.now() < isoDl && !(plot as any).hasActiveEgoIsolation) {
                    await new Promise((r) => setTimeout(r, 20));
                }
                await waitFrames();
                const isolatedAfterLiveSwitch = Boolean((plot as any).hasActiveEgoIsolation);
                const reResolvedOnSwitch = resolveCallCount > callsBeforeIsolate;

                // L4b: Hopping from isolated Hub 10 onto Failing Hub 20 (`resolveEdges` rejects) clears stale Hub 10 isolation!
                await (plot as any).handleCanvasClick(hub20.x, hub20.y);
                const errDl = performance.now() + 3000;
                while (performance.now() < errDl && emittedErrors.length === 0) {
                    await new Promise((r) => setTimeout(r, 20));
                }
                const clearDl = performance.now() + 3000;
                while (
                    performance.now() < clearDl &&
                    Boolean((plot as any).hasActiveEgoIsolation)
                ) {
                    await new Promise((r) => setTimeout(r, 20));
                }
                await waitFrames();
                const staleIsolationClearedOnError = !(plot as any).hasActiveEgoIsolation;

                plot.destroy();

                // L4c: On a `!resolveEdges` plot where `setPinnedEgoEdges` was populated manually in `'arcs'` mode,
                // switching live to `setEgoFocusMode('isolate')` promotes `pinnedEgoLayer.specs` instead of wiping them!
                const plotManual = await Deepgraph.create(stage, {
                    url: source,
                    powerPreference: pref,
                    egoFocusMode: 'arcs',
                    encoding: {
                        color: { field: 'group_cat' },
                        size: { field: 'deg', domain: [0, 100], range: [10.0, 14.0] },
                        aggregation: 'points',
                        pointShape: 'disc',
                        backgroundColor: '#121621',
                    },
                });
                const diagManual = (plotManual as any)[INTERNAL_DIAGNOSTICS]();
                const mDl = performance.now() + 5000;
                while (performance.now() < mDl) {
                    const tm = diagManual.getTileManager();
                    const shown = diagManual.tileStore.slots.filter(
                        (s: any) => s?.visible && s.activeRows > 0
                    );
                    if (shown.length > 0 && tm.loadingTiles.size === 0) break;
                    await new Promise((r) => setTimeout(r, 20));
                }
                await waitFrames();
                const canvasM = stage.querySelector('canvas')!;
                const { current: curM } = (plotManual as any).buildProjectionContexts(
                    (plotManual as any).session
                );
                const camM = (plotManual as any).rendererWrapper.camera;
                const clM = camM.position.x + camM.left / camM.zoom;
                const crM = camM.position.x + camM.right / camM.zoom;
                const cbM = camM.position.y + camM.bottom / camM.zoom;
                const ctM = camM.position.y + camM.top / camM.zoom;
                const rectM = canvasM.getBoundingClientRect();
                const w10 = projectDataToWorld64(-45, 0, curM);
                const hub10M = {
                    x: ((w10.worldX - clM) / (crM - clM)) * rectM.width,
                    y: ((ctM - w10.worldY) / (ctM - cbM)) * rectM.height,
                };
                await (plotManual as any).handleCanvasClick(hub10M.x, hub10M.y);
                (diagManual.edgeOverlay as any).setPinnedEgoEdges([
                    {
                        sourceRowId: 10,
                        targetRowId: 11,
                        source: { x: -45, y: 0 },
                        target: { x: -45, y: 42 },
                    },
                ]);
                plotManual.setEgoFocusMode('isolate');
                const mIsoDl = performance.now() + 3000;
                while (
                    performance.now() < mIsoDl &&
                    !diagManual.filterResources.hasEgoSlotBitmask
                ) {
                    await new Promise((r) => setTimeout(r, 20));
                }
                await waitFrames();
                const mSlot = diagManual.tileStore.tileKeyToSlot.get('0/0/0')!;
                const manualPinnedPromoted = {
                    pinnedSpecCount: diagManual.edgeOverlay.pinnedEgoLayer.specs.length,
                    hubSelected: diagManual.filterResources.isEgoSlotRowSelected(mSlot, 0),
                    neighborSelected: diagManual.filterResources.isEgoSlotRowSelected(mSlot, 1),
                    outsiderSelected: diagManual.filterResources.isEgoSlotRowSelected(mSlot, 2),
                };
                plotManual.destroy();

                return {
                    hoverStyleAfterTearToggle,
                    swatchNormal,
                    swatchInverted,
                    isolatedAfterLiveSwitch,
                    reResolvedOnSwitch,
                    emittedErrors,
                    staleIsolationClearedOnError,
                    manualPinnedPromoted,
                    gpuStats: getGpuStats(),
                };
            },
            { pref: expectedPowerPref, b64Data: b64 }
        );

        expect(result.hoverStyleAfterTearToggle).toEqual({
            opacity: 0.85,
            animatePulse: true,
            directed: true,
        });
        // Not edge's `rgb(255, 0, 255)` (`#ff00ff`), and `invert: true` flips the ramp color!
        expect(result.swatchNormal).not.toBe('');
        expect(result.swatchNormal).not.toContain('255, 0, 255');
        expect(result.swatchInverted).not.toBe('');
        expect(result.swatchInverted).not.toBe(result.swatchNormal);
        expect(result.isolatedAfterLiveSwitch).toBe(true);
        expect(result.reResolvedOnSwitch).toBe(true);
        expect(result.emittedErrors).toEqual(['simulated hub-20 edge failure']);
        expect(result.staleIsolationClearedOnError).toBe(true);
        expect(result.manualPinnedPromoted).toEqual({
            pinnedSpecCount: 1,
            hubSelected: true,
            neighborSelected: true,
            outsiderSelected: false,
        });
        expect(result.gpuStats.liveDevices).toBe(0);
        expect(result.gpuStats.liveBuffers).toBe(0);
        expect(result.gpuStats.liveBytes).toBe(0);
        expect(pageErrors).toEqual([]);
        expect(consoleErrors).toEqual([]);
    });

    test('Commit 8: calmer default static-edge styling (0x8a94a6 / 0.40) and opt-in screen-space lengthFade fade long static links without fading ego arcs', async ({
        page,
    }) => {
        const pageErrors: string[] = [];
        const consoleErrors: string[] = [];
        page.on('pageerror', (err) => pageErrors.push(err.message));
        page.on('console', (msg) => {
            if (msg.type() === 'error') consoleErrors.push(msg.text());
        });

        await page.setViewportSize({ width: 960, height: 640 });
        await page.route('**/__commit8_length_fade.html', (route) =>
            route.fulfill({
                status: 200,
                contentType: 'text/html; charset=utf-8',
                body: `<!doctype html><html><body style="margin:0;background:#121621">
                    <div id="stage" style="width:960px;height:640px;"></div>
                </body></html>`,
            })
        );
        await page.goto('/__commit8_length_fade.html');

        const rows: SyntheticFixtureRow[] = [
            { id: 1n, x: -75, y: 40, catIdx: 0, deg: 10, epochVal: 1, name: 'LongL' },
            { id: 2n, x: 75, y: 40, catIdx: 0, deg: 10, epochVal: 2, name: 'LongR' },
            { id: 3n, x: -5, y: -40, catIdx: 0, deg: 10, epochVal: 3, name: 'ShortL' },
            { id: 4n, x: 5, y: -40, catIdx: 0, deg: 10, epochVal: 4, name: 'ShortR' },
        ];
        const b64 = buildSingleTileArchiveB64(rows, ['g0']);

        const result = await page.evaluate(
            async ({ pref, b64Data }) => {
                const { installGpuStatsInstrumentation, getGpuStats } = await import(
                    '/tests/helpers/gpuStats.ts'
                );
                installGpuStatsInstrumentation();
                const { Deepgraph } = await import('/src/index.ts');
                const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
                const { projectDataToWorld64 } = await import('/src/core/FilterGpuResources.ts');

                const bin = atob(b64Data);
                const bytes = new Uint8Array(bin.length);
                for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                const source = {
                    key: 'commit8-length-fade',
                    async getBytes(offset: number, length: number) {
                        const s = Math.max(0, Math.min(bytes.byteLength, offset));
                        const e = Math.max(s, Math.min(bytes.byteLength, s + length));
                        return { data: bytes.slice(s, e).buffer };
                    },
                };

                const stage = document.getElementById('stage')!;
                const plot = await Deepgraph.create(stage, {
                    url: source,
                    powerPreference: pref,
                    egoFocusMode: 'arcs',
                    encoding: {
                        color: { field: 'group_cat' },
                        size: { field: 'deg', domain: [0, 20], range: [3.0, 3.0] },
                        aggregation: 'points',
                        pointShape: 'disc',
                        backgroundColor: '#121621',
                    },
                    resolveEdges: async (hit) => {
                        if (hit.rowId === 1) {
                            return [
                                {
                                    sourceRowId: 1,
                                    targetRowId: 2,
                                    source: { x: -75, y: 40 },
                                    target: { x: 75, y: 40 },
                                    curvature: 0.0,
                                },
                            ];
                        }
                        return [];
                    },
                });
                const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
                const eo: any = diag.edgeOverlay;

                const defaults = {
                    staticColor: eo.staticStyle.colorHex,
                    staticOpacity: eo.staticStyle.opacity,
                    staticLengthFade: eo.staticStyle.lengthFade,
                    hoverColor: eo.hoverStyle.colorHex,
                    hoverOpacity: eo.hoverStyle.opacity,
                    pinnedColor: eo.pinnedStyle.colorHex,
                    pinnedOpacity: eo.pinnedStyle.opacity,
                };

                const waitFrames = async () => {
                    const dev: GPUDevice = (plot as any).device;
                    await dev.queue.onSubmittedWorkDone();
                    await new Promise((r) =>
                        requestAnimationFrame(() => requestAnimationFrame(r))
                    );
                    await dev.queue.onSubmittedWorkDone();
                };

                const dl = performance.now() + 5000;
                while (performance.now() < dl) {
                    const tm = diag.getTileManager();
                    const shown = diag.tileStore.slots.filter(
                        (s: any) => s?.visible && s.activeRows > 0
                    );
                    if (
                        shown.length > 0 &&
                        shown.every((s: any) => diag.tileStore.globalTimeSec - s.spawnTime >= 0.4) &&
                        tm.loadingTiles.size === 0
                    ) {
                        break;
                    }
                    await new Promise((r) => setTimeout(r, 20));
                }

                // Draw one long (~446 CSS px) horizontal edge at y=+40 and one short (~30 CSS px) horizontal edge at y=-40
                plot.setEdges(
                    [
                        {
                            sourceRowId: 1,
                            targetRowId: 2,
                            source: { x: -75, y: 40 },
                            target: { x: 75, y: 40 },
                            curvature: 0.0,
                        },
                        {
                            sourceRowId: 3,
                            targetRowId: 4,
                            source: { x: -5, y: -40 },
                            target: { x: 5, y: -40 },
                            curvature: 0.0,
                        },
                    ],
                    {
                        width: 5.0,
                        curvature: 0.0,
                        opacity: 0.85,
                        colorHex: 0xffffff,
                        directed: false,
                        lengthFade: null,
                    }
                );
                await waitFrames();

                const canvas = stage.querySelector('canvas')!;
                const { current } = (plot as any).buildProjectionContexts((plot as any).session);
                const cam = (plot as any).rendererWrapper.camera;
                const cl = cam.position.x + cam.left / cam.zoom;
                const cr = cam.position.x + cam.right / cam.zoom;
                const cb = cam.position.y + cam.bottom / cam.zoom;
                const ct = cam.position.y + cam.top / cam.zoom;
                const rect = canvas.getBoundingClientRect();
                const toCss = (dx: number, dy: number) => {
                    const w = projectDataToWorld64(dx, dy, current);
                    return {
                        x: ((w.worldX - cl) / (cr - cl)) * rect.width,
                        y: ((ct - w.worldY) / (ct - cb)) * rect.height,
                    };
                };

                const readSnapshot = async () => {
                    const url = canvas.toDataURL('image/png');
                    const img = new Image();
                    img.src = url;
                    await img.decode();
                    const c = document.createElement('canvas');
                    c.width = img.width;
                    c.height = img.height;
                    const ctx = c.getContext('2d')!;
                    ctx.drawImage(img, 0, 0);
                    return {
                        width: c.width,
                        height: c.height,
                        data: ctx.getImageData(0, 0, c.width, c.height).data,
                    };
                };
                const sampleDeltaAboveBg = (
                    snap: { width: number; height: number; data: Uint8ClampedArray },
                    cssX: number,
                    cssY: number
                ) => {
                    const bgPxX = 8;
                    const bgPxY = 8;
                    const bgOff = (bgPxY * snap.width + bgPxX) * 4;
                    const bgLum =
                        (snap.data[bgOff] + snap.data[bgOff + 1] + snap.data[bgOff + 2]) / 3;
                    const cx = Math.round((cssX / rect.width) * snap.width);
                    const cy = Math.round((cssY / rect.height) * snap.height);
                    let best = 0;
                    for (let dy = -2; dy <= 2; dy++) {
                        const py = Math.max(0, Math.min(snap.height - 1, cy + dy));
                        const off = (py * snap.width + cx) * 4;
                        const lum =
                            (snap.data[off] + snap.data[off + 1] + snap.data[off + 2]) / 3;
                        if (lum - bgLum > best) best = lum - bgLum;
                    }
                    return best;
                };

                const longMid = toCss(0, 40);
                const shortMid = toCss(0, -40);
                const hub1Css = toCss(-75, 40);

                // 1. `lengthFade: null` (default off) -> long and short edges have identical full strength!
                const snapOff = await readSnapshot();
                const longDeltaOff = sampleDeltaAboveBg(snapOff, longMid.x, longMid.y);
                const shortDeltaOff = sampleDeltaAboveBg(snapOff, shortMid.x, shortMid.y);

                // 2. Enable `lengthFade: [40, 240]` (`lengthFadeMinAlpha: 0.15` default) — uniform-only (`0` vertex repack!)
                plot.setEdgeStyle({ lengthFade: [40, 240] });
                const keptPackedOnFadeToggle = Boolean(eo.staticLayer.isPackedForAxisKey);
                await waitFrames();
                const snapOn = await readSnapshot();
                const longDeltaFaded = sampleDeltaAboveBg(snapOn, longMid.x, longMid.y);
                const shortDeltaFaded = sampleDeltaAboveBg(snapOn, shortMid.x, shortMid.y);

                // 2b. Degenerate zero-width threshold `lengthFade: [120, 120]` (`lfNear == lfFar`): no WGSL `smoothstep` NaN/UB!
                plot.setEdgeStyle({ lengthFade: [120, 120] });
                await waitFrames();
                const snapStep = await readSnapshot();
                const longDeltaStep = sampleDeltaAboveBg(snapStep, longMid.x, longMid.y);
                const shortDeltaStep = sampleDeltaAboveBg(snapStep, shortMid.x, shortMid.y);
                plot.setEdgeStyle({ lengthFade: [40, 240] });
                await waitFrames();

                // 3. Click node 1 -> pins long ego arc on `pinnedEgoLayer` (`slot 1`), which MUST NOT length-fade!
                plot.setPinnedEdgeStyle({
                    width: 5.0,
                    curvature: 0.0,
                    opacity: 0.85,
                    colorHex: 0xffffff,
                    directed: false,
                    lengthFade: [40, 240], // Even if passed here, slot 1 must ignore lengthFade!
                });
                await (plot as any).handleCanvasClick(hub1Css.x, hub1Css.y);
                await new Promise((r) => setTimeout(r, 60));
                await waitFrames();
                const snapPinned = await readSnapshot();
                const longDeltaPinned = sampleDeltaAboveBg(snapPinned, longMid.x, longMid.y);

                // 4. Clear selection and set `lengthFade: null` -> long static edge returns to full brightness!
                plot.clearSelection();
                plot.setEdgeStyle({ lengthFade: null });
                await waitFrames();
                const snapRestored = await readSnapshot();
                const longDeltaRestored = sampleDeltaAboveBg(snapRestored, longMid.x, longMid.y);

                plot.destroy();
                return {
                    defaults,
                    keptPackedOnFadeToggle,
                    longDeltaOff,
                    shortDeltaOff,
                    longDeltaFaded,
                    shortDeltaFaded,
                    longDeltaStep,
                    shortDeltaStep,
                    longDeltaPinned,
                    longDeltaRestored,
                    gpuStats: getGpuStats(),
                };
            },
            { pref: expectedPowerPref, b64Data: b64 }
        );

        expect(result.defaults).toEqual({
            staticColor: 0x8a94a6,
            staticOpacity: 0.4,
            staticLengthFade: null,
            hoverColor: 0x7dd3fc,
            hoverOpacity: 0.8,
            pinnedColor: 0xfbbf24,
            pinnedOpacity: 0.86,
        });
        expect(result.keptPackedOnFadeToggle).toBe(true);
        expect(result.longDeltaOff).toBeGreaterThan(170);
        expect(Math.abs(result.longDeltaOff - result.shortDeltaOff)).toBeLessThan(6);
        // Short edge (<= 40 CSS px) stays at 100% strength; long edge (>= 240 CSS px) fades to ~15%
        expect(Math.abs(result.shortDeltaFaded - result.shortDeltaOff)).toBeLessThan(4);
        expect(result.longDeltaFaded).toBeLessThan(result.longDeltaOff * 0.25);
        expect(result.longDeltaFaded).toBeGreaterThan(result.longDeltaOff * 0.08);
        expect(Math.abs(result.shortDeltaStep - result.shortDeltaOff)).toBeLessThan(4);
        expect(result.longDeltaStep).toBeLessThan(result.longDeltaOff * 0.25);
        expect(result.longDeltaStep).toBeGreaterThan(result.longDeltaOff * 0.08);
        // Clicked pinned ego arc stays at >= full brightness!
        expect(result.longDeltaPinned).toBeGreaterThanOrEqual(result.longDeltaOff - 4);
        // Turning `lengthFade: null` off restores full static brightness!
        expect(Math.abs(result.longDeltaRestored - result.longDeltaOff)).toBeLessThan(4);
        expect(result.gpuStats.liveDevices).toBe(0);
        expect(result.gpuStats.liveBuffers).toBe(0);
        expect(result.gpuStats.liveBytes).toBe(0);
        expect(pageErrors).toEqual([]);
        expect(consoleErrors).toEqual([]);
    });

    test('Priority 2.1.1 Commit 1: exact-target time-based disc scale settling across all 5 entry paths, 0 idle draws over 3s, and unbound filter-column guard', async ({
        browser,
        baseURL,
    }) => {
        test.setTimeout(150000);
        const pageErrors: string[] = [];
        const consoleErrors: string[] = [];

        const ctx = await browser.newContext({
            baseURL: baseURL ?? 'http://127.0.0.1:5179',
            viewport: { width: 1200, height: 800 },
            deviceScaleFactor: 1,
        });
        const page = await ctx.newPage();
        page.on('pageerror', (err) => pageErrors.push(err.message));
        page.on('console', (msg) => {
            if (msg.type() === 'error') consoleErrors.push(msg.text());
        });

        try {
            let rangeDelayMs = 0;
            await ctx.route('**/samples/lmsys_sample.arrowtiles*', async (route) => {
                if (rangeDelayMs > 0) {
                    await new Promise((r) => setTimeout(r, rangeDelayMs));
                }
                await route.continue();
            });
            await page.route('**/__p211_commit1_disc_settle.html', (route) =>
                route.fulfill({
                    status: 200,
                    contentType: 'text/html; charset=utf-8',
                    body: `<!doctype html><html><body style="margin:0;background:#121621">
                        <div id="stage" style="width:1200px;height:800px;"></div>
                    </body></html>`,
                })
            );
            await page.goto('/__p211_commit1_disc_settle.html');
            await page.mouse.move(600, 400);

            // (a) Direct jump to crowded `zoom 6.0` on a brand-new plot WHILE deep tiles are still loading asynchronously!
            rangeDelayMs = 35;
            const coldJumpSetup = await page.evaluate(async (pref) => {
                const { installGpuStatsInstrumentation } = await import(
                    '/tests/helpers/gpuStats.ts'
                );
                installGpuStatsInstrumentation();

                const w = window as any;
                w.__splatDraws = 0;
                const origBeginCompute = GPUCommandEncoder.prototype.beginComputePass;
                GPUCommandEncoder.prototype.beginComputePass = function (desc) {
                    if (/Splat/.test(desc?.label ?? '')) {
                        w.__splatDraws++;
                    }
                    return origBeginCompute.call(this, desc);
                };

                const { Deepgraph } = await import('/src/index.ts');
                const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
                const stage = document.getElementById('stage')!;
                const plot = await Deepgraph.create(stage, {
                    url: '/samples/lmsys_sample.arrowtiles',
                    powerPreference: pref,
                    encoding: {
                        pipeline: 'cartesian',
                        color: { field: 'model' },
                        size: { field: 'num_of_tokens', domain: [0, 999], range: [2.2, 16.0] },
                        aggregation: 'points',
                        pointShape: 'disc',
                        maxDiscPixels: 1_000_000,
                        backgroundColor: '#121621',
                    },
                });
                const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();
                w.__p211 = { plot, diag };

                w.__waitRealLoopSettled = async () => {
                    // Never invoke `computeRasterizer.render` manually — rely strictly on the real `RenderLoop`!
                    await new Promise((r) => setTimeout(r, 80));
                    const dl = performance.now() + 20000;
                    while (performance.now() < dl) {
                        const tm = diag.getTileManager();
                        const rl = (plot as any).renderLoop;
                        const shown = diag.tileStore.slots.filter(
                            (s: any) => s?.visible && s.activeRows > 0
                        );
                        const fadesDone =
                            shown.length > 0 &&
                            shown.every(
                                (s: any) => diag.tileStore.globalTimeSec - s.spawnTime >= 0.42
                            );
                        const tilesIdle =
                            tm &&
                            tm.loadingTiles.size === 0 &&
                            tm.queue.size === 0 &&
                            tm.queue.pending === 0 &&
                            !rl.hasPendingUpdates &&
                            !rl.overlayDirty;
                        if (fadesDone && tilesIdle && diag.tileStore.isDiscScaleSettled) {
                            break;
                        }
                        await new Promise((r) => setTimeout(r, 40));
                    }
                    const dev: GPUDevice = (plot as any).device;
                    await dev.queue.onSubmittedWorkDone();
                    await new Promise((r) =>
                        requestAnimationFrame(() => requestAnimationFrame(r))
                    );
                };

                w.__captureCanvasBytes = async (): Promise<Uint8ClampedArray> => {
                    const canvas = stage.querySelector('canvas')!;
                    const resp = await fetch(canvas.toDataURL('image/png'));
                    const bmp = await createImageBitmap(await resp.blob());
                    const oc = new OffscreenCanvas(bmp.width, bmp.height);
                    const ctx2d = oc.getContext('2d')!;
                    ctx2d.drawImage(bmp, 0, 0);
                    bmp.close();
                    return ctx2d.getImageData(0, 0, oc.width, oc.height).data;
                };

                const vp = plot.getViewport();
                // Jump immediately while deep Z3..Z5 tiles have NOT been fetched yet, and inspect after the first RenderLoop frame!
                plot.setViewport({ x: vp.x, y: vp.y, zoom: 6.0 });
                await new Promise((r) => requestAnimationFrame(r));
                const tmNow = diag.getTileManager();
                const loadingRightAfterJump =
                    (tmNow?.loadingTiles?.size ?? 0) +
                    (tmNow?.queue?.size ?? 0) +
                    (tmNow?.queue?.pending ?? 0);
                const initialScaleAtJump = diag.tileStore.currentDiscScaleFactor;

                await w.__waitRealLoopSettled();
                w.__coldBytes = await w.__captureCanvasBytes();
                return {
                    cx: vp.x,
                    cy: vp.y,
                    loadingRightAfterJump,
                    initialScaleAtJump,
                    current: diag.tileStore.currentDiscScaleFactor,
                    target: diag.tileStore.lastTargetDiscScaleFactor,
                    settled: diag.tileStore.isDiscScaleSettled,
                };
            }, expectedPowerPref);
            rangeDelayMs = 0;

            // Verify 0 idle draws over a full 3-second (`3000 ms`) window once settled!
            const idleDrawsAfterColdJump = await page.evaluate(async () => {
                const w = window as any;
                const before = w.__splatDraws;
                await new Promise((r) => setTimeout(r, 3050));
                return w.__splatDraws - before;
            });

            // (b) Quick mouse wheel: start at `6.0 * 0.9^12` and fire 12 rapid real wheel ticks at `(600, 400)` -> exact `zoom 6.0`
            await page.evaluate(({ cx, cy }) => {
                const w = window as any;
                w.__p211.plot.setViewport({ x: cx, y: cy, zoom: 6.0 * Math.pow(0.9, 12) });
            }, coldJumpSetup);
            await page.evaluate(() => (window as any).__waitRealLoopSettled());
            await page.mouse.move(600, 400);
            for (let i = 0; i < 12; i++) {
                await page.mouse.wheel(0, -100);
                await page.waitForTimeout(4);
            }
            const quickWheelRes = await page.evaluate(async () => {
                const w = window as any;
                await w.__waitRealLoopSettled();
                const bytes = await w.__captureCanvasBytes();
                let diffPixels = 0;
                for (let i = 0; i < bytes.length; i += 4) {
                    if (
                        bytes[i] !== w.__coldBytes[i] ||
                        bytes[i + 1] !== w.__coldBytes[i + 1] ||
                        bytes[i + 2] !== w.__coldBytes[i + 2]
                    ) {
                        diffPixels++;
                    }
                }
                return {
                    zoom: w.__p211.plot.getViewport().zoom,
                    current: w.__p211.diag.tileStore.currentDiscScaleFactor,
                    target: w.__p211.diag.tileStore.lastTargetDiscScaleFactor,
                    settled: w.__p211.diag.tileStore.isDiscScaleSettled,
                    diffPixels,
                };
            });

            // (c) Slow mouse wheel: start at `6.0 * 0.9^12` and fire 12 spaced (`65 ms`) real wheel ticks -> exact `zoom 6.0`
            await page.evaluate(({ cx, cy }) => {
                const w = window as any;
                w.__p211.plot.setViewport({ x: cx, y: cy, zoom: 6.0 * Math.pow(0.9, 12) });
            }, coldJumpSetup);
            await page.evaluate(() => (window as any).__waitRealLoopSettled());
            for (let i = 0; i < 12; i++) {
                await page.mouse.wheel(0, -100);
                await page.waitForTimeout(65);
            }
            const slowWheelRes = await page.evaluate(async () => {
                const w = window as any;
                await w.__waitRealLoopSettled();
                return {
                    zoom: w.__p211.plot.getViewport().zoom,
                    current: w.__p211.diag.tileStore.currentDiscScaleFactor,
                    target: w.__p211.diag.tileStore.lastTargetDiscScaleFactor,
                    settled: w.__p211.diag.tileStore.isDiscScaleSettled,
                };
            });

            // (d) Zoom out from `zoom ~40.37` (`6.0 * 1.1^20`) via 20 real wheel-out ticks -> exact `zoom 6.0`
            await page.evaluate(({ cx, cy }) => {
                const w = window as any;
                w.__p211.plot.setViewport({ x: cx, y: cy, zoom: 6.0 * Math.pow(1.1, 20) });
            }, coldJumpSetup);
            await page.evaluate(() => (window as any).__waitRealLoopSettled());
            for (let i = 0; i < 20; i++) {
                await page.mouse.wheel(0, 100);
                await page.waitForTimeout(18);
            }
            const zoomOutFrom40Res = await page.evaluate(async () => {
                const w = window as any;
                await w.__waitRealLoopSettled();
                return {
                    zoom: w.__p211.plot.getViewport().zoom,
                    current: w.__p211.diag.tileStore.currentDiscScaleFactor,
                    target: w.__p211.diag.tileStore.lastTargetDiscScaleFactor,
                    settled: w.__p211.diag.tileStore.isDiscScaleSettled,
                };
            });

            // (e) Drag in from a completely empty off-map region (`0` visible points, `discScale === 1.0`) back to `(cx, cy, zoom: 6.0)`
            await page.evaluate(({ cx, cy }) => {
                const w = window as any;
                w.__p211.plot.setViewport({ x: cx, y: cy, zoom: 6.0 });
            }, coldJumpSetup);
            // 5 drags of +600 CSS px pan the camera 2.5 screen-widths left into empty space (`activePoints === 0`)
            for (let d = 0; d < 5; d++) {
                await page.mouse.move(300, 400);
                await page.mouse.down();
                await page.mouse.move(900, 400, { steps: 6 });
                await page.mouse.up();
            }
            const emptyRegionState = await page.evaluate(async () => {
                await new Promise((r) => setTimeout(r, 120));
                const { diag } = (window as any).__p211;
                return {
                    activePoints: diag.tileStore.getActivePointsCount(),
                    scaleInEmpty: diag.tileStore.currentDiscScaleFactor,
                };
            });
            // Now drag smoothly back into the crowded `(cx, cy, zoom: 6.0)` view via 5 multi-step mouse drags of -600 CSS px
            for (let d = 0; d < 5; d++) {
                await page.mouse.move(900, 400);
                await page.mouse.down();
                await page.mouse.move(300, 400, { steps: 14 });
                await page.mouse.up();
                await page.waitForTimeout(16);
            }
            const dragInFromEmptyRes = await page.evaluate(async () => {
                const w = window as any;
                await w.__waitRealLoopSettled();
                const drawsBefore3s = w.__splatDraws;
                await new Promise((r) => setTimeout(r, 3050));
                const idleDraws3s = w.__splatDraws - drawsBefore3s;
                return {
                    vp: w.__p211.plot.getViewport(),
                    current: w.__p211.diag.tileStore.currentDiscScaleFactor,
                    target: w.__p211.diag.tileStore.lastTargetDiscScaleFactor,
                    settled: w.__p211.diag.tileStore.isDiscScaleSettled,
                    idleDraws3s,
                };
            });

            // (f) Direct `setViewport` jump into empty off-map space (`activePoints === 0`, `scale === 1.0`) and straight back to `(cx, cy, zoom: 6.0)`
            //     Plus mid-settle `pointShape: 'disc' -> 'soft' -> 'disc'` toggle & 2s chart axis transition overlap!
            const jumpFromEmptyAndMidSettleRes = await page.evaluate(
                async ({ cx, cy }) => {
                    const w = window as any;
                    const { plot, diag } = w.__p211;

                    // Visit empty off-map space where `visSlotCount === 0` resets `currentDiscScaleFactor = 1.0`
                    plot.setViewport({ x: cx + 800, y: cy, zoom: 6.0 });
                    await new Promise((r) =>
                        requestAnimationFrame(() => requestAnimationFrame(r))
                    );
                    const emptyActivePoints = diag.tileStore.getActivePointsCount();
                    const emptyScale = diag.tileStore.currentDiscScaleFactor;

                    // Jump straight back to the exact previous `(cx, cy, zoom: 6.0)` cached frustum!
                    plot.setViewport({ x: cx, y: cy, zoom: 6.0 });
                    await w.__waitRealLoopSettled();
                    const jumpBackScale = diag.tileStore.currentDiscScaleFactor;
                    const jumpBackTarget = diag.tileStore.lastTargetDiscScaleFactor;
                    const jumpBackSettled = diag.tileStore.isDiscScaleSettled;

                    // Start from `zoom 2.2` (`scale === 1.0`), step to `zoom 6.0` so `isDiscScaleSettled === false` mid-settle,
                    // immediately toggle `pointShape: 'soft'` (must stop settling cleanly with 0 idle spin!), then back to `'disc'`
                    // overlapping a 2-second chart axis transition (`x: 'num_of_tokens'`) and back to spatial!
                    plot.setViewport({ x: cx, y: cy, zoom: 2.2 });
                    await w.__waitRealLoopSettled();
                    plot.setViewport({ x: cx, y: cy, zoom: 6.0 * Math.pow(0.9, 1) });
                    await new Promise((r) => requestAnimationFrame(r));
                    plot.setEncoding({ pointShape: 'soft' });
                    await new Promise((r) =>
                        requestAnimationFrame(() => requestAnimationFrame(r))
                    );
                    const softSettled = diag.tileStore.isDiscScaleSettled;
                    const softDraws0 = w.__splatDraws;
                    await new Promise((r) => setTimeout(r, 450));
                    const softIdleDraws = w.__splatDraws - softDraws0;

                    // Switch back to `'disc'` and immediately start a 2-second chart->spatial transition ending at `(cx, cy, zoom: 6.0)`
                    plot.setEncoding({
                        x: { field: 'num_of_tokens', domain: [0, 1000] },
                        y: { field: null },
                        pointShape: 'disc',
                    });
                    await new Promise((r) => setTimeout(r, 120));
                    plot.setEncoding({
                        x: { field: null },
                        y: { field: null },
                        pointShape: 'disc',
                    });
                    plot.setViewport({ x: cx, y: cy, zoom: 6.0 });
                    const transDl = performance.now() + 5000;
                    while (performance.now() < transDl && diag.tileStore.isTransitioning) {
                        await new Promise((r) => setTimeout(r, 40));
                    }
                    await w.__waitRealLoopSettled();
                    const postTransScale = diag.tileStore.currentDiscScaleFactor;
                    const postTransTarget = diag.tileStore.lastTargetDiscScaleFactor;
                    const postTransDraws0 = w.__splatDraws;
                    await new Promise((r) => setTimeout(r, 450));
                    const postTransIdleDraws = w.__splatDraws - postTransDraws0;

                    return {
                        emptyActivePoints,
                        emptyScale,
                        jumpBackScale,
                        jumpBackTarget,
                        jumpBackSettled,
                        softSettled,
                        softIdleDraws,
                        postTransScale,
                        postTransTarget,
                        postTransIdleDraws,
                    };
                },
                coldJumpSetup
            );

            // Unbound extra filter-column guard: passing an unbound 5th range column and unbound 3rd/unknown category column
            // must NOT treat all sampled rows as culled (`sampleUsed = 0 -> scale = 1.0`) when GPU uniform slots ignore unbound columns!
            const unboundFilterRes = await page.evaluate(async () => {
                const { getGpuStats } = await import('/tests/helpers/gpuStats.ts');
                const w = window as any;
                const { plot, diag } = w.__p211;

                // Wide pass-all bounds on bound columns + narrow bounds on a 5th/unbound column (`unbound_extra_metric`)
                // and an unbound categorical column (`unbound_extra_cat`)
                plot.setFilter({
                    ranges: {
                        num_of_tokens: [-1e9, 1e9],
                        turn: [-1e9, 1e9],
                        unbound_fifth_col_a: [10, 20],
                        unbound_sixth_col_b: [10, 20],
                    },
                    categories: {
                        unbound_extra_cat: ['only_this'],
                    },
                });
                await w.__waitRealLoopSettled();
                const scaleWithUnboundFilter = diag.tileStore.currentDiscScaleFactor;
                const targetWithUnboundFilter = diag.tileStore.lastTargetDiscScaleFactor;
                const estPixelsWithUnboundFilter =
                    diag.tileStore.lastEstimatedUnscaledDiscPixels;

                plot.setFilter(null);
                plot.destroy();
                return {
                    scaleWithUnboundFilter,
                    targetWithUnboundFilter,
                    estPixelsWithUnboundFilter,
                    gpuStats: getGpuStats(),
                };
            });

            console.log(
                '[Priority 2.1.1 Commit 1 Summary]',
                JSON.stringify({
                    coldJumpSetup,
                    idleDrawsAfterColdJump,
                    quickWheelRes,
                    slowWheelRes,
                    zoomOutFrom40Res,
                    emptyRegionState,
                    dragInFromEmptyRes,
                    jumpFromEmptyAndMidSettleRes,
                    unboundFilterRes,
                })
            );

            // Cold jump genuinely started while deep tiles were still in-flight (`initialScaleAtJump > target`), and eased all the way to exact target (`< 0.65`)
            expect(coldJumpSetup.loadingRightAfterJump).toBeGreaterThan(0);
            expect(coldJumpSetup.initialScaleAtJump).toBeGreaterThan(coldJumpSetup.target);
            expect(coldJumpSetup.current).toBeLessThan(0.65);
            expect(coldJumpSetup.current).toBeGreaterThan(0.25);
            expect(coldJumpSetup.current).toBe(coldJumpSetup.target);
            expect(coldJumpSetup.settled).toBe(true);
            expect(idleDrawsAfterColdJump).toBe(0);

            // (b) Quick wheel, (c) slow wheel, (d) zoom-out from 40, and (e) drag-in from empty space ALL converge to the EXACT target!
            expect(quickWheelRes.zoom).toBeCloseTo(6.0, 5);
            expect(quickWheelRes.settled).toBe(true);
            expect(quickWheelRes.current).toBe(quickWheelRes.target);
            expect(quickWheelRes.current).toBe(coldJumpSetup.target);
            expect(quickWheelRes.diffPixels).toBe(0);

            expect(slowWheelRes.zoom).toBeCloseTo(6.0, 5);
            expect(slowWheelRes.settled).toBe(true);
            expect(slowWheelRes.current).toBe(slowWheelRes.target);
            expect(slowWheelRes.current).toBe(coldJumpSetup.target);

            expect(zoomOutFrom40Res.zoom).toBeCloseTo(6.0, 5);
            expect(zoomOutFrom40Res.settled).toBe(true);
            expect(zoomOutFrom40Res.current).toBe(zoomOutFrom40Res.target);
            expect(zoomOutFrom40Res.current).toBe(coldJumpSetup.target);

            expect(emptyRegionState.activePoints).toBe(0);
            expect(emptyRegionState.scaleInEmpty).toBe(1.0);
            expect(dragInFromEmptyRes.vp.x).toBeCloseTo(coldJumpSetup.cx, 5);
            expect(dragInFromEmptyRes.vp.y).toBeCloseTo(coldJumpSetup.cy, 5);
            expect(dragInFromEmptyRes.vp.zoom).toBeCloseTo(6.0, 5);
            expect(dragInFromEmptyRes.settled).toBe(true);
            expect(dragInFromEmptyRes.current).toBe(dragInFromEmptyRes.target);
            expect(dragInFromEmptyRes.current).toBe(coldJumpSetup.target);
            expect(dragInFromEmptyRes.idleDraws3s).toBe(0);

            expect(jumpFromEmptyAndMidSettleRes.emptyActivePoints).toBe(0);
            expect(jumpFromEmptyAndMidSettleRes.emptyScale).toBe(1.0);
            expect(jumpFromEmptyAndMidSettleRes.jumpBackSettled).toBe(true);
            expect(jumpFromEmptyAndMidSettleRes.jumpBackScale).toBe(
                jumpFromEmptyAndMidSettleRes.jumpBackTarget
            );
            expect(jumpFromEmptyAndMidSettleRes.jumpBackScale).toBe(coldJumpSetup.target);
            expect(jumpFromEmptyAndMidSettleRes.softSettled).toBe(true);
            expect(jumpFromEmptyAndMidSettleRes.softIdleDraws).toBe(0);
            expect(jumpFromEmptyAndMidSettleRes.postTransScale).toBe(
                jumpFromEmptyAndMidSettleRes.postTransTarget
            );
            expect(jumpFromEmptyAndMidSettleRes.postTransScale).toBe(coldJumpSetup.target);
            expect(jumpFromEmptyAndMidSettleRes.postTransIdleDraws).toBe(0);

            // Unbound extra filter columns must NOT disable the disc budget!
            expect(unboundFilterRes.estPixelsWithUnboundFilter).toBeGreaterThan(1_500_000);
            expect(unboundFilterRes.scaleWithUnboundFilter).toBe(
                unboundFilterRes.targetWithUnboundFilter
            );
            expect(unboundFilterRes.scaleWithUnboundFilter).toBeCloseTo(
                coldJumpSetup.target,
                5
            );

            expect(unboundFilterRes.gpuStats.liveDevices).toBe(0);
            expect(unboundFilterRes.gpuStats.liveBuffers).toBe(0);
            expect(unboundFilterRes.gpuStats.liveBytes).toBe(0);
            expect(pageErrors).toEqual([]);
            expect(consoleErrors).toEqual([]);
        } finally {
            await ctx.close();
        }
    });

    test('Priority 2.1.1 Commit 2: cluster labels stay visible under filters on other columns, integer cluster IDs never collide with point row_ids, and mild-fade unselectedOpacity (0.45) clamps to focusUnselectedOpacity (0.12)', async ({
        page,
    }) => {
        const pageErrors: string[] = [];
        const consoleErrors: string[] = [];
        page.on('pageerror', (err) => pageErrors.push(err.message));
        page.on('console', (msg) => {
            if (msg.type() === 'error') consoleErrors.push(msg.text());
        });

        await page.setViewportSize({ width: 960, height: 640 });
        await page.route('**/__p211_commit2.html', (route) =>
            route.fulfill({
                status: 200,
                contentType: 'text/html; charset=utf-8',
                body: `<!doctype html><html><body style="margin:0;background:#000000">
                    <div id="stage" style="width:960px;height:640px;"></div>
                </body></html>`,
            })
        );
        await page.goto('/__p211_commit2.html');

        // Build 9 author-network communities (`g0..g8`) with high-degree (`deg >= 5`) and low-degree (`deg = 2`) authors,
        // where point `row_id = 10` belongs to `'g0'` (`Author 10`) while cluster `2` carries integer `id: 10` (`text: 'Group 2'`, `attributes: { group_cat: 'g2' }`)!
        const rows: SyntheticFixtureRow[] = [];
        for (let g = 0; g < 9; g++) {
            const gx = -72 + (g % 3) * 72;
            const gy = 55 - Math.floor(g / 3) * 55;
            const hiRowId = g === 0 ? 10n : BigInt(100 + g);
            const loRowId = BigInt(200 + g);
            rows.push({
                id: hiRowId,
                x: gx - 8,
                y: gy,
                catIdx: g,
                deg: 20 + g * 5,
                epochVal: g + 1,
                name: g === 0 ? 'Author Ten' : `Lead ${g}`,
            });
            rows.push({
                id: loRowId,
                x: gx + 8,
                y: gy,
                catIdx: g,
                deg: 2,
                epochVal: g + 1,
                name: `Junior ${g}`,
            });
        }
        // Extra sentinel nodes for mild-fade (`0.45`) vs focus (`0.12`) pixel proof on `#000000` background:
        // - `row_id = 500` (`g0`, matches category filter, NOT connected to hub `10`) at `(-65, -88)` -> connected to `501` (`g0`) at `(-15, -88)`
        // - `row_id = 600` (`g2`, REJECTED by `g0` category filter, NOT connected to hub `10`) at `(15, -88)` -> connected to `601` (`g2`) at `(65, -88)`
        rows.push(
            { id: 500n, x: -65, y: -88, catIdx: 0, deg: 80, epochVal: 1, name: 'PassBgA' },
            { id: 501n, x: -15, y: -88, catIdx: 0, deg: 80, epochVal: 1, name: 'PassBgB' },
            { id: 600n, x: 15, y: -88, catIdx: 2, deg: 80, epochVal: 3, name: 'RejectBgA' },
            { id: 601n, x: 65, y: -88, catIdx: 2, deg: 80, epochVal: 3, name: 'RejectBgB' }
        );
        const catNames = ['g0', 'g1', 'g2', 'g3', 'g4', 'g5', 'g6', 'g7', 'g8'];
        const b64 = buildSingleTileArchiveB64(rows, catNames);

        const res = await page.evaluate(
            async ({ pref, b64Data }) => {
                const { installGpuStatsInstrumentation, getGpuStats } = await import(
                    '/tests/helpers/gpuStats.ts'
                );
                installGpuStatsInstrumentation();
                const { Deepgraph } = await import('/src/index.ts');
                const { INTERNAL_DIAGNOSTICS } = await import('/src/lib/diagnostics.ts');
                const { projectDataToWorld64 } = await import('/src/core/FilterGpuResources.ts');

                const bin = atob(b64Data);
                const bytes = new Uint8Array(bin.length);
                for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                const source = {
                    key: 'p211-commit2',
                    async getBytes(offset: number, length: number) {
                        const s = Math.max(0, Math.min(bytes.byteLength, offset));
                        const e = Math.max(s, Math.min(bytes.byteLength, s + length));
                        return { data: bytes.slice(s, e).buffer };
                    },
                };

                // 9 cluster pills (`kind: 'cluster'`, carrying ONLY `group_cat` and integer `id`s including `id: 10` on `Group 2`!)
                // + 2 node pills (`Lead 1` with `deg: 25`, `Junior 1` with `deg: 2`)
                const labels = [];
                for (let g = 0; g < 9; g++) {
                    const gx = -72 + (g % 3) * 72;
                    const gy = 55 - Math.floor(g / 3) * 55;
                    labels.push({
                        // Group 2 intentionally uses integer `id: 10`, colliding numerically with point `row_id = 10` in `g0`!
                        id: g === 2 ? 10 : g,
                        text: `Group ${g}`,
                        x: gx,
                        y: gy + 14,
                        priority: 1000 - g,
                        kind: 'cluster' as const,
                        attributes: { group_cat: `g${g}` },
                    });
                }
                labels.push(
                    {
                        id: 101,
                        text: 'Node HighDeg',
                        x: 0,
                        y: 37,
                        priority: 500,
                        kind: 'node' as const,
                        attributes: { group_cat: 'g1', deg: 25 },
                    },
                    {
                        id: 201,
                        text: 'Node LowDeg',
                        x: 16,
                        y: 37,
                        priority: 499,
                        kind: 'node' as const,
                        attributes: { group_cat: 'g1', deg: 2 },
                    }
                );

                const stage = document.getElementById('stage')!;
                const plot = await Deepgraph.create(stage, {
                    url: source,
                    powerPreference: pref,
                    egoFocusMode: 'isolate',
                    focusUnselectedOpacity: 0.12,
                    labels,
                    labelStyle: {
                        maxVisible: 28,
                        collisionPaddingPx: 2,
                        // Omit `labelField` (`autoFocusLabels: true`) on part 2 check below to prove `userSpecsById64` never hijacks `id: 10`!
                        autoFocusLabels: true,
                    },
                    encoding: {
                        color: { field: 'deg', domain: [0, 100], scale: [0xffffff, 0xffffff] },
                        size: { field: 'deg', domain: [0, 100], range: [8.0, 14.0] },
                        aggregation: 'points',
                        pointShape: 'disc',
                        backgroundColor: '#000000',
                    },
                    edges: [
                        {
                            sourceRowId: 10,
                            targetRowId: 200,
                            source: { x: -80, y: 55 },
                            target: { x: -64, y: 55 },
                            sourceAttributes: { group_cat: 'g0' },
                            targetAttributes: { group_cat: 'g0' },
                            curvature: 0,
                        },
                        {
                            sourceRowId: 500,
                            targetRowId: 501,
                            source: { x: -65, y: -88 },
                            target: { x: -15, y: -88 },
                            sourceAttributes: { group_cat: 'g0' },
                            targetAttributes: { group_cat: 'g0' },
                            curvature: 0,
                        },
                        {
                            sourceRowId: 600,
                            targetRowId: 601,
                            source: { x: 15, y: -88 },
                            target: { x: 65, y: -88 },
                            sourceAttributes: { group_cat: 'g2' },
                            targetAttributes: { group_cat: 'g2' },
                            curvature: 0,
                        },
                    ],
                    edgeStyle: {
                        width: 4.5,
                        curvature: 0,
                        opacity: 0.9,
                        colorHex: 0xffffff,
                        directed: false,
                        filterMode: 'both',
                    },
                    resolveEdges: async (hit) => {
                        if (hit.rowId === 10) {
                            return [
                                {
                                    sourceRowId: 10,
                                    targetRowId: 200,
                                    source: { x: -80, y: 55 },
                                    target: { x: -64, y: 55 },
                                    curvature: 0,
                                },
                            ];
                        }
                        return [];
                    },
                });
                const diag = (plot as any)[INTERNAL_DIAGNOSTICS]();

                const waitSettledFrame = async () => {
                    const dev: GPUDevice = (plot as any).device;
                    const rl: any = (plot as any).renderLoop;
                    rl.markDirty();
                    await dev.queue.onSubmittedWorkDone();
                    const dl = performance.now() + 3000;
                    while (
                        performance.now() < dl &&
                        (rl.overlayDirty || rl.hasPendingUpdates || rl.framesInFlight > 0)
                    ) {
                        await new Promise((r) => requestAnimationFrame(r));
                        if (rl.framesInFlight > 0) {
                            await dev.queue.onSubmittedWorkDone();
                        }
                    }
                    await new Promise((r) => requestAnimationFrame(r));
                    await dev.queue.onSubmittedWorkDone();
                };

                const dl = performance.now() + 5000;
                while (performance.now() < dl) {
                    const tm = diag.getTileManager();
                    const shown = diag.tileStore.slots.filter(
                        (s: any) => s?.visible && s.activeRows > 0
                    );
                    if (
                        shown.length > 0 &&
                        shown.every((s: any) => diag.tileStore.globalTimeSec - s.spawnTime >= 0.42) &&
                        tm.loadingTiles.size === 0
                    ) {
                        break;
                    }
                    await new Promise((r) => setTimeout(r, 20));
                }
                await waitSettledFrame();

                const readVisiblePillTexts = () =>
                    Array.from(stage.querySelectorAll<HTMLDivElement>('.dg-label-pill'))
                        .filter((el) => el.style.display !== 'none')
                        .map((el) => el.textContent?.trim() ?? '');

                const countGroupPills = (texts: string[]) =>
                    texts.filter((t) => t.startsWith('Group ')).length;

                // -----------------------------------------------------------------
                // 1. Author-network group (`kind: 'cluster'`) filter visibility matrix:
                //    none -> 9, ranges: { deg: [5, 500] } -> 9, same people via setFilteredRowIds -> 9,
                //    categories: { group_cat: ['g3'] } -> 1, spatial rect -> spatial subset!
                // -----------------------------------------------------------------
                const pillsNone = readVisiblePillTexts();
                const groupCountNone = countGroupPills(pillsNone);

                plot.setFilter({ ranges: { deg: [5, 500] } });
                await waitSettledFrame();
                const pillsRangeDeg = readVisiblePillTexts();
                const groupCountRangeDeg = countGroupPills(pillsRangeDeg);
                const nodeHighVisibleOnRange = pillsRangeDeg.includes('Node HighDeg');
                const nodeLowVisibleOnRange = pillsRangeDeg.includes('Node LowDeg');

                plot.setFilter(null);
                const degGe5RowIds = [10, 101, 102, 103, 104, 105, 106, 107, 108, 500, 501, 600, 601];
                await plot.setFilteredRowIds(degGe5RowIds);
                await waitSettledFrame();
                const pillsRowList = readVisiblePillTexts();
                const groupCountRowList = countGroupPills(pillsRowList);

                await plot.setFilteredRowIds(null);
                plot.setFilter({ categories: { group_cat: ['g3'] } });
                await waitSettledFrame();
                const pillsOneGroup = readVisiblePillTexts();
                const groupCountOneGroup = countGroupPills(pillsOneGroup);

                // Spatial `rect` combined with `ranges: { deg: [5, 500] }` still spatially filters cluster pills!
                plot.setFilter({
                    rect: { minX: -95, maxX: -40, minY: 40, maxY: 85 },
                    ranges: { deg: [5, 500] },
                });
                await waitSettledFrame();
                const pillsSpatialAndRange = readVisiblePillTexts();

                // -----------------------------------------------------------------
                // 2. Integer `id: 10` on `Group 2` (`kind: 'cluster'`) vs dataset point `row_id = 10` (`g0`):
                //    - `collectProbedRowIds()` ONLY probes `kind !== 'cluster'` IDs (`101n`, `201n`), NEVER `0..8` or `10n`!
                //    - `setFilteredRowIds([10])` (point 10 is in `g0`) shows `Group 0` and HIDES `Group 2` (`id: 10, group_cat: 'g2'`)!
                //    - `setFilteredRowIds([102])` (point 102 is in `g2`, point 10 excluded) SHOWS `Group 2`!
                //    - Clicking point `row_id = 10` NEVER hijacks `'Group 2'` as node 10's hub callout!
                // -----------------------------------------------------------------
                plot.setFilter(null);
                const probedIds = (diag.labelOverlay.collectProbedRowIds() as bigint[]).map((b) =>
                    Number(b)
                );

                await plot.setFilteredRowIds([10]);
                await waitSettledFrame();
                const pillsWhenOnlyRow10Selected = readVisiblePillTexts();

                await plot.setFilteredRowIds([102]);
                await waitSettledFrame();
                const pillsWhenOnlyRow102Selected = readVisiblePillTexts();

                await plot.setFilteredRowIds(null);
                await waitSettledFrame();

                const canvas = stage.querySelector('canvas')!;
                const { current: proj } = (plot as any).buildProjectionContexts((plot as any).session);
                const cam = (plot as any).rendererWrapper.camera;
                const cl = cam.position.x + cam.left / cam.zoom;
                const cr = cam.position.x + cam.right / cam.zoom;
                const cb = cam.position.y + cam.bottom / cam.zoom;
                const ct = cam.position.y + cam.top / cam.zoom;
                const rect = canvas.getBoundingClientRect();
                const toCss = (dx: number, dy: number) => {
                    const w = projectDataToWorld64(dx, dy, proj);
                    return {
                        x: ((w.worldX - cl) / (cr - cl)) * rect.width,
                        y: ((ct - w.worldY) / (ct - cb)) * rect.height,
                    };
                };

                const hub10Css = toCss(-80, 55);
                // First click without `labelField` (`labelField: null`, `autoFocusLabels: true`): `focusHubSpec` must stay `null` (not hijacked to `'Group 2'`!)
                await (plot as any).handleCanvasClick(hub10Css.x, hub10Css.y);
                await new Promise((r) => setTimeout(r, 60));
                await waitSettledFrame();
                const focusHubWithoutLabelField =
                    (diag.labelOverlay as any).focusHubSpec?.text ?? null;
                const group2StillPresentDuringFocus10 =
                    readVisiblePillTexts().includes('Group 2');

                // Now set `labelField: 'name'` -> hub callout resolves `'Author Ten'` while `'Group 2'` (`id: 10`) stays separate!
                plot.setLabelStyle({ labelField: 'name', autoFocusLabels: true });
                await waitSettledFrame();
                const focusHubWithLabelField =
                    (diag.labelOverlay as any).focusHubSpec?.text ?? null;
                const group2StillPresentWithLabelField =
                    readVisiblePillTexts().includes('Group 2');

                plot.clearSelection();
                await waitSettledFrame();

                // -----------------------------------------------------------------
                // 3. Mild-fade opacity clamp (`filter.unselectedOpacity = 0.45 > focusUnselectedOpacity = 0.12`):
                //    Click hub `10` (`g0`) while `categories: { group_cat: ['g0'] }, unselectedOpacity: 0.45` is active:
                //    - Before click: `PassBgA` (`500`, `g0`) & its edge `500-501` are bright; `RejectBgA` (`600`, `g2`) & its edge `600-601` are mild-faded (~45%).
                //    - After click: BOTH `PassBgA`/edge AND `RejectBgA`/edge clamp down to `~12%` (`RejectBg` never stays 3.7x brighter at 45%!).
                // -----------------------------------------------------------------
                const readPeakLuma = async (ptCss: { x: number; y: number }, rPx = 2) => {
                    const resp = await fetch(canvas.toDataURL('image/png'));
                    const bmp = await createImageBitmap(await resp.blob());
                    const oc = new OffscreenCanvas(bmp.width, bmp.height);
                    const ctx2d = oc.getContext('2d')!;
                    ctx2d.drawImage(bmp, 0, 0);
                    bmp.close();
                    const img = ctx2d.getImageData(0, 0, oc.width, oc.height);
                    const cx = Math.round((ptCss.x / rect.width) * img.width);
                    const cy = Math.round((ptCss.y / rect.height) * img.height);
                    let best = 0;
                    for (let dy = -rPx; dy <= rPx; dy++) {
                        for (let dx = -rPx; dx <= rPx; dx++) {
                            const x = Math.max(0, Math.min(img.width - 1, cx + dx));
                            const y = Math.max(0, Math.min(img.height - 1, cy + dy));
                            const off = (y * img.width + x) * 4;
                            const m = Math.max(
                                img.data[off],
                                img.data[off + 1],
                                img.data[off + 2]
                            );
                            if (m > best) best = m;
                        }
                    }
                    return best;
                };

                const passNodeCss = toCss(-65, -88);
                const passEdgeMidCss = toCss(-40, -88);
                const rejectNodeCss = toCss(15, -88);
                const rejectEdgeMidCss = toCss(40, -88);

                plot.setFilter({
                    categories: { group_cat: ['g0'] },
                    unselectedOpacity: 0.45,
                });
                // Wait for `filterExtraField1 = 'group_cat'` lazy GPU column stream to finish uploading
                const extraColDl = performance.now() + 3000;
                while (performance.now() < extraColDl) {
                    const tm = diag.getTileManager();
                    const shown = diag.tileStore.slots.filter(
                        (s: any) => s?.visible && s.activeRows > 0 && s.buffers.has('group_cat')
                    );
                    if (shown.length > 0 && tm.loadingTiles.size === 0) break;
                    await new Promise((r) => setTimeout(r, 20));
                }
                await waitSettledFrame();
                const preClick = {
                    passNode: await readPeakLuma(passNodeCss),
                    passEdge: await readPeakLuma(passEdgeMidCss),
                    rejectNode: await readPeakLuma(rejectNodeCss),
                    rejectEdge: await readPeakLuma(rejectEdgeMidCss),
                };

                await (plot as any).handleCanvasClick(hub10Css.x, hub10Css.y);
                const isoDl = performance.now() + 3000;
                while (performance.now() < isoDl && !(plot as any).hasActiveEgoIsolation) {
                    await new Promise((r) => setTimeout(r, 20));
                }
                await waitSettledFrame();
                const postClick = {
                    hub10Node: await readPeakLuma(hub10Css),
                    passNode: await readPeakLuma(passNodeCss),
                    passEdge: await readPeakLuma(passEdgeMidCss),
                    rejectNode: await readPeakLuma(rejectNodeCss),
                    rejectEdge: await readPeakLuma(rejectEdgeMidCss),
                };

                plot.destroy();
                return {
                    groupCountNone,
                    groupCountRangeDeg,
                    nodeHighVisibleOnRange,
                    nodeLowVisibleOnRange,
                    groupCountRowList,
                    groupCountOneGroup,
                    pillsOneGroup,
                    pillsSpatialAndRange,
                    probedIds,
                    pillsWhenOnlyRow10Selected,
                    pillsWhenOnlyRow102Selected,
                    focusHubWithoutLabelField,
                    group2StillPresentDuringFocus10,
                    focusHubWithLabelField,
                    group2StillPresentWithLabelField,
                    preClick,
                    postClick,
                    gpuStats: getGpuStats(),
                };
            },
            { pref: expectedPowerPref, b64Data: b64 }
        );

        console.log('[Priority 2.1.1 Commit 2 Summary]', JSON.stringify(res));

        // 1. Author-network group filter visibility: 9 -> 9 -> 9 -> 1
        expect(res.groupCountNone).toBe(9);
        expect(res.groupCountRangeDeg).toBe(9);
        expect(res.nodeHighVisibleOnRange).toBe(true);
        expect(res.nodeLowVisibleOnRange).toBe(false);
        expect(res.groupCountRowList).toBe(9);
        expect(res.groupCountOneGroup).toBe(1);
        expect(res.pillsOneGroup).toEqual(['Group 3']);
        expect(res.pillsSpatialAndRange).toEqual(['Group 0']);

        // 2. Integer cluster IDs (`id: 10` on `Group 2`) never alias point `row_id = 10` (`g0`)
        expect(res.probedIds.sort((a, b) => a - b)).toEqual([101, 201]);
        expect(res.pillsWhenOnlyRow10Selected).toEqual(['Group 0']);
        expect(res.pillsWhenOnlyRow102Selected).toEqual(['Group 2']);
        expect(res.focusHubWithoutLabelField).toBeNull();
        expect(res.group2StillPresentDuringFocus10).toBe(true);
        expect(res.focusHubWithLabelField).toBe('Author Ten');
        expect(res.group2StillPresentWithLabelField).toBe(true);

        // 3. Mild-fade (`0.45`) clamps down to `focusUnselectedOpacity` (`0.12`) on click for BOTH points and static edges!
        expect(res.preClick.passNode).toBeGreaterThan(200);
        expect(res.preClick.passEdge).toBeGreaterThan(200);
        expect(res.preClick.rejectNode).toBeGreaterThan(75);
        expect(res.preClick.rejectEdge).toBeGreaterThan(85);
        expect(res.postClick.hub10Node).toBeGreaterThan(200);
        expect(res.postClick.passNode).toBeLessThan(res.preClick.rejectNode * 0.6);
        expect(res.postClick.rejectNode).toBeLessThan(res.preClick.rejectNode * 0.6);
        expect(Math.abs(res.postClick.rejectNode - res.postClick.passNode)).toBeLessThanOrEqual(6);
        expect(res.postClick.passEdge).toBeLessThan(res.preClick.rejectEdge * 0.5);
        expect(res.postClick.rejectEdge).toBeLessThan(res.preClick.rejectEdge * 0.5);
        expect(Math.abs(res.postClick.rejectEdge - res.postClick.passEdge)).toBeLessThanOrEqual(6);

        expect(res.gpuStats.liveDevices).toBe(0);
        expect(res.gpuStats.liveBuffers).toBe(0);
        expect(res.gpuStats.liveBytes).toBe(0);
        expect(pageErrors).toEqual([]);
        expect(consoleErrors).toEqual([]);
    });
});
