import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
    decodeGlow,
    glowRatioWeights,
    lightRuleAtZoom,
    pointSoftening,
    splitLight,
} from '../../src/core/LightField.ts';

test('points and glow always add up to all the light', () => {
    const keys = ['0/0/0', '1/0/0', '1/1/0', '2/0/0', '2/3/3'];
    const since = new Map<string, number>();
    const split = (t: number, ready = (_: string) => true) =>
        splitLight(keys, ready, (k) => !k.startsWith('2/'), since, t);
    split(0);
    for (const t of [0.05, 0.1, 0.2, 0.3, 1]) {
        const { shown, quadrants, fading } = split(t);
        const glow = (key: string, qx: number, qy: number) =>
            quadrants.find((q) => q.key === key && q.qx === qx && q.qy === qy)?.weight ?? 0;
        const near = (a: number, b: number) => assert.ok(Math.abs(a - b) < 1e-9, `${a} vs ${b}`);
        // What a tile adds as points, its parent stops adding as glow
        near(glow('0/0/0', 0, 0) + shown.get('1/0/0')!.alpha, shown.get('0/0/0')!.alpha);
        near(glow('1/0/0', 0, 0) + shown.get('2/0/0')!.alpha, shown.get('1/0/0')!.alpha);
        near(glow('0/0/0', 0, 1), shown.get('0/0/0')!.alpha);
        assert.equal(shown.has('2/3/3'), false, 'a tile without its parent stays hidden');
        assert.equal(fading, t < 0.3);
    }
    // A tile whose own glow has not arrived is not drawn yet
    assert.equal(split(2, (k) => k !== '1/0/0').shown.has('2/0/0'), false);
});

test('glow texels keep the stored light', () => {
    const n = 4;
    const bytes = new Uint8Array(n * 6);
    const put = (i: number, rgb: number[], e: number) => {
        rgb.forEach((v, c) => (bytes[c * n + i] = v));
        bytes[3 * n + i] = e;
        bytes[4 * n + i] = 10;
        bytes[5 * n + i] = 200;
    };
    put(1, [255, 128, 7], 64 + 9);
    put(2, [200, 100, 0], 64 - 17);
    const { size, light, ratio } = decodeGlow(bytes);
    assert.equal(size, 2);
    const value = (w: number, c: number) => (((w >>> (9 * c)) & 511) / 512) * 2 ** ((w >>> 27) - 15);
    [255, 128, 7].forEach((v, c) => assert.equal(value(light[1], c), (v / 256) * 512));
    assert.ok(Math.abs(value(light[2], 0) - (200 / 256) * 2 ** -17) < 2 ** -24);
    assert.equal(light[0], 0);
    assert.deepEqual([...ratio.slice(0, 4)], [128, 128, 10, 200]);
    assert.throws(() => decodeGlow(new Uint8Array(7)));
});

test('glow brightness meets its stored zooms, and the rule grows with zoom', () => {
    assert.deepEqual(glowRatioWeights(7, 5), { coarse: 0, fine: 0 });
    assert.deepEqual(glowRatioWeights(7, 4), { coarse: 1, fine: 0 });
    assert.deepEqual(glowRatioWeights(7, 6), { coarse: 0, fine: 1 });
    const rule = {
        cap0: 6.5, capSlope: 7.6, capMax: 20.3, bright: 0.4, brightMin: 0.4, size0: 0.42,
        sizeZoom: 0.25, sizeGrow: 0.12, sizeMax: 4, growFrom: 1.6, growTo: 2.5,
    };
    const near = lightRuleAtZoom(rule, Math.log2(500));
    assert.equal(lightRuleAtZoom(rule, 0).cap, 6.5);
    assert.equal(near.cap, 20.3);
    assert.ok(Math.abs(near.sizeBase - 0.67) < 1e-9);
});

test('softening keeps all light and does nothing on a 1x screen', () => {
    assert.deepEqual(pointSoftening(0.42, 1).weights, [1, 0, 0]);
    for (const scale of [1, 1.25, 1.5, 2, 2.5, 3, 8]) {
        const { variance, weights: [w0, w1, w2] } = pointSoftening(0.42, scale);
        assert.ok(Math.abs(w0 + 2 * w1 + 2 * w2 - 1) < 1e-9);
        assert.ok(Math.abs(2 * w1 + 8 * w2 - variance) < 1e-9);
        assert.ok(w0 >= w1 && w1 >= w2 && w2 >= 0, `${scale}: ${w0} ${w1} ${w2}`);
        assert.ok(variance <= 0.42 ** 2 * (scale * scale - 1) + 1e-9);
    }
});
