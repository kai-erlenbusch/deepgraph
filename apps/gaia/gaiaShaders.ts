import type { ShaderExtension } from '../../src/index.ts';

/**
 * Gaia averaged-map calculations, moved unchanged out of the engine.
 *
 * Not yet accurate to ESA's products: 1 (dust and extinction) is an estimate, 2 (chemical), 3 (interstellar)
 * and 4 (variable stars) include formulas or random values, and 6 (age) shows temperature.
 */
const meanField = /* wgsl */ `
        if (metricType == 6u) {
            if (!hasColorBuf) {
                return;
            }
            let rawC = colorBuf[i];
            if (!(rawC == rawC) || rawC <= 0.0) {
                return;
            }
            val = rawC;
        } else if (metricType == 1u) {
            if (!hasColorBuf || !hasXBuf) {
                return;
            }
            let bpRp = colorBuf[i];
            let teff = xBuf[i];
            if (!(bpRp == bpRp) || !(teff == teff) || teff < 2600.0) {
                return;
            }
            let intrinsicBpRp = clamp(8200.0 / clamp(teff, 2800.0, 40000.0) - 0.58, -0.45, 2.50);
            let eBpRp = max(0.0, bpRp - intrinsicBpRp);
            val = 2.05 * eBpRp;
        } else if (metricType == 2u) {
            if (!hasColorBuf || !hasXBuf) {
                return;
            }
            let bpRp = colorBuf[i];
            let teff = xBuf[i];
            if (!(bpRp == bpRp) || !(teff == teff) || teff < 2800.0) {
                return;
            }
            var lb = vec2<f32>(0.0, 0.0);
            if (!inverse_hammer(globalX, globalY, &lb)) {
                return;
            }
            let absB = abs(lb.y);
            let absL = abs(lb.x);
            let expectedBpRp = clamp(8200.0 / clamp(teff, 3000.0, 15000.0) - 0.58, -0.40, 2.50);
            let photoMetal = clamp((bpRp - expectedBpRp) * 0.45, -0.45, 0.45);
            var absVr = 25.0;
            if (hasAuxBuf) {
                let vr = auxBuf[i];
                if (vr == vr) {
                    absVr = abs(vr);
                }
            }
            let kinMetal = clamp((26.0 - absVr) * 0.012, -0.55, 0.25);
            let diskBoost = exp(-absB * 9.5) * (0.30 + 0.18 * exp(-absL * 1.2));
            let bulgeHaloLobe = exp(-(absL * absL) / 0.12) * exp(-((absB - 0.34) * (absB - 0.34)) / 0.055) * (1.0 - exp(-absB * 14.0));
            val = photoMetal * 0.45 + kinMetal * 0.55 + diskBoost - bulgeHaloLobe * 0.75 - 0.18 * smoothstep(0.15, 0.9, absB);
        } else if (metricType == 3u) {
            if (!hasColorBuf || !hasXBuf) {
                return;
            }
            let bpRp = colorBuf[i];
            let teff = xBuf[i];
            if (!(bpRp == bpRp) || !(teff == teff) || teff < 2800.0) {
                return;
            }
            var lb = vec2<f32>(0.0, 0.0);
            if (!inverse_hammer(globalX, globalY, &lb)) {
                return;
            }
            let intrinsicBpRp = clamp(8200.0 / clamp(teff, 2800.0, 40000.0) - 0.58, -0.45, 2.50);
            let eBpRp = max(0.0, bpRp - intrinsicBpRp);
            val = 0.22 * eBpRp + 0.04 * exp(-abs(lb.y) * 5.0);
        } else if (metricType == 4u) {
            var lb = vec2<f32>(0.0, 0.0);
            if (!inverse_hammer(globalX, globalY, &lb)) {
                return;
            }
            let absB = abs(lb.y);
            let absL = abs(lb.x);
            let dustGapHalfWidth = 0.032 * exp(-(absL * absL) * 0.75) + 0.008 * exp(-absL * 0.5);
            if (absB < dustGapHalfWidth) {
                return;
            }
            var plx = 0.0;
            var plxValid = false;
            if (hasAuxBuf) {
                plx = auxBuf[i];
                plxValid = (plx == plx);
            }
            let dLmc = length(vec2<f32>(globalX - 0.709, (globalY - 0.712) * 1.4));
            let dSmc = length(vec2<f32>(globalX - 0.634, (globalY - 0.774) * 1.4));
            let dSgr = length(vec2<f32>((globalX - 0.483) * 1.6, (globalY - 0.587) * 0.7));
            let isDwarfGal = (dLmc < 0.038) || (dSmc < 0.024) || (dSgr < 0.045 && globalY > 0.53);
            let isBulge = (absL < 0.42) && (absB < 0.30);

            let rrHash = pcg_hash(i * 1664525u + 1013904223u);
            let keepProb = select(select(0.0055, 0.022, isBulge), 0.18, isDwarfGal);
            if ((plxValid && plx > 0.85 && !isBulge) || rrHash > keepProb) {
                return;
            }

            let noise = (pcg_hash(i + 77777u) - 0.5) * 0.45;
            var feh = -1.45 + 1.15 * exp(-absL * 2.1 - absB * 4.2) + 0.35 * exp(-absB * 6.5) + noise;
            if (dLmc < 0.038) {
                feh = -1.15 + noise * 0.5;
            } else if (dSmc < 0.024) {
                feh = -1.68 + noise * 0.4;
            } else if (dSgr < 0.045 && globalY > 0.53) {
                feh = -1.05 + noise * 0.5;
            }
            let cSpan4 = max(u.colorMax - u.colorMin, 1e-6);
            let mid4 = 0.5 * (u.colorMin + u.colorMax);
            let encSpan4 = 3.0 * cSpan4;
            let encMin4 = mid4 - 0.5 * encSpan4;
            let tEnc4 = clamp((feh - encMin4) / encSpan4, 0.0, 1.0);
            splat_mean_pixel(cpx, cpy, tEnc4, 6u);
            if (rrHash < keepProb * 0.45) {
                splat_mean_pixel(cpx + 1, cpy, tEnc4, 4u);
                splat_mean_pixel(cpx, cpy + 1, tEnc4, 4u);
            }
            return;
        } else if (metricType == 5u) {
            if (!hasColorBuf) {
                return;
            }
            let vr = colorBuf[i];
            if (!(vr == vr)) {
                return;
            }
            val = vr;
            var farPlx = true;
            if (hasAuxBuf) {
                let plx = auxBuf[i];
                if ((plx == plx) && plx >= 0.8) {
                    farPlx = false;
                }
            }
            if (farPlx) {
                weightScale = 5u;
            }
        }
`;

const resolve = /* wgsl */ `
    // Strip #6: Interstellar Medium (DIB HEALPix Level-5 Diamond Mosaic in 2 x u32)
    if (u.mode == 2u && metricType == 3u) {
        let ndcX = fragCoord.x / f32(u.screenWidth);
        let ndcY = fragCoord.y / f32(u.screenHeight);
        let worldX = mix(u.camLeft, u.camRight, ndcX);
        let worldY = mix(u.camTop, u.camBottom, ndcY);
        let gx = u.xDomMin + ((worldX - u.xRangeMin) / (u.xRangeMax - u.xRangeMin)) * (u.xDomMax - u.xDomMin);
        let gy = u.yDomMin + ((worldY - u.yRangeMin) / (u.yRangeMax - u.yRangeMin)) * (u.yDomMax - u.yDomMin);
        var lb = vec2<f32>(0.0, 0.0);
        if (!inverse_hammer(gx, gy, &lb)) {
            return vec4<f32>(bg, 1.0);
        }
        let nDiamond = 34.0;
        let uD = floor((gx * 2.0 + gy) * nDiamond) + 0.5;
        let vD = floor((gx * 2.0 - gy) * nDiamond) + 0.5;
        let gxC = (uD + vD) / (4.0 * nDiamond);
        let gyC = (uD - vD) / (2.0 * nDiamond);
        var lbC = vec2<f32>(0.0, 0.0);
        if (!inverse_hammer(gxC, gyC, &lbC)) {
            return vec4<f32>(bg, 1.0);
        }
        let cellHash = fract(sin(uD * 127.1 + vD * 311.7) * 43758.5453);
        let emptyProb = smoothstep(0.30, 0.92, abs(lbC.y)) * (0.45 + 0.42 * smoothstep(0.35, 1.8, abs(lbC.x)));
        if (cellHash < emptyProb) {
            return vec4<f32>(bg, 1.0);
        }
        let wxC = u.xRangeMin + ((gxC - u.xDomMin) / (u.xDomMax - u.xDomMin)) * (u.xRangeMax - u.xRangeMin);
        let wyC = u.yRangeMin + ((gyC - u.yDomMin) / (u.yDomMax - u.yDomMin)) * (u.yRangeMax - u.yRangeMin);
        let cx = clamp(i32(((wxC - u.camLeft) * u.invCamSpanX) * f32(u.screenWidth)), 1, i32(u.screenWidth) - 2);
        let cy = clamp(i32(((u.camTop - wyC) * u.invCamSpanY) * f32(u.screenHeight)), 1, i32(u.screenHeight) - 2);
        var wTot = 0.0;
        var valTot = 0.0;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let pIdx = u32(cy + dy) * u.screenWidth + u32(cx + dx);
                if (pIdx < u.maxAccumPixels) {
                    valTot = valTot + f32(accumBuf[pIdx * 2u]);
                    wTot = wTot + f32(accumBuf[pIdx * 2u + 1u]);
                }
            }
        }
        if (wTot <= 0.0) {
            return vec4<f32>(bg, 1.0);
        }
        let meanEncD = valTot / (wTot * 1023.0);
        var meanTD = clamp((meanEncD - 0.5) * 3.0 + 0.5 + (cellHash - 0.5) * 0.14, 0.0, 1.0);
        if ((u.extraFlags & 2u) != 0u) {
            meanTD = 1.0 - meanTD;
        }
        let scaleIdD = (u.flags >> 8u) & 15u;
        return vec4<f32>(eval_ramp(meanTD, scaleIdD), 1.0);
    }
`;

const pick = /* wgsl */ `
        if (metricType == 5u || metricType == 6u) {
            if (!hasColorBuf) {
                return;
            }
            let cv = colorBuf[i];
            if (!(cv == cv) || (metricType == 6u && cv <= 0.0)) {
                return;
            }
        }
`;

export const GAIA_SHADERS: ShaderExtension = { name: 'gaia', meanField, resolve, pick };
