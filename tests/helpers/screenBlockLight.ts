import { computeRtcAxis } from '../../src/core/TileGpuStore.ts';
import { INTERNAL_DIAGNOSTICS } from '../../src/lib/diagnostics.ts';

export interface TruthRowsSpec {
  /** Normalized `[0..1]` X coordinate (`x_u16 / 65535` in root tile space). */
  nx: Float32Array | Float64Array | ReadonlyArray<number>;
  /** Normalized `[0..1]` Y coordinate from top (`y_u16 / 65535` in root tile space). */
  ny: Float32Array | Float64Array | ReadonlyArray<number>;
  /** Optional per-row weight (defaults to `1` per row; non-positive / `NaN` rows contribute `0`). */
  weights?: Float32Array | Float64Array | Int16Array | ReadonlyArray<number | null> | null;
  /** Optional per-row filter mask (`1` / `true` = selected, `0` / `false` = culled). */
  selectedMask?: Uint8Array | ReadonlyArray<number | boolean> | null;
}

/** Optional inclusive canvas-pixel blackout rectangle for negative-control fault injection tests. */
export interface PixelBlackoutRect {
  minPx: number;
  maxPx: number;
  minPy: number;
  maxPy: number;
}

export interface ScreenBlockLightReading {
  width: number;
  height: number;
  blockPx: number;
  cols: number;
  rows: number;
  windowGrid: number;
  gpuTotal: number;
  gpuBlocks: number[];
  gpuWindows: number[];
  camLeft: number;
  camRight: number;
  camBottom: number;
  camTop: number;
  rtcXBase: number;
  rtcXStep: number;
  rtcYBase: number;
  rtcYStep: number;
  xIsY16: boolean;
  yIsX16: boolean;
  loadedRows: number;
  densityInfo: { kind: string; reason: string };
}

export interface WorstTableWindowSummary {
  wx: number;
  wy: number;
  rows: number;
  gpuLight: number;
  truthLight: number;
  relError: number;
}

export interface ScreenBlockLightComparison {
  width: number;
  height: number;
  blockPx: number;
  cols: number;
  rows: number;
  numBlocks: number;
  activeTruthBlocks: number;
  gpuTotal: number;
  truthTotal: number;
  /** `|gpuTotal - truthTotal| / truthTotal` */
  relTotalError: number;
  /** `0.5 * sum_b |gpuBlock[b] / gpuTotal - truthBlock[b] / truthTotal|` across every screen block */
  misplacedLightFraction: number;
  /** `0.5 * sum_b |gpuBlock[b] - truthBlock[b]| / truthTotal` across every screen block */
  relHalfL1Error: number;
  maxBlockShareDiff: number;
  /** Number of `windowGrid x windowGrid` table windows fully on screen with `>= minWindowRows` matching rows */
  checkedWindows: number;
  /** Worst per-window `|gpuWindow - truthWindow| / truthWindow` across all checked windows */
  maxWindowRelError: number;
  worstWindow: WorstTableWindowSummary | null;
  loadedRows: number;
  densityInfo: { kind: string; reason: string };
}

/**
 * Reads `ComputeRasterizer.accumBuffer` (`4 x u32` linear-flux `Mode 0`) on the active WebGPU device
 * and sums the rendered row/weight light inside every `blockPx x blockPx` screen block and every
 * `windowGrid x windowGrid` (`8 x 8` default) normalized `[0..1]^2` table window.
 */
export async function readScreenBlockLight(
  plot: any,
  opts?: {
    blockPx?: number;
    windowGrid?: number;
    blackoutRect?: PixelBlackoutRect | null;
  }
): Promise<ScreenBlockLightReading> {
  const blockPx = Math.max(4, Math.trunc(opts?.blockPx ?? 20));
  const windowGrid = Math.max(1, Math.trunc(opts?.windowGrid ?? 8));
  const blackout = opts?.blackoutRect ?? null;
  const diag = plot[INTERNAL_DIAGNOSTICS]();
  const store = diag.tileStore;
  const cr = plot.computeRasterizer;
  const rw = plot.rendererWrapper;
  const dev: GPUDevice = rw.device;

  await dev.queue.onSubmittedWorkDone();

  const W: number = rw.canvas.width;
  const H: number = rw.canvas.height;
  const cols = Math.ceil(W / blockPx);
  const rows = Math.ceil(H / blockPx);
  const numBlocks = cols * rows;
  const gpuBlocks = new Float64Array(numBlocks);
  const gpuWindows = new Float64Array(windowGrid * windowGrid);

  const relZoom = rw.camera.zoom / Math.max(1e-30, rw.baseZoom);
  const zp = store.evaluateLinearFluxZoomParams(relZoom);
  if (!zp || !cr.accumBuffer) {
    throw new Error('Linear-flux accumBuffer is not active on this plot');
  }

  const cam = rw.camera;
  const camLeft = cam.position.x + cam.left / cam.zoom;
  const camRight = cam.position.x + cam.right / cam.zoom;
  const camBottom = cam.position.y + cam.bottom / cam.zoom;
  const camTop = cam.position.y + cam.top / cam.zoom;
  const camSpanX = camRight - camLeft;
  const camSpanY = camTop - camBottom;
  const cfg = store.currentConfig;
  const rtcX = computeRtcAxis(cfg.x, 0, 0, 1, false, camLeft);
  const rtcY = computeRtcAxis(cfg.y, 0, 0, 1, true, camTop);
  const xIsY16 = cfg.x.field === 'y_u16';
  const yIsX16 = cfg.y.field === 'x_u16';
  const invRtcStepX = Math.abs(rtcX.step) > 1e-20 ? 1.0 / rtcX.step : 0.0;
  const invRtcStepY = Math.abs(rtcY.step) > 1e-20 ? 1.0 / rtcY.step : 0.0;

  const byteLen = W * H * 16;
  const stg = dev.createBuffer({
    size: byteLen,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const enc = dev.createCommandEncoder();
  enc.copyBufferToBuffer(cr.accumBuffer, 0, stg, 0, byteLen);
  dev.queue.submit([enc.finish()]);
  await stg.mapAsync(GPUMapMode.READ);

  const u32 = new Uint32Array(stg.getMappedRange(0, byteLen));
  const chOff = zp.linearPalette ? 3 : 0;
  const unitScale = zp.cap / zp.fluxToU32Scale;
  let gpuTotal = 0;

  for (let py = 0; py < H; py++) {
    const by = Math.floor(py / blockPx);
    const rowOff = py * W;
    const bRowOff = by * cols;
    const fromTopY = ((py + 0.5) / H) * camSpanY;
    const axY = (fromTopY - rtcY.base) * invRtcStepY;
    const inBlackoutY = blackout !== null && py >= blackout.minPy && py <= blackout.maxPy;
    for (let px = 0; px < W; px++) {
      if (inBlackoutY && px >= blackout!.minPx && px <= blackout!.maxPx) {
        continue;
      }
      const w = u32[(rowOff + px) * 4 + chOff] * unitScale;
      if (w > 0) {
        gpuBlocks[bRowOff + Math.floor(px / blockPx)] += w;
        gpuTotal += w;

        const relWorldX = ((px + 0.5) / W) * camSpanX;
        const axX = (relWorldX - rtcX.base) * invRtcStepX;
        const u = xIsY16 ? axY : axX;
        const v = yIsX16 ? axX : axY;
        if (u >= 0.0 && u < 1.0 && v >= 0.0 && v < 1.0) {
          const wx = Math.min(windowGrid - 1, Math.floor(u * windowGrid));
          const wy = Math.min(windowGrid - 1, Math.floor(v * windowGrid));
          gpuWindows[wy * windowGrid + wx] += w;
        }
      }
    }
  }
  stg.unmap();
  stg.destroy();

  return {
    width: W,
    height: H,
    blockPx,
    cols,
    rows,
    windowGrid,
    gpuTotal,
    gpuBlocks: Array.from(gpuBlocks),
    gpuWindows: Array.from(gpuWindows),
    camLeft,
    camRight,
    camBottom,
    camTop,
    rtcXBase: rtcX.base,
    rtcXStep: rtcX.step,
    rtcYBase: rtcY.base,
    rtcYStep: rtcY.step,
    xIsY16,
    yIsX16,
    loadedRows: store.getActivePointsCount(),
    densityInfo: plot.getDensityInfo(),
  };
}

/**
 * Projects ground-truth table rows into BOTH the `blockPx x blockPx` screen grid and the
 * `windowGrid x windowGrid` (`8 x 8` default) table windows, comparing every screen block AND
 * every fully-on-screen table window containing `>= minWindowRows` (`500` default) matching rows.
 */
export function compareScreenBlockLightAgainstTruth(
  reading: ScreenBlockLightReading,
  truth: TruthRowsSpec,
  opts?: { minWindowRows?: number }
): ScreenBlockLightComparison {
  const minWindowRows = opts?.minWindowRows ?? 500;
  const G = reading.windowGrid ?? 8;
  const numBlocks = reading.cols * reading.rows;
  const truthBlocks = new Float64Array(numBlocks);
  const truthWindows = new Float64Array(G * G);
  const truthWindowRows = new Uint32Array(G * G);
  const invSpanX = 1.0 / Math.max(1e-12, reading.camRight - reading.camLeft);
  const invSpanY = 1.0 / Math.max(1e-12, reading.camTop - reading.camBottom);
  const { width: W, height: H, blockPx, cols, rows } = reading;
  const { nx, ny, weights, selectedMask } = truth;
  const n = Math.min(nx.length, ny.length);

  let truthTotal = 0;
  for (let i = 0; i < n; i++) {
    if (selectedMask && !selectedMask[i]) continue;
    const rawW = weights ? weights[i] : 1.0;
    const w = rawW === null || rawW === undefined ? 0 : Number(rawW);
    if (!(w > 0) || !Number.isFinite(w)) continue;

    const u = nx[i];
    const v = ny[i];
    if (u >= 0.0 && u < 1.0 && v >= 0.0 && v < 1.0) {
      const wx = Math.min(G - 1, Math.floor(u * G));
      const wy = Math.min(G - 1, Math.floor(v * G));
      const wIdx = wy * G + wx;
      truthWindowRows[wIdx] += 1;
      truthWindows[wIdx] += w;
    }

    const relWorldX = reading.rtcXBase + (reading.xIsY16 ? v : u) * reading.rtcXStep;
    const fromTopY = reading.rtcYBase + (reading.yIsX16 ? u : v) * reading.rtcYStep;
    const fx = relWorldX * invSpanX * W;
    const fy = fromTopY * invSpanY * H;
    if (fx < 0 || fx >= W || fy < 0 || fy >= H) continue;

    const bx = Math.min(cols - 1, Math.floor(fx / blockPx));
    const by = Math.min(rows - 1, Math.floor(fy / blockPx));
    truthBlocks[by * cols + bx] += w;
    truthTotal += w;
  }

  const safeGpuTotal = Math.max(1e-12, reading.gpuTotal);
  const safeTruthTotal = Math.max(1e-12, truthTotal);
  let sumShareDiff = 0;
  let sumAbsDiff = 0;
  let maxBlockShareDiff = 0;
  let activeTruthBlocks = 0;

  for (let b = 0; b < numBlocks; b++) {
    const gVal = reading.gpuBlocks[b] ?? 0;
    const tVal = truthBlocks[b];
    if (tVal > 0) activeTruthBlocks++;
    const shareDiff = Math.abs(gVal / safeGpuTotal - tVal / safeTruthTotal);
    sumShareDiff += shareDiff;
    sumAbsDiff += Math.abs(gVal - tVal);
    if (shareDiff > maxBlockShareDiff) maxBlockShareDiff = shareDiff;
  }

  let checkedWindows = 0;
  let maxWindowRelError = 0;
  let worstWindow: WorstTableWindowSummary | null = null;

  for (let wy = 0; wy < G; wy++) {
    const v0 = wy / G;
    const v1 = (wy + 1) / G;
    for (let wx = 0; wx < G; wx++) {
      const wIdx = wy * G + wx;
      const rowCount = truthWindowRows[wIdx];
      if (rowCount < minWindowRows) continue;

      const u0 = wx / G;
      const u1 = (wx + 1) / G;
      const fxA = (reading.rtcXBase + (reading.xIsY16 ? v0 : u0) * reading.rtcXStep) * invSpanX * W;
      const fxB = (reading.rtcXBase + (reading.xIsY16 ? v1 : u1) * reading.rtcXStep) * invSpanX * W;
      const fyA = (reading.rtcYBase + (reading.yIsX16 ? u0 : v0) * reading.rtcYStep) * invSpanY * H;
      const fyB = (reading.rtcYBase + (reading.yIsX16 ? u1 : v1) * reading.rtcYStep) * invSpanY * H;
      const pxMin = Math.min(fxA, fxB);
      const pxMax = Math.max(fxA, fxB);
      const pyMin = Math.min(fyA, fyB);
      const pyMax = Math.max(fyA, fyB);
      if (pxMin < -1e-3 || pxMax > W + 1e-3 || pyMin < -1e-3 || pyMax > H + 1e-3) {
        continue;
      }

      checkedWindows++;
      const gLight = reading.gpuWindows?.[wIdx] ?? 0;
      const tLight = truthWindows[wIdx];
      const relErr = Math.abs(gLight - tLight) / Math.max(1e-12, tLight);
      if (relErr > maxWindowRelError || worstWindow === null) {
        maxWindowRelError = relErr;
        worstWindow = {
          wx,
          wy,
          rows: rowCount,
          gpuLight: gLight,
          truthLight: tLight,
          relError: relErr,
        };
      }
    }
  }

  return {
    width: W,
    height: H,
    blockPx,
    cols,
    rows,
    numBlocks,
    activeTruthBlocks,
    gpuTotal: reading.gpuTotal,
    truthTotal,
    relTotalError: Math.abs(reading.gpuTotal - truthTotal) / safeTruthTotal,
    misplacedLightFraction: 0.5 * sumShareDiff,
    relHalfL1Error: (0.5 * sumAbsDiff) / safeTruthTotal,
    maxBlockShareDiff,
    checkedWindows,
    maxWindowRelError,
    worstWindow,
    loadedRows: reading.loadedRows,
    densityInfo: reading.densityInfo,
  };
}

/** Browser-side one-shot convenience wrapper combining `readScreenBlockLight` + `compareScreenBlockLightAgainstTruth`. */
export async function measureScreenBlockLightAgainstTruth(
  plot: any,
  truth: TruthRowsSpec,
  opts?: { blockPx?: number; windowGrid?: number; minWindowRows?: number }
): Promise<ScreenBlockLightComparison> {
  const reading = await readScreenBlockLight(plot, opts);
  return compareScreenBlockLightAgainstTruth(reading, truth, opts);
}
