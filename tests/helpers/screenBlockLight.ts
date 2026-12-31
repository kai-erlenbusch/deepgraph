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

export interface ScreenBlockLightReading {
  width: number;
  height: number;
  blockPx: number;
  cols: number;
  rows: number;
  gpuTotal: number;
  gpuBlocks: number[];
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
  loadedRows: number;
  densityInfo: { kind: string; reason: string };
}

/**
 * Reads `ComputeRasterizer.accumBuffer` (`4 x u32` linear-flux `Mode 0`) on the active WebGPU device
 * and sums the rendered row/weight light inside every `blockPx x blockPx` block of the screen.
 */
export async function readScreenBlockLight(
  plot: any,
  opts?: { blockPx?: number }
): Promise<ScreenBlockLightReading> {
  const blockPx = Math.max(4, Math.trunc(opts?.blockPx ?? 20));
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

  const relZoom = rw.camera.zoom / Math.max(1e-30, rw.baseZoom);
  const zp = store.evaluateLinearFluxZoomParams(relZoom);
  if (!zp || !cr.accumBuffer) {
    throw new Error('Linear-flux accumBuffer is not active on this plot');
  }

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
    for (let px = 0; px < W; px++) {
      const w = u32[(rowOff + px) * 4 + chOff] * unitScale;
      if (w > 0) {
        gpuBlocks[bRowOff + Math.floor(px / blockPx)] += w;
        gpuTotal += w;
      }
    }
  }
  stg.unmap();
  stg.destroy();

  const cam = rw.camera;
  const camLeft = cam.position.x + cam.left / cam.zoom;
  const camRight = cam.position.x + cam.right / cam.zoom;
  const camBottom = cam.position.y + cam.bottom / cam.zoom;
  const camTop = cam.position.y + cam.top / cam.zoom;
  const cfg = store.currentConfig;
  const rtcX = computeRtcAxis(cfg.x, 0, 0, 1, false, camLeft);
  const rtcY = computeRtcAxis(cfg.y, 0, 0, 1, true, camTop);

  return {
    width: W,
    height: H,
    blockPx,
    cols,
    rows,
    gpuTotal,
    gpuBlocks: Array.from(gpuBlocks),
    camLeft,
    camRight,
    camBottom,
    camTop,
    rtcXBase: rtcX.base,
    rtcXStep: rtcX.step,
    rtcYBase: rtcY.base,
    rtcYStep: rtcY.step,
    xIsY16: cfg.x.field === 'y_u16',
    yIsX16: cfg.y.field === 'x_u16',
    loadedRows: store.getActivePointsCount(),
    densityInfo: plot.getDensityInfo(),
  };
}

/**
 * Projects ground-truth table rows into the same `blockPx x blockPx` screen grid and compares
 * every block of the screen (including empty background blocks) against the GPU `accumBuffer` reading.
 */
export function compareScreenBlockLightAgainstTruth(
  reading: ScreenBlockLightReading,
  truth: TruthRowsSpec
): ScreenBlockLightComparison {
  const numBlocks = reading.cols * reading.rows;
  const truthBlocks = new Float64Array(numBlocks);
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

    const relWorldX = reading.rtcXBase + (reading.xIsY16 ? ny[i] : nx[i]) * reading.rtcXStep;
    const fromTopY = reading.rtcYBase + (reading.yIsX16 ? nx[i] : ny[i]) * reading.rtcYStep;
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
    loadedRows: reading.loadedRows,
    densityInfo: reading.densityInfo,
  };
}

/** Browser-side one-shot convenience wrapper combining `readScreenBlockLight` + `compareScreenBlockLightAgainstTruth`. */
export async function measureScreenBlockLightAgainstTruth(
  plot: any,
  truth: TruthRowsSpec,
  opts?: { blockPx?: number }
): Promise<ScreenBlockLightComparison> {
  const reading = await readScreenBlockLight(plot, opts);
  return compareScreenBlockLightAgainstTruth(reading, truth);
}
