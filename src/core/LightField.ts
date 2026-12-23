import { FileSource, PMTiles, type Source } from 'pmtiles';
import type { CustomRangeSource, TileSource } from '../lib/types.ts';
import type { GpuTileSlot } from './TileGpuStore.ts';

/**
 * Light drawing for the optical sky (used when a dataset has a companion light file).
 *
 * Every point adds light in proportion to its brightness, up to a limit that rises with zoom.
 * The companion file holds, per tile, the summed light of all points stored in deeper tiles. That
 * light is drawn as a smooth glow until the deeper tiles are on screen, so none is ever missing or
 * counted twice. One brightness curve, set from the light on screen, is applied at the end.
 */

const GRID = 128;
const MAX_LAYERS = 256;
const MAX_REQUESTS = 24;
const FADE_SEC = 0.3;
const QUAD_FLOATS = 12;
const BLOCK_CSS_PX = 8;
const HIST_BINS = 512;
/** Fixed-point steps per unit of light in the accumulation buffer. */
export const LIGHT_SCALE = 16384;

export interface LightRule {
    cap0: number;
    capSlope: number;
    capMax: number;
    bright: number;
    brightMin: number;
    size0: number;
    sizeZoom: number;
    sizeGrow: number;
    sizeMax: number;
    growFrom: number;
    growTo: number;
}

/** The rule at one zoom level, ready for the point shader. */
export interface LightRuleAtZoom {
    cap: number;
    brightExponent: number;
    sizeBase: number;
    sizeGrow: number;
    sizeMax: number;
    size0: number;
}

export function lightRuleAtZoom(r: LightRule, log2Zoom: number): LightRuleAtZoom {
    const lz = Math.max(0, log2Zoom) * Math.LOG10E * Math.LN2;
    const t = Math.min(1, Math.max(0, (lz - r.growFrom) / (r.growTo - r.growFrom)));
    const g = t * t * (3 - 2 * t);
    return {
        cap: Math.min(r.cap0 + r.capSlope * lz, r.capMax),
        brightExponent: r.bright * Math.max(g, r.brightMin),
        sizeBase: r.size0 + r.sizeZoom * g,
        sizeGrow: r.sizeGrow * g,
        sizeMax: r.sizeMax,
        size0: r.size0,
    };
}

/**
 * Every point is drawn on 2x2 pixels where possible. On sharp screens that would leave specks, so
 * the summed points are softened once per pixel instead. Returns the variance added (px^2) and the
 * weights of the pixel itself and its neighbours at distance 1 and 2.
 */
export function pointSoftening(
    size0: number,
    pxScale: number
): { variance: number; weights: [number, number, number] } {
    const variance = size0 * size0 * Math.max(0, pxScale * pxScale - 1);
    if (variance <= 0.6) return { variance, weights: [1 - variance, variance / 2, 0] };
    // Bell shape over five pixels; beyond that the point size itself makes up the difference
    const spread = Math.min(variance, 1.2);
    const [w1, w2] = [Math.exp(-0.5 / spread), Math.exp(-2 / spread)];
    const sum = 1 + 2 * w1 + 2 * w2;
    return { variance: (2 * w1 + 8 * w2) / sum, weights: [1 / sum, w1 / sum, w2 / sum] };
}

/**
 * Glow is stored for three zooms per level: coarse, main and fine (log2 zoom z-3, z-2, z-1).
 * Returns the weights of the coarse and fine brightness ratios (log2) for a zoom.
 */
export function glowRatioWeights(z: number, log2Zoom: number): { coarse: number; fine: number } {
    const q = Math.max(0, log2Zoom);
    const main = Math.max(0, z - 2);
    if (q >= main) {
        const span = Math.max(0, z - 1) - main;
        return { coarse: 0, fine: span > 0 ? Math.min(1.5, (q - main) / span) : 0 };
    }
    const span = main - Math.max(0, z - 3);
    return { coarse: span > 0 ? Math.min(2, (main - q) / span) : 0, fine: 0 };
}

/** Byte planes r, g, b, exponent, coarse ratio, fine ratio -> `rgb9e5ufloat` texels + `rg8unorm` ratios. */
export function decodeGlow(bytes: Uint8Array): {
    size: number;
    light: Uint32Array<ArrayBuffer>;
    ratio: Uint8Array<ArrayBuffer>;
} {
    const n = bytes.length / 6;
    const size = Math.sqrt(n);
    if (!Number.isInteger(size) || size < 2 || size > GRID) {
        throw new Error(`Unexpected light tile size (${bytes.length} bytes)`);
    }
    const light = new Uint32Array(n);
    const ratio = new Uint8Array(n * 2);
    for (let i = 0; i < n; i++) {
        const stored = bytes[3 * n + i];
        if (stored === 0) {
            ratio[i * 2] = ratio[i * 2 + 1] = 128;
            continue;
        }
        // Stored value = m8/256 * 2^(e-64); rgb9e5 value = m9/512 * 2^(e5-15)
        const e5 = stored - 64 + 15;
        if (e5 >= 0 && e5 <= 31) {
            light[i] =
                ((bytes[i] << 1) |
                    (bytes[n + i] << 10) |
                    (bytes[2 * n + i] << 19) |
                    (e5 << 27)) >>>
                0;
        } else if (e5 < 0 && e5 > -9) {
            const s = -e5;
            light[i] =
                ((bytes[i] << 1) >> s) |
                (((bytes[n + i] << 1) >> s) << 9) |
                (((bytes[2 * n + i] << 1) >> s) << 18);
        }
        ratio[i * 2] = bytes[4 * n + i];
        ratio[i * 2 + 1] = bytes[5 * n + i];
    }
    return { size, light, ratio };
}

export interface ShownTile {
    /** 0..1 share of this tile's points to draw; the rest is still shown by an ancestor's glow. */
    alpha: number;
}

export interface GlowQuadrant {
    key: string;
    z: number;
    qx: number;
    qy: number;
    /** Share of the quadrant's hidden light to draw as glow. */
    weight: number;
}

/**
 * Splits light between points and glow. A tile is shown only once its own glow is ready and its
 * parent is shown; it then fades in while the parent's glow for that quarter fades out by the same
 * amount, so the total stays constant.
 */
export function splitLight(
    keys: Iterable<string>,
    isReady: (key: string) => boolean,
    hasGlow: (key: string) => boolean,
    shownSince: Map<string, number>,
    nowSec: number
): { shown: Map<string, ShownTile>; quadrants: GlowQuadrant[]; fading: boolean } {
    const tiles = Array.from(keys, (key) => {
        const [z, x, y] = key.split('/').map(Number);
        return { key, z, x, y };
    }).sort((a, b) => a.z - b.z);
    const shown = new Map<string, ShownTile>();
    const fades = new Map<string, number>();
    let fading = false;

    for (const { key, z, x, y } of tiles) {
        const parent = z === 0 ? null : shown.get(`${z - 1}/${x >> 1}/${y >> 1}`);
        if (parent === undefined || !isReady(key)) continue;
        let since = shownSince.get(key);
        if (since === undefined) {
            since = nowSec;
            shownSince.set(key, since);
        }
        const t = Math.min(1, Math.max(0, (nowSec - since) / FADE_SEC));
        if (t < 1) fading = true;
        const fade = t * t * (3 - 2 * t);
        fades.set(key, fade);
        shown.set(key, { alpha: (parent?.alpha ?? 1) * fade });
    }
    for (const key of Array.from(shownSince.keys())) {
        if (!shown.has(key)) shownSince.delete(key);
    }

    const quadrants: GlowQuadrant[] = [];
    for (const { key, z, x, y } of tiles) {
        const tile = shown.get(key);
        if (!tile || !hasGlow(key)) continue;
        for (let q = 0; q < 4; q++) {
            const qx = q & 1;
            const qy = q >> 1;
            const childFade = fades.get(`${z + 1}/${2 * x + qx}/${2 * y + qy}`) ?? 0;
            const weight = tile.alpha * (1 - childFade);
            if (weight > 0) quadrants.push({ key, z, qx, qy, weight });
        }
    }
    return { shown, quadrants, fading };
}

function toPmtilesSource(source: TileSource): string | Source {
    if (typeof source === 'string') return source;
    if (typeof File !== 'undefined' && source instanceof File) return new FileSource(source);
    const custom = source as CustomRangeSource;
    return {
        getKey: () => custom.key ?? custom.getKey?.() ?? 'light',
        getBytes: (offset, length, signal, etag) => custom.getBytes(offset, length, signal, etag),
    };
}

interface GlowTile {
    layer: number; // -1: this tile has no glow (nothing is stored below it)
    size: number;
    lastUsed: number;
}

const TONE_WGSL = /* wgsl */ `
fn light_lum(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.30, 0.59, 0.11));
}
`;

export class LightField {
    public readonly magnitudeField: string;
    public readonly colorField: string;
    public readonly rule: LightRule;
    public onChange: (() => void) | null = null;

    private device: GPUDevice;
    private archive: PMTiles;
    private ratioRange: [number, number];
    private abort = new AbortController();
    private disposed = false;

    private tiles = new Map<string, GlowTile>();
    private failedUntil = new Map<string, number>();
    private loading = new Set<string>();
    private freeLayers: number[] = [];
    private shownSince = new Map<string, number>();
    private frame = 0;
    private fading = false;
    private waiting = false;

    private lightTexture: GPUTexture;
    private ratioTexture: GPUTexture;
    private sampler: GPUSampler;
    private quadData = new Float32Array(MAX_LAYERS * 4 * QUAD_FLOATS);
    private quadBuffer: GPUBuffer;
    private quadCount = 0;
    private paramsBuffer: GPUBuffer;
    private histogramBuffer: GPUBuffer;
    private levelsBuffer: GPUBuffer;
    private blockBuffer: GPUBuffer | null = null;
    private glowTarget: GPUTexture | null = null;
    private glowView: GPUTextureView | null = null;
    private targetKey = '';
    private boundAccum: GPUBuffer | null = null;

    private pointsPipeline!: GPURenderPipeline;
    private pointsBindGroup: GPUBindGroup | null = null;
    private glowPipeline!: GPURenderPipeline;
    private glowBindGroup!: GPUBindGroup;
    private blockPipeline!: GPUComputePipeline;
    private countPipeline!: GPUComputePipeline;
    private levelsPipeline!: GPUComputePipeline;
    private levelsLayout!: GPUBindGroupLayout;
    private levelsBindGroup: GPUBindGroup | null = null;
    private toneLayout!: GPUBindGroupLayout;
    private toneBindGroup: GPUBindGroup | null = null;
    private tonePipelines!: Record<'main' | 'dim' | 'overlay', GPURenderPipeline>;

    /** Opens a light file. Throws if it is not one, or does not belong to this dataset. */
    public static async open(
        device: GPUDevice,
        canvasFormat: GPUTextureFormat,
        source: TileSource,
        expectedPoints?: number
    ): Promise<LightField> {
        const archive = new PMTiles(toPmtilesSource(source) as Source);
        const meta = (await archive.getMetadata()) as Record<string, any> | null;
        if (meta?.format !== 'arrowtiles-light' || !/^0\.1$/.test(String(meta.version))) {
            throw new Error('not a supported light file');
        }
        if (expectedPoints !== undefined && meta.points !== expectedPoints) {
            throw new Error(
                `light file covers ${meta.points} points but the dataset has ${expectedPoints}`
            );
        }
        return new LightField(device, canvasFormat, archive, meta);
    }

    private constructor(
        device: GPUDevice,
        canvasFormat: GPUTextureFormat,
        archive: PMTiles,
        meta: Record<string, any>
    ) {
        this.device = device;
        this.archive = archive;
        this.magnitudeField = String(meta.mag);
        this.colorField = String(meta.color);
        this.rule = meta.rule as LightRule;
        this.ratioRange = meta.ratioRange as [number, number];
        for (const v of [...Object.values(this.rule), ...this.ratioRange]) {
            if (!Number.isFinite(v)) throw new Error('light file has invalid settings');
        }
        for (let i = MAX_LAYERS - 1; i >= 0; i--) this.freeLayers.push(i);

        const texture = (label: string, format: GPUTextureFormat) =>
            device.createTexture({
                label,
                size: [GRID, GRID, MAX_LAYERS],
                format,
                usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            });
        this.lightTexture = texture('LightField_Light', 'rgb9e5ufloat');
        this.ratioTexture = texture('LightField_Ratio', 'rg8unorm');
        this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });

        const buffer = (label: string, size: number, usage: number) =>
            device.createBuffer({ label, size, usage: usage | GPUBufferUsage.COPY_DST });
        this.quadBuffer = buffer(
            'LightField_Quads',
            this.quadData.byteLength,
            GPUBufferUsage.VERTEX
        );
        this.paramsBuffer = buffer('LightField_Params', 48, GPUBufferUsage.UNIFORM);
        this.histogramBuffer = buffer(
            'LightField_Histogram',
            HIST_BINS * 2 * 4,
            GPUBufferUsage.STORAGE
        );
        this.levelsBuffer = buffer('LightField_Levels', 16, GPUBufferUsage.STORAGE);
        this.createPipelines(canvasFormat);
    }

    /** True while tiles are fading; the loop must keep drawing. */
    public get isFading(): boolean {
        return this.fading;
    }

    /** True while glow for tiles on screen is still loading. */
    public get isLoading(): boolean {
        return this.waiting || this.loading.size > 0;
    }

    /**
     * Decides what to draw as points and what as glow this frame.
     * `project` maps a tile-local 0..1 position to 0..1 screen position (y down).
     */
    public update(
        slots: ReadonlyArray<GpuTileSlot | null>,
        log2Zoom: number,
        nowSec: number,
        width: number,
        height: number,
        withGlow: boolean,
        project: (slot: GpuTileSlot, u: number, v: number) => [number, number]
    ): Map<string, ShownTile> {
        this.frame++;
        const visible = new Map<string, GpuTileSlot>();
        for (const slot of slots) if (slot && slot.visible) visible.set(slot.key, slot);
        this.request(visible.keys(), nowSec);

        const { shown, quadrants, fading } = splitLight(
            visible.keys(),
            (key) => this.tiles.has(key),
            (key) => (this.tiles.get(key)?.layer ?? -1) >= 0,
            this.shownSince,
            nowSec
        );
        this.fading = fading;

        this.quadCount = 0;
        if (withGlow) {
            const [r0, r1] = this.ratioRange;
            for (const q of quadrants) {
                if (this.quadCount >= MAX_LAYERS * 4) break;
                const slot = visible.get(q.key)!;
                const tile = this.tiles.get(q.key)!;
                const [ax, ay] = project(slot, q.qx * 0.5, q.qy * 0.5);
                const [bx, by] = project(slot, q.qx * 0.5 + 0.5, q.qy * 0.5 + 0.5);
                if (Math.max(ax, bx) < 0 || Math.min(ax, bx) > 1) continue;
                if (Math.max(ay, by) < 0 || Math.min(ay, by) > 1) continue;
                const half = tile.size / 2;
                const cellPx = Math.abs(((bx - ax) * width * (by - ay) * height) / (half * half));
                const { coarse, fine } = glowRatioWeights(q.z, log2Zoom);
                // log2(ratio) = r0 + texel * (r1 - r0)
                this.quadData.set(
                    [
                        ax * 2 - 1,
                        1 - ay * 2,
                        bx * 2 - 1,
                        1 - by * 2,
                        (q.qx * half) / GRID,
                        (q.qy * half) / GRID,
                        half / GRID,
                        tile.layer,
                        (q.weight / Math.max(1e-9, cellPx)) * Math.pow(2, r0 * (coarse + fine)),
                        coarse * (r1 - r0),
                        fine * (r1 - r0),
                        tile.size / GRID,
                    ],
                    this.quadCount * QUAD_FLOATS
                );
                this.quadCount++;
            }
            if (this.quadCount > 0) {
                this.device.queue.writeBuffer(
                    this.quadBuffer,
                    0,
                    this.quadData,
                    0,
                    this.quadCount * QUAD_FLOATS
                );
            }
        }
        return shown;
    }

    private request(keys: Iterable<string>, nowSec: number): void {
        const missing: string[] = [];
        for (const key of keys) {
            const tile = this.tiles.get(key);
            if (tile) tile.lastUsed = this.frame;
            else if (!this.loading.has(key) && nowSec >= (this.failedUntil.get(key) ?? 0)) {
                missing.push(key);
            }
        }
        this.waiting = missing.length > 0;
        // Coarse levels first: a tile cannot appear before its parent
        missing.sort((a, b) => parseInt(a, 10) - parseInt(b, 10));
        for (const key of missing) {
            if (this.loading.size >= MAX_REQUESTS) break;
            void this.loadTile(key);
        }
    }

    private async loadTile(key: string): Promise<void> {
        this.loading.add(key);
        try {
            const [z, x, y] = key.split('/').map(Number);
            const res = await this.archive.getZxy(z, x, y, this.abort.signal);
            if (this.disposed) return;
            if (!res) {
                this.tiles.set(key, { layer: -1, size: 0, lastUsed: this.frame });
                return;
            }
            const { size, light, ratio } = decodeGlow(new Uint8Array(res.data));
            const layer = this.takeLayer();
            if (layer < 0) return; // Every layer is on screen; the parent's glow keeps standing in
            const write = (texture: GPUTexture, data: GPUAllowSharedBufferSource, bytes: number) =>
                this.device.queue.writeTexture(
                    { texture, origin: [0, 0, layer] },
                    data,
                    { bytesPerRow: size * bytes, rowsPerImage: size },
                    [size, size, 1]
                );
            write(this.lightTexture, light, 4);
            write(this.ratioTexture, ratio, 2);
            this.tiles.set(key, { layer, size, lastUsed: this.frame });
        } catch (err) {
            if (this.disposed) return;
            this.failedUntil.set(key, performance.now() * 0.001 + 2);
            setTimeout(() => {
                if (!this.disposed) this.onChange?.();
            }, 2100);
            console.warn(`[Deepgraph] Light tile ${key} failed to load; retrying`, err);
        } finally {
            this.loading.delete(key);
            if (!this.disposed) this.onChange?.();
        }
    }

    private takeLayer(): number {
        const free = this.freeLayers.pop();
        if (free !== undefined) return free;
        let oldest: string | null = null;
        let oldestUse = this.frame;
        for (const [key, tile] of this.tiles) {
            if (tile.layer >= 0 && tile.lastUsed < oldestUse) {
                oldest = key;
                oldestUse = tile.lastUsed;
            }
        }
        if (oldest === null) return -1;
        const layer = this.tiles.get(oldest)!.layer;
        this.tiles.delete(oldest);
        return layer;
    }

    /** (Re)creates everything that depends on the canvas size or accumulation buffer. */
    private ensureTargets(width: number, height: number, blockPx: number, accum: GPUBuffer): void {
        const key = `${width}x${height}/${blockPx}`;
        if (key === this.targetKey && accum === this.boundAccum) return;
        if (key !== this.targetKey) {
            this.glowTarget?.destroy();
            this.blockBuffer?.destroy();
            this.glowTarget = this.device.createTexture({
                label: 'LightField_GlowTarget',
                size: [width, height],
                format: 'rgba16float',
                usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
            });
            this.glowView = this.glowTarget.createView();
            this.blockBuffer = this.device.createBuffer({
                label: 'LightField_Blocks',
                size: Math.max(
                    16,
                    Math.ceil(width / blockPx) * Math.ceil(height / blockPx) * 4
                ),
                usage: GPUBufferUsage.STORAGE,
            });
            this.targetKey = key;
        }
        this.boundAccum = accum;
        this.levelsBindGroup = this.device.createBindGroup({
            layout: this.levelsLayout,
            entries: [
                { binding: 0, resource: { buffer: this.paramsBuffer } },
                { binding: 2, resource: this.glowView! },
                { binding: 3, resource: { buffer: this.blockBuffer! } },
                { binding: 4, resource: { buffer: this.histogramBuffer } },
                { binding: 5, resource: { buffer: this.levelsBuffer } },
            ],
        });
        this.toneBindGroup = this.device.createBindGroup({
            layout: this.toneLayout,
            entries: [
                { binding: 0, resource: { buffer: this.paramsBuffer } },
                { binding: 2, resource: this.glowView! },
                { binding: 3, resource: { buffer: this.levelsBuffer } },
            ],
        });
        this.pointsBindGroup = this.device.createBindGroup({
            layout: this.pointsPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.paramsBuffer } },
                { binding: 1, resource: { buffer: accum } },
            ],
        });
    }

    /** Call once per frame, before `encodeLevels` and `encodeTone`. */
    public prepare(opts: {
        width: number;
        height: number;
        pxScale: number;
        softening: [number, number, number];
        exposure: number;
        dimOpacity: number;
        accum: GPUBuffer;
        maxPixels: number;
    }): void {
        const blockPx = Math.max(4, Math.round(BLOCK_CSS_PX * opts.pxScale));
        this.ensureTargets(opts.width, opts.height, blockPx, opts.accum);
        const params = new ArrayBuffer(48);
        new Uint32Array(params, 0, 6).set([
            opts.width,
            opts.height,
            blockPx,
            opts.maxPixels,
            Math.ceil(opts.width / blockPx),
            Math.ceil(opts.height / blockPx),
        ]);
        new Float32Array(params, 24, 5).set([opts.exposure, opts.dimOpacity, ...opts.softening]);
        this.device.queue.writeBuffer(this.paramsBuffer, 0, params);
    }

    /** Collects the light of the points just drawn, plus the glow, into one image. */
    public encodeLight(encoder: GPUCommandEncoder, withGlow: boolean): void {
        const glow = encoder.beginRenderPass({
            label: 'LightField_GlowPass',
            colorAttachments: [
                {
                    view: this.glowView!,
                    clearValue: { r: 0, g: 0, b: 0, a: 0 },
                    loadOp: 'clear',
                    storeOp: 'store',
                },
            ],
        });
        glow.setPipeline(this.pointsPipeline);
        glow.setBindGroup(0, this.pointsBindGroup!);
        glow.draw(3);
        if (withGlow && this.quadCount > 0) {
            glow.setPipeline(this.glowPipeline);
            glow.setBindGroup(0, this.glowBindGroup);
            glow.setVertexBuffer(0, this.quadBuffer);
            glow.draw(6, this.quadCount);
        }
        glow.end();
    }

    /** Measures the light on screen to set black, middle and white. */
    public encodeLevels(encoder: GPUCommandEncoder, width: number, height: number): void {
        const blockPx = Number(this.targetKey.split('/')[1]);
        const bx = Math.ceil(Math.ceil(width / blockPx) / 8);
        const by = Math.ceil(Math.ceil(height / blockPx) / 8);
        encoder.clearBuffer(this.histogramBuffer);
        const pass = encoder.beginComputePass({ label: 'LightField_LevelsPass' });
        pass.setBindGroup(0, this.levelsBindGroup!);
        pass.setPipeline(this.blockPipeline);
        pass.dispatchWorkgroups(bx, by);
        pass.setPipeline(this.countPipeline);
        pass.dispatchWorkgroups(bx, by);
        pass.setPipeline(this.levelsPipeline);
        pass.dispatchWorkgroups(1);
        pass.end();
    }

    /**
     * Turns light into colour. `dim` draws the muted context behind a filter; `overlay` adds the
     * selected points on top of it, using the same levels.
     */
    public encodeTone(pass: GPURenderPassEncoder, kind: 'main' | 'dim' | 'overlay'): void {
        pass.setPipeline(this.tonePipelines[kind]);
        pass.setBindGroup(0, this.toneBindGroup!);
        pass.draw(3);
    }

    private createPipelines(canvasFormat: GPUTextureFormat): void {
        const device = this.device;
        const glowModule = device.createShaderModule({
            label: 'LightField_GlowShader',
            code: /* wgsl */ `
@group(0) @binding(0) var lightTex: texture_2d_array<f32>;
@group(0) @binding(1) var ratioTex: texture_2d_array<f32>;
@group(0) @binding(2) var smp: sampler;

struct Quad {
    @location(0) rect: vec4<f32>,  // clip-space corners
    @location(1) uv: vec4<f32>,    // u0, v0, extent, layer
    @location(2) mixing: vec4<f32>, // weight, coarse, fine, used texture extent
};
struct VSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) layer: u32,
    @location(2) @interpolate(flat) mixing: vec4<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vid: u32, q: Quad) -> VSOut {
    let c = vec2<f32>(f32((0x32u >> vid) & 1u), f32((0x2Cu >> vid) & 1u));
    var out: VSOut;
    out.pos = vec4<f32>(mix(q.rect.xy, q.rect.zw, c), 0.0, 1.0);
    out.uv = q.uv.xy + c * q.uv.z;
    out.layer = u32(q.uv.w);
    out.mixing = q.mixing;
    return out;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
    let edge = 0.5 / ${GRID}.0;
    let uv = clamp(in.uv, vec2<f32>(edge), vec2<f32>(in.mixing.w - edge));
    let light = textureSampleLevel(lightTex, smp, uv, in.layer, 0.0).rgb;
    let ratio = textureSampleLevel(ratioTex, smp, uv, in.layer, 0.0).rg;
    return vec4<f32>(light * in.mixing.x * exp2(dot(ratio, in.mixing.yz)), 0.0);
}
`,
        });
        const quadAttr = (shaderLocation: number): GPUVertexAttribute => ({
            shaderLocation,
            offset: shaderLocation * 16,
            format: 'float32x4',
        });
        const add: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one', operation: 'add' };
        this.glowPipeline = device.createRenderPipeline({
            label: 'LightField_GlowPipeline',
            layout: 'auto',
            vertex: {
                module: glowModule,
                entryPoint: 'vs',
                buffers: [
                    {
                        arrayStride: QUAD_FLOATS * 4,
                        stepMode: 'instance',
                        attributes: [quadAttr(0), quadAttr(1), quadAttr(2)],
                    },
                ],
            },
            fragment: {
                module: glowModule,
                entryPoint: 'fs',
                targets: [{ format: 'rgba16float', blend: { color: add, alpha: add } }],
            },
        });
        this.glowBindGroup = device.createBindGroup({
            layout: this.glowPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: this.lightTexture.createView() },
                { binding: 1, resource: this.ratioTexture.createView() },
                { binding: 2, resource: this.sampler },
            ],
        });

        const paramsWGSL = /* wgsl */ `
struct Params {
    width: u32,
    height: u32,
    blockPx: u32,
    maxPixels: u32,
    blocksX: u32,
    blocksY: u32,
    exposure: f32,
    dimOpacity: f32,
    soft0: f32,
    soft1: f32,
    soft2: f32,
    pad: f32,
};
@group(0) @binding(0) var<uniform> p: Params;
`;
        const sharedWGSL = /* wgsl */ `
${paramsWGSL}
struct Levels {
    black: f32,
    gain: f32,
    white: f32,
    pad: f32,
};
@group(0) @binding(2) var glowTex: texture_2d<f32>;
${TONE_WGSL}
fn light_at(x: u32, y: u32) -> vec3<f32> {
    return textureLoad(glowTex, vec2<u32>(x, y), 0).rgb;
}
`;
        const pointsModule = device.createShaderModule({
            label: 'LightField_PointsShader',
            code: /* wgsl */ `
${paramsWGSL}
@group(0) @binding(1) var<storage, read> accum: array<u32>;

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((vid << 1u) & 2u) * 2.0 - 1.0, 1.0 - f32(vid & 2u) * 2.0, 0.0, 1.0);
}

fn points_at(x: i32, y: i32) -> vec3<f32> {
    let cx = u32(clamp(x, 0, i32(p.width) - 1));
    let cy = u32(clamp(y, 0, i32(p.height) - 1));
    let i = cy * p.width + cx;
    if (i >= p.maxPixels) {
        return vec3<f32>(0.0);
    }
    return vec3<f32>(f32(accum[i * 3u]), f32(accum[i * 3u + 1u]), f32(accum[i * 3u + 2u]));
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let c = vec2<i32>(pos.xy);
    if (p.soft1 <= 0.0) {
        return vec4<f32>(min(points_at(c.x, c.y) / ${LIGHT_SCALE}.0, vec3<f32>(60000.0)), 0.0);
    }
    var w = array<f32, 3>(p.soft0, p.soft1, p.soft2);
    let r = select(1, 2, p.soft2 > 0.0);
    var sum = vec3<f32>(0.0);
    for (var j = -r; j <= r; j++) {
        for (var i = -r; i <= r; i++) {
            sum += points_at(c.x + i, c.y + j) * w[abs(i)] * w[abs(j)];
        }
    }
    return vec4<f32>(min(sum / ${LIGHT_SCALE}.0, vec3<f32>(60000.0)), 0.0);
}
`,
        });
        this.pointsPipeline = device.createRenderPipeline({
            label: 'LightField_PointsPipeline',
            layout: 'auto',
            vertex: { module: pointsModule, entryPoint: 'vs' },
            fragment: { module: pointsModule, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] },
        });
        const levelsModule = device.createShaderModule({
            label: 'LightField_LevelsShader',
            code: /* wgsl */ `
${sharedWGSL}
@group(0) @binding(3) var<storage, read_write> blocks: array<f32>;
@group(0) @binding(4) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> levels: Levels;

// ${HIST_BINS} bins of 1/16 octave from 2^-14 to 2^18: first area averages, then single pixels
const BINS = ${HIST_BINS}u;
fn bin_of(v: f32) -> u32 {
    return u32(clamp((log2(v) + 14.0) * 16.0, 0.0, f32(BINS) - 1.0));
}
fn value_at(bin: f32) -> f32 {
    return exp2(bin / 16.0 - 14.0);
}

@compute @workgroup_size(8, 8)
fn average_blocks(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.blocksX || id.y >= p.blocksY) {
        return;
    }
    var sum = 0.0;
    var n = 0.0;
    for (var j = 0u; j < p.blockPx; j++) {
        for (var i = 0u; i < p.blockPx; i++) {
            let x = id.x * p.blockPx + i;
            let y = id.y * p.blockPx + j;
            if (x >= p.width || y >= p.height) {
                continue;
            }
            let l = light_lum(light_at(x, y));
            sum += l;
            n += 1.0;
            if (l > 0.0 && x % 3u == 0u && y % 3u == 0u) {
                atomicAdd(&hist[BINS + bin_of(l)], 1u);
            }
        }
    }
    blocks[id.y * p.blocksX + id.x] = sum / max(n, 1.0);
}

@compute @workgroup_size(8, 8)
fn count_blocks(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.blocksX || id.y >= p.blocksY) {
        return;
    }
    // Overlapping 2x2 averages keep the result steady while panning
    let x1 = min(id.x + 1u, p.blocksX - 1u);
    let y1 = min(id.y + 1u, p.blocksY - 1u);
    let v = 0.25 * (blocks[id.y * p.blocksX + id.x] + blocks[id.y * p.blocksX + x1]
        + blocks[y1 * p.blocksX + id.x] + blocks[y1 * p.blocksX + x1]);
    if (v > 0.0) {
        atomicAdd(&hist[bin_of(v)], 1u);
    }
}

fn percentile(base: u32, first: u32, share: f32) -> f32 {
    var total = 0.0;
    for (var b = first; b < BINS; b++) {
        total += f32(atomicLoad(&hist[base + b]));
    }
    let want = total * share;
    var seen = 0.0;
    for (var b = first; b < BINS; b++) {
        let c = f32(atomicLoad(&hist[base + b]));
        if (c > 0.0 && seen + c >= want) {
            return value_at(f32(b) + (want - seen) / c);
        }
        seen += c;
    }
    return 0.0;
}

@compute @workgroup_size(1)
fn set_levels() {
    var sum = 0.0;
    for (var b = 0u; b < BINS; b++) {
        sum += f32(atomicLoad(&hist[b])) * value_at(f32(b) + 0.5);
    }
    if (sum <= 0.0) {
        levels = Levels(0.0, 0.0, 1.0, 0.0);
        return;
    }
    // Leave out empty space around the map
    let first = bin_of(0.02 * sum / f32(p.blocksX * p.blocksY));
    let dark = percentile(0u, first, 0.04);
    let middle = percentile(0u, first, 0.50);
    let bright = percentile(0u, first, 0.997);
    let peak = percentile(BINS, 0u, 0.997);
    let black = 0.8 * dark;
    let mid = max(middle - black, 1e-9);
    let white = max(max(bright - black, 4.0 * mid), 0.6 * peak);
    levels = Levels(black, min(0.4 / mid, 60.0 / white), white, 0.0);
}
`,
        });
        const C = GPUShaderStage.COMPUTE;
        const F = GPUShaderStage.FRAGMENT;
        this.levelsLayout = device.createBindGroupLayout({
            label: 'LightField_LevelsBGL',
            entries: [
                { binding: 0, visibility: C, buffer: { type: 'uniform' } },
                { binding: 2, visibility: C, texture: { sampleType: 'unfilterable-float' } },
                { binding: 3, visibility: C, buffer: { type: 'storage' } },
                { binding: 4, visibility: C, buffer: { type: 'storage' } },
                { binding: 5, visibility: C, buffer: { type: 'storage' } },
            ],
        });
        const levelsPipelineLayout = device.createPipelineLayout({
            bindGroupLayouts: [this.levelsLayout],
        });
        const compute = (entryPoint: string) =>
            device.createComputePipeline({
                label: `LightField_${entryPoint}`,
                layout: levelsPipelineLayout,
                compute: { module: levelsModule, entryPoint },
            });
        this.blockPipeline = compute('average_blocks');
        this.countPipeline = compute('count_blocks');
        this.levelsPipeline = compute('set_levels');

        const toneModule = device.createShaderModule({
            label: 'LightField_ToneShader',
            code: /* wgsl */ `
${sharedWGSL}
@group(0) @binding(3) var<storage, read> levels: Levels;

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

fn to_srgb(c: vec3<f32>) -> vec3<f32> {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, 12.92 * v, v <= vec3<f32>(0.0031308));
}

fn develop(light: vec3<f32>, black: f32) -> vec3<f32> {
    let l = light_lum(light);
    let above = (l - black) * levels.gain * p.exposure;
    if (above <= 0.0) {
        return vec3<f32>(0.0);
    }
    let t = asinh(above) / asinh(levels.white * levels.gain);
    var hue = pow(light / l, vec3<f32>(2.7));
    hue = hue / max(light_lum(hue), 1e-9);
    let c = 0.68 * pow(t, 2.1) * hue;
    let m = max(c.r, max(c.g, c.b));
    return select(c, c / max(m, 1e-9) * (1.0 - 0.2 * exp(-(m - 0.8) / 0.2)), m > 0.8);
}

// Fixed per-pixel noise below one 8-bit step, so smooth glow shows no bands
fn grain(pos: vec4<f32>) -> f32 {
    return (fract(52.9829189 * fract(dot(floor(pos.xy), vec2<f32>(0.06711056, 0.00583715)))) - 0.5) / 255.0;
}

// The page background, 17/255 in sRGB
const BG = 0.0056054;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let c = develop(light_at(u32(pos.x), u32(pos.y)), levels.black);
    let lit = select(0.0, grain(pos), any(c > vec3<f32>(0.0)));
    return vec4<f32>(to_srgb(c + BG) + lit, 1.0);
}

@fragment
fn fs_dim(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let bg = vec3<f32>(17.0 / 255.0);
    let c = to_srgb(develop(light_at(u32(pos.x), u32(pos.y)), levels.black) + BG) - bg;
    let muted = mix(vec3<f32>(light_lum(c)), c, 0.35);
    return vec4<f32>(bg + muted * p.dimOpacity, 1.0);
}

@fragment
fn fs_overlay(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let points = light_at(u32(pos.x), u32(pos.y));
    if (light_lum(points) <= 0.0) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(to_srgb(develop(points, 0.0)), 0.0);
}
`,
        });
        this.toneLayout = device.createBindGroupLayout({
            label: 'LightField_ToneBGL',
            entries: [
                { binding: 0, visibility: F, buffer: { type: 'uniform' } },
                { binding: 2, visibility: F, texture: { sampleType: 'unfilterable-float' } },
                { binding: 3, visibility: F, buffer: { type: 'read-only-storage' } },
            ],
        });
        const toneLayout = device.createPipelineLayout({ bindGroupLayouts: [this.toneLayout] });
        const tone = (entryPoint: string, blend?: GPUBlendState) =>
            device.createRenderPipeline({
                label: `LightField_${entryPoint}`,
                layout: toneLayout,
                vertex: { module: toneModule, entryPoint: 'vs' },
                fragment: {
                    module: toneModule,
                    entryPoint,
                    targets: [{ format: canvasFormat, blend }],
                },
            });
        this.tonePipelines = {
            main: tone('fs_main'),
            dim: tone('fs_dim'),
            overlay: tone('fs_overlay', { color: add, alpha: add }),
        };
    }

    public getLiveGpuBytes(): number {
        if (this.disposed) return 0;
        return (
            GRID * GRID * MAX_LAYERS * 6 +
            this.quadBuffer.size +
            this.paramsBuffer.size +
            this.histogramBuffer.size +
            this.levelsBuffer.size +
            (this.blockBuffer?.size ?? 0) +
            (this.glowTarget ? this.glowTarget.width * this.glowTarget.height * 8 : 0)
        );
    }

    public dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.onChange = null;
        this.abort.abort();
        for (const r of [
            this.lightTexture,
            this.ratioTexture,
            this.glowTarget,
            this.quadBuffer,
            this.paramsBuffer,
            this.histogramBuffer,
            this.levelsBuffer,
            this.blockBuffer,
        ]) {
            r?.destroy();
        }
        this.tiles.clear();
        this.shownSince.clear();
    }
}
