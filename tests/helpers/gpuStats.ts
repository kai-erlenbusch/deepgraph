/**
 * Demo & Test-Harness Real-GPU `GPUDevice`, `GPUBuffer`, and `GPUTexture` Lifecycle Instrumentation (`__gpuStats`).
 *
 * Lives under `tests/helpers/` (never imported by `src/lib/` or `src/core/`) so the
 * embeddable `Deepgraph` library never monkey-patches browser WebGPU prototypes or mutates
 * `globalThis.__gpuStats` on host pages.
 */

export interface GpuLifecycleStats {
    liveDevices: number;
    totalDevicesCreated: number;
    totalDevicesDestroyed: number;
    liveBuffers: number;
    liveTextures: number;
    liveBytes: number;
    tileLiveBuffers: number;
    tileLiveBytes: number;
    totalCreatedBuffers: number;
    totalDestroyedBuffers: number;
    totalCreatedTextures: number;
    totalDestroyedTextures: number;
    totalCreatedBytes: number;
    totalDestroyedBytes: number;
}

interface TrackedBufferMeta {
    bytes: number;
    isTileSlot: boolean;
}

const stats: GpuLifecycleStats = {
    liveDevices: 0,
    totalDevicesCreated: 0,
    totalDevicesDestroyed: 0,
    liveBuffers: 0,
    liveTextures: 0,
    liveBytes: 0,
    tileLiveBuffers: 0,
    tileLiveBytes: 0,
    totalCreatedBuffers: 0,
    totalDestroyedBuffers: 0,
    totalCreatedTextures: 0,
    totalDestroyedTextures: 0,
    totalCreatedBytes: 0,
    totalDestroyedBytes: 0,
};

let instrumented = false;
const destroyedDevices = new WeakSet<object>();
const destroyedBuffers = new WeakSet<object>();
const destroyedTextures = new WeakSet<object>();
const bufferMeta = new WeakMap<object, TrackedBufferMeta>();
const textureBytesMeta = new WeakMap<object, number>();

function bytesPerTexel(format: GPUTextureFormat | string | undefined): number {
    const f = String(format ?? '').toLowerCase();
    if (!f) return 4;
    if (
        f === 'r8unorm' ||
        f === 'r8snorm' ||
        f === 'r8uint' ||
        f === 'r8sint' ||
        f === 'stencil8'
    ) {
        return 1;
    }
    if (
        f === 'rg8unorm' ||
        f === 'rg8snorm' ||
        f === 'rg8uint' ||
        f === 'rg8sint' ||
        f === 'r16uint' ||
        f === 'r16sint' ||
        f === 'r16float' ||
        f === 'depth16unorm'
    ) {
        return 2;
    }
    if (
        f === 'rgba16uint' ||
        f === 'rgba16sint' ||
        f === 'rgba16float' ||
        f === 'rg32uint' ||
        f === 'rg32sint' ||
        f === 'rg32float' ||
        f === 'depth32float-stencil8'
    ) {
        return 8;
    }
    if (f === 'rgba32uint' || f === 'rgba32sint' || f === 'rgba32float') {
        return 16;
    }
    return 4;
}

function parseExtent3D(
    tex: GPUTexture,
    rawSize: GPUExtent3DStrict | undefined
): { width: number; height: number; depthOrArrayLayers: number } {
    if (
        typeof tex.width === 'number' &&
        Number.isFinite(tex.width) &&
        typeof tex.height === 'number' &&
        Number.isFinite(tex.height)
    ) {
        return {
            width: Math.max(0, tex.width),
            height: Math.max(1, tex.height),
            depthOrArrayLayers: Math.max(1, Number(tex.depthOrArrayLayers ?? 1)),
        };
    }
    if (rawSize && typeof rawSize === 'object') {
        if (Symbol.iterator in rawSize) {
            const arr = Array.from(rawSize as Iterable<number>);
            return {
                width: Math.max(0, Number(arr[0] ?? 0)),
                height: Math.max(1, Number(arr[1] ?? 1)),
                depthOrArrayLayers: Math.max(1, Number(arr[2] ?? 1)),
            };
        }
        const dict = rawSize as GPUExtent3DDict;
        return {
            width: Math.max(0, Number(dict.width ?? 0)),
            height: Math.max(1, Number(dict.height ?? 1)),
            depthOrArrayLayers: Math.max(1, Number(dict.depthOrArrayLayers ?? 1)),
        };
    }
    return { width: 0, height: 1, depthOrArrayLayers: 1 };
}

function estimateTextureBytes(tex: GPUTexture, descriptor?: GPUTextureDescriptor): number {
    const { width, height, depthOrArrayLayers } = parseExtent3D(tex, descriptor?.size);
    if (width <= 0) return 0;
    const bpt = bytesPerTexel(tex.format ?? descriptor?.format);
    const mipLevels = Math.max(
        1,
        Number(tex.mipLevelCount ?? descriptor?.mipLevelCount ?? 1)
    );
    const sampleCount = Math.max(1, Number(tex.sampleCount ?? descriptor?.sampleCount ?? 1));
    const dimension = tex.dimension ?? descriptor?.dimension ?? '2d';

    let totalTexels = 0;
    let w = width;
    let h = height;
    let d = depthOrArrayLayers;
    for (let level = 0; level < mipLevels; level++) {
        totalTexels += w * h * d;
        w = Math.max(1, w >>> 1);
        h = dimension === '1d' ? 1 : Math.max(1, h >>> 1);
        d = dimension === '3d' ? Math.max(1, d >>> 1) : depthOrArrayLayers;
    }
    return totalTexels * bpt * sampleCount;
}

export function installGpuStatsInstrumentation(): GpuLifecycleStats {
    if (typeof globalThis !== 'undefined') {
        (globalThis as any).__gpuStats = stats;
    }
    if (instrumented) {
        return stats;
    }
    if (
        typeof GPUAdapter === 'undefined' ||
        typeof GPUDevice === 'undefined' ||
        typeof GPUBuffer === 'undefined'
    ) {
        return stats;
    }

    instrumented = true;

    const origRequestDevice = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (...args: any[]): Promise<GPUDevice> {
        const device = await origRequestDevice.apply(this, args as any);
        if (device) {
            stats.liveDevices++;
            stats.totalDevicesCreated++;
        }
        return device;
    };

    const origDeviceDestroy = GPUDevice.prototype.destroy;
    GPUDevice.prototype.destroy = function (...args: any[]): undefined {
        if (this && !destroyedDevices.has(this)) {
            destroyedDevices.add(this);
            stats.liveDevices = Math.max(0, stats.liveDevices - 1);
            stats.totalDevicesDestroyed++;
        }
        origDeviceDestroy.apply(this, args as any);
        return undefined;
    };

    const origCreateBuffer = GPUDevice.prototype.createBuffer;
    GPUDevice.prototype.createBuffer = function (descriptor: GPUBufferDescriptor): GPUBuffer {
        const buf = origCreateBuffer.call(this, descriptor);
        if (buf) {
            const bytes = Number(buf.size ?? descriptor?.size ?? 0);
            const label = String(descriptor?.label ?? '');
            const isTileSlot = label.startsWith('TileSlot_');
            bufferMeta.set(buf, { bytes, isTileSlot });
            stats.liveBuffers++;
            stats.liveBytes += bytes;
            stats.totalCreatedBuffers++;
            stats.totalCreatedBytes += bytes;
            if (isTileSlot) {
                stats.tileLiveBuffers++;
                stats.tileLiveBytes += bytes;
            }
        }
        return buf;
    };

    const origBufferDestroy = GPUBuffer.prototype.destroy;
    GPUBuffer.prototype.destroy = function (...args: any[]): undefined {
        if (this && !destroyedBuffers.has(this)) {
            destroyedBuffers.add(this);
            const meta = bufferMeta.get(this);
            if (meta) {
                stats.liveBuffers = Math.max(0, stats.liveBuffers - 1);
                stats.liveBytes = Math.max(0, stats.liveBytes - meta.bytes);
                stats.totalDestroyedBuffers++;
                stats.totalDestroyedBytes += meta.bytes;
                if (meta.isTileSlot) {
                    stats.tileLiveBuffers = Math.max(0, stats.tileLiveBuffers - 1);
                    stats.tileLiveBytes = Math.max(0, stats.tileLiveBytes - meta.bytes);
                }
            }
        }
        origBufferDestroy.apply(this, args as any);
        return undefined;
    };

    if (typeof GPUTexture !== 'undefined') {
        const origCreateTexture = GPUDevice.prototype.createTexture;
        GPUDevice.prototype.createTexture = function (
            descriptor: GPUTextureDescriptor
        ): GPUTexture {
            const tex = origCreateTexture.call(this, descriptor);
            if (tex) {
                const bytes = estimateTextureBytes(tex, descriptor);
                textureBytesMeta.set(tex, bytes);
                stats.liveTextures++;
                stats.liveBytes += bytes;
                stats.totalCreatedTextures++;
                stats.totalCreatedBytes += bytes;
            }
            return tex;
        };

        const origTextureDestroy = GPUTexture.prototype.destroy;
        GPUTexture.prototype.destroy = function (...args: any[]): undefined {
            if (this && !destroyedTextures.has(this)) {
                destroyedTextures.add(this);
                const bytes = textureBytesMeta.get(this);
                if (bytes !== undefined) {
                    stats.liveTextures = Math.max(0, stats.liveTextures - 1);
                    stats.liveBytes = Math.max(0, stats.liveBytes - bytes);
                    stats.totalDestroyedTextures++;
                    stats.totalDestroyedBytes += bytes;
                }
            }
            origTextureDestroy.apply(this, args as any);
            return undefined;
        };
    }

    return stats;
}

export function getGpuStats(): GpuLifecycleStats {
    return { ...stats };
}
