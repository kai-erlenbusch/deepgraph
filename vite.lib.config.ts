import { defineConfig } from 'vite';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

/**
 * Vite ES-Module Library Build (`v0.1.1 — Bundler Entry dist/index.js`).
 *
 * - Externalizes runtime dependencies (`pmtiles`, `p-queue`, `fflate`, `@uwdata/flechette`,
 *   `@bokuweb/zstd-wasm`) so downstream Vite / Rollup / Webpack / esbuild consumers deduplicate
 *   shared packages cleanly with `0 B` main-thread Arrow parser weight.
 * - Keeps the Web Worker chunk (`dist/assets/pmtiles.worker-*.js`) 100% self-contained
 *   (`worker.rollupOptions.external = []`) with `@uwdata/flechette` (`~20 KiB`) + inlined base64
 *   `zstd.wasm` and relative `new URL("assets/pmtiles.worker-*.js", import.meta.url)` resolution
 *   so consumers need zero worker/WASM bundler plugins.
 * - For zero-build `<script type="module">`, `anywidget`, or `blob:` embeds, see
 *   `vite.standalone.config.ts` (`dist/standalone.js`).
 */
function compactWgslTemplates() {
    return {
        name: 'deepgraph-compact-wgsl',
        enforce: 'pre' as const,
        transform(code: string, id: string) {
            if (!id.endsWith('.ts') || !code.includes('/* wgsl */')) return null;
            const out = code.replace(/\/\*\s*wgsl\s*\*\/\s*`((?:\\`|[^`])*)`/g, (_m, body: string) => {
                const parts = body.split(/(\$\{[^}]*\})/g);
                for (let i = 0; i < parts.length; i += 2) {
                    parts[i] = parts[i]
                        .replace(/^[ \t]*\/\/[^\r\n]*/gm, '')
                        .replace(/^[ \t]+/gm, '')
                        .replace(/\n{2,}/g, '\n');
                }
                return '`' + parts.join('') + '`';
            });
            return out !== code ? { code: out, map: null } : null;
        },
    };
}

export default defineConfig({
    base: './',
    plugins: [compactWgslTemplates()],
    worker: {
        format: 'es',
        rollupOptions: {
            external: [],
        },
    },
    build: {
        outDir: 'dist',
        emptyOutDir: true,
        copyPublicDir: false,
        sourcemap: false,
        target: 'es2022',
        lib: {
            entry: path.resolve(__dirname, 'src/index.ts'),
            formats: ['es'],
            fileName: () => 'index.js',
        },
        rollupOptions: {
            output: {
                minify: true,
            },
            external: [
                'pmtiles',
                'p-queue',
                'fflate',
                '@uwdata/flechette',
                '@bokuweb/zstd-wasm',
                /^pmtiles\//,
                /^p-queue\//,
                /^fflate\//,
                /^@uwdata\/flechette\//,
                /^@bokuweb\/zstd-wasm\//,
            ],
        },
    },
});
