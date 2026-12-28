import type { Plugin } from 'vite';

/**
 * Strips WGSL `//` line comments, leading horizontal indentation, and blank lines inside
 * `/* wgsl *\/ \`...\`` template literals at build time while preserving `${...}` interpolations,
 * keeping human-readable WGSL explanations in `src/` at `0 B` bundle cost.
 */
export function compactWgslTemplates(): Plugin {
    return {
        name: 'deepgraph-compact-wgsl',
        enforce: 'pre',
        transform(code: string, id: string) {
            if (!id.endsWith('.ts') || !code.includes('/* wgsl */')) return null;
            const out = code.replace(
                /\/\*\s*wgsl\s*\*\/\s*`((?:\\`|[^`])*)`/g,
                (_m, body: string) => {
                    const parts = body.split(/(\$\{[^}]*\})/g);
                    for (let i = 0; i < parts.length; i += 2) {
                        parts[i] = parts[i]
                            .replace(/^[ \t]*\/\/[^\r\n]*/gm, '')
                            .replace(/^[ \t]+/gm, '')
                            .replace(/\n{2,}/g, '\n');
                    }
                    return '`' + parts.join('') + '`';
                }
            );
            return out !== code ? { code: out, map: null } : null;
        },
    };
}
