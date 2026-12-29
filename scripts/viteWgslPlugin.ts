import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Plugin } from 'vite';

/**
 * Build-time WGSL template & WebGPU descriptor-label compactor.
 *
 * Strips WGSL comments/whitespace, normalizes `vecN<f32|u32|i32>` to standard WGSL 1.0 predeclared
 * aliases (`vecNf`/`vecNu`/`vecNi`), shortens internal WGSL struct field and local/parameter/helper
 * identifiers to sequential tokens, and strips internal debug-only WebGPU `label:` strings while
 * keeping `src/` 100% human-readable.
 */
const WGSL_PROTECTED_NAMES = new Set([
    // Shader entry points
    'main',
    'main_unselected',
    'main_selected',
    'vs_main',
    'fs_main',
    'fs_dim_bg',
    'fs_fg_overlay',
    'area_main',
    'area_unselected',
    'area_selected',
    'ae_box4',
    'ae_blur7',
    'ae_hist',
    'ae_solve',
    'pick_main',
    // Cross-module WGSL helpers compacted via `globalIdentMap` below; keep dynamically generated tokens protected
    'scaleId',
    'ramp5',
    'pcg_hash',
    // WGSL builtins, types, address spaces & stdlib
    'position',
    'front_facing',
    'frag_depth',
    'sample_index',
    'sample_mask',
    'vertex_index',
    'instance_index',
    'global_invocation_id',
    'local_invocation_id',
    'local_invocation_index',
    'workgroup_id',
    'num_workgroups',
    'bool',
    'i32',
    'u32',
    'f32',
    'f16',
    'vec2',
    'vec3',
    'vec4',
    'vec2f',
    'vec3f',
    'vec4f',
    'vec2u',
    'vec3u',
    'vec4u',
    'vec2i',
    'vec3i',
    'vec4i',
    'mat2x2',
    'mat3x3',
    'mat4x4',
    'array',
    'atomic',
    'struct',
    'fn',
    'let',
    'var',
    'const',
    'if',
    'else',
    'for',
    'while',
    'loop',
    'break',
    'continue',
    'return',
    'discard',
    'switch',
    'case',
    'default',
    'true',
    'false',
    'uniform',
    'storage',
    'workgroup',
    'private',
    'function',
    'read',
    'write',
    'read_write',
    'select',
    'clamp',
    'min',
    'max',
    'mix',
    'step',
    'smoothstep',
    'abs',
    'sign',
    'floor',
    'ceil',
    'round',
    'trunc',
    'fract',
    'sqrt',
    'inverseSqrt',
    'exp',
    'exp2',
    'log',
    'log2',
    'pow',
    'sin',
    'cos',
    'tan',
    'asin',
    'acos',
    'atan',
    'atan2',
    'dot',
    'cross',
    'length',
    'distance',
    'normalize',
    'bitcast',
    'pack4x8unorm',
    'unpack4x8unorm',
    'atomicLoad',
    'atomicStore',
    'atomicAdd',
    'atomicSub',
    'atomicMax',
    'atomicMin',
    'atomicOr',
    'atomicAnd',
    'atomicXor',
    'atomicExchange',
    'workgroupBarrier',
    'storageBarrier',
    'dpdx',
    'dpdy',
    'fwidth',
]);

export function compactWgslTemplates(): Plugin {
    const globalIdentMap = new Map<string, string>([
        ['SlotUniforms', 'g0'],
        ['GlobalFilterUniforms', 'g1'],
        ['SlotVisibilityMask', 'g2'],
        ['filterU', 'g3'],
        ['rowMaskU', 'g4'],
        ['egoRowMaskU', 'g5'],
        ['slotMask', 'g6'],
        ['egoSlotMask', 'g7'],
        ['project_non_spatial_rtc', 'g8'],
        ['eval_lasso_contains', 'g9'],
        ['eval_point_selected', 'ga'],
        ['eval_user_filter_selected', 'gb'],
        ['eval_ego_slot_mask_selected', 'gc'],
        ['project_axis_val', 'gd'],
    ]);
    const globalFieldMap = new Map<string, string>([
        ['header', 'f0'],
        ['rectRelBounds', 'f1'],
        ['lassoRelAabb', 'f2'],
        ['styleParams', 'f3'],
        ['rangeBounds', 'f4'],
        ['rangeMeta', 'f5'],
        ['catBitmasks', 'f6'],
        ['lassoVerts', 'f7'],
        ['words', 'f8'],
    ]);
    let nextFieldIdx = 9;
    const allWgslTokens = new Set<string>([
        ...WGSL_PROTECTED_NAMES,
        ...globalIdentMap.values(),
    ]);
    const coreDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../src/core');
    const coreWgslChunks: string[] = [];
    for (const fn of fs.readdirSync(coreDir).sort()) {
        if (!fn.endsWith('.ts')) continue;
        const txt = fs.readFileSync(path.join(coreDir, fn), 'utf8');
        for (const bm of txt.matchAll(/\/\*\s*wgsl\s*\*\/\s*`((?:\\`|[^`])*)`/g)) {
            const clean = bm[1].replace(/\/\*[\s\S]*?\*\//g, ' ').replace(/\/\/[^\n]*/g, ' ');
            coreWgslChunks.push(clean);
            for (const tm of clean.matchAll(/[A-Za-z_][A-Za-z0-9_]*/g)) {
                allWgslTokens.add(tm[0]);
            }
        }
    }
    for (const clean of coreWgslChunks) {
        for (const sm of clean.matchAll(/\bstruct\s+[A-Za-z_][A-Za-z0-9_]*\s*\{([^}]*)\}/g)) {
            for (const fm of sm[1].matchAll(/(?:@[A-Za-z_]+\([^)]*\)\s*)*\b([A-Za-z_][A-Za-z0-9_]*)\s*:/g)) {
                const fName = fm[1];
                if (fName.length >= 3 && !WGSL_PROTECTED_NAMES.has(fName) && !globalFieldMap.has(fName)) {
                    let candF = '';
                    do {
                        candF = 'f' + (nextFieldIdx++).toString(36);
                    } while (allWgslTokens.has(candF) || WGSL_PROTECTED_NAMES.has(candF));
                    globalFieldMap.set(fName, candF);
                }
            }
        }
    }

    return {
        name: 'deepgraph-compact-wgsl',
        enforce: 'pre',
        transform(code: string, id: string) {
            const cleanId = id.split('?')[0];
            if (!cleanId.endsWith('.ts')) return null;

            let out = code.replace(
                /\blabel\s*:\s*(?:'(?:ComputeRasterizer|PickingLayer|HighlightOverlay|EdgeOverlay|SelectionOverlay|FilterGpuResources|LabelOverlay|TileGpuStore|TileSlot|EdgeLayer|Highlight|Selection|Filter|Pick|Splat)[^']*'|`(?:ComputeRasterizer|PickingLayer|HighlightOverlay|EdgeOverlay|SelectionOverlay|FilterGpuResources|LabelOverlay|TileGpuStore|TileSlot|EdgeLayer|Highlight|Selection|Filter|Pick|Splat|\$\{this\.label\}_)[^`]*`)\s*,?/g,
                ''
            );

            if (!out.includes('/* wgsl */')) {
                return out !== code ? { code: out, map: null } : null;
            }

            const protectedSet = new Set<string>(WGSL_PROTECTED_NAMES);
            for (const em of out.matchAll(/entryPoint\s*:\s*['"]([A-Za-z0-9_]+)['"]/g)) {
                protectedSet.add(em[1]);
            }

            const wgslBlocks: string[] = [];
            for (const bm of out.matchAll(/\/\*\s*wgsl\s*\*\/\s*`((?:\\`|[^`])*)`/g)) {
                wgslBlocks.push(bm[1]);
            }
            const joinedWgsl = wgslBlocks
                .join('\n')
                .replace(/\/\*[\s\S]*?\*\//g, ' ')
                .replace(/\/\/[^\n]*/g, ' ');

            const existingTokens = new Set<string>(
                joinedWgsl.match(/[A-Za-z_][A-Za-z0-9_]*/g) ?? []
            );
            const fileFieldNames = new Set<string>(globalFieldMap.keys());
            for (const f of globalFieldMap.keys()) protectedSet.add(f);

            const structNames: string[] = [];
            for (const sm of joinedWgsl.matchAll(/\bstruct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}/g)) {
                structNames.push(sm[1]);
                for (const fm of sm[2].matchAll(/(?:@[A-Za-z_]+\([^)]*\)\s*)*\b([A-Za-z_][A-Za-z0-9_]*)\s*:/g)) {
                    const fName = fm[1];
                    protectedSet.add(fName);
                    if (fName.length >= 3 && !WGSL_PROTECTED_NAMES.has(fName)) {
                        fileFieldNames.add(fName);
                        if (!globalFieldMap.has(fName)) {
                            let candF = '';
                            do {
                                candF = 'f' + (nextFieldIdx++).toString(36);
                            } while (existingTokens.has(candF) || WGSL_PROTECTED_NAMES.has(candF));
                            globalFieldMap.set(fName, candF);
                        }
                    }
                }
            }
            const bindingNames: string[] = [];
            for (const bm of joinedWgsl.matchAll(/@binding\([^)]*\)\s*var(?:<[^>]*>)?\s+([A-Za-z_][A-Za-z0-9_]*)/g)) {
                bindingNames.push(bm[1]);
            }

            const isSharedFilterFile = cleanId.replace(/\\/g, '/').endsWith('/FilterGpuResources.ts');
            const varPrefix = isSharedFilterFile ? 'q' : 'v';
            let nextVarIdx = 0;
            const localUsed = new Set<string>(allWgslTokens);
            const renameMap = new Map<string, string>();
            for (const [k, v] of globalIdentMap.entries()) {
                if (existingTokens.has(k)) renameMap.set(k, v);
            }
            const addIdent = (ident: string | undefined) => {
                if (
                    !ident ||
                    ident.length < 3 ||
                    protectedSet.has(ident) ||
                    renameMap.has(ident)
                ) {
                    return;
                }
                let candV = '';
                do {
                    candV = varPrefix + (nextVarIdx++).toString(36);
                } while (localUsed.has(candV));
                localUsed.add(candV);
                renameMap.set(ident, candV);
            };
            for (const sn of structNames) addIdent(sn);
            for (const bn of bindingNames) addIdent(bn);

            for (const dm of joinedWgsl.matchAll(
                /\b(?:let|const|var(?:<[^>]*>)?)\s+([A-Za-z_][A-Za-z0-9_]{3,})\b/g
            )) {
                addIdent(dm[1]);
            }
            for (const fnm of joinedWgsl.matchAll(
                /\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)/g
            )) {
                addIdent(fnm[1]);
                for (const pm of fnm[2].matchAll(
                    /(?:@[A-Za-z_]+(?:\([^)]*\))?\s*)*\b([A-Za-z_][A-Za-z0-9_]{3,})\s*:/g
                )) {
                    addIdent(pm[1]);
                }
            }

            const identRe =
                renameMap.size > 0
                    ? new RegExp(
                          `(?<![.@A-Za-z0-9_])(${Array.from(renameMap.keys())
                              .sort((a, b) => b.length - a.length)
                              .join('|')})(?![A-Za-z0-9_])`,
                          'g'
                      )
                    : null;

            const sortedFields = Array.from(fileFieldNames).sort((a, b) => b.length - a.length);
            const dotFieldRe =
                sortedFields.length > 0
                    ? new RegExp(`\\.(${sortedFields.join('|')})(?![A-Za-z0-9_])`, 'g')
                    : null;

            out = out.replace(
                /\/\*\s*wgsl\s*\*\/\s*`((?:\\`|[^`])*)`/g,
                (_m, body: string) => {
                    const parts = body.split(/(\$\{[^}]*\})/g);
                    for (let i = 0; i < parts.length; i += 2) {
                        let chunk = parts[i]
                            .replace(/\r\n/g, '\n')
                            .replace(/\/\*[\s\S]*?\*\//g, ' ')
                            .replace(/\/\/[^\n]*/g, ' ')
                            .replace(/[ \t\n]+/g, ' ')
                            .replace(/\bvec([234])<f32>/g, 'vec$1f')
                            .replace(/\bvec([234])<u32>/g, 'vec$1u')
                            .replace(/\bvec([234])<i32>/g, 'vec$1i')
                            .replace(/\bmat([234])x([234])<f32>/g, 'mat$1x$2f')
                            .replace(/(?<![.\w])(\d+)\.0(?![0-9eEfFhH_A-Za-z])/g, '$1.')
                            .replace(/(?<![.\w])0\.(\d)/g, '.$1');
                        chunk = chunk.replace(
                            /\b(struct\s+[A-Za-z_][A-Za-z0-9_]*\s*\{)([^}]*)(\})/g,
                            (_sm, head: string, members: string, tail: string) => {
                                const compactMembers = members.replace(
                                    /\b([A-Za-z_][A-Za-z0-9_]*)\s*:/g,
                                    (full, fName: string) => {
                                        const mapped = globalFieldMap.get(fName);
                                        return mapped ? `${mapped}:` : full;
                                    }
                                );
                                return head + compactMembers + tail;
                            }
                        );
                        if (dotFieldRe) {
                            chunk = chunk.replace(
                                dotFieldRe,
                                (_full, fName: string) => '.' + (globalFieldMap.get(fName) ?? fName)
                            );
                        }
                        if (identRe) {
                            chunk = chunk.replace(identRe, (tok) => renameMap.get(tok) ?? tok);
                        }
                        parts[i] = chunk
                            .replace(/\)\s+@/g, ')@')
                            .replace(/\bvar<storage,\s*read>/g, 'var<storage>')
                            .replace(/ ?(->|<<|>>|<=|>=|==|!=|&&|\|\|) ?/g, '$1')
                            .replace(/ ?([{}()[\];,:*\/%^]) ?/g, '$1')
                            .replace(/ ?([-=+&|<>]) (?![-=+&|<>])/g, '$1');
                    }
                    return '`' + parts.join('').trim() + '`';
                }
            );
            return out !== code ? { code: out, map: null } : null;
        },
    };
}
