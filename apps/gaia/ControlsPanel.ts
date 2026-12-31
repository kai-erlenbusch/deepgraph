import GUI from 'lil-gui';
import type {
    ColorScaleName,
    CustomColorStops,
    DatasetMetadataSummary,
    DeepgraphPlot,
    InteractionMode,
    OpticalToneMapping,
    PointHitEvent,
    TelemetrySnapshot,
    ViewOptionsPatch,
    ViewStateSnapshot,
} from '../../src/index.ts';
import {
    NEUTRAL_DARK_BG_COLOR_HEX,
    NEUTRAL_LIGHT_BG_COLOR_HEX,
} from '../../src/core/areaDensityPlan.ts';
import { evaluateColorRampHex24 } from '../../src/core/TileGpuStore.ts';
import {
    buildScienceLensPatch,
    GAIA_OPTICAL_TONE,
    GAIA_SCIENCE_LENS_NAMES,
    GAIA_TRUE_LIGHT_OPTICAL_TONE,
    GAIA_UNBUILT_ARCHIVE_VIEWS,
    GAIA_ZOOM_REVEAL,
} from './gaiaPreset.ts';

const SPATIAL_X_OPTION = '(Spatial X)';
const SPATIAL_Y_OPTION = '(Spatial Y)';

function ensureLegendElement(): HTMLElement {
    let el = document.getElementById('categorical-legend');
    if (!el) {
        el = document.createElement('div');
        el.id = 'categorical-legend';
        el.style.position = 'absolute';
        el.style.bottom = '20px';
        el.style.right = '20px';
        el.style.backgroundColor = 'rgba(0, 0, 0, 0.7)';
        el.style.color = 'white';
        el.style.padding = '10px';
        el.style.borderRadius = '5px';
        el.style.fontFamily = 'monospace';
        el.style.fontSize = '12px';
        el.style.display = 'none';
        el.style.pointerEvents = 'none';
        document.body.appendChild(el);
    }
    return el;
}

export function renderCategoricalLegend(
    container: HTMLElement | null,
    fieldName: string,
    dict: string[] | undefined,
    getColorHex: (index: number) => number
): void {
    if (!container) return;
    if (!fieldName || !dict || dict.length === 0) {
        container.style.display = 'none';
        return;
    }
    container.replaceChildren();

    const header = document.createElement('div');
    header.style.fontWeight = 'bold';
    header.style.marginBottom = '5px';
    header.textContent = fieldName;
    container.appendChild(header);

    const maxItems = 30;
    const count = Math.min(dict.length, maxItems);
    for (let i = 0; i < count; i++) {
        const colorHex = getColorHex(i);
        const hexStr = '#' + colorHex.toString(16).padStart(6, '0');

        const row = document.createElement('div');
        row.style.display = 'flex';
        row.style.alignItems = 'center';
        row.style.marginBottom = '3px';

        const swatch = document.createElement('span');
        swatch.style.display = 'inline-block';
        swatch.style.width = '12px';
        swatch.style.height = '12px';
        swatch.style.backgroundColor = hexStr;
        swatch.style.marginRight = '8px';
        swatch.style.borderRadius = '2px';

        const label = document.createElement('span');
        label.textContent = String(dict[i]);

        row.appendChild(swatch);
        row.appendChild(label);
        container.appendChild(row);
    }

    if (dict.length > maxItems) {
        const more = document.createElement('div');
        more.style.color = '#aaa';
        more.style.marginTop = '4px';
        more.textContent = `+${dict.length - maxItems} more...`;
        container.appendChild(more);
    }

    container.style.display = 'block';
}

export function renderNumericLegend(
    container: HTMLElement | null,
    vs: ViewStateSnapshot
): void {
    if (!container) return;
    if (!vs.colorField) {
        container.style.display = 'none';
        return;
    }
    container.replaceChildren();

    const header = document.createElement('div');
    header.style.fontWeight = 'bold';
    header.style.marginBottom = '6px';
    header.textContent = vs.colorField;
    container.appendChild(header);

    const customStops = Array.isArray(vs.colorScale) ? vs.colorScale : [];
    const isSingleNumeric =
        customStops.length < 2 &&
        Math.abs(vs.colorMax - vs.colorMin) <=
            1e-12 * Math.max(1e-30, Math.abs(vs.colorMin), Math.abs(vs.colorMax));
    const stopsCss: string[] = [];
    if (isSingleNumeric) {
        const neutralHex = (
            vs.lightBackground ? NEUTRAL_LIGHT_BG_COLOR_HEX : NEUTRAL_DARK_BG_COLOR_HEX
        )
            .toString(16)
            .padStart(6, '0');
        stopsCss.push(`#${neutralHex} 0%`, `#${neutralHex} 100%`);
    } else {
        const nSamples = 16;
        for (let i = 0; i <= nSamples; i++) {
            const rawT = i / nSamples;
            const effT = vs.invertScale ? 1.0 - rawT : rawT;
            const hex = evaluateColorRampHex24(effT, vs.colorScale, customStops);
            const pct = ((rawT * 1000) / 10).toFixed(1);
            stopsCss.push(`#${hex.toString(16).padStart(6, '0')} ${pct}%`);
        }
    }

    const bar = document.createElement('div');
    bar.className = 'dg-numeric-legend-bar';
    bar.style.minWidth = '180px';
    bar.style.width = '100%';
    bar.style.height = '12px';
    bar.style.borderRadius = '3px';
    bar.style.border = '1px solid rgba(255, 255, 255, 0.24)';
    bar.style.marginBottom = '5px';
    bar.style.background = `linear-gradient(to right, ${stopsCss.join(', ')})`;
    container.appendChild(bar);

    const boundsRow = document.createElement('div');
    boundsRow.className = 'dg-numeric-legend-bounds';
    boundsRow.style.display = 'flex';
    boundsRow.style.justifyContent = 'space-between';
    boundsRow.style.gap = '12px';
    boundsRow.style.fontSize = '11px';
    boundsRow.style.color = '#e6edf3';

    const [leftText, rightText] = vs.formatColorDomainBounds;
    const leftSpan = document.createElement('span');
    leftSpan.className = 'dg-numeric-legend-min';
    leftSpan.textContent = leftText;

    const rightSpan = document.createElement('span');
    rightSpan.className = 'dg-numeric-legend-max';
    rightSpan.textContent = rightText;

    boundsRow.appendChild(leftSpan);
    boundsRow.appendChild(rightSpan);
    container.appendChild(boundsRow);

    container.style.display = 'block';
}

export class TelemetryHud {
    private uiText: HTMLElement;

    constructor(uiText: HTMLElement, copyBtn?: HTMLElement | null) {
        this.uiText = uiText;
        if (copyBtn) {
            copyBtn.addEventListener('click', () => {
                navigator.clipboard.writeText(this.uiText.innerText);
                const origColor = copyBtn.style.color;
                copyBtn.style.color = '#4CAF50';
                setTimeout(() => {
                    copyBtn.style.color = origColor;
                }, 1000);
            });
        }
    }

    public setStatus(message: string, isHtml = false): void {
        if (isHtml) {
            this.uiText.innerHTML = message;
        } else {
            this.uiText.textContent = message;
        }
    }

    public setError(message: string): void {
        this.uiText.replaceChildren();
        const errSpan = document.createElement('span');
        errSpan.style.color = 'red';
        errSpan.style.fontWeight = 'bold';
        errSpan.textContent = `❌ ${message}`;
        this.uiText.appendChild(errSpan);
    }

    public update(snap: TelemetrySnapshot): void {
        const ptsText =
            snap.activePoints < snap.loadedPoints
                ? `${(snap.activePoints / 1_000_000).toFixed(2)}M active / ${(snap.loadedPoints / 1_000_000).toFixed(2)}M loaded`
                : `${(snap.loadedPoints / 1_000_000).toFixed(2)} Million`;

        let sloStatusHtml = '';
        if (snap.sloP95Ms > 0) {
            const color = snap.isSloViolated ? '#ff4444' : '#4CAF50';
            const icon = snap.isSloViolated ? '❌' : '✅';
            sloStatusHtml = `<br/><span style="color:${color}; font-weight: bold;">SLO Status (P95 < ${snap.sloBudgetMs}ms): ${icon} ${snap.sloP95Ms.toFixed(1)}ms</span>`;
        }

        let telZ = document.getElementById('tel-z');
        if (!telZ) {
            this.uiText.innerHTML = `
               Streaming Quadtree (Z=<span id="tel-z">0</span>)
            FPS: <span id="tel-fps">0</span>
            Camera Zoom: <span id="tel-zoom">0</span><br/>
               <span id="tel-pyramid" style="color:#8fd3ff; font-size: 12px;"></span><br/>
               Tiles active: <span id="tel-tiles">0</span> (<span id="tel-vram">0</span> MB tile / <span id="tel-gpu-total">0</span> MB GPU)<br/>
               Points rendered: <span id="tel-pts">0 Million</span><br/>
               Tile load latency: <b>Net</b> <span id="tel-net">0</span>ms | <b>Worker</b> <span id="tel-worker">0</span>ms
               <span id="tel-slo"></span>
               <br/><span style="color:#aaa; font-size: 12px;">Culling: <span id="tel-cull">0</span>ms | GPU Upload: <span id="tel-upload">0</span>ms | Render: <span id="tel-render">0</span>ms</span>
             `;
            telZ = document.getElementById('tel-z');
        }
        if (!telZ) return;

        telZ.textContent = String(snap.currentZ ?? 0);
        const pyrSpan = document.getElementById('tel-pyramid');
        if (pyrSpan && pyrSpan.textContent !== snap.pyramidSummary) {
            pyrSpan.textContent = snap.pyramidSummary;
        }
        document.getElementById('tel-fps')!.textContent = snap.fps.toFixed(0);
        document.getElementById('tel-zoom')!.textContent = snap.cameraZoom.toFixed(2);
        document.getElementById('tel-tiles')!.textContent = String(snap.activeTiles);
        document.getElementById('tel-vram')!.textContent = snap.estimatedVramMB.toFixed(1);
        const totalGpuEl = document.getElementById('tel-gpu-total');
        if (totalGpuEl) {
            totalGpuEl.textContent = (snap.totalGpuMB ?? snap.estimatedVramMB).toFixed(1);
        }
        document.getElementById('tel-pts')!.textContent = ptsText;
        document.getElementById('tel-net')!.textContent = snap.netLatencyMs.toFixed(1);
        document.getElementById('tel-worker')!.textContent = snap.workerLatencyMs.toFixed(1);
        document.getElementById('tel-cull')!.textContent = snap.cullMs.toFixed(1);
        document.getElementById('tel-upload')!.textContent = snap.uploadMs.toFixed(1);
        document.getElementById('tel-render')!.textContent = snap.renderMs.toFixed(1);

        const sloSpan = document.getElementById('tel-slo')!;
        if (sloSpan.innerHTML !== sloStatusHtml) {
            sloSpan.innerHTML = sloStatusHtml;
        }
    }
}

export class ControlsPanel {
    private plot: DeepgraphPlot;
    private gui: GUI | null = null;
    private legendContainer: HTMLElement;
    private guiState: any = null;
    private userEditedColorDomain = false;
    private activeIsGaia = false;
    private activeColorFieldCtrl: any = null;
    private activeColorMinCtrl: any = null;
    private activeColorMaxCtrl: any = null;
    private activeTrueLightCtrl: any = null;
    private lastLegendKey = '';
    private unsubLoad: (() => void) | null = null;
    private unsubTelemetry: (() => void) | null = null;
    private unsubDensity: (() => void) | null = null;
    private unsubClick: (() => void) | null = null;
    private unsubHover: (() => void) | null = null;
    private unsubBrush: (() => void) | null = null;
    private inspectEl: HTMLElement | null = null;
    private selectedHit: PointHitEvent | null = null;
    private hoverHit: PointHitEvent | null = null;
    private demoSampledNodes: PointHitEvent[] = [];

    constructor(plot: DeepgraphPlot) {
        this.plot = plot;
        this.legendContainer = ensureLegendElement();
        this.inspectEl = this.ensureInspectElement();

        // Refresh legend whenever `load` fires (including lazy v0.0 tile dictionary arrival)
        this.unsubLoad = this.plot.on('load', () => {
            this.refreshLegend();
            this.selectedHit = null;
            this.hoverHit = null;
            this.demoSampledNodes = [];
            this.renderInspectCard();
        });
        this.unsubClick = this.plot.on('click', (hit) => {
            this.selectedHit = hit;
            this.renderInspectCard();
            this.refreshDemoEgoArcs();
        });
        this.unsubHover = this.plot.on('hover', (hit) => {
            this.hoverHit = hit;
            this.renderInspectCard();
            if (!this.selectedHit) {
                this.refreshDemoEgoArcs();
            }
        });
        this.unsubBrush = this.plot.on('brush', (clause) => {
            if (clause.kind !== 'none' && this.guiState && this.guiState.unselectedOpacity > 0) {
                const cur = this.plot.getFilter();
                if (cur && cur.unselectedOpacity !== this.guiState.unselectedOpacity) {
                    this.plot.setFilter({
                        ...cur,
                        unselectedOpacity: this.guiState.unselectedOpacity,
                    });
                }
            }
        });
        const syncLegendIfViewChanged = () => {
            const vs = this.plot.getViewState();
            const dictLen = vs.colorField ? (this.plot.getCategories(vs.colorField)?.length ?? 0) : 0;
            const scaleSig = Array.isArray(vs.colorScale)
                ? vs.colorScale.join(',')
                : vs.colorScale;
            const key = `${vs.colorField}:${dictLen}:${vs.colorMin}:${vs.colorMax}:${vs.colorMinClamped ? 1 : 0}:${vs.colorMaxClamped ? 1 : 0}:${vs.invertScale ? 1 : 0}:${scaleSig}`;
            if (key !== this.lastLegendKey) {
                if (this.guiState) {
                    const guiColorLabel =
                        !this.activeIsGaia && !vs.colorField ? '(none)' : vs.colorField;
                    if (guiColorLabel && this.guiState.colorField !== guiColorLabel) {
                        this.guiState.colorField = guiColorLabel;
                        this.activeColorFieldCtrl?.updateDisplay();
                    }
                    if (!this.activeIsGaia) {
                        const nextTrueLight = Boolean(
                            vs.pipeline === 'optical' && vs.opticalTone?.fluxModel
                        );
                        if (this.guiState.trueLightFlux !== nextTrueLight) {
                            this.guiState.trueLightFlux = nextTrueLight;
                            this.activeTrueLightCtrl?.updateDisplay();
                        }
                        if (!this.userEditedColorDomain) {
                            this.guiState.colorMin = vs.colorMin;
                            this.guiState.colorMax = vs.colorMax;
                            this.activeColorMinCtrl?.updateDisplay();
                            this.activeColorMaxCtrl?.updateDisplay();
                        }
                    }
                }
                this.refreshLegend();
            }
        };
        this.unsubTelemetry = this.plot.on('telemetry', syncLegendIfViewChanged);
        this.unsubDensity = this.plot.on('density', syncLegendIfViewChanged);
    }

    public getGui(): GUI | null {
        return this.gui;
    }

    public refreshLegend(): void {
        const vs = this.plot.getViewState();
        const dict = vs.colorField ? this.plot.getCategories(vs.colorField) : undefined;
        const scaleSig = Array.isArray(vs.colorScale) ? vs.colorScale.join(',') : vs.colorScale;
        this.lastLegendKey = `${vs.colorField}:${dict?.length ?? 0}:${vs.colorMin}:${vs.colorMax}:${vs.colorMinClamped ? 1 : 0}:${vs.colorMaxClamped ? 1 : 0}:${vs.invertScale ? 1 : 0}:${scaleSig}`;
        if (dict && dict.length > 0) {
            renderCategoricalLegend(
                this.legendContainer,
                vs.colorField,
                dict,
                (idx) => this.plot.getCategoryColorHex(idx)
            );
        } else if (vs.colorField) {
            renderNumericLegend(this.legendContainer, vs);
        } else {
            this.legendContainer.style.display = 'none';
        }
    }

    public rebuild(summary: DatasetMetadataSummary, isGaia: boolean): void {
        if (this.gui) {
            this.gui.destroy();
            this.gui = null;
        }
        this.activeIsGaia = isGaia;
        this.userEditedColorDomain = false;
        this.activeColorFieldCtrl = null;
        this.activeColorMinCtrl = null;
        this.activeColorMaxCtrl = null;
        this.activeTrueLightCtrl = null;

        const vs = this.plot.getViewState();
        const schemaFields = summary.schemaFields;
        const NONE_COLOR_OPTION = '(none)';
        const COUNT1_SIZE_OPTION = '(count = 1)';
        const colorSizeOptions =
            schemaFields.length > 0 ? schemaFields : [vs.colorField || 'x'];
        const colorFieldOptions = isGaia
            ? colorSizeOptions
            : [NONE_COLOR_OPTION, ...schemaFields];
        const nonNegNumericFields = schemaFields.filter((f) => {
            const st = summary.stats[f];
            return st && st.type !== 'categorical' && Number.isFinite(st.min) && st.min >= 0;
        });
        const sizeFieldOptions = isGaia
            ? colorSizeOptions
            : [COUNT1_SIZE_OPTION, ...nonNegNumericFields];
        const xAxisOptions = [SPATIAL_X_OPTION, ...schemaFields];
        const yAxisOptions = [SPATIAL_Y_OPTION, ...schemaFields];
        const gaiaMagCol = schemaFields.includes('phot_g_mean_mag')
            ? 'phot_g_mean_mag'
            : schemaFields.includes('abs_m')
              ? 'abs_m'
              : schemaFields[0] ?? 'x';
        const hasV02SplitFlux = Boolean(summary.splitAreaColumns?.includes(gaiaMagCol));
        const initTrueLight = Boolean(
            vs.pipeline === 'optical' && vs.opticalTone?.fluxModel
        );

        let activeCustomStops: CustomColorStops | null = Array.isArray(vs.colorScale)
            ? vs.colorScale
            : null;
        let savedTrueLightTone: OpticalToneMapping | null = vs.opticalTone?.fluxModel
            ? vs.opticalTone
            : null;

        const state = {
            scienceLens: 'Sky in Colour (G, BP-RP)',
            mode: isGaia && vs.pipeline === 'optical' ? 'Gaia Baseline' : 'Chart Mode',
            detailOffset: vs.detailOffset,
            aggregationMode:
                vs.aggregation === 'points'
                    ? 'Log-Density Points'
                    : 'Mean Field (Per-Pixel Mean)',
            colorField: !isGaia && !vs.colorField ? NONE_COLOR_OPTION : vs.colorField,
            colorMin: vs.colorMin,
            colorMax: vs.colorMax,
            colorScaleLabel: Array.isArray(vs.colorScale) ? 'custom' : vs.colorScale,
            invertScale: vs.invertScale,
            lightBackground: vs.lightBackground,
            smoothingKernel: vs.smoothingKernel,
            xAxisLabel: vs.xField ?? SPATIAL_X_OPTION,
            yAxisLabel: vs.yField ?? SPATIAL_Y_OPTION,
            sizeField: !isGaia && !vs.sizeField ? COUNT1_SIZE_OPTION : vs.sizeField,
            sizeMin: vs.sizeMin,
            sizeMax: vs.sizeMax,
            sizeZoomReveal: vs.sizeZoomReveal,
            opticalTone: vs.opticalTone,
            trueLightFlux: initTrueLight,
            contrastGamma: vs.opticalTone?.arcsinhStretch?.gamma ?? 2.1,
            colorSaturation:
                vs.opticalTone?.arcsinhStretch?.saturation ?? (isGaia ? 2.7 : 1.0),
            brightStarCompression: vs.opticalTone?.fluxModel?.brightCompression ?? isGaia,
            flipY: vs.flipY,
            pointSize: vs.pointSize,
            zoomBalance: vs.zoomBalance,
            autoExposure: vs.exposure === 'auto',
            exposureValue: typeof vs.exposure === 'number' ? vs.exposure : 1.0,
            autoOpacity: vs.pointOpacity === 'auto',
            opacityValue: typeof vs.pointOpacity === 'number' ? vs.pointOpacity : 0.15,
            interactionMode: this.plot.getInteractionMode(),
            unselectedOpacity: this.plot.getFilter()?.unselectedOpacity ?? 0.12,
            demoEgoArcs: false,
            animateArcPulse: false,
            clearSelection: () => {
                this.selectedHit = null;
                this.plot.clearSelection();
                if (!this.guiState?.demoEgoArcs) {
                    this.plot.setEdges([]);
                }
                this.renderInspectCard();
            },
        };
        this.guiState = state;

        let colorMinCtrl: any;
        let colorMaxCtrl: any;
        let sizeMinCtrl: any;
        let sizeMaxCtrl: any;

        const syncSliderRange = (ctrl: any, a: number, b: number) => {
            if (!ctrl) return;
            const lo = Math.min(a, b);
            const hi = Math.max(a, b);
            ctrl.min(lo).max(hi);
        };

        const resolveEffectiveColorScale = (): ColorScaleName | CustomColorStops => {
            if (state.colorScaleLabel === 'custom') {
                return activeCustomStops ?? 'viridis';
            }
            return state.colorScaleLabel as ColorScaleName;
        };

        const buildEffectiveOpticalTone = (): OpticalToneMapping | null => {
            if (state.trueLightFlux) {
                const baseFm =
                    state.opticalTone?.fluxModel ??
                    savedTrueLightTone?.fluxModel ??
                    (isGaia ? GAIA_TRUE_LIGHT_OPTICAL_TONE.fluxModel! : {});
                const baseSt =
                    state.opticalTone?.arcsinhStretch ??
                    savedTrueLightTone?.arcsinhStretch ??
                    (isGaia ? GAIA_TRUE_LIGHT_OPTICAL_TONE.arcsinhStretch ?? {} : {});
                const nextTone: OpticalToneMapping = {
                    fluxModel: {
                        ...baseFm,
                        ...(baseFm.pow10 ? { brightCompression: state.brightStarCompression } : {}),
                    },
                    arcsinhStretch: {
                        ...baseSt,
                        gamma: state.contrastGamma,
                        saturation: state.colorSaturation,
                    },
                };
                savedTrueLightTone = nextTone;
                return nextTone;
            }
            if (state.opticalTone && !state.opticalTone.fluxModel) {
                return state.opticalTone;
            }
            return isGaia ? GAIA_OPTICAL_TONE : null;
        };

        const syncToneStateFromPatch = (ot: OpticalToneMapping | null | undefined) => {
            state.opticalTone = ot ?? null;
            if (ot?.fluxModel) {
                savedTrueLightTone = ot;
                state.trueLightFlux = true;
                state.contrastGamma = ot.arcsinhStretch?.gamma ?? 2.1;
                state.colorSaturation =
                    ot.arcsinhStretch?.saturation ?? (isGaia ? 2.7 : 1.0);
                state.brightStarCompression =
                    ot.fluxModel.brightCompression ?? Boolean(ot.fluxModel.pow10);
            } else if (ot) {
                state.trueLightFlux = false;
            }
        };

        const pushStateToPlot = () => {
            if (
                state.trueLightFlux &&
                !isGaia &&
                state.sizeField !== COUNT1_SIZE_OPTION &&
                !nonNegNumericFields.includes(state.sizeField)
            ) {
                state.sizeField = COUNT1_SIZE_OPTION;
                if (this.gui) {
                    this.gui.controllersRecursive().forEach((c: any) => c.updateDisplay());
                }
            }
            const resolvedColorField =
                state.colorField === NONE_COLOR_OPTION ? '' : state.colorField;
            const resolvedSizeField =
                state.sizeField === COUNT1_SIZE_OPTION ? '' : state.sizeField;
            const isOpticalBaseline = state.mode === 'Gaia Baseline' || state.trueLightFlux;
            const isCat = Boolean(
                resolvedColorField && this.plot.getCategories(resolvedColorField)
            );
            const baseAgg: 'points' | 'mean_field' =
                !isCat && state.aggregationMode === 'Mean Field (Per-Pixel Mean)'
                    ? 'mean_field'
                    : 'points';
            const effOpticalTone = isOpticalBaseline ? buildEffectiveOpticalTone() : null;
            if (isOpticalBaseline) {
                state.opticalTone = effOpticalTone;
            }

            const patch: ViewOptionsPatch = {
                pipeline: isOpticalBaseline ? 'optical' : 'cartesian',
                detailOffset: state.detailOffset,
                aggregation: baseAgg,
                xField: state.xAxisLabel === SPATIAL_X_OPTION ? null : state.xAxisLabel,
                yField: state.yAxisLabel === SPATIAL_Y_OPTION ? null : state.yAxisLabel,
                colorField: resolvedColorField,
                ...(isGaia || this.userEditedColorDomain
                    ? {
                          colorMin: state.colorMin,
                          colorMax: state.colorMax,
                      }
                    : {}),
                colorScale: resolveEffectiveColorScale(),
                invertScale: state.invertScale,
                lightBackground: state.lightBackground,
                smoothingKernel: state.smoothingKernel,
                sizeField: resolvedSizeField,
                sizeMin: state.sizeMin,
                sizeMax: state.sizeMax,
                sizeZoomReveal: isOpticalBaseline
                    ? state.trueLightFlux
                        ? null
                        : state.sizeZoomReveal ?? (isGaia ? GAIA_ZOOM_REVEAL : null)
                    : null,
                opticalTone: effOpticalTone,
                flipY: state.flipY,
                pointSize: state.pointSize,
                zoomBalance: state.zoomBalance,
                exposure: state.autoExposure ? 'auto' : state.exposureValue,
                pointOpacity: state.autoOpacity ? 'auto' : state.opacityValue,
            };

            this.plot.setViewOptions(patch);
            if (!isGaia && !this.userEditedColorDomain) {
                const nextVs = this.plot.getViewState();
                state.colorMin = nextVs.colorMin;
                state.colorMax = nextVs.colorMax;
                colorMinCtrl?.updateDisplay();
                colorMaxCtrl?.updateDisplay();
            }
            this.refreshLegend();
        };

        const resetChannelBoundsToStats = () => {
            const cStat = summary.stats[state.colorField];
            if (
                cStat &&
                cStat.type !== 'categorical' &&
                Number.isFinite(cStat.min) &&
                Number.isFinite(cStat.max)
            ) {
                state.colorMin = cStat.min;
                state.colorMax = cStat.max;
                syncSliderRange(colorMinCtrl, cStat.min, cStat.max);
                syncSliderRange(colorMaxCtrl, cStat.min, cStat.max);
            }
            const sStat = summary.stats[state.sizeField];
            if (
                sStat &&
                sStat.type !== 'categorical' &&
                Number.isFinite(sStat.min) &&
                Number.isFinite(sStat.max)
            ) {
                state.sizeMin = sStat.min;
                state.sizeMax = sStat.max;
                syncSliderRange(sizeMinCtrl, sStat.min, sStat.max);
                syncSliderRange(sizeMaxCtrl, sStat.min, sStat.max);
            }
        };

        const applyScienceLens = (lens: string) => {
            state.scienceLens = lens;
            const app = buildScienceLensPatch(
                lens,
                gaiaMagCol,
                state.aggregationMode,
                hasV02SplitFlux || state.trueLightFlux
            );
            state.mode = app.modeLabel;
            if (app.aggregationLabel) {
                state.aggregationMode =
                    app.aggregationLabel === 'Additive Points'
                        ? 'Log-Density Points'
                        : app.aggregationLabel;
            }
            if (app.patch.flipY !== undefined) state.flipY = app.patch.flipY;
            if (app.patch.xField !== undefined) {
                state.xAxisLabel = app.patch.xField ?? SPATIAL_X_OPTION;
            }
            if (app.patch.yField !== undefined) {
                state.yAxisLabel = app.patch.yField ?? SPATIAL_Y_OPTION;
            }
            if (app.patch.colorField !== undefined) state.colorField = app.patch.colorField;
            if (app.patch.colorScale !== undefined) {
                if (Array.isArray(app.patch.colorScale)) {
                    activeCustomStops = app.patch.colorScale;
                    state.colorScaleLabel = 'custom';
                } else {
                    activeCustomStops = null;
                    state.colorScaleLabel = app.patch.colorScale as ColorScaleName;
                }
            } else if (lens === 'Custom Chart Mode' && activeCustomStops !== null) {
                activeCustomStops = null;
                state.colorScaleLabel = 'viridis';
            }
            if (app.patch.colorMin !== undefined) state.colorMin = app.patch.colorMin;
            if (app.patch.colorMax !== undefined) state.colorMax = app.patch.colorMax;
            if (app.patch.sizeField !== undefined) state.sizeField = app.patch.sizeField;
            if (app.patch.sizeMin !== undefined) state.sizeMin = app.patch.sizeMin;
            if (app.patch.sizeMax !== undefined) state.sizeMax = app.patch.sizeMax;
            if ('sizeZoomReveal' in app.patch) {
                state.sizeZoomReveal = app.patch.sizeZoomReveal ?? null;
            }
            if ('opticalTone' in app.patch) {
                syncToneStateFromPatch(app.patch.opticalTone);
            }
            if (app.patch.exposure !== undefined) {
                state.autoExposure = app.patch.exposure === 'auto';
                if (typeof app.patch.exposure === 'number') {
                    state.exposureValue = app.patch.exposure;
                }
            }
            if (app.patch.smoothingKernel !== undefined) {
                state.smoothingKernel = app.patch.smoothingKernel;
            }
            if (app.patch.invertScale !== undefined) state.invertScale = app.patch.invertScale;
            if (app.patch.lightBackground !== undefined) {
                state.lightBackground = app.patch.lightBackground;
            }

            if (lens === 'Custom Chart Mode') {
                resetChannelBoundsToStats();
                this.plot.setViewOptions({
                    ...app.patch,
                    colorScale: resolveEffectiveColorScale(),
                    colorMin: state.colorMin,
                    colorMax: state.colorMax,
                    sizeMin: state.sizeMin,
                    sizeMax: state.sizeMax,
                });
            } else {
                if (app.sliderColorBounds) {
                    syncSliderRange(
                        colorMinCtrl,
                        app.sliderColorBounds[0],
                        app.sliderColorBounds[1]
                    );
                    syncSliderRange(
                        colorMaxCtrl,
                        app.sliderColorBounds[0],
                        app.sliderColorBounds[1]
                    );
                }
                if (app.sliderSizeBounds) {
                    syncSliderRange(
                        sizeMinCtrl,
                        app.sliderSizeBounds[0],
                        app.sliderSizeBounds[1]
                    );
                    syncSliderRange(
                        sizeMaxCtrl,
                        app.sliderSizeBounds[0],
                        app.sliderSizeBounds[1]
                    );
                }
                this.plot.setViewOptions(app.patch);
            }

            if (this.gui) this.gui.controllersRecursive().forEach((c: any) => c.updateDisplay());
            this.refreshLegend();
        };

        const gui = new GUI({ title: 'Visualization Controls' });
        this.gui = gui;

        const availableModes = isGaia ? ['Gaia Baseline', 'Chart Mode'] : ['Chart Mode'];
        const modeFolder = gui.addFolder('Visualization Mode');
        if (isGaia) {
            modeFolder
                .add(state, 'scienceLens', [...GAIA_SCIENCE_LENS_NAMES])
                .name('Gaia Science Lens')
                .onChange(applyScienceLens);
        }
        modeFolder
            .add(state, 'mode', availableModes)
            .name('Mode')
            .onChange((val: string) => {
                if (val === 'Gaia Baseline') {
                    applyScienceLens('Sky in Colour (G, BP-RP)');
                    return;
                }
                if (state.scienceLens === 'Sky in Colour (G, BP-RP)') {
                    applyScienceLens('Custom Chart Mode');
                    return;
                }
                if (this.gui) {
                    this.gui.controllersRecursive().forEach((c: any) => c.updateDisplay());
                }
                pushStateToPlot();
            });
        modeFolder
            .add(state, 'detailOffset', 0, 3, 1)
            .name('Z Overfetch')
            .onChange((val: number) => {
                this.plot.setViewOptions({ detailOffset: val });
            });
        modeFolder
            .add({ resetView: () => this.plot.fitView() }, 'resetView')
            .name('Fit View');

        const handleColorFieldChange = (newField: string) => {
            this.userEditedColorDomain = false;
            const st = summary.stats[newField];
            if (
                st &&
                st.type !== 'categorical' &&
                Number.isFinite(st.min) &&
                Number.isFinite(st.max)
            ) {
                state.colorMin = st.min;
                state.colorMax = st.max;
                syncSliderRange(colorMinCtrl, st.min, st.max);
                syncSliderRange(colorMaxCtrl, st.min, st.max);
            }
            pushStateToPlot();
            if (this.gui) {
                this.gui.controllersRecursive().forEach((c: any) => c.updateDisplay());
            }
        };

        const handleSizeFieldChange = (newField: string) => {
            state.sizeZoomReveal = null;
            const st = summary.stats[newField];
            if (
                st &&
                st.type !== 'categorical' &&
                Number.isFinite(st.min) &&
                Number.isFinite(st.max)
            ) {
                state.sizeMin = st.min;
                state.sizeMax = st.max;
                syncSliderRange(sizeMinCtrl, st.min, st.max);
                syncSliderRange(sizeMaxCtrl, st.min, st.max);
                if (this.gui) {
                    this.gui.controllersRecursive().forEach((c: any) => c.updateDisplay());
                }
            }
            pushStateToPlot();
        };

        const chartFolder = gui.addFolder('Chart & Field Settings');
        chartFolder
            .add(state, 'aggregationMode', ['Mean Field (Per-Pixel Mean)', 'Log-Density Points'])
            .name('Field Blending')
            .onChange(pushStateToPlot);
        this.activeColorFieldCtrl = chartFolder
            .add(state, 'colorField', colorFieldOptions)
            .name('Color By')
            .onChange(handleColorFieldChange);
        const colorScaleList = [
            'viridis',
            'plasma',
            'magma',
            'inferno',
            'turbo',
            'rdbu',
            'coolwarm',
            'jet',
            ...(isGaia || activeCustomStops !== null ? ['custom'] : []),
        ];
        chartFolder
            .add(state, 'colorScaleLabel', colorScaleList)
            .name('Color Scale')
            .onChange((val: string) => {
                if (val !== 'custom') {
                    activeCustomStops = null;
                }
                pushStateToPlot();
            });
        chartFolder.add(state, 'invertScale').name('Invert Scale').onChange(pushStateToPlot);
        chartFolder
            .add(state, 'lightBackground')
            .name('Poster Light BG')
            .onChange(pushStateToPlot);
        chartFolder
            .add(state, 'smoothingKernel', 0, 2, 1)
            .name('Pixel Smoothing')
            .onChange(pushStateToPlot);
        chartFolder.add(state, 'flipY').name('Flip Y').onChange(pushStateToPlot);

        let initColorBounds = {
            min: Math.min(state.colorMin, state.colorMax, -1.0),
            max: Math.max(state.colorMin, state.colorMax, isGaia ? 5.0 : 100.0),
        };
        const initColorStat = summary.stats[state.colorField];
        if (
            initColorStat &&
            initColorStat.type !== 'categorical' &&
            Number.isFinite(initColorStat.min) &&
            Number.isFinite(initColorStat.max)
        ) {
            initColorBounds = {
                min: Math.min(initColorStat.min, state.colorMin, state.colorMax),
                max: Math.max(initColorStat.max, state.colorMin, state.colorMax),
            };
        }
        colorMinCtrl = chartFolder
            .add(state, 'colorMin', initColorBounds.min, initColorBounds.max)
            .name('Color Min')
            .onChange(() => {
                this.userEditedColorDomain = true;
                pushStateToPlot();
            });
        colorMaxCtrl = chartFolder
            .add(state, 'colorMax', initColorBounds.min, initColorBounds.max)
            .name('Color Max')
            .onChange(() => {
                this.userEditedColorDomain = true;
                pushStateToPlot();
            });
        this.activeColorMinCtrl = colorMinCtrl;
        this.activeColorMaxCtrl = colorMaxCtrl;

        let initSizeBounds = {
            min: Math.min(state.sizeMin, state.sizeMax, -2.0),
            max: Math.max(state.sizeMin, state.sizeMax, isGaia ? 21.0 : 100.0),
        };
        const initSizeStat = summary.stats[state.sizeField];
        if (
            initSizeStat &&
            initSizeStat.type !== 'categorical' &&
            Number.isFinite(initSizeStat.min) &&
            Number.isFinite(initSizeStat.max)
        ) {
            initSizeBounds = {
                min: Math.min(initSizeStat.min, state.sizeMin, state.sizeMax),
                max: Math.max(initSizeStat.max, state.sizeMin, state.sizeMax),
            };
        }
        chartFolder
            .add(state, 'sizeField', sizeFieldOptions)
            .name('Size By')
            .onChange(handleSizeFieldChange);
        sizeMinCtrl = chartFolder
            .add(state, 'sizeMin', initSizeBounds.min, initSizeBounds.max)
            .name('Size Min')
            .onChange(pushStateToPlot);
        sizeMaxCtrl = chartFolder
            .add(state, 'sizeMax', initSizeBounds.min, initSizeBounds.max)
            .name('Size Max')
            .onChange(pushStateToPlot);

        chartFolder.add(state, 'xAxisLabel', xAxisOptions).name('X Axis').onChange(pushStateToPlot);
        chartFolder.add(state, 'yAxisLabel', yAxisOptions).name('Y Axis').onChange(pushStateToPlot);

        const multiscaleFolder = gui.addFolder('Multiscale & Tone Mapping');
        multiscaleFolder
            .add(state, 'autoExposure')
            .name('Auto Exposure')
            .onChange(pushStateToPlot);
        multiscaleFolder
            .add(state, 'exposureValue', 0.15, 4.0, 0.05)
            .name('Manual Exposure')
            .onChange(() => {
                state.autoExposure = false;
                if (this.gui) {
                    this.gui.controllersRecursive().forEach((c: any) => c.updateDisplay());
                }
                pushStateToPlot();
            });
        {
            const pushTrueLightTone = () => {
                if (!state.trueLightFlux) {
                    state.trueLightFlux = true;
                    if (this.gui) {
                        this.gui.controllersRecursive().forEach((c: any) => c.updateDisplay());
                    }
                }
                pushStateToPlot();
            };
            this.activeTrueLightCtrl = multiscaleFolder
                .add(state, 'trueLightFlux')
                .name('True-Light Flux')
                .onChange(pushStateToPlot);
            multiscaleFolder
                .add(state, 'contrastGamma', 0.8, 3.5, 0.05)
                .name('Contrast Gamma')
                .onChange(pushTrueLightTone);
            multiscaleFolder
                .add(state, 'colorSaturation', 0.5, 4.0, 0.05)
                .name('Color Saturation')
                .onChange(pushTrueLightTone);
            if (isGaia || Boolean(vs.opticalTone?.fluxModel?.pow10)) {
                multiscaleFolder
                    .add(state, 'brightStarCompression')
                    .name('Bright-Star Compression')
                    .onChange(pushTrueLightTone);
            }
        }
        multiscaleFolder
            .add(state, 'pointSize', 0.25, 3.0, 0.05)
            .name('Point Size')
            .onChange(pushStateToPlot);
        multiscaleFolder
            .add(state, 'zoomBalance', 0.0, 0.6, 0.02)
            .name('Zoom Balance')
            .onChange(pushStateToPlot);
        multiscaleFolder
            .add(state, 'autoOpacity')
            .name('Auto Opacity')
            .onChange(pushStateToPlot);
        multiscaleFolder
            .add(state, 'opacityValue', 0.01, 1.0, 0.01)
            .name('Manual Opacity')
            .onChange(() => {
                state.autoOpacity = false;
                if (this.gui) {
                    this.gui.controllersRecursive().forEach((c: any) => c.updateDisplay());
                }
                pushStateToPlot();
            });

        const selGraphFolder = gui.addFolder('Selection & Graph');
        selGraphFolder
            .add(state, 'interactionMode', ['pan', 'brush', 'lasso'])
            .name('Pointer Mode')
            .onChange((val: InteractionMode) => {
                this.plot.setInteractionMode(val);
            });
        selGraphFolder
            .add(state, 'unselectedOpacity', 0.0, 0.5, 0.02)
            .name('Unselected Dim')
            .onChange((val: number) => {
                const cur = this.plot.getFilter();
                if (cur) {
                    this.plot.setFilter({ ...cur, unselectedOpacity: val });
                }
            });
        selGraphFolder
            .add(state, 'demoEgoArcs')
            .name('Sample Ego Arcs')
            .onChange(async (enabled: boolean) => {
                if (!enabled) {
                    this.plot.setEdges([]);
                    return;
                }
                await this.ensureDemoSampledNodes();
                this.refreshDemoEgoArcs();
            });
        selGraphFolder
            .add(state, 'animateArcPulse')
            .name('Animate Arc Pulse')
            .onChange((val: boolean) => {
                this.plot.setEdgeStyle({ animatePulse: val });
            });
        selGraphFolder.add(state, 'clearSelection').name('Clear Selection');

        if (isGaia) {
            const unbuiltFolder = gui.addFolder('Not in This Archive Yet');
            const unbuiltInfo: Record<string, string> = {};
            for (const item of GAIA_UNBUILT_ARCHIVE_VIEWS) {
                unbuiltInfo[item.label] = item.requiredColumns;
                unbuiltFolder.add(unbuiltInfo, item.label).name(item.label).disable();
            }
            unbuiltFolder.close();
        }

        this.refreshLegend();
    }

    public destroy(): void {
        if (this.gui) {
            this.gui.destroy();
            this.gui = null;
        }
        if (this.unsubLoad) this.unsubLoad();
        if (this.unsubTelemetry) this.unsubTelemetry();
        if (this.unsubDensity) this.unsubDensity();
        if (this.unsubClick) this.unsubClick();
        if (this.unsubHover) this.unsubHover();
        if (this.unsubBrush) this.unsubBrush();
        if (this.inspectEl) {
            this.inspectEl.remove();
            this.inspectEl = null;
        }
    }

    private async ensureDemoSampledNodes(): Promise<void> {
        if (this.demoSampledNodes.length >= 24) return;
        const canvas = document.querySelector('#app canvas') as HTMLCanvasElement | null;
        if (!canvas) return;
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        const nodes = new Map<number, PointHitEvent>();
        for (let gx = 0.18; gx <= 0.82; gx += 0.06) {
            for (let gy = 0.14; gy <= 0.86; gy += 0.07) {
                const p = await this.plot.pickAt(w * gx, h * gy);
                if (p && !nodes.has(p.rowId)) {
                    nodes.set(p.rowId, p);
                }
            }
        }
        this.demoSampledNodes = Array.from(nodes.values());
    }

    private refreshDemoEgoArcs(): void {
        if (!this.guiState?.demoEgoArcs) return;
        const hub = this.selectedHit ?? this.hoverHit;
        if (!hub || this.demoSampledNodes.length === 0) {
            this.plot.setEdges([]);
            return;
        }
        const colorCol = this.plot.getViewState().colorField;
        const hubVal = colorCol ? hub.attributes[colorCol] : undefined;
        const matching =
            colorCol && hubVal !== undefined && hubVal !== null
                ? this.demoSampledNodes.filter(
                      (n) => n.rowId !== hub.rowId && n.attributes[colorCol] === hubVal
                  )
                : [];
        const candidates = (
            matching.length >= 3
                ? matching
                : this.demoSampledNodes.filter((n) => n.rowId !== hub.rowId)
        ).slice(0, 32);

        this.plot.setEdges(
            candidates.map((t, idx) => ({
                sourceRowId: hub.rowId,
                targetRowId: t.rowId,
                source: { x: hub.spatialX, y: hub.spatialY },
                target: { x: t.spatialX, y: t.spatialY },
                sourceAttributes: hub.attributes,
                targetAttributes: t.attributes,
                weight: 1.0 - (idx / Math.max(1, candidates.length)) * 0.65,
            })),
            {
                width: [0.9, 2.4],
                curvature: 0.18,
                opacity: 0.78,
                animatePulse: Boolean(this.guiState?.animateArcPulse),
            }
        );
    }

    private ensureInspectElement(): HTMLElement {
        let el = document.getElementById('point-inspect-card');
        if (!el) {
            el = document.createElement('div');
            el.id = 'point-inspect-card';
            el.style.position = 'fixed';
            el.style.top = '16px';
            el.style.left = '16px';
            el.style.background = 'rgba(18, 20, 26, 0.90)';
            el.style.backdropFilter = 'blur(8px)';
            el.style.border = '1px solid rgba(255, 209, 56, 0.45)';
            el.style.borderRadius = '8px';
            el.style.padding = '10px 12px';
            el.style.color = '#eee';
            el.style.fontFamily = 'monospace';
            el.style.fontSize = '11px';
            el.style.maxWidth = '320px';
            el.style.zIndex = '1000';
            el.style.display = 'none';
            el.style.pointerEvents = 'none';
            document.body.appendChild(el);
        }
        return el;
    }

    private renderInspectCard(): void {
        if (!this.inspectEl) return;
        const activeHit = this.hoverHit ?? this.selectedHit;
        if (!activeHit) {
            this.inspectEl.style.display = 'none';
            return;
        }
        const isShowingSelected =
            this.selectedHit !== null &&
            (!this.hoverHit || this.hoverHit.rowId === this.selectedHit.rowId);

        this.inspectEl.style.border = isShowingSelected
            ? '1px solid rgba(255, 209, 56, 0.55)'
            : '1px solid rgba(115, 230, 255, 0.55)';
        this.inspectEl.replaceChildren();

        const title = document.createElement('div');
        title.style.fontWeight = 'bold';
        title.style.color = isShowingSelected ? '#ffd138' : '#73e6ff';
        title.style.marginBottom = '4px';
        const idStr =
            activeHit.rowIdBigInt !== undefined
                ? String(activeHit.rowIdBigInt)
                : String(activeHit.rowId);
        title.textContent = isShowingSelected
            ? `Selected row_id: ${idStr}`
            : `Hover row_id: ${idStr}`;
        this.inspectEl.appendChild(title);

        const coords = document.createElement('div');
        coords.style.color = '#8fd3ff';
        coords.style.marginBottom = '4px';
        coords.textContent = `(${Number(activeHit.dataX).toFixed(4)}, ${Number(activeHit.dataY).toFixed(4)})`;
        this.inspectEl.appendChild(coords);

        const entries = Object.entries(activeHit.attributes || {}).slice(0, 8);
        for (const [k, v] of entries) {
            const line = document.createElement('div');
            const valStr =
                typeof v === 'number'
                    ? Number.isInteger(v)
                        ? String(v)
                        : v.toFixed(4)
                    : String(v);
            line.textContent = `${k}: ${valStr}`;
            this.inspectEl.appendChild(line);
        }
        this.inspectEl.style.display = 'block';
    }
}
