import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import type { AxisProjectionContext } from '../../src/core/FilterGpuResources.ts';
import {
    cullScreenSpaceLabels,
    LabelOverlay,
    type LabelCandidateInput,
} from '../../src/core/LabelOverlay.ts';

function makeSpatialProjCtx(): AxisProjectionContext {
    return {
        xAxis: {
            field: 'x_u16',
            transform: 'linear',
            domain: [0, 1],
            range: [-1, 1],
        },
        yAxis: {
            field: 'y_u16',
            transform: 'linear',
            domain: [0, 1],
            range: [1, -1],
        },
        rootBounds: { minX: -10, maxX: 10, minY: -10, maxY: 10 },
        dataBounds: { min_x: -10, max_x: 10, min_y: -10, max_y: 10 },
        effectiveFlipY: false,
        colOrigins: {},
    };
}

function makeCamera(zoom = 1.61, x = 0, y = 0) {
    return {
        position: { x, y, z: 5, set() {} },
        left: -2.5,
        right: 2.5,
        top: 2.0,
        bottom: -2.0,
        zoom,
    };
}

describe('cullScreenSpaceLabels (pure headless collision culler)', () => {
    it('guarantees 0 pairwise overlapping boxes across 220 dense & edge-near candidates', () => {
        const candidates: LabelCandidateInput[] = [];
        for (let i = 0; i < 220; i++) {
            // Cluster heavily near corners, borders, and center to stress pre-clamp AABB testing
            const angle = i * 0.37;
            const rad = (i % 11) * 0.92;
            const x = Math.max(-9.95, Math.min(9.95, Math.cos(angle) * rad));
            const y = Math.max(-9.95, Math.min(9.95, Math.sin(angle) * rad));
            candidates.push({
                spec: {
                    id: i,
                    text: `Research Community #${i}`,
                    x,
                    y,
                    priority: 220 - i,
                    colorHex: 0x38bdf8,
                    kind: i % 3 === 0 ? 'node' : 'cluster',
                },
                tier: 0,
                orderIndex: i,
            });
        }

        const cssWidth = 640;
        const cssHeight = 480;
        const pad = 6;
        const accepted = cullScreenSpaceLabels({
            candidates,
            cssWidth,
            cssHeight,
            camera: makeCamera(1.61),
            baseZoom: 1.0,
            projCtx: makeSpatialProjCtx(),
            maxVisible: 28,
            collisionPaddingPx: pad,
        });

        assert.ok(accepted.length > 0 && accepted.length <= 28);

        for (let i = 0; i < accepted.length; i++) {
            const a = accepted[i];
            assert.ok(a.left >= 6 && a.left + a.width <= cssWidth - 6);
            assert.ok(a.top >= 6 && a.top + a.height <= cssHeight - 6);
            for (let j = i + 1; j < accepted.length; j++) {
                const b = accepted[j];
                const intersectsPadded =
                    a.left < b.left + b.width + pad &&
                    a.left + a.width + pad > b.left &&
                    a.top < b.top + b.height + pad &&
                    a.top + a.height + pad > b.top;
                assert.equal(
                    intersectsPadded,
                    false,
                    `Pills ${a.key} and ${b.key} overlapped after clamping`
                );
            }
        }
    });

    it('enforces priority tiers (focusedHub > focusedNeighbor > high-priority cluster > low-priority cluster)', () => {
        const candidates: LabelCandidateInput[] = [
            {
                spec: { id: 'low', text: 'Low Cluster', x: 0, y: 0, priority: 5, kind: 'cluster' },
                tier: 0,
                orderIndex: 0,
            },
            {
                spec: { id: 'high', text: 'High Cluster', x: 0, y: 0, priority: 99, kind: 'cluster' },
                tier: 0,
                orderIndex: 1,
            },
            {
                spec: { id: 'nbr', text: 'Focused Neighbor', x: 0, y: 0, priority: 1, kind: 'node' },
                tier: 1,
                orderIndex: 2,
            },
            {
                spec: { id: 'hub', text: 'Focused Hub', x: 0, y: 0, priority: 0, kind: 'node' },
                tier: 2,
                orderIndex: 3,
            },
        ];

        const accepted = cullScreenSpaceLabels({
            candidates,
            cssWidth: 600,
            cssHeight: 400,
            camera: makeCamera(1.61),
            baseZoom: 1.0,
            projCtx: makeSpatialProjCtx(),
            collisionPaddingPx: 8,
        });

        assert.equal(accepted[0]?.text, 'Focused Hub');
        assert.equal(accepted[0]?.tier, 2);
    });

    it('frustum-culls off-screen anchors instead of pinning them onto viewport edges', () => {
        const candidates: LabelCandidateInput[] = [
            {
                spec: { id: 'off_left', text: 'Far West', x: -80, y: 0 },
                tier: 0,
                orderIndex: 0,
            },
            {
                spec: { id: 'off_top', text: 'Far North', x: 0, y: 80 },
                tier: 0,
                orderIndex: 1,
            },
            {
                spec: { id: 'center', text: 'On Screen', x: 0, y: 0 },
                tier: 0,
                orderIndex: 2,
            },
        ];

        const accepted = cullScreenSpaceLabels({
            candidates,
            cssWidth: 500,
            cssHeight: 400,
            camera: makeCamera(1.61),
            baseZoom: 1.0,
            projCtx: makeSpatialProjCtx(),
        });

        assert.deepEqual(
            accepted.map((p) => p.text),
            ['On Screen']
        );
    });

    it('respects zoomRange relative magnification windows and culls missing non-spatial chart attributes', () => {
        const spatialCtx = makeSpatialProjCtx();
        const chartCtx: AxisProjectionContext = {
            ...spatialCtx,
            xAxis: {
                field: 'x_ncvis',
                transform: 'linear',
                domain: [-20, 20],
                range: [-1, 1],
            },
            yAxis: {
                field: 'y_ncvis',
                transform: 'linear',
                domain: [-20, 20],
                range: [-1, 1],
            },
            colOrigins: { x_ncvis: 0, y_ncvis: 0 },
        };

        const candidates: LabelCandidateInput[] = [
            {
                spec: {
                    id: 'deep_only',
                    text: 'Deep Node',
                    x: 0,
                    y: 0,
                    attributes: { x_ncvis: 0, y_ncvis: 0 },
                    zoomRange: [3.0, 20.0],
                },
                tier: 0,
                orderIndex: 0,
            },
            {
                spec: {
                    id: 'missing_attr',
                    text: 'Spatial Only Label',
                    x: 1,
                    y: 1,
                    attributes: { x_ncvis: null, y_ncvis: false },
                },
                tier: 0,
                orderIndex: 1,
            },
            {
                spec: {
                    id: 'valid_chart',
                    text: 'Morphing Cluster',
                    x: -2,
                    y: 2,
                    attributes: { x_ncvis: 4.0, y_ncvis: -3.0 },
                    zoomRange: [0.5, 4.0],
                },
                tier: 0,
                orderIndex: 2,
            },
        ];

        // At 1x fitView magnification (`zoom = 1.61`, `baseZoom = 1.0`), `deep_only` (minMag 3.0)
        // and `missing_attr` (null/boolean chart coords) are both culled!
        const atOverview = cullScreenSpaceLabels({
            candidates,
            cssWidth: 640,
            cssHeight: 480,
            camera: makeCamera(1.61),
            baseZoom: 1.0,
            projCtx: chartCtx,
            prevProjCtx: spatialCtx,
            isTransitioning: true,
            transitionT: 0.5,
        });
        assert.deepEqual(
            atOverview.map((p) => p.text),
            ['Morphing Cluster']
        );

        // Also cull during transition if `prevProjCtx` is a non-spatial chart axis lacking attributes
        const missingPrev = cullScreenSpaceLabels({
            candidates: [candidates[1]],
            cssWidth: 640,
            cssHeight: 480,
            camera: makeCamera(1.61),
            baseZoom: 1.0,
            projCtx: spatialCtx,
            prevProjCtx: chartCtx,
            isTransitioning: true,
            transitionT: 0.5,
        });
        assert.equal(missingPrev.length, 0);

        // At 5x magnification (`zoom = 1.61 * 5`), `deep_only` appears and `valid_chart` (`maxMag 4.0`) hides!
        const atDeepZoom = cullScreenSpaceLabels({
            candidates,
            cssWidth: 640,
            cssHeight: 480,
            camera: makeCamera(1.61 * 5.0),
            baseZoom: 1.0,
            projCtx: chartCtx,
        });
        assert.deepEqual(
            atDeepZoom.map((p) => p.text),
            ['Deep Node']
        );
    });

    it('prioritizes non-dimmed active filter matches over higher-priority dimmed pills', () => {
        const candidates: LabelCandidateInput[] = [
            {
                spec: {
                    id: 'dim_huge',
                    text: 'Dimmed Giant Cluster',
                    x: 0,
                    y: 0,
                    priority: 5000,
                    kind: 'cluster',
                },
                tier: 0,
                orderIndex: 0,
                dimmed: true,
            },
            {
                spec: {
                    id: 'active_match',
                    text: 'Active Matched Node',
                    x: 0,
                    y: 0,
                    priority: 12,
                    kind: 'node',
                },
                tier: 0,
                orderIndex: 1,
                dimmed: false,
            },
        ];

        const accepted = cullScreenSpaceLabels({
            candidates,
            cssWidth: 600,
            cssHeight: 400,
            camera: makeCamera(1.61),
            baseZoom: 1.0,
            projCtx: makeSpatialProjCtx(),
            maxVisible: 1,
            collisionPaddingPx: 8,
        });

        assert.deepEqual(
            accepted.map((p) => ({ text: p.text, dimmed: p.dimmed })),
            [{ text: 'Active Matched Node', dimmed: false }]
        );
    });

    it('never parses kind: "cluster" integer IDs as dataset point row_ids or hijacks them on node focus', () => {
        const fakeRenderer = {
            canvas: { parentElement: null },
            getContainerSize: () => ({ width: 640, height: 480 }),
        } as any;
        const overlay = new LabelOverlay(
            fakeRenderer,
            [
                { id: 10, kind: 'cluster', text: 'Cluster 10', x: 0, y: 0, colorHex: 0xff0000 },
                { id: 25, kind: 'node', text: 'Node 25', x: 1, y: 1, colorHex: 0x00ff00 },
            ],
            { autoFocusLabels: true }
        );
        assert.deepEqual(overlay.collectProbedRowIds(), [25n]);

        // Focusing point `row_id = 10` without `labelField` must NOT hijack `'Cluster 10'`!
        overlay.setFocusedNeighborhood(
            {
                rowId: 10,
                rowIdBigInt: 10n,
                screenX: 100,
                screenY: 100,
                dataX: 0,
                dataY: 0,
                spatialX: 0,
                spatialY: 0,
                attributes: {},
            },
            []
        );
        assert.equal((overlay as any).focusHubSpec, null);

        // When node `10` IS focused alongside overview cluster `10`, `cullScreenSpaceLabels` emits distinct pill keys
        const dualPills = cullScreenSpaceLabels({
            candidates: [
                {
                    spec: { id: 10, kind: 'node', text: 'Author Ten', x: -6, y: 0 },
                    tier: 2,
                    orderIndex: 0,
                },
                {
                    spec: { id: 10, kind: 'cluster', text: 'Cluster 10', x: 6, y: 0 },
                    tier: 0,
                    orderIndex: 1,
                },
            ],
            cssWidth: 640,
            cssHeight: 480,
            camera: makeCamera(1.61),
            baseZoom: 1.0,
            projCtx: makeSpatialProjCtx(),
        });
        assert.deepEqual(
            dualPills.map((p) => p.key),
            ['10', 'cluster:10']
        );
    });
});
