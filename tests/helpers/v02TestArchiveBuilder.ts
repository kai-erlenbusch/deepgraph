import zlib from 'node:zlib';
import {
  TimeUnit,
  columnFromArray,
  dateDay,
  float32,
  float64,
  int16,
  tableFromColumns,
  tableToIPC,
  timestamp,
  uint16,
  uint32,
  uint64,
  uint8,
} from '@uwdata/flechette';
import { zxyToTileId } from 'pmtiles';
import { V02_LANE_STEP } from '../../src/PMTilesClient.ts';

const zlibAny = zlib as any;

function writeVarint(out: number[], val: number): void {
  let v = BigInt(Math.trunc(val));
  while (v >= 0x80n) {
    out.push(Number((v & 0x7fn) | 0x80n));
    v >>= 7n;
  }
  out.push(Number(v));
}

function splitArrowIpcStream(full: Uint8Array): {
  schemaBase64: string;
  zstdBody: Uint8Array;
} {
  const dv = new DataView(full.buffer, full.byteOffset, full.byteLength);
  const metaLen = dv.getInt32(4, true);
  const schemaEnd = (8 + metaLen + 7) & ~7;
  const schemaBytes = full.subarray(0, schemaEnd);
  const bodyBytes = full.subarray(schemaEnd);
  const zstdBody: Buffer = zlibAny.zstdCompressSync(bodyBytes, {
    params: {
      [zlibAny.constants.ZSTD_c_compressionLevel]: 1,
      [zlibAny.constants.ZSTD_c_checksumFlag]: 1,
    },
  });
  return {
    schemaBase64: Buffer.from(schemaBytes).toString('base64'),
    zstdBody: new Uint8Array(zstdBody.buffer, zstdBody.byteOffset, zstdBody.byteLength),
  };
}

function encodeIpcPiece(
  cols: Record<string, any>,
  nonNull = true
): { schemaBase64: string; zstdBody: Uint8Array } {
  const tbl: any = tableFromColumns(cols);
  if (nonNull) {
    for (const f of tbl.schema.fields) {
      f.nullable = false;
    }
  }
  return splitArrowIpcStream(tableToIPC(tbl, { format: 'stream' })!);
}

function packPmtilesV3(
  maxZoom: number,
  metadata: Record<string, any>,
  rawPieces: { lane: number; tileId: number; data: Uint8Array }[]
): Buffer {
  const sorted = [...rawPieces].sort(
    (a, b) => a.lane * V02_LANE_STEP + a.tileId - (b.lane * V02_LANE_STEP + b.tileId)
  );
  let dataOffset = 0;
  const entries = sorted.map((p) => {
    const e = {
      pmTileId: p.lane * V02_LANE_STEP + p.tileId,
      offset: dataOffset,
      length: p.data.byteLength,
      data: p.data,
    };
    dataOffset += p.data.byteLength;
    return e;
  });

  const dirBytes: number[] = [];
  writeVarint(dirBytes, entries.length);
  let lastId = 0;
  for (let i = 0; i < entries.length; i++) {
    writeVarint(dirBytes, entries[i].pmTileId - lastId);
    lastId = entries[i].pmTileId;
  }
  for (let i = 0; i < entries.length; i++) {
    writeVarint(dirBytes, 1);
  }
  for (let i = 0; i < entries.length; i++) {
    writeVarint(dirBytes, entries[i].length);
  }
  for (let i = 0; i < entries.length; i++) {
    if (i > 0 && entries[i].offset === entries[i - 1].offset + entries[i - 1].length) {
      writeVarint(dirBytes, 0);
    } else {
      writeVarint(dirBytes, entries[i].offset + 1);
    }
  }

  const gzDir = zlib.gzipSync(Buffer.from(dirBytes));
  const gzMeta = zlib.gzipSync(Buffer.from(JSON.stringify(metadata), 'utf8'));

  const header = Buffer.alloc(127);
  header.write('PMTiles', 0, 'ascii');
  header.writeUInt8(3, 7);
  const rootDirOffset = 127;
  const metaOffset = rootDirOffset + gzDir.byteLength;
  const tileDataOffset = metaOffset + gzMeta.byteLength;

  header.writeBigUInt64LE(BigInt(rootDirOffset), 8);
  header.writeBigUInt64LE(BigInt(gzDir.byteLength), 16);
  header.writeBigUInt64LE(BigInt(metaOffset), 24);
  header.writeBigUInt64LE(BigInt(gzMeta.byteLength), 32);
  header.writeBigUInt64LE(0n, 40);
  header.writeBigUInt64LE(0n, 48);
  header.writeBigUInt64LE(BigInt(tileDataOffset), 56);
  header.writeBigUInt64LE(BigInt(dataOffset), 64);
  header.writeBigUInt64LE(BigInt(entries.length), 72);
  header.writeBigUInt64LE(BigInt(entries.length), 80);
  header.writeBigUInt64LE(BigInt(entries.length), 88);
  header.writeUInt8(1, 96); // clustered
  header.writeUInt8(2, 97); // internalCompression = Gzip
  header.writeUInt8(1, 98); // tileCompression = None (pieces are Zstd frames)
  header.writeUInt8(0, 99); // tileType = Unknown
  header.writeUInt8(0, 100); // minZoom
  header.writeUInt8(maxZoom, 101); // maxZoom
  header.writeInt32LE(-180000000, 102);
  header.writeInt32LE(-85000000, 106);
  header.writeInt32LE(180000000, 110);
  header.writeInt32LE(85000000, 114);
  header.writeUInt8(0, 118);

  const out = Buffer.allocUnsafe(tileDataOffset + dataOffset);
  header.copy(out, 0);
  gzDir.copy(out, rootDirOffset);
  gzMeta.copy(out, metaOffset);
  for (const e of entries) {
    Buffer.from(e.data.buffer, e.data.byteOffset, e.data.byteLength).copy(
      out,
      tileDataOffset + e.offset
    );
  }
  return out;
}

/** Deterministic 32-bit PRNG (`mulberry32`). */
function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface RawPointRow {
  rowId: bigint;
  nx: number; // [0, 1)
  ny: number; // [0, 1) from top (y_u16 normalized)
  idx: number;
}

function assignRowsToRandomQuadtree(
  rows: RawPointRow[],
  maxZoom: number,
  tileCapacity: number,
  seed: number
): Map<string, { z: number; tx: number; ty: number; tileId: number; indices: number[]; xU16: Uint16Array; yU16: Uint16Array }> {
  const rng = makeRng(seed);
  // Fisher-Yates random permutation (`priority.kind === 'random'`)
  const order = new Uint32Array(rows.length);
  for (let i = 0; i < rows.length; i++) order[i] = i;
  for (let i = rows.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = order[i];
    order[i] = order[j];
    order[j] = tmp;
  }

  const buckets = new Map<
    string,
    { z: number; tx: number; ty: number; tileId: number; rawIdx: number[]; xu: number[]; yu: number[] }
  >();

  for (let k = 0; k < order.length; k++) {
    const r = rows[order[k]];
    const nx = Math.max(0, Math.min(0.9999999, r.nx));
    const ny = Math.max(0, Math.min(0.9999999, r.ny));
    let placed = false;
    for (let z = 0; z <= maxZoom; z++) {
      const side = 1 << z;
      const tx = Math.min(side - 1, Math.floor(nx * side));
      const ty = Math.min(side - 1, Math.floor(ny * side));
      const key = `${z}/${tx}/${ty}`;
      let b = buckets.get(key);
      if (!b) {
        b = { z, tx, ty, tileId: zxyToTileId(z, tx, ty), rawIdx: [], xu: [], yu: [] };
        buckets.set(key, b);
      }
      if (z === maxZoom || b.rawIdx.length < tileCapacity) {
        const localX = nx * side - tx;
        const localY = ny * side - ty;
        b.rawIdx.push(r.idx);
        b.xu.push(Math.max(0, Math.min(65535, Math.round(localX * 65535))));
        b.yu.push(Math.max(0, Math.min(65535, Math.round(localY * 65535))));
        placed = true;
        break;
      }
    }
    if (!placed) throw new Error('Failed to place row in quadtree');
  }

  const out = new Map<
    string,
    { z: number; tx: number; ty: number; tileId: number; indices: number[]; xU16: Uint16Array; yU16: Uint16Array }
  >();
  for (const [k, b] of buckets.entries()) {
    out.set(k, {
      z: b.z,
      tx: b.tx,
      ty: b.ty,
      tileId: b.tileId,
      indices: b.rawIdx,
      xU16: Uint16Array.from(b.xu),
      yU16: Uint16Array.from(b.yu),
    });
  }
  return out;
}

/**
 * Builds a genuine multi-zoom (`Z = 0..3`) random-priority `.arrowtiles v0.2` archive for Check 1 & Check 2:
 * - `200,000` evenly spread rows on the left (`x in [0.05, 0.47]`, `y in [0.08, 0.92]`):
 *   `pair_bo = 'Blue'` (`#4e79a7`), `pair_gy = 'Green'` (`#59a14f`)
 * - `200,000` evenly spread rows on the right (`x in [0.53, 0.95]`, `y in [0.08, 0.92]`):
 *   `pair_bo = 'Orange'` (`#f28e2b`), `pair_gy = 'Yellow'` (`#edc948`)
 * - Plus a count-only `"area"` grid (`sums: []`, `cells = 32` across `Z = 0..2`) to verify pure-categorical
 *   `--area auto` count-1 `sampleGain: 'local'`!
 */
export function buildEqualRowsV02Archive(rowsPerHalf = 300_000): Buffer {
  const maxZoom = 2;
  const tileCapacity = 40_000;
  const totalRows = rowsPerHalf * 2;
  const rng = makeRng(20261229);

  const rawRows: RawPointRow[] = new Array(totalRows);
  const pairBo = new Uint8Array(totalRows);
  const pairGy = new Uint8Array(totalRows);

  for (let i = 0; i < rowsPerHalf; i++) {
    const u = rng();
    const v = rng();
    // Left half: Blue (code 0) / Green (code 2)
    rawRows[i] = {
      rowId: BigInt(i + 1),
      nx: 0.05 + 0.42 * u,
      ny: 0.08 + 0.84 * v,
      idx: i,
    };
    pairBo[i] = 0;
    pairGy[i] = 2;

    // Right half: exact mirrored coordinates -> identical spatial point density!
    // Orange (code 1) / Yellow (code 4 in default Tableau-10? Let's use custom 2-category dictionary + palette or Tableau indices!)
    const j = rowsPerHalf + i;
    rawRows[j] = {
      rowId: BigInt(j + 1),
      nx: 0.53 + 0.42 * u,
      ny: 0.08 + 0.84 * v,
      idx: j,
    };
    pairBo[j] = 1;
    pairGy[j] = 5;
  }

  // Default categorical palette in Deepgraph (Tableau 10):
  // 0: #4e79a7 (Blue: 78, 121, 167)
  // 1: #f28e2b (Orange: 242, 142, 43)
  // 2: #e15759 (Red)
  // 3: #76b7b2 (Teal)
  // 4: #59a14f (Green: 89, 161, 79)
  // 5: #edc948 (Yellow: 237, 201, 72)
  // So for pairGy we map code 4 (#59a14f Green) on left and code 5 (#edc948 Yellow) on right!
  for (let i = 0; i < rowsPerHalf; i++) {
    pairGy[i] = 4;
    pairGy[rowsPerHalf + i] = 5;
  }

  const tiles = assignRowsToRandomQuadtree(rawRows, maxZoom, tileCapacity, 777);
  const pieces: { lane: number; tileId: number; data: Uint8Array }[] = [];
  let placeSchema = '';
  let rowIdSchema = '';
  let boSchema = '';
  let gySchema = '';
  let areaGridSchema = '';

  for (const t of tiles.values()) {
    const n = t.indices.length;
    const rIds = new BigUint64Array(n);
    const boCol = new Uint8Array(n);
    const gyCol = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const idx = t.indices[i];
      rIds[i] = BigInt(idx + 1);
      boCol[i] = pairBo[idx];
      gyCol[i] = pairGy[idx];
    }

    const pIpc = encodeIpcPiece({
      x_u16: columnFromArray(t.xU16, uint16()),
      y_u16: columnFromArray(t.yU16, uint16()),
    });
    placeSchema = pIpc.schemaBase64;
    pieces.push({ lane: 0, tileId: t.tileId, data: pIpc.zstdBody });

    const rIpc = encodeIpcPiece({ row_id: columnFromArray(rIds, uint64()) });
    rowIdSchema = rIpc.schemaBase64;
    pieces.push({ lane: 1, tileId: t.tileId, data: rIpc.zstdBody });

    const boIpc = encodeIpcPiece({ pair_bo: columnFromArray(boCol, uint8()) });
    boSchema = boIpc.schemaBase64;
    pieces.push({ lane: 2, tileId: t.tileId, data: boIpc.zstdBody });

    const gyIpc = encodeIpcPiece({ pair_gy: columnFromArray(gyCol, uint8()) });
    gySchema = gyIpc.schemaBase64;
    pieces.push({ lane: 3, tileId: t.tileId, data: gyIpc.zstdBody });
  }

  // Build exact SPEC.md §7.5.3 32x32 count-only `"area"` grids across Z = 0 .. maxZoom - 1 (`sums: []`!)
  const cells = 32;
  const q = 5;
  for (let az = 0; az < maxZoom; az++) {
    const aSide = 1 << az;
    const cellMaps = new Map<number, Uint32Array>();
    for (const t of tiles.values()) {
      const e = az + q - t.z;
      const twoPowE = 2 ** e;
      const maxIn = twoPowE - 1;
      for (let i = 0; i < t.indices.length; i++) {
        const u = t.xU16[i];
        const v = t.yU16[i];
        let gx: number;
        let gy: number;
        if (e >= 0) {
          gx = t.tx * twoPowE + Math.min(maxIn, Math.floor((u * twoPowE) / 65535));
          gy = t.ty * twoPowE + Math.min(maxIn, Math.floor((v * twoPowE) / 65535));
        } else {
          const div = 1 << -e;
          gx = Math.floor(t.tx / div);
          gy = Math.floor(t.ty / div);
        }
        const ax = gx >> q;
        const ay = gy >> q;
        if (ax < 0 || ax >= aSide || ay < 0 || ay >= aSide) continue;
        const aKey = ay * aSide + ax;
        let arr = cellMaps.get(aKey);
        if (!arr) {
          arr = new Uint32Array(cells * cells);
          cellMaps.set(aKey, arr);
        }
        arr[((gy & 31) << q) | (gx & 31)] += 1;
      }
    }
    for (const [aKey, counts] of cellMaps.entries()) {
      const ax = aKey % aSide;
      const ay = Math.floor(aKey / aSide);
      const cellIdx: number[] = [];
      const cellN: number[] = [];
      for (let c = 0; c < counts.length; c++) {
        if (counts[c] > 0) {
          cellIdx.push(c);
          cellN.push(counts[c]);
        }
      }
      if (cellIdx.length === 0) continue;
      const gIpc = encodeIpcPiece({
        cell: columnFromArray(Uint16Array.from(cellIdx), uint16()),
        n: columnFromArray(Uint32Array.from(cellN), uint32()),
      });
      areaGridSchema = gIpc.schemaBase64;
      pieces.push({ lane: 4, tileId: zxyToTileId(az, ax, ay), data: gIpc.zstdBody });
    }
  }

  const metadata = {
    format: 'arrowtiles',
    version: '0.2',
    tiling: 'quadtree-2d',
    required_features: ['lanes'],
    total_rows: totalRows,
    dropped_rows: 0,
    dropped_columns: [],
    tile_capacity: tileCapacity,
    max_tile_rows: 262144,
    nominal_max_zoom: maxZoom,
    sampling: 'proportional',
    priority: { kind: 'random', seed: 777 },
    bounds: { min_x: 0.0, max_x: 100.0, min_y: 0.0, max_y: 100.0 },
    view: { preserveAspect: true },
    lanes: [
      { name: 'place', kind: 'columns', schema: placeSchema },
      { name: 'row_id', kind: 'columns', schema: rowIdSchema },
      { name: 'pair_bo', kind: 'columns', schema: boSchema },
      { name: 'pair_gy', kind: 'columns', schema: gySchema },
      { name: 'area.0', kind: 'area', schema: areaGridSchema },
    ],
    area: {
      cells,
      grids: [{ lane: 4, sums: [] }],
    },
    stats: {
      pair_bo: {
        type: 'categorical',
        categories: ['Blue', 'Orange'],
        counts: [rowsPerHalf, rowsPerHalf],
        null_count: 0,
      },
      pair_gy: {
        type: 'categorical',
        categories: ['c0', 'c1', 'c2', 'c3', 'Green', 'Yellow'],
        counts: [0, 0, 0, 0, rowsPerHalf, rowsPerHalf],
        null_count: 0,
      },
    },
  };

  return packPmtilesV3(maxZoom, metadata, pieces);
}

export interface ShopSalesTruthRows {
  nx: Float32Array;
  ny: Float32Array;
  dept: Uint8Array;
  items: Int16Array;
  /** `NaN` marks `NULL` revenue rows. */
  revenue: Float32Array;
}

export interface ShopSalesArchiveWithTruth {
  archive: Buffer;
  totalRows: number;
  revenueNonNullCount: number;
  revenueTotalSum: number;
  revenueMin: number;
  revenueMax: number;
  revenueExactP01: number;
  revenueExactP99: number;
  itemsTotalSum: number;
  itemsClamped1To9Mean: number;
  items1To3Count: number;
  items1To3RevenueSum: number;
  deptCounts: number[];
  densePatchCenters: {
    blue: { x: number; y: number };
    orange: { x: number; y: number };
    green: { x: number; y: number };
  };
  truthRows?: ShopSalesTruthRows;
}

/**
 * Builds an ordinary non-chat, non-astronomy `shop_sales.arrowtiles` v0.2 test archive (`180,000` rows, `Z = 0..3`):
 * - `department` categorical (`['Electronics', 'Home', 'Garden', 'Sports', 'Grocery']`) where:
 *   - code 0 (`Electronics` -> `#4e79a7` Blue), code 1 (`Home` -> `#f28e2b` Orange), code 4 (`Grocery` -> `#59a14f` Green)
 *     each include a high-density flagship store cluster (`c = 1.0` full coverage on `#ffffff` and `#0d1117`!)
 * - `revenue` nullable `Float32` (~8% `NULL`s, plus heavy `$8,000–$18,000` wholesale outliers ONLY when `items >= 20`)
 *   WITH stored unweighted `"area"` sums (`area.0` + `area.0.revenue`, `--area auto` style!)
 * - `items` non-nullable `Int16` (`1..30`) WITHOUT any stored `"area"` sums!
 * - `profit` `Float32` with negative values (`min < 0`)!
 * - `val_viridis` continuous numeric `[0..100]` WITH stored `"area"` sums (for smooth `sampleGain: false` Viridis dark-purple check!)
 */
export function buildShopSalesV02Archive(
  totalRows = 180_000,
  opts?: {
    maxZoom?: number;
    tileCapacity?: number;
    defaultColorField?: 'revenue';
    includeMostlyZeroColumn?: boolean;
    wholesaleOutlierRate?: number;
    retainTruthRows?: boolean;
  }
): ShopSalesArchiveWithTruth {
  const maxZoom = opts?.maxZoom ?? 3;
  const tileCapacity = opts?.tileCapacity ?? 9_000;
  const includeMostlyZero = Boolean(opts?.includeMostlyZeroColumn);
  const wholesaleThreshold = 1.0 - (opts?.wholesaleOutlierRate ?? 0.05);
  const rng = makeRng(987654321);

  const rawRows: RawPointRow[] = new Array(totalRows);
  const dept = new Uint8Array(totalRows);
  const revenue = new Array<number | null>(totalRows);
  const items = new Int16Array(totalRows);
  const profit = new Float32Array(totalRows);
  const valViridis = new Float32Array(totalRows);

  const deptCounts = [0, 0, 0, 0, 0];
  let revenueNonNullCount = 0;
  let revenueTotalSum = 0;
  let itemsTotalSum = 0;
  let itemsClamped1To9Sum = 0;
  let items1To3Count = 0;
  let items1To3RevenueSum = 0;

  const metroCenters: readonly [number, number, number][] = [
    [0.20, 0.50, 0.022],
    [0.40, 0.48, 0.026],
    [0.62, 0.51, 0.020],
    [0.82, 0.49, 0.024],
    [0.34, 0.72, 0.028],
    [0.56, 0.73, 0.025],
  ];
  const sampleGauss = (sig: number): [number, number] => {
    const rad = sig * Math.sqrt(-2.0 * Math.log(Math.max(1e-7, rng())));
    const th = 2 * Math.PI * rng();
    return [rad * Math.cos(th), rad * Math.sin(th)];
  };

  // Flagship dense cluster centers in normalized [0, 1]^2 (ny is from top; dataY = 100 * (1 - ny)):
  // Blue (code 0): nx = 0.22, ny = 0.30 -> data (22, 70)
  // Orange (code 1): nx = 0.50, ny = 0.30 -> data (50, 70)
  // Green (code 4): nx = 0.78, ny = 0.30 -> data (78, 70)
  for (let i = 0; i < totalRows; i++) {
    let nx: number;
    let ny: number;
    let dCode: number;

    if (i < totalRows * 0.1) {
      // Dense Blue flagship store + surrounding metro halo
      const [dx, dy] = sampleGauss(0.013);
      nx = 0.22 + dx;
      ny = 0.30 + dy;
      dCode = 0;
    } else if (i < totalRows * 0.2) {
      // Dense Orange flagship store + surrounding metro halo
      const [dx, dy] = sampleGauss(0.013);
      nx = 0.50 + dx;
      ny = 0.30 + dy;
      dCode = 1;
    } else if (i < totalRows * 0.3) {
      // Dense Green flagship store + surrounding metro halo
      const [dx, dy] = sampleGauss(0.013);
      nx = 0.78 + dx;
      ny = 0.30 + dy;
      dCode = 4;
    } else if (i < totalRows * 0.6) {
      // Multi-town retail clusters with natural core-to-suburb density falloff
      const uM = rng();
      const mIdx = uM < 0.26 ? 0 : uM < 0.46 ? 1 : uM < 0.64 ? 2 : uM < 0.79 ? 3 : uM < 0.91 ? 4 : 5;
      const [mx, my, mSig] = metroCenters[mIdx];
      const [dx, dy] = sampleGauss(mSig);
      nx = mx + dx;
      ny = my + dy;
      dCode = Math.floor(rng() * 5);
    } else {
      // Regional retail distribution across [0.06, 0.94] x [0.52, 0.92]
      nx = 0.06 + 0.88 * rng();
      ny = 0.52 + 0.40 * rng();
      dCode = Math.floor(rng() * 5);
    }

    nx = Math.max(0.01, Math.min(0.99, nx));
    ny = Math.max(0.01, Math.min(0.99, ny));
    rawRows[i] = { rowId: BigInt(i + 1), nx, ny, idx: i };
    dept[i] = dCode;
    deptCounts[dCode]++;

    // Left & center (nx < 0.72): smooth left-to-right gradient [0..100] (nx ~ 0.06 has val_viridis ~ 0 = dark Viridis purple!);
    // Right region (nx >= 0.74, ny >= 0.42, including dense metro_3 at data (82, 51)): 50/50 mix of 0.0 (dark purple)
    // and 100.0 (bright yellow) averaging 50.0 (true Viridis teal t = 0.50!)
    if (nx >= 0.74 && ny >= 0.42) {
      valViridis[i] = (i & 1) === 0 ? 0.0 : 100.0;
    } else {
      valViridis[i] = Math.fround(Math.max(0, Math.min(100, ((nx - 0.06) / 0.88) * 100)));
    }

    // Skewed retail basket sizes mixing 1..3 small baskets (78%), 4 & 9 medium/large baskets (17%),
    // and 20..30 wholesale bulk orders (5%) so `clamp(items, 1, 9)` averages ~2.91 across every store!
    const uBasket = rng();
    let it: number;
    if (uBasket < 0.53) {
      it = 1;
    } else if (uBasket < 0.68) {
      it = 2;
    } else if (uBasket < 0.78) {
      it = 3;
    } else if (uBasket < 0.82) {
      it = 4;
    } else if (uBasket < wholesaleThreshold) {
      it = wholesaleThreshold > 0.96 ? 5 + Math.floor(((uBasket - 0.82) / Math.max(1e-6, wholesaleThreshold - 0.82)) * 18) : 9;
    } else {
      it = 20 + Math.floor(rng() * 11); // 20..30
    }
    items[i] = it;
    itemsTotalSum += it;
    itemsClamped1To9Sum += Math.min(9, Math.max(1, it));
    if (it >= 1 && it <= 3) items1To3Count++;

    // ~8% NULL revenue; wholesale bulk orders above wholesaleThreshold have huge $8k-$18k revenue outliers!
    if (rng() < 0.08) {
      revenue[i] = null;
      profit[i] = -15.0;
    } else {
      const isWholesaleOutlier = uBasket >= wholesaleThreshold;
      let unitPrice = isWholesaleOutlier ? 400 + 200 * rng() : 12 + 25 * rng();
      if (!isWholesaleOutlier && opts?.wholesaleOutlierRate !== undefined) {
        // Realistic spatial store/metro ticket gradient when testing spatial revenue maps:
        // Electronics flagship (nx ~ 0.22, dCode=0) -> high ticket ($420..$860),
        // Home flagship (nx ~ 0.50, dCode=1) -> mid ticket ($210..$440),
        // Grocery flagship (nx ~ 0.78, dCode=4) -> everyday basket ($14..$65),
        // Regional metros -> east-to-west ticket gradient + $8k-$18k 0.4% B2B wholesale outliers!
        const spatialTier =
          dCode === 0 && ny < 0.42
            ? 610 + 190 * ((unitPrice - 12) / 25)
            : dCode === 1 && ny < 0.42
              ? 350 + 120 * ((unitPrice - 12) / 25)
              : dCode === 4 && ny < 0.42
                ? 14 + 26 * ((unitPrice - 12) / 25)
                : 15 + (1.0 - nx) * 680 * (0.45 + 0.55 * ((unitPrice - 12) / 25));
        unitPrice = spatialTier / Math.max(1, it);
      }
      const rev = Math.fround(it * unitPrice);
      revenue[i] = rev;
      revenueNonNullCount++;
      revenueTotalSum += rev;
      if (it >= 1 && it <= 3) {
        items1To3RevenueSum += rev;
      }
      profit[i] = Math.fround(rev * 0.22 - 45.0);
    }
  }

  if (includeMostlyZero) {
    // Place 450 rows (~0.25%) in a clean promo outlet at nx=0.50, ny=0.14 (above ny=0.30 stores, 0 overlapping zero rows)
    // plus 450 scattered positive rows -> strictly 900 / 180,000 = 0.5000% non-zero (`10..500`), 99.5000% strictly `0.0`!
    const nonZeroTotal = Math.max(2, Math.floor(totalRows * 0.005));
    const halfCluster = Math.floor(nonZeroTotal / 2);
    const promoStart = Math.floor(totalRows * 0.85);
    for (let k = 0; k < halfCluster; k++) {
      const ang = k * 2.39996323;
      const rad = 0.014 * Math.sqrt((k + 0.5) / halfCluster);
      rawRows[promoStart + k].nx = 0.50 + rad * Math.cos(ang);
      rawRows[promoStart + k].ny = 0.14 + rad * Math.sin(ang);
    }
  }
  const tiles = assignRowsToRandomQuadtree(rawRows, maxZoom, tileCapacity, 424242);
  let rareRebate: Float32Array | null = null;
  if (includeMostlyZero) {
    rareRebate = new Float32Array(totalRows); // 99.5% strictly 0.0
    const nonZeroTotal = Math.max(2, Math.floor(totalRows * 0.005));
    const halfCluster = Math.floor(nonZeroTotal / 2);
    const promoStart = Math.floor(totalRows * 0.85);
    for (let k = 0; k < halfCluster; k++) {
      rareRebate[promoStart + k] = Math.fround(
        460.0 + (40.0 * k) / Math.max(1, halfCluster - 1)
      );
    }
    const restCount = nonZeroTotal - halfCluster;
    const stride = Math.max(1, Math.floor(Math.floor(totalRows * 0.80) / restCount));
    for (let k = 0; k < restCount; k++) {
      const idx = Math.min(promoStart - 1, k * stride);
      rareRebate[idx] = Math.fround(10.0 + (490.0 * k) / Math.max(1, restCount - 1));
    }
  }
  const pieces: { lane: number; tileId: number; data: Uint8Array }[] = [];
  let placeSchema = '';
  let rowIdSchema = '';
  let deptSchema = '';
  let revSchema = '';
  let itemsSchema = '';
  let profitSchema = '';
  let virSchema = '';
  let rebateSchema = '';
  let areaGridSchema = '';
  let areaRevSumSchema = '';
  let areaVirSumSchema = '';

  for (const t of tiles.values()) {
    const n = t.indices.length;
    const rIds = new BigUint64Array(n);
    const dArr = new Uint8Array(n);
    const revArr = new Array<number | null>(n);
    const itArr = new Int16Array(n);
    const prArr = new Float32Array(n);
    const virArr = new Float32Array(n);
    const rebArr = rareRebate ? new Float32Array(n) : null;
    for (let i = 0; i < n; i++) {
      const idx = t.indices[i];
      rIds[i] = BigInt(idx + 1);
      dArr[i] = dept[idx];
      revArr[i] = revenue[idx];
      itArr[i] = items[idx];
      prArr[i] = profit[idx];
      virArr[i] = valViridis[idx];
      if (rebArr && rareRebate) rebArr[i] = rareRebate[idx];
    }

    const pIpc = encodeIpcPiece({
      x_u16: columnFromArray(t.xU16, uint16()),
      y_u16: columnFromArray(t.yU16, uint16()),
    });
    placeSchema = pIpc.schemaBase64;
    pieces.push({ lane: 0, tileId: t.tileId, data: pIpc.zstdBody });

    const rIpc = encodeIpcPiece({ row_id: columnFromArray(rIds, uint64()) });
    rowIdSchema = rIpc.schemaBase64;
    pieces.push({ lane: 1, tileId: t.tileId, data: rIpc.zstdBody });

    const dIpc = encodeIpcPiece({ department: columnFromArray(dArr, uint8()) });
    deptSchema = dIpc.schemaBase64;
    pieces.push({ lane: 2, tileId: t.tileId, data: dIpc.zstdBody });

    const revIpc = encodeIpcPiece({ revenue: columnFromArray(revArr, float32()) }, false);
    revSchema = revIpc.schemaBase64;
    pieces.push({ lane: 3, tileId: t.tileId, data: revIpc.zstdBody });

    const itIpc = encodeIpcPiece({ items: columnFromArray(itArr, int16()) });
    itemsSchema = itIpc.schemaBase64;
    pieces.push({ lane: 4, tileId: t.tileId, data: itIpc.zstdBody });

    const prIpc = encodeIpcPiece({ profit: columnFromArray(prArr, float32()) });
    profitSchema = prIpc.schemaBase64;
    pieces.push({ lane: 5, tileId: t.tileId, data: prIpc.zstdBody });

    const virIpc = encodeIpcPiece({ val_viridis: columnFromArray(virArr, float32()) });
    virSchema = virIpc.schemaBase64;
    pieces.push({ lane: 6, tileId: t.tileId, data: virIpc.zstdBody });

    if (rebArr) {
      const rebIpc = encodeIpcPiece({ rare_rebate: columnFromArray(rebArr, float32()) });
      rebateSchema = rebIpc.schemaBase64;
      pieces.push({ lane: 7, tileId: t.tileId, data: rebIpc.zstdBody });
    }
  }

  // Build 32x32 `"area"` grids across Z = 0 .. maxZoom - 1 with stored sums ONLY for `revenue` (with nullable n!)
  // and `val_viridis` — NO stored sums for `items`!
  const cells = 32;
  const q = 5;
  for (let az = 0; az < maxZoom; az++) {
    const aSide = 1 << az;
    const cellMap = new Map<
      number,
      { n: Uint32Array; revN: Uint32Array; revSum: Float64Array; virSum: Float64Array }
    >();
    for (const t of tiles.values()) {
      const e = az + q - t.z;
      const twoPowE = 2 ** e;
      const maxIn = twoPowE - 1;
      for (let i = 0; i < t.indices.length; i++) {
        const idx = t.indices[i];
        const u = t.xU16[i];
        const v = t.yU16[i];
        const gx = t.tx * twoPowE + Math.min(maxIn, Math.floor((u * twoPowE) / 65535));
        const gy = t.ty * twoPowE + Math.min(maxIn, Math.floor((v * twoPowE) / 65535));
        const ax = gx >> q;
        const ay = gy >> q;
        if (ax < 0 || ax >= aSide || ay < 0 || ay >= aSide) continue;
        const aKey = ay * aSide + ax;
        let entry = cellMap.get(aKey);
        if (!entry) {
          entry = {
            n: new Uint32Array(1024),
            revN: new Uint32Array(1024),
            revSum: new Float64Array(1024),
            virSum: new Float64Array(1024),
          };
          cellMap.set(aKey, entry);
        }
        const c = ((gy & 31) << q) | (gx & 31);
        entry.n[c] += 1;
        const rv = revenue[idx];
        if (rv !== null) {
          entry.revN[c] += 1;
          entry.revSum[c] += rv;
        }
        entry.virSum[c] += valViridis[idx];
      }
    }

    for (const [aKey, entry] of cellMap.entries()) {
      const ax = aKey % aSide;
      const ay = Math.floor(aKey / aSide);
      const cIdx: number[] = [];
      const cN: number[] = [];
      const rSum: number[] = [];
      const rN: number[] = [];
      const vSum: number[] = [];
      for (let c = 0; c < 1024; c++) {
        if (entry.n[c] > 0) {
          cIdx.push(c);
          cN.push(entry.n[c]);
          rSum.push(entry.revSum[c]);
          rN.push(entry.revN[c]);
          vSum.push(entry.virSum[c]);
        }
      }
      if (cIdx.length === 0) continue;
      const tid = zxyToTileId(az, ax, ay);
      const areaBaseLane = includeMostlyZero ? 8 : 7;
      const gIpc = encodeIpcPiece({
        cell: columnFromArray(Uint16Array.from(cIdx), uint16()),
        n: columnFromArray(Uint32Array.from(cN), uint32()),
      });
      areaGridSchema = gIpc.schemaBase64;
      pieces.push({ lane: areaBaseLane, tileId: tid, data: gIpc.zstdBody });

      // Nullable `revenue` sum includes `sum` + `n` (`SPEC.md §7.5.5`: `sum` first, then `n`)!
      const rsIpc = encodeIpcPiece({
        sum: columnFromArray(Float64Array.from(rSum), float64()),
        n: columnFromArray(Uint32Array.from(rN), uint32()),
      });
      areaRevSumSchema = rsIpc.schemaBase64;
      pieces.push({ lane: areaBaseLane + 1, tileId: tid, data: rsIpc.zstdBody });

      const vsIpc = encodeIpcPiece({
        sum: columnFromArray(Float64Array.from(vSum), float64()),
      });
      areaVirSumSchema = vsIpc.schemaBase64;
      pieces.push({ lane: areaBaseLane + 2, tileId: tid, data: vsIpc.zstdBody });
    }
  }

  let revMin = Infinity;
  let revMax = -Infinity;
  let prMin = Infinity;
  let prMax = -Infinity;
  const revFinite = new Float64Array(revenueNonNullCount);
  let revCursor = 0;
  for (let i = 0; i < totalRows; i++) {
    const rv = revenue[i];
    if (rv !== null) {
      if (rv < revMin) revMin = rv;
      if (rv > revMax) revMax = rv;
      revFinite[revCursor++] = rv;
    }
    if (profit[i] < prMin) prMin = profit[i];
    if (profit[i] > prMax) prMax = profit[i];
  }
  revFinite.sort();
  const evalQCont = (arr: Float64Array, p: number): number => {
    if (arr.length === 0) return 0;
    const pos = p * (arr.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(arr.length - 1, lo + 1);
    const f = pos - lo;
    return f === 0 ? arr[lo] : arr[lo] + f * (arr[hi] - arr[lo]);
  };
  const revenueExactP01 = evalQCont(revFinite, 0.01);
  const revenueExactP99 = evalQCont(revFinite, 0.99);
  const areaBaseLane = includeMostlyZero ? 8 : 7;

  const metadata = {
    format: 'arrowtiles',
    version: '0.2',
    tiling: 'quadtree-2d',
    required_features: ['lanes'],
    total_rows: totalRows,
    dropped_rows: 0,
    dropped_columns: [],
    tile_capacity: tileCapacity,
    max_tile_rows: 262144,
    nominal_max_zoom: maxZoom,
    sampling: 'proportional',
    priority: { kind: 'random', seed: 424242 },
    bounds: { min_x: 0.0, max_x: 100.0, min_y: 0.0, max_y: 100.0 },
    view:
      opts?.defaultColorField === 'revenue'
        ? {
            mode: 'Chart Mode',
            colorField: 'revenue',
            colorMin: revMin,
            colorMax: revMax,
            colorScale: 'viridis',
            sizeField: 'revenue',
            sizeMin: revMin,
            sizeMax: revMax,
            preserveAspect: true,
          }
        : { preserveAspect: true },
    lanes: [
      { name: 'place', kind: 'columns', schema: placeSchema },
      { name: 'row_id', kind: 'columns', schema: rowIdSchema },
      { name: 'department', kind: 'columns', schema: deptSchema },
      { name: 'revenue', kind: 'columns', schema: revSchema },
      { name: 'items', kind: 'columns', schema: itemsSchema },
      { name: 'profit', kind: 'columns', schema: profitSchema },
      { name: 'val_viridis', kind: 'columns', schema: virSchema },
      ...(includeMostlyZero
        ? [{ name: 'rare_rebate', kind: 'columns', schema: rebateSchema }]
        : []),
      { name: 'area.0', kind: 'area', schema: areaGridSchema },
      { name: 'area.0.revenue', kind: 'area', schema: areaRevSumSchema },
      { name: 'area.0.val_viridis', kind: 'area', schema: areaVirSumSchema },
    ],
    area: {
      cells,
      grids: [
        {
          lane: areaBaseLane,
          sums: [
            { name: 'revenue', column: 'revenue', lane: areaBaseLane + 1 },
            { name: 'val_viridis', column: 'val_viridis', lane: areaBaseLane + 2 },
          ],
        },
      ],
    },
    stats: {
      department: {
        type: 'categorical',
        categories: ['Electronics', 'Home', 'Garden', 'Sports', 'Grocery'],
        counts: deptCounts,
        null_count: 0,
      },
      revenue: {
        type: 'numeric',
        min: revMin,
        max: revMax,
        null_count: totalRows - revenueNonNullCount,
      },
      items: {
        type: 'numeric',
        min: 1,
        max: 30,
        null_count: 0,
      },
      profit: {
        type: 'numeric',
        min: prMin,
        max: prMax,
        null_count: 0,
      },
      val_viridis: {
        type: 'numeric',
        min: 0.0,
        max: 100.0,
        null_count: 0,
      },
      ...(includeMostlyZero
        ? {
            rare_rebate: {
              type: 'numeric',
              min: 0.0,
              max: 500.0,
              null_count: 0,
            },
          }
        : {}),
    },
  };

  let truthRows: ShopSalesTruthRows | undefined;
  if (opts?.retainTruthRows) {
    const qNx = new Float32Array(totalRows);
    const qNy = new Float32Array(totalRows);
    const qRev = new Float32Array(totalRows);
    for (const t of tiles.values()) {
      const invSide = 1.0 / (1 << t.z);
      for (let i = 0; i < t.indices.length; i++) {
        const idx = t.indices[i];
        qNx[idx] = (t.tx + t.xU16[i] / 65535.0) * invSide;
        qNy[idx] = (t.ty + t.yU16[i] / 65535.0) * invSide;
      }
    }
    for (let i = 0; i < totalRows; i++) {
      const rv = revenue[i];
      qRev[i] = rv === null ? Number.NaN : rv;
    }
    truthRows = {
      nx: qNx,
      ny: qNy,
      dept,
      items,
      revenue: qRev,
    };
  }

  return {
    archive: packPmtilesV3(maxZoom, metadata, pieces),
    totalRows,
    revenueNonNullCount,
    revenueTotalSum,
    revenueMin: revMin,
    revenueMax: revMax,
    revenueExactP01,
    revenueExactP99,
    itemsTotalSum,
    itemsClamped1To9Mean: itemsClamped1To9Sum / Math.max(1, totalRows),
    items1To3Count,
    items1To3RevenueSum,
    deptCounts,
    densePatchCenters: {
      blue: { x: 22.0, y: 70.0 },
      orange: { x: 50.0, y: 70.0 },
      green: { x: 78.0, y: 70.0 },
    },
    truthRows,
  };
}

/**
 * Builds a minimal `.arrowtiles v0.2` (`lanes`) archive with `--area none` (zero `"area"` lanes/metadata)
 * to verify `plot.getDensityInfo()` reports `{ kind: 'loaded_only', reason: 'no_area_summaries' }`.
 */
export function buildNoAreaV02Archive(totalRows = 512): Buffer {
  const pIpc = encodeIpcPiece({
    x_u16: columnFromArray(
      Uint16Array.from({ length: totalRows }, (_, i) => (i * 127) & 0xffff),
      uint16()
    ),
    y_u16: columnFromArray(
      Uint16Array.from({ length: totalRows }, (_, i) => (i * 251) & 0xffff),
      uint16()
    ),
  });
  const rIpc = encodeIpcPiece({
    row_id: columnFromArray(
      BigUint64Array.from({ length: totalRows }, (_, i) => BigInt(i + 1)),
      uint64()
    ),
  });
  const vIpc = encodeIpcPiece({
    score: columnFromArray(
      Float32Array.from({ length: totalRows }, (_, i) => (i % 10) * 1.0),
      float32()
    ),
  });
  const tid0 = zxyToTileId(0, 0, 0);
  const metadata = {
    format: 'arrowtiles',
    version: '0.2',
    tiling: 'quadtree-2d',
    required_features: ['lanes'],
    total_rows: totalRows,
    dropped_rows: 0,
    dropped_columns: [],
    tile_capacity: 1024,
    max_tile_rows: 262144,
    nominal_max_zoom: 0,
    sampling: 'proportional',
    priority: { kind: 'random', seed: 7 },
    bounds: { min_x: 0.0, max_x: 100.0, min_y: 0.0, max_y: 100.0 },
    view: { preserveAspect: true },
    lanes: [
      { name: 'place', kind: 'columns', schema: pIpc.schemaBase64 },
      { name: 'row_id', kind: 'columns', schema: rIpc.schemaBase64 },
      { name: 'score', kind: 'columns', schema: vIpc.schemaBase64 },
    ],
    stats: {
      score: { type: 'numeric', min: 0.0, max: 9.0, null_count: 0 },
    },
  };
  return packPmtilesV3(0, metadata, [
    { lane: 0, tileId: tid0, data: pIpc.zstdBody },
    { lane: 1, tileId: tid0, data: rIpc.zstdBody },
    { lane: 2, tileId: tid0, data: vIpc.zstdBody },
  ]);
}

/**
 * Builds a multi-tile (`Z = 0..2`) `.arrowtiles v0.1` archive (~3,000 rows) to verify
 * `plot.getDensityInfo()` reports `{ kind: 'exact', reason: 'all_rows_loaded' }` once all rows load.
 */
export function buildSmallV01Archive(totalRows = 3_000): Buffer {
  const maxZoom = 2;
  const tileCapacity = 400;
  const rng = makeRng(20261230);
  const rawRows: RawPointRow[] = new Array(totalRows);
  for (let i = 0; i < totalRows; i++) {
    rawRows[i] = {
      rowId: BigInt(i + 1),
      nx: 0.05 + 0.90 * rng(),
      ny: 0.05 + 0.90 * rng(),
      idx: i,
    };
  }
  const tiles = assignRowsToRandomQuadtree(rawRows, maxZoom, tileCapacity, 12345);
  const pieces: { lane: number; tileId: number; data: Uint8Array }[] = [];
  let arrowSchemaBase64 = '';
  for (const t of tiles.values()) {
    const n = t.indices.length;
    const ipc = encodeIpcPiece({
      row_id: columnFromArray(
        BigUint64Array.from({ length: n }, (_, k) => BigInt(t.indices[k] + 1)),
        uint64()
      ),
      x_u16: columnFromArray(t.xU16, uint16()),
      y_u16: columnFromArray(t.yU16, uint16()),
      score: columnFromArray(
        Float32Array.from({ length: n }, (_, k) => (t.indices[k] % 20) * 1.0),
        float32()
      ),
    });
    if (!arrowSchemaBase64) arrowSchemaBase64 = ipc.schemaBase64;
    pieces.push({
      lane: 0,
      tileId: zxyToTileId(t.z, t.tx, t.ty),
      data: ipc.zstdBody,
    });
  }
  const metadata = {
    format: 'arrowtiles',
    version: '0.1',
    tiling: 'quadtree-2d',
    total_rows: totalRows,
    dropped_rows: 0,
    dropped_columns: [],
    tile_capacity: tileCapacity,
    max_tile_rows: 262144,
    nominal_max_zoom: maxZoom,
    sampling: 'proportional',
    priority: { kind: 'random', seed: 12345 },
    bounds: { min_x: 0.0, max_x: 100.0, min_y: 0.0, max_y: 100.0 },
    view: { preserveAspect: true },
    arrow_schema: arrowSchemaBase64,
    stats: {
      score: { type: 'numeric', min: 0.0, max: 19.0, null_count: 0 },
    },
  };
  return packPmtilesV3(maxZoom, metadata, pieces);
}

/**
 * Builds two 300-row `.arrowtiles v0.2` "small towns" archives (`Z = 0..1`, `32x32` `"area"` counts):
 * 1. `xyOnlyArchive`: ONLY `x_u16`, `y_u16`, and `row_id` (0 payload columns) WITH `arrowtiles build_generic`'s
 *    `view: { colorField: 'x_u16', colorMin: 0, colorMax: 100, sizeField: 'x_u16' }` fallback metadata.
 * 2. `constantColsArchive`: `const_num = 250.0` (`min === max`), single-category `const_cat = 0`
 *    (`categories: ['Town']`), and all-NaN `empty_metric` (`null_count: 300`).
 */
export function buildV02SmallTownsDarkTableArchives(totalRows = 300): {
  xyOnlyArchive: Buffer;
  constantColsArchive: Buffer;
  totalRows: number;
} {
  const maxZoom = 1;
  const tileCapacity = 180;
  const cells = 32;
  const rng = makeRng(202612307);
  const rawRows: RawPointRow[] = new Array(totalRows);
  const hubs = [
    [0.25, 0.30],
    [0.52, 0.55],
    [0.76, 0.36],
  ];
  for (let i = 0; i < totalRows; i++) {
    const h = hubs[i % hubs.length];
    const ang = rng() * Math.PI * 2;
    const rad = Math.sqrt(rng()) * 0.14;
    rawRows[i] = {
      rowId: BigInt(i + 1),
      nx: Math.min(0.95, Math.max(0.05, h[0] + Math.cos(ang) * rad)),
      ny: Math.min(0.95, Math.max(0.05, h[1] + Math.sin(ang) * rad)),
      idx: i,
    };
  }
  const tiles = assignRowsToRandomQuadtree(rawRows, maxZoom, tileCapacity, 777);

  // `0/0/0` all-rows `32x32` sparse area count grid (`{ cell: uint16, n: uint32 }`)
  const rootCounts = new Uint32Array(cells * cells);
  for (let i = 0; i < totalRows; i++) {
    const ux = Math.min(65535, Math.max(0, Math.round(rawRows[i].nx * 65535)));
    const uy = Math.min(65535, Math.max(0, Math.round(rawRows[i].ny * 65535)));
    const cx = Math.min(cells - 1, Math.floor((ux * cells) / 65535));
    const cy = Math.min(cells - 1, Math.floor((uy * cells) / 65535));
    rootCounts[cy * cells + cx]++;
  }
  const cIdx: number[] = [];
  const cN: number[] = [];
  for (let c = 0; c < rootCounts.length; c++) {
    if (rootCounts[c] > 0) {
      cIdx.push(c);
      cN.push(rootCounts[c]);
    }
  }
  const areaGridIpc = encodeIpcPiece({
    cell: columnFromArray(Uint16Array.from(cIdx), uint16()),
    n: columnFromArray(Uint32Array.from(cN), uint32()),
  });

  const xyPieces: { lane: number; tileId: number; data: Uint8Array }[] = [];
  const constPieces: { lane: number; tileId: number; data: Uint8Array }[] = [];
  const embedModelPieces: { lane: number; tileId: number; data: Uint8Array }[] = [];
  let placeSchema = '';
  let rowIdSchema = '';
  let constNumSchema = '';
  let constCatSchema = '';
  let emptyNumSchema = '';
  let modelCatSchema = '';
  let model0Count = 0;
  let model1Count = 0;

  for (const t of tiles.values()) {
    const n = t.indices.length;
    const tid = zxyToTileId(t.z, t.tx, t.ty);
    const pIpc = encodeIpcPiece({
      x_u16: columnFromArray(t.xU16, uint16()),
      y_u16: columnFromArray(t.yU16, uint16()),
    });
    const rIpc = encodeIpcPiece({
      row_id: columnFromArray(
        BigUint64Array.from({ length: n }, (_, k) => BigInt(t.indices[k] + 1)),
        uint64()
      ),
    });
    const cnIpc = encodeIpcPiece({
      const_num: columnFromArray(new Float32Array(n).fill(250.0), float32()),
    });
    const ccIpc = encodeIpcPiece({
      const_cat: columnFromArray(new Uint8Array(n).fill(0), uint8()),
    });
    const enIpc = encodeIpcPiece(
      {
        empty_metric: columnFromArray(new Float32Array(n).fill(Number.NaN), float32()),
      },
      false
    );
    const modelCodes = Uint8Array.from({ length: n }, (_, k) => {
      const code = t.indices[k] % 2;
      if (code === 0) model0Count++;
      else model1Count++;
      return code;
    });
    const mcIpc = encodeIpcPiece({
      model: columnFromArray(modelCodes, uint8()),
    });
    if (!placeSchema) {
      placeSchema = pIpc.schemaBase64;
      rowIdSchema = rIpc.schemaBase64;
      constNumSchema = cnIpc.schemaBase64;
      constCatSchema = ccIpc.schemaBase64;
      emptyNumSchema = enIpc.schemaBase64;
      modelCatSchema = mcIpc.schemaBase64;
    }
    xyPieces.push({ lane: 0, tileId: tid, data: pIpc.zstdBody });
    xyPieces.push({ lane: 1, tileId: tid, data: rIpc.zstdBody });

    constPieces.push({ lane: 0, tileId: tid, data: pIpc.zstdBody });
    constPieces.push({ lane: 1, tileId: tid, data: rIpc.zstdBody });
    constPieces.push({ lane: 2, tileId: tid, data: cnIpc.zstdBody });
    constPieces.push({ lane: 3, tileId: tid, data: ccIpc.zstdBody });
    constPieces.push({ lane: 4, tileId: tid, data: enIpc.zstdBody });

    embedModelPieces.push({ lane: 0, tileId: tid, data: pIpc.zstdBody });
    embedModelPieces.push({ lane: 1, tileId: tid, data: rIpc.zstdBody });
    embedModelPieces.push({ lane: 2, tileId: tid, data: mcIpc.zstdBody });
  }

  const tid0 = zxyToTileId(0, 0, 0);
  xyPieces.push({ lane: 2, tileId: tid0, data: areaGridIpc.zstdBody });
  constPieces.push({ lane: 5, tileId: tid0, data: areaGridIpc.zstdBody });
  embedModelPieces.push({ lane: 3, tileId: tid0, data: areaGridIpc.zstdBody });

  const baseMeta = {
    format: 'arrowtiles',
    version: '0.2',
    tiling: 'quadtree-2d',
    required_features: ['lanes'],
    total_rows: totalRows,
    dropped_rows: 0,
    dropped_columns: [],
    tile_capacity: tileCapacity,
    max_tile_rows: 262144,
    nominal_max_zoom: maxZoom,
    sampling: 'proportional',
    priority: { kind: 'random', seed: 777 },
    bounds: { min_x: -94.0, max_x: -90.0, min_y: 40.5, max_y: 43.5 },
  };

  const xyOnlyMeta = {
    ...baseMeta,
    // Exact `arrowtiles build_generic` fallback view when `payload_cols` is empty:
    view: {
      mode: 'Chart Mode',
      colorField: 'x_u16',
      colorMin: 0.0,
      colorMax: 100.0,
      sizeField: 'x_u16',
      sizeMin: 0.0,
      sizeMax: 100.0,
      colorScale: 'viridis',
      preserveAspect: true,
    },
    lanes: [
      { name: 'place', kind: 'columns', schema: placeSchema },
      { name: 'row_id', kind: 'columns', schema: rowIdSchema },
      { name: 'area.0', kind: 'area', schema: areaGridIpc.schemaBase64 },
    ],
    area: {
      cells,
      grids: [{ lane: 2, sums: [] }],
    },
    stats: {},
  };

  const constantColsMeta = {
    ...baseMeta,
    view: {
      mode: 'Chart Mode',
      colorField: 'const_num',
      colorMin: 250.0,
      colorMax: 250.0,
      sizeField: 'const_num',
      sizeMin: 250.0,
      sizeMax: 250.0,
      colorScale: 'viridis',
      preserveAspect: true,
    },
    lanes: [
      { name: 'place', kind: 'columns', schema: placeSchema },
      { name: 'row_id', kind: 'columns', schema: rowIdSchema },
      { name: 'const_num', kind: 'columns', schema: constNumSchema },
      { name: 'const_cat', kind: 'columns', schema: constCatSchema },
      { name: 'empty_metric', kind: 'columns', schema: emptyNumSchema },
      { name: 'area.0', kind: 'area', schema: areaGridIpc.schemaBase64 },
    ],
    area: {
      cells,
      grids: [{ lane: 5, sums: [] }],
    },
    stats: {
      const_num: { type: 'numeric', min: 250.0, max: 250.0, null_count: 0 },
      const_cat: {
        type: 'categorical',
        categories: ['Town'],
        counts: [totalRows],
        null_count: 0,
      },
    },
  };

  const embedModelMeta = {
    ...baseMeta,
    view: {
      mode: 'Chart Mode',
      colorField: 'model',
      colorScale: 'viridis',
      preserveAspect: true,
    },
    lanes: [
      { name: 'place', kind: 'columns', schema: placeSchema },
      { name: 'row_id', kind: 'columns', schema: rowIdSchema },
      { name: 'model', kind: 'columns', schema: modelCatSchema },
      { name: 'area.0', kind: 'area', schema: areaGridIpc.schemaBase64 },
    ],
    area: {
      cells,
      grids: [{ lane: 3, sums: [] }],
    },
    stats: {
      model: {
        type: 'categorical',
        categories: ['gpt-4', 'claude-3'],
        counts: [model0Count, model1Count],
        null_count: 0,
      },
    },
  };

  return {
    xyOnlyArchive: packPmtilesV3(maxZoom, xyOnlyMeta, xyPieces),
    constantColsArchive: packPmtilesV3(maxZoom, constantColsMeta, constPieces),
    embedModelArchive: packPmtilesV3(maxZoom, embedModelMeta, embedModelPieces),
    totalRows,
  };
}

export interface RegionalCitiesArchiveWithTruth {
  archive: Buffer;
  totalRows: number;
  nx: Float32Array;
  ny: Float32Array;
  region: Uint8Array;
  residents: Float32Array;
  households: Int16Array;
}

/**
 * Builds an ordinary non-astronomy, non-chat `regional_cities.arrowtiles` v0.2 archive (`120,000` rows, `Z = 0..3`):
 * - 8 multi-scale city cores + suburban rings + rural towns across `[0..100] x [0..100]`
 * - `region` categorical (`['North', 'South', 'East', 'West']`)
 * - `residents` `Float32` WITH stored `32x32` `"area"` sums (`area.0` + `area.0.residents`)
 * - `households` `Int16` (`1..18`) WITHOUT stored `"area"` sums (exercises `sampleGain: 'local'` estimate path)
 */
export function buildRegionalCitiesV02Archive(
  totalRows = 120_000,
  tileCapacity = 6_000
): RegionalCitiesArchiveWithTruth {
  const maxZoom = 3;
  const cells = 32;
  const q = 5;
  const rng = makeRng(202612309);

  const cityHubs: readonly [number, number, number, number][] = [
    [0.24, 0.28, 0.018, 0],
    [0.68, 0.24, 0.021, 0],
    [0.32, 0.72, 0.022, 1],
    [0.74, 0.69, 0.019, 1],
    [0.81, 0.46, 0.017, 2],
    [0.58, 0.49, 0.024, 2],
    [0.19, 0.54, 0.020, 3],
    [0.44, 0.36, 0.025, 3],
  ];
  const sampleGauss = (sig: number): [number, number] => {
    const rad = sig * Math.sqrt(-2.0 * Math.log(Math.max(1e-7, rng())));
    const th = 2 * Math.PI * rng();
    return [rad * Math.cos(th), rad * Math.sin(th)];
  };

  const rawRows: RawPointRow[] = new Array(totalRows);
  const region = new Uint8Array(totalRows);
  const regionCounts = [0, 0, 0, 0];
  const residents = new Float32Array(totalRows);
  const households = new Int16Array(totalRows);
  let resMin = Infinity;
  let resMax = -Infinity;

  for (let i = 0; i < totalRows; i++) {
    let nx: number;
    let ny: number;
    let reg: number;
    if (i < totalRows * 0.72) {
      const [hx, hy, hSig, hReg] = cityHubs[i % cityHubs.length];
      const [dx, dy] = sampleGauss(rng() < 0.55 ? hSig : hSig * 2.3);
      nx = hx + dx;
      ny = hy + dy;
      reg = rng() < 0.85 ? hReg : Math.floor(rng() * 4);
    } else {
      nx = 0.06 + 0.88 * rng();
      ny = 0.06 + 0.88 * rng();
      reg = (ny < 0.5 ? 0 : 1) + (nx >= 0.5 && rng() < 0.5 ? 2 : 0);
      reg = Math.min(3, reg);
    }
    nx = Math.max(0.02, Math.min(0.98, nx));
    ny = Math.max(0.02, Math.min(0.98, ny));
    rawRows[i] = { rowId: BigInt(i + 1), nx, ny, idx: i };
    region[i] = reg;
    regionCounts[reg]++;

    const hh = 1 + Math.min(17, Math.floor(-2.8 * Math.log(Math.max(1e-5, rng()))));
    households[i] = hh;
    const res = Math.fround(hh * (1.8 + 1.9 * rng()));
    residents[i] = res;
    if (res < resMin) resMin = res;
    if (res > resMax) resMax = res;
  }

  const tiles = assignRowsToRandomQuadtree(rawRows, maxZoom, tileCapacity, 314159);
  const pieces: { lane: number; tileId: number; data: Uint8Array }[] = [];
  let placeSchema = '';
  let rowIdSchema = '';
  let regSchema = '';
  let resSchema = '';
  let hhSchema = '';
  let areaGridSchema = '';
  let areaResSchema = '';

  const qNx = new Float32Array(totalRows);
  const qNy = new Float32Array(totalRows);

  for (const t of tiles.values()) {
    const n = t.indices.length;
    const invSide = 1.0 / (1 << t.z);
    const rIds = new BigUint64Array(n);
    const regArr = new Uint8Array(n);
    const resArr = new Float32Array(n);
    const hhArr = new Int16Array(n);
    for (let i = 0; i < n; i++) {
      const idx = t.indices[i];
      qNx[idx] = (t.tx + t.xU16[i] / 65535.0) * invSide;
      qNy[idx] = (t.ty + t.yU16[i] / 65535.0) * invSide;
      rIds[i] = BigInt(idx + 1);
      regArr[i] = region[idx];
      resArr[i] = residents[idx];
      hhArr[i] = households[idx];
    }

    const pIpc = encodeIpcPiece({
      x_u16: columnFromArray(t.xU16, uint16()),
      y_u16: columnFromArray(t.yU16, uint16()),
    });
    placeSchema = pIpc.schemaBase64;
    pieces.push({ lane: 0, tileId: t.tileId, data: pIpc.zstdBody });

    const rIpc = encodeIpcPiece({ row_id: columnFromArray(rIds, uint64()) });
    rowIdSchema = rIpc.schemaBase64;
    pieces.push({ lane: 1, tileId: t.tileId, data: rIpc.zstdBody });

    const regIpc = encodeIpcPiece({ region: columnFromArray(regArr, uint8()) });
    regSchema = regIpc.schemaBase64;
    pieces.push({ lane: 2, tileId: t.tileId, data: regIpc.zstdBody });

    const resIpc = encodeIpcPiece({ residents: columnFromArray(resArr, float32()) });
    resSchema = resIpc.schemaBase64;
    pieces.push({ lane: 3, tileId: t.tileId, data: resIpc.zstdBody });

    const hhIpc = encodeIpcPiece({ households: columnFromArray(hhArr, int16()) });
    hhSchema = hhIpc.schemaBase64;
    pieces.push({ lane: 4, tileId: t.tileId, data: hhIpc.zstdBody });
  }

  for (let az = 0; az < maxZoom; az++) {
    const aSide = 1 << az;
    const cellMap = new Map<number, { n: Uint32Array; resSum: Float64Array }>();
    for (const t of tiles.values()) {
      const e = az + q - t.z;
      const twoPowE = 2 ** e;
      const maxIn = twoPowE - 1;
      for (let i = 0; i < t.indices.length; i++) {
        const idx = t.indices[i];
        const gx = t.tx * twoPowE + Math.min(maxIn, Math.floor((t.xU16[i] * twoPowE) / 65535));
        const gy = t.ty * twoPowE + Math.min(maxIn, Math.floor((t.yU16[i] * twoPowE) / 65535));
        const ax = gx >> q;
        const ay = gy >> q;
        if (ax < 0 || ax >= aSide || ay < 0 || ay >= aSide) continue;
        const aKey = ay * aSide + ax;
        let entry = cellMap.get(aKey);
        if (!entry) {
          entry = { n: new Uint32Array(1024), resSum: new Float64Array(1024) };
          cellMap.set(aKey, entry);
        }
        const c = ((gy & 31) << q) | (gx & 31);
        entry.n[c] += 1;
        entry.resSum[c] += residents[idx];
      }
    }
    for (const [aKey, entry] of cellMap.entries()) {
      const ax = aKey % aSide;
      const ay = Math.floor(aKey / aSide);
      const cIdx: number[] = [];
      const cN: number[] = [];
      const rSum: number[] = [];
      for (let c = 0; c < 1024; c++) {
        if (entry.n[c] > 0) {
          cIdx.push(c);
          cN.push(entry.n[c]);
          rSum.push(entry.resSum[c]);
        }
      }
      if (cIdx.length === 0) continue;
      const tid = zxyToTileId(az, ax, ay);
      const gIpc = encodeIpcPiece({
        cell: columnFromArray(Uint16Array.from(cIdx), uint16()),
        n: columnFromArray(Uint32Array.from(cN), uint32()),
      });
      areaGridSchema = gIpc.schemaBase64;
      pieces.push({ lane: 5, tileId: tid, data: gIpc.zstdBody });

      const sIpc = encodeIpcPiece({
        sum: columnFromArray(Float64Array.from(rSum), float64()),
      });
      areaResSchema = sIpc.schemaBase64;
      pieces.push({ lane: 6, tileId: tid, data: sIpc.zstdBody });
    }
  }

  const metadata = {
    format: 'arrowtiles',
    version: '0.2',
    tiling: 'quadtree-2d',
    required_features: ['lanes'],
    total_rows: totalRows,
    dropped_rows: 0,
    dropped_columns: [],
    tile_capacity: tileCapacity,
    max_tile_rows: 262144,
    nominal_max_zoom: maxZoom,
    sampling: 'proportional',
    priority: { kind: 'random', seed: 314159 },
    bounds: { min_x: 0.0, max_x: 100.0, min_y: 0.0, max_y: 100.0 },
    view: { preserveAspect: true },
    lanes: [
      { name: 'place', kind: 'columns', schema: placeSchema },
      { name: 'row_id', kind: 'columns', schema: rowIdSchema },
      { name: 'region', kind: 'columns', schema: regSchema },
      { name: 'residents', kind: 'columns', schema: resSchema },
      { name: 'households', kind: 'columns', schema: hhSchema },
      { name: 'area.0', kind: 'area', schema: areaGridSchema },
      { name: 'area.0.residents', kind: 'area', schema: areaResSchema },
    ],
    area: {
      cells,
      grids: [
        {
          lane: 5,
          sums: [{ name: 'residents', column: 'residents', lane: 6 }],
        },
      ],
    },
    stats: {
      region: {
        type: 'categorical',
        categories: ['North', 'South', 'East', 'West'],
        counts: regionCounts,
        null_count: 0,
      },
      residents: {
        type: 'numeric',
        min: resMin,
        max: resMax,
        null_count: 0,
      },
      households: {
        type: 'numeric',
        min: 1,
        max: 18,
        null_count: 0,
      },
    },
  };

  return {
    archive: packPmtilesV3(maxZoom, metadata, pieces),
    totalRows,
    nx: qNx,
    ny: qNy,
    region,
    residents,
    households,
  };
}

/**
 * Builds a `v0.2` random-priority archive with real Arrow `Date32` (`order_date`),
 * `Timestamp(MICROSECOND)` (`event_ts` intra-2-day & `logged_at` multi-year),
 * `~0.00001`-scale `Float32` (`trace_conc`), and `<1e-12`-scale `Float64` (`femto_signal`)
 * lanes plus `32x32` `"area"` counts.
 */
export function buildTemporalAndSmallNumbersV02Archive(totalRows = 2400): Buffer {
  const maxZoom = 1;
  const cells = 32;
  const topRows = 1000;

  let s = 0x51a7beef >>> 0;
  const rand = (): number => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };

  const DAY_MS = 86_400_000;
  const d2019 = Date.UTC(2019, 5, 1); // 2019-06-01 outlier min
  const d2020 = Date.UTC(2020, 0, 1); // 2020-01-01 core start
  const d2024 = Date.UTC(2024, 8, 15); // 2024-09-15 outlier max
  const tsStart = Date.UTC(2020, 0, 1, 0, 0, 0);
  const tsCoreLo = Date.UTC(2020, 0, 1, 4, 0, 0); // 1577851200000
  const tsCoreHi = Date.UTC(2020, 0, 2, 16, 30, 0);
  const tsEnd = Date.UTC(2020, 0, 2, 22, 0, 0);

  const xU16 = new Uint16Array(totalRows);
  const yU16 = new Uint16Array(totalRows);
  const orderDate = new Array<number>(totalRows);
  const eventTs = new Array<number>(totalRows);
  const loggedAt = new Array<number>(totalRows);
  const traceConc = new Float32Array(totalRows);
  const femtoSignal = new Float64Array(totalRows);

  let minDate = Infinity,
    maxDate = -Infinity;
  let minEv = Infinity,
    maxEv = -Infinity;
  let minLog = Infinity,
    maxLog = -Infinity;
  let minTrace = Infinity,
    maxTrace = -Infinity;
  let minFemto = Infinity,
    maxFemto = -Infinity;

  for (let i = 0; i < totalRows; i++) {
    const ux = Math.min(65535, Math.max(0, Math.round((0.06 + 0.88 * rand()) * 65535)));
    const uy = Math.min(65535, Math.max(0, Math.round((0.08 + 0.84 * rand()) * 65535)));
    xU16[i] = ux;
    yU16[i] = uy;
    const xFrac = ux / 65535;
    const u = (i % 200) / 199; // stratified per-200 block so top tile & full table share 1%..99% profile

    let od: number;
    let ev: number;
    let lg: number;
    let tr: number;
    let fm: number;
    if (i % 200 === 0) {
      od = d2019;
      ev = tsStart;
      lg = d2019 + 15 * 60_000;
      tr = 0.0000004;
      fm = 1e-14;
    } else if (i % 200 === 199) {
      od = d2024;
      ev = tsEnd;
      lg = d2024 + 9 * 3_600_000;
      tr = 0.00018;
      fm = 6e-11;
    } else {
      const dayIdx = Math.floor(u * 1460); // 2020-01-01 .. 2023-12-30
      od = d2020 + dayIdx * DAY_MS;
      ev = Math.round((tsCoreLo + u * (tsCoreHi - tsCoreLo)) / 60_000) * 60_000;
      lg = d2020 + Math.round(u * 1350 * DAY_MS);
      // Spatial left->right gradient around 0.00001 (`2e-6` .. `2.8e-5`) so canvas shows Viridis ramp!
      tr = 0.000002 + xFrac * 0.000026;
      fm = 1e-13 + xFrac * 8.9e-12;
    }
    orderDate[i] = od;
    eventTs[i] = ev;
    loggedAt[i] = lg;
    traceConc[i] = tr;
    femtoSignal[i] = fm;
    const tr32 = traceConc[i];
    if (od < minDate) minDate = od;
    if (od > maxDate) maxDate = od;
    if (ev < minEv) minEv = ev;
    if (ev > maxEv) maxEv = ev;
    if (lg < minLog) minLog = lg;
    if (lg > maxLog) maxLog = lg;
    if (tr32 < minTrace) minTrace = tr32;
    if (tr32 > maxTrace) maxTrace = tr32;
    if (fm < minFemto) minFemto = fm;
    if (fm > maxFemto) maxFemto = fm;
  }

  const areaCounts = new Uint32Array(cells * cells);
  for (let i = 0; i < totalRows; i++) {
    const cx = Math.min(cells - 1, Math.floor((xU16[i] * cells) / 65535));
    const cy = Math.min(cells - 1, Math.floor((yU16[i] * cells) / 65535));
    areaCounts[cy * cells + cx] += 1;
  }

  const tileBuckets: { z: number; tx: number; ty: number; rows: number[] }[] = [
    { z: 0, tx: 0, ty: 0, rows: [] },
    { z: 1, tx: 0, ty: 0, rows: [] },
    { z: 1, tx: 1, ty: 0, rows: [] },
    { z: 1, tx: 0, ty: 1, rows: [] },
    { z: 1, tx: 1, ty: 1, rows: [] },
  ];
  for (let i = 0; i < totalRows; i++) {
    if (i < topRows) {
      tileBuckets[0].rows.push(i);
    } else {
      const qx = xU16[i] >= 32768 ? 1 : 0;
      const qy = yU16[i] >= 32768 ? 1 : 0;
      tileBuckets[1 + qy * 2 + qx].rows.push(i);
    }
  }

  let placeSchema = '';
  let rowIdSchema = '';
  let dateSchema = '';
  let evSchema = '';
  let logSchema = '';
  let traceSchema = '';
  let femtoSchema = '';
  const pieces: { lane: number; tileId: number; data: Uint8Array }[] = [];

  for (const b of tileBuckets) {
    const n = b.rows.length;
    if (n === 0) continue;
    const tid = zxyToTileId(b.z, b.tx, b.ty);
    const lx = new Uint16Array(n);
    const ly = new Uint16Array(n);
    const rid = new BigUint64Array(n);
    const cDate = new Array<number>(n);
    const cEv = new Array<number>(n);
    const cLog = new Array<number>(n);
    const cTr = new Float32Array(n);
    const cFm = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      const r = b.rows[k];
      if (b.z === 0) {
        lx[k] = xU16[r];
        ly[k] = yU16[r];
      } else {
        const subX = (xU16[r] / 65535) * 2 - b.tx;
        const subY = (yU16[r] / 65535) * 2 - b.ty;
        lx[k] = Math.min(65535, Math.max(0, Math.round(subX * 65535)));
        ly[k] = Math.min(65535, Math.max(0, Math.round(subY * 65535)));
      }
      rid[k] = BigInt(r);
      cDate[k] = orderDate[r];
      cEv[k] = eventTs[r];
      cLog[k] = loggedAt[r];
      cTr[k] = traceConc[r];
      cFm[k] = femtoSignal[r];
    }

    const pIpc = encodeIpcPiece({
      x_u16: columnFromArray(lx, uint16()),
      y_u16: columnFromArray(ly, uint16()),
    });
    const rIpc = encodeIpcPiece({ row_id: columnFromArray(rid, uint64()) });
    const dIpc = encodeIpcPiece({ order_date: columnFromArray(cDate, dateDay()) });
    const eIpc = encodeIpcPiece({
      event_ts: columnFromArray(cEv, timestamp(TimeUnit.MICROSECOND)),
    });
    const lIpc = encodeIpcPiece({
      logged_at: columnFromArray(cLog, timestamp(TimeUnit.MICROSECOND)),
    });
    const tIpc = encodeIpcPiece({ trace_conc: columnFromArray(cTr, float32()) });
    const fIpc = encodeIpcPiece({ femto_signal: columnFromArray(cFm, float64()) });

    placeSchema = pIpc.schemaBase64;
    rowIdSchema = rIpc.schemaBase64;
    dateSchema = dIpc.schemaBase64;
    evSchema = eIpc.schemaBase64;
    logSchema = lIpc.schemaBase64;
    traceSchema = tIpc.schemaBase64;
    femtoSchema = fIpc.schemaBase64;

    pieces.push({ lane: 0, tileId: tid, data: pIpc.zstdBody });
    pieces.push({ lane: 1, tileId: tid, data: rIpc.zstdBody });
    pieces.push({ lane: 2, tileId: tid, data: dIpc.zstdBody });
    pieces.push({ lane: 3, tileId: tid, data: eIpc.zstdBody });
    pieces.push({ lane: 4, tileId: tid, data: lIpc.zstdBody });
    pieces.push({ lane: 5, tileId: tid, data: tIpc.zstdBody });
    pieces.push({ lane: 6, tileId: tid, data: fIpc.zstdBody });
  }

  const cIdx: number[] = [];
  const cN: number[] = [];
  for (let c = 0; c < cells * cells; c++) {
    if (areaCounts[c] > 0) {
      cIdx.push(c);
      cN.push(areaCounts[c]);
    }
  }
  const areaIpc = encodeIpcPiece({
    cell: columnFromArray(Uint16Array.from(cIdx), uint16()),
    n: columnFromArray(Uint32Array.from(cN), uint32()),
  });
  pieces.push({ lane: 7, tileId: 0, data: areaIpc.zstdBody });

  const metadata = {
    format: 'arrowtiles',
    version: '0.2',
    tiling: 'quadtree-2d',
    required_features: ['lanes'],
    total_rows: totalRows,
    dropped_rows: 0,
    dropped_columns: [],
    tile_capacity: topRows,
    max_tile_rows: 262144,
    nominal_max_zoom: maxZoom,
    sampling: 'proportional',
    priority: { kind: 'random', seed: 42 },
    bounds: { min_x: 0.0, max_x: 1.0, min_y: 0.0, max_y: 1.0 },
    view: { preserveAspect: true },
    lanes: [
      { name: 'place', kind: 'columns', schema: placeSchema },
      { name: 'row_id', kind: 'columns', schema: rowIdSchema },
      { name: 'order_date', kind: 'columns', schema: dateSchema },
      { name: 'event_ts', kind: 'columns', schema: evSchema },
      { name: 'logged_at', kind: 'columns', schema: logSchema },
      { name: 'trace_conc', kind: 'columns', schema: traceSchema },
      { name: 'femto_signal', kind: 'columns', schema: femtoSchema },
      { name: 'area.0', kind: 'area', schema: areaIpc.schemaBase64 },
    ],
    area: {
      cells,
      grids: [{ lane: 7, sums: [] }],
    },
    stats: {
      order_date: { type: 'numeric', min: minDate, max: maxDate, null_count: 0 },
      event_ts: { type: 'numeric', min: minEv, max: maxEv, null_count: 0 },
      logged_at: { type: 'numeric', min: minLog, max: maxLog, null_count: 0 },
      trace_conc: { type: 'numeric', min: minTrace, max: maxTrace, null_count: 0 },
      femto_signal: { type: 'numeric', min: minFemto, max: maxFemto, null_count: 0 },
    },
  };

  return packPmtilesV3(maxZoom, metadata, pieces);
}
