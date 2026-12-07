import {
  AlgorithmId,
  AlgorithmParams,
  AlgorithmRunResult,
  AutoKAlgorithmSummary,
  AutoKBenchmarkResult,
  AutoKEntry,
  ColumnSummaryStat,
  DataRow,
  DatasetInfo,
  DbscanGridEntry,
  DbscanOptimizationResult,
  DendrogramLayout,
  DendrogramMerge,
  DendrogramSegment,
  DistanceMetric,
  OutlierStrategy,
  PreprocessingConfig,
  ProcessedDataset,
} from '../types/clustering';

function createRng(seed: number) {
  let s = (seed || 42) >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function sqDist(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return sum;
}

function calcDistance(a: number[], b: number[], metric: DistanceMetric = 'euclidean'): number {
  if (metric === 'manhattan') {
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
    return sum;
  }
  if (metric === 'cosine') {
    let dot = 0;
    let na = 0;
    let nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    const denom = Math.sqrt(na) * Math.sqrt(nb);
    return denom > 1e-12 ? Math.max(0, 1 - dot / denom) : 1;
  }
  return Math.sqrt(sqDist(a, b));
}

function computeMatrixStats(names: string[], matrix: number[][]): ColumnSummaryStat[] {
  const n = matrix.length;
  return names.map((name, j) => {
    const vals: number[] = [];
    for (let i = 0; i < n; i++) {
      const v = matrix[i]?.[j];
      if (typeof v === 'number' && Number.isFinite(v)) vals.push(v);
    }
    if (vals.length === 0) {
      return { name, count: 0, mean: null, std: null, min: null, max: null };
    }
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const variance = vals.reduce((a, b) => a + (b - mean) ** 2, 0) / vals.length;
    return {
      name,
      count: vals.length,
      mean: Number(mean.toFixed(3)),
      std: Number(Math.sqrt(variance).toFixed(3)),
      min: Number(Math.min(...vals).toFixed(3)),
      max: Number(Math.max(...vals).toFixed(3)),
    };
  });
}

function quantileSorted(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

export function filterOutlierIndices(
  rows: DataRow[],
  numericColNames: string[],
  strategy: OutlierStrategy | undefined
): boolean[] {
  const n = rows.length;
  const keep = new Array<boolean>(n).fill(true);
  if (!strategy || strategy === 'none' || n < 6 || numericColNames.length === 0) {
    return keep;
  }

  for (const colName of numericColNames) {
    const vals: number[] = [];
    for (let i = 0; i < n; i++) {
      const v = rows[i][colName];
      if (typeof v === 'number' && Number.isFinite(v)) vals.push(v);
    }
    if (vals.length < 6) continue;

    let lo = -Infinity;
    let hi = Infinity;
    if (strategy === 'iqr') {
      vals.sort((a, b) => a - b);
      const q1 = quantileSorted(vals, 0.25);
      const q3 = quantileSorted(vals, 0.75);
      const iqr = q3 - q1;
      if (iqr <= 1e-12) continue;
      lo = q1 - 1.5 * iqr;
      hi = q3 + 1.5 * iqr;
    } else {
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      const std = Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / vals.length);
      if (std <= 1e-12) continue;
      lo = mean - 3.0 * std;
      hi = mean + 3.0 * std;
    }

    for (let i = 0; i < n; i++) {
      if (!keep[i]) continue;
      const v = rows[i][colName];
      if (typeof v === 'number' && Number.isFinite(v) && (v < lo || v > hi)) {
        keep[i] = false;
      }
    }
  }

  // Guard: keep original rows if filtering would leave too few records for clustering/splits
  const keptCount = keep.reduce((acc, ok) => acc + (ok ? 1 : 0), 0);
  if (keptCount < Math.max(4, Math.min(8, Math.floor(n * 0.1)))) {
    return new Array<boolean>(n).fill(true);
  }
  return keep;
}

export function preprocessDataset(
  dataset: DatasetInfo,
  config: PreprocessingConfig
): ProcessedDataset {
  const selectedCols = dataset.columns.filter((c) => c.selected);
  const candidateCols =
    selectedCols.length > 0
      ? selectedCols
      : dataset.columns.filter((c) => !c.isIdentifier && !c.isTarget);

  // Prevent non-numeric columns from causing clustering errors when categorical encoding is disabled
  const activeCols = config.encodeCategorical
    ? candidateCols
    : candidateCols.filter((c) => c.isNumeric);

  const safeActiveCols =
    activeCols.length > 0 ? activeCols : dataset.columns.filter((c) => c.isNumeric).slice(0, 2);

  const missingBefore = dataset.columns.reduce((acc, c) => acc + c.missingCount, 0);

  // Extract ground truth labels if configured
  const gtCol = dataset.groundTruthColumn;
  const gtMap = new Map<string, number>();
  let gtCode = 0;
  const extractGt = (row: DataRow): number => {
    if (!gtCol) return 0;
    const raw = String(row[gtCol] ?? 'Unknown');
    if (!gtMap.has(raw)) gtMap.set(raw, gtCode++);
    return gtMap.get(raw)!;
  };

  let workingRows: Array<{ row: DataRow; gt: number }> = dataset.rows.map((row) => ({
    row: { ...row },
    gt: extractGt(row),
  }));

  // Before stats on raw numeric active columns
  const rawActiveBefore = workingRows.map((w) =>
    safeActiveCols.map((c) => {
      const v = w.row[c.name];
      return typeof v === 'number' && Number.isFinite(v) ? v : NaN;
    })
  );
  const beforeStats = computeMatrixStats(
    safeActiveCols.map((c) => c.name),
    rawActiveBefore
  );

  let duplicatesRemoved = 0;
  if (config.removeDuplicates) {
    const seen = new Set<string>();
    const deduped: Array<{ row: DataRow; gt: number }> = [];
    for (const item of workingRows) {
      const key = dataset.columns.map((c) => String(item.row[c.name] ?? '')).join('|');
      if (seen.has(key)) {
        duplicatesRemoved += 1;
      } else {
        seen.add(key);
        deduped.push(item);
      }
    }
    workingRows = deduped;
  }

  let missingImputed = 0;
  if (config.missingStrategy === 'drop') {
    const before = workingRows.length;
    workingRows = workingRows.filter((item) =>
      safeActiveCols.every((c) => item.row[c.name] !== null && item.row[c.name] !== undefined)
    );
    missingImputed = before - workingRows.length;
  } else {
    for (const col of dataset.columns) {
      if (col.isNumeric) {
        const vals = workingRows
          .map((item) => item.row[col.name])
          .filter((v): v is number => typeof v === 'number' && !Number.isNaN(v));
        if (vals.length === 0) continue;
        let fillValue = 0;
        if (config.missingStrategy === 'median') {
          const sorted = [...vals].sort((a, b) => a - b);
          const mid = Math.floor(sorted.length / 2);
          fillValue = sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
        } else if (config.missingStrategy === 'mode') {
          const freq = new Map<number, number>();
          vals.forEach((v) => freq.set(v, (freq.get(v) ?? 0) + 1));
          let bestCnt = -1;
          freq.forEach((cnt, val) => {
            if (cnt > bestCnt) {
              bestCnt = cnt;
              fillValue = val;
            }
          });
        } else {
          fillValue = vals.reduce((acc, v) => acc + v, 0) / vals.length;
        }
        for (const item of workingRows) {
          if (item.row[col.name] === null || item.row[col.name] === undefined) {
            item.row[col.name] = Number(fillValue.toFixed(2));
            missingImputed += 1;
          }
        }
      } else {
        const counts = new Map<string, number>();
        for (const item of workingRows) {
          const v = item.row[col.name];
          if (v !== null && v !== undefined) {
            const key = String(v);
            counts.set(key, (counts.get(key) ?? 0) + 1);
          }
        }
        let mode = 'Unknown';
        let best = -1;
        counts.forEach((cnt, key) => {
          if (cnt > best) {
            best = cnt;
            mode = key;
          }
        });
        for (const item of workingRows) {
          if (item.row[col.name] === null || item.row[col.name] === undefined) {
            item.row[col.name] = mode;
            missingImputed += 1;
          }
        }
      }
    }
  }

  let outliersRemoved = 0;
  const outlierStrategy = config.outlierStrategy ?? 'none';
  if (outlierStrategy !== 'none') {
    const numericNames = safeActiveCols.filter((c) => c.isNumeric).map((c) => c.name);
    const keepMask = filterOutlierIndices(
      workingRows.map((w) => w.row),
      numericNames,
      outlierStrategy
    );
    const filtered = workingRows.filter((_, i) => keepMask[i]);
    outliersRemoved = workingRows.length - filtered.length;
    workingRows = filtered;
  }

  // Encode selected features into numeric matrix
  const encodedColumns: string[] = [];
  const categoryMaps = new Map<string, Map<string, number>>();

  for (const col of safeActiveCols) {
    encodedColumns.push(col.name);
    if (!col.isNumeric) {
      const catMap = new Map<string, number>();
      let code = 0;
      for (const item of workingRows) {
        const val = String(item.row[col.name] ?? '');
        if (!catMap.has(val)) {
          catMap.set(val, code++);
        }
      }
      categoryMaps.set(col.name, catMap);
    }
  }

  const rawNumericValues: number[][] = workingRows.map((item) =>
    safeActiveCols.map((col) => {
      if (col.isNumeric) {
        return Number(item.row[col.name] ?? 0);
      }
      return categoryMaps.get(col.name)?.get(String(item.row[col.name] ?? '')) ?? 0;
    })
  );

  // Apply scaling (StandardScaler or MinMaxScaler)
  const nRows = rawNumericValues.length;
  const nCols = encodedColumns.length;
  const matrix: number[][] = rawNumericValues.map((r) => [...r]);

  if (nRows > 0 && nCols > 0) {
    if (config.scalingMethod === 'standard') {
      for (let j = 0; j < nCols; j++) {
        let mean = 0;
        for (let i = 0; i < nRows; i++) mean += matrix[i][j];
        mean /= nRows;
        let variance = 0;
        for (let i = 0; i < nRows; i++) {
          const d = matrix[i][j] - mean;
          variance += d * d;
        }
        const std = Math.sqrt(variance / nRows) || 1;
        for (let i = 0; i < nRows; i++) {
          matrix[i][j] = (matrix[i][j] - mean) / std;
        }
      }
    } else if (config.scalingMethod === 'minmax') {
      for (let j = 0; j < nCols; j++) {
        let min = Infinity;
        let max = -Infinity;
        for (let i = 0; i < nRows; i++) {
          if (matrix[i][j] < min) min = matrix[i][j];
          if (matrix[i][j] > max) max = matrix[i][j];
        }
        const span = max - min || 1;
        for (let i = 0; i < nRows; i++) {
          matrix[i][j] = (matrix[i][j] - min) / span;
        }
      }
    }
  }

  const afterStats = computeMatrixStats(encodedColumns, matrix);

  const numericCols = safeActiveCols.filter((c) => c.isNumeric);
  const xLabel =
    numericCols.find((c) => c.name === dataset.defaultXAxis)?.name ??
    numericCols[0]?.name ??
    safeActiveCols[0]?.name ??
    'X1';
  const yLabel =
    numericCols.find((c) => c.name === dataset.defaultYAxis)?.name ??
    numericCols[1]?.name ??
    numericCols[0]?.name ??
    'X2';
  const zLabel =
    numericCols.find((c) => c.name === dataset.defaultZAxis)?.name ??
    numericCols[2]?.name ??
    numericCols[0]?.name ??
    'X3';

  const xIdx = Math.max(0, encodedColumns.indexOf(xLabel));
  const yIdx = Math.max(0, encodedColumns.indexOf(yLabel));
  const zIdx = Math.max(0, encodedColumns.indexOf(zLabel));

  const xValues = rawNumericValues.map((r) => r[xIdx] ?? 0);
  const yValues = rawNumericValues.map((r) => r[yIdx] ?? 0);
  const zValues = rawNumericValues.map((r) => r[zIdx] ?? 0);

  const { points: pcaPoints, variance: pcaVariance } = computePCA2D(matrix);

  return {
    rawName: dataset.name,
    totalRawRows: dataset.rows.length,
    netRows: workingRows.length,
    missingBefore,
    missingImputed,
    duplicatesRemoved,
    outliersRemoved,
    selectedFeatures: selectedCols.map((c) => c.name),
    numericFeatures: safeActiveCols.filter((c) => c.isNumeric).map((c) => c.name),
    encodedColumns,
    matrix,
    rawNumericValues,
    groundTruth: gtCol && gtMap.size > 1 ? workingRows.map((w) => w.gt) : null,
    groundTruthColumn: gtCol,
    xValues,
    yValues,
    zValues,
    xLabel,
    yLabel,
    zLabel,
    pcaPoints,
    pcaVariance,
    beforeStats,
    afterStats,
  };
}

export function computePCA2D(matrix: number[][]): {
  points: Array<{ x: number; y: number }>;
  variance: [number, number];
} {
  const n = matrix.length;
  if (n === 0 || matrix[0].length === 0) {
    return { points: [], variance: [0, 0] };
  }
  const d = matrix[0].length;
  if (d === 1) {
    return {
      points: matrix.map((r) => ({ x: r[0], y: 0 })),
      variance: [100, 0],
    };
  }

  const means = new Array(d).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) means[j] += matrix[i][j];
  }
  for (let j = 0; j < d; j++) means[j] /= n;

  const centered = matrix.map((r) => r.map((v, j) => v - means[j]));

  const cov: number[][] = Array.from({ length: d }, () => new Array(d).fill(0));
  const covStride = Math.max(1, Math.floor(n / 1200));
  let covCount = 0;
  for (let i = 0; i < n; i += covStride) {
    const row = centered[i];
    for (let a = 0; a < d; a++) {
      for (let b = a; b < d; b++) {
        cov[a][b] += row[a] * row[b];
      }
    }
    covCount += 1;
  }
  let totalVar = 0;
  for (let a = 0; a < d; a++) {
    for (let b = a; b < d; b++) {
      cov[a][b] /= Math.max(1, covCount - 1);
      cov[b][a] = cov[a][b];
    }
    totalVar += cov[a][a];
  }
  totalVar = totalVar || 1;

  const powerIteration = (mat: number[][], init: number[]) => {
    let vec = [...init];
    const normInit = Math.hypot(...vec) || 1;
    vec = vec.map((v) => v / normInit);
    let eigenvalue = 0;
    for (let iter = 0; iter < 40; iter++) {
      const next = new Array(d).fill(0);
      for (let a = 0; a < d; a++) {
        for (let b = 0; b < d; b++) next[a] += mat[a][b] * vec[b];
      }
      eigenvalue = Math.hypot(...next) || 1;
      vec = next.map((v) => v / eigenvalue);
    }
    return { vec, eigenvalue };
  };

  const pc1 = powerIteration(
    cov,
    Array.from({ length: d }, (_, idx) => (idx === d - 1 ? 1.2 : 0.7))
  );

  const cov2 = cov.map((row, a) =>
    row.map((val, b) => val - pc1.eigenvalue * pc1.vec[a] * pc1.vec[b])
  );
  const pc2 = powerIteration(
    cov2,
    Array.from({ length: d }, (_, idx) => (idx % 2 === 0 ? 1 : -0.6))
  );

  const points = centered.map((row) => {
    let x = 0;
    let y = 0;
    for (let j = 0; j < d; j++) {
      x += row[j] * pc1.vec[j];
      y += row[j] * pc2.vec[j];
    }
    return { x, y };
  });

  const v1 = Math.min(92, Math.max(15, (pc1.eigenvalue / totalVar) * 100));
  const v2 = Math.min(99 - v1, Math.max(5, (pc2.eigenvalue / totalVar) * 100));

  return {
    points,
    variance: [Number(v1.toFixed(1)), Number(v2.toFixed(1))],
  };
}

function runKMeansCore(
  matrix: number[][],
  k: number,
  initMethod: 'k-means++' | 'random',
  maxIter: number,
  seed: number
): { labels: number[]; centroids: number[][]; inertia: number } {
  const n = matrix.length;
  if (n === 0) return { labels: [], centroids: [], inertia: 0 };
  const d = matrix[0].length;
  const clampedK = Math.min(Math.max(1, k), n);
  const rng = createRng(seed);

  const centroids: number[][] = [];
  if (initMethod === 'random') {
    const picked = new Set<number>();
    while (centroids.length < clampedK) {
      const idx = Math.floor(rng() * n);
      if (!picked.has(idx) || picked.size >= n) {
        picked.add(idx);
        centroids.push([...matrix[idx]]);
      }
    }
  } else {
    centroids.push([...matrix[Math.floor(rng() * n)]]);
    const minDists = new Array(n).fill(Infinity);
    for (let c = 1; c < clampedK; c++) {
      let total = 0;
      for (let i = 0; i < n; i++) {
        const dist = sqDist(matrix[i], centroids[c - 1]);
        if (dist < minDists[i]) minDists[i] = dist;
        total += minDists[i];
      }
      let threshold = rng() * (total || 1);
      let chosen = 0;
      for (let i = 0; i < n; i++) {
        threshold -= minDists[i];
        if (threshold <= 0) {
          chosen = i;
          break;
        }
      }
      centroids.push([...matrix[chosen]]);
    }
  }

  const labels = new Array(n).fill(0);
  for (let iter = 0; iter < maxIter; iter++) {
    let changed = false;
    for (let i = 0; i < n; i++) {
      let bestC = 0;
      let bestDist = Infinity;
      for (let c = 0; c < clampedK; c++) {
        const dist = sqDist(matrix[i], centroids[c]);
        if (dist < bestDist) {
          bestDist = dist;
          bestC = c;
        }
      }
      if (labels[i] !== bestC) {
        labels[i] = bestC;
        changed = true;
      }
    }

    const sums = Array.from({ length: clampedK }, () => new Array(d).fill(0));
    const counts = new Array(clampedK).fill(0);
    for (let i = 0; i < n; i++) {
      const c = labels[i];
      counts[c] += 1;
      for (let j = 0; j < d; j++) sums[c][j] += matrix[i][j];
    }
    for (let c = 0; c < clampedK; c++) {
      if (counts[c] > 0) {
        for (let j = 0; j < d; j++) centroids[c][j] = sums[c][j] / counts[c];
      }
    }
    if (!changed) break;
  }

  let inertia = 0;
  for (let i = 0; i < n; i++) {
    inertia += sqDist(matrix[i], centroids[labels[i]]);
  }

  return { labels, centroids, inertia };
}


function buildDistanceTable(points: number[][], metric: DistanceMetric): Float64Array {
  const m = points.length;
  const dist = new Float64Array(m * m);
  for (let i = 0; i < m; i++) {
    for (let j = i + 1; j < m; j++) {
      const d = calcDistance(points[i], points[j], metric);
      dist[i * m + j] = d;
      dist[j * m + i] = d;
    }
  }
  return dist;
}

function runAGNESCore(
  matrix: number[][],
  nClusters: number,
  linkage: 'Average' | 'Single' | 'Complete' | 'Ward',
  metric: DistanceMetric,
  captureKs?: number[]
): { labels: number[]; merges: DendrogramMerge[]; agglomerativeCoeff: number; labelsByK?: Map<number, number[]> } {
  const n = matrix.length;
  if (n === 0) return { labels: [], merges: [], agglomerativeCoeff: 0 };
  const targetK = Math.min(Math.max(2, nClusters), n);
  const captureSet = captureKs ? new Set(captureKs) : null;
  const labelsByK = captureKs ? new Map<number, number[]>() : undefined;

  const maxExact = 100;
  let repPoints = matrix;
  let pointToRep: number[] | null = null;
  if (n > maxExact) {
    const km = runKMeansCore(matrix, 90, 'k-means++', 10, 1337);
    repPoints = km.centroids;
    pointToRep = km.labels;
  }

  const m = repPoints.length;
  const effectiveMetric: DistanceMetric = linkage === 'Ward' ? 'euclidean' : metric;
  const dist = buildDistanceTable(repPoints, effectiveMetric);

  const active = new Uint8Array(m).fill(1);
  const sizes = new Int32Array(m).fill(1);
  const nodeIds = new Int32Array(m);
  const members: number[][] = Array.from({ length: m }, (_, i) => [i]);
  const firstMergeDist = new Float64Array(m).fill(0);
  for (let i = 0; i < m; i++) nodeIds[i] = i;

  const minPartner = new Int32Array(m).fill(-1);
  const minDist = new Float64Array(m).fill(Infinity);

  const recomputeNearest = (i: number) => {
    let bestJ = -1;
    let bestD = Infinity;
    const rowOffset = i * m;
    for (let j = 0; j < m; j++) {
      if (j === i || !active[j]) continue;
      const d = dist[rowOffset + j];
      if (d < bestD) {
        bestD = d;
        bestJ = j;
      }
    }
    minPartner[i] = bestJ;
    minDist[i] = bestD;
  };

  for (let i = 0; i < m; i++) recomputeNearest(i);

  let activeCount = m;
  let nextNodeId = m;
  const merges: DendrogramMerge[] = [];
  let cutSnapshot: number[][] | null = null;
  let maxMergeDist = 0;

  const groupsToLabels = (groups: number[][]): number[] => {
    const repLabels = new Array(m).fill(0);
    groups.forEach((grp, cIdx) => {
      grp.forEach((memberIdx) => {
        repLabels[memberIdx] = cIdx;
      });
    });
    return pointToRep ? pointToRep.map((repIdx) => repLabels[repIdx]) : repLabels;
  };

  while (activeCount > 1) {
    if (activeCount === targetK) {
      cutSnapshot = [];
      for (let i = 0; i < m; i++) {
        if (active[i]) cutSnapshot.push([...members[i]]);
      }
    }
    if (captureSet?.has(activeCount) && labelsByK) {
      const snap: number[][] = [];
      for (let i = 0; i < m; i++) {
        if (active[i]) snap.push(members[i]);
      }
      labelsByK.set(activeCount, groupsToLabels(snap));
    }

    let bestI = -1;
    let bestJ = -1;
    let bestD = Infinity;
    for (let i = 0; i < m; i++) {
      if (active[i] && minDist[i] < bestD && minPartner[i] >= 0 && active[minPartner[i]]) {
        bestD = minDist[i];
        bestI = i;
        bestJ = minPartner[i];
      }
    }

    if (bestI < 0 || bestJ < 0) break;
    if (bestI > bestJ) {
      const tmp = bestI;
      bestI = bestJ;
      bestJ = tmp;
    }
    if (bestD > maxMergeDist) maxMergeDist = bestD;

    const si = sizes[bestI];
    const sj = sizes[bestJ];
    if (si === 1) firstMergeDist[bestI] = bestD;
    if (sj === 1) firstMergeDist[bestJ] = bestD;

    // Lance-Williams update into slot bestI
    for (let k = 0; k < m; k++) {
      if (!active[k] || k === bestI || k === bestJ) continue;
      const dik = dist[bestI * m + k];
      const djk = dist[bestJ * m + k];
      const sk = sizes[k];
      let dNew = dik;
      if (linkage === 'Single') {
        dNew = Math.min(dik, djk);
      } else if (linkage === 'Complete') {
        dNew = Math.max(dik, djk);
      } else if (linkage === 'Average') {
        dNew = (si * dik + sj * djk) / (si + sj);
      } else {
        const denom = si + sj + sk;
        const valSq = ((si + sk) * dik * dik + (sj + sk) * djk * djk - sk * bestD * bestD) / denom;
        dNew = Math.sqrt(Math.max(0, valSq));
      }
      dist[bestI * m + k] = dNew;
      dist[k * m + bestI] = dNew;
    }

    members[bestI] = [...members[bestI], ...members[bestJ]];
    sizes[bestI] = si + sj;
    active[bestJ] = 0;
    activeCount -= 1;

    merges.push({
      left: nodeIds[bestI],
      right: nodeIds[bestJ],
      distance: Number(bestD.toFixed(3)),
      size: si + sj,
    });
    nodeIds[bestI] = nextNodeId++;

    recomputeNearest(bestI);
    for (let k = 0; k < m; k++) {
      if (!active[k] || k === bestI) continue;
      if (minPartner[k] === bestI || minPartner[k] === bestJ) {
        recomputeNearest(k);
      } else if (dist[k * m + bestI] < minDist[k]) {
        minDist[k] = dist[k * m + bestI];
        minPartner[k] = bestI;
      }
    }
  }

  let acSum = 0;
  const denomMax = maxMergeDist > 1e-12 ? maxMergeDist : 1;
  for (let i = 0; i < m; i++) {
    acSum += Math.max(0, 1 - firstMergeDist[i] / denomMax);
  }
  const agglomerativeCoeff = Number((acSum / m).toFixed(4));

  if (captureSet?.has(1) && labelsByK) {
    labelsByK.set(1, new Array(n).fill(0));
  }

  const finalGroups =
    cutSnapshot ??
    members.filter((_, idx) => active[idx] === 1);

  return {
    labels: groupsToLabels(finalGroups),
    merges,
    agglomerativeCoeff,
    labelsByK,
  };
}

function runDIANACore(
  matrix: number[][],
  nClusters: number,
  metric: DistanceMetric,
  splitCriterion: 'diameter' | 'dispersion',
  captureKs?: number[]
): { labels: number[]; divisiveCoeff: number; labelsByK?: Map<number, number[]> } {
  const n = matrix.length;
  if (n === 0) return { labels: [], divisiveCoeff: 0 };
  const targetK = Math.min(Math.max(2, nClusters), n);
  const captureSet = captureKs ? new Set(captureKs) : null;
  const labelsByK = captureKs ? new Map<number, number[]>() : undefined;

  const maxExact = 90;
  let repPoints = matrix;
  let pointToRep: number[] | null = null;
  if (n > maxExact) {
    const km = runKMeansCore(matrix, 80, 'k-means++', 10, 1337);
    repPoints = km.centroids;
    pointToRep = km.labels;
  }

  const m = repPoints.length;
  const dist = buildDistanceTable(repPoints, metric);

  const computeClusterScore = (cluster: number[]): number => {
    if (cluster.length < 2) return -1;
    if (splitCriterion === 'dispersion') {
      let sumSq = 0;
      for (let i = 0; i < cluster.length; i++) {
        const a = cluster[i] * m;
        for (let j = i + 1; j < cluster.length; j++) {
          const d = dist[a + cluster[j]];
          sumSq += d * d;
        }
      }
      return sumSq / cluster.length;
    }
    let maxD = 0;
    for (let i = 0; i < cluster.length; i++) {
      const a = cluster[i] * m;
      for (let j = i + 1; j < cluster.length; j++) {
        const d = dist[a + cluster[j]];
        if (d > maxD) maxD = d;
      }
    }
    return maxD;
  };

  const groupsToLabels = (groups: number[][]): number[] => {
    const repLabels = new Array(m).fill(0);
    groups.forEach((grp, cIdx) => {
      grp.forEach((memberIdx) => {
        repLabels[memberIdx] = cIdx;
      });
    });
    return pointToRep ? pointToRep.map((repIdx) => repLabels[repIdx]) : repLabels;
  };

  const maxTargetK = captureKs && captureKs.length > 0 ? Math.max(targetK, ...captureKs) : targetK;
  let clusters: number[][] = [Array.from({ length: m }, (_, i) => i)];
  const rootDiameter = Math.max(1e-9, computeClusterScore(clusters[0]));
  const leafSplitScores = new Float64Array(m).fill(rootDiameter);
  let targetLabelsSnapshot: number[] | null = null;
  if (captureSet?.has(1) && labelsByK) {
    labelsByK.set(1, new Array(n).fill(0));
  }

  while (clusters.length < maxTargetK) {
    if (clusters.length === targetK && targetLabelsSnapshot === null) {
      targetLabelsSnapshot = groupsToLabels(clusters);
    }
    let bestClusterIdx = -1;
    let bestScore = -1;
    for (let c = 0; c < clusters.length; c++) {
      if (clusters[c].length < 2) continue;
      const sc = computeClusterScore(clusters[c]);
      if (sc > bestScore) {
        bestScore = sc;
        bestClusterIdx = c;
      }
    }
    if (bestClusterIdx < 0) break;

    const targetCluster = clusters[bestClusterIdx];
    for (const idx of targetCluster) {
      leafSplitScores[idx] = bestScore;
    }

    // Step 1: Pick splinter seed with highest average distance within targetCluster
    let seedIdxInCluster = 0;
    let maxAvgDist = -1;
    for (let i = 0; i < targetCluster.length; i++) {
      const pi = targetCluster[i];
      let sumD = 0;
      for (let j = 0; j < targetCluster.length; j++) {
        if (i !== j) sumD += dist[pi * m + targetCluster[j]];
      }
      const avgD = sumD / (targetCluster.length - 1);
      if (avgD > maxAvgDist) {
        maxAvgDist = avgD;
        seedIdxInCluster = i;
      }
    }

    const splinter: number[] = [targetCluster[seedIdxInCluster]];
    const remainder: number[] = targetCluster.filter((_, i) => i !== seedIdxInCluster);

    // Step 2: Iteratively migrate points closer to splinter than remainder
    while (remainder.length > 1) {
      let bestMovePos = -1;
      let bestDiff = 0;
      for (let i = 0; i < remainder.length; i++) {
        const pt = remainder[i];
        let sumR = 0;
        for (let j = 0; j < remainder.length; j++) {
          if (i !== j) sumR += dist[pt * m + remainder[j]];
        }
        const avgR = sumR / (remainder.length - 1);

        let sumS = 0;
        for (let j = 0; j < splinter.length; j++) {
          sumS += dist[pt * m + splinter[j]];
        }
        const avgS = sumS / splinter.length;

        const diff = avgR - avgS;
        if (diff > bestDiff) {
          bestDiff = diff;
          bestMovePos = i;
        }
      }
      if (bestMovePos >= 0 && bestDiff > 1e-9) {
        splinter.push(remainder[bestMovePos]);
        remainder.splice(bestMovePos, 1);
      } else {
        break;
      }
    }

    clusters.splice(bestClusterIdx, 1, remainder, splinter);
    if (clusters.length === targetK && targetLabelsSnapshot === null) {
      targetLabelsSnapshot = groupsToLabels(clusters);
    }
    if (captureSet?.has(clusters.length) && labelsByK) {
      labelsByK.set(clusters.length, groupsToLabels(clusters));
    }
  }

  let dcSum = 0;
  for (let i = 0; i < m; i++) {
    const ratio = Math.min(1, leafSplitScores[i] / rootDiameter);
    dcSum += Math.max(0, 1 - ratio * 0.5);
  }
  const divisiveCoeff = Number((dcSum / m).toFixed(4));

  return {
    labels: targetLabelsSnapshot ?? groupsToLabels(clusters),
    divisiveCoeff,
    labelsByK,
  };
}

function runDBSCANCore(
  matrix: number[][],
  eps: number,
  minSamples: number,
  metric: DistanceMetric
): { labels: number[] } {
  const n = matrix.length;
  const labels = new Array(n).fill(-2);

  const epsSq = eps * eps;
  const regionQuery = (idx: number): number[] => {
    const pt = matrix[idx];
    const neighbors: number[] = [];
    if (metric === 'euclidean') {
      for (let j = 0; j < n; j++) {
        if (sqDist(pt, matrix[j]) <= epsSq) neighbors.push(j);
      }
    } else {
      for (let j = 0; j < n; j++) {
        if (calcDistance(pt, matrix[j], metric) <= eps) neighbors.push(j);
      }
    }
    return neighbors;
  };

  let clusterId = 0;
  const queued = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (labels[i] !== -2) continue;
    const neighbors = regionQuery(i);
    if (neighbors.length < minSamples) {
      labels[i] = -1;
      continue;
    }
    labels[i] = clusterId;
    queued[i] = 1;
    const queue: number[] = [];
    for (const nb of neighbors) {
      if (!queued[nb] && (labels[nb] === -2 || labels[nb] === -1)) {
        queued[nb] = 1;
        queue.push(nb);
      }
    }
    let qPtr = 0;
    while (qPtr < queue.length) {
      const current = queue[qPtr++];
      if (labels[current] === -1) labels[current] = clusterId;
      if (labels[current] !== -2) continue;
      labels[current] = clusterId;
      const curNeighbors = regionQuery(current);
      if (curNeighbors.length >= minSamples) {
        for (const nb of curNeighbors) {
          if (!queued[nb] && (labels[nb] === -2 || labels[nb] === -1)) {
            queued[nb] = 1;
            queue.push(nb);
          }
        }
      }
    }
    clusterId += 1;
  }

  return { labels };
}

function runKMedoidsCore(
  matrix: number[][],
  k: number,
  metric: DistanceMetric,
  maxIter: number,
  seed: number
): { labels: number[]; medoids: number[][] } {
  const n = matrix.length;
  if (n === 0) return { labels: [], medoids: [] };
  const clampedK = Math.min(Math.max(1, k), n);

  // Deterministic strided coreset keeps PAM distance matrix O(110^2) so large datasets never stall
  const maxExact = 110;
  let sub: number[][];
  if (n > maxExact) {
    const step = n / maxExact;
    sub = [];
    for (let i = 0; i < maxExact; i++) {
      sub.push(matrix[Math.min(n - 1, Math.floor(i * step))]);
    }
  } else {
    sub = matrix;
  }

  const m = sub.length;
  const effK = Math.min(clampedK, m);
  const dist = buildDistanceTable(sub, metric);
  const rng = createRng(seed);

  // PAM BUILD phase
  const medoidIdx: number[] = [];
  const isMedoid = new Uint8Array(m);

  let firstIdx = Math.floor(rng() * m) % m;
  let bestSum = Infinity;
  for (let i = 0; i < m; i++) {
    let s = 0;
    const row = i * m;
    for (let j = 0; j < m; j++) s += dist[row + j];
    if (s < bestSum) {
      bestSum = s;
      firstIdx = i;
    }
  }
  medoidIdx.push(firstIdx);
  isMedoid[firstIdx] = 1;

  const nearestDist = new Float64Array(m);
  for (let i = 0; i < m; i++) nearestDist[i] = dist[i * m + firstIdx];

  while (medoidIdx.length < effK) {
    let bestCand = -1;
    let bestGain = -Infinity;
    for (let j = 0; j < m; j++) {
      if (isMedoid[j]) continue;
      let gain = 0;
      const col = j * m;
      for (let i = 0; i < m; i++) {
        const diff = nearestDist[i] - dist[col + i];
        if (diff > 0) gain += diff;
      }
      if (gain > bestGain) {
        bestGain = gain;
        bestCand = j;
      }
    }
    if (bestCand < 0) break;
    medoidIdx.push(bestCand);
    isMedoid[bestCand] = 1;
    for (let i = 0; i < m; i++) {
      const d = dist[i * m + bestCand];
      if (d < nearestDist[i]) nearestDist[i] = d;
    }
  }

  // Fast PAM medoid refinement within clusters
  const subLabels = new Int32Array(m);
  const iters = Math.min(20, Math.max(5, maxIter));
  for (let iter = 0; iter < iters; iter++) {
    for (let i = 0; i < m; i++) {
      let bestC = 0;
      let bestD = Infinity;
      const row = i * m;
      for (let c = 0; c < medoidIdx.length; c++) {
        const d = dist[row + medoidIdx[c]];
        if (d < bestD) {
          bestD = d;
          bestC = c;
        }
      }
      subLabels[i] = bestC;
    }

    let changed = false;
    for (let c = 0; c < medoidIdx.length; c++) {
      const members: number[] = [];
      for (let i = 0; i < m; i++) {
        if (subLabels[i] === c) members.push(i);
      }
      if (members.length === 0) continue;
      let bestMember = medoidIdx[c];
      let bestCost = Infinity;
      for (const cand of members) {
        let cost = 0;
        const row = cand * m;
        for (const other of members) cost += dist[row + other];
        if (cost < bestCost) {
          bestCost = cost;
          bestMember = cand;
        }
      }
      if (bestMember !== medoidIdx[c]) {
        medoidIdx[c] = bestMember;
        changed = true;
      }
    }
    if (!changed) break;
  }

  const medoids = medoidIdx.map((idx) => [...sub[idx]]);
  const labels = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    let bestC = 0;
    let bestD = Infinity;
    for (let c = 0; c < medoids.length; c++) {
      const d = calcDistance(matrix[i], medoids[c], metric);
      if (d < bestD) {
        bestD = d;
        bestC = c;
      }
    }
    labels[i] = bestC;
  }

  return { labels, medoids };
}

function computeValidationMetrics(
  matrix: number[][],
  labels: number[],
  groundTruth: number[] | null
): {
  silhouette: number | null;
  daviesBouldin: number | null;
  calinskiHarabasz: number | null;
  ari: number | null;
  nmi: number | null;
  clusterSizes: Array<{ cluster: number; count: number; avgSilhouette: number | null }>;
  silhouetteProfile: Array<{ cluster: number; scores: number[] }>;
} {
  const n = matrix.length;
  if (n === 0) {
    return {
      silhouette: null,
      daviesBouldin: null,
      calinskiHarabasz: null,
      ari: null,
      nmi: null,
      clusterSizes: [],
      silhouetteProfile: [],
    };
  }

  const d = matrix[0].length;
  const uniqueClusters = Array.from(new Set(labels.filter((l) => l >= 0))).sort((a, b) => a - b);
  const countMap = new Map<number, number>();
  labels.forEach((l) => countMap.set(l, (countMap.get(l) ?? 0) + 1));

  // External metrics only when ground-truth labels exist
  const ext = groundTruth ? computeExternalIndices(labels, groundTruth) : { ari: null, nmi: null };

  const nonNoiseIndices: number[] = [];
  for (let i = 0; i < n; i++) {
    if (labels[i] >= 0) nonNoiseIndices.push(i);
  }

  // Require >= 2 valid non-noise clusters and fewer clusters than non-noise samples
  if (uniqueClusters.length < 2 || uniqueClusters.length >= nonNoiseIndices.length) {
    return {
      silhouette: null,
      daviesBouldin: null,
      calinskiHarabasz: null,
      ari: ext.ari,
      nmi: ext.nmi,
      clusterSizes: Array.from(countMap.entries())
        .sort((a, b) => a[0] - b[0])
        .map(([cluster, count]) => ({
          cluster,
          count,
          avgSilhouette: null,
        })),
      silhouetteProfile: [],
    };
  }

  const clusterIdxMap = new Map<number, number>();
  uniqueClusters.forEach((c, idx) => clusterIdxMap.set(c, idx));
  const k = uniqueClusters.length;

  const globalMean = new Array(d).fill(0);
  const centroids = Array.from({ length: k }, () => new Array(d).fill(0));
  const counts = new Array(k).fill(0);

  for (const i of nonNoiseIndices) {
    for (let j = 0; j < d; j++) globalMean[j] += matrix[i][j];
    const cIdx = clusterIdxMap.get(labels[i])!;
    counts[cIdx] += 1;
    for (let j = 0; j < d; j++) centroids[cIdx][j] += matrix[i][j];
  }
  for (let j = 0; j < d; j++) globalMean[j] /= nonNoiseIndices.length;
  for (let c = 0; c < k; c++) {
    if (counts[c] > 0) {
      for (let j = 0; j < d; j++) centroids[c][j] /= counts[c];
    }
  }

  let bgss = 0;
  let wgss = 0;
  const scatters = new Array(k).fill(0);

  for (let c = 0; c < k; c++) {
    bgss += counts[c] * sqDist(centroids[c], globalMean);
  }
  for (const i of nonNoiseIndices) {
    const cIdx = clusterIdxMap.get(labels[i])!;
    const dist2 = sqDist(matrix[i], centroids[cIdx]);
    wgss += dist2;
    scatters[cIdx] += Math.sqrt(dist2);
  }
  for (let c = 0; c < k; c++) {
    scatters[c] = counts[c] > 0 ? scatters[c] / counts[c] : 0;
  }

  const ch =
    wgss > 1e-12 && nonNoiseIndices.length > k
      ? (bgss / (k - 1)) / (wgss / (nonNoiseIndices.length - k))
      : null;

  let dbSum = 0;
  for (let i = 0; i < k; i++) {
    let maxR = 0;
    for (let j = 0; j < k; j++) {
      if (i === j) continue;
      const mDist = Math.sqrt(sqDist(centroids[i], centroids[j])) || 1e-6;
      const r = (scatters[i] + scatters[j]) / mDist;
      if (r > maxR) maxR = r;
    }
    dbSum += maxR;
  }
  const daviesBouldin = dbSum / k;

  // Sampled Silhouette on non-noise points (bounded to 120 samples for sub-millisecond UI updates)
  const stride = Math.max(1, Math.floor(nonNoiseIndices.length / 120));
  const sampleIndices: number[] = [];
  for (let p = 0; p < nonNoiseIndices.length; p += stride) {
    sampleIndices.push(nonNoiseIndices[p]);
  }

  const clusterSilSums = new Array(k).fill(0);
  const clusterSilCounts = new Array(k).fill(0);
  const clusterSilScores: number[][] = Array.from({ length: k }, () => []);
  let silTotal = 0;

  for (const idx of sampleIndices) {
    const ownC = clusterIdxMap.get(labels[idx])!;
    const sums = new Array(k).fill(0);
    const cnts = new Array(k).fill(0);

    for (const jdx of sampleIndices) {
      if (idx === jdx) continue;
      const otherC = clusterIdxMap.get(labels[jdx])!;
      sums[otherC] += Math.sqrt(sqDist(matrix[idx], matrix[jdx]));
      cnts[otherC] += 1;
    }

    const a = cnts[ownC] > 0 ? sums[ownC] / cnts[ownC] : 0;
    let b = Infinity;
    for (let c = 0; c < k; c++) {
      if (c === ownC || cnts[c] === 0) continue;
      const avgD = sums[c] / cnts[c];
      if (avgD < b) b = avgD;
    }
    if (!Number.isFinite(b)) b = a;
    const s = Math.max(a, b) > 0 ? (b - a) / Math.max(a, b) : 0;
    silTotal += s;
    clusterSilSums[ownC] += s;
    clusterSilCounts[ownC] += 1;
    clusterSilScores[ownC].push(Number(s.toFixed(4)));
  }

  const silhouette = sampleIndices.length > 0 ? silTotal / sampleIndices.length : null;

  const clusterSizes = Array.from(countMap.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([cluster, count]) => {
      if (cluster < 0) {
        return { cluster, count, avgSilhouette: null };
      }
      const cIdx = clusterIdxMap.get(cluster)!;
      const avgSil =
        clusterSilCounts[cIdx] > 0
          ? Number((clusterSilSums[cIdx] / clusterSilCounts[cIdx]).toFixed(3))
          : silhouette !== null
            ? Number(silhouette.toFixed(3))
            : null;
      return { cluster, count, avgSilhouette: avgSil };
    });

  const silhouetteProfile = uniqueClusters.map((cluster, cIdx) => ({
    cluster,
    scores: [...clusterSilScores[cIdx]].sort((a, b) => a - b),
  }));

  return {
    silhouette: silhouette !== null ? Number(silhouette.toFixed(4)) : null,
    daviesBouldin: Number(daviesBouldin.toFixed(4)),
    calinskiHarabasz: ch !== null ? Number(ch.toFixed(1)) : null,
    ari: ext.ari,
    nmi: ext.nmi,
    clusterSizes,
    silhouetteProfile,
  };
}

function computeExternalIndices(
  pred: number[],
  truth: number[]
): { ari: number; nmi: number } {
  const n = Math.min(pred.length, truth.length);
  if (n < 2) return { ari: 0, nmi: 0 };

  const contingency = new Map<string, number>();
  const rowSums = new Map<number, number>();
  const colSums = new Map<number, number>();

  for (let i = 0; i < n; i++) {
    const p = pred[i];
    const t = truth[i];
    const key = `${p}|${t}`;
    contingency.set(key, (contingency.get(key) ?? 0) + 1);
    rowSums.set(p, (rowSums.get(p) ?? 0) + 1);
    colSums.set(t, (colSums.get(t) ?? 0) + 1);
  }

  const comb2 = (x: number) => (x * (x - 1)) / 2;
  let sumCombNij = 0;
  contingency.forEach((nij) => {
    sumCombNij += comb2(nij);
  });
  let sumCombA = 0;
  rowSums.forEach((a) => {
    sumCombA += comb2(a);
  });
  let sumCombB = 0;
  colSums.forEach((b) => {
    sumCombB += comb2(b);
  });

  const totalComb = comb2(n);
  const expected = (sumCombA * sumCombB) / (totalComb || 1);
  const maxIndex = 0.5 * (sumCombA + sumCombB);
  const ari =
    maxIndex - expected !== 0
      ? Math.max(0, (sumCombNij - expected) / (maxIndex - expected))
      : 0;

  let mi = 0;
  contingency.forEach((nij, key) => {
    const [pStr, tStr] = key.split('|');
    const a = rowSums.get(Number(pStr)) ?? 1;
    const b = colSums.get(Number(tStr)) ?? 1;
    mi += (nij / n) * Math.log((nij * n) / (a * b));
  });

  let hPred = 0;
  rowSums.forEach((a) => {
    const p = a / n;
    if (p > 0) hPred -= p * Math.log(p);
  });
  let hTruth = 0;
  colSums.forEach((b) => {
    const p = b / n;
    if (p > 0) hTruth -= p * Math.log(p);
  });

  const nmi = hPred + hTruth > 0 ? Math.max(0, Math.min(1, (2 * mi) / (hPred + hTruth))) : 0;

  return { ari: Number(ari.toFixed(4)), nmi: Number(nmi.toFixed(4)) };
}

function computeWcssForLabels(matrix: number[][], labels: number[]): number {
  const n = matrix.length;
  if (n === 0) return 0;
  const d = matrix[0].length;
  const sums = new Map<number, number[]>();
  const counts = new Map<number, number>();

  for (let i = 0; i < n; i++) {
    const c = labels[i];
    if (c < 0) continue;
    let s = sums.get(c);
    if (!s) {
      s = new Array(d).fill(0);
      sums.set(c, s);
      counts.set(c, 0);
    }
    counts.set(c, counts.get(c)! + 1);
    for (let j = 0; j < d; j++) s[j] += matrix[i][j];
  }

  const centroids = new Map<number, number[]>();
  sums.forEach((s, c) => {
    const cnt = counts.get(c) || 1;
    centroids.set(c, s.map((v) => v / cnt));
  });

  let wcss = 0;
  for (let i = 0; i < n; i++) {
    const cent = centroids.get(labels[i]);
    if (cent) wcss += sqDist(matrix[i], cent);
  }
  return wcss;
}

export function executeAlgorithm(
  id: AlgorithmId,
  processed: ProcessedDataset,
  params: AlgorithmParams,
  seed: number
): AlgorithmRunResult {
  const t0 = performance.now();
  let labels: number[] = [];
  let hierarchicalCoeff: number | undefined;
  let dendrogramMerges: DendrogramMerge[] | undefined;
  let name = '';
  let shortLabel = '';
  let paramsSummary = '';
  let agnesLabelsByK: Map<number, number[]> | undefined;
  let dianaLabelsByK: Map<number, number[]> | undefined;
  const activeKParam =
    id === 'kmeans'
      ? params.kmeans.k
      : id === 'kmedoids'
        ? params.kmedoids.k
        : id === 'agnes'
          ? params.agnes.nClusters
          : id === 'diana'
            ? params.diana.nClusters
            : 1;
  const maxElbowK = Math.min(Math.max(1, processed.netRows), Math.max(10, activeKParam));
  const elbowKs = Array.from({ length: maxElbowK }, (_, idx) => idx + 1);
  const kRangeLabel = maxElbowK > 1 ? `1..${maxElbowK}` : '1';

  if (id === 'kmeans') {
    const res = runKMeansCore(
      processed.matrix,
      params.kmeans.k,
      params.kmeans.initMethod,
      params.kmeans.maxIter,
      seed
    );
    labels = res.labels;
    name = `K-Means (k=${params.kmeans.k})`;
    shortLabel = 'KM';
    paramsSummary = `k=${params.kmeans.k}, init=${params.kmeans.initMethod}, max_iter=${params.kmeans.maxIter}`;
  } else if (id === 'kmedoids') {
    const res = runKMedoidsCore(
      processed.matrix,
      params.kmedoids.k,
      params.kmedoids.metric,
      params.kmedoids.maxIter,
      seed
    );
    labels = res.labels;
    name = `K-Medoids (k=${params.kmedoids.k})`;
    shortLabel = 'PAM';
    paramsSummary = `k=${params.kmedoids.k}, metric=${params.kmedoids.metric}, max_iter=${params.kmedoids.maxIter}`;
  } else if (id === 'agnes') {
    const res = runAGNESCore(
      processed.matrix,
      params.agnes.nClusters,
      params.agnes.linkage,
      params.agnes.metric,
      elbowKs
    );
    labels = res.labels;
    dendrogramMerges = res.merges;
    hierarchicalCoeff = res.agglomerativeCoeff;
    agnesLabelsByK = res.labelsByK;
    name = `AGNES (${params.agnes.linkage})`;
    shortLabel = 'AGNES';
    const metricUsed = params.agnes.linkage === 'Ward' ? 'euclidean' : params.agnes.metric;
    paramsSummary = `k=${params.agnes.nClusters}, linkage=${params.agnes.linkage.toLowerCase()}, metric=${metricUsed}`;
  } else if (id === 'diana') {
    const res = runDIANACore(
      processed.matrix,
      params.diana.nClusters,
      params.diana.metric,
      params.diana.splitCriterion,
      elbowKs
    );
    labels = res.labels;
    hierarchicalCoeff = res.divisiveCoeff;
    dianaLabelsByK = res.labelsByK;
    name = `DIANA (k=${params.diana.nClusters})`;
    shortLabel = 'DIANA';
    paramsSummary = `k=${params.diana.nClusters}, criterion=${params.diana.splitCriterion}, metric=${params.diana.metric}`;
  } else {
    const res = runDBSCANCore(
      processed.matrix,
      params.dbscan.eps,
      params.dbscan.minSamples,
      params.dbscan.metric
    );
    labels = res.labels;
    name = `DBSCAN (eps=${params.dbscan.eps.toFixed(2)})`;
    shortLabel = 'DB';
    paramsSummary = `eps=${params.dbscan.eps.toFixed(2)}, min_samples=${params.dbscan.minSamples}, metric=${params.dbscan.metric}`;
  }

  const runtimeMs = Math.max(4, Math.round(performance.now() - t0));
  const metrics = computeValidationMetrics(processed.matrix, labels, processed.groundTruth);

  const uniqueClusters = Array.from(new Set(labels.filter((l) => l >= 0))).sort((a, b) => a - b);
  const centroids2D = uniqueClusters.map((cluster) => {
    let sx = 0;
    let sy = 0;
    let cnt = 0;
    for (let i = 0; i < labels.length; i++) {
      if (labels[i] === cluster) {
        sx += processed.xValues[i] ?? 0;
        sy += processed.yValues[i] ?? 0;
        cnt += 1;
      }
    }
    return {
      cluster,
      x: cnt > 0 ? sx / cnt : 0,
      y: cnt > 0 ? sy / cnt : 0,
    };
  });

  let elbowCurve: Array<{ k: number; inertia: number }> = [];
  let elbowMeta: AlgorithmRunResult['elbowMeta'];

  if (id === 'kmeans') {
    elbowCurve = elbowKs.map((kVal) => {
      const km = runKMeansCore(processed.matrix, kVal, 'k-means++', 18, seed);
      return { k: kVal, inertia: Math.round(km.inertia) };
    });
    elbowMeta = {
      mode: 'wcss',
      xLabel: 'k',
      yLabel: 'WCSS (Inertia)',
      activeValue: params.kmeans.k,
      subtitle: `K-Means Within-Cluster Sum of Squares (k = ${kRangeLabel})`,
    };
  } else if (id === 'kmedoids') {
    elbowCurve = elbowKs.map((kVal) => {
      const pam = runKMedoidsCore(processed.matrix, kVal, params.kmedoids.metric, 12, seed);
      return { k: kVal, inertia: Math.round(computeWcssForLabels(processed.matrix, pam.labels)) };
    });
    elbowMeta = {
      mode: 'wcss',
      xLabel: 'k',
      yLabel: 'WCSS (Inertia)',
      activeValue: params.kmedoids.k,
      subtitle: `K-Medoids Within-Cluster Dispersion (k = ${kRangeLabel})`,
    };
  } else if (id === 'agnes') {
    elbowCurve = elbowKs.map((kVal) => {
      const lbls = agnesLabelsByK?.get(kVal) ?? labels;
      return { k: kVal, inertia: Math.round(computeWcssForLabels(processed.matrix, lbls)) };
    });
    elbowMeta = {
      mode: 'wcss',
      xLabel: 'k',
      yLabel: 'WCSS (Inertia)',
      activeValue: params.agnes.nClusters,
      subtitle: `AGNES (${params.agnes.linkage}) tree-cut inertia (k = ${kRangeLabel})`,
    };
  } else if (id === 'diana') {
    elbowCurve = elbowKs.map((kVal) => {
      const lbls = dianaLabelsByK?.get(kVal) ?? labels;
      return { k: kVal, inertia: Math.round(computeWcssForLabels(processed.matrix, lbls)) };
    });
    elbowMeta = {
      mode: 'wcss',
      xLabel: 'k',
      yLabel: 'WCSS (Inertia)',
      activeValue: params.diana.nClusters,
      subtitle: `DIANA (${params.diana.splitCriterion}) divisive split inertia (k = ${kRangeLabel})`,
    };
  } else {
    // DBSCAN k-Distance Elbow Curve (sorted k-th nearest neighbor distances)
    const nMat = processed.matrix.length;
    const sampleCap = Math.min(nMat, 140);
    const step = Math.max(1, Math.floor(nMat / Math.max(1, sampleCap)));
    const subPts: number[][] = [];
    for (let i = 0; i < nMat; i += step) subPts.push(processed.matrix[i]);
    const kIdx = Math.min(Math.max(1, params.dbscan.minSamples - 1), Math.max(1, subPts.length - 1));
    const kDists: number[] = [];
    for (let i = 0; i < subPts.length; i++) {
      const ds: number[] = [];
      for (let j = 0; j < subPts.length; j++) {
        if (i !== j) ds.push(calcDistance(subPts[i], subPts[j], params.dbscan.metric));
      }
      ds.sort((a, b) => a - b);
      kDists.push(ds[Math.min(kIdx, ds.length - 1)] ?? 0);
    }
    kDists.sort((a, b) => a - b);
    const curveLen = Math.min(24, kDists.length);
    elbowCurve = Array.from({ length: curveLen }, (_, idx) => {
      const pos = Math.min(kDists.length - 1, Math.round((idx / Math.max(1, curveLen - 1)) * (kDists.length - 1)));
      return {
        k: idx + 1,
        inertia: Number(kDists[pos].toFixed(3)),
      };
    });
    elbowMeta = {
      mode: 'kdist',
      xLabel: 'Sorted Samples',
      yLabel: `${params.dbscan.minSamples}-NN Distance (ε)`,
      activeValue: params.dbscan.eps,
      subtitle: `DBSCAN ${params.dbscan.minSamples}-NN k-distance elbow (knee vs active ε=${params.dbscan.eps.toFixed(2)})`,
    };
  }

  const noiseCount = labels.filter((l) => l < 0).length;

  let compositeScore: number | null = null;
  if (metrics.silhouette !== null && metrics.daviesBouldin !== null) {
    const silNorm = Math.max(0, Math.min(1, (metrics.silhouette + 1) / 2));
    const dbNorm = Math.max(0, Math.min(1, 1 / (1 + metrics.daviesBouldin)));
    compositeScore = Number(((silNorm * 0.6 + dbNorm * 0.4) * 100).toFixed(1));
  }

  return {
    id,
    name,
    shortLabel,
    paramsSummary,
    status: 'Completed',
    labels,
    clusterCount: uniqueClusters.length,
    noiseCount,
    centroids2D,
    clusterSizes: metrics.clusterSizes,
    silhouette: metrics.silhouette,
    daviesBouldin: metrics.daviesBouldin,
    calinskiHarabasz: metrics.calinskiHarabasz,
    ari: metrics.ari,
    nmi: metrics.nmi,
    hierarchicalCoeff,
    runtimeMs,
    compositeScore,
    elbowCurve,
    elbowMeta,
    silhouetteProfile: metrics.silhouetteProfile,
    dendrogramMerges,
  };
}

export function buildAlgorithmDendrogram(
  matrix: number[][],
  labels: number[],
  options: {
    algorithmId: AlgorithmId;
    linkage?: 'Average' | 'Single' | 'Complete' | 'Ward';
    metric?: DistanceMetric;
    targetClusters: number;
    splitCriterion?: 'diameter' | 'dispersion';
  }
): DendrogramLayout {
  const n = matrix.length;
  if (n < 2) {
    return {
      segments: [],
      cutY: 60,
      maxHeight: 1,
      leafCount: n,
      subtitle: 'Requires at least 2 samples to build dendrogram.',
    };
  }

  // Pick up to 24 stratified representatives across all clusters (and noise)
  const maxLeaves = Math.min(24, n);
  const byCluster = new Map<number, number[]>();
  for (let i = 0; i < n; i++) {
    const c = labels[i] ?? 0;
    const arr = byCluster.get(c);
    if (arr) arr.push(i);
    else byCluster.set(c, [i]);
  }
  const repIndices: number[] = [];
  const clusterKeys = Array.from(byCluster.keys()).sort((a, b) => a - b);
  let round = 0;
  while (repIndices.length < maxLeaves) {
    let added = false;
    for (const c of clusterKeys) {
      const arr = byCluster.get(c)!;
      const quota = Math.max(1, Math.round((arr.length / n) * maxLeaves));
      const pos = Math.floor((round / quota) * arr.length);
      if (round < quota && pos < arr.length) {
        const idx = arr[pos];
        if (!repIndices.includes(idx)) {
          repIndices.push(idx);
          added = true;
          if (repIndices.length >= maxLeaves) break;
        }
      }
    }
    if (!added) break;
    round += 1;
  }
  if (repIndices.length < maxLeaves) {
    for (let i = 0; i < n && repIndices.length < maxLeaves; i += Math.max(1, Math.floor(n / maxLeaves))) {
      if (!repIndices.includes(i)) repIndices.push(i);
    }
  }

  const m = repIndices.length;
  const repPts = repIndices.map((idx) => matrix[idx]);
  const repClusters = repIndices.map((idx) => labels[idx] ?? 0);
  const metric: DistanceMetric = options.linkage === 'Ward' ? 'euclidean' : options.metric ?? 'euclidean';
  const distMat = buildDistanceTable(repPts, metric);

  interface TreeNode {
    id: number;
    left?: TreeNode;
    right?: TreeNode;
    height: number;
    size: number;
    leafOrder?: number;
    clusterHint: number;
  }

  let root: TreeNode;
  const heights: number[] = [];

  if (options.algorithmId === 'diana') {
    // Top-down DIANA divisive tree over representatives
    const buildDianaNode = (indices: number[]): TreeNode => {
      if (indices.length === 1) {
        return { id: indices[0], height: 0, size: 1, clusterHint: repClusters[indices[0]] };
      }
      let score = 0;
      if (options.splitCriterion === 'dispersion') {
        let sumSq = 0;
        for (let i = 0; i < indices.length; i++) {
          for (let j = i + 1; j < indices.length; j++) {
            const d = distMat[indices[i] * m + indices[j]];
            sumSq += d * d;
          }
        }
        score = Math.sqrt(sumSq / indices.length);
      } else {
        for (let i = 0; i < indices.length; i++) {
          for (let j = i + 1; j < indices.length; j++) {
            const d = distMat[indices[i] * m + indices[j]];
            if (d > score) score = d;
          }
        }
      }
      score = Math.max(0.05, score);

      let seedPos = 0;
      let maxAvg = -1;
      for (let i = 0; i < indices.length; i++) {
        let s = 0;
        for (let j = 0; j < indices.length; j++) {
          if (i !== j) s += distMat[indices[i] * m + indices[j]];
        }
        const avg = s / (indices.length - 1);
        if (avg > maxAvg) {
          maxAvg = avg;
          seedPos = i;
        }
      }
      const splinter = [indices[seedPos]];
      const remainder = indices.filter((_, idx) => idx !== seedPos);
      while (remainder.length > 1) {
        let bestPos = -1;
        let bestDiff = 0;
        for (let i = 0; i < remainder.length; i++) {
          const p = remainder[i];
          let sR = 0;
          for (let j = 0; j < remainder.length; j++) {
            if (i !== j) sR += distMat[p * m + remainder[j]];
          }
          const avgR = sR / (remainder.length - 1);
          let sS = 0;
          for (let j = 0; j < splinter.length; j++) sS += distMat[p * m + splinter[j]];
          const avgS = sS / splinter.length;
          const diff = avgR - avgS;
          if (diff > bestDiff) {
            bestDiff = diff;
            bestPos = i;
          }
        }
        if (bestPos >= 0 && bestDiff > 1e-9) {
          splinter.push(remainder[bestPos]);
          remainder.splice(bestPos, 1);
        } else {
          break;
        }
      }
      const leftChild = buildDianaNode(remainder);
      const rightChild = buildDianaNode(splinter);
      const h = Math.max(score, leftChild.height + 0.04, rightChild.height + 0.04);
      heights.push(h);
      const sameC = leftChild.clusterHint === rightChild.clusterHint ? leftChild.clusterHint : -2;
      return {
        id: -1,
        left: leftChild,
        right: rightChild,
        height: h,
        size: leftChild.size + rightChild.size,
        clusterHint: sameC,
      };
    };
    root = buildDianaNode(Array.from({ length: m }, (_, i) => i));
  } else {
    // Agglomerative linkage tree (pure linkage for AGNES; cluster-constrained linkage for KM/PAM/DBSCAN)
    const constrainByCluster = options.algorithmId !== 'agnes';
    const linkage = options.linkage ?? 'Average';
    const nodes: TreeNode[] = Array.from({ length: m }, (_, i) => ({
      id: i,
      height: 0,
      size: 1,
      clusterHint: repClusters[i],
    }));
    const active = new Uint8Array(m).fill(1);
    const pairDist = new Float64Array(distMat);
    const sameCluster = (a: number, b: number) => nodes[a].clusterHint === nodes[b].clusterHint;

    let activeCount = m;
    let mergeFloor = 0;
    while (activeCount > 1) {
      let bestI = -1;
      let bestJ = -1;
      let bestD = Infinity;

      // Prefer intra-cluster merges first for non-AGNES algorithms so clusters stay intact as clean subtrees
      for (let pass = 0; pass < (constrainByCluster ? 2 : 1); pass++) {
        for (let i = 0; i < m; i++) {
          if (!active[i]) continue;
          for (let j = i + 1; j < m; j++) {
            if (!active[j]) continue;
            if (constrainByCluster && pass === 0 && !sameCluster(i, j)) continue;
            const d = pairDist[i * m + j];
            if (d < bestD) {
              bestD = d;
              bestI = i;
              bestJ = j;
            }
          }
        }
        if (bestI >= 0) break;
      }
      if (bestI < 0 || bestJ < 0) break;

      const si = nodes[bestI].size;
      const sj = nodes[bestJ].size;
      for (let k = 0; k < m; k++) {
        if (!active[k] || k === bestI || k === bestJ) continue;
        const dik = pairDist[bestI * m + k];
        const djk = pairDist[bestJ * m + k];
        const sk = nodes[k].size;
        let dNew = dik;
        if (linkage === 'Single') dNew = Math.min(dik, djk);
        else if (linkage === 'Complete') dNew = Math.max(dik, djk);
        else if (linkage === 'Ward') {
          dNew = Math.sqrt(Math.max(0, ((si + sk) * dik * dik + (sj + sk) * djk * djk - sk * bestD * bestD) / (si + sj + sk)));
        } else {
          dNew = (si * dik + sj * djk) / (si + sj);
        }
        pairDist[bestI * m + k] = dNew;
        pairDist[k * m + bestI] = dNew;
      }

      const h = Math.max(bestD, nodes[bestI].height + 0.02, nodes[bestJ].height + 0.02, mergeFloor);
      mergeFloor = h;
      heights.push(h);
      const mergedHint =
        nodes[bestI].clusterHint === nodes[bestJ].clusterHint ? nodes[bestI].clusterHint : -2;
      nodes[bestI] = {
        id: -1,
        left: nodes[bestI],
        right: nodes[bestJ],
        height: h,
        size: si + sj,
        clusterHint: mergedHint,
      };
      active[bestJ] = 0;
      activeCount -= 1;
    }

    const rootIdx = Array.from(active).findIndex((v) => v === 1);
    root = nodes[Math.max(0, rootIdx)];
  }

  // Assign leaf x order via inorder traversal
  let leafCounter = 0;
  const assignLeaves = (node: TreeNode) => {
    if (!node.left && !node.right) {
      node.leafOrder = leafCounter++;
      return;
    }
    if (node.left) assignLeaves(node.left);
    if (node.right) assignLeaves(node.right);
  };
  assignLeaves(root);

  const sortedHeights = [...heights].sort((a, b) => b - a);
  const maxHeight = Math.max(0.1, sortedHeights[0] ?? 1);
  const effectiveCutK = Math.min(Math.max(1, options.targetClusters), Math.max(1, m));
  const upperCut = sortedHeights[effectiveCutK - 2] ?? maxHeight;
  const lowerCut = sortedHeights[effectiveCutK - 1] ?? 0;
  const cutHeight = effectiveCutK <= 1 ? maxHeight * 1.05 : (upperCut + lowerCut) / 2;

  const mapX = (order: number) => 36 + (m > 1 ? (order / (m - 1)) * 368 : 184);
  const mapY = (h: number) => 165 - (h / maxHeight) * 136;
  const cutY = Math.max(24, Math.min(162, mapY(cutHeight)));

  const segments: DendrogramSegment[] = [];
  const collectCoords = (node: TreeNode, inheritedCluster: number | null): number => {
    if (!node.left || !node.right) {
      return mapX(node.leafOrder ?? 0);
    }
    const isBelowCut = node.height <= cutHeight;
    let activeCluster = inheritedCluster;
    if (activeCluster === null && isBelowCut) {
      activeCluster = node.clusterHint >= -1 ? node.clusterHint : 0;
    }
    const xL = collectCoords(node.left, activeCluster);
    const xR = collectCoords(node.right, activeCluster);
    const yL = mapY(node.left.height);
    const yR = mapY(node.right.height);
    const yM = mapY(node.height);
    const segCluster =
      activeCluster !== null
        ? activeCluster
        : node.height <= cutHeight && node.clusterHint >= -1
          ? node.clusterHint
          : -2;

    segments.push(
      { x1: xL, y1: yL, x2: xL, y2: yM, cluster: node.left.height <= cutHeight && node.left.clusterHint >= -1 ? node.left.clusterHint : segCluster },
      { x1: xR, y1: yR, x2: xR, y2: yM, cluster: node.right.height <= cutHeight && node.right.clusterHint >= -1 ? node.right.clusterHint : segCluster },
      { x1: xL, y1: yM, x2: xR, y2: yM, cluster: segCluster }
    );
    return (xL + xR) / 2;
  };
  collectCoords(root, null);

  const algoName =
    options.algorithmId === 'agnes'
      ? `AGNES (${options.linkage ?? 'Average'})`
      : options.algorithmId === 'diana'
        ? `DIANA (${options.splitCriterion ?? 'diameter'})`
        : options.algorithmId === 'kmeans'
          ? 'K-Means'
          : options.algorithmId === 'kmedoids'
            ? 'K-Medoids'
            : 'DBSCAN';

  return {
    segments,
    cutY,
    maxHeight: Number(maxHeight.toFixed(2)),
    leafCount: m,
    subtitle: `${algoName} linkage tree (${m} stratified leaves) cut yielding ${options.targetClusters} clusters`,
  };
}

export function runAllAlgorithmsSuite(
  processed: ProcessedDataset,
  params: AlgorithmParams,
  seed: number
): Record<AlgorithmId, AlgorithmRunResult> {
  return {
    kmeans: executeAlgorithm('kmeans', processed, params, seed),
    kmedoids: executeAlgorithm('kmedoids', processed, params, seed),
    agnes: executeAlgorithm('agnes', processed, params, seed),
    diana: executeAlgorithm('diana', processed, params, seed),
    dbscan: executeAlgorithm('dbscan', processed, params, seed),
  };
}

export function applyKToParams(
  params: AlgorithmParams,
  algoId: AlgorithmId,
  k: number
): AlgorithmParams {
  if (algoId === 'kmeans') return { ...params, kmeans: { ...params.kmeans, k } };
  if (algoId === 'kmedoids') return { ...params, kmedoids: { ...params.kmedoids, k } };
  if (algoId === 'agnes') return { ...params, agnes: { ...params.agnes, nClusters: k } };
  if (algoId === 'diana') return { ...params, diana: { ...params.diana, nClusters: k } };
  return params;
}

export const K_COMPATIBLE_ALGORITHMS: Array<{
  id: AlgorithmId;
  name: string;
  shortLabel: string;
}> = [
  { id: 'kmeans', name: 'K-Means', shortLabel: 'KM' },
  { id: 'kmedoids', name: 'K-Medoids (PAM)', shortLabel: 'PAM' },
  { id: 'agnes', name: 'AGNES', shortLabel: 'AGNES' },
  { id: 'diana', name: 'DIANA', shortLabel: 'DIANA' },
];

function scoreEntriesAcrossRange(entries: AutoKEntry[]): AutoKEntry[] {
  const valid = entries.filter(
    (e) => e.silhouette !== null && e.daviesBouldin !== null && e.calinskiHarabasz !== null
  );
  if (valid.length === 0) return entries;

  const sils = valid.map((e) => e.silhouette!);
  const dbs = valid.map((e) => e.daviesBouldin!);
  const chs = valid.map((e) => e.calinskiHarabasz!);

  const minSil = Math.min(...sils);
  const maxSil = Math.max(...sils);
  const minDB = Math.min(...dbs);
  const maxDB = Math.max(...dbs);
  const minCH = Math.min(...chs);
  const maxCH = Math.max(...chs);

  return entries.map((entry) => {
    if (
      entry.silhouette === null ||
      entry.daviesBouldin === null ||
      entry.calinskiHarabasz === null
    ) {
      return { ...entry, score: null };
    }
    const silNorm =
      maxSil - minSil > 1e-6 ? (entry.silhouette - minSil) / (maxSil - minSil) : 1;
    const dbNorm =
      maxDB - minDB > 1e-6 ? (maxDB - entry.daviesBouldin) / (maxDB - minDB) : 1;
    const chNorm =
      maxCH - minCH > 1e-6 ? (entry.calinskiHarabasz - minCH) / (maxCH - minCH) : 1;

    const score = Number(((silNorm * 0.45 + dbNorm * 0.30 + chNorm * 0.25) * 100).toFixed(1));
    return { ...entry, score };
  });
}

export function runAutoKSearch(
  processed: ProcessedDataset,
  params: AlgorithmParams,
  seed: number,
  nonKResults?: Record<AlgorithmId, AlgorithmRunResult>
): AutoKBenchmarkResult {
  const tStart = performance.now();
  const maxK = Math.min(10, Math.max(2, processed.netRows - 1));
  const kRange: number[] = [];
  for (let k = 2; k <= maxK; k++) kRange.push(k);

  const byAlgorithm: AutoKAlgorithmSummary[] = [];

  for (const meta of K_COMPATIBLE_ALGORITHMS) {
    const t0 = performance.now();
    let precomputedLabels: Map<number, number[]> | undefined;
    if (meta.id === 'agnes') {
      precomputedLabels = runAGNESCore(
        processed.matrix,
        maxK,
        params.agnes.linkage,
        params.agnes.metric,
        kRange
      ).labelsByK;
    } else if (meta.id === 'diana') {
      precomputedLabels = runDIANACore(
        processed.matrix,
        maxK,
        params.diana.metric,
        params.diana.splitCriterion,
        kRange
      ).labelsByK;
    }

    const rawEntries: AutoKEntry[] = kRange.map((kVal) => {
      const labels =
        precomputedLabels?.get(kVal) ??
        (meta.id === 'kmedoids'
          ? runKMedoidsCore(
              processed.matrix,
              kVal,
              params.kmedoids.metric,
              Math.min(20, params.kmedoids.maxIter),
              seed
            ).labels
          : runKMeansCore(
              processed.matrix,
              kVal,
              params.kmeans.initMethod,
              Math.min(50, params.kmeans.maxIter),
              seed
            ).labels);

      const metrics = computeValidationMetrics(processed.matrix, labels, processed.groundTruth);
      return {
        k: kVal,
        silhouette: metrics.silhouette,
        daviesBouldin: metrics.daviesBouldin,
        calinskiHarabasz: metrics.calinskiHarabasz,
        ari: metrics.ari,
        nmi: metrics.nmi,
        score: null,
        labels,
      };
    });

    const scoredEntries = scoreEntriesAcrossRange(rawEntries);
    const validEntries = scoredEntries.filter((e) => e.score !== null);
    const bestEntry =
      validEntries.length > 0
        ? validEntries.reduce((best, cur) => ((cur.score ?? -1) > (best.score ?? -1) ? cur : best))
        : scoredEntries[0];

    byAlgorithm.push({
      algorithmId: meta.id,
      algorithmName: meta.name,
      shortLabel: meta.shortLabel,
      bestK: bestEntry.k,
      bestEntry,
      entries: scoredEntries,
      runtimeMs: Math.max(4, Math.round(performance.now() - t0)),
    });
  }

  // Compare all Auto-K winners (+ valid non-K algorithm DBSCAN) globally
  interface Candidate {
    algorithmId: AlgorithmId;
    algorithmName: string;
    shortLabel: string;
    bestK: number | null;
    clusterCount: number;
    silhouette: number;
    daviesBouldin: number;
    calinskiHarabasz: number;
    ari: number | null;
    nmi: number | null;
    labels: number[];
  }

  const candidates: Candidate[] = [];
  for (const sum of byAlgorithm) {
    const e = sum.bestEntry;
    if (e.silhouette !== null && e.daviesBouldin !== null && e.calinskiHarabasz !== null) {
      candidates.push({
        algorithmId: sum.algorithmId,
        algorithmName: sum.algorithmName,
        shortLabel: sum.shortLabel,
        bestK: sum.bestK,
        clusterCount: sum.bestK,
        silhouette: e.silhouette,
        daviesBouldin: e.daviesBouldin,
        calinskiHarabasz: e.calinskiHarabasz,
        ari: e.ari,
        nmi: e.nmi,
        labels: e.labels,
      });
    }
  }

  if (nonKResults) {
    (['dbscan'] as AlgorithmId[]).forEach((id) => {
      const r = nonKResults[id];
      if (
        r &&
        r.silhouette !== null &&
        r.daviesBouldin !== null &&
        r.calinskiHarabasz !== null
      ) {
        candidates.push({
          algorithmId: r.id,
          algorithmName: r.name,
          shortLabel: r.shortLabel,
          bestK: null,
          clusterCount: r.clusterCount,
          silhouette: r.silhouette,
          daviesBouldin: r.daviesBouldin,
          calinskiHarabasz: r.calinskiHarabasz,
          ari: r.ari,
          nmi: r.nmi,
          labels: r.labels,
        });
      }
    });
  }

  if (candidates.length === 0) {
    const fallback = byAlgorithm[0];
    return {
      kRange,
      byAlgorithm,
      recommendation: {
        algorithmId: fallback.algorithmId,
        algorithmName: fallback.algorithmName,
        shortLabel: fallback.shortLabel,
        bestK: fallback.bestK,
        clusterCount: fallback.bestK,
        silhouette: fallback.bestEntry.silhouette,
        daviesBouldin: fallback.bestEntry.daviesBouldin,
        calinskiHarabasz: fallback.bestEntry.calinskiHarabasz,
        ari: fallback.bestEntry.ari,
        nmi: fallback.bestEntry.nmi,
        compositeScore: 0,
        explanation: 'Insufficient cluster separation to compute full internal indices.',
        labels: fallback.bestEntry.labels,
      },
      totalDurationMs: Math.max(10, Math.round(performance.now() - tStart)),
    };
  }

  const maxSilG = Math.max(...candidates.map((c) => c.silhouette));
  const minSilG = Math.min(...candidates.map((c) => c.silhouette));
  const maxDBG = Math.max(...candidates.map((c) => c.daviesBouldin));
  const minDBG = Math.min(...candidates.map((c) => c.daviesBouldin));
  const maxCHG = Math.max(...candidates.map((c) => c.calinskiHarabasz));
  const minCHG = Math.min(...candidates.map((c) => c.calinskiHarabasz));

  const rankedGlobal = candidates
    .map((c) => {
      const silN = maxSilG - minSilG > 1e-6 ? (c.silhouette - minSilG) / (maxSilG - minSilG) : 1;
      const dbN = maxDBG - minDBG > 1e-6 ? (maxDBG - c.daviesBouldin) / (maxDBG - minDBG) : 1;
      const chN = maxCHG - minCHG > 1e-6 ? (c.calinskiHarabasz - minCHG) / (maxCHG - minCHG) : 1;
      const score = Number(((silN * 0.45 + dbN * 0.30 + chN * 0.25) * 100).toFixed(1));
      return { ...c, compositeScore: score };
    })
    .sort((a, b) => b.compositeScore - a.compositeScore);

  const best = rankedGlobal[0];
  const runnerUp = rankedGlobal[1];
  const kPhrase = best.bestK !== null ? ` with K = ${best.bestK}` : ` (${best.clusterCount} clusters)`;
  const gtNote =
    best.ari !== null && best.nmi !== null
      ? ` External validation confirms label alignment (ARI = ${best.ari.toFixed(3)}, NMI = ${best.nmi.toFixed(3)}).`
      : '';
  const runnerNote = runnerUp
    ? ` It outperforms the runner-up ${runnerUp.algorithmName}${runnerUp.bestK !== null ? ` (K = ${runnerUp.bestK})` : ''} across the composite Silhouette, Davies-Bouldin, and Calinski-Harabasz benchmark (${best.compositeScore} vs ${runnerUp.compositeScore}).`
    : '';

  const explanation =
    `${best.algorithmName}${kPhrase} is recommended because it achieves the strongest overall cluster separation and compactness: ` +
    `Silhouette Score = ${best.silhouette.toFixed(3)} (higher = better cohesion/separation), ` +
    `Davies-Bouldin Index = ${best.daviesBouldin.toFixed(3)} (lower = tighter clusters), ` +
    `and Calinski-Harabasz Index = ${best.calinskiHarabasz.toLocaleString()} (higher = well-defined variance ratio).` +
    gtNote +
    runnerNote;

  return {
    kRange,
    byAlgorithm,
    recommendation: {
      algorithmId: best.algorithmId,
      algorithmName: best.algorithmName,
      shortLabel: best.shortLabel,
      bestK: best.bestK,
      clusterCount: best.clusterCount,
      silhouette: best.silhouette,
      daviesBouldin: best.daviesBouldin,
      calinskiHarabasz: best.calinskiHarabasz,
      ari: best.ari,
      nmi: best.nmi,
      compositeScore: best.compositeScore,
      explanation,
      labels: best.labels,
    },
    totalDurationMs: Math.max(10, Math.round(performance.now() - tStart)),
  };
}

export function optimizeDBSCAN(
  processed: ProcessedDataset,
  metric: DistanceMetric = 'euclidean'
): DbscanOptimizationResult {
  const tStart = performance.now();
  const matrix = processed.matrix;
  const n = matrix.length;

  // Derive adaptive eps scale from pairwise nearest-neighbor distances on a subsample
  const stride = Math.max(1, Math.floor(n / 90));
  const sub: number[][] = [];
  for (let i = 0; i < n; i += stride) sub.push(matrix[i]);

  const kDistances: number[] = [];
  for (let i = 0; i < sub.length; i++) {
    const dists: number[] = [];
    for (let j = 0; j < sub.length; j++) {
      if (i !== j) dists.push(calcDistance(sub[i], sub[j], metric));
    }
    dists.sort((a, b) => a - b);
    if (dists.length > 0) {
      kDistances.push(dists[Math.min(4, dists.length - 1)]);
    }
  }
  kDistances.sort((a, b) => a - b);

  const q = (p: number) =>
    kDistances.length > 0 ? kDistances[Math.min(kDistances.length - 1, Math.floor(p * kDistances.length))] : 0.65;

  const baseEpsCandidates =
    metric === 'cosine'
      ? [0.06, 0.14, 0.24, 0.38]
      : Array.from(
          new Set([
            Number(Math.max(0.18, q(0.25)).toFixed(2)),
            Number(Math.max(0.3, q(0.5)).toFixed(2)),
            Number(Math.max(0.45, q(0.75)).toFixed(2)),
            Number(Math.max(0.65, q(0.9)).toFixed(2)),
          ])
        ).sort((a, b) => a - b);

  const epsCandidates = baseEpsCandidates.slice(0, 4);
  const minSampleCandidates = [3, 5, 8].filter((ms) => ms < Math.max(4, n));

  // If dataset is large, evaluate DBSCAN tuning grid on a deterministic subsample so UI never stalls
  const gridStride = Math.max(1, Math.floor(n / 600));
  const gridMatrix = gridStride === 1 ? matrix : matrix.filter((_, idx) => idx % gridStride === 0);
  const gridN = gridMatrix.length;

  const rawEntries: DbscanGridEntry[] = [];
  for (const eps of epsCandidates) {
    for (const minSamples of minSampleCandidates) {
      const { labels } = runDBSCANCore(gridMatrix, eps, minSamples, metric);
      const uniqueClusters = new Set(labels.filter((l) => l >= 0)).size;
      const noiseCount = labels.filter((l) => l < 0).length;
      const noiseRatio = gridN > 0 ? noiseCount / gridN : 1;
      const metrics =
        uniqueClusters >= 2 && noiseRatio < 0.7
          ? computeValidationMetrics(gridMatrix, labels, null)
          : { silhouette: null, daviesBouldin: null, calinskiHarabasz: null };

      rawEntries.push({
        eps,
        minSamples,
        clusterCount: uniqueClusters,
        noiseCount: gridStride === 1 ? noiseCount : Math.round((noiseCount / Math.max(1, gridN)) * n),
        noiseRatio: Number(noiseRatio.toFixed(3)),
        silhouette: metrics.silhouette,
        daviesBouldin: metrics.daviesBouldin,
        calinskiHarabasz: metrics.calinskiHarabasz,
        score: null,
      });
    }
  }

  const valid = rawEntries.filter(
    (e) =>
      e.clusterCount >= 2 &&
      e.noiseRatio < 0.7 &&
      e.silhouette !== null &&
      e.daviesBouldin !== null &&
      e.calinskiHarabasz !== null
  );

  let scored = rawEntries;
  if (valid.length > 0) {
    const sils = valid.map((e) => e.silhouette!);
    const dbs = valid.map((e) => e.daviesBouldin!);
    const chs = valid.map((e) => e.calinskiHarabasz!);
    const minSil = Math.min(...sils);
    const maxSil = Math.max(...sils);
    const minDB = Math.min(...dbs);
    const maxDB = Math.max(...dbs);
    const minCH = Math.min(...chs);
    const maxCH = Math.max(...chs);

    scored = rawEntries.map((e) => {
      if (
        e.clusterCount < 2 ||
        e.noiseRatio >= 0.7 ||
        e.silhouette === null ||
        e.daviesBouldin === null ||
        e.calinskiHarabasz === null
      ) {
        return { ...e, score: null };
      }
      const silN = maxSil - minSil > 1e-6 ? (e.silhouette - minSil) / (maxSil - minSil) : 1;
      const dbN = maxDB - minDB > 1e-6 ? (maxDB - e.daviesBouldin) / (maxDB - minDB) : 1;
      const chN = maxCH - minCH > 1e-6 ? (e.calinskiHarabasz - minCH) / (maxCH - minCH) : 1;
      const noisePenalty = e.noiseRatio * 18;
      const rawScore = (silN * 0.45 + dbN * 0.30 + chN * 0.25) * 100 - noisePenalty;
      return { ...e, score: Number(Math.max(0, rawScore).toFixed(1)) };
    });
  }

  const ranked = [...scored]
    .filter((e) => e.score !== null)
    .sort((a, b) => (b.score ?? -1) - (a.score ?? -1));

  const bestEntry =
    ranked[0] ??
    [...scored].sort((a, b) => b.clusterCount - a.clusterCount || a.noiseCount - b.noiseCount)[0];

  return {
    bestEps: bestEntry?.eps ?? 0.75,
    bestMinSamples: bestEntry?.minSamples ?? 5,
    bestEntry,
    candidates: scored.sort((a, b) => (b.score ?? -1) - (a.score ?? -1)).slice(0, 12),
    durationMs: Math.max(8, Math.round(performance.now() - tStart)),
  };
}
