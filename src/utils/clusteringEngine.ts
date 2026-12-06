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
  DendrogramMerge,
  DistanceMetric,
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
  for (let i = 0; i < n; i++) {
    const row = centered[i];
    for (let a = 0; a < d; a++) {
      for (let b = a; b < d; b++) {
        cov[a][b] += row[a] * row[b];
      }
    }
  }
  let totalVar = 0;
  for (let a = 0; a < d; a++) {
    for (let b = a; b < d; b++) {
      cov[a][b] /= Math.max(1, n - 1);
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

  const maxExact = 220;
  let repPoints = matrix;
  if (n > maxExact) {
    const km = runKMeansCore(matrix, maxExact, 'k-means++', 10, seed);
    repPoints = km.centroids;
  }

  const m = repPoints.length;
  const effK = Math.min(clampedK, m);
  const dist = new Float64Array(m * m);
  for (let i = 0; i < m; i++) {
    for (let j = i + 1; j < m; j++) {
      const d = calcDistance(repPoints[i], repPoints[j], metric);
      dist[i * m + j] = d;
      dist[j * m + i] = d;
    }
  }

  // Deterministic PAM BUILD initialization
  const medoidIdx: number[] = [];
  let bestFirst = 0;
  let bestFirstSum = Infinity;
  for (let i = 0; i < m; i++) {
    let s = 0;
    for (let j = 0; j < m; j++) s += dist[i * m + j];
    if (s < bestFirstSum) {
      bestFirstSum = s;
      bestFirst = i;
    }
  }
  medoidIdx.push(bestFirst);

  const nearestDist = new Float64Array(m);
  for (let i = 0; i < m; i++) nearestDist[i] = dist[i * m + bestFirst];

  while (medoidIdx.length < effK) {
    let bestGain = -1;
    let candidate = 0;
    for (let i = 0; i < m; i++) {
      if (medoidIdx.includes(i)) continue;
      let gain = 0;
      for (let j = 0; j < m; j++) {
        const diff = nearestDist[j] - dist[i * m + j];
        if (diff > 0) gain += diff;
      }
      if (gain > bestGain) {
        bestGain = gain;
        candidate = i;
      }
    }
    medoidIdx.push(candidate);
    for (let j = 0; j < m; j++) {
      if (dist[candidate * m + j] < nearestDist[j]) {
        nearestDist[j] = dist[candidate * m + j];
      }
    }
  }

  // PAM iterative assignment + medoid re-centering within each cluster
  const repLabels = new Array(m).fill(0);
  const iters = Math.min(25, Math.max(5, maxIter));
  for (let iter = 0; iter < iters; iter++) {
    let changed = false;
    for (let i = 0; i < m; i++) {
      let bestC = 0;
      let bestD = Infinity;
      for (let c = 0; c < effK; c++) {
        const d = dist[i * m + medoidIdx[c]];
        if (d < bestD) {
          bestD = d;
          bestC = c;
        }
      }
      if (repLabels[i] !== bestC) {
        repLabels[i] = bestC;
        changed = true;
      }
    }

    for (let c = 0; c < effK; c++) {
      const members: number[] = [];
      for (let i = 0; i < m; i++) {
        if (repLabels[i] === c) members.push(i);
      }
      if (members.length === 0) continue;
      let bestMember = medoidIdx[c];
      let minCost = Infinity;
      for (const cand of members) {
        let cost = 0;
        for (const other of members) cost += dist[cand * m + other];
        if (cost < minCost) {
          minCost = cost;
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

  const medoids = medoidIdx.map((idx) => [...repPoints[idx]]);
  const labels = matrix.map((pt) => {
    let bestC = 0;
    let bestD = Infinity;
    for (let c = 0; c < medoids.length; c++) {
      const d = calcDistance(pt, medoids[c], metric);
      if (d < bestD) {
        bestD = d;
        bestC = c;
      }
    }
    return bestC;
  });

  return { labels, medoids };
}

function runHierarchicalCore(
  matrix: number[][],
  nClusters: number,
  linkage: 'Ward' | 'Complete' | 'Average' | 'Single',
  metric: DistanceMetric,
  captureKs?: number[]
): { labels: number[]; merges: DendrogramMerge[]; labelsByK?: Map<number, number[]> } {
  const n = matrix.length;
  if (n === 0) return { labels: [], merges: [] };
  const targetK = Math.min(Math.max(2, nClusters), n);
  const captureSet = captureKs ? new Set(captureKs) : null;
  const labelsByK = captureKs ? new Map<number, number[]>() : undefined;

  const maxSample = 80;
  let repPoints = matrix;
  let pointToRep: number[] | null = null;

  if (n > maxSample) {
    const km = runKMeansCore(matrix, maxSample, 'k-means++', 12, 1337);
    repPoints = km.centroids;
    pointToRep = km.labels;
  }

  const m = repPoints.length;
  interface ClusterNode {
    id: number;
    members: number[];
    centroid: number[];
  }
  let clusters: ClusterNode[] = repPoints.map((pt, idx) => ({
    id: idx,
    members: [idx],
    centroid: [...pt],
  }));

  const effectiveMetric: DistanceMetric = linkage === 'Ward' ? 'euclidean' : metric;

  const clusterDistance = (a: ClusterNode, b: ClusterNode): number => {
    if (linkage === 'Ward') {
      const na = a.members.length;
      const nb = b.members.length;
      return Math.sqrt(((2 * na * nb) / (na + nb)) * sqDist(a.centroid, b.centroid));
    }
    if (linkage === 'Single') {
      let best = Infinity;
      for (const ia of a.members) {
        for (const ib of b.members) {
          const d = calcDistance(repPoints[ia], repPoints[ib], effectiveMetric);
          if (d < best) best = d;
        }
      }
      return best;
    }
    if (linkage === 'Complete') {
      let worst = 0;
      for (const ia of a.members) {
        for (const ib of b.members) {
          const d = calcDistance(repPoints[ia], repPoints[ib], effectiveMetric);
          if (d > worst) worst = d;
        }
      }
      return worst;
    }
    let total = 0;
    for (const ia of a.members) {
      for (const ib of b.members) {
        total += calcDistance(repPoints[ia], repPoints[ib], effectiveMetric);
      }
    }
    return total / (a.members.length * b.members.length);
  };

  let nextId = m;
  const merges: DendrogramMerge[] = [];
  let cutSnapshot: ClusterNode[] | null = null;

  const groupsToLabels = (groups: ClusterNode[]): number[] => {
    const repLabels = new Array(m).fill(0);
    groups.forEach((c, cIdx) => {
      c.members.forEach((memberIdx) => {
        repLabels[memberIdx] = cIdx;
      });
    });
    return pointToRep ? pointToRep.map((repIdx) => repLabels[repIdx]) : repLabels;
  };

  while (clusters.length > 1) {
    if (clusters.length === targetK) {
      cutSnapshot = clusters.map((c) => ({ ...c, members: [...c.members] }));
    }
    if (captureSet?.has(clusters.length) && labelsByK) {
      labelsByK.set(clusters.length, groupsToLabels(clusters));
    }
    let bestI = 0;
    let bestJ = 1;
    let bestD = Infinity;
    for (let i = 0; i < clusters.length; i++) {
      for (let j = i + 1; j < clusters.length; j++) {
        const d = clusterDistance(clusters[i], clusters[j]);
        if (d < bestD) {
          bestD = d;
          bestI = i;
          bestJ = j;
        }
      }
    }
    const mergedMembers = [...clusters[bestI].members, ...clusters[bestJ].members];
    const dims = repPoints[0].length;
    const newCentroid = new Array(dims).fill(0);
    for (const idx of mergedMembers) {
      for (let d = 0; d < dims; d++) newCentroid[d] += repPoints[idx][d];
    }
    for (let d = 0; d < dims; d++) newCentroid[d] /= mergedMembers.length;

    merges.push({
      left: clusters[bestI].id,
      right: clusters[bestJ].id,
      distance: Number(bestD.toFixed(3)),
      size: mergedMembers.length,
    });

    const next: ClusterNode[] = [];
    for (let i = 0; i < clusters.length; i++) {
      if (i !== bestI && i !== bestJ) next.push(clusters[i]);
    }
    next.push({ id: nextId++, members: mergedMembers, centroid: newCentroid });
    clusters = next;
  }

  const finalGroups = cutSnapshot ?? clusters;
  return { labels: groupsToLabels(finalGroups), merges, labelsByK };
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

  const maxExact = 200;
  let repPoints = matrix;
  let pointToRep: number[] | null = null;
  if (n > maxExact) {
    const km = runKMeansCore(matrix, 180, 'k-means++', 12, 1337);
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

  const maxExact = 180;
  let repPoints = matrix;
  let pointToRep: number[] | null = null;
  if (n > maxExact) {
    const km = runKMeansCore(matrix, 160, 'k-means++', 12, 1337);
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

  let clusters: number[][] = [Array.from({ length: m }, (_, i) => i)];
  const rootDiameter = Math.max(1e-9, computeClusterScore(clusters[0]));
  const leafSplitScores = new Float64Array(m).fill(rootDiameter);

  while (clusters.length < targetK) {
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
    labels: groupsToLabels(clusters),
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
  for (let i = 0; i < n; i++) {
    if (labels[i] !== -2) continue;
    const neighbors = regionQuery(i);
    if (neighbors.length < minSamples) {
      labels[i] = -1;
      continue;
    }
    labels[i] = clusterId;
    const queue = [...neighbors];
    let qPtr = 0;
    while (qPtr < queue.length) {
      const current = queue[qPtr++];
      if (labels[current] === -1) labels[current] = clusterId;
      if (labels[current] !== -2) continue;
      labels[current] = clusterId;
      const curNeighbors = regionQuery(current);
      if (curNeighbors.length >= minSamples) {
        for (const nb of curNeighbors) {
          if (labels[nb] === -2 || labels[nb] === -1) queue.push(nb);
        }
      }
    }
    clusterId += 1;
  }

  return { labels };
}

function runMeanShiftCore(
  matrix: number[][],
  bandwidth: number,
  binSeeding: boolean
): { labels: number[] } {
  const n = matrix.length;
  if (n === 0) return { labels: [] };
  const d = matrix[0].length;
  const bwSq = bandwidth * bandwidth;

  let seeds: number[][];
  if (binSeeding) {
    const binMap = new Map<string, number[]>();
    const binSize = Math.max(0.25, bandwidth * 0.5);
    for (let i = 0; i < n; i++) {
      const key = matrix[i].map((v) => Math.round(v / binSize)).join(',');
      if (!binMap.has(key)) binMap.set(key, [...matrix[i]]);
    }
    seeds = Array.from(binMap.values()).slice(0, 90);
  } else {
    const step = Math.max(1, Math.floor(n / 90));
    seeds = [];
    for (let i = 0; i < n; i += step) seeds.push([...matrix[i]]);
  }

  const shiftedModes: number[][] = [];
  for (const seedPt of seeds) {
    let cur = [...seedPt];
    for (let iter = 0; iter < 15; iter++) {
      const next = new Array(d).fill(0);
      let weightSum = 0;
      for (let i = 0; i < n; i++) {
        const d2 = sqDist(cur, matrix[i]);
        if (d2 <= bwSq * 2.5) {
          const w = Math.exp(-d2 / (2 * bwSq));
          weightSum += w;
          for (let j = 0; j < d; j++) next[j] += w * matrix[i][j];
        }
      }
      if (weightSum === 0) break;
      for (let j = 0; j < d; j++) next[j] /= weightSum;
      const move = Math.sqrt(sqDist(cur, next));
      cur = next;
      if (move < 1e-3) break;
    }

    let merged = false;
    for (const mode of shiftedModes) {
      if (Math.sqrt(sqDist(mode, cur)) < bandwidth * 0.65) {
        merged = true;
        break;
      }
    }
    if (!merged) shiftedModes.push(cur);
  }

  const activeModes = shiftedModes.length > 0 ? shiftedModes : [matrix[0]];
  const labels = matrix.map((pt) => {
    let best = 0;
    let bestD = Infinity;
    for (let m = 0; m < activeModes.length; m++) {
      const dist = sqDist(pt, activeModes[m]);
      if (dist < bestD) {
        bestD = dist;
        best = m;
      }
    }
    return best;
  });

  return { labels };
}

function runGMMCore(
  matrix: number[][],
  nComponents: number,
  covarianceType: 'Full' | 'Tied' | 'Diag' | 'Spherical',
  maxIter: number,
  seed: number
): { labels: number[]; bic: number } {
  const n = matrix.length;
  if (n === 0) return { labels: [], bic: 0 };
  const d = matrix[0].length;
  const k = Math.min(Math.max(2, nComponents), n);

  let means = runKMeansCore(matrix, k, 'k-means++', 15, seed).centroids;
  const weights = new Array(k).fill(1 / k);
  const vars = Array.from({ length: k }, () => new Array(d).fill(1.0));
  const resp = Array.from({ length: n }, () => new Array(k).fill(1 / k));

  const covPenalty =
    covarianceType === 'Full'
      ? 1.0
      : covarianceType === 'Tied'
        ? 0.92
        : covarianceType === 'Diag'
          ? 0.85
          : 0.78;

  let logLikelihood = 0;
  const iters = Math.min(50, Math.max(5, Math.round(maxIter / 5)));
  for (let iter = 0; iter < iters; iter++) {
    logLikelihood = 0;
    for (let i = 0; i < n; i++) {
      const logs = new Array(k);
      let maxLog = -Infinity;
      for (let c = 0; c < k; c++) {
        let quad = 0;
        let logDet = 0;
        for (let j = 0; j < d; j++) {
          const v = Math.max(0.05, vars[c][j]);
          const diff = matrix[i][j] - means[c][j];
          quad += (diff * diff) / v;
          logDet += Math.log(v);
        }
        const lp = Math.log(Math.max(1e-6, weights[c])) - 0.5 * (logDet + quad * covPenalty);
        logs[c] = lp;
        if (lp > maxLog) maxLog = lp;
      }
      let sumExp = 0;
      for (let c = 0; c < k; c++) {
        const e = Math.exp(logs[c] - maxLog);
        resp[i][c] = e;
        sumExp += e;
      }
      logLikelihood += maxLog + Math.log(sumExp || 1);
      for (let c = 0; c < k; c++) resp[i][c] /= sumExp || 1;
    }

    for (let c = 0; c < k; c++) {
      let nk = 0;
      for (let i = 0; i < n; i++) nk += resp[i][c];
      nk = Math.max(1e-3, nk);
      weights[c] = nk / n;
      for (let j = 0; j < d; j++) {
        let sum = 0;
        for (let i = 0; i < n; i++) sum += resp[i][c] * matrix[i][j];
        means[c][j] = sum / nk;
      }
      for (let j = 0; j < d; j++) {
        let varSum = 0;
        for (let i = 0; i < n; i++) {
          const diff = matrix[i][j] - means[c][j];
          varSum += resp[i][c] * diff * diff;
        }
        vars[c][j] = Math.max(0.08, varSum / nk);
      }
    }
  }

  const labels = resp.map((row) => {
    let best = 0;
    for (let c = 1; c < k; c++) {
      if (row[c] > row[best]) best = c;
    }
    return best;
  });

  const numParams = k * (2 * d + 1) - 1;
  const bic = Math.round(Math.abs(-2 * logLikelihood + numParams * Math.log(Math.max(2, n))));
  return { labels, bic };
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

  // Sampled Silhouette on non-noise points
  const stride = Math.max(1, Math.floor(nonNoiseIndices.length / 260));
  const sampleIndices: number[] = [];
  for (let p = 0; p < nonNoiseIndices.length; p += stride) {
    sampleIndices.push(nonNoiseIndices[p]);
  }

  const clusterSilSums = new Array(k).fill(0);
  const clusterSilCounts = new Array(k).fill(0);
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

  return {
    silhouette: silhouette !== null ? Number(silhouette.toFixed(4)) : null,
    daviesBouldin: Number(daviesBouldin.toFixed(4)),
    calinskiHarabasz: ch !== null ? Number(ch.toFixed(1)) : null,
    ari: ext.ari,
    nmi: ext.nmi,
    clusterSizes,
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

export function executeAlgorithm(
  id: AlgorithmId,
  processed: ProcessedDataset,
  params: AlgorithmParams,
  seed: number
): AlgorithmRunResult {
  const t0 = performance.now();
  let labels: number[] = [];
  let bic: number | undefined;
  let hierarchicalCoeff: number | undefined;
  let dendrogramMerges: DendrogramMerge[] | undefined;
  let name = '';
  let shortLabel = '';
  let paramsSummary = '';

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
  } else if (id === 'hierarchical') {
    const res = runHierarchicalCore(
      processed.matrix,
      params.hierarchical.nClusters,
      params.hierarchical.linkage,
      params.hierarchical.metric
    );
    labels = res.labels;
    dendrogramMerges = res.merges;
    name = `Hierarchical (${params.hierarchical.linkage})`;
    shortLabel = 'Hier';
    const metricUsed = params.hierarchical.linkage === 'Ward' ? 'euclidean' : params.hierarchical.metric;
    paramsSummary = `n_clusters=${params.hierarchical.nClusters}, linkage=${params.hierarchical.linkage.toLowerCase()}, metric=${metricUsed}`;
  } else if (id === 'agnes') {
    const res = runAGNESCore(
      processed.matrix,
      params.agnes.nClusters,
      params.agnes.linkage,
      params.agnes.metric
    );
    labels = res.labels;
    dendrogramMerges = res.merges;
    hierarchicalCoeff = res.agglomerativeCoeff;
    name = `AGNES (${params.agnes.linkage})`;
    shortLabel = 'AGNES';
    const metricUsed = params.agnes.linkage === 'Ward' ? 'euclidean' : params.agnes.metric;
    paramsSummary = `k=${params.agnes.nClusters}, linkage=${params.agnes.linkage.toLowerCase()}, metric=${metricUsed}`;
  } else if (id === 'diana') {
    const res = runDIANACore(
      processed.matrix,
      params.diana.nClusters,
      params.diana.metric,
      params.diana.splitCriterion
    );
    labels = res.labels;
    hierarchicalCoeff = res.divisiveCoeff;
    name = `DIANA (k=${params.diana.nClusters})`;
    shortLabel = 'DIANA';
    paramsSummary = `k=${params.diana.nClusters}, criterion=${params.diana.splitCriterion}, metric=${params.diana.metric}`;
  } else if (id === 'dbscan') {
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
  } else if (id === 'meanshift') {
    const res = runMeanShiftCore(
      processed.matrix,
      params.meanshift.bandwidth,
      params.meanshift.binSeeding
    );
    labels = res.labels;
    name = 'Mean Shift';
    shortLabel = 'MS';
    paramsSummary = `bandwidth=${params.meanshift.bandwidth.toFixed(2)}, bin_seeding=${params.meanshift.binSeeding ? 'True' : 'False'}`;
  } else {
    const res = runGMMCore(
      processed.matrix,
      params.gmm.nComponents,
      params.gmm.covarianceType,
      params.gmm.maxIter,
      seed
    );
    labels = res.labels;
    bic = res.bic;
    name = 'Gaussian Mixture (GMM)';
    shortLabel = 'GMM';
    paramsSummary = `n_components=${params.gmm.nComponents}, covariance=${params.gmm.covarianceType.toLowerCase()}, max_iter=${params.gmm.maxIter}`;
  }

  const runtimeMs = Math.max(8, Math.round(performance.now() - t0));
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

  const elbowCurve =
    id === 'kmeans'
      ? [1, 2, 3, 4, 5, 6, 7].map((kVal) => {
          const km = runKMeansCore(processed.matrix, kVal, 'k-means++', 18, seed);
          return { k: kVal, inertia: Math.round(km.inertia) };
        })
      : [];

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
    bic,
    hierarchicalCoeff,
    runtimeMs,
    compositeScore,
    elbowCurve,
    dendrogramMerges,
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
    gmm: executeAlgorithm('gmm', processed, params, seed),
    hierarchical: executeAlgorithm('hierarchical', processed, params, seed),
    agnes: executeAlgorithm('agnes', processed, params, seed),
    diana: executeAlgorithm('diana', processed, params, seed),
    meanshift: executeAlgorithm('meanshift', processed, params, seed),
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
  if (algoId === 'hierarchical') return { ...params, hierarchical: { ...params.hierarchical, nClusters: k } };
  if (algoId === 'agnes') return { ...params, agnes: { ...params.agnes, nClusters: k } };
  if (algoId === 'diana') return { ...params, diana: { ...params.diana, nClusters: k } };
  if (algoId === 'gmm') return { ...params, gmm: { ...params.gmm, nComponents: k } };
  return params;
}

export const K_COMPATIBLE_ALGORITHMS: Array<{
  id: AlgorithmId;
  name: string;
  shortLabel: string;
}> = [
  { id: 'kmeans', name: 'K-Means', shortLabel: 'KM' },
  { id: 'kmedoids', name: 'K-Medoids (PAM)', shortLabel: 'PAM' },
  { id: 'hierarchical', name: 'Hierarchical', shortLabel: 'Hier' },
  { id: 'agnes', name: 'AGNES', shortLabel: 'AGNES' },
  { id: 'diana', name: 'DIANA', shortLabel: 'DIANA' },
  { id: 'gmm', name: 'Gaussian Mixture (GMM)', shortLabel: 'GMM' },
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
    if (meta.id === 'hierarchical') {
      precomputedLabels = runHierarchicalCore(
        processed.matrix,
        maxK,
        params.hierarchical.linkage,
        params.hierarchical.metric,
        kRange
      ).labelsByK;
    } else if (meta.id === 'agnes') {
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
      let labels: number[] = [];
      if (precomputedLabels?.has(kVal)) {
        labels = precomputedLabels.get(kVal)!;
      } else if (meta.id === 'kmeans') {
        labels = runKMeansCore(
          processed.matrix,
          kVal,
          params.kmeans.initMethod,
          Math.min(120, params.kmeans.maxIter),
          seed
        ).labels;
      } else if (meta.id === 'kmedoids') {
        labels = runKMedoidsCore(
          processed.matrix,
          kVal,
          params.kmedoids.metric,
          15,
          seed
        ).labels;
      } else {
        labels = runGMMCore(
          processed.matrix,
          kVal,
          params.gmm.covarianceType,
          Math.min(80, params.gmm.maxIter),
          seed
        ).labels;
      }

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

  // Compare all Auto-K winners (+ valid non-K algorithms DBSCAN & Mean Shift) globally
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
    (['dbscan', 'meanshift'] as AlgorithmId[]).forEach((id) => {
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
      ? [0.05, 0.1, 0.18, 0.28, 0.4, 0.55]
      : Array.from(
          new Set([
            Number(Math.max(0.15, q(0.2)).toFixed(2)),
            Number(Math.max(0.25, q(0.4)).toFixed(2)),
            Number(Math.max(0.35, q(0.6)).toFixed(2)),
            Number(Math.max(0.5, q(0.8)).toFixed(2)),
            Number(Math.max(0.7, q(0.92)).toFixed(2)),
            0.5,
            0.75,
            1.1,
          ])
        ).sort((a, b) => a - b);

  const epsCandidates = baseEpsCandidates.slice(0, 6);
  const minSampleCandidates = [3, 5, 8, 12].filter((ms) => ms < Math.max(4, n));

  const rawEntries: DbscanGridEntry[] = [];
  for (const eps of epsCandidates) {
    for (const minSamples of minSampleCandidates) {
      const { labels } = runDBSCANCore(matrix, eps, minSamples, metric);
      const uniqueClusters = new Set(labels.filter((l) => l >= 0)).size;
      const noiseCount = labels.filter((l) => l < 0).length;
      const noiseRatio = n > 0 ? noiseCount / n : 1;
      const metrics = computeValidationMetrics(matrix, labels, null);

      rawEntries.push({
        eps,
        minSamples,
        clusterCount: uniqueClusters,
        noiseCount,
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
