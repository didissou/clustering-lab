import {
  ClassificationClassMetric,
  DataRow,
  DatasetInfo,
  DepthCandidate,
  DistanceMetric,
  KnnKCandidate,
  PreprocessingConfig,
  RocCurveData,
  SupervisedAlgorithmId,
  SupervisedConfig,
  SupervisedModelResult,
  SupervisedParams,
  SupervisedSplitData,
  SupervisedTaskType,
} from '../types/clustering';
import { filterOutlierIndices } from './clusteringEngine';

function createRng(seed: number) {
  let s = (seed || 42) >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function shuffledIndices(length: number, rng: () => number): number[] {
  const arr = Array.from({ length }, (_, i) => i);
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

export function getDefaultTargetColumn(dataset: DatasetInfo): string {
  if (dataset.groundTruthColumn && dataset.columns.some((c) => c.name === dataset.groundTruthColumn)) {
    return dataset.groundTruthColumn;
  }
  const targetFlag = dataset.columns.find((c) => c.isTarget);
  if (targetFlag) return targetFlag.name;
  const nonId = dataset.columns.filter((c) => !c.isIdentifier);
  return (nonId[nonId.length - 1] ?? dataset.columns[dataset.columns.length - 1])?.name ?? '';
}

export function detectSupervisedTaskType(
  dataset: DatasetInfo,
  targetColumn: string,
  override: 'auto' | SupervisedTaskType = 'auto'
): SupervisedTaskType {
  if (override !== 'auto') return override;
  const col = dataset.columns.find((c) => c.name === targetColumn);
  if (!col) return 'classification';
  if (!col.isNumeric) return 'classification';
  const distinct = new Set<string>();
  for (const row of dataset.rows) {
    const v = row[targetColumn];
    if (v !== null && v !== undefined && String(v).trim() !== '') {
      distinct.add(String(v));
    }
  }
  // Low-cardinality discrete numeric labels are treated as classification; continuous targets as regression
  return distinct.size <= 10 ? 'classification' : 'regression';
}

function fitTransformStandard(
  train: number[][],
  test: number[][]
): { trainScaled: number[][]; testScaled: number[][] } {
  const nTrain = train.length;
  const d = nTrain > 0 ? train[0].length : 0;
  if (nTrain === 0 || d === 0) {
    return { trainScaled: train.map((r) => [...r]), testScaled: test.map((r) => [...r]) };
  }

  const means = new Array(d).fill(0);
  const stds = new Array(d).fill(1);
  for (let j = 0; j < d; j++) {
    let s = 0;
    for (let i = 0; i < nTrain; i++) s += train[i][j];
    means[j] = s / nTrain;
    let v = 0;
    for (let i = 0; i < nTrain; i++) {
      const diff = train[i][j] - means[j];
      v += diff * diff;
    }
    stds[j] = Math.sqrt(v / nTrain) || 1;
  }

  return {
    trainScaled: train.map((row) => row.map((val, j) => (val - means[j]) / stds[j])),
    testScaled: test.map((row) => row.map((val, j) => (val - means[j]) / stds[j])),
  };
}

export function buildSupervisedSplit(
  dataset: DatasetInfo,
  preprocessing: PreprocessingConfig,
  config: SupervisedConfig,
  seed: number = 42
): SupervisedSplitData {
  const targetColName = config.targetColumn || getDefaultTargetColumn(dataset);
  const taskType = detectSupervisedTaskType(dataset, targetColName, config.taskOverride);

  // Use selected columns excluding identifiers and the target column
  let featureCols = dataset.columns.filter(
    (c) => c.selected && !c.isIdentifier && c.name !== targetColName
  );
  if (featureCols.length === 0) {
    featureCols = dataset.columns.filter((c) => !c.isIdentifier && c.name !== targetColName);
  }
  if (featureCols.length === 0) {
    featureCols = dataset.columns.filter((c) => c.name !== targetColName).slice(0, 1);
  }

  // Filter rows having a valid target value
  let workingRows: DataRow[] = dataset.rows
    .filter((row) => {
      const tv = row[targetColName];
      if (tv === null || tv === undefined || String(tv).trim() === '') return false;
      if (taskType === 'regression' && typeof tv !== 'number' && Number.isNaN(Number(tv))) {
        return false;
      }
      return true;
    })
    .map((r) => ({ ...r }));

  // Handle missing feature values according to preprocessing strategy
  if (preprocessing.missingStrategy === 'drop') {
    workingRows = workingRows.filter((row) =>
      featureCols.every((c) => row[c.name] !== null && row[c.name] !== undefined && String(row[c.name]).trim() !== '')
    );
  } else {
    for (const col of featureCols) {
      if (col.isNumeric) {
        const vals = workingRows
          .map((r) => r[col.name])
          .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
        let fill = 0;
        if (vals.length > 0) {
          if (preprocessing.missingStrategy === 'median') {
            const s = [...vals].sort((a, b) => a - b);
            const m = Math.floor(s.length / 2);
            fill = s.length % 2 === 0 ? (s[m - 1] + s[m]) / 2 : s[m];
          } else {
            fill = vals.reduce((a, b) => a + b, 0) / vals.length;
          }
        }
        for (const r of workingRows) {
          if (r[col.name] === null || r[col.name] === undefined || typeof r[col.name] !== 'number') {
            r[col.name] = Number(fill.toFixed(3));
          }
        }
      } else {
        const counts = new Map<string, number>();
        for (const r of workingRows) {
          const v = r[col.name];
          if (v !== null && v !== undefined && String(v).trim() !== '') {
            const k = String(v);
            counts.set(k, (counts.get(k) ?? 0) + 1);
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
        for (const r of workingRows) {
          if (r[col.name] === null || r[col.name] === undefined || String(r[col.name]).trim() === '') {
            r[col.name] = mode;
          }
        }
      }
    }
  }

  if (preprocessing.outlierStrategy && preprocessing.outlierStrategy !== 'none') {
    const numNames = featureCols.filter((c) => c.isNumeric).map((c) => c.name);
    const keepMask = filterOutlierIndices(workingRows, numNames, preprocessing.outlierStrategy);
    const filtered = workingRows.filter((_, idx) => keepMask[idx]);
    if (filtered.length >= 6) {
      workingRows = filtered;
    }
  }

  // Encode categorical features deterministically for numeric models (KNN & CART) while keeping raw typed values for C4.5
  const catMaps = new Map<string, Map<string, number>>();
  for (const col of featureCols) {
    if (!col.isNumeric) {
      const m = new Map<string, number>();
      let code = 0;
      for (const r of workingRows) {
        const key = String(r[col.name] ?? 'Unknown');
        if (!m.has(key)) m.set(key, code++);
      }
      catMaps.set(col.name, m);
    }
  }

  const rawAll: Array<Array<string | number>> = workingRows.map((r) =>
    featureCols.map((c) => {
      if (c.isNumeric) return Number(r[c.name] ?? 0);
      return String(r[c.name] ?? 'Unknown');
    })
  );

  const numAll: number[][] = workingRows.map((r) =>
    featureCols.map((c) => {
      if (c.isNumeric) return Number(r[c.name] ?? 0);
      return catMaps.get(c.name)?.get(String(r[c.name] ?? 'Unknown')) ?? 0;
    })
  );

  let classLabels: string[] = [];
  let yAll: number[] = [];

  if (taskType === 'classification') {
    const distinct = Array.from(new Set(workingRows.map((r) => String(r[targetColName])))).sort();
    classLabels = distinct;
    const labelToId = new Map<string, number>();
    distinct.forEach((lbl, idx) => labelToId.set(lbl, idx));
    yAll = workingRows.map((r) => labelToId.get(String(r[targetColName])) ?? 0);
  } else {
    yAll = workingRows.map((r) => Number(r[targetColName] ?? 0));
  }

  const n = workingRows.length;
  const rng = createRng(seed);
  const trainIdx: number[] = [];
  const testIdx: number[] = [];

  if (taskType === 'classification' && classLabels.length >= 2) {
    // Stratified train/test split
    const byClass = new Map<number, number[]>();
    for (let i = 0; i < n; i++) {
      const c = yAll[i];
      if (!byClass.has(c)) byClass.set(c, []);
      byClass.get(c)!.push(i);
    }
    byClass.forEach((indices) => {
      const shuf = shuffledIndices(indices.length, rng).map((k) => indices[k]);
      const nTestClass = Math.max(1, Math.round(shuf.length * config.testRatio));
      const splitPt = Math.max(1, shuf.length - nTestClass);
      for (let i = 0; i < splitPt; i++) trainIdx.push(shuf[i]);
      for (let i = splitPt; i < shuf.length; i++) testIdx.push(shuf[i]);
    });
  } else {
    const shuf = shuffledIndices(n, rng);
    const nTest = Math.max(1, Math.round(n * config.testRatio));
    const splitPt = Math.max(1, n - nTest);
    for (let i = 0; i < splitPt; i++) trainIdx.push(shuf[i]);
    for (let i = splitPt; i < n; i++) testIdx.push(shuf[i]);
  }

  const XTrainNumeric = trainIdx.map((i) => numAll[i]);
  const XTestNumeric = testIdx.map((i) => numAll[i]);
  const XTrainRaw = trainIdx.map((i) => rawAll[i]);
  const XTestRaw = testIdx.map((i) => rawAll[i]);
  const yTrain = trainIdx.map((i) => yAll[i]);
  const yTest = testIdx.map((i) => yAll[i]);

  const { trainScaled: XTrainScaled, testScaled: XTestScaled } = fitTransformStandard(
    XTrainNumeric,
    XTestNumeric
  );

  return {
    datasetName: dataset.name,
    targetColumn: targetColName,
    taskType,
    testRatio: config.testRatio,
    cvFolds: config.cvFolds,
    featureNames: featureCols.map((c) => c.name),
    featureIsNumeric: featureCols.map((c) => c.isNumeric),
    classLabels,
    trainSize: trainIdx.length,
    testSize: testIdx.length,
    XTrainScaled,
    XTestScaled,
    XTrainNumeric,
    XTestNumeric,
    XTrainRaw,
    XTestRaw,
    yTrain,
    yTest,
  };
}

// ---------- Distance & KNN ----------

function calcVectorDistance(a: number[], b: number[], metric: DistanceMetric): number {
  if (metric === 'manhattan') {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
    return s;
  }
  if (metric === 'cosine') {
    let dot = 0,
      na = 0,
      nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    const denom = Math.sqrt(na) * Math.sqrt(nb);
    return denom > 1e-12 ? Math.max(0, 1 - dot / denom) : 1;
  }
  let sq = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sq += d * d;
  }
  return Math.sqrt(sq);
}

function predictKNN(
  XTrain: number[][],
  yTrain: number[],
  XTest: number[][],
  k: number,
  metric: DistanceMetric,
  weights: 'uniform' | 'distance',
  taskType: SupervisedTaskType,
  numClasses: number
): { preds: number[]; probs: number[][] } {
  const effK = Math.min(Math.max(1, k), Math.max(1, XTrain.length));
  const preds: number[] = [];
  const probs: number[][] = [];

  for (let i = 0; i < XTest.length; i++) {
    const pt = XTest[i];
    const dists: Array<{ dist: number; target: number }> = [];
    for (let j = 0; j < XTrain.length; j++) {
      dists.push({ dist: calcVectorDistance(pt, XTrain[j], metric), target: yTrain[j] });
    }
    dists.sort((a, b) => a.dist - b.dist);
    const neighbors = dists.slice(0, effK);

    if (taskType === 'regression') {
      let num = 0;
      let den = 0;
      for (const nb of neighbors) {
        const w = weights === 'distance' ? 1 / (nb.dist + 1e-6) : 1;
        num += w * nb.target;
        den += w;
      }
      preds.push(den > 0 ? num / den : 0);
      probs.push([]);
    } else {
      const scores = new Array(numClasses).fill(0);
      let totalW = 0;
      for (const nb of neighbors) {
        const w = weights === 'distance' ? 1 / (nb.dist + 1e-6) : 1;
        if (nb.target >= 0 && nb.target < numClasses) {
          scores[nb.target] += w;
          totalW += w;
        }
      }
      const probRow = scores.map((s) => (totalW > 0 ? s / totalW : 1 / numClasses));
      let bestC = 0;
      for (let c = 1; c < numClasses; c++) {
        if (probRow[c] > probRow[bestC]) bestC = c;
      }
      preds.push(bestC);
      probs.push(probRow);
    }
  }

  return { preds, probs };
}

// ---------- Quinlan C4.5 Decision Tree (Entropy + Information Gain + SplitInfo = Gain Ratio) ----------

interface C45Node {
  isLeaf: boolean;
  prediction: number;
  probs: number[];
  featureIdx?: number;
  featureName?: string;
  isNumeric?: boolean;
  threshold?: number;
  left?: C45Node;
  right?: C45Node;
  children?: Map<string, C45Node>;
}

function entropyFromCounts(counts: number[], total: number): number {
  if (total <= 0) return 0;
  let h = 0;
  for (let i = 0; i < counts.length; i++) {
    if (counts[i] > 0) {
      const p = counts[i] / total;
      h -= p * Math.log2(p);
    }
  }
  return h;
}

function trainC45Tree(
  X: Array<Array<string | number>>,
  y: number[],
  numClasses: number,
  featureNames: string[],
  featureIsNumeric: boolean[],
  maxDepth: number,
  minSamplesSplit: number,
  minGainRatio: number
): { root: C45Node; depth: number; leaves: number; importances: number[]; rootRule: string } {
  const importances = new Array(featureNames.length).fill(0);
  let maxTreeDepth = 1;
  let leafCount = 0;

  const makeLeaf = (indices: number[], depth: number): C45Node => {
    maxTreeDepth = Math.max(maxTreeDepth, depth);
    leafCount += 1;
    const counts = new Array(numClasses).fill(0);
    for (const i of indices) counts[y[i]] += 1;
    let bestC = 0;
    for (let c = 1; c < numClasses; c++) {
      if (counts[c] > counts[bestC]) bestC = c;
    }
    // Laplace-smoothed class probabilities
    const denom = indices.length + numClasses;
    const probs = counts.map((cnt) => (cnt + 1) / (denom || 1));
    return { isLeaf: true, prediction: bestC, probs };
  };

  interface SplitCandidate {
    featureIdx: number;
    isNumeric: boolean;
    infoGain: number;
    gainRatio: number;
    threshold?: number;
    leftIdx?: number[];
    rightIdx?: number[];
    groups?: Map<string, number[]>;
  }

  const build = (indices: number[], depth: number): C45Node => {
    if (indices.length === 0) {
      return {
        isLeaf: true,
        prediction: 0,
        probs: new Array(numClasses).fill(1 / Math.max(1, numClasses)),
      };
    }

    const counts = new Array(numClasses).fill(0);
    for (const i of indices) counts[y[i]] += 1;
    const nonZero = counts.filter((c) => c > 0).length;
    if (nonZero <= 1 || depth >= maxDepth || indices.length < minSamplesSplit) {
      return makeLeaf(indices, depth);
    }

    const n = indices.length;
    const baseEntropy = entropyFromCounts(counts, n);
    const candidates: SplitCandidate[] = [];

    for (let f = 0; f < featureNames.length; f++) {
      if (featureIsNumeric[f]) {
        const pairs = indices
          .map((idx) => ({ val: Number(X[idx][f]), cls: y[idx], idx }))
          .sort((a, b) => a.val - b.val);

        // Identify boundary midpoints where adjacent values differ
        const rawThresholds: number[] = [];
        for (let i = 0; i < pairs.length - 1; i++) {
          if (pairs[i].val < pairs[i + 1].val && pairs[i].cls !== pairs[i + 1].cls) {
            rawThresholds.push((pairs[i].val + pairs[i + 1].val) / 2);
          }
        }
        // Cap candidate thresholds to 24 quantiles for speed without losing boundary precision
        let thresholds = rawThresholds;
        if (thresholds.length > 24) {
          const step = thresholds.length / 24;
          const sub: number[] = [];
          for (let q = 0; q < 24; q++) sub.push(thresholds[Math.floor(q * step)]);
          thresholds = sub;
        }

        let bestNum: SplitCandidate | null = null;
        for (const t of thresholds) {
          const leftCounts = new Array(numClasses).fill(0);
          const rightCounts = new Array(numClasses).fill(0);
          let nLeft = 0;
          let nRight = 0;
          for (const p of pairs) {
            if (p.val <= t) {
              leftCounts[p.cls] += 1;
              nLeft += 1;
            } else {
              rightCounts[p.cls] += 1;
              nRight += 1;
            }
          }
          if (nLeft === 0 || nRight === 0) continue;
          const hAfter =
            (nLeft / n) * entropyFromCounts(leftCounts, nLeft) +
            (nRight / n) * entropyFromCounts(rightCounts, nRight);
          const ig = baseEntropy - hAfter;
          if (ig <= 1e-9) continue;
          const pL = nLeft / n;
          const pR = nRight / n;
          const splitInfo = -(pL * Math.log2(pL) + pR * Math.log2(pR));
          const gr = splitInfo > 1e-9 ? ig / splitInfo : 0;

          if (!bestNum || gr > bestNum.gainRatio) {
            bestNum = {
              featureIdx: f,
              isNumeric: true,
              infoGain: ig,
              gainRatio: gr,
              threshold: t,
            };
          }
        }
        if (bestNum) {
          const leftIdx: number[] = [];
          const rightIdx: number[] = [];
          for (const idx of indices) {
            if (Number(X[idx][f]) <= bestNum.threshold!) leftIdx.push(idx);
            else rightIdx.push(idx);
          }
          bestNum.leftIdx = leftIdx;
          bestNum.rightIdx = rightIdx;
          candidates.push(bestNum);
        }
      } else {
        // Multi-way categorical split (native C4.5)
        const groups = new Map<string, number[]>();
        for (const idx of indices) {
          const key = String(X[idx][f]);
          if (!groups.has(key)) groups.set(key, []);
          groups.get(key)!.push(idx);
        }
        if (groups.size < 2) continue;

        let hAfter = 0;
        let splitInfo = 0;
        groups.forEach((grp) => {
          const cCounts = new Array(numClasses).fill(0);
          for (const idx of grp) cCounts[y[idx]] += 1;
          const p = grp.length / n;
          hAfter += p * entropyFromCounts(cCounts, grp.length);
          splitInfo -= p * Math.log2(p);
        });
        const ig = baseEntropy - hAfter;
        const gr = splitInfo > 1e-9 ? ig / splitInfo : 0;
        if (ig > 1e-9 && gr > 0) {
          candidates.push({
            featureIdx: f,
            isNumeric: false,
            infoGain: ig,
            gainRatio: gr,
            groups,
          });
        }
      }
    }

    if (candidates.length === 0) {
      return makeLeaf(indices, depth);
    }

    // Quinlan C4.5 rule: prefer tests whose Information Gain >= average IG
    const avgIG = candidates.reduce((s, c) => s + c.infoGain, 0) / candidates.length;
    const aboveAvg = candidates.filter((c) => c.infoGain >= avgIG - 1e-9);
    const pool = aboveAvg.length > 0 ? aboveAvg : candidates;
    pool.sort((a, b) => b.gainRatio - a.gainRatio);
    const chosen = pool[0];

    if (chosen.gainRatio < minGainRatio) {
      return makeLeaf(indices, depth);
    }

    importances[chosen.featureIdx] += chosen.infoGain * n;

    // Fallback leaf metadata for unseen categories at inference time
    const fallbackCounts = counts;
    const denom = n + numClasses;
    const nodeProbs = fallbackCounts.map((cnt) => (cnt + 1) / (denom || 1));
    let majorityC = 0;
    for (let c = 1; c < numClasses; c++) {
      if (fallbackCounts[c] > fallbackCounts[majorityC]) majorityC = c;
    }

    if (chosen.isNumeric) {
      return {
        isLeaf: false,
        prediction: majorityC,
        probs: nodeProbs,
        featureIdx: chosen.featureIdx,
        featureName: featureNames[chosen.featureIdx],
        isNumeric: true,
        threshold: chosen.threshold,
        left: build(chosen.leftIdx!, depth + 1),
        right: build(chosen.rightIdx!, depth + 1),
      };
    }

    const childMap = new Map<string, C45Node>();
    chosen.groups!.forEach((grpIdx, catKey) => {
      childMap.set(catKey, build(grpIdx, depth + 1));
    });

    return {
      isLeaf: false,
      prediction: majorityC,
      probs: nodeProbs,
      featureIdx: chosen.featureIdx,
      featureName: featureNames[chosen.featureIdx],
      isNumeric: false,
      children: childMap,
    };
  };

  const root = build(
    Array.from({ length: X.length }, (_, i) => i),
    1
  );

  const totalImp = importances.reduce((a, b) => a + b, 0) || 1;
  const normImportances = importances.map((v) => Number((v / totalImp).toFixed(4)));

  let rootRule = 'Single leaf node';
  if (!root.isLeaf) {
    rootRule = root.isNumeric
      ? `${root.featureName} <= ${root.threshold?.toFixed(3)}`
      : `${root.featureName} in {${Array.from(root.children?.keys() ?? []).slice(0, 4).join(', ')}}`;
  }

  return { root, depth: maxTreeDepth, leaves: leafCount, importances: normImportances, rootRule };
}

function predictC45Row(node: C45Node, row: Array<string | number>): { pred: number; probs: number[] } {
  let cur = node;
  let guard = 0;
  while (!cur.isLeaf && cur.featureIdx !== undefined && guard++ < 64) {
    if (cur.isNumeric) {
      const val = Number(row[cur.featureIdx]);
      const next = val <= (cur.threshold ?? 0) ? cur.left : cur.right;
      if (!next || next === cur) break;
      cur = next;
    } else {
      const key = String(row[cur.featureIdx]);
      const next = cur.children?.get(key);
      if (!next || next === cur) {
        return { pred: cur.prediction, probs: cur.probs };
      }
      cur = next;
    }
  }
  return { pred: cur.prediction, probs: cur.probs };
}

// ---------- CART Binary Decision Tree (Gini Classification & MSE Regression) ----------

interface CARTNode {
  isLeaf: boolean;
  prediction: number;
  probs: number[];
  featureIdx?: number;
  featureName?: string;
  threshold?: number;
  left?: CARTNode;
  right?: CARTNode;
}

function trainCARTTree(
  X: number[][],
  y: number[],
  taskType: SupervisedTaskType,
  numClasses: number,
  featureNames: string[],
  maxDepth: number,
  minSamplesSplit: number,
  minSamplesLeaf: number
): { root: CARTNode; depth: number; leaves: number; importances: number[]; rootRule: string } {
  const importances = new Array(featureNames.length).fill(0);
  let maxTreeDepth = 1;
  let leafCount = 0;

  const giniFromCounts = (counts: number[], total: number): number => {
    if (total <= 0) return 0;
    let sumSq = 0;
    for (let c = 0; c < counts.length; c++) {
      const p = counts[c] / total;
      sumSq += p * p;
    }
    return 1 - sumSq;
  };

  const makeLeaf = (indices: number[], depth: number): CARTNode => {
    maxTreeDepth = Math.max(maxTreeDepth, depth);
    leafCount += 1;
    if (taskType === 'regression') {
      const mean = indices.reduce((s, i) => s + y[i], 0) / Math.max(1, indices.length);
      return { isLeaf: true, prediction: mean, probs: [] };
    }
    const counts = new Array(numClasses).fill(0);
    for (const i of indices) counts[y[i]] += 1;
    let bestC = 0;
    for (let c = 1; c < numClasses; c++) {
      if (counts[c] > counts[bestC]) bestC = c;
    }
    const denom = indices.length + numClasses;
    return {
      isLeaf: true,
      prediction: bestC,
      probs: counts.map((cnt) => (cnt + 1) / (denom || 1)),
    };
  };

  const build = (indices: number[], depth: number): CARTNode => {
    if (indices.length === 0) {
      return {
        isLeaf: true,
        prediction: 0,
        probs: taskType === 'classification' ? new Array(numClasses).fill(1 / Math.max(1, numClasses)) : [],
      };
    }

    if (depth >= maxDepth || indices.length < minSamplesSplit) {
      return makeLeaf(indices, depth);
    }

    const n = indices.length;
    let parentImpurity = 0;
    if (taskType === 'classification') {
      const counts = new Array(numClasses).fill(0);
      for (const i of indices) counts[y[i]] += 1;
      if (counts.filter((c) => c > 0).length <= 1) return makeLeaf(indices, depth);
      parentImpurity = giniFromCounts(counts, n);
    } else {
      const mean = indices.reduce((s, i) => s + y[i], 0) / n;
      parentImpurity = indices.reduce((s, i) => s + (y[i] - mean) ** 2, 0) / n;
      if (parentImpurity <= 1e-10) return makeLeaf(indices, depth);
    }

    let bestGain = 0;
    let bestFeat = -1;
    let bestThresh = 0;

    for (let f = 0; f < featureNames.length; f++) {
      const vals = Array.from(new Set(indices.map((i) => X[i][f]))).sort((a, b) => a - b);
      if (vals.length < 2) continue;

      let thresholds: number[] = [];
      for (let i = 0; i < vals.length - 1; i++) {
        thresholds.push((vals[i] + vals[i + 1]) / 2);
      }
      if (thresholds.length > 24) {
        const step = thresholds.length / 24;
        const sub: number[] = [];
        for (let q = 0; q < 24; q++) sub.push(thresholds[Math.floor(q * step)]);
        thresholds = sub;
      }

      for (const t of thresholds) {
        if (taskType === 'classification') {
          const leftC = new Array(numClasses).fill(0);
          const rightC = new Array(numClasses).fill(0);
          let nL = 0;
          let nR = 0;
          for (const idx of indices) {
            if (X[idx][f] <= t) {
              leftC[y[idx]] += 1;
              nL += 1;
            } else {
              rightC[y[idx]] += 1;
              nR += 1;
            }
          }
          if (nL < minSamplesLeaf || nR < minSamplesLeaf) continue;
          const imp = (nL / n) * giniFromCounts(leftC, nL) + (nR / n) * giniFromCounts(rightC, nR);
          const gain = parentImpurity - imp;
          if (gain > bestGain) {
            bestGain = gain;
            bestFeat = f;
            bestThresh = t;
          }
        } else {
          let sumL = 0,
            sumSqL = 0,
            nL = 0;
          let sumR = 0,
            sumSqR = 0,
            nR = 0;
          for (const idx of indices) {
            const target = y[idx];
            if (X[idx][f] <= t) {
              sumL += target;
              sumSqL += target * target;
              nL += 1;
            } else {
              sumR += target;
              sumSqR += target * target;
              nR += 1;
            }
          }
          if (nL < minSamplesLeaf || nR < minSamplesLeaf) continue;
          const varL = Math.max(0, sumSqL / nL - (sumL / nL) ** 2);
          const varR = Math.max(0, sumSqR / nR - (sumR / nR) ** 2);
          const mseAfter = (nL / n) * varL + (nR / n) * varR;
          const gain = parentImpurity - mseAfter;
          if (gain > bestGain) {
            bestGain = gain;
            bestFeat = f;
            bestThresh = t;
          }
        }
      }
    }

    if (bestFeat < 0 || bestGain <= 1e-9) {
      return makeLeaf(indices, depth);
    }

    const leftIdx: number[] = [];
    const rightIdx: number[] = [];
    for (const idx of indices) {
      if (X[idx][bestFeat] <= bestThresh) leftIdx.push(idx);
      else rightIdx.push(idx);
    }

    importances[bestFeat] += bestGain * n;

    return {
      isLeaf: false,
      prediction: 0,
      probs: [],
      featureIdx: bestFeat,
      featureName: featureNames[bestFeat],
      threshold: bestThresh,
      left: build(leftIdx, depth + 1),
      right: build(rightIdx, depth + 1),
    };
  };

  const root = build(
    Array.from({ length: X.length }, (_, i) => i),
    1
  );

  const totalImp = importances.reduce((a, b) => a + b, 0) || 1;
  const normImp = importances.map((v) => Number((v / totalImp).toFixed(4)));
  const rootRule =
    !root.isLeaf && root.featureName
      ? `${root.featureName} <= ${root.threshold?.toFixed(3)}`
      : 'Single leaf node';

  return { root, depth: maxTreeDepth, leaves: leafCount, importances: normImp, rootRule };
}

function predictCARTRow(node: CARTNode, row: number[]): { pred: number; probs: number[] } {
  let cur = node;
  let guard = 0;
  while (!cur.isLeaf && cur.featureIdx !== undefined && guard++ < 64) {
    const next = row[cur.featureIdx] <= (cur.threshold ?? 0) ? cur.left : cur.right;
    if (!next || next === cur) break;
    cur = next;
  }
  return { pred: cur.prediction, probs: cur.probs };
}

// ---------- Supervised Metrics ----------

function computeClassificationMetrics(
  yTrue: number[],
  yPred: number[],
  yProbs: number[][],
  classLabels: string[]
) {
  const n = yTrue.length;
  const cCount = Math.max(1, classLabels.length);
  const cm: number[][] = Array.from({ length: cCount }, () => new Array(cCount).fill(0));
  let correct = 0;

  for (let i = 0; i < n; i++) {
    const t = Math.min(cCount - 1, Math.max(0, yTrue[i]));
    const p = Math.min(cCount - 1, Math.max(0, yPred[i]));
    cm[t][p] += 1;
    if (t === p) correct += 1;
  }

  const accuracy = n > 0 ? correct / n : 0;
  const report: ClassificationClassMetric[] = [];
  let sumP = 0;
  let sumR = 0;
  let sumF1 = 0;

  for (let c = 0; c < cCount; c++) {
    const tp = cm[c][c];
    let fp = 0;
    let fn = 0;
    let support = 0;
    for (let r = 0; r < cCount; r++) {
      support += cm[c][r];
      if (r !== c) {
        fp += cm[r][c];
        fn += cm[c][r];
      }
    }
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    sumP += precision;
    sumR += recall;
    sumF1 += f1;
    report.push({
      label: classLabels[c] ?? `Class ${c}`,
      precision: Number(precision.toFixed(4)),
      recall: Number(recall.toFixed(4)),
      f1Score: Number(f1.toFixed(4)),
      support,
    });
  }

  // Compute exact ROC Curves & OvR macro ROC-AUC when >= 2 classes exist
  const rocCurves: RocCurveData[] = [];
  let rocAuc: number | null = null;

  if (cCount >= 2 && yProbs.length === n && yProbs[0]?.length === cCount) {
    const classesToCompute = cCount === 2 ? [1] : Array.from({ length: cCount }, (_, i) => i);
    const aucs: number[] = [];

    for (const cIdx of classesToCompute) {
      const pairs = yTrue.map((yt, idx) => ({
        score: yProbs[idx]?.[cIdx] ?? 0,
        pos: yt === cIdx ? 1 : 0,
      }));
      const posTotal = pairs.reduce((s, p) => s + p.pos, 0);
      const negTotal = n - posTotal;
      if (posTotal === 0 || negTotal === 0) continue;

      pairs.sort((a, b) => b.score - a.score);
      const pts: Array<{ fpr: number; tpr: number }> = [{ fpr: 0, tpr: 0 }];
      let tp = 0;
      let fp = 0;
      for (let i = 0; i < pairs.length; i++) {
        if (pairs[i].pos === 1) tp += 1;
        else fp += 1;
        if (i === pairs.length - 1 || pairs[i].score !== pairs[i + 1].score) {
          pts.push({ fpr: fp / negTotal, tpr: tp / posTotal });
        }
      }

      let auc = 0;
      for (let i = 1; i < pts.length; i++) {
        auc += (pts[i].fpr - pts[i - 1].fpr) * ((pts[i].tpr + pts[i - 1].tpr) / 2);
      }
      aucs.push(auc);
      rocCurves.push({
        classLabel: classLabels[cIdx] ?? `Class ${cIdx}`,
        auc: Number(auc.toFixed(4)),
        points: pts,
      });
    }

    if (aucs.length > 0) {
      rocAuc = Number((aucs.reduce((a, b) => a + b, 0) / aucs.length).toFixed(4));
    }
  }

  return {
    accuracy: Number(accuracy.toFixed(4)),
    precision: Number((sumP / cCount).toFixed(4)),
    recall: Number((sumR / cCount).toFixed(4)),
    f1Score: Number((sumF1 / cCount).toFixed(4)),
    rocAuc,
    confusionMatrix: cm,
    classificationReport: report,
    rocCurves,
  };
}

function computeRegressionMetrics(yTrue: number[], yPred: number[]) {
  const n = Math.min(yTrue.length, yPred.length);
  if (n === 0) {
    return { mae: 0, mse: 0, rmse: 0, r2Score: 0, points: [] };
  }
  let absSum = 0;
  let sqSum = 0;
  const meanY = yTrue.reduce((a, b) => a + b, 0) / n;
  let sst = 0;
  const points: Array<{ actual: number; predicted: number }> = [];

  for (let i = 0; i < n; i++) {
    const err = yTrue[i] - yPred[i];
    absSum += Math.abs(err);
    sqSum += err * err;
    sst += (yTrue[i] - meanY) ** 2;
    points.push({ actual: Number(yTrue[i].toFixed(3)), predicted: Number(yPred[i].toFixed(3)) });
  }
  const mae = absSum / n;
  const mse = sqSum / n;
  const rmse = Math.sqrt(mse);
  const r2Score = sst > 1e-12 ? 1 - sqSum / sst : 0;

  return {
    mae: Number(mae.toFixed(4)),
    mse: Number(mse.toFixed(4)),
    rmse: Number(rmse.toFixed(4)),
    r2Score: Number(r2Score.toFixed(4)),
    points,
  };
}

function buildCVFoldAssignments(
  yTrain: number[],
  taskType: SupervisedTaskType,
  folds: number,
  seed: number
): number[] {
  const n = yTrain.length;
  const rng = createRng(seed + 77);
  const foldAssign = new Array(n).fill(0);

  if (taskType === 'classification') {
    const byClass = new Map<number, number[]>();
    for (let i = 0; i < n; i++) {
      const c = yTrain[i];
      if (!byClass.has(c)) byClass.set(c, []);
      byClass.get(c)!.push(i);
    }
    let cursor = 0;
    byClass.forEach((idxs) => {
      const shuf = shuffledIndices(idxs.length, rng).map((k) => idxs[k]);
      for (const idx of shuf) {
        foldAssign[idx] = cursor % folds;
        cursor += 1;
      }
    });
  } else {
    const shuf = shuffledIndices(n, rng);
    shuf.forEach((idx, pos) => {
      foldAssign[idx] = pos % folds;
    });
  }
  return foldAssign;
}

function runCrossValidation(
  algoId: SupervisedAlgorithmId,
  split: SupervisedSplitData,
  params: SupervisedParams,
  seed: number
): { cvMean: number | null; cvStd: number | null } {
  const n = split.yTrain.length;
  const folds = Math.min(split.cvFolds, Math.max(2, Math.floor(n / 2)));
  if (n < 6 || folds < 2) return { cvMean: null, cvStd: null };
  if (algoId === 'c45' && split.taskType === 'regression') return { cvMean: null, cvStd: null };

  const foldAssign = buildCVFoldAssignments(split.yTrain, split.taskType, folds, seed);

  const foldScores: number[] = [];
  const cCount = Math.max(1, split.classLabels.length);

  for (let f = 0; f < folds; f++) {
    const trIdx: number[] = [];
    const valIdx: number[] = [];
    for (let i = 0; i < n; i++) {
      if (foldAssign[i] === f) valIdx.push(i);
      else trIdx.push(i);
    }
    if (trIdx.length === 0 || valIdx.length === 0) continue;

    const yTr = trIdx.map((i) => split.yTrain[i]);
    const yVal = valIdx.map((i) => split.yTrain[i]);
    let preds: number[] = [];

    if (algoId === 'knn') {
      const { trainScaled, testScaled } = fitTransformStandard(
        trIdx.map((i) => split.XTrainNumeric[i]),
        valIdx.map((i) => split.XTrainNumeric[i])
      );
      preds = predictKNN(
        trainScaled,
        yTr,
        testScaled,
        params.knn.k,
        params.knn.metric,
        params.knn.weights,
        split.taskType,
        cCount
      ).preds;
    } else if (algoId === 'c45') {
      const tree = trainC45Tree(
        trIdx.map((i) => split.XTrainRaw[i]),
        yTr,
        cCount,
        split.featureNames,
        split.featureIsNumeric,
        params.c45.maxDepth,
        params.c45.minSamplesSplit,
        params.c45.minGainRatio
      );
      preds = valIdx.map((i) => predictC45Row(tree.root, split.XTrainRaw[i]).pred);
    } else {
      const tree = trainCARTTree(
        trIdx.map((i) => split.XTrainNumeric[i]),
        yTr,
        split.taskType,
        cCount,
        split.featureNames,
        params.cart.maxDepth,
        params.cart.minSamplesSplit,
        params.cart.minSamplesLeaf
      );
      preds = valIdx.map((i) => predictCARTRow(tree.root, split.XTrainNumeric[i]).pred);
    }

    if (split.taskType === 'classification') {
      let ok = 0;
      for (let i = 0; i < yVal.length; i++) if (preds[i] === yVal[i]) ok += 1;
      foldScores.push(ok / yVal.length);
    } else {
      const reg = computeRegressionMetrics(yVal, preds);
      foldScores.push(reg.r2Score);
    }
  }

  if (foldScores.length === 0) return { cvMean: null, cvStd: null };
  const mean = foldScores.reduce((a, b) => a + b, 0) / foldScores.length;
  const variance = foldScores.reduce((s, v) => s + (v - mean) ** 2, 0) / foldScores.length;
  return {
    cvMean: Number(mean.toFixed(4)),
    cvStd: Number(Math.sqrt(variance).toFixed(4)),
  };
}

export function optimizeKnnBestK(
  split: SupervisedSplitData,
  metric: DistanceMetric,
  weights: 'uniform' | 'distance',
  seed: number = 42,
  minK: number = 1,
  maxK: number = 21
): {
  bestK: number;
  bestCvMean: number | null;
  bestCvStd: number | null;
  candidates: KnnKCandidate[];
} {
  const n = split.yTrain.length;
  const folds = Math.max(2, Math.min(split.cvFolds, n));
  if (n < 4) {
    return {
      bestK: Math.max(1, Math.min(3, n)),
      bestCvMean: null,
      bestCvStd: null,
      candidates: [],
    };
  }

  // Guard large datasets so KNN CV sweep never stalls the UI thread
  const maxCvRows = 500;
  let evalIndices: number[];
  if (n > maxCvRows) {
    const stride = n / maxCvRows;
    evalIndices = [];
    for (let s = 0; s < maxCvRows; s++) {
      evalIndices.push(Math.min(n - 1, Math.floor(s * stride)));
    }
  } else {
    evalIndices = Array.from({ length: n }, (_, i) => i);
  }

  const evalY = evalIndices.map((idx) => split.yTrain[idx]);
  const evalX = evalIndices.map((idx) => split.XTrainNumeric[idx]);
  const nEval = evalY.length;
  const foldAssign = buildCVFoldAssignments(evalY, split.taskType, folds, seed);
  const cCount = Math.max(1, split.classLabels.length);

  interface FoldCache {
    yVal: number[];
    sortedNeighbors: Array<Array<{ dist: number; target: number }>>;
    maxTrainLen: number;
  }

  const foldCaches: FoldCache[] = [];
  let minFoldTrainLen = nEval;

  for (let f = 0; f < folds; f++) {
    const trIdx: number[] = [];
    const valIdx: number[] = [];
    for (let i = 0; i < nEval; i++) {
      if (foldAssign[i] === f) valIdx.push(i);
      else trIdx.push(i);
    }
    if (trIdx.length === 0 || valIdx.length === 0) continue;

    minFoldTrainLen = Math.min(minFoldTrainLen, trIdx.length);
    const yTr = trIdx.map((i) => evalY[i]);
    const yVal = valIdx.map((i) => evalY[i]);

    const { trainScaled, testScaled } = fitTransformStandard(
      trIdx.map((i) => evalX[i]),
      valIdx.map((i) => evalX[i])
    );

    const sortedNeighbors: Array<Array<{ dist: number; target: number }>> = [];
    for (let i = 0; i < testScaled.length; i++) {
      const pt = testScaled[i];
      const dists: Array<{ dist: number; target: number }> = new Array(trainScaled.length);
      for (let j = 0; j < trainScaled.length; j++) {
        dists[j] = { dist: calcVectorDistance(pt, trainScaled[j], metric), target: yTr[j] };
      }
      dists.sort((a, b) => a.dist - b.dist);
      sortedNeighbors.push(dists);
    }

    foldCaches.push({ yVal, sortedNeighbors, maxTrainLen: trIdx.length });
  }

  const upperK = Math.max(minK, Math.min(maxK, minFoldTrainLen));
  const candidates: KnnKCandidate[] = [];

  for (let k = minK; k <= upperK; k++) {
    const foldScores: number[] = [];
    for (const fc of foldCaches) {
      const preds: number[] = [];
      for (let i = 0; i < fc.sortedNeighbors.length; i++) {
        const neighbors = fc.sortedNeighbors[i].slice(0, k);
        if (split.taskType === 'regression') {
          let num = 0;
          let den = 0;
          for (const nb of neighbors) {
            const w = weights === 'distance' ? 1 / (nb.dist + 1e-6) : 1;
            num += w * nb.target;
            den += w;
          }
          preds.push(den > 0 ? num / den : 0);
        } else {
          const scores = new Array(cCount).fill(0);
          for (const nb of neighbors) {
            const w = weights === 'distance' ? 1 / (nb.dist + 1e-6) : 1;
            if (nb.target >= 0 && nb.target < cCount) scores[nb.target] += w;
          }
          let bestC = 0;
          for (let c = 1; c < cCount; c++) {
            if (scores[c] > scores[bestC]) bestC = c;
          }
          preds.push(bestC);
        }
      }

      if (split.taskType === 'classification') {
        let ok = 0;
        for (let i = 0; i < fc.yVal.length; i++) if (preds[i] === fc.yVal[i]) ok += 1;
        foldScores.push(ok / fc.yVal.length);
      } else {
        foldScores.push(computeRegressionMetrics(fc.yVal, preds).r2Score);
      }
    }

    if (foldScores.length > 0) {
      const mean = foldScores.reduce((a, b) => a + b, 0) / foldScores.length;
      const variance = foldScores.reduce((s, v) => s + (v - mean) ** 2, 0) / foldScores.length;
      candidates.push({
        k,
        cvMean: Number(mean.toFixed(4)),
        cvStd: Number(Math.sqrt(variance).toFixed(4)),
      });
    }
  }

  if (candidates.length === 0) {
    return { bestK: 5, bestCvMean: null, bestCvStd: null, candidates: [] };
  }

  const ranked = [...candidates].sort((a, b) => {
    if (Math.abs(b.cvMean - a.cvMean) > 1e-6) return b.cvMean - a.cvMean;
    if (Math.abs(a.cvStd - b.cvStd) > 1e-6) return a.cvStd - b.cvStd;
    // Slight preference for k >= 3 over noisy k=1/2 on exact ties
    const aSmooth = a.k >= 3 ? 0 : 1;
    const bSmooth = b.k >= 3 ? 0 : 1;
    if (aSmooth !== bSmooth) return aSmooth - bSmooth;
    return a.k - b.k;
  });

  const best = ranked[0];
  return {
    bestK: best.k,
    bestCvMean: best.cvMean,
    bestCvStd: best.cvStd,
    candidates,
  };
}

export function optimizeTreeMaxDepth(
  algoId: 'c45' | 'cart',
  split: SupervisedSplitData,
  params: SupervisedParams,
  seed: number = 42
): {
  bestDepth: number;
  bestCvMean: number | null;
  bestCvStd: number | null;
  candidates: DepthCandidate[];
} {
  const fallbackDepth = algoId === 'c45' ? params.c45.maxDepth : params.cart.maxDepth;
  if (algoId === 'c45' && split.taskType === 'regression') {
    return { bestDepth: fallbackDepth, bestCvMean: null, bestCvStd: null, candidates: [] };
  }

  const n = split.yTrain.length;
  const folds = Math.max(2, Math.min(split.cvFolds, Math.floor(n / 2)));
  if (n < 6 || folds < 2) {
    return { bestDepth: fallbackDepth, bestCvMean: null, bestCvStd: null, candidates: [] };
  }

  // Deterministic row subsample guard for fast UI responsiveness on large datasets
  const maxCvRows = 450;
  let evalIndices: number[];
  if (n > maxCvRows) {
    const stride = n / maxCvRows;
    evalIndices = [];
    for (let s = 0; s < maxCvRows; s++) {
      evalIndices.push(Math.min(n - 1, Math.floor(s * stride)));
    }
  } else {
    evalIndices = Array.from({ length: n }, (_, i) => i);
  }

  const evalY = evalIndices.map((idx) => split.yTrain[idx]);
  const evalXNum = evalIndices.map((idx) => split.XTrainNumeric[idx]);
  const evalXRaw = evalIndices.map((idx) => split.XTrainRaw[idx]);
  const nEval = evalY.length;
  const foldAssign = buildCVFoldAssignments(evalY, split.taskType, folds, seed);
  const cCount = Math.max(1, split.classLabels.length);

  const foldSplits: Array<{
    xNumTr: number[][];
    xNumVal: number[][];
    xRawTr: Array<Array<string | number>>;
    xRawVal: Array<Array<string | number>>;
    yTr: number[];
    yVal: number[];
  }> = [];

  for (let f = 0; f < folds; f++) {
    const xNumTr: number[][] = [];
    const xNumVal: number[][] = [];
    const xRawTr: Array<Array<string | number>> = [];
    const xRawVal: Array<Array<string | number>> = [];
    const yTr: number[] = [];
    const yVal: number[] = [];
    for (let i = 0; i < nEval; i++) {
      if (foldAssign[i] === f) {
        xNumVal.push(evalXNum[i]);
        xRawVal.push(evalXRaw[i]);
        yVal.push(evalY[i]);
      } else {
        xNumTr.push(evalXNum[i]);
        xRawTr.push(evalXRaw[i]);
        yTr.push(evalY[i]);
      }
    }
    if (yTr.length > 0 && yVal.length > 0) {
      foldSplits.push({ xNumTr, xNumVal, xRawTr, xRawVal, yTr, yVal });
    }
  }

  const maxCandidate = algoId === 'c45' ? 12 : 14;
  const candidates: DepthCandidate[] = [];

  for (let depth = 2; depth <= maxCandidate; depth++) {
    const foldScores: number[] = [];
    for (const fs of foldSplits) {
      let preds: number[];
      if (algoId === 'c45') {
        const tree = trainC45Tree(
          fs.xRawTr,
          fs.yTr,
          cCount,
          split.featureNames,
          split.featureIsNumeric,
          depth,
          params.c45.minSamplesSplit,
          params.c45.minGainRatio
        );
        preds = fs.xRawVal.map((row) => predictC45Row(tree.root, row).pred);
      } else {
        const tree = trainCARTTree(
          fs.xNumTr,
          fs.yTr,
          split.taskType,
          cCount,
          split.featureNames,
          depth,
          params.cart.minSamplesSplit,
          params.cart.minSamplesLeaf
        );
        preds = fs.xNumVal.map((row) => predictCARTRow(tree.root, row).pred);
      }

      if (split.taskType === 'classification') {
        let ok = 0;
        for (let i = 0; i < fs.yVal.length; i++) if (preds[i] === fs.yVal[i]) ok += 1;
        foldScores.push(ok / fs.yVal.length);
      } else {
        foldScores.push(computeRegressionMetrics(fs.yVal, preds).r2Score);
      }
    }

    if (foldScores.length > 0) {
      const mean = foldScores.reduce((a, b) => a + b, 0) / foldScores.length;
      const variance = foldScores.reduce((s, v) => s + (v - mean) ** 2, 0) / foldScores.length;
      candidates.push({
        depth,
        cvMean: Number(mean.toFixed(4)),
        cvStd: Number(Math.sqrt(variance).toFixed(4)),
      });
    }
  }

  if (candidates.length === 0) {
    return { bestDepth: fallbackDepth, bestCvMean: null, bestCvStd: null, candidates: [] };
  }

  // Prefer highest CV score, lowest variance, and shallower depth on ties to prevent overfitting
  const ranked = [...candidates].sort((a, b) => {
    if (Math.abs(b.cvMean - a.cvMean) > 1e-5) return b.cvMean - a.cvMean;
    if (Math.abs(a.cvStd - b.cvStd) > 1e-5) return a.cvStd - b.cvStd;
    return a.depth - b.depth;
  });

  const best = ranked[0];
  return {
    bestDepth: best.depth,
    bestCvMean: best.cvMean,
    bestCvStd: best.cvStd,
    candidates,
  };
}

export function executeSupervisedAlgorithm(
  algoId: SupervisedAlgorithmId,
  split: SupervisedSplitData,
  params: SupervisedParams,
  seed: number = 42
): SupervisedModelResult {
  const t0 = performance.now();
  const cCount = Math.max(1, split.classLabels.length);

  if (algoId === 'knn') {
    const kOpt = optimizeKnnBestK(split, params.knn.metric, params.knn.weights, seed);
    const useAuto = params.knn.autoK;
    const chosenK = useAuto
      ? kOpt.bestK
      : Math.min(Math.max(1, params.knn.k), Math.max(1, split.trainSize - 1));

    const { preds, probs } = predictKNN(
      split.XTrainScaled,
      split.yTrain,
      split.XTestScaled,
      chosenK,
      params.knn.metric,
      params.knn.weights,
      split.taskType,
      cCount
    );

    const matchedCand = kOpt.candidates.find((c) => c.k === chosenK);
    const cv = matchedCand
      ? { cvMean: matchedCand.cvMean, cvStd: matchedCand.cvStd }
      : runCrossValidation(
          'knn',
          split,
          { ...params, knn: { ...params.knn, k: chosenK } },
          seed
        );
    const runtimeMs = Math.max(4, Math.round(performance.now() - t0));
    const displayName = useAuto ? `KNN (Auto K=${chosenK})` : `KNN (K=${chosenK})`;
    const paramsSummary = useAuto
      ? `auto_k -> best k=${chosenK} (${split.cvFolds}-Fold CV), metric=${params.knn.metric}, weights=${params.knn.weights}`
      : `k=${chosenK}, metric=${params.knn.metric}, weights=${params.knn.weights}`;

    if (split.taskType === 'classification') {
      const cm = computeClassificationMetrics(split.yTest, preds, probs, split.classLabels);
      return {
        id: 'knn',
        name: displayName,
        shortLabel: 'KNN',
        taskType: 'classification',
        paramsSummary,
        status: 'Completed',
        runtimeMs,
        trainSize: split.trainSize,
        testSize: split.testSize,
        cvFolds: split.cvFolds,
        cvMean: cv.cvMean,
        cvStd: cv.cvStd,
        accuracy: cm.accuracy,
        precision: cm.precision,
        recall: cm.recall,
        f1Score: cm.f1Score,
        rocAuc: cm.rocAuc,
        confusionMatrix: cm.confusionMatrix,
        classLabels: split.classLabels,
        classificationReport: cm.classificationReport,
        rocCurves: cm.rocCurves,
        mae: null,
        mse: null,
        rmse: null,
        r2Score: null,
        regressionPoints: [],
        selectedK: chosenK,
        autoKSelected: useAuto,
        kSearchResults: kOpt.candidates,
      };
    }

    const reg = computeRegressionMetrics(split.yTest, preds);
    return {
      id: 'knn',
      name: useAuto ? `KNN Regressor (Auto K=${chosenK})` : `KNN Regressor (K=${chosenK})`,
      shortLabel: 'KNN',
      taskType: 'regression',
      paramsSummary,
      status: 'Completed',
      runtimeMs,
      trainSize: split.trainSize,
      testSize: split.testSize,
      cvFolds: split.cvFolds,
      cvMean: cv.cvMean,
      cvStd: cv.cvStd,
      accuracy: null,
      precision: null,
      recall: null,
      f1Score: null,
      rocAuc: null,
      confusionMatrix: null,
      classLabels: [],
      classificationReport: [],
      rocCurves: [],
      mae: reg.mae,
      mse: reg.mse,
      rmse: reg.rmse,
      r2Score: reg.r2Score,
      regressionPoints: reg.points,
      selectedK: chosenK,
      autoKSelected: useAuto,
      kSearchResults: kOpt.candidates,
    };
  }

  if (algoId === 'c45') {
    if (split.taskType === 'regression') {
      return {
        id: 'c45',
        name: 'C4.5 Decision Tree',
        shortLabel: 'C4.5',
        taskType: 'regression',
        paramsSummary: `max_depth=${params.c45.maxDepth}, min_split=${params.c45.minSamplesSplit}, min_gr=${params.c45.minGainRatio}`,
        status: 'Completed',
        runtimeMs: 1,
        trainSize: split.trainSize,
        testSize: split.testSize,
        cvFolds: split.cvFolds,
        cvMean: null,
        cvStd: null,
        accuracy: null,
        precision: null,
        recall: null,
        f1Score: null,
        rocAuc: null,
        confusionMatrix: null,
        classLabels: [],
        classificationReport: [],
        rocCurves: [],
        mae: null,
        mse: null,
        rmse: null,
        r2Score: null,
        regressionPoints: [],
        note: 'C4.5 uses Gain Ratio on discrete classes (classification only). Use CART or KNN for continuous regression targets.',
      };
    }

    const depthOpt = optimizeTreeMaxDepth('c45', split, params, seed);
    const useAuto = params.c45.autoDepth;
    const chosenDepth = useAuto ? depthOpt.bestDepth : params.c45.maxDepth;

    const tree = trainC45Tree(
      split.XTrainRaw,
      split.yTrain,
      cCount,
      split.featureNames,
      split.featureIsNumeric,
      chosenDepth,
      params.c45.minSamplesSplit,
      params.c45.minGainRatio
    );
    const out = split.XTestRaw.map((row) => predictC45Row(tree.root, row));
    const preds = out.map((o) => o.pred);
    const probs = out.map((o) => o.probs);
    const matchedCand = depthOpt.candidates.find((c) => c.depth === chosenDepth);
    const cv = matchedCand
      ? { cvMean: matchedCand.cvMean, cvStd: matchedCand.cvStd }
      : runCrossValidation(
          'c45',
          split,
          { ...params, c45: { ...params.c45, maxDepth: chosenDepth } },
          seed
        );
    const cm = computeClassificationMetrics(split.yTest, preds, probs, split.classLabels);
    const runtimeMs = Math.max(4, Math.round(performance.now() - t0));

    return {
      id: 'c45',
      name: useAuto
        ? `C4.5 Decision Tree (Auto Depth=${chosenDepth})`
        : `C4.5 Decision Tree (Gain Ratio, Depth=${chosenDepth})`,
      shortLabel: 'C4.5',
      taskType: 'classification',
      paramsSummary: useAuto
        ? `auto_depth -> max_depth=${chosenDepth} (${split.cvFolds}-Fold CV), min_split=${params.c45.minSamplesSplit}, min_gain_ratio=${params.c45.minGainRatio}`
        : `max_depth=${chosenDepth}, min_split=${params.c45.minSamplesSplit}, min_gain_ratio=${params.c45.minGainRatio}`,
      status: 'Completed',
      runtimeMs,
      trainSize: split.trainSize,
      testSize: split.testSize,
      cvFolds: split.cvFolds,
      cvMean: cv.cvMean,
      cvStd: cv.cvStd,
      accuracy: cm.accuracy,
      precision: cm.precision,
      recall: cm.recall,
      f1Score: cm.f1Score,
      rocAuc: cm.rocAuc,
      confusionMatrix: cm.confusionMatrix,
      classLabels: split.classLabels,
      classificationReport: cm.classificationReport,
      rocCurves: cm.rocCurves,
      mae: null,
      mse: null,
      rmse: null,
      r2Score: null,
      regressionPoints: [],
      treeDepth: tree.depth,
      leafCount: tree.leaves,
      rootRuleSummary: tree.rootRule,
      featureImportances: split.featureNames
        .map((feature, i) => ({ feature, importance: tree.importances[i] ?? 0 }))
        .sort((a, b) => b.importance - a.importance),
      selectedMaxDepth: chosenDepth,
      autoDepthSelected: useAuto,
      depthSearchResults: depthOpt.candidates,
    };
  }

  // CART (Classification Gini / Regression MSE)
  const depthOpt = optimizeTreeMaxDepth('cart', split, params, seed);
  const useAuto = params.cart.autoDepth;
  const chosenDepth = useAuto ? depthOpt.bestDepth : params.cart.maxDepth;

  const tree = trainCARTTree(
    split.XTrainNumeric,
    split.yTrain,
    split.taskType,
    cCount,
    split.featureNames,
    chosenDepth,
    params.cart.minSamplesSplit,
    params.cart.minSamplesLeaf
  );
  const out = split.XTestNumeric.map((row) => predictCARTRow(tree.root, row));
  const preds = out.map((o) => o.pred);
  const probs = out.map((o) => o.probs);
  const matchedCand = depthOpt.candidates.find((c) => c.depth === chosenDepth);
  const cv = matchedCand
    ? { cvMean: matchedCand.cvMean, cvStd: matchedCand.cvStd }
    : runCrossValidation(
        'cart',
        split,
        { ...params, cart: { ...params.cart, maxDepth: chosenDepth } },
        seed
      );
  const runtimeMs = Math.max(4, Math.round(performance.now() - t0));

  const featureImportances = split.featureNames
    .map((feature, i) => ({ feature, importance: tree.importances[i] ?? 0 }))
    .sort((a, b) => b.importance - a.importance);

  if (split.taskType === 'classification') {
    const cm = computeClassificationMetrics(split.yTest, preds, probs, split.classLabels);
    return {
      id: 'cart',
      name: useAuto
        ? `CART Classifier (Auto Depth=${chosenDepth})`
        : `CART Classifier (Gini, Depth=${chosenDepth})`,
      shortLabel: 'CART',
      taskType: 'classification',
      paramsSummary: useAuto
        ? `criterion=gini, auto_depth -> max_depth=${chosenDepth} (${split.cvFolds}-Fold CV), min_split=${params.cart.minSamplesSplit}, min_leaf=${params.cart.minSamplesLeaf}`
        : `criterion=gini, max_depth=${chosenDepth}, min_split=${params.cart.minSamplesSplit}, min_leaf=${params.cart.minSamplesLeaf}`,
      status: 'Completed',
      runtimeMs,
      trainSize: split.trainSize,
      testSize: split.testSize,
      cvFolds: split.cvFolds,
      cvMean: cv.cvMean,
      cvStd: cv.cvStd,
      accuracy: cm.accuracy,
      precision: cm.precision,
      recall: cm.recall,
      f1Score: cm.f1Score,
      rocAuc: cm.rocAuc,
      confusionMatrix: cm.confusionMatrix,
      classLabels: split.classLabels,
      classificationReport: cm.classificationReport,
      rocCurves: cm.rocCurves,
      mae: null,
      mse: null,
      rmse: null,
      r2Score: null,
      regressionPoints: [],
      treeDepth: tree.depth,
      leafCount: tree.leaves,
      rootRuleSummary: tree.rootRule,
      featureImportances,
      selectedMaxDepth: chosenDepth,
      autoDepthSelected: useAuto,
      depthSearchResults: depthOpt.candidates,
    };
  }

  const reg = computeRegressionMetrics(split.yTest, preds);
  return {
    id: 'cart',
    name: useAuto
      ? `CART Regressor (Auto Depth=${chosenDepth})`
      : `CART Regressor (MSE, Depth=${chosenDepth})`,
    shortLabel: 'CART',
    taskType: 'regression',
    paramsSummary: useAuto
      ? `criterion=squared_error, auto_depth -> max_depth=${chosenDepth} (${split.cvFolds}-Fold CV), min_split=${params.cart.minSamplesSplit}, min_leaf=${params.cart.minSamplesLeaf}`
      : `criterion=squared_error, max_depth=${chosenDepth}, min_split=${params.cart.minSamplesSplit}, min_leaf=${params.cart.minSamplesLeaf}`,
    status: 'Completed',
    runtimeMs,
    trainSize: split.trainSize,
    testSize: split.testSize,
    cvFolds: split.cvFolds,
    cvMean: cv.cvMean,
    cvStd: cv.cvStd,
    accuracy: null,
    precision: null,
    recall: null,
    f1Score: null,
    rocAuc: null,
    confusionMatrix: null,
    classLabels: [],
    classificationReport: [],
    rocCurves: [],
    mae: reg.mae,
    mse: reg.mse,
    rmse: reg.rmse,
    r2Score: reg.r2Score,
    regressionPoints: reg.points,
    treeDepth: tree.depth,
    leafCount: tree.leaves,
    rootRuleSummary: tree.rootRule,
    featureImportances,
    selectedMaxDepth: chosenDepth,
    autoDepthSelected: useAuto,
    depthSearchResults: depthOpt.candidates,
  };
}

export function runAllSupervisedSuite(
  split: SupervisedSplitData,
  params: SupervisedParams,
  seed: number = 42
): Record<SupervisedAlgorithmId, SupervisedModelResult> {
  return {
    knn: executeSupervisedAlgorithm('knn', split, params, seed),
    c45: executeSupervisedAlgorithm('c45', split, params, seed),
    cart: executeSupervisedAlgorithm('cart', split, params, seed),
  };
}

export function recommendBestSupervisedModel(
  results: Record<SupervisedAlgorithmId, SupervisedModelResult>
): { best: SupervisedModelResult | null; ranked: SupervisedModelResult[]; explanation: string } {
  const list = Object.values(results);
  if (list.length === 0) return { best: null, ranked: [], explanation: 'No supervised models evaluated.' };

  const task = list[0].taskType;
  if (task === 'classification') {
    const valid = list
      .filter((r) => r.accuracy !== null && r.f1Score !== null)
      .sort(
        (a, b) =>
          (b.f1Score ?? -1) - (a.f1Score ?? -1) ||
          (b.accuracy ?? -1) - (a.accuracy ?? -1) ||
          (b.rocAuc ?? -1) - (a.rocAuc ?? -1) ||
          (b.cvMean ?? -1) - (a.cvMean ?? -1)
      );
    const best = valid[0] ?? list[0];
    const explanation =
      best.accuracy !== null && best.f1Score !== null
        ? `${best.name} achieves the strongest classification generalization on the shared ${best.trainSize}/${best.testSize} train-test split with F1-Score = ${(best.f1Score * 100).toFixed(1)}%, Accuracy = ${(best.accuracy * 100).toFixed(1)}%` +
          (best.rocAuc !== null ? `, ROC-AUC = ${best.rocAuc.toFixed(3)}` : '') +
          (best.cvMean !== null ? `, and ${best.cvFolds}-Fold CV = ${(best.cvMean * 100).toFixed(1)}%.` : '.')
        : 'Insufficient classification results.';
    return { best, ranked: valid, explanation };
  }

  const valid = list
    .filter((r) => r.r2Score !== null && r.rmse !== null)
    .sort((a, b) => (b.r2Score ?? -999) - (a.r2Score ?? -999) || (a.rmse ?? 999999) - (b.rmse ?? 999999));
  const best = valid[0] ?? list[0];
  const explanation =
    best && best.r2Score !== null && best.rmse !== null
      ? `${best.name} achieves the best regression fit on the shared ${best.trainSize}/${best.testSize} split with R² = ${best.r2Score.toFixed(3)}, RMSE = ${best.rmse.toFixed(3)}, and MAE = ${best.mae?.toFixed(3)}.`
      : 'No valid regression models available.';
  return { best, ranked: valid, explanation };
}
