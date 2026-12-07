import React, { useMemo, useState } from 'react';
import { Sparkles } from 'lucide-react';
import {
  AlgorithmId,
  AlgorithmRunResult,
  AutoKBenchmarkResult,
  DatasetInfo,
  ProcessedDataset,
  SupervisedAlgorithmId,
  SupervisedModelResult,
  SupervisedSplitData,
  WorkspaceSettings,
} from '../types/clustering';
import { buildAlgorithmDendrogram, K_COMPATIBLE_ALGORITHMS } from '../utils/clusteringEngine';
import { recommendBestSupervisedModel } from '../utils/supervisedEngine';

interface VisualizationsPageProps {
  datasets: DatasetInfo[];
  activeDataset: DatasetInfo;
  processed: ProcessedDataset;
  results: Record<AlgorithmId, AlgorithmRunResult>;
  autoKResult: AutoKBenchmarkResult;
  supervisedSplit: SupervisedSplitData;
  supervisedResults: Record<SupervisedAlgorithmId, SupervisedModelResult>;
  settings: WorkspaceSettings;
  onSelectDataset: (id: string) => void;
  onApplyManualModel: (algoId: AlgorithmId, k: number | null) => void;
  selectedAlgo?: AlgorithmId;
  onSelectAlgo?: (id: AlgorithmId) => void;
}

const CLUSTER_COLORS = ['#8B5CF6', '#22D3EE', '#F59E0B', '#10B981', '#F472B6', '#60A5FA', '#A78BFA'];
const SUP_COLORS: Record<SupervisedAlgorithmId, string> = {
  knn: '#22D3EE',
  c45: '#8B5CF6',
  cart: '#10B981',
};

export const VisualizationsPage: React.FC<VisualizationsPageProps> = ({
  datasets,
  activeDataset,
  processed,
  results,
  autoKResult,
  supervisedSplit,
  supervisedResults,
  settings,
  onSelectDataset,
  onApplyManualModel,
  selectedAlgo: controlledAlgo,
  onSelectAlgo,
}) => {
  const [vizCategory, setVizCategory] = useState<'unsupervised' | 'supervised'>('unsupervised');
  const [localAlgo, setLocalAlgo] = useState<AlgorithmId>('kmeans');
  const selectedAlgo = controlledAlgo ?? localAlgo;
  const setSelectedAlgo = (id: AlgorithmId) => {
    setLocalAlgo(id);
    onSelectAlgo?.(id);
  };
  const [selectedSupAlgo, setSelectedSupAlgo] = useState<SupervisedAlgorithmId>('c45');
  const [azimuth, setAzimuth] = useState(18);
  const [xFeature, setXFeature] = useState<string>('');
  const [yFeature, setYFeature] = useState<string>('');
  const [zFeature, setZFeature] = useState<string>('');
  const [hovered2D, setHovered2D] = useState<{ idx: number; x: number; y: number; cluster: number } | null>(null);
  const [hovered3D, setHovered3D] = useState<{ idx: number; cluster: number } | null>(null);
  const [kMetricTab, setKMetricTab] = useState<'silhouette' | 'daviesBouldin' | 'calinskiHarabasz'>('silhouette');

  const supBest = useMemo(() => recommendBestSupervisedModel(supervisedResults), [supervisedResults]);
  const activeSupResult =
    supervisedResults[selectedSupAlgo] ?? supervisedResults.cart ?? supervisedResults.knn;

  const activeResult = results[selectedAlgo];
  const isKAlgo = K_COMPATIBLE_ALGORITHMS.some((a) => a.id === selectedAlgo);
  const isRecommendedAlgo = selectedAlgo === autoKResult.recommendation.algorithmId;
  const numericCols = processed.encodedColumns;
  const activeX = numericCols.includes(xFeature) ? xFeature : processed.xLabel;
  const activeY = numericCols.includes(yFeature) ? yFeature : processed.yLabel;
  const activeZ = numericCols.includes(zFeature) ? zFeature : processed.zLabel;

  const xIdx = Math.max(0, processed.encodedColumns.indexOf(activeX));
  const yIdx = Math.max(0, processed.encodedColumns.indexOf(activeY));
  const zIdx = Math.max(0, processed.encodedColumns.indexOf(activeZ));

  // 2D Scatter & Centroids in selected feature space
  const { points2D, centroids2D } = useMemo(() => {
    const rows = processed.rawNumericValues;
    if (rows.length === 0) return { points2D: [], centroids2D: [] };
    const stride = Math.max(1, Math.floor(rows.length / 260));
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < rows.length; i += stride) {
      const vx = rows[i][xIdx] ?? 0;
      const vy = rows[i][yIdx] ?? 0;
      if (vx < minX) minX = vx;
      if (vx > maxX) maxX = vx;
      if (vy < minY) minY = vy;
      if (vy > maxY) maxY = vy;
    }
    const spanX = maxX - minX || 1;
    const spanY = maxY - minY || 1;

    const pts: Array<{ idx: number; px: number; py: number; vx: number; vy: number; cluster: number }> = [];
    for (let i = 0; i < rows.length; i += stride) {
      const vx = rows[i][xIdx] ?? 0;
      const vy = rows[i][yIdx] ?? 0;
      pts.push({
        idx: i + 1,
        px: 52 + ((vx - minX) / spanX) * 380,
        py: 215 - ((vy - minY) / spanY) * 180,
        vx,
        vy,
        cluster: activeResult.labels[i] ?? 0,
      });
    }

    // Compute centroids in active X/Y space for center-based algorithms (KMeans, KMedoids)
    const showCentroids = selectedAlgo === 'kmeans' || selectedAlgo === 'kmedoids';
    const cents: Array<{ cluster: number; px: number; py: number }> = [];
    if (showCentroids) {
      const clusters = Array.from(new Set(activeResult.labels.filter((l) => l >= 0))).sort((a, b) => a - b);
      for (const c of clusters) {
        let sx = 0, sy = 0, cnt = 0;
        for (let i = 0; i < rows.length; i++) {
          if (activeResult.labels[i] === c) {
            sx += rows[i][xIdx] ?? 0;
            sy += rows[i][yIdx] ?? 0;
            cnt++;
          }
        }
        if (cnt > 0) {
          cents.push({
            cluster: c,
            px: 52 + ((sx / cnt - minX) / spanX) * 380,
            py: 215 - ((sy / cnt - minY) / spanY) * 180,
          });
        }
      }
    }

    return { points2D: pts, centroids2D: cents };
  }, [processed.rawNumericValues, xIdx, yIdx, activeResult.labels, selectedAlgo]);

  // 3D Isometric Projection using activeX × activeY × activeZ
  const points3D = useMemo(() => {
    const n = processed.matrix.length;
    if (n === 0) return [];
    const stride = Math.max(1, Math.floor(n / 180));
    const rad = (azimuth * Math.PI) / 180;
    const cosA = Math.cos(rad);
    const sinA = Math.sin(rad);

    const projected: Array<{ idx: number; sx: number; sy: number; cluster: number }> = [];
    for (let i = 0; i < n; i += stride) {
      const x = Math.max(-2.5, Math.min(2.5, processed.matrix[i][xIdx] ?? 0));
      const y = Math.max(-2.5, Math.min(2.5, processed.matrix[i][yIdx] ?? 0));
      const z = Math.max(-2.5, Math.min(2.5, processed.matrix[i][zIdx] ?? processed.pcaPoints[i]?.x ?? 0));
      const rx = x * cosA - y * sinA;
      const ry = x * sinA + y * cosA;
      const sx = 230 + rx * 42 - ry * 24;
      const sy = 128 - z * 28 + (rx + ry) * 14;
      projected.push({
        idx: i + 1,
        sx,
        sy,
        cluster: activeResult.labels[i] ?? 0,
      });
    }
    return projected;
  }, [processed.matrix, processed.pcaPoints, xIdx, yIdx, zIdx, azimuth, activeResult.labels]);

  // Full PCA 2D Scatter & Centroids (matching reference Visualisation projection ACP 2D)
  const [hoveredPCA, setHoveredPCA] = useState<{
    idx: number;
    x: number;
    y: number;
    cluster: number;
  } | null>(null);

  const pcaPlot = useMemo(() => {
    const pts = processed.pcaPoints;
    if (pts.length === 0) return { points: [], centroids: [] };
    const stride = Math.max(1, Math.floor(pts.length / 650));
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < pts.length; i += stride) {
      if (pts[i].x < minX) minX = pts[i].x;
      if (pts[i].x > maxX) maxX = pts[i].x;
      if (pts[i].y < minY) minY = pts[i].y;
      if (pts[i].y > maxY) maxY = pts[i].y;
    }
    const spanX = maxX - minX || 1;
    const spanY = maxY - minY || 1;

    const points: Array<{
      idx: number;
      px: number;
      py: number;
      rawX: number;
      rawY: number;
      cluster: number;
    }> = [];
    for (let i = 0; i < pts.length; i += stride) {
      points.push({
        idx: i + 1,
        px: 48 + ((pts[i].x - minX) / spanX) * 760,
        py: 265 - ((pts[i].y - minY) / spanY) * 225,
        rawX: pts[i].x,
        rawY: pts[i].y,
        cluster: activeResult.labels[i] ?? 0,
      });
    }

    const clusters = Array.from(new Set(activeResult.labels.filter((l) => l >= 0))).sort(
      (a, b) => a - b
    );
    const centroids = clusters
      .map((c) => {
        let sx = 0, sy = 0, cnt = 0;
        for (let i = 0; i < pts.length; i++) {
          if (activeResult.labels[i] === c) {
            sx += pts[i].x;
            sy += pts[i].y;
            cnt += 1;
          }
        }
        return cnt > 0
          ? {
              cluster: c,
              px: 48 + ((sx / cnt - minX) / spanX) * 760,
              py: 265 - ((sy / cnt - minY) / spanY) * 225,
              rawX: sx / cnt,
              rawY: sy / cnt,
              count: cnt,
            }
          : null;
      })
      .filter(
        (c): c is { cluster: number; px: number; py: number; rawX: number; rawY: number; count: number } =>
          c !== null
      );

    return { points, centroids };
  }, [processed.pcaPoints, activeResult.labels]);

  // Active algorithm Elbow / k-Distance curve scaling
  const elbowPoints = useMemo(() => {
    const curve = activeResult.elbowCurve;
    if (curve.length === 0) return [];
    const maxI = Math.max(...curve.map((c) => c.inertia), 1e-6);
    const minI = Math.min(...curve.map((c) => c.inertia), 0);
    const span = maxI - minI || 1;
    const spanK = Math.max(1, curve.length - 1);
    return curve.map((c, idx) => ({
      k: c.k,
      inertia: c.inertia,
      x: 44 + (curve.length > 1 ? (idx / spanK) * 206 : 103),
      y: 145 - ((c.inertia - minI) / span) * 115,
    }));
  }, [activeResult.elbowCurve]);

  // Real data-driven Hierarchical Dendrogram for the active algorithm
  const dendrogram = useMemo(() => {
    const linkageMatch = activeResult.paramsSummary.match(/linkage=(average|single|complete|ward)/i);
    const linkageRaw = linkageMatch?.[1]?.toLowerCase();
    const linkage: 'Average' | 'Single' | 'Complete' | 'Ward' =
      linkageRaw === 'single'
        ? 'Single'
        : linkageRaw === 'complete'
          ? 'Complete'
          : linkageRaw === 'ward'
            ? 'Ward'
            : 'Average';
    const criterionMatch = activeResult.paramsSummary.match(/criterion=(diameter|dispersion)/i);
    const splitCriterion: 'diameter' | 'dispersion' =
      criterionMatch?.[1] === 'dispersion' ? 'dispersion' : 'diameter';
    const metricMatch = activeResult.paramsSummary.match(/metric=(euclidean|manhattan|cosine)/i);
    const metric = (metricMatch?.[1] as 'euclidean' | 'manhattan' | 'cosine') || 'euclidean';

    return buildAlgorithmDendrogram(processed.matrix, activeResult.labels, {
      algorithmId: selectedAlgo,
      linkage,
      metric,
      splitCriterion,
      targetClusters: Math.max(1, activeResult.clusterCount),
    });
  }, [processed.matrix, activeResult.labels, activeResult.paramsSummary, activeResult.clusterCount, selectedAlgo]);

  return (
    <div className="flex flex-col gap-6">
      {/* Header & Filters */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <h1 className="font-headline text-[24px] font-bold text-on-surface">
            Visualization Workspace
          </h1>
          <p className="text-[14px] text-on-surface-variant">
            {vizCategory === 'unsupervised'
              ? 'Unsupervised mode: Inspect 2D/3D cluster geometry, PCA projections, K-curves, Silhouette widths, DBSCAN noise, and dendrograms.'
              : `Supervised mode: Inspect Confusion Matrices, ROC Curves, Classification/Regression metrics, and Decision Tree importances for target "${supervisedSplit.targetColumn}".`}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {/* Independent Category Switcher */}
          <div className="inline-flex rounded-lg bg-surface-card border border-border-subtle p-1">
            <button
              type="button"
              onClick={() => setVizCategory('unsupervised')}
              className={`px-3 py-1.5 rounded text-[12px] font-label font-semibold transition-colors whitespace-nowrap ${
                vizCategory === 'unsupervised'
                  ? 'bg-primary text-on-primary'
                  : 'text-on-surface-variant hover:text-on-surface'
              }`}
            >
              Unsupervised Plots
            </button>
            <button
              type="button"
              onClick={() => setVizCategory('supervised')}
              className={`px-3 py-1.5 rounded text-[12px] font-label font-semibold transition-colors whitespace-nowrap ${
                vizCategory === 'supervised'
                  ? 'bg-secondary text-on-secondary'
                  : 'text-on-surface-variant hover:text-on-surface'
              }`}
            >
              Supervised Plots
            </button>
          </div>

          {vizCategory === 'unsupervised' ? (
            <>
              <label className="flex items-center gap-2 bg-surface-card border border-border-subtle rounded px-3 py-1.5">
                <span className="font-label text-[11px] font-semibold text-on-surface-variant">Algorithm</span>
                <select
                  value={selectedAlgo}
                  onChange={(e) => setSelectedAlgo(e.target.value as AlgorithmId)}
                  className="bg-transparent border-0 text-[13px] text-on-surface focus:outline-none"
                >
                  <option value="kmeans" className="bg-surface-card">{results.kmeans.name}</option>
                  <option value="kmedoids" className="bg-surface-card">{results.kmedoids.name}</option>
                  <option value="agnes" className="bg-surface-card">{results.agnes.name}</option>
                  <option value="diana" className="bg-surface-card">{results.diana.name}</option>
                  <option value="dbscan" className="bg-surface-card">{results.dbscan.name}</option>
                </select>
              </label>

              {isKAlgo && (
                <label className="flex items-center gap-2 bg-surface-card border border-border-subtle rounded px-3 py-1.5">
                  <span className="font-label text-[11px] font-semibold text-on-surface-variant">K</span>
                  <select
                    value={activeResult.clusterCount}
                    onChange={(e) => onApplyManualModel(selectedAlgo, Number(e.target.value))}
                    className="bg-transparent border-0 text-[13px] font-mono text-secondary focus:outline-none"
                  >
                    {autoKResult.kRange.map((kVal) => (
                      <option key={kVal} value={kVal} className="bg-surface-card">
                        K = {kVal}
                      </option>
                    ))}
                  </select>
                </label>
              )}

              <button
                type="button"
                onClick={() => {
                  const rec = autoKResult.recommendation;
                  setSelectedAlgo(rec.algorithmId);
                  onApplyManualModel(rec.algorithmId, rec.bestK);
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-primary/15 border border-secondary/40 text-[12px] font-label font-semibold text-secondary hover:bg-primary/25 transition-colors whitespace-nowrap"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>
                  Best: {autoKResult.recommendation.shortLabel}
                  {autoKResult.recommendation.bestK ? ` (K=${autoKResult.recommendation.bestK})` : ''}
                </span>
              </button>

              <label className="flex items-center gap-2 bg-surface-card border border-border-subtle rounded px-3 py-1.5">
                <span className="font-label text-[11px] font-semibold text-on-surface-variant">Dataset</span>
                <select
                  value={activeDataset.id}
                  onChange={(e) => onSelectDataset(e.target.value)}
                  className="bg-transparent border-0 text-[13px] text-on-surface focus:outline-none"
                >
                  {datasets.map((ds) => (
                    <option key={ds.id} value={ds.id} className="bg-surface-card">
                      {ds.name}
                    </option>
                  ))}
                </select>
              </label>

              <label className="flex items-center gap-2 bg-surface-card border border-border-subtle rounded px-3 py-1.5">
                <span className="font-label text-[11px] font-semibold text-on-surface-variant">X</span>
                <select
                  value={activeX}
                  onChange={(e) => setXFeature(e.target.value)}
                  className="bg-transparent border-0 text-[13px] text-on-surface focus:outline-none"
                >
                  {numericCols.map((c) => (
                    <option key={c} value={c} className="bg-surface-card">{c}</option>
                  ))}
                </select>
              </label>

              <label className="flex items-center gap-2 bg-surface-card border border-border-subtle rounded px-3 py-1.5">
                <span className="font-label text-[11px] font-semibold text-on-surface-variant">Y</span>
                <select
                  value={activeY}
                  onChange={(e) => setYFeature(e.target.value)}
                  className="bg-transparent border-0 text-[13px] text-on-surface focus:outline-none"
                >
                  {numericCols.map((c) => (
                    <option key={c} value={c} className="bg-surface-card">{c}</option>
                  ))}
                </select>
              </label>
              <label className="flex items-center gap-2 bg-surface-card border border-border-subtle rounded px-3 py-1.5">
                <span className="font-label text-[11px] font-semibold text-on-surface-variant">Z</span>
                <select
                  value={activeZ}
                  onChange={(e) => setZFeature(e.target.value)}
                  className="bg-transparent border-0 text-[13px] text-on-surface focus:outline-none"
                >
                  {numericCols.map((c) => (
                    <option key={c} value={c} className="bg-surface-card">{c}</option>
                  ))}
                </select>
              </label>
            </>
          ) : (
            <>
              <label className="flex items-center gap-2 bg-surface-card border border-border-subtle rounded px-3 py-1.5">
                <span className="font-label text-[11px] font-semibold text-on-surface-variant">Model</span>
                <select
                  value={selectedSupAlgo}
                  onChange={(e) => setSelectedSupAlgo(e.target.value as SupervisedAlgorithmId)}
                  className="bg-transparent border-0 text-[13px] text-on-surface focus:outline-none"
                >
                  <option value="knn" className="bg-surface-card">{supervisedResults.knn.name}</option>
                  <option value="c45" className="bg-surface-card">{supervisedResults.c45.name}</option>
                  <option value="cart" className="bg-surface-card">{supervisedResults.cart.name}</option>
                </select>
              </label>
              <button
                type="button"
                onClick={() => setSelectedSupAlgo((supBest.best ?? supervisedResults.knn).id)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-secondary/15 border border-secondary/40 text-[12px] font-label font-semibold text-secondary hover:bg-secondary/25 transition-colors whitespace-nowrap"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>Best Supervised: {(supBest.best ?? supervisedResults.knn).shortLabel}</span>
              </button>
              <label className="flex items-center gap-2 bg-surface-card border border-border-subtle rounded px-3 py-1.5">
                <span className="font-label text-[11px] font-semibold text-on-surface-variant">Dataset</span>
                <select
                  value={activeDataset.id}
                  onChange={(e) => onSelectDataset(e.target.value)}
                  className="bg-transparent border-0 text-[13px] text-on-surface focus:outline-none"
                >
                  {datasets.map((ds) => (
                    <option key={ds.id} value={ds.id} className="bg-surface-card">
                      {ds.name}
                    </option>
                  ))}
                </select>
              </label>
            </>
          )}
        </div>
      </div>

      {vizCategory === 'supervised' ? (
        <div className="flex flex-col gap-6">
          {/* Task Banner */}
          <div className="bg-surface-card border border-secondary/30 rounded-lg p-4 flex flex-wrap items-center justify-between gap-3">
            <div className="text-[13px] text-on-surface">
              Target Variable: <strong className="font-mono text-secondary">{supervisedSplit.targetColumn}</strong> · Task:{' '}
              <strong className="uppercase font-mono text-primary">{supervisedSplit.taskType}</strong> · Split:{' '}
              <span className="font-mono">{supervisedSplit.trainSize} train / {supervisedSplit.testSize} test</span> ({Math.round(supervisedSplit.testRatio * 100)}% test) ·{' '}
              <span className="font-mono">{supervisedSplit.cvFolds}-fold CV</span>
            </div>
            <span className="font-mono text-[12px] text-secondary">Active Model: {activeSupResult.name}</span>
          </div>

          {supervisedSplit.taskType === 'classification' ? (
            <>
              <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
                {/* Confusion Matrix Heatmap */}
                <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4">
                  <header className="flex items-center justify-between">
                    <div>
                      <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                        Confusion Matrix Heatmap — {activeSupResult.shortLabel}
                      </h2>
                      <p className="text-[12px] text-on-surface-variant">
                        Test evaluation (N = {supervisedSplit.testSize}) · Accuracy:{' '}
                        {activeSupResult.accuracy !== null ? `${(activeSupResult.accuracy * 100).toFixed(1)}%` : 'N/A'}
                      </p>
                    </div>
                  </header>
                  {activeSupResult.confusionMatrix && activeSupResult.confusionMatrix.length > 0 ? (
                    <div className="overflow-x-auto bg-surface-canvas border border-border-subtle rounded-md p-4">
                      {(() => {
                        const cm = activeSupResult.confusionMatrix!;
                        const maxCell = Math.max(1, ...cm.flat());
                        const lbls = activeSupResult.classLabels;
                        return (
                          <table className="w-full border-collapse text-[12px] font-mono">
                            <thead>
                              <tr>
                                <th className="p-2 text-left text-on-surface-variant">Actual \ Pred</th>
                                {lbls.map((l) => (
                                  <th key={l} className="p-2 text-center text-on-surface font-semibold">
                                    {l}
                                  </th>
                                ))}
                              </tr>
                            </thead>
                            <tbody>
                              {cm.map((row, ri) => (
                                <tr key={lbls[ri] ?? ri}>
                                  <td className="p-2 text-on-surface font-semibold">{lbls[ri] ?? ri}</td>
                                  {row.map((val, ci) => {
                                    const alpha = 0.12 + (val / maxCell) * 0.72;
                                    const isDiag = ri === ci;
                                    return (
                                      <td
                                        key={ci}
                                        className="p-3 text-center border border-border-subtle/50 rounded font-bold text-on-surface"
                                        style={{
                                          backgroundColor: isDiag
                                            ? `rgba(139, 92, 246, ${alpha.toFixed(2)})`
                                            : `rgba(244, 63, 94, ${(alpha * 0.55).toFixed(2)})`,
                                        }}
                                      >
                                        {val}
                                      </td>
                                    );
                                  })}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        );
                      })()}
                    </div>
                  ) : (
                    <p className="text-[13px] text-on-surface-variant">No confusion matrix available.</p>
                  )}
                </article>

                {/* Multi-Model ROC Curves */}
                <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4">
                  <header className="flex items-center justify-between">
                    <div>
                      <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                        ROC Curves Overlay (KNN vs C4.5 vs CART)
                      </h2>
                      <p className="text-[12px] text-on-surface-variant">
                        Macro OvR Receiver Operating Characteristic · Dashed line = Random Baseline
                      </p>
                    </div>
                  </header>
                  <div className="bg-surface-canvas border border-border-subtle rounded-md p-4 flex-1 flex flex-col gap-3">
                    <svg viewBox="0 0 440 240" className="w-full h-56" role="img" aria-label="ROC curves comparison">
                      <line x1="48" y1="20" x2="48" y2="205" stroke="var(--chart-grid)" />
                      <line x1="48" y1="205" x2="410" y2="205" stroke="var(--chart-grid)" />
                      <line x1="48" y1="205" x2="410" y2="20" stroke="#64748B" strokeDasharray="4 4" strokeWidth="1.2" />
                      {(['knn', 'c45', 'cart'] as SupervisedAlgorithmId[]).map((id) => {
                        const res = supervisedResults[id];
                        const curve = res?.rocCurves?.[0];
                        if (!curve || curve.points.length === 0) return null;
                        const pts = curve.points
                          .map((p) => `${(48 + p.fpr * 362).toFixed(1)},${(205 - p.tpr * 185).toFixed(1)}`)
                          .join(' ');
                        return (
                          <polyline
                            key={id}
                            fill="none"
                            stroke={SUP_COLORS[id]}
                            strokeWidth={id === selectedSupAlgo ? 3 : 2}
                            points={pts}
                          />
                        );
                      })}
                      <text x="195" y="228" fill="var(--chart-text)" fontSize="11" fontFamily="JetBrains Mono">
                        False Positive Rate
                      </text>
                      <text x="10" y="115" fill="var(--chart-text)" fontSize="11" fontFamily="JetBrains Mono" transform="rotate(-90 14 115)">
                        TPR
                      </text>
                    </svg>
                    <div className="flex flex-wrap items-center gap-4 text-[12px] font-mono">
                      {(['knn', 'c45', 'cart'] as SupervisedAlgorithmId[]).map((id) => (
                        <span key={id} className="inline-flex items-center gap-1.5">
                          <span className="w-3 h-1.5 rounded" style={{ backgroundColor: SUP_COLORS[id] }} />
                          <span>
                            {supervisedResults[id].shortLabel}: AUC={' '}
                            {supervisedResults[id].rocAuc !== null
                              ? supervisedResults[id].rocAuc!.toFixed(settings.precision)
                              : 'N/A'}
                          </span>
                        </span>
                      ))}
                    </div>
                  </div>
                </article>
              </section>

              {/* Classification Metrics Bar Comparison & Tree Feature Importances */}
              <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
                <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4">
                  <header>
                    <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                      Supervised Model Performance Comparison
                    </h2>
                    <p className="text-[12px] text-on-surface-variant">
                      Accuracy, Precision, Recall, F1-Score &amp; CV Mean on shared test split
                    </p>
                  </header>
                  <div className="flex flex-col gap-4">
                    {(['knn', 'c45', 'cart'] as SupervisedAlgorithmId[]).map((id) => {
                      const r = supervisedResults[id];
                      const acc = (r.accuracy ?? 0) * 100;
                      const f1 = (r.f1Score ?? 0) * 100;
                      const cv = (r.cvMean ?? 0) * 100;
                      return (
                        <div key={id} className="flex flex-col gap-1.5 p-3 rounded bg-surface-canvas border border-border-subtle">
                          <div className="flex items-center justify-between text-[13px]">
                            <span className="font-semibold text-on-surface">{r.name}</span>
                            <span className="font-mono text-[12px] text-secondary">
                              Acc {acc.toFixed(1)}% · F1 {f1.toFixed(1)}% · CV {cv.toFixed(1)}%
                            </span>
                          </div>
                          <div className="h-2.5 w-full bg-surface-card rounded-full overflow-hidden">
                            <div
                              className="h-full rounded-full"
                              style={{ width: `${Math.max(2, f1)}%`, backgroundColor: SUP_COLORS[id] }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </article>

                <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4">
                  <header className="flex items-center justify-between">
                    <div>
                      <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                        Feature Importances — {activeSupResult.shortLabel}
                      </h2>
                      <p className="text-[12px] text-on-surface-variant">
                        {activeSupResult.treeDepth !== undefined
                          ? `Tree Depth: ${activeSupResult.treeDepth} · Leaves: ${activeSupResult.leafCount ?? '-'}`
                          : 'Select C4.5 or CART to inspect split feature weights'}
                      </p>
                    </div>
                  </header>
                  {activeSupResult.featureImportances && activeSupResult.featureImportances.length > 0 ? (
                    <div className="flex flex-col gap-2.5">
                      {activeSupResult.featureImportances.slice(0, 8).map((fi) => (
                        <div key={fi.feature} className="flex flex-col gap-1">
                          <div className="flex items-center justify-between text-[12px]">
                            <span className="text-on-surface truncate">{fi.feature}</span>
                            <span className="font-mono text-secondary">{(fi.importance * 100).toFixed(1)}%</span>
                          </div>
                          <div className="h-2 w-full bg-surface-canvas rounded-full overflow-hidden">
                            <div
                              className="h-full rounded-full bg-primary"
                              style={{ width: `${Math.max(3, fi.importance * 100)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className="text-[13px] text-on-surface-variant">
                      {activeSupResult.rootRuleSummary || 'Instance-based KNN does not construct feature split importances.'}
                    </p>
                  )}
                </article>
              </section>
            </>
          ) : (
            /* Regression Visualizations */
            <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
              <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4">
                <header>
                  <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                    Predicted vs Actual — {activeSupResult.shortLabel}
                  </h2>
                  <p className="text-[12px] text-on-surface-variant">
                    {activeSupResult.note ?? `R² = ${activeSupResult.r2Score?.toFixed(settings.precision) ?? 'N/A'} · RMSE = ${activeSupResult.rmse?.toFixed(settings.precision) ?? 'N/A'}`}
                  </p>
                </header>
                <div className="bg-surface-canvas border border-border-subtle rounded-md p-4">
                  {activeSupResult.regressionPoints.length > 0 ? (
                    (() => {
                      const pts = activeSupResult.regressionPoints;
                      const vals = pts.flatMap((p) => [p.actual, p.predicted]);
                      const lo = Math.min(...vals);
                      const hi = Math.max(...vals);
                      const span = hi - lo || 1;
                      const mapX = (v: number) => 48 + ((v - lo) / span) * 350;
                      const mapY = (v: number) => 205 - ((v - lo) / span) * 175;
                      return (
                        <svg viewBox="0 0 430 235" className="w-full h-56" role="img" aria-label="Predicted vs actual regression scatter">
                          <line x1="48" y1="25" x2="48" y2="205" stroke="var(--chart-grid)" />
                          <line x1="48" y1="205" x2="405" y2="205" stroke="var(--chart-grid)" />
                          <line x1={mapX(lo)} y1={mapY(lo)} x2={mapX(hi)} y2={mapY(hi)} stroke="#F59E0B" strokeDasharray="4 4" strokeWidth="1.5" />
                          {pts.map((p, idx) => (
                            <circle
                              key={idx}
                              cx={mapX(p.actual)}
                              cy={mapY(p.predicted)}
                              r="4"
                              fill={SUP_COLORS[selectedSupAlgo]}
                              opacity="0.85"
                            />
                          ))}
                          <text x="190" y="226" fill="var(--chart-text)" fontSize="11" fontFamily="JetBrains Mono">
                            Actual {supervisedSplit.targetColumn}
                          </text>
                        </svg>
                      );
                    })()
                  ) : (
                    <p className="text-[13px] text-on-surface-variant">
                      {activeSupResult.note ?? 'C4.5 supports Classification targets only. Select CART or KNN to inspect regression fit.'}
                    </p>
                  )}
                </div>
              </article>

              <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4">
                <header>
                  <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                    Regression Comparison (CART vs KNN)
                  </h2>
                  <p className="text-[12px] text-on-surface-variant">
                    MAE, MSE, RMSE, R² Score &amp; Feature Importances
                  </p>
                </header>
                <div className="flex flex-col gap-3">
                  {(['cart', 'knn', 'c45'] as SupervisedAlgorithmId[]).map((id) => {
                    const r = supervisedResults[id];
                    return (
                      <div key={id} className="p-3 rounded bg-surface-canvas border border-border-subtle flex items-center justify-between gap-3">
                        <div>
                          <div className="text-[13px] font-semibold text-on-surface">{r.name}</div>
                          <div className="text-[11px] font-mono text-on-surface-variant">
                            {r.r2Score !== null
                              ? `MAE ${r.mae?.toFixed(settings.precision)} · RMSE ${r.rmse?.toFixed(settings.precision)}`
                              : r.note ?? 'Classification only'}
                          </div>
                        </div>
                        <span className="font-mono text-[14px] font-bold text-secondary">
                          {r.r2Score !== null ? `R² = ${r.r2Score.toFixed(settings.precision)}` : 'N/A'}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </article>
            </section>
          )}

          {supervisedResults.knn.kSearchResults && supervisedResults.knn.kSearchResults.length > 0 && (
            <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4">
              <header className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                    KNN Auto-K Optimization Curve ({supervisedSplit.cvFolds}-Fold CV Score vs K)
                  </h2>
                  <p className="text-[12px] text-on-surface-variant">
                    Automatic neighbor count sweep on the training fold — highlights{' '}
                    <span className="font-mono text-secondary font-semibold">
                      ★ Best K = {supervisedResults.knn.selectedK}
                    </span>
                  </p>
                </div>
                <span className="font-mono text-[12px] text-secondary">
                  {supervisedResults.knn.name}
                </span>
              </header>
              {(() => {
                const cands = supervisedResults.knn.kSearchResults!;
                const vals = cands.map((c) => c.cvMean);
                const minV = Math.min(...vals);
                const maxV = Math.max(...vals);
                const lo = supervisedSplit.taskType === 'classification' ? Math.max(0, minV - 0.05) : minV - 0.05;
                const hi = Math.min(1.02, maxV + 0.04);
                const span = Math.max(0.05, hi - lo);
                const W = 760;
                const H = 190;
                const padL = 52;
                const padR = 20;
                const padT = 18;
                const padB = 30;
                const xFor = (i: number) =>
                  padL + (cands.length > 1 ? (i / (cands.length - 1)) * (W - padL - padR) : (W - padL - padR) / 2);
                const yFor = (v: number) => H - padB - ((v - lo) / span) * (H - padT - padB);
                const pts = cands.map((c, i) => `${xFor(i).toFixed(1)},${yFor(c.cvMean).toFixed(1)}`).join(' ');
                return (
                  <div className="bg-surface-canvas border border-border-subtle rounded-md p-3">
                    <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-48" role="img" aria-label="KNN Auto-K CV curve">
                      <line x1={padL} y1={padT} x2={padL} y2={H - padB} stroke="var(--chart-grid)" />
                      <line x1={padL} y1={H - padB} x2={W - padR} y2={H - padB} stroke="var(--chart-grid)" />
                      <polyline fill="none" stroke="#22D3EE" strokeWidth="2.5" points={pts} />
                      {cands.map((c, i) => {
                        const cx = xFor(i);
                        const cy = yFor(c.cvMean);
                        const isBest = c.k === supervisedResults.knn.selectedK;
                        return (
                          <g key={c.k}>
                            <circle
                              cx={cx}
                              cy={cy}
                              r={isBest ? 6 : 3.5}
                              fill={isBest ? '#8B5CF6' : '#22D3EE'}
                              stroke="#FFFFFF"
                              strokeWidth={isBest ? 2 : 0}
                            >
                              <title>
                                K={c.k}: CV={c.cvMean} (±{c.cvStd})
                              </title>
                            </circle>
                            {isBest && (
                              <text
                                x={cx}
                                y={Math.max(13, cy - 10)}
                                textAnchor="middle"
                                fill="#22D3EE"
                                fontSize="11"
                                fontWeight="700"
                                fontFamily="JetBrains Mono"
                              >
                                ★ K={c.k}
                              </text>
                            )}
                            <text
                              x={cx}
                              y={H - 10}
                              textAnchor="middle"
                              fill="var(--chart-text)"
                              fontSize="10"
                              fontFamily="JetBrains Mono"
                            >
                              {c.k}
                            </text>
                          </g>
                        );
                      })}
                      <text x={8} y={padT + 8} fill="var(--chart-text)" fontSize="10" fontFamily="JetBrains Mono">
                        {supervisedSplit.taskType === 'classification' ? `${(hi * 100).toFixed(0)}%` : hi.toFixed(2)}
                      </text>
                      <text x={8} y={H - padB} fill="var(--chart-text)" fontSize="10" fontFamily="JetBrains Mono">
                        {supervisedSplit.taskType === 'classification' ? `${(lo * 100).toFixed(0)}%` : lo.toFixed(2)}
                      </text>
                    </svg>
                  </div>
                );
              })()}
            </article>
          )}
        </div>
      ) : (
        <>

      {/* Quick Algorithm Switcher Bar for Unsupervised Visualizations */}
      <div className="bg-surface-card border border-border-subtle rounded-lg p-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-label text-[12px] font-semibold text-on-surface-variant mr-1">
            Inspect Algorithm:
          </span>
          {(['kmeans', 'kmedoids', 'agnes', 'diana', 'dbscan'] as AlgorithmId[]).map((id) => {
            const res = results[id];
            const isActive = id === selectedAlgo;
            const isRec = id === autoKResult.recommendation.algorithmId;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setSelectedAlgo(id)}
                className={`px-3 py-1.5 rounded-md text-[12px] font-label font-semibold transition-colors whitespace-nowrap ${
                  isActive
                    ? 'bg-primary text-on-primary'
                    : 'bg-surface-elevated border border-border-subtle text-on-surface-variant hover:text-on-surface'
                }`}
              >
                {res.name}
                {isRec ? ' ★' : ''}
              </button>
            );
          })}
        </div>
        <span className="font-mono text-[12px] text-secondary">
          Sil={activeResult.silhouette !== null ? activeResult.silhouette.toFixed(settings.precision) : 'N/A'} ·{' '}
          {activeResult.clusterCount} clusters
          {activeResult.noiseCount > 0 ? ` · ${activeResult.noiseCount} noise` : ''}
        </span>
      </div>

      {/* Featured PCA / ACP 2D Projection Scatter Plot (matching reference style) */}
      <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4">
        <header className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-headline text-[18px] font-bold text-on-surface">
              Visualisation (projection ACP / PCA 2D) — {activeResult.name}
            </h2>
            <p className="text-[13px] text-on-surface-variant">
              {activeResult.name} · PC1 ({processed.pcaVariance[0]}%) × PC2 ({processed.pcaVariance[1]}%) ·{' '}
              {(processed.pcaVariance[0] + processed.pcaVariance[1]).toFixed(1)}% variance retained
            </p>
          </div>
          <div className="flex items-center gap-3">
            {isRecommendedAlgo && (
              <span className="font-mono text-[12px] font-semibold text-success">
                ★ Best Recommended Model
              </span>
            )}
            <span className="font-mono text-[12px] text-secondary">
              Active: {activeResult.name}
            </span>
          </div>
        </header>

        <div className="relative bg-surface-canvas border border-border-subtle rounded-md p-4 flex flex-col gap-3">
          <svg
            viewBox="0 0 860 300"
            className="w-full h-72 sm:h-80"
            role="img"
            aria-label="PCA 2D projection scatter plot with cluster centroids"
          >
            <text x="14" y="22" fill="var(--chart-text)" fontSize="12" fontFamily="DM Sans, sans-serif">
              PC2
            </text>

            {pcaPlot.points.map((pt) => {
              const isNoise = pt.cluster < 0;
              const fill = isNoise
                ? '#F43F5E'
                : CLUSTER_COLORS[pt.cluster % CLUSTER_COLORS.length];
              return (
                <circle
                  key={pt.idx}
                  cx={pt.px}
                  cy={pt.py}
                  r={hoveredPCA?.idx === pt.idx ? 6.5 : isNoise ? 3.5 : 4.5}
                  fill={fill}
                  opacity={isNoise ? 0.65 : 0.88}
                  className="cursor-pointer transition-transform duration-150"
                  onMouseEnter={() =>
                    setHoveredPCA({
                      idx: pt.idx,
                      x: pt.rawX,
                      y: pt.rawY,
                      cluster: pt.cluster,
                    })
                  }
                  onMouseLeave={() => setHoveredPCA(null)}
                />
              );
            })}

            {pcaPlot.centroids.map((c) => (
              <circle
                key={`pca-centroid-${c.cluster}`}
                cx={c.px}
                cy={c.py}
                r={8.5}
                fill="#FFFFFF"
                stroke="#0F172A"
                strokeWidth="2.8"
                className="cursor-pointer"
                onMouseEnter={() =>
                  setHoveredPCA({
                    idx: 0,
                    x: c.rawX,
                    y: c.rawY,
                    cluster: c.cluster,
                  })
                }
                onMouseLeave={() => setHoveredPCA(null)}
              />
            ))}

            <text x="822" y="288" fill="var(--chart-text)" fontSize="12" fontFamily="DM Sans, sans-serif">
              PC1
            </text>
          </svg>

          {/* Bottom-left reference-style legend */}
          <div className="flex flex-wrap items-center gap-5 text-[13px] pt-1">
            {activeResult.clusterSizes.map((cs) => (
              <span key={cs.cluster} className="inline-flex items-center gap-2 tabular-nums">
                <span
                  className="w-3 h-3 rounded-full"
                  style={{
                    backgroundColor:
                      cs.cluster < 0 ? '#F43F5E' : CLUSTER_COLORS[cs.cluster % CLUSTER_COLORS.length],
                  }}
                />
                <span className="text-on-surface">
                  {cs.cluster < 0 ? `Noise (${cs.count})` : `Cluster ${cs.cluster} (${cs.count})`}
                </span>
              </span>
            ))}
            {pcaPlot.centroids.length > 0 && (
              <span className="inline-flex items-center gap-2 text-on-surface">
                <span className="w-3.5 h-3.5 rounded-full bg-white border-2 border-slate-900 inline-block" />
                <span>white = centroids</span>
              </span>
            )}
          </div>

          {hoveredPCA && (
            <div className="absolute top-3 right-3 bg-surface-elevated border border-border-strong rounded px-3 py-1.5 text-[11px] font-mono text-on-surface shadow-md pointer-events-none">
              {hoveredPCA.idx === 0
                ? `Centroid · Cluster ${hoveredPCA.cluster}`
                : `Sample #${hoveredPCA.idx} · ${
                    hoveredPCA.cluster < 0 ? 'Noise (-1)' : `Cluster ${hoveredPCA.cluster}`
                  }`}{' '}
              · PC1: {hoveredPCA.x.toFixed(2)}, PC2: {hoveredPCA.y.toFixed(2)}
            </div>
          )}
        </div>
      </article>

      {/* Metrics vs K (K = 2..10) Comparative Curves */}
      <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4">
        <header className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div>
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">
              Metrics Evolution Across K = 2..10 (Best K &amp; Best Algorithm Highlighted)
            </h2>
            <p className="text-[13px] text-on-surface-variant">
              Recommended: <strong className="text-secondary">{autoKResult.recommendation.algorithmName}</strong>
              {autoKResult.recommendation.bestK ? ` at K = ${autoKResult.recommendation.bestK}` : ''} · Compare Silhouette ↑, Davies-Bouldin ↓, and Calinski-Harabasz ↑
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {(
              [
                ['silhouette', 'Silhouette ↑'],
                ['daviesBouldin', 'Davies-Bouldin ↓'],
                ['calinskiHarabasz', 'Calinski-Harabasz ↑'],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setKMetricTab(key)}
                className={`px-3 py-1.5 rounded text-[12px] font-label font-semibold transition-colors whitespace-nowrap ${
                  kMetricTab === key
                    ? 'bg-primary text-on-primary'
                    : 'bg-surface-elevated border border-border-subtle text-on-surface-variant hover:text-on-surface'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </header>

        <div className="bg-surface-canvas border border-border-subtle rounded-md p-4 flex flex-col gap-3">
          {(() => {
            const ks = autoKResult.kRange;
            const series = autoKResult.byAlgorithm;
            const allVals: number[] = [];
            series.forEach((s) =>
              s.entries.forEach((e) => {
                const v = e[kMetricTab];
                if (v !== null) allVals.push(v);
              })
            );
            const minV = allVals.length ? Math.min(...allVals) : 0;
            const maxV = allVals.length ? Math.max(...allVals) : 1;
            const spanV = maxV - minV || 1;
            const getX = (k: number) =>
              55 + ((k - ks[0]) / Math.max(1, ks[ks.length - 1] - ks[0])) * 760;
            const getY = (val: number) => 195 - ((val - minV) / spanV) * 165;

            return (
              <>
                <svg viewBox="0 0 860 230" className="w-full h-56" role="img" aria-label="Metrics across K values 2 to 10">
                  <line x1="55" y1="25" x2="55" y2="195" stroke="var(--chart-grid)" />
                  <line x1="55" y1="195" x2="825" y2="195" stroke="var(--chart-grid)" />
                  <text x="12" y="34" fill="var(--chart-text)" fontSize="10" fontFamily="JetBrains Mono">
                    {maxV.toFixed(kMetricTab === 'calinskiHarabasz' ? 0 : 2)}
                  </text>
                  <text x="12" y="198" fill="var(--chart-text)" fontSize="10" fontFamily="JetBrains Mono">
                    {minV.toFixed(kMetricTab === 'calinskiHarabasz' ? 0 : 2)}
                  </text>
                  {ks.map((kVal) => (
                    <g key={kVal}>
                      <line x1={getX(kVal)} y1="25" x2={getX(kVal)} y2="195" stroke="var(--chart-grid)" strokeDasharray="3 3" opacity="0.5" />
                      <text x={getX(kVal)} y="214" textAnchor="middle" fill="var(--chart-text)" fontSize="10" fontFamily="JetBrains Mono">
                        K={kVal}
                      </text>
                    </g>
                  ))}

                  {series.map((s, sIdx) => {
                    const color = CLUSTER_COLORS[sIdx % CLUSTER_COLORS.length];
                    const isBestAlgo = s.algorithmId === autoKResult.recommendation.algorithmId;
                    const pts = s.entries
                      .filter((e) => e[kMetricTab] !== null)
                      .map((e) => `${getX(e.k).toFixed(1)},${getY(e[kMetricTab]!).toFixed(1)}`)
                      .join(' ');
                    const bestKVal = s.bestEntry[kMetricTab];
                    return (
                      <g key={s.algorithmId}>
                        {pts && (
                          <polyline
                            fill="none"
                            stroke={color}
                            strokeWidth={isBestAlgo ? 3 : 1.7}
                            opacity={isBestAlgo ? 1 : 0.72}
                            points={pts}
                          />
                        )}
                        {s.entries.map(
                          (e) =>
                            e[kMetricTab] !== null && (
                              <circle
                                key={e.k}
                                cx={getX(e.k)}
                                cy={getY(e[kMetricTab]!)}
                                r={e.k === s.bestK ? (isBestAlgo ? 6.5 : 4.5) : 2.5}
                                fill={e.k === s.bestK ? '#FFFFFF' : color}
                                stroke={e.k === s.bestK ? color : 'none'}
                                strokeWidth={e.k === s.bestK ? 2.5 : 0}
                              />
                            )
                        )}
                        {isBestAlgo && bestKVal !== null && (
                          <text
                            x={getX(s.bestK)}
                            y={Math.max(16, getY(bestKVal) - 10)}
                            textAnchor="middle"
                            fill="#22D3EE"
                            fontSize="10"
                            fontFamily="JetBrains Mono"
                            fontWeight="bold"
                          >
                            ★ {s.shortLabel} K={s.bestK}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </svg>

                <div className="flex flex-wrap items-center gap-4 text-[12px]">
                  {series.map((s, sIdx) => {
                    const color = CLUSTER_COLORS[sIdx % CLUSTER_COLORS.length];
                    const isBestAlgo = s.algorithmId === autoKResult.recommendation.algorithmId;
                    return (
                      <span key={s.algorithmId} className="inline-flex items-center gap-1.5 tabular-nums">
                        <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: color }} />
                        <span className={isBestAlgo ? 'text-secondary font-semibold' : 'text-on-surface'}>
                          {s.shortLabel} (Best K={s.bestK}){isBestAlgo ? ' ★' : ''}
                        </span>
                      </span>
                    );
                  })}
                </div>
              </>
            );
          })()}
        </div>
      </article>

      {/* 2D Feature Scatter & 3D Scatter Plots */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
        {/* 2D Scatter Plot */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4 h-full">
          <header className="flex items-center justify-between gap-2">
            <div>
              <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                Interactive 2D Feature Scatter &amp; Noise Detection
              </h2>
              <p className="text-[13px] text-on-surface-variant">
                {activeResult.name} · {activeX} vs {activeY}
                {activeResult.noiseCount > 0 ? ` · ${activeResult.noiseCount} noise pts` : ''}
              </p>
            </div>
            <span className="font-mono text-[11px] font-semibold text-secondary">2D View</span>
          </header>

          <div className="relative bg-surface-canvas border border-border-subtle rounded-md p-4 flex-1 flex items-center justify-center">
            <svg viewBox="0 0 460 250" className="w-full h-60" role="img" aria-label="2D scatter plot">
              <line x1="42" y1="20" x2="42" y2="225" stroke="var(--chart-grid)" />
              <line x1="42" y1="225" x2="442" y2="225" stroke="var(--chart-grid)" />
              <line x1="42" y1="155" x2="442" y2="155" stroke="var(--chart-grid)" strokeDasharray="3 3" />
              <line x1="42" y1="88" x2="442" y2="88" stroke="var(--chart-grid)" strokeDasharray="3 3" />

              {points2D.map((pt) => {
                const isNoise = pt.cluster < 0;
                const fill = isNoise
                  ? '#F43F5E'
                  : CLUSTER_COLORS[pt.cluster % CLUSTER_COLORS.length];
                return (
                  <circle
                    key={pt.idx}
                    cx={pt.px}
                    cy={pt.py}
                    r={isNoise ? 3.8 : 4}
                    fill={fill}
                    stroke={isNoise ? '#FFF1F2' : 'none'}
                    strokeWidth={isNoise ? 0.8 : 0}
                    opacity={isNoise ? 0.78 : 0.88}
                    className="cursor-pointer"
                    onMouseEnter={() =>
                      setHovered2D({ idx: pt.idx, x: pt.vx, y: pt.vy, cluster: pt.cluster })
                    }
                    onMouseLeave={() => setHovered2D(null)}
                  />
                );
              })}

              {centroids2D.map((c) => (
                <circle
                  key={c.cluster}
                  cx={c.px}
                  cy={c.py}
                  r={7.5}
                  fill="#FFFFFF"
                  stroke="#0F172A"
                  strokeWidth="2.5"
                />
              ))}

              <text x="190" y="244" fill="var(--chart-text)" fontSize="11" fontFamily="DM Sans, sans-serif">
                {activeX}
              </text>
            </svg>

            {hovered2D && (
              <div className="absolute top-3 right-3 bg-surface-elevated border border-border-strong rounded px-3 py-1.5 text-[11px] font-mono text-on-surface shadow-md pointer-events-none">
                #{hovered2D.idx} · {hovered2D.cluster < 0 ? 'Noise (-1)' : `Cluster ${hovered2D.cluster}`} · ({hovered2D.x.toFixed(1)}, {hovered2D.y.toFixed(1)})
              </div>
            )}
          </div>
        </article>

        {/* 3D Scatter Plot */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4 h-full">
          <header className="flex items-center justify-between gap-3">
            <div>
              <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                Interactive 3D Scatter Projection
              </h2>
              <p className="text-[13px] text-on-surface-variant">
                {activeResult.name} · {activeX} × {activeY} × {activeZ}
              </p>
            </div>
            <span className="font-mono text-[11px] font-semibold text-secondary">3D Isometric</span>
          </header>

          <div className="relative bg-surface-canvas border border-border-subtle rounded-md p-4 flex-1 flex flex-col items-center justify-center gap-3">
            <svg viewBox="0 0 460 225" className="w-full h-52" role="img" aria-label="3D isometric cluster scatter plot">
              <line x1="230" y1="125" x2="230" y2="25" stroke="var(--border-strong)" strokeWidth="1.5" />
              <line x1="230" y1="125" x2="395" y2="188" stroke="var(--border-strong)" strokeWidth="1.5" />
              <line x1="230" y1="125" x2="65" y2="188" stroke="var(--border-strong)" strokeWidth="1.5" />
              <text x="236" y="34" fill="var(--chart-text)" fontSize="10" fontFamily="JetBrains Mono">
                Z: {activeZ}
              </text>
              <text x="320" y="202" fill="var(--chart-text)" fontSize="10" fontFamily="JetBrains Mono">
                X: {activeX}
              </text>
              <text x="45" y="202" fill="var(--chart-text)" fontSize="10" fontFamily="JetBrains Mono">
                Y: {activeY}
              </text>
              {points3D.map((pt) => (
                <circle
                  key={pt.idx}
                  cx={pt.sx}
                  cy={pt.sy}
                  r={hovered3D?.idx === pt.idx ? 6 : pt.cluster < 0 ? 3.2 : 4}
                  fill={
                    pt.cluster < 0
                      ? '#F43F5E'
                      : CLUSTER_COLORS[pt.cluster % CLUSTER_COLORS.length]
                  }
                  opacity={pt.cluster < 0 ? 0.72 : 0.86}
                  className="cursor-pointer"
                  onMouseEnter={() => setHovered3D({ idx: pt.idx, cluster: pt.cluster })}
                  onMouseLeave={() => setHovered3D(null)}
                />
              ))}
            </svg>
            {hovered3D && (
              <div className="absolute top-3 right-3 bg-surface-elevated border border-border-strong rounded px-2.5 py-1 text-[11px] font-mono text-on-surface shadow-md pointer-events-none">
                #{hovered3D.idx} · {hovered3D.cluster < 0 ? 'Noise (-1)' : `Cluster ${hovered3D.cluster}`}
              </div>
            )}
            <label className="w-full max-w-xs flex items-center gap-3 text-[12px] text-on-surface-variant">
              <span className="font-label font-semibold shrink-0">Rotate Azimuth</span>
              <input
                type="range"
                min={-60}
                max={60}
                value={azimuth}
                onChange={(e) => setAzimuth(Number(e.target.value))}
                className="w-full accent-secondary cursor-pointer"
              />
              <span className="font-mono tabular-nums w-9 text-right">{azimuth}°</span>
            </label>
          </div>
        </article>
      </section>

      {/* Elbow + Silhouette */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
        {/* Elbow Method Curve */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col gap-3 h-full">
          <header className="flex items-center justify-between gap-2">
            <div>
              <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                Elbow Method Curve — {activeResult.shortLabel}
              </h2>
              <p className="text-[12px] text-on-surface-variant">
                {activeResult.elbowMeta?.subtitle ?? `${activeResult.name} inertia across k`}
              </p>
            </div>
            <span className="font-mono text-[12px] text-secondary tabular-nums shrink-0">
              {activeResult.elbowMeta?.mode === 'kdist'
                ? `Active ε = ${(activeResult.elbowMeta.activeValue ?? 0).toFixed(2)}`
                : `Active k = ${activeResult.elbowMeta?.activeValue ?? activeResult.clusterCount}`}
            </span>
          </header>
          <div className="bg-surface-canvas border border-border-subtle rounded-md p-3 flex-1 flex items-center justify-center">
            {elbowPoints.length === 0 ? (
              <p className="text-[12px] text-on-surface-variant">Not enough samples to compute elbow curve.</p>
            ) : (
              <svg viewBox="0 0 280 185" className="w-full h-44" role="img" aria-label="Elbow method inertia curve">
                <line x1="42" y1="18" x2="42" y2="150" stroke="var(--chart-grid)" />
                <line x1="42" y1="150" x2="262" y2="150" stroke="var(--chart-grid)" />
                {(() => {
                  const maxI = Math.max(...elbowPoints.map((p) => p.inertia), 1e-6);
                  const minI = Math.min(...elbowPoints.map((p) => p.inertia), 0);
                  const span = maxI - minI || 1;
                  const thresholdVal = activeResult.elbowMeta?.activeValue;
                  const thresholdY =
                    activeResult.elbowMeta?.mode === 'kdist' && thresholdVal !== undefined
                      ? Math.max(18, Math.min(150, 145 - ((thresholdVal - minI) / span) * 115))
                      : null;
                  return (
                    <>
                      <text x="6" y="28" fill="var(--chart-text)" fontSize="9" fontFamily="JetBrains Mono">
                        {maxI >= 100 ? Math.round(maxI) : maxI.toFixed(2)}
                      </text>
                      <text x="6" y="148" fill="var(--chart-text)" fontSize="9" fontFamily="JetBrains Mono">
                        {minI >= 100 ? Math.round(minI) : minI.toFixed(2)}
                      </text>
                      {thresholdY !== null && (
                        <>
                          <line
                            x1="42"
                            y1={thresholdY}
                            x2="262"
                            y2={thresholdY}
                            stroke="#22D3EE"
                            strokeDasharray="4 3"
                            strokeWidth="1.5"
                          />
                          <text x="200" y={Math.max(14, thresholdY - 5)} fill="#22D3EE" fontSize="9" fontFamily="JetBrains Mono">
                            ε = {thresholdVal!.toFixed(2)}
                          </text>
                        </>
                      )}
                      {elbowPoints.length > 1 && (
                        <polyline
                          fill="none"
                          stroke="#8B5CF6"
                          strokeWidth="2.5"
                          points={elbowPoints.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')}
                        />
                      )}
                      {elbowPoints.map((p, idx) => {
                        const isKMode = activeResult.elbowMeta?.mode !== 'kdist';
                        const activeK = activeResult.elbowMeta?.activeValue ?? activeResult.clusterCount;
                        const isActiveK = isKMode && p.k === activeK;
                        const showTick = isKMode || idx === 0 || idx === Math.floor(elbowPoints.length / 2) || idx === elbowPoints.length - 1;
                        return (
                          <g key={p.k}>
                            <circle
                              cx={p.x}
                              cy={p.y}
                              r={isActiveK ? 5.5 : isKMode ? 3.5 : 2.5}
                              fill={isActiveK ? '#22D3EE' : '#8B5CF6'}
                              stroke={isActiveK ? '#FFFFFF' : 'none'}
                              strokeWidth="1.5"
                            >
                              <title>
                                {isKMode ? `k=${p.k}: WCSS=${p.inertia}` : `Sample #${p.k}: dist=${p.inertia}`}
                              </title>
                            </circle>
                            {showTick && (
                              <text x={p.x} y="164" textAnchor="middle" fill="var(--chart-text)" fontSize="9" fontFamily="JetBrains Mono">
                                {p.k}
                              </text>
                            )}
                          </g>
                        );
                      })}
                      <text x="150" y="178" textAnchor="middle" fill="var(--chart-text)" fontSize="9" fontFamily="JetBrains Mono">
                        {activeResult.elbowMeta?.xLabel ?? 'k'}
                      </text>
                    </>
                  );
                })()}
              </svg>
            )}
          </div>
        </article>

        {/* Silhouette Analysis */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col gap-3 h-full">
          <header className="flex items-center justify-between gap-2">
            <div>
              <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                Silhouette Analysis — {activeResult.shortLabel}
              </h2>
              <p className="text-[12px] text-on-surface-variant">
                Sorted per-sample Silhouette profile by cluster
              </p>
            </div>
            <span className="font-mono text-[12px] text-secondary tabular-nums shrink-0">
              Avg: {activeResult.silhouette !== null ? activeResult.silhouette.toFixed(settings.precision) : 'N/A'}
            </span>
          </header>
          <div className="bg-surface-canvas border border-border-subtle rounded-md p-3 flex-1 flex items-center justify-center">
            {activeResult.silhouette === null || !activeResult.silhouetteProfile?.length ? (
              <p className="text-[12px] text-on-surface-variant text-center px-4">
                Silhouette profile requires at least 2 valid non-noise clusters.
              </p>
            ) : (
              <svg viewBox="0 0 280 185" className="w-full h-44" role="img" aria-label="Silhouette coefficient profile per cluster">
                {(() => {
                  const profile = activeResult.silhouetteProfile!;
                  const allScores = profile.flatMap((c) => c.scores);
                  const minS = Math.min(-0.15, ...allScores);
                  const maxS = Math.max(0.85, ...allScores);
                  const spanS = maxS - minS || 1;
                  const xZero = 32 + ((0 - minS) / spanS) * 230;
                  const mapX = (s: number) => 32 + ((s - minS) / spanS) * 230;
                  const avgX = mapX(activeResult.silhouette ?? 0);
                  const gap = 5;
                  const totalSamples = Math.max(1, allScores.length);
                  const availH = Math.max(40, 142 - gap * Math.max(0, profile.length - 1));
                  let curY = 14;

                  return (
                    <>
                      <line x1={xZero} y1="10" x2={xZero} y2="158" stroke="var(--chart-grid)" strokeWidth="1" />
                      {profile.map((grp) => {
                        const h = Math.max(8, (grp.scores.length / totalSamples) * availH);
                        const yStart = curY;
                        const yEnd = curY + h;
                        curY = yEnd + gap;
                        const pts: string[] = [`${xZero.toFixed(1)},${yStart.toFixed(1)}`];
                        const scLen = grp.scores.length;
                        grp.scores.forEach((sVal, sIdx) => {
                          const py = yStart + ((sIdx + 0.5) / Math.max(1, scLen)) * h;
                          pts.push(`${mapX(sVal).toFixed(1)},${py.toFixed(1)}`);
                        });
                        pts.push(`${xZero.toFixed(1)},${yEnd.toFixed(1)}`);
                        const color = CLUSTER_COLORS[grp.cluster % CLUSTER_COLORS.length];
                        return (
                          <g key={grp.cluster}>
                            <polygon points={pts.join(' ')} fill={color} opacity="0.82" />
                            <text
                              x="8"
                              y={(yStart + yEnd) / 2 + 3}
                              fill="var(--chart-text)"
                              fontSize="9"
                              fontFamily="JetBrains Mono"
                            >
                              C{grp.cluster}
                            </text>
                          </g>
                        );
                      })}
                      <line
                        x1={avgX}
                        y1="10"
                        x2={avgX}
                        y2="160"
                        stroke="#F43F5E"
                        strokeDasharray="4 3"
                        strokeWidth="1.5"
                      />
                      <text
                        x={Math.min(220, avgX + 4)}
                        y="174"
                        fill="#F43F5E"
                        fontSize="9.5"
                        fontFamily="JetBrains Mono"
                      >
                        Avg = {activeResult.silhouette.toFixed(3)}
                      </text>
                      <text x={xZero} y="174" textAnchor="middle" fill="var(--chart-text)" fontSize="9" fontFamily="JetBrains Mono">
                        0
                      </text>
                    </>
                  );
                })()}
              </svg>
            )}
          </div>
        </article>
      </section>

      {/* Hierarchical Dendrogram + Cluster Distribution Histogram */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4 h-full">
          <header className="flex items-center justify-between gap-2">
            <div>
              <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                Hierarchical Dendrogram — {activeResult.shortLabel}
              </h2>
              <p className="text-[13px] text-on-surface-variant">
                {dendrogram.subtitle}
              </p>
            </div>
            <span className="font-mono text-[12px] text-secondary shrink-0">
              {activeResult.clusterCount} subtrees
            </span>
          </header>
          <div className="bg-surface-canvas border border-border-subtle rounded-md p-4 flex-1 flex items-center justify-center">
            <svg viewBox="0 0 440 190" className="w-full h-44" role="img" aria-label="Hierarchical clustering dendrogram">
              <line x1="24" y1="168" x2="420" y2="168" stroke="var(--chart-grid)" strokeWidth="1" />
              <line x1="24" y1="22" x2="24" y2="168" stroke="var(--chart-grid)" strokeWidth="1" />
              {dendrogram.segments.map((seg, idx) => {
                const color =
                  seg.cluster === -1
                    ? '#F43F5E'
                    : seg.cluster >= 0
                      ? CLUSTER_COLORS[seg.cluster % CLUSTER_COLORS.length]
                      : '#94A3B8';
                return (
                  <line
                    key={idx}
                    x1={seg.x1}
                    y1={seg.y1}
                    x2={seg.x2}
                    y2={seg.y2}
                    stroke={color}
                    strokeWidth={seg.cluster >= -1 ? 1.8 : 1.5}
                    opacity={seg.cluster >= -1 ? 0.95 : 0.8}
                  />
                );
              })}
              <line
                x1="24"
                y1={dendrogram.cutY}
                x2="420"
                y2={dendrogram.cutY}
                stroke="#F43F5E"
                strokeDasharray="5 4"
                strokeWidth="1.4"
              />
              <text
                x="30"
                y={Math.max(14, dendrogram.cutY - 6)}
                fill="#F43F5E"
                fontSize="10"
                fontFamily="JetBrains Mono"
              >
                Cut threshold (k={activeResult.clusterCount})
              </text>
              <text x="220" y="183" textAnchor="middle" fill="var(--chart-text)" fontSize="9.5" fontFamily="JetBrains Mono">
                {dendrogram.leafCount} Stratified Leaves ({activeResult.shortLabel})
              </text>
            </svg>
          </div>
        </article>

        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4 h-full">
          <header className="flex items-center justify-between gap-2">
            <div>
              <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                Cluster Distribution Histogram — {activeResult.shortLabel}
              </h2>
              <p className="text-[13px] text-on-surface-variant">
                {activeResult.name} · Sample count across assigned clusters (N = {processed.netRows.toLocaleString()})
              </p>
            </div>
            <span className="font-mono text-[12px] text-secondary tabular-nums shrink-0">
              {activeResult.clusterCount} clusters{activeResult.noiseCount > 0 ? ` + ${activeResult.noiseCount} noise` : ''}
            </span>
          </header>
          <div className="bg-surface-canvas border border-border-subtle rounded-md p-4 flex-1 flex items-center justify-center">
            <svg viewBox="0 0 440 190" className="w-full h-44" role="img" aria-label="Cluster size histogram">
              <line x1="30" y1="155" x2="415" y2="155" stroke="var(--chart-grid)" />
              {(() => {
                const items = activeResult.clusterSizes;
                const maxCnt = Math.max(...items.map((i) => i.count), 1);
                const slotW = 365 / Math.max(1, items.length);
                const barW = Math.min(54, Math.max(12, slotW * 0.65));
                return items.map((item, idx) => {
                  const h = Math.max(10, (item.count / maxCnt) * 115);
                  const x = 38 + idx * slotW + (slotW - barW) / 2;
                  const y = 155 - h;
                  const fill =
                    item.cluster < 0
                      ? '#F43F5E'
                      : CLUSTER_COLORS[item.cluster % CLUSTER_COLORS.length];
                  return (
                    <g key={item.cluster}>
                      <rect x={x} y={y} width={barW} height={h} rx="4" fill={fill}>
                        <title>
                          {item.cluster < 0 ? 'Noise (-1)' : `Cluster ${item.cluster}`}: {item.count} samples ({((item.count / Math.max(1, processed.netRows)) * 100).toFixed(1)}%)
                        </title>
                      </rect>
                      <text
                        x={x + barW / 2}
                        y={y - 6}
                        textAnchor="middle"
                        fill="var(--on-surface)"
                        fontSize={items.length > 8 ? '9.5' : '11'}
                        fontFamily="JetBrains Mono"
                      >
                        {item.count}
                      </text>
                      <text
                        x={x + barW / 2}
                        y="174"
                        textAnchor="middle"
                        fill="var(--chart-text)"
                        fontSize={items.length > 8 ? '9' : '10'}
                      >
                        {item.cluster < 0 ? 'Noise' : `C${item.cluster}`}
                      </text>
                    </g>
                  );
                });
              })()}
            </svg>
          </div>
        </article>
      </section>
      </>
      )}
    </div>
  );
};
