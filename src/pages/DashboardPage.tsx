import React, { useMemo, useState } from 'react';
import {
  Award,
  BarChart3,
  Columns3,
  Cpu,
  FileText,
  GitBranch,
  GitCompare,
  Play,
  PlayCircle,
  Rows3,
  Trophy,
  UploadCloud,
} from 'lucide-react';
import {
  AlgorithmId,
  AlgorithmRunResult,
  DatasetInfo,
  ExperimentRecord,
  PageId,
  ProcessedDataset,
  SupervisedAlgorithmId,
  SupervisedExperimentRecord,
  SupervisedModelResult,
  SupervisedSplitData,
  WorkspaceSettings,
} from '../types/clustering';
import { recommendBestSupervisedModel } from '../utils/supervisedEngine';

interface DashboardPageProps {
  dataset: DatasetInfo;
  processed: ProcessedDataset;
  results: Record<AlgorithmId, AlgorithmRunResult>;
  experiments: ExperimentRecord[];
  supervisedSplit: SupervisedSplitData;
  supervisedResults: Record<SupervisedAlgorithmId, SupervisedModelResult>;
  supervisedExperiments: SupervisedExperimentRecord[];
  settings: WorkspaceSettings;
  onNavigate: (page: PageId) => void;
}

const CLUSTER_COLORS = ['#8B5CF6', '#22D3EE', '#F59E0B', '#10B981', '#F472B6', '#60A5FA'];
const SUP_COLORS: Record<SupervisedAlgorithmId, string> = {
  knn: '#22D3EE',
  c45: '#8B5CF6',
  cart: '#10B981',
};

export const DashboardPage: React.FC<DashboardPageProps> = ({
  dataset,
  processed,
  results,
  experiments,
  supervisedSplit,
  supervisedResults,
  supervisedExperiments,
  settings,
  onNavigate,
}) => {
  const [hoveredPoint, setHoveredPoint] = useState<{
    idx: number;
    x: number;
    y: number;
    cluster: number;
  } | null>(null);

  const resultList = Object.values(results);

  const bestAlgorithm = useMemo(() => {
    const valid = resultList.filter((r) => r.silhouette !== null);
    if (valid.length === 0) return null;
    return valid.reduce((best, cur) =>
      (cur.silhouette ?? -1) > (best.silhouette ?? -1) ? cur : best
    );
  }, [resultList]);

  const supList = useMemo(
    () => [supervisedResults.knn, supervisedResults.c45, supervisedResults.cart],
    [supervisedResults]
  );

  const { best: bestSupervised } = useMemo(
    () => recommendBestSupervisedModel(supervisedResults),
    [supervisedResults]
  );

  const numericCount = dataset.columns.filter((c) => c.isNumeric).length;
  const catCount = dataset.columns.length - numericCount;

  // Normalize PCA points & centroids for Unsupervised dashboard scatter preview
  const { scatterPoints, pcaCentroids } = useMemo(() => {
    const pts = processed.pcaPoints;
    if (pts.length === 0) return { scatterPoints: [], pcaCentroids: [] };
    const stride = Math.max(1, Math.floor(pts.length / 500));
    const sampled: Array<{ idx: number; px: number; py: number; rawX: number; rawY: number; cluster: number }> = [];
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < pts.length; i += stride) {
      if (pts[i].x < minX) minX = pts[i].x;
      if (pts[i].x > maxX) maxX = pts[i].x;
      if (pts[i].y < minY) minY = pts[i].y;
      if (pts[i].y > maxY) maxY = pts[i].y;
    }
    const spanX = maxX - minX || 1;
    const spanY = maxY - minY || 1;
    const activeRes = bestAlgorithm ?? results.kmeans;
    const labels = activeRes.labels;
    for (let i = 0; i < pts.length; i += stride) {
      const px = 42 + ((pts[i].x - minX) / spanX) * 485;
      const py = 198 - ((pts[i].y - minY) / spanY) * 164;
      sampled.push({
        idx: i + 1,
        px,
        py,
        rawX: pts[i].x,
        rawY: pts[i].y,
        cluster: labels[i] ?? 0,
      });
    }

    const clusters = Array.from(new Set(labels.filter((l) => l >= 0))).sort((a, b) => a - b);
    const cents = clusters
      .map((c) => {
        let sx = 0, sy = 0, cnt = 0;
        for (let i = 0; i < pts.length; i++) {
          if (labels[i] === c) {
            sx += pts[i].x;
            sy += pts[i].y;
            cnt += 1;
          }
        }
        return cnt > 0
          ? {
              cluster: c,
              px: 42 + ((sx / cnt - minX) / spanX) * 485,
              py: 198 - ((sy / cnt - minY) / spanY) * 164,
            }
          : null;
      })
      .filter((c): c is { cluster: number; px: number; py: number } => c !== null);

    return { scatterPoints: sampled, pcaCentroids: cents };
  }, [processed.pcaPoints, bestAlgorithm, results.kmeans]);

  const activeClusterDist = (bestAlgorithm ?? results.kmeans).clusterSizes;

  return (
    <div className="flex flex-col gap-6">
      {/* Welcome Banner */}
      <section className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="flex flex-col gap-1">
          <h1 className="font-headline text-[24px] leading-8 font-bold text-on-surface text-balance">
            Welcome to Clustering Lab – Explore, Analyze and Compare Machine Learning Algorithms.
          </h1>
          <p className="text-[14px] text-on-surface-variant text-pretty">
            {settings.courseModule} · Department {settings.department} · {settings.program} · Active Dataset:{' '}
            <span className="font-mono text-on-surface">{dataset.name}</span>
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => onNavigate('dataset')}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded bg-surface-elevated border border-border-strong text-on-surface font-label text-[14px] font-semibold hover:bg-surface-hover transition-colors duration-150 whitespace-nowrap"
          >
            <UploadCloud className="w-4 h-4" />
            <span>Upload Dataset</span>
          </button>
          <button
            type="button"
            onClick={() => onNavigate('algorithms')}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded bg-primary text-on-primary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
          >
            <Play className="w-4 h-4" />
            <span>Unsupervised</span>
          </button>
          <button
            type="button"
            onClick={() => onNavigate('supervised')}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded bg-secondary text-on-secondary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
          >
            <GitBranch className="w-4 h-4" />
            <span>Supervised</span>
          </button>
        </div>
      </section>

      {/* Shared Dataset Statistics + Strictly Separated Unsupervised / Supervised KPIs */}
      <section aria-label="Dataset and Pipeline KPIs" className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5 items-stretch">
        <article className="bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col justify-between gap-3 h-full">
          <header className="flex items-center justify-between">
            <span className="font-label text-[12px] font-medium text-on-surface-variant">Dataset Rows</span>
            <div className="w-9 h-9 rounded-md bg-primary/15 text-secondary flex items-center justify-center">
              <Rows3 className="w-4 h-4" />
            </div>
          </header>
          <div>
            <p className="font-headline text-[24px] font-bold text-on-surface tabular-nums">
              {processed.netRows.toLocaleString()}
            </p>
            <p className="text-[13px] text-on-surface-variant mt-1 truncate">
              {dataset.name} ({dataset.rows.length.toLocaleString()} raw)
            </p>
          </div>
        </article>

        <article className="bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col justify-between gap-3 h-full">
          <header className="flex items-center justify-between">
            <span className="font-label text-[12px] font-medium text-on-surface-variant">Dataset Features</span>
            <div className="w-9 h-9 rounded-md bg-secondary/15 text-secondary flex items-center justify-center">
              <Columns3 className="w-4 h-4" />
            </div>
          </header>
          <div>
            <p className="font-headline text-[24px] font-bold text-on-surface tabular-nums">
              {dataset.columns.length}
            </p>
            <p className="text-[13px] text-on-surface-variant mt-1">
              {numericCount} numeric · {catCount} categorical
            </p>
          </div>
        </article>

        <article className="bg-surface-card border border-primary/40 rounded-lg p-5 flex flex-col justify-between gap-3 h-full">
          <header className="flex items-center justify-between">
            <span className="font-label text-[12px] font-medium text-secondary">Unsupervised · Best Silhouette</span>
            <div className="w-9 h-9 rounded-md bg-primary/15 text-secondary flex items-center justify-center">
              <Award className="w-4 h-4" />
            </div>
          </header>
          <div>
            <p className="font-headline text-[24px] font-bold text-secondary tabular-nums">
              {bestAlgorithm?.silhouette !== null && bestAlgorithm?.silhouette !== undefined
                ? bestAlgorithm.silhouette.toFixed(settings.precision)
                : 'N/A'}
            </p>
            <p className="text-[13px] text-on-surface-variant mt-1 truncate">
              {bestAlgorithm ? `${bestAlgorithm.name} (${resultList.length} clustering models)` : 'No valid clusters'}
            </p>
          </div>
        </article>

        <article className="bg-surface-card border border-secondary/40 rounded-lg p-5 flex flex-col justify-between gap-3 h-full">
          <header className="flex items-center justify-between">
            <span className="font-label text-[12px] font-medium text-success">
              Supervised · {supervisedSplit.taskType === 'classification' ? 'Best F1 / Acc' : 'Best R²'}
            </span>
            <div className="w-9 h-9 rounded-md bg-success/15 text-success flex items-center justify-center">
              <Trophy className="w-4 h-4" />
            </div>
          </header>
          <div>
            <p className="font-headline text-[24px] font-bold text-success tabular-nums">
              {bestSupervised
                ? supervisedSplit.taskType === 'classification'
                  ? `${((bestSupervised.f1Score ?? 0) * 100).toFixed(1)}%`
                  : bestSupervised.r2Score?.toFixed(settings.precision) ?? 'N/A'
                : 'N/A'}
            </p>
            <p className="text-[13px] text-on-surface-variant mt-1 truncate">
              {bestSupervised ? `${bestSupervised.name} · Target: ${supervisedSplit.targetColumn}` : 'No supervised run'}
            </p>
          </div>
        </article>
      </section>

      {/* SECTION A: UNSUPERVISED LEARNING OVERVIEW */}
      <section className="flex flex-col gap-4">
        <div className="flex items-center justify-between">
          <div>
            <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-secondary">
              Category 1 · Unsupervised Learning
            </span>
            <h2 className="font-headline text-[18px] font-bold text-on-surface">
              Clustering Analytics (K-Means, K-Medoids, DBSCAN, AGNES, DIANA)
            </h2>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('comparison')}
            className="font-label text-[12px] font-semibold text-secondary hover:underline whitespace-nowrap"
          >
            Open Unsupervised Comparison →
          </button>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
          {/* PCA 2D Scatter */}
          <article className="lg:col-span-7 bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4 h-full">
            <header className="flex items-center justify-between gap-3">
              <div>
                <h3 className="font-headline text-[16px] font-semibold text-on-surface">
                  Visualisation (projection ACP / PCA 2D)
                </h3>
                <p className="text-[13px] text-on-surface-variant">
                  PC1 ({processed.pcaVariance[0]}%) vs PC2 ({processed.pcaVariance[1]}%) · {(bestAlgorithm ?? results.kmeans).name}
                </p>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('visualizations')}
                className="font-label text-[12px] font-semibold text-secondary hover:underline whitespace-nowrap"
              >
                Open Plots
              </button>
            </header>

            <div className="relative bg-surface-canvas border border-border-subtle rounded-md p-4 flex-1 flex flex-col justify-between gap-3">
              <svg viewBox="0 0 560 225" className="w-full h-56" role="img" aria-label="PCA 2D dataset distribution scatter plot">
                <text x="12" y="20" fill="var(--chart-text)" fontSize="11" fontFamily="DM Sans, sans-serif">
                  PC2
                </text>
                {scatterPoints.map((pt) => {
                  const color =
                    pt.cluster < 0
                      ? '#F43F5E'
                      : CLUSTER_COLORS[pt.cluster % CLUSTER_COLORS.length];
                  return (
                    <circle
                      key={pt.idx}
                      cx={pt.px}
                      cy={pt.py}
                      r={hoveredPoint?.idx === pt.idx ? 6 : 4}
                      fill={color}
                      opacity={0.88}
                      className="cursor-pointer transition-transform duration-150"
                      onMouseEnter={() =>
                        setHoveredPoint({
                          idx: pt.idx,
                          x: pt.rawX,
                          y: pt.rawY,
                          cluster: pt.cluster,
                        })
                      }
                      onMouseLeave={() => setHoveredPoint(null)}
                    />
                  );
                })}
                {pcaCentroids.map((c) => (
                  <circle
                    key={`centroid-${c.cluster}`}
                    cx={c.px}
                    cy={c.py}
                    r={7.5}
                    fill="#FFFFFF"
                    stroke="#0F172A"
                    strokeWidth="2.5"
                  />
                ))}
                <text x="526" y="216" fill="var(--chart-text)" fontSize="11" fontFamily="DM Sans, sans-serif">
                  PC1
                </text>
              </svg>
              <div className="flex flex-wrap items-center gap-4 text-[12px] text-on-surface-variant pt-1">
                {activeClusterDist.slice(0, 5).map((cs) => (
                  <span key={cs.cluster} className="inline-flex items-center gap-1.5 tabular-nums">
                    <span
                      className="w-2.5 h-2.5 rounded-full"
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
                {pcaCentroids.length > 0 && (
                  <span className="inline-flex items-center gap-1.5 text-on-surface">
                    <span className="w-3 h-3 rounded-full bg-white border-2 border-slate-900 inline-block" />
                    <span>white = centroids</span>
                  </span>
                )}
              </div>
              {hoveredPoint && (
                <div className="absolute top-3 right-3 bg-surface-elevated border border-border-strong rounded px-3 py-1.5 text-[11px] font-mono text-on-surface shadow-md pointer-events-none">
                  Sample #{hoveredPoint.idx} · Cluster {hoveredPoint.cluster < 0 ? 'Noise' : hoveredPoint.cluster} · ({hoveredPoint.x.toFixed(2)}, {hoveredPoint.y.toFixed(2)})
                </div>
              )}
            </div>
          </article>

          {/* Unsupervised Performance Bars & Cluster Distribution */}
          <article className="lg:col-span-5 bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col justify-between gap-5 h-full">
            <div className="flex flex-col gap-3.5">
              <header className="flex items-center justify-between">
                <div>
                  <h3 className="font-headline text-[16px] font-semibold text-on-surface">
                    Unsupervised Silhouette Performance
                  </h3>
                  <p className="text-[13px] text-on-surface-variant">Internal validation only</p>
                </div>
                <Cpu className="w-4 h-4 text-secondary" />
              </header>

              <div className="flex flex-col gap-2.5">
                {resultList
                  .slice()
                  .sort((a, b) => (b.silhouette ?? -1) - (a.silhouette ?? -1))
                  .slice(0, 6)
                  .map((res, idx) => {
                    const pct = res.silhouette !== null ? Math.max(4, Math.min(100, res.silhouette * 100)) : 0;
                    const barColor = CLUSTER_COLORS[idx % CLUSTER_COLORS.length];
                    return (
                      <div key={res.id} className="flex flex-col gap-1">
                        <div className="flex justify-between text-[12px]">
                          <span className="text-on-surface font-medium truncate">{res.name}</span>
                          <span className="font-mono text-secondary tabular-nums">
                            {res.silhouette !== null ? res.silhouette.toFixed(settings.precision) : 'N/A'}
                          </span>
                        </div>
                        <div className="w-full h-2 rounded-full bg-surface-canvas overflow-hidden">
                          <div
                            className="h-full rounded-full transition-all duration-300"
                            style={{ width: `${pct}%`, backgroundColor: barColor }}
                          />
                        </div>
                      </div>
                    );
                  })}
              </div>
            </div>

            <div className="pt-4 border-t border-border-subtle flex flex-col gap-2.5">
              <div className="flex items-center justify-between text-[12px]">
                <span className="font-label font-semibold text-on-surface">
                  Cluster Distribution ({(bestAlgorithm ?? results.kmeans).shortLabel})
                </span>
                <span className="font-mono text-on-surface-variant tabular-nums">
                  {activeClusterDist.length} groups
                </span>
              </div>
              <div className="grid grid-cols-4 gap-2">
                {activeClusterDist.slice(0, 4).map((c) => (
                  <div
                    key={c.cluster}
                    className="rounded bg-surface-canvas border border-border-subtle px-2.5 py-2 flex flex-col"
                  >
                    <span className="text-[11px] text-on-surface-variant">
                      {c.cluster < 0 ? 'Noise' : `C${c.cluster}`}
                    </span>
                    <span
                      className="font-mono text-[13px] font-semibold tabular-nums"
                      style={{
                        color: c.cluster < 0 ? '#F43F5E' : CLUSTER_COLORS[c.cluster % CLUSTER_COLORS.length],
                      }}
                    >
                      {c.count}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </article>
        </div>
      </section>

      {/* SECTION B: SUPERVISED LEARNING OVERVIEW (INDEPENDENT) */}
      <section className="flex flex-col gap-4">
        <div className="flex items-center justify-between">
          <div>
            <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-success">
              Category 2 · Supervised Learning
            </span>
            <h2 className="font-headline text-[18px] font-bold text-on-surface">
              Predictive Modeling (KNN · C4.5 Gain Ratio · CART) — Target: {supervisedSplit.targetColumn}
            </h2>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('supervised-comparison')}
            className="font-label text-[12px] font-semibold text-secondary hover:underline whitespace-nowrap"
          >
            Open Supervised Comparison →
          </button>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
          <article className="lg:col-span-5 bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col justify-between gap-4">
            <header className="flex items-center justify-between">
              <div>
                <h3 className="font-headline text-[16px] font-semibold text-on-surface">
                  Supervised Model Performance
                </h3>
                <p className="text-[13px] text-on-surface-variant">
                  Shared {supervisedSplit.trainSize}/{supervisedSplit.testSize} split · {supervisedSplit.cvFolds}-Fold CV
                </p>
              </div>
              <BarChart3 className="w-4 h-4 text-success" />
            </header>

            <div className="flex flex-col gap-3">
              {supList.map((r) => {
                const isCls = supervisedSplit.taskType === 'classification';
                const val = isCls ? r.f1Score : r.r2Score;
                const widthPct = val !== null ? Math.max(4, Math.min(100, val * 100)) : 0;
                return (
                  <div key={r.id} className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-[13px]">
                      <span className="text-on-surface font-medium">{r.name}</span>
                      <span className="font-mono text-[12px] text-secondary tabular-nums">
                        {isCls
                          ? r.f1Score !== null
                            ? `F1 ${(r.f1Score * 100).toFixed(1)}% · Acc ${((r.accuracy ?? 0) * 100).toFixed(1)}%`
                            : 'N/A'
                          : r.r2Score !== null
                            ? `R² ${r.r2Score.toFixed(settings.precision)} · RMSE ${r.rmse?.toFixed(settings.precision)}`
                            : 'Cls only'}
                      </span>
                    </div>
                    <div className="w-full h-2.5 rounded-full bg-surface-canvas overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{ width: `${widthPct}%`, backgroundColor: SUP_COLORS[r.id] }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </article>

          <article className="lg:col-span-7 bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col gap-3">
            <div className="flex items-center justify-between">
              <h3 className="font-headline text-[16px] font-semibold text-on-surface">
                Recent Supervised Experiments
              </h3>
              <button
                type="button"
                onClick={() => onNavigate('supervised')}
                className="font-label text-[12px] font-semibold text-secondary hover:underline"
              >
                Configure KNN / C4.5 / CART
              </button>
            </div>
            <div className="border border-border-subtle rounded-md overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead className="bg-surface-elevated border-b border-border-subtle">
                  <tr>
                    <th className="px-4 py-2.5 font-label text-[12px] font-medium text-on-surface-variant">Run</th>
                    <th className="px-4 py-2.5 font-label text-[12px] font-medium text-on-surface-variant">Model</th>
                    <th className="px-4 py-2.5 font-label text-[12px] font-medium text-on-surface-variant">Target</th>
                    <th className="px-4 py-2.5 font-label text-[12px] font-medium text-on-surface-variant">Metric</th>
                    <th className="px-4 py-2.5 font-label text-[12px] font-medium text-on-surface-variant">Runtime</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-subtle text-[12px]">
                  {supervisedExperiments.slice(0, 4).map((se) => (
                    <tr key={se.id} className="hover:bg-surface-elevated/60">
                      <td className="px-4 py-2.5 font-mono text-on-surface-variant">{se.id}</td>
                      <td className="px-4 py-2.5 font-semibold text-on-surface">{se.algorithmLabel}</td>
                      <td className="px-4 py-2.5 font-mono text-on-surface-variant">{se.targetColumn}</td>
                      <td className="px-4 py-2.5 font-mono text-secondary font-semibold">
                        {se.primaryMetricLabel}: {se.primaryMetricValue}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-on-surface-variant">{se.runtimeMs} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </article>
        </div>
      </section>

      {/* Quick Actions + Recent Unsupervised Experiments */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-4 flex flex-col gap-3">
          <h2 className="font-headline text-[16px] font-semibold text-on-surface">Quick Actions</h2>

          <button
            type="button"
            onClick={() => onNavigate('algorithms')}
            className="bg-surface-card border border-border-subtle hover:border-primary/60 hover:bg-surface-elevated rounded-lg p-4 flex items-center gap-3.5 text-left transition-colors duration-150"
          >
            <div className="w-10 h-10 rounded-md bg-secondary/15 text-secondary flex items-center justify-center shrink-0">
              <PlayCircle className="w-5 h-5" />
            </div>
            <div>
              <h3 className="font-headline text-[14px] font-semibold text-on-surface">Unsupervised Clustering</h3>
              <p className="text-[13px] text-on-surface-variant">K-Means, K-Medoids, DBSCAN, AGNES, DIANA</p>
            </div>
          </button>

          <button
            type="button"
            onClick={() => onNavigate('supervised')}
            className="bg-surface-card border border-border-subtle hover:border-primary/60 hover:bg-surface-elevated rounded-lg p-4 flex items-center gap-3.5 text-left transition-colors duration-150"
          >
            <div className="w-10 h-10 rounded-md bg-primary/15 text-secondary flex items-center justify-center shrink-0">
              <GitBranch className="w-5 h-5" />
            </div>
            <div>
              <h3 className="font-headline text-[14px] font-semibold text-on-surface">Supervised Modeling</h3>
              <p className="text-[13px] text-on-surface-variant">KNN, C4.5 Gain Ratio &amp; CART</p>
            </div>
          </button>

          <button
            type="button"
            onClick={() => onNavigate('comparison')}
            className="bg-surface-card border border-border-subtle hover:border-primary/60 hover:bg-surface-elevated rounded-lg p-4 flex items-center gap-3.5 text-left transition-colors duration-150"
          >
            <div className="w-10 h-10 rounded-md bg-success/15 text-success flex items-center justify-center shrink-0">
              <GitCompare className="w-5 h-5" />
            </div>
            <div>
              <h3 className="font-headline text-[14px] font-semibold text-on-surface">Unsupervised vs Supervised Benchmarks</h3>
              <p className="text-[13px] text-on-surface-variant">Two separate comparison workspaces</p>
            </div>
          </button>

          <button
            type="button"
            onClick={() => onNavigate('final-report')}
            className="bg-surface-card border border-border-subtle hover:border-primary/60 hover:bg-surface-elevated rounded-lg p-4 flex items-center gap-3.5 text-left transition-colors duration-150"
          >
            <div className="w-10 h-10 rounded-md bg-warning/15 text-warning flex items-center justify-center shrink-0">
              <FileText className="w-5 h-5" />
            </div>
            <div>
              <h3 className="font-headline text-[14px] font-semibold text-on-surface">Reports &amp; Export</h3>
              <p className="text-[13px] text-on-surface-variant">Export TP N°4 PDF, CSV &amp; JSON</p>
            </div>
          </button>
        </div>

        {/* Recent Unsupervised Experiments Table */}
        <div className="lg:col-span-8 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">Recent Unsupervised Experiments</h2>
            <button
              type="button"
              onClick={() => onNavigate('visualizations')}
              className="font-label text-[12px] font-semibold text-secondary hover:underline"
            >
              Inspect Plots
            </button>
          </div>
          <div className="bg-surface-card border border-border-subtle rounded-lg overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead className="bg-surface-elevated border-b border-border-subtle">
                <tr>
                  <th scope="col" className="px-5 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">
                    Experiment
                  </th>
                  <th scope="col" className="px-5 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">
                    Algorithm
                  </th>
                  <th scope="col" className="px-5 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">
                    Clusters
                  </th>
                  <th scope="col" className="px-5 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">
                    Silhouette
                  </th>
                  <th scope="col" className="px-5 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">
                    Runtime
                  </th>
                  <th scope="col" className="px-5 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">
                    Status
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-subtle">
                {experiments.slice(0, 6).map((exp, idx) => (
                  <tr
                    key={exp.id}
                    className="hover:bg-surface-elevated/60 transition-colors duration-150"
                  >
                    <td className="px-5 py-3.5 font-mono text-[12px] text-on-surface tabular-nums">
                      {exp.id}
                    </td>
                    <td className="px-5 py-3.5 text-[14px] text-on-surface font-medium">
                      {exp.algorithmLabel}
                    </td>
                    <td className="px-5 py-3.5 font-mono text-[12px] text-on-surface-variant tabular-nums">
                      {exp.clusterCount}
                    </td>
                    <td
                      className={`px-5 py-3.5 font-mono text-[13px] tabular-nums ${
                        idx === 0 ? 'text-secondary font-semibold' : 'text-on-surface'
                      }`}
                    >
                      {exp.silhouette !== null ? exp.silhouette.toFixed(settings.precision) : 'N/A'}
                    </td>
                    <td className="px-5 py-3.5 font-mono text-[12px] text-on-surface-variant tabular-nums">
                      {exp.runtimeMs} ms
                    </td>
                    <td className="px-5 py-3.5 font-label text-[12px] font-semibold text-success">
                      {exp.status}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
};
