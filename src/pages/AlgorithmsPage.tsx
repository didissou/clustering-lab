import React, { useState } from 'react';
import {
  Crosshair,
  GitBranchPlus,
  GitFork,
  Orbit,
  Play,
  Radar,
  Scissors,
  Sigma,
  Sparkles,
  Target,
  Zap,
} from 'lucide-react';
import {
  AlgorithmId,
  AlgorithmParams,
  AlgorithmRunResult,
  AutoKBenchmarkResult,
  DbscanOptimizationResult,
  DistanceMetric,
  WorkspaceSettings,
} from '../types/clustering';

interface AlgorithmsPageProps {
  params: AlgorithmParams;
  results: Record<AlgorithmId, AlgorithmRunResult>;
  autoKResult: AutoKBenchmarkResult;
  dbscanOpt: DbscanOptimizationResult | null;
  settings: WorkspaceSettings;
  onChangeParams: (next: AlgorithmParams) => void;
  onRunAlgorithm: (id: AlgorithmId) => void;
  onRunAll: () => void;
  onRunAutoK: () => void;
  onApplyOptimalKForAll: () => void;
  onApplyManualModel: (algoId: AlgorithmId, k: number | null) => void;
  onOptimizeDBSCAN: () => void;
}

export const AlgorithmsPage: React.FC<AlgorithmsPageProps> = ({
  params,
  results,
  autoKResult,
  dbscanOpt,
  settings,
  onChangeParams,
  onRunAlgorithm,
  onRunAll,
  onRunAutoK,
  onApplyOptimalKForAll,
  onApplyManualModel,
  onOptimizeDBSCAN,
}) => {
  const [runningMap, setRunningMap] = useState<Partial<Record<AlgorithmId, boolean>>>({});

  const triggerRun = (id: AlgorithmId) => {
    setRunningMap((prev) => ({ ...prev, [id]: true }));
    setTimeout(() => {
      onRunAlgorithm(id);
      setRunningMap((prev) => ({ ...prev, [id]: false }));
    }, 220);
  };

  const triggerRunAll = () => {
    const ids: AlgorithmId[] = [
      'kmeans',
      'kmedoids',
      'hierarchical',
      'agnes',
      'diana',
      'dbscan',
      'meanshift',
      'gmm',
    ];
    setRunningMap({
      kmeans: true,
      kmedoids: true,
      hierarchical: true,
      agnes: true,
      diana: true,
      dbscan: true,
      meanshift: true,
      gmm: true,
    });
    setTimeout(() => {
      onRunAll();
      const cleared: Partial<Record<AlgorithmId, boolean>> = {};
      ids.forEach((id) => {
        cleared[id] = false;
      });
      setRunningMap(cleared);
    }, 300);
  };

  const renderStatus = (id: AlgorithmId) => {
    const isRunning = runningMap[id];
    if (isRunning) {
      return (
        <span className="font-label text-[12px] font-semibold text-warning shrink-0">
          Running...
        </span>
      );
    }
    return (
      <span className="font-label text-[12px] font-semibold text-success shrink-0">
        Completed
      </span>
    );
  };

  const fmt = (val: number | null) =>
    val === null ? 'N/A' : val.toFixed(settings.precision);

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-headline text-[24px] font-bold text-on-surface">
            Unsupervised Learning (Clustering Algorithms)
          </h1>
          <p className="text-[14px] text-on-surface-variant">
            Configure K-Means, K-Medoids, DBSCAN, AGNES, DIANA (plus Hierarchical, Mean Shift &amp; GMM), auto-detect Best K (2..10), and optimize DBSCAN density parameters.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={onRunAutoK}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded bg-surface-elevated border border-primary/50 text-on-surface font-label text-[14px] font-semibold hover:bg-surface-hover transition-colors duration-150 whitespace-nowrap"
          >
            <Sparkles className="w-4 h-4 text-secondary" />
            <span>Auto-K Search (2..10)</span>
          </button>
          <button
            type="button"
            onClick={onOptimizeDBSCAN}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded bg-surface-elevated border border-secondary/50 text-on-surface font-label text-[14px] font-semibold hover:bg-surface-hover transition-colors duration-150 whitespace-nowrap"
          >
            <Orbit className="w-4 h-4 text-secondary" />
            <span>Optimize DBSCAN</span>
          </button>
          <button
            type="button"
            onClick={triggerRunAll}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded bg-secondary text-on-secondary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
          >
            <Zap className="w-4 h-4" />
            <span>Run All 8 Algorithms</span>
          </button>
        </div>
      </div>

      {/* Auto-K Detection Summary Strip */}
      <section className="bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col gap-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div>
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">
              Auto-K Detection Results (K = 2..10)
            </h2>
            <p className="text-[13px] text-on-surface-variant">
              Best Recommended Combination:{' '}
              <strong className="text-secondary">
                {autoKResult.recommendation.algorithmName}
                {autoKResult.recommendation.bestK !== null
                  ? ` (K = ${autoKResult.recommendation.bestK})`
                  : ''}
              </strong>{' '}
              · Composite Score {autoKResult.recommendation.compositeScore}/100
            </p>
          </div>
          <button
            type="button"
            onClick={onApplyOptimalKForAll}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded bg-primary text-on-primary font-label text-[13px] font-semibold hover:opacity-90 transition-opacity whitespace-nowrap shrink-0"
          >
            <Sparkles className="w-4 h-4" />
            <span>Apply Best K to All Models</span>
          </button>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-7 gap-3">
          {autoKResult.byAlgorithm.map((item) => {
            const isGlobalBest =
              item.algorithmId === autoKResult.recommendation.algorithmId;
            return (
              <div
                key={item.algorithmId}
                className={`rounded-md border p-3 flex flex-col justify-between gap-2 ${
                  isGlobalBest
                    ? 'bg-primary/10 border-secondary/50'
                    : 'bg-surface-canvas border-border-subtle'
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="font-label text-[12px] font-semibold text-on-surface truncate">
                    {item.shortLabel}
                  </span>
                  <span className="font-mono text-[12px] font-bold text-secondary tabular-nums">
                    Best K={item.bestK}
                  </span>
                </div>
                <div className="font-mono text-[11px] text-on-surface-variant tabular-nums">
                  Sil: {fmt(item.bestEntry.silhouette)} · DB: {fmt(item.bestEntry.daviesBouldin)}
                </div>
                <button
                  type="button"
                  onClick={() => onApplyManualModel(item.algorithmId, item.bestK)}
                  className="text-left font-label text-[11px] font-semibold text-secondary hover:underline"
                >
                  Apply K={item.bestK}
                </button>
              </div>
            );
          })}
          {dbscanOpt && (
            <div className="rounded-md border border-secondary/40 bg-surface-canvas p-3 flex flex-col justify-between gap-2">
              <div className="flex items-center justify-between gap-1">
                <span className="font-label text-[12px] font-semibold text-on-surface truncate">
                  DBSCAN
                </span>
                <span className="font-mono text-[11px] font-bold text-success tabular-nums">
                  ε={dbscanOpt.bestEps.toFixed(2)}
                </span>
              </div>
              <div className="font-mono text-[11px] text-on-surface-variant tabular-nums">
                min={dbscanOpt.bestMinSamples} · {dbscanOpt.bestEntry.clusterCount}C · {dbscanOpt.bestEntry.noiseCount} noise
              </div>
              <button
                type="button"
                onClick={onOptimizeDBSCAN}
                className="text-left font-label text-[11px] font-semibold text-secondary hover:underline"
              >
                Re-optimize ε/min
              </button>
            </div>
          )}
        </div>
      </section>

      {/* 8 Algorithm Cards */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
        {/* 1. K-Means */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col justify-between gap-5 h-full">
          <header className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-md bg-primary/15 text-secondary flex items-center justify-center shrink-0">
                <Target className="w-5 h-5" />
              </div>
              <div>
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">K-Means</h2>
                <p className="text-[13px] text-on-surface-variant mt-0.5">
                  Centroid-based partitioning minimizing within-cluster sum of squares.
                </p>
              </div>
            </div>
            {renderStatus('kmeans')}
          </header>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-border-subtle pt-4">
            <label className="flex flex-col gap-1.5">
              <div className="flex justify-between">
                <span className="font-label text-[12px] font-medium text-on-surface">Clusters (K)</span>
                <span className="font-mono text-[13px] text-secondary tabular-nums">
                  {params.kmeans.k}
                </span>
              </div>
              <input
                type="range"
                min={2}
                max={10}
                step={1}
                value={params.kmeans.k}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    kmeans: { ...params.kmeans, k: Number(e.target.value) },
                  })
                }
                className="w-full accent-primary cursor-pointer"
              />
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Init Method</span>
              <select
                value={params.kmeans.initMethod}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    kmeans: {
                      ...params.kmeans,
                      initMethod: e.target.value as 'k-means++' | 'random',
                    },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 text-[13px] text-on-surface focus:border-primary focus:outline-none"
              >
                <option value="k-means++">k-means++</option>
                <option value="random">random</option>
              </select>
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Max Iterations</span>
              <input
                type="number"
                min={50}
                max={1000}
                step={50}
                value={params.kmeans.maxIter}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    kmeans: { ...params.kmeans, maxIter: Math.max(10, Number(e.target.value) || 300) },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-3 py-1.5 font-mono text-[12px] text-on-surface focus:border-primary focus:outline-none"
              />
            </label>
          </div>

          <footer className="flex items-center justify-between gap-3 pt-2 border-t border-border-subtle">
            <span className="font-mono text-[12px] text-on-surface-variant tabular-nums">
              Clusters: {results.kmeans.clusterCount} · Silhouette: {fmt(results.kmeans.silhouette)} · {results.kmeans.runtimeMs} ms
            </span>
            <button
              type="button"
              onClick={() => triggerRun('kmeans')}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-primary text-on-primary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
            >
              <Play className="w-4 h-4" />
              <span>Run Algorithm</span>
            </button>
          </footer>
        </article>

        {/* 2. K-Medoids (PAM) */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col justify-between gap-5 h-full">
          <header className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-md bg-secondary/15 text-secondary flex items-center justify-center shrink-0">
                <Crosshair className="w-5 h-5" />
              </div>
              <div>
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                  K-Medoids (PAM)
                </h2>
                <p className="text-[13px] text-on-surface-variant mt-0.5">
                  Robust medoid-based partitioning around actual sample points, resistant to outliers.
                </p>
              </div>
            </div>
            {renderStatus('kmedoids')}
          </header>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-border-subtle pt-4">
            <label className="flex flex-col gap-1.5">
              <div className="flex justify-between">
                <span className="font-label text-[12px] font-medium text-on-surface">Clusters (K)</span>
                <span className="font-mono text-[13px] text-secondary tabular-nums">
                  {params.kmedoids.k}
                </span>
              </div>
              <input
                type="range"
                min={2}
                max={10}
                step={1}
                value={params.kmedoids.k}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    kmedoids: { ...params.kmedoids, k: Number(e.target.value) },
                  })
                }
                className="w-full accent-primary cursor-pointer"
              />
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Distance Metric</span>
              <select
                value={params.kmedoids.metric}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    kmedoids: {
                      ...params.kmedoids,
                      metric: e.target.value as DistanceMetric,
                    },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 text-[13px] text-on-surface focus:border-primary focus:outline-none"
              >
                <option value="euclidean">Euclidean</option>
                <option value="manhattan">Manhattan</option>
                <option value="cosine">Cosine</option>
              </select>
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Max Iterations</span>
              <input
                type="number"
                min={10}
                max={300}
                step={10}
                value={params.kmedoids.maxIter}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    kmedoids: { ...params.kmedoids, maxIter: Math.max(10, Number(e.target.value) || 100) },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-3 py-1.5 font-mono text-[12px] text-on-surface focus:border-primary focus:outline-none"
              />
            </label>
          </div>

          <footer className="flex items-center justify-between gap-3 pt-2 border-t border-border-subtle">
            <span className="font-mono text-[12px] text-on-surface-variant tabular-nums">
              Clusters: {results.kmedoids.clusterCount} · Silhouette: {fmt(results.kmedoids.silhouette)} · {results.kmedoids.runtimeMs} ms
            </span>
            <button
              type="button"
              onClick={() => triggerRun('kmedoids')}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-primary text-on-primary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
            >
              <Play className="w-4 h-4" />
              <span>Run Algorithm</span>
            </button>
          </footer>
        </article>

        {/* 3. Hierarchical Clustering */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col justify-between gap-5 h-full">
          <header className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-md bg-secondary/15 text-secondary flex items-center justify-center shrink-0">
                <GitFork className="w-5 h-5" />
              </div>
              <div>
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                  Hierarchical Clustering
                </h2>
                <p className="text-[13px] text-on-surface-variant mt-0.5">
                  Agglomerative bottom-up merging with linkage tree construction.
                </p>
              </div>
            </div>
            {renderStatus('hierarchical')}
          </header>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-border-subtle pt-4">
            <label className="flex flex-col gap-1.5">
              <div className="flex justify-between">
                <span className="font-label text-[12px] font-medium text-on-surface">Clusters (n)</span>
                <span className="font-mono text-[13px] text-secondary tabular-nums">
                  {params.hierarchical.nClusters}
                </span>
              </div>
              <input
                type="range"
                min={2}
                max={10}
                step={1}
                value={params.hierarchical.nClusters}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    hierarchical: { ...params.hierarchical, nClusters: Number(e.target.value) },
                  })
                }
                className="w-full accent-primary cursor-pointer"
              />
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Linkage</span>
              <select
                value={params.hierarchical.linkage}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    hierarchical: {
                      ...params.hierarchical,
                      linkage: e.target.value as 'Ward' | 'Complete' | 'Average' | 'Single',
                    },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 text-[13px] text-on-surface focus:border-primary focus:outline-none"
              >
                <option value="Ward">Ward</option>
                <option value="Complete">Complete</option>
                <option value="Average">Average</option>
                <option value="Single">Single</option>
              </select>
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Distance Metric</span>
              <select
                value={params.hierarchical.linkage === 'Ward' ? 'euclidean' : params.hierarchical.metric}
                disabled={params.hierarchical.linkage === 'Ward'}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    hierarchical: {
                      ...params.hierarchical,
                      metric: e.target.value as DistanceMetric,
                    },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 text-[13px] text-on-surface disabled:opacity-60 focus:border-primary focus:outline-none"
              >
                <option value="euclidean">Euclidean</option>
                <option value="manhattan">Manhattan</option>
                <option value="cosine">Cosine</option>
              </select>
            </label>
          </div>

          <footer className="flex items-center justify-between gap-3 pt-2 border-t border-border-subtle">
            <span className="font-mono text-[12px] text-on-surface-variant tabular-nums">
              Clusters: {results.hierarchical.clusterCount} · Silhouette: {fmt(results.hierarchical.silhouette)} · {results.hierarchical.runtimeMs} ms
            </span>
            <button
              type="button"
              onClick={() => triggerRun('hierarchical')}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-primary text-on-primary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
            >
              <Play className="w-4 h-4" />
              <span>Run Algorithm</span>
            </button>
          </footer>
        </article>

        {/* 3. DBSCAN */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col justify-between gap-5 h-full">
          <header className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-md bg-success/15 text-success flex items-center justify-center shrink-0">
                <Orbit className="w-5 h-5" />
              </div>
              <div>
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">DBSCAN</h2>
                <p className="text-[13px] text-on-surface-variant mt-0.5">
                  Density-based spatial clustering that detects arbitrary shapes and outliers.
                </p>
              </div>
            </div>
            {renderStatus('dbscan')}
          </header>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-border-subtle pt-4">
            <label className="flex flex-col gap-1.5">
              <div className="flex justify-between">
                <span className="font-label text-[12px] font-medium text-on-surface">Epsilon (eps)</span>
                <span className="font-mono text-[13px] text-secondary tabular-nums">
                  {params.dbscan.eps.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.15}
                max={2.5}
                step={0.05}
                value={params.dbscan.eps}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    dbscan: { ...params.dbscan, eps: Number(e.target.value) },
                  })
                }
                className="w-full accent-primary cursor-pointer"
              />
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Min Samples</span>
              <input
                type="number"
                min={2}
                max={50}
                value={params.dbscan.minSamples}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    dbscan: { ...params.dbscan, minSamples: Math.max(2, Number(e.target.value) || 5) },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-3 py-1.5 font-mono text-[12px] text-on-surface focus:border-primary focus:outline-none"
              />
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Distance Metric</span>
              <select
                value={params.dbscan.metric}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    dbscan: { ...params.dbscan, metric: e.target.value as DistanceMetric },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 text-[13px] text-on-surface focus:border-primary focus:outline-none"
              >
                <option value="euclidean">Euclidean</option>
                <option value="manhattan">Manhattan</option>
                <option value="cosine">Cosine</option>
              </select>
            </label>
          </div>

          <footer className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-border-subtle">
            <span className="font-mono text-[12px] text-on-surface-variant tabular-nums">
              Clusters: {results.dbscan.clusterCount} ({results.dbscan.noiseCount} noise) · Silhouette: {fmt(results.dbscan.silhouette)} · {results.dbscan.runtimeMs} ms
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onOptimizeDBSCAN}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded bg-surface-elevated border border-secondary/50 text-secondary font-label text-[12px] font-semibold hover:bg-surface-hover transition-colors whitespace-nowrap"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>Auto eps/min</span>
              </button>
              <button
                type="button"
                onClick={() => triggerRun('dbscan')}
                className="inline-flex items-center gap-2 px-4 py-2 rounded bg-primary text-on-primary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
              >
                <Play className="w-4 h-4" />
                <span>Run Algorithm</span>
              </button>
            </div>
          </footer>
        </article>

        {/* 4. Mean Shift */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col justify-between gap-5 h-full">
          <header className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-md bg-warning/15 text-warning flex items-center justify-center shrink-0">
                <Radar className="w-5 h-5" />
              </div>
              <div>
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">Mean Shift</h2>
                <p className="text-[13px] text-on-surface-variant mt-0.5">
                  Non-parametric mode-seeking algorithm using kernel density estimation.
                </p>
              </div>
            </div>
            {renderStatus('meanshift')}
          </header>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 border-t border-border-subtle pt-4">
            <label className="flex flex-col gap-1.5">
              <div className="flex justify-between">
                <span className="font-label text-[12px] font-medium text-on-surface">Bandwidth</span>
                <span className="font-mono text-[13px] text-secondary tabular-nums">
                  {params.meanshift.bandwidth.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.5}
                max={3.5}
                step={0.1}
                value={params.meanshift.bandwidth}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    meanshift: { ...params.meanshift, bandwidth: Number(e.target.value) },
                  })
                }
                className="w-full accent-primary cursor-pointer"
              />
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Bin Seeding</span>
              <select
                value={params.meanshift.binSeeding ? 'true' : 'false'}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    meanshift: { ...params.meanshift, binSeeding: e.target.value === 'true' },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-3 py-1.5 text-[13px] text-on-surface focus:border-primary focus:outline-none"
              >
                <option value="true">Enabled (True)</option>
                <option value="false">Disabled (False)</option>
              </select>
            </label>
          </div>

          <footer className="flex items-center justify-between gap-3 pt-2 border-t border-border-subtle">
            <span className="font-mono text-[12px] text-on-surface-variant tabular-nums">
              Clusters: {results.meanshift.clusterCount} · Silhouette: {fmt(results.meanshift.silhouette)} · {results.meanshift.runtimeMs} ms
            </span>
            <button
              type="button"
              onClick={() => triggerRun('meanshift')}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-primary text-on-primary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
            >
              <Play className="w-4 h-4" />
              <span>Run Algorithm</span>
            </button>
          </footer>
        </article>

        {/* 5. AGNES (Agglomerative Nesting) */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col justify-between gap-5 h-full">
          <header className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-md bg-secondary/15 text-secondary flex items-center justify-center shrink-0">
                <GitBranchPlus className="w-5 h-5" />
              </div>
              <div>
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                  AGNES (Agglomerative Nesting)
                </h2>
                <p className="text-[13px] text-on-surface-variant mt-0.5">
                  Bottom-up hierarchical clustering (Kaufman &amp; Rousseeuw) via Lance-Williams linkage updates.
                </p>
              </div>
            </div>
            {renderStatus('agnes')}
          </header>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-border-subtle pt-4">
            <label className="flex flex-col gap-1.5">
              <div className="flex justify-between">
                <span className="font-label text-[12px] font-medium text-on-surface">Clusters (k)</span>
                <span className="font-mono text-[13px] text-secondary tabular-nums">
                  {params.agnes.nClusters}
                </span>
              </div>
              <input
                type="range"
                min={2}
                max={10}
                step={1}
                value={params.agnes.nClusters}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    agnes: { ...params.agnes, nClusters: Number(e.target.value) },
                  })
                }
                className="w-full accent-primary cursor-pointer"
              />
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Linkage</span>
              <select
                value={params.agnes.linkage}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    agnes: {
                      ...params.agnes,
                      linkage: e.target.value as 'Average' | 'Single' | 'Complete' | 'Ward',
                    },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 text-[13px] text-on-surface focus:border-primary focus:outline-none"
              >
                <option value="Average">Average (UPGMA)</option>
                <option value="Complete">Complete</option>
                <option value="Single">Single</option>
                <option value="Ward">Ward</option>
              </select>
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Distance Metric</span>
              <select
                value={params.agnes.linkage === 'Ward' ? 'euclidean' : params.agnes.metric}
                disabled={params.agnes.linkage === 'Ward'}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    agnes: {
                      ...params.agnes,
                      metric: e.target.value as DistanceMetric,
                    },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 text-[13px] text-on-surface disabled:opacity-60 focus:border-primary focus:outline-none"
              >
                <option value="euclidean">Euclidean</option>
                <option value="manhattan">Manhattan</option>
                <option value="cosine">Cosine</option>
              </select>
            </label>
          </div>

          <footer className="flex items-center justify-between gap-3 pt-2 border-t border-border-subtle">
            <span className="font-mono text-[12px] text-on-surface-variant tabular-nums">
              Clusters: {results.agnes.clusterCount} · AC: {results.agnes.hierarchicalCoeff?.toFixed(3) ?? 'N/A'} · Silhouette: {fmt(results.agnes.silhouette)} · {results.agnes.runtimeMs} ms
            </span>
            <button
              type="button"
              onClick={() => triggerRun('agnes')}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-primary text-on-primary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
            >
              <Play className="w-4 h-4" />
              <span>Run Algorithm</span>
            </button>
          </footer>
        </article>

        {/* 6. DIANA (Divisive Analysis) */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col justify-between gap-5 h-full">
          <header className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-md bg-warning/15 text-warning flex items-center justify-center shrink-0">
                <Scissors className="w-5 h-5" />
              </div>
              <div>
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                  DIANA (Divisive Analysis)
                </h2>
                <p className="text-[13px] text-on-surface-variant mt-0.5">
                  Top-down hierarchical splitting isolating high-dissimilarity splinter clusters iteratively.
                </p>
              </div>
            </div>
            {renderStatus('diana')}
          </header>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-border-subtle pt-4">
            <label className="flex flex-col gap-1.5">
              <div className="flex justify-between">
                <span className="font-label text-[12px] font-medium text-on-surface">Clusters (k)</span>
                <span className="font-mono text-[13px] text-secondary tabular-nums">
                  {params.diana.nClusters}
                </span>
              </div>
              <input
                type="range"
                min={2}
                max={10}
                step={1}
                value={params.diana.nClusters}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    diana: { ...params.diana, nClusters: Number(e.target.value) },
                  })
                }
                className="w-full accent-primary cursor-pointer"
              />
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Split Criterion</span>
              <select
                value={params.diana.splitCriterion}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    diana: {
                      ...params.diana,
                      splitCriterion: e.target.value as 'diameter' | 'dispersion',
                    },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 text-[13px] text-on-surface focus:border-primary focus:outline-none"
              >
                <option value="diameter">Max Diameter</option>
                <option value="dispersion">Max Dispersion</option>
              </select>
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Distance Metric</span>
              <select
                value={params.diana.metric}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    diana: {
                      ...params.diana,
                      metric: e.target.value as DistanceMetric,
                    },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 text-[13px] text-on-surface focus:border-primary focus:outline-none"
              >
                <option value="euclidean">Euclidean</option>
                <option value="manhattan">Manhattan</option>
                <option value="cosine">Cosine</option>
              </select>
            </label>
          </div>

          <footer className="flex items-center justify-between gap-3 pt-2 border-t border-border-subtle">
            <span className="font-mono text-[12px] text-on-surface-variant tabular-nums">
              Clusters: {results.diana.clusterCount} · DC: {results.diana.hierarchicalCoeff?.toFixed(3) ?? 'N/A'} · Silhouette: {fmt(results.diana.silhouette)} · {results.diana.runtimeMs} ms
            </span>
            <button
              type="button"
              onClick={() => triggerRun('diana')}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-primary text-on-primary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
            >
              <Play className="w-4 h-4" />
              <span>Run Algorithm</span>
            </button>
          </footer>
        </article>

        {/* 8. Gaussian Mixture Model (GMM) */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col justify-between gap-5 h-full">
          <header className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-md bg-primary/15 text-secondary flex items-center justify-center shrink-0">
                <Sigma className="w-5 h-5" />
              </div>
              <div>
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                  Gaussian Mixture Model (GMM)
                </h2>
                <p className="text-[13px] text-on-surface-variant mt-0.5">
                  Probabilistic soft-clustering via Expectation-Maximization with elliptical covariance.
                </p>
              </div>
            </div>
            {renderStatus('gmm')}
          </header>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-border-subtle pt-4">
            <label className="flex flex-col gap-1.5">
              <div className="flex justify-between">
                <span className="font-label text-[12px] font-medium text-on-surface">Components</span>
                <span className="font-mono text-[13px] text-secondary tabular-nums">
                  {params.gmm.nComponents}
                </span>
              </div>
              <input
                type="range"
                min={2}
                max={10}
                step={1}
                value={params.gmm.nComponents}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    gmm: { ...params.gmm, nComponents: Number(e.target.value) },
                  })
                }
                className="w-full accent-primary cursor-pointer"
              />
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Covariance Type</span>
              <select
                value={params.gmm.covarianceType}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    gmm: {
                      ...params.gmm,
                      covarianceType: e.target.value as 'Full' | 'Tied' | 'Diag' | 'Spherical',
                    },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-3 py-1.5 text-[13px] text-on-surface focus:border-primary focus:outline-none"
              >
                <option value="Full">Full</option>
                <option value="Tied">Tied</option>
                <option value="Diag">Diag</option>
                <option value="Spherical">Spherical</option>
              </select>
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Max Iterations</span>
              <input
                type="number"
                min={20}
                max={500}
                step={20}
                value={params.gmm.maxIter}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    gmm: { ...params.gmm, maxIter: Math.max(20, Number(e.target.value) || 100) },
                  })
                }
                className="rounded bg-surface-canvas border border-border-strong px-3 py-1.5 font-mono text-[12px] text-on-surface focus:border-primary focus:outline-none"
              />
            </label>
          </div>

          <footer className="flex items-center justify-between gap-3 pt-2 border-t border-border-subtle">
            <span className="font-mono text-[12px] text-on-surface-variant tabular-nums">
              Clusters: {results.gmm.clusterCount} · Silhouette: {fmt(results.gmm.silhouette)} · BIC:{' '}
              {results.gmm.bic?.toLocaleString() ?? 'N/A'} · {results.gmm.runtimeMs} ms
            </span>
            <button
              type="button"
              onClick={() => triggerRun('gmm')}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-primary text-on-primary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
            >
              <Play className="w-4 h-4" />
              <span>Run Algorithm</span>
            </button>
          </footer>
        </article>
      </section>
    </div>
  );
};
