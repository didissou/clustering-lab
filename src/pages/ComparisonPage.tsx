import React, { useMemo, useState } from 'react';
import { Check, FileText, Info, Orbit, SlidersHorizontal, Sparkles, Trophy } from 'lucide-react';
import {
  AlgorithmId,
  AlgorithmRunResult,
  AutoKBenchmarkResult,
  DbscanOptimizationResult,
  PageId,
  ProcessedDataset,
  WorkspaceSettings,
} from '../types/clustering';
import { K_COMPATIBLE_ALGORITHMS } from '../utils/clusteringEngine';

interface ComparisonPageProps {
  results: Record<AlgorithmId, AlgorithmRunResult>;
  autoKResult: AutoKBenchmarkResult;
  dbscanOpt: DbscanOptimizationResult | null;
  processed: ProcessedDataset;
  settings: WorkspaceSettings;
  onNavigate: (page: PageId) => void;
  onRunAutoK: () => void;
  onOptimizeDBSCAN: () => void;
  onApplyOptimalKForAll: () => void;
  onApplyManualModel: (algoId: AlgorithmId, k: number | null) => void;
}

const CORE_UNSUPERVISED_IDS: AlgorithmId[] = ['kmeans', 'kmedoids', 'dbscan', 'agnes', 'diana'];

export const ComparisonPage: React.FC<ComparisonPageProps> = ({
  results,
  autoKResult,
  dbscanOpt,
  processed,
  settings,
  onNavigate,
  onRunAutoK,
  onOptimizeDBSCAN,
  onApplyOptimalKForAll,
  onApplyManualModel,
}) => {
  const [includeExtraModels, setIncludeExtraModels] = useState(false);

  const rows = useMemo(() => {
    const all = Object.values(results);
    return includeExtraModels ? all : all.filter((r) => CORE_UNSUPERVISED_IDS.includes(r.id));
  }, [results, includeExtraModels]);

  const filteredAutoK = useMemo(() => {
    return includeExtraModels
      ? autoKResult.byAlgorithm
      : autoKResult.byAlgorithm.filter((a) => CORE_UNSUPERVISED_IDS.includes(a.algorithmId));
  }, [autoKResult.byAlgorithm, includeExtraModels]);

  const prec = settings.precision;
  const rec = autoKResult.recommendation;

  const [inspectedAlgo, setInspectedAlgo] = useState<AlgorithmId>(
    CORE_UNSUPERVISED_IDS.includes(rec.algorithmId) ? rec.algorithmId : 'kmeans'
  );
  const [manualAlgo, setManualAlgo] = useState<AlgorithmId>(rec.algorithmId);
  const [manualK, setManualK] = useState<number>(rec.bestK ?? 4);

  const isManualKCompatible = K_COMPATIBLE_ALGORITHMS.some((a) => a.id === manualAlgo);

  const inspectedSummary = useMemo(
    () =>
      filteredAutoK.find((a) => a.algorithmId === inspectedAlgo) ??
      filteredAutoK[0] ??
      autoKResult.byAlgorithm[0],
    [filteredAutoK, autoKResult.byAlgorithm, inspectedAlgo]
  );

  const manualPreviewEntry = useMemo(() => {
    if (!isManualKCompatible) return null;
    const found = autoKResult.byAlgorithm.find((a) => a.algorithmId === manualAlgo);
    return found?.entries.find((e) => e.k === manualK) ?? null;
  }, [autoKResult, isManualKCompatible, manualAlgo, manualK]);

  const bestSilhouette = useMemo(() => {
    const vals = rows.map((r) => r.silhouette).filter((v): v is number => v !== null);
    return vals.length > 0 ? Math.max(...vals) : null;
  }, [rows]);

  const bestDB = useMemo(() => {
    const vals = rows.map((r) => r.daviesBouldin).filter((v): v is number => v !== null);
    return vals.length > 0 ? Math.min(...vals) : null;
  }, [rows]);

  const bestCH = useMemo(() => {
    const vals = rows.map((r) => r.calinskiHarabasz).filter((v): v is number => v !== null);
    return vals.length > 0 ? Math.max(...vals) : null;
  }, [rows]);

  const bestTime = useMemo(
    () => (rows.length > 0 ? Math.min(...rows.map((r) => r.runtimeMs)) : 0),
    [rows]
  );

  const ranked = useMemo(() => {
    const valid = rows.filter(
      (r) => r.silhouette !== null && r.daviesBouldin !== null && r.calinskiHarabasz !== null
    );
    const maxSil = valid.length ? Math.max(...valid.map((r) => r.silhouette!)) : 1;
    const minSil = valid.length ? Math.min(...valid.map((r) => r.silhouette!)) : 0;
    const maxDB = valid.length ? Math.max(...valid.map((r) => r.daviesBouldin!)) : 1;
    const minDB = valid.length ? Math.min(...valid.map((r) => r.daviesBouldin!)) : 0;
    const maxCH = valid.length ? Math.max(...valid.map((r) => r.calinskiHarabasz!)) : 1;
    const minCH = valid.length ? Math.min(...valid.map((r) => r.calinskiHarabasz!)) : 0;

    return [...rows]
      .map((r) => {
        if (r.silhouette === null || r.daviesBouldin === null || r.calinskiHarabasz === null) {
          return { ...r, unsupRankScore: -1 };
        }
        const silN = maxSil - minSil > 1e-6 ? (r.silhouette - minSil) / (maxSil - minSil) : 1;
        const dbN = maxDB - minDB > 1e-6 ? (maxDB - r.daviesBouldin) / (maxDB - minDB) : 1;
        const chN = maxCH - minCH > 1e-6 ? (r.calinskiHarabasz - minCH) / (maxCH - minCH) : 1;
        return {
          ...r,
          unsupRankScore: Number(((silN * 0.45 + dbN * 0.30 + chN * 0.25) * 100).toFixed(1)),
        };
      })
      .sort((a, b) => b.unsupRankScore - a.unsupRankScore);
  }, [rows]);

  const winner = ranked[0];

  // Unsupervised-only 4-axis radar (Silhouette, Compactness 1/(1+DB), CH Index, Speed)
  const radarData = useMemo(() => {
    const cx = 140;
    const cy = 112;
    const radius = 78;
    const angles = [-90, 0, 90, 180].map((deg) => (deg * Math.PI) / 180);

    const maxCH = Math.max(...rows.map((r) => r.calinskiHarabasz ?? 0), 1);
    const maxTime = Math.max(...rows.map((r) => r.runtimeMs), 1);

    const toPoly = (r: AlgorithmRunResult) => {
      const silScore = r.silhouette !== null ? Math.max(0.1, (r.silhouette + 1) / 2) : 0.1;
      const dbScore = r.daviesBouldin !== null ? Math.max(0.1, 1 / (1 + r.daviesBouldin)) : 0.1;
      const chScore = r.calinskiHarabasz !== null ? Math.max(0.1, r.calinskiHarabasz / maxCH) : 0.1;
      const speedScore = Math.max(0.2, 1 - r.runtimeMs / (maxTime * 1.15));

      const vals = [silScore, dbScore, chScore, speedScore];
      return vals
        .map((v, idx) => {
          const x = cx + Math.cos(angles[idx]) * radius * v;
          const y = cy + Math.sin(angles[idx]) * radius * v;
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(' ');
    };

    const gridPoly = (scale: number) =>
      angles
        .map((a) => `${(cx + Math.cos(a) * radius * scale).toFixed(1)},${(cy + Math.sin(a) * radius * scale).toFixed(1)}`)
        .join(' ');

    return {
      outerGrid: gridPoly(1),
      innerGrid: gridPoly(0.6),
      top1: ranked[0] ? toPoly(ranked[0]) : '',
      top2: ranked[1] ? toPoly(ranked[1]) : '',
    };
  }, [rows, ranked]);

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-secondary">
            Category 1 · Unsupervised Learning Only
          </span>
          <h1 className="font-headline text-[24px] font-bold text-on-surface mt-0.5">
            Unsupervised Comparison &amp; Auto-K Selection
          </h1>
          <p className="text-[14px] text-on-surface-variant">
            Dedicated comparison for K-Means, K-Medoids, DBSCAN, AGNES &amp; DIANA using strictly internal clustering metrics on{' '}
            <span className="font-mono text-on-surface">{processed.rawName}</span>.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => setIncludeExtraModels((v) => !v)}
            className={`px-3.5 py-2.5 rounded border font-label text-[12px] font-semibold transition-colors whitespace-nowrap ${
              includeExtraModels
                ? 'bg-primary/15 border-primary/50 text-secondary'
                : 'bg-surface-elevated border-border-strong text-on-surface-variant hover:text-on-surface'
            }`}
          >
            {includeExtraModels ? 'Showing All 8 Clustering Models' : 'Core 5 Unsupervised (+ Show All 8)'}
          </button>
          <button
            type="button"
            onClick={onOptimizeDBSCAN}
            className="inline-flex items-center gap-2 px-3.5 py-2.5 rounded bg-surface-elevated border border-secondary/50 text-on-surface font-label text-[13px] font-semibold hover:bg-surface-hover transition-colors whitespace-nowrap"
          >
            <Orbit className="w-4 h-4 text-secondary" />
            <span>Optimize DBSCAN</span>
          </button>
          <button
            type="button"
            onClick={onRunAutoK}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded bg-surface-elevated border border-primary/50 text-on-surface font-label text-[13px] font-semibold hover:bg-surface-hover transition-colors duration-150 whitespace-nowrap"
          >
            <Sparkles className="w-4 h-4 text-secondary" />
            <span>Auto-K (2..10)</span>
          </button>
          <button
            type="button"
            onClick={() => onNavigate('final-report')}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded bg-primary text-on-primary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
          >
            <FileText className="w-4 h-4" />
            <span>Report</span>
          </button>
        </div>
      </div>

      {/* Automatic Best Unsupervised Algorithm + K Recommendation */}
      <section className="bg-surface-card border border-secondary/40 rounded-lg p-6 flex flex-col gap-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-start gap-4">
            <div className="w-12 h-12 rounded-lg bg-secondary/15 text-secondary flex items-center justify-center shrink-0">
              <Trophy className="w-6 h-6" />
            </div>
            <div>
              <div className="flex items-center gap-2.5 text-[12px] font-mono">
                <span className="text-secondary font-semibold">Best Unsupervised Algorithm + Optimal K</span>
                <span aria-hidden="true" className="text-on-surface-variant">·</span>
                <span className="text-on-surface-variant">Internal Validation Only (K = 2..10 &amp; DBSCAN)</span>
              </div>
              <h2 className="font-headline text-[20px] font-semibold text-on-surface mt-1">
                {rec.algorithmName}
                {rec.bestK !== null ? ` · Optimal K = ${rec.bestK}` : ` · ${rec.clusterCount} Clusters`}
              </h2>
              <p className="text-[13px] text-on-surface-variant mt-0.5 font-mono tabular-nums">
                Silhouette: {rec.silhouette !== null ? rec.silhouette.toFixed(prec) : 'N/A'} · Davies-Bouldin:{' '}
                {rec.daviesBouldin !== null ? rec.daviesBouldin.toFixed(prec) : 'N/A'} · Calinski-Harabasz:{' '}
                {rec.calinskiHarabasz !== null ? rec.calinskiHarabasz.toLocaleString() : 'N/A'}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-4 shrink-0">
            <div className="text-left md:text-right">
              <span className="block font-label text-[11px] font-semibold text-on-surface-variant">
                Unsupervised Index
              </span>
              <span className="font-headline text-[24px] font-bold text-secondary tabular-nums">
                {rec.compositeScore} / 100
              </span>
            </div>
            <button
              type="button"
              onClick={() => onApplyManualModel(rec.algorithmId, rec.bestK)}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-secondary text-on-secondary font-label text-[13px] font-semibold hover:opacity-90 transition-opacity whitespace-nowrap"
            >
              <Check className="w-4 h-4" />
              <span>Apply Best Model</span>
            </button>
          </div>
        </div>

        <p className="text-[13px] text-on-surface-variant leading-relaxed border-t border-border-subtle pt-3">
          <strong className="text-on-surface">Why this unsupervised configuration wins:</strong>{' '}
          {rec.explanation}
        </p>
      </section>

      {/* Auto-K Table + DBSCAN Optimizer + Manual Selector */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <article className="xl:col-span-8 bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col gap-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                Optimal K per Unsupervised Model (Auto-Search K = 2..10) &amp; DBSCAN Tuning
              </h2>
              <p className="text-[13px] text-on-surface-variant">
                K-Means, K-Medoids, AGNES &amp; DIANA optimize K = 2..10; DBSCAN optimizes (eps, min_samples) directly
              </p>
            </div>
            <button
              type="button"
              onClick={onApplyOptimalKForAll}
              className="px-3 py-1.5 rounded bg-primary text-on-primary font-label text-[12px] font-semibold hover:opacity-90 transition-opacity whitespace-nowrap shrink-0"
            >
              Apply All Optimal K
            </button>
          </div>

          <div className="border border-border-subtle rounded-md overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead className="bg-surface-elevated border-b border-border-subtle">
                <tr>
                  <th className="px-3.5 py-3 font-label text-[12px] font-medium text-on-surface-variant">Algorithm</th>
                  <th className="px-3.5 py-3 font-label text-[12px] font-medium text-secondary">Optimal Config</th>
                  <th className="px-3.5 py-3 font-label text-[12px] font-medium text-on-surface-variant">Silhouette ↑</th>
                  <th className="px-3.5 py-3 font-label text-[12px] font-medium text-on-surface-variant">Davies-Bouldin ↓</th>
                  <th className="px-3.5 py-3 font-label text-[12px] font-medium text-on-surface-variant">Calinski-Harabasz ↑</th>
                  <th className="px-3.5 py-3 font-label text-[12px] font-medium text-on-surface-variant text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-subtle font-mono text-[12px] tabular-nums">
                {filteredAutoK.map((item) => {
                  const isRec = item.algorithmId === rec.algorithmId;
                  return (
                    <tr
                      key={item.algorithmId}
                      className={isRec ? 'bg-primary/10' : 'hover:bg-surface-elevated/50'}
                    >
                      <td className="px-3.5 py-3 font-body text-[13px] font-semibold text-on-surface">
                        {item.algorithmName} {isRec ? '★' : ''}
                      </td>
                      <td className="px-3.5 py-3 text-secondary font-bold">K = {item.bestK}</td>
                      <td className="px-3.5 py-3 text-on-surface">
                        {item.bestEntry.silhouette !== null ? item.bestEntry.silhouette.toFixed(prec) : 'N/A'}
                      </td>
                      <td className="px-3.5 py-3 text-on-surface">
                        {item.bestEntry.daviesBouldin !== null ? item.bestEntry.daviesBouldin.toFixed(prec) : 'N/A'}
                      </td>
                      <td className="px-3.5 py-3 text-on-surface">
                        {item.bestEntry.calinskiHarabasz !== null
                          ? item.bestEntry.calinskiHarabasz.toLocaleString()
                          : 'N/A'}
                      </td>
                      <td className="px-3.5 py-3 text-right">
                        <button
                          type="button"
                          onClick={() => onApplyManualModel(item.algorithmId, item.bestK)}
                          className="font-label text-[12px] font-semibold text-secondary hover:underline whitespace-nowrap"
                        >
                          Apply K={item.bestK}
                        </button>
                      </td>
                    </tr>
                  );
                })}
                {dbscanOpt && (
                  <tr className="bg-surface-canvas/70 hover:bg-surface-elevated/50">
                    <td className="px-3.5 py-3 font-body text-[13px] font-semibold text-on-surface">
                      DBSCAN (Optimized ε, min)
                    </td>
                    <td className="px-3.5 py-3 text-success font-bold">
                      ε={dbscanOpt.bestEps.toFixed(2)}, min={dbscanOpt.bestMinSamples} ({dbscanOpt.bestEntry.clusterCount}C · {dbscanOpt.bestEntry.noiseCount} noise)
                    </td>
                    <td className="px-3.5 py-3 text-on-surface">
                      {dbscanOpt.bestEntry.silhouette !== null ? dbscanOpt.bestEntry.silhouette.toFixed(prec) : 'N/A'}
                    </td>
                    <td className="px-3.5 py-3 text-on-surface">
                      {dbscanOpt.bestEntry.daviesBouldin !== null ? dbscanOpt.bestEntry.daviesBouldin.toFixed(prec) : 'N/A'}
                    </td>
                    <td className="px-3.5 py-3 text-on-surface">
                      {dbscanOpt.bestEntry.calinskiHarabasz !== null
                        ? dbscanOpt.bestEntry.calinskiHarabasz.toLocaleString()
                        : 'N/A'}
                    </td>
                    <td className="px-3.5 py-3 text-right">
                      <button
                        type="button"
                        onClick={onOptimizeDBSCAN}
                        className="font-label text-[12px] font-semibold text-secondary hover:underline whitespace-nowrap"
                      >
                        Re-tune
                      </button>
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </article>

        {/* Manual Unsupervised Algorithm & K Selector */}
        <article className="xl:col-span-4 bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col justify-between gap-4">
          <div className="flex flex-col gap-4">
            <header className="flex items-center gap-2.5">
              <div className="w-9 h-9 rounded-md bg-primary/15 text-secondary flex items-center justify-center shrink-0">
                <SlidersHorizontal className="w-4 h-4" />
              </div>
              <div>
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                  Manual Unsupervised Selection
                </h2>
                <p className="text-[12px] text-on-surface-variant">
                  Override automatic selection anytime
                </p>
              </div>
            </header>

            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] font-medium text-on-surface">Clustering Algorithm</span>
              <select
                value={manualAlgo}
                onChange={(e) => {
                  const nextId = e.target.value as AlgorithmId;
                  setManualAlgo(nextId);
                  const autoItem = autoKResult.byAlgorithm.find((a) => a.algorithmId === nextId);
                  if (autoItem) setManualK(autoItem.bestK);
                }}
                className="rounded bg-surface-canvas border border-border-strong px-3 py-2 text-[13px] text-on-surface focus:border-primary focus:outline-none"
              >
                <option value="kmeans">K-Means</option>
                <option value="kmedoids">K-Medoids (PAM)</option>
                <option value="dbscan">DBSCAN (Density-based)</option>
                <option value="agnes">AGNES</option>
                <option value="diana">DIANA</option>
                <option value="hierarchical">Hierarchical</option>
                <option value="meanshift">Mean Shift</option>
                <option value="gmm">Gaussian Mixture (GMM)</option>
              </select>
            </label>

            {isManualKCompatible && (
              <label className="flex flex-col gap-1.5">
                <div className="flex justify-between">
                  <span className="font-label text-[12px] font-medium text-on-surface">
                    Target K (2..10)
                  </span>
                  <span className="font-mono text-[13px] text-secondary font-semibold tabular-nums">
                    K = {manualK}
                  </span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={10}
                  step={1}
                  value={manualK}
                  onChange={(e) => setManualK(Number(e.target.value))}
                  className="w-full accent-primary cursor-pointer"
                />
              </label>
            )}

            {manualPreviewEntry && (
              <div className="rounded bg-surface-canvas border border-border-subtle p-3 grid grid-cols-3 gap-2 text-center font-mono text-[11px] tabular-nums">
                <div>
                  <span className="block text-on-surface-variant">Silhouette</span>
                  <span className="text-secondary font-semibold">
                    {manualPreviewEntry.silhouette !== null
                      ? manualPreviewEntry.silhouette.toFixed(prec)
                      : 'N/A'}
                  </span>
                </div>
                <div>
                  <span className="block text-on-surface-variant">Davies-B.</span>
                  <span className="text-on-surface font-semibold">
                    {manualPreviewEntry.daviesBouldin !== null
                      ? manualPreviewEntry.daviesBouldin.toFixed(prec)
                      : 'N/A'}
                  </span>
                </div>
                <div>
                  <span className="block text-on-surface-variant">CH Index</span>
                  <span className="text-on-surface font-semibold">
                    {manualPreviewEntry.calinskiHarabasz !== null
                      ? manualPreviewEntry.calinskiHarabasz.toLocaleString()
                      : 'N/A'}
                  </span>
                </div>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={() => onApplyManualModel(manualAlgo, isManualKCompatible ? manualK : null)}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded bg-primary text-on-primary font-label text-[13px] font-semibold hover:opacity-90 transition-opacity"
          >
            <Check className="w-4 h-4" />
            <span>
              Apply {isManualKCompatible ? `Model (K = ${manualK})` : 'Model'}
            </span>
          </button>
        </article>
      </section>

      {/* Detailed K = 2..10 Inspection Table */}
      {inspectedSummary && (
        <section className="bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col gap-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                Detailed Evaluation Across K = 2..10 ({inspectedSummary.algorithmName})
              </h2>
              <p className="text-[13px] text-on-surface-variant">
                Inspect all K values tested for any K-compatible unsupervised algorithm (Best K = {inspectedSummary.bestK} highlighted)
              </p>
            </div>
            <select
              value={inspectedSummary.algorithmId}
              onChange={(e) => setInspectedAlgo(e.target.value as AlgorithmId)}
              className="rounded bg-surface-canvas border border-border-strong px-3 py-1.5 text-[13px] text-on-surface focus:border-primary focus:outline-none"
            >
              {filteredAutoK.map((a) => (
                <option key={a.algorithmId} value={a.algorithmId}>
                  {a.algorithmName} (Best K = {a.bestK})
                </option>
              ))}
            </select>
          </div>

          <div className="border border-border-subtle rounded-md overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead className="bg-surface-elevated border-b border-border-subtle">
                <tr>
                  <th className="px-4 py-2.5 font-label text-[12px] font-medium text-on-surface-variant">K</th>
                  <th className="px-4 py-2.5 font-label text-[12px] font-medium text-on-surface-variant">Silhouette ↑</th>
                  <th className="px-4 py-2.5 font-label text-[12px] font-medium text-on-surface-variant">Davies-Bouldin ↓</th>
                  <th className="px-4 py-2.5 font-label text-[12px] font-medium text-on-surface-variant">Calinski-Harabasz ↑</th>
                  <th className="px-4 py-2.5 font-label text-[12px] font-medium text-on-surface-variant">Score / 100</th>
                  <th className="px-4 py-2.5 font-label text-[12px] font-medium text-on-surface-variant text-right">Select</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-subtle font-mono text-[12px] tabular-nums">
                {inspectedSummary.entries.map((entry) => {
                  const isBest = entry.k === inspectedSummary.bestK;
                  return (
                    <tr
                      key={entry.k}
                      className={isBest ? 'bg-primary/10' : 'hover:bg-surface-elevated/50'}
                    >
                      <td className={`px-4 py-2.5 ${isBest ? 'text-secondary font-bold' : 'text-on-surface'}`}>
                        K = {entry.k} {isBest ? '★ Optimal' : ''}
                      </td>
                      <td className="px-4 py-2.5">
                        {entry.silhouette !== null ? entry.silhouette.toFixed(prec) : 'N/A'}
                      </td>
                      <td className="px-4 py-2.5">
                        {entry.daviesBouldin !== null ? entry.daviesBouldin.toFixed(prec) : 'N/A'}
                      </td>
                      <td className="px-4 py-2.5">
                        {entry.calinskiHarabasz !== null ? entry.calinskiHarabasz.toLocaleString() : 'N/A'}
                      </td>
                      <td className={`px-4 py-2.5 ${isBest ? 'text-secondary font-semibold' : ''}`}>
                        {entry.score !== null ? entry.score.toFixed(1) : 'N/A'}
                      </td>
                      <td className="px-4 py-2.5 text-right">
                        <button
                          type="button"
                          onClick={() => onApplyManualModel(inspectedSummary.algorithmId, entry.k)}
                          className="font-label text-[12px] font-semibold text-secondary hover:underline"
                        >
                          Use K={entry.k}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Unsupervised Scale Interpretation Notice */}
      <section className="bg-surface-card border border-border-subtle rounded-lg px-5 py-3.5 flex items-start gap-3 text-[13px] text-on-surface-variant">
        <Info className="w-4 h-4 text-secondary shrink-0 mt-0.5" />
        <p>
          <strong className="text-on-surface">Unsupervised Metric Rules:</strong> Clustering algorithms are evaluated strictly using internal structural metrics — higher{' '}
          <span className="text-on-surface font-medium">Silhouette</span> ([-1, 1]) and{' '}
          <span className="text-on-surface font-medium">Calinski-Harabasz</span>, lower{' '}
          <span className="text-on-surface font-medium">Davies-Bouldin</span>, faster runtime, and DBSCAN noise isolation. Supervised classification/regression models are compared independently on the Supervised Comparison page.
        </p>
      </section>

      {/* Active Unsupervised Quantitative Matrix */}
      <section className="flex flex-col gap-3">
        <div className="flex items-center justify-between">
          <h2 className="font-headline text-[16px] font-semibold text-on-surface">
            Active Unsupervised Quantitative Benchmark ({rows.length} Algorithms)
          </h2>
          <span className="text-[12px] text-on-surface-variant">
            Highlighted values indicate best valid internal score
          </span>
        </div>

        <div className="bg-surface-card border border-border-subtle rounded-lg overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead className="bg-surface-elevated border-b border-border-subtle">
              <tr>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">Algorithm</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">Clusters</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">Noise Points</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-secondary">Silhouette ↑</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">Davies-Bouldin ↓</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">Calinski-Harabasz ↑</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">Execution Time ↓</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border-subtle font-mono text-[12px] tabular-nums">
              {ranked.map((r) => {
                const isBestSil = bestSilhouette !== null && r.silhouette === bestSilhouette;
                const isBestDB = bestDB !== null && r.daviesBouldin === bestDB;
                const isBestCH = bestCH !== null && r.calinskiHarabasz === bestCH;
                const isBestTime = r.runtimeMs === bestTime;
                return (
                  <tr
                    key={r.id}
                    className={
                      r.id === winner?.id
                        ? 'bg-primary/5 hover:bg-surface-elevated/60'
                        : 'hover:bg-surface-elevated/60'
                    }
                  >
                    <td className="px-4 py-3.5 font-body text-[14px] text-on-surface font-semibold">
                      {r.name}
                    </td>
                    <td className="px-4 py-3.5 text-on-surface">{r.clusterCount}</td>
                    <td className="px-4 py-3.5 text-on-surface-variant">{r.noiseCount}</td>
                    <td className={`px-4 py-3.5 ${isBestSil ? 'text-secondary font-semibold' : ''}`}>
                      {r.silhouette !== null ? `${r.silhouette.toFixed(prec)}${isBestSil ? ' ★' : ''}` : 'N/A'}
                    </td>
                    <td className={`px-4 py-3.5 ${isBestDB ? 'text-secondary font-semibold' : ''}`}>
                      {r.daviesBouldin !== null ? `${r.daviesBouldin.toFixed(prec)}${isBestDB ? ' ★' : ''}` : 'N/A'}
                    </td>
                    <td className={`px-4 py-3.5 ${isBestCH ? 'text-secondary font-semibold' : ''}`}>
                      {r.calinskiHarabasz !== null ? `${r.calinskiHarabasz.toLocaleString()}${isBestCH ? ' ★' : ''}` : 'N/A'}
                    </td>
                    <td className={`px-4 py-3.5 ${isBestTime ? 'text-success font-semibold' : 'text-on-surface-variant'}`}>
                      {r.runtimeMs} ms{isBestTime ? ' ★' : ''}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Unsupervised Radar + Bar Chart + Ranking */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <article className="lg:col-span-5 bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4 h-full">
          <header>
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">
              Internal Validation Radar
            </h2>
            <p className="text-[13px] text-on-surface-variant">
              {ranked[0]?.shortLabel} (Purple) vs {ranked[1]?.shortLabel} (Cyan) — unsupervised profile
            </p>
          </header>
          <div className="bg-surface-canvas border border-border-subtle rounded-md p-4 flex-1 flex items-center justify-center">
            <svg viewBox="0 0 280 230" className="w-full h-56" role="img" aria-label="Radar chart comparing top unsupervised clustering algorithms">
              <polygon points={radarData.outerGrid} fill="none" stroke="var(--chart-grid)" strokeWidth="1" />
              <polygon points={radarData.innerGrid} fill="none" stroke="var(--chart-grid)" strokeWidth="1" />
              {radarData.top1 && (
                <polygon points={radarData.top1} fill="#8B5CF6" fillOpacity="0.22" stroke="#8B5CF6" strokeWidth="2" />
              )}
              {radarData.top2 && (
                <polygon points={radarData.top2} fill="#22D3EE" fillOpacity="0.16" stroke="#22D3EE" strokeWidth="2" />
              )}
              <text x="115" y="20" fill="var(--chart-text)" fontSize="10">Silhouette</text>
              <text x="223" y="115" fill="var(--chart-text)" fontSize="10">1/(1+DB)</text>
              <text x="118" y="210" fill="var(--chart-text)" fontSize="10">CH Index</text>
              <text x="18" y="115" fill="var(--chart-text)" fontSize="10">Speed</text>
            </svg>
          </div>
        </article>

        <article className="lg:col-span-4 bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4 h-full">
          <header>
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">
              Silhouette Score Profile
            </h2>
            <p className="text-[13px] text-on-surface-variant">
              Internal cluster cohesion &amp; separation
            </p>
          </header>
          <div className="bg-surface-canvas border border-border-subtle rounded-md p-4 flex-1 flex items-center justify-center">
            <svg viewBox="0 0 280 220" className="w-full h-52" role="img" aria-label="Unsupervised Silhouette comparison bar chart">
              <line x1="20" y1="185" x2="265" y2="185" stroke="var(--chart-grid)" />
              {rows.map((r, idx) => {
                const slotW = 244 / Math.max(1, rows.length);
                const x = 20 + idx * slotW;
                const sil = r.silhouette !== null ? Math.max(0.05, r.silhouette) : 0.05;
                const h1 = sil * 145;
                const barW = Math.min(24, slotW * 0.56);
                return (
                  <g key={r.id}>
                    <rect x={x + (slotW - barW) / 2} y={185 - h1} width={barW} height={h1} rx="3" fill={idx === 0 ? '#8B5CF6' : '#22D3EE'} />
                    <text x={x + slotW / 2} y="202" textAnchor="middle" fill="var(--chart-text)" fontSize="8">
                      {r.shortLabel}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </article>

        <article className="lg:col-span-3 bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4 h-full">
          <header>
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">
              Unsupervised Ranking
            </h2>
            <p className="text-[13px] text-on-surface-variant">Internal validation index</p>
          </header>
          <ol className="flex flex-col gap-2 flex-1 justify-center">
            {ranked.map((r, idx) => (
              <li
                key={r.id}
                className={`flex items-center justify-between px-2.5 py-2 rounded ${
                  idx === 0
                    ? 'bg-primary/15 border border-primary/30'
                    : 'bg-surface-elevated'
                }`}
              >
                <span className="font-label text-[12px] font-medium text-on-surface truncate">
                  #{idx + 1} {r.shortLabel}
                </span>
                <span
                  className={`font-mono text-[12px] tabular-nums ${
                    idx === 0 ? 'text-secondary font-semibold' : 'text-on-surface-variant'
                  }`}
                >
                  {r.unsupRankScore >= 0 ? r.unsupRankScore.toFixed(1) : 'N/A'}
                </span>
              </li>
            ))}
          </ol>
        </article>
      </section>
    </div>
  );
};
