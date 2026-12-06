import React, { useState } from 'react';
import { GitBranch, Network, Play, Sliders, Sparkles, Trees, Zap } from 'lucide-react';
import {
  DatasetInfo,
  DistanceMetric,
  SupervisedAlgorithmId,
  SupervisedConfig,
  SupervisedModelResult,
  SupervisedParams,
  SupervisedSplitData,
  SupervisedTaskType,
  WorkspaceSettings,
} from '../types/clustering';

interface SupervisedLearningPageProps {
  dataset: DatasetInfo;
  config: SupervisedConfig;
  params: SupervisedParams;
  split: SupervisedSplitData;
  results: Record<SupervisedAlgorithmId, SupervisedModelResult>;
  settings: WorkspaceSettings;
  onChangeConfig: (next: SupervisedConfig) => void;
  onChangeParams: (next: SupervisedParams) => void;
  onRunAlgorithm: (id: SupervisedAlgorithmId) => void;
  onOptimizeKNN: () => void;
  onOptimizeTreeDepth: (id: 'c45' | 'cart') => void;
  onRunAll: () => void;
}

const MODEL_COLORS: Record<SupervisedAlgorithmId, string> = {
  knn: '#22D3EE',
  c45: '#8B5CF6',
  cart: '#10B981',
};

export const SupervisedLearningPage: React.FC<SupervisedLearningPageProps> = ({
  dataset,
  config,
  params,
  split,
  results,
  settings,
  onChangeConfig,
  onChangeParams,
  onRunAlgorithm,
  onOptimizeKNN,
  onOptimizeTreeDepth,
  onRunAll,
}) => {
  const [inspectedId, setInspectedId] = useState<SupervisedAlgorithmId>('knn');
  const prec = settings.precision;

  const targetCandidates = dataset.columns.filter((c) => !c.isIdentifier);
  const activeRes = results[inspectedId] ?? results.knn;

  const pct = (v: number | null) => (v === null ? 'N/A' : `${(v * 100).toFixed(1)}%`);
  const num = (v: number | null) => (v === null ? 'N/A' : v.toFixed(prec));

  return (
    <div className="flex flex-col gap-6">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-secondary">
            Category 2 · Supervised Learning Only
          </span>
          <h1 className="font-headline text-[24px] font-bold text-on-surface mt-0.5">
            Supervised Learning (KNN · C4.5 · CART)
          </h1>
          <p className="text-[14px] text-on-surface-variant">
            Select a target variable, configure the shared Train/Test split and Cross-Validation, and train KNN, C4.5 (Gain Ratio), and CART models.
          </p>
        </div>

        <button
          type="button"
          onClick={onRunAll}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded bg-secondary text-on-secondary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap shrink-0"
        >
          <Zap className="w-4 h-4" />
          <span>Run All 3 Supervised Models</span>
        </button>
      </div>

      {/* Target & Train/Test Split + Cross-Validation Configuration */}
      <section className="bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col gap-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <Sliders className="w-4 h-4 text-secondary" />
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">
              Target Variable, Train/Test Split &amp; Cross-Validation
            </h2>
          </div>
          <span className="font-mono text-[12px] text-secondary tabular-nums">
            Shared Split: {split.trainSize} train / {split.testSize} test · Task:{' '}
            {split.taskType === 'classification'
              ? `Classification (${split.classLabels.length} classes)`
              : 'Regression (Continuous)'}
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <label className="flex flex-col gap-1.5">
            <span className="font-label text-[12px] font-medium text-on-surface">Target Variable</span>
            <select
              value={config.targetColumn}
              onChange={(e) => onChangeConfig({ ...config, targetColumn: e.target.value })}
              className="rounded bg-surface-canvas border border-border-strong px-3 py-2 text-[13px] text-on-surface focus:border-primary focus:outline-none"
            >
              {targetCandidates.map((col) => (
                <option key={col.name} value={col.name}>
                  {col.name} ({col.isNumeric ? 'numeric' : 'category'})
                </option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="font-label text-[12px] font-medium text-on-surface">Task Mode</span>
            <select
              value={config.taskOverride}
              onChange={(e) =>
                onChangeConfig({
                  ...config,
                  taskOverride: e.target.value as 'auto' | SupervisedTaskType,
                })
              }
              className="rounded bg-surface-canvas border border-border-strong px-3 py-2 text-[13px] text-on-surface focus:border-primary focus:outline-none"
            >
              <option value="auto">Auto-detect ({split.taskType})</option>
              <option value="classification">Classification</option>
              <option value="regression">Regression (CART / KNN)</option>
            </select>
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="font-label text-[12px] font-medium text-on-surface">Test Split Ratio</span>
            <select
              value={String(config.testRatio)}
              onChange={(e) =>
                onChangeConfig({
                  ...config,
                  testRatio: Number(e.target.value) as 0.2 | 0.25 | 0.3,
                })
              }
              className="rounded bg-surface-canvas border border-border-strong px-3 py-2 font-mono text-[13px] text-on-surface focus:border-primary focus:outline-none"
            >
              <option value="0.2">20% Test / 80% Train</option>
              <option value="0.25">25% Test / 75% Train</option>
              <option value="0.3">30% Test / 70% Train</option>
            </select>
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="font-label text-[12px] font-medium text-on-surface">Cross-Validation</span>
            <select
              value={String(config.cvFolds)}
              onChange={(e) =>
                onChangeConfig({
                  ...config,
                  cvFolds: Number(e.target.value) as 3 | 5 | 10,
                })
              }
              className="rounded bg-surface-canvas border border-border-strong px-3 py-2 font-mono text-[13px] text-on-surface focus:border-primary focus:outline-none"
            >
              <option value="3">3-Fold CV</option>
              <option value="5">5-Fold CV</option>
              <option value="10">10-Fold CV</option>
            </select>
          </label>
        </div>
      </section>

      {/* 3 Supervised Algorithm Hyperparameter Cards */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-stretch">
        {/* 1. KNN */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col justify-between gap-4 h-full">
          <div className="flex flex-col gap-4">
            <header className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-md bg-secondary/15 text-secondary flex items-center justify-center shrink-0">
                <Network className="w-5 h-5" />
              </div>
              <div>
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                  1. K-Nearest Neighbors (KNN)
                </h2>
                <p className="text-[12px] text-on-surface-variant mt-0.5">
                  Instance-based learner using standardized features fitted strictly on the training set.
                </p>
              </div>
            </header>

            <div className="flex flex-col gap-3 border-t border-border-subtle pt-3">
              <div className="flex items-center justify-between gap-2 rounded bg-surface-canvas border border-border-subtle px-3 py-2">
                <label className="inline-flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={params.knn.autoK}
                    onChange={(e) => {
                      const nextAuto = e.target.checked;
                      onChangeParams({
                        ...params,
                        knn: { ...params.knn, autoK: nextAuto },
                      });
                      if (nextAuto) {
                        onOptimizeKNN();
                        setInspectedId('knn');
                      }
                    }}
                    className="accent-secondary w-3.5 h-3.5"
                  />
                  <span className="font-label text-[12px] font-medium text-on-surface">
                    Auto-Select Best K ({split.cvFolds}-Fold CV)
                  </span>
                </label>
                <span className="font-mono text-[11px] font-semibold text-secondary">
                  {params.knn.autoK ? `Auto ★ K=${results.knn.selectedK ?? params.knn.k}` : `Manual K=${params.knn.k}`}
                </span>
              </div>

              <label className="flex flex-col gap-1">
                <div className="flex justify-between text-[12px]">
                  <span className="font-label text-on-surface">
                    Neighbors (K) {params.knn.autoK ? '· CV Optimal' : '· Manual'}
                  </span>
                  <span className="font-mono text-secondary font-semibold">
                    {params.knn.autoK ? (results.knn.selectedK ?? params.knn.k) : params.knn.k}
                  </span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={21}
                  step={1}
                  value={params.knn.autoK ? (results.knn.selectedK ?? params.knn.k) : params.knn.k}
                  onChange={(e) =>
                    onChangeParams({
                      ...params,
                      knn: { ...params.knn, autoK: false, k: Number(e.target.value) },
                    })
                  }
                  className="w-full accent-primary cursor-pointer"
                />
              </label>

              <div className="grid grid-cols-2 gap-3">
                <label className="flex flex-col gap-1">
                  <span className="font-label text-[11px] text-on-surface-variant">Distance Metric</span>
                  <select
                    value={params.knn.metric}
                    onChange={(e) =>
                      onChangeParams({
                        ...params,
                        knn: { ...params.knn, metric: e.target.value as DistanceMetric },
                      })
                    }
                    className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 text-[12px] text-on-surface"
                  >
                    <option value="euclidean">Euclidean</option>
                    <option value="manhattan">Manhattan</option>
                    <option value="cosine">Cosine</option>
                  </select>
                </label>

                <label className="flex flex-col gap-1">
                  <span className="font-label text-[11px] text-on-surface-variant">Weights</span>
                  <select
                    value={params.knn.weights}
                    onChange={(e) =>
                      onChangeParams({
                        ...params,
                        knn: { ...params.knn, weights: e.target.value as 'uniform' | 'distance' },
                      })
                    }
                    className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 text-[12px] text-on-surface"
                  >
                    <option value="distance">Distance Weighted</option>
                    <option value="uniform">Uniform</option>
                  </select>
                </label>
              </div>
            </div>
          </div>

          <footer className="pt-3 border-t border-border-subtle flex flex-col gap-2.5">
            <div className="font-mono text-[12px] text-on-surface-variant tabular-nums">
              {results.knn.taskType === 'classification'
                ? `Best K=${results.knn.selectedK ?? params.knn.k} · Acc: ${pct(results.knn.accuracy)} · F1: ${pct(results.knn.f1Score)} · CV: ${pct(results.knn.cvMean)}`
                : `Best K=${results.knn.selectedK ?? params.knn.k} · R²: ${num(results.knn.r2Score)} · RMSE: ${num(results.knn.rmse)}`}
            </div>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => {
                  onOptimizeKNN();
                  setInspectedId('knn');
                }}
                className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded bg-secondary/15 border border-secondary/40 text-secondary font-label text-[12px] font-semibold hover:bg-secondary/25"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>Best K (CV)</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  onRunAlgorithm('knn');
                  setInspectedId('knn');
                }}
                className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded bg-primary text-on-primary font-label text-[12px] font-semibold hover:opacity-90"
              >
                <Play className="w-3.5 h-3.5" />
                <span>Train KNN</span>
              </button>
            </div>
          </footer>
        </article>

        {/* 2. C4.5 Decision Tree */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col justify-between gap-4 h-full">
          <div className="flex flex-col gap-4">
            <header className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-md bg-primary/15 text-secondary flex items-center justify-center shrink-0">
                <GitBranch className="w-5 h-5" />
              </div>
              <div>
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                  2. C4.5 Decision Tree
                </h2>
                <p className="text-[12px] text-on-surface-variant mt-0.5">
                  Quinlan Gain Ratio (Entropy + Information Gain / SplitInfo) with numeric thresholds &amp; multi-way categorical splits.
                </p>
              </div>
            </header>

            <div className="flex flex-col gap-3 border-t border-border-subtle pt-3">
              <div className="flex items-center justify-between gap-2 rounded bg-surface-canvas border border-border-subtle px-3 py-2">
                <label className="inline-flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={params.c45.autoDepth}
                    onChange={(e) => {
                      const nextAuto = e.target.checked;
                      onChangeParams({
                        ...params,
                        c45: { ...params.c45, autoDepth: nextAuto },
                      });
                      if (nextAuto) {
                        onOptimizeTreeDepth('c45');
                        setInspectedId('c45');
                      }
                    }}
                    className="accent-secondary w-3.5 h-3.5"
                  />
                  <span className="font-label text-[12px] font-medium text-on-surface">
                    Auto-Select Best Max Depth ({split.cvFolds}-Fold CV)
                  </span>
                </label>
                <span className="font-mono text-[11px] font-semibold text-secondary">
                  {params.c45.autoDepth
                    ? `Auto ★ D=${results.c45.selectedMaxDepth ?? params.c45.maxDepth}`
                    : `Manual D=${params.c45.maxDepth}`}
                </span>
              </div>

              <label className="flex flex-col gap-1">
                <div className="flex justify-between text-[12px]">
                  <span className="font-label text-on-surface">
                    Max Tree Depth {params.c45.autoDepth ? '· CV Optimal' : '· Manual'}
                  </span>
                  <span className="font-mono text-secondary font-semibold">
                    {params.c45.autoDepth ? (results.c45.selectedMaxDepth ?? params.c45.maxDepth) : params.c45.maxDepth}
                  </span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={12}
                  step={1}
                  value={params.c45.autoDepth ? (results.c45.selectedMaxDepth ?? params.c45.maxDepth) : params.c45.maxDepth}
                  onChange={(e) =>
                    onChangeParams({
                      ...params,
                      c45: { ...params.c45, autoDepth: false, maxDepth: Number(e.target.value) },
                    })
                  }
                  className="w-full accent-primary cursor-pointer"
                />
              </label>

              <div className="grid grid-cols-2 gap-3">
                <label className="flex flex-col gap-1">
                  <span className="font-label text-[11px] text-on-surface-variant">Min Samples Split</span>
                  <input
                    type="number"
                    min={2}
                    max={30}
                    value={params.c45.minSamplesSplit}
                    onChange={(e) =>
                      onChangeParams({
                        ...params,
                        c45: { ...params.c45, minSamplesSplit: Math.max(2, Number(e.target.value) || 2) },
                      })
                    }
                    className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 font-mono text-[12px] text-on-surface"
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <span className="font-label text-[11px] text-on-surface-variant">Min Gain Ratio</span>
                  <input
                    type="number"
                    min={0}
                    max={0.2}
                    step={0.01}
                    value={params.c45.minGainRatio}
                    onChange={(e) =>
                      onChangeParams({
                        ...params,
                        c45: { ...params.c45, minGainRatio: Math.max(0, Number(e.target.value) || 0) },
                      })
                    }
                    className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 font-mono text-[12px] text-on-surface"
                  />
                </label>
              </div>
            </div>
          </div>

          <footer className="pt-3 border-t border-border-subtle flex flex-col gap-2.5">
            <div className="font-mono text-[12px] text-on-surface-variant tabular-nums">
              {results.c45.taskType === 'classification'
                ? `Best Max=${results.c45.selectedMaxDepth ?? params.c45.maxDepth} · Acc: ${pct(results.c45.accuracy)} · F1: ${pct(results.c45.f1Score)} · Depth: ${results.c45.treeDepth ?? '-'}`
                : 'Classification only (switch target or task mode)'}
            </div>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={split.taskType === 'regression'}
                onClick={() => {
                  onOptimizeTreeDepth('c45');
                  setInspectedId('c45');
                }}
                className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded bg-secondary/15 border border-secondary/40 text-secondary font-label text-[12px] font-semibold hover:bg-secondary/25 disabled:opacity-50"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>Best Depth (CV)</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  onRunAlgorithm('c45');
                  setInspectedId('c45');
                }}
                className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded bg-primary text-on-primary font-label text-[12px] font-semibold hover:opacity-90"
              >
                <Play className="w-3.5 h-3.5" />
                <span>Train C4.5</span>
              </button>
            </div>
          </footer>
        </article>

        {/* 3. CART */}
        <article className="bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col justify-between gap-4 h-full">
          <div className="flex flex-col gap-4">
            <header className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-md bg-success/15 text-success flex items-center justify-center shrink-0">
                <Trees className="w-5 h-5" />
              </div>
              <div>
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                  3. CART (Classification &amp; Regression)
                </h2>
                <p className="text-[12px] text-on-surface-variant mt-0.5">
                  Binary recursive partitioning minimizing Gini Impurity (classification) or Squared Error (regression).
                </p>
              </div>
            </header>

            <div className="flex flex-col gap-3 border-t border-border-subtle pt-3">
              <div className="flex items-center justify-between gap-2 rounded bg-surface-canvas border border-border-subtle px-3 py-2">
                <label className="inline-flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={params.cart.autoDepth}
                    onChange={(e) => {
                      const nextAuto = e.target.checked;
                      onChangeParams({
                        ...params,
                        cart: { ...params.cart, autoDepth: nextAuto },
                      });
                      if (nextAuto) {
                        onOptimizeTreeDepth('cart');
                        setInspectedId('cart');
                      }
                    }}
                    className="accent-secondary w-3.5 h-3.5"
                  />
                  <span className="font-label text-[12px] font-medium text-on-surface">
                    Auto-Select Best Max Depth ({split.cvFolds}-Fold CV)
                  </span>
                </label>
                <span className="font-mono text-[11px] font-semibold text-secondary">
                  {params.cart.autoDepth
                    ? `Auto ★ D=${results.cart.selectedMaxDepth ?? params.cart.maxDepth}`
                    : `Manual D=${params.cart.maxDepth}`}
                </span>
              </div>

              <label className="flex flex-col gap-1">
                <div className="flex justify-between text-[12px]">
                  <span className="font-label text-on-surface">
                    Max Tree Depth {params.cart.autoDepth ? '· CV Optimal' : '· Manual'}
                  </span>
                  <span className="font-mono text-secondary font-semibold">
                    {params.cart.autoDepth ? (results.cart.selectedMaxDepth ?? params.cart.maxDepth) : params.cart.maxDepth}
                  </span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={14}
                  step={1}
                  value={params.cart.autoDepth ? (results.cart.selectedMaxDepth ?? params.cart.maxDepth) : params.cart.maxDepth}
                  onChange={(e) =>
                    onChangeParams({
                      ...params,
                      cart: { ...params.cart, autoDepth: false, maxDepth: Number(e.target.value) },
                    })
                  }
                  className="w-full accent-primary cursor-pointer"
                />
              </label>

              <div className="grid grid-cols-2 gap-3">
                <label className="flex flex-col gap-1">
                  <span className="font-label text-[11px] text-on-surface-variant">Min Samples Split</span>
                  <input
                    type="number"
                    min={2}
                    max={30}
                    value={params.cart.minSamplesSplit}
                    onChange={(e) =>
                      onChangeParams({
                        ...params,
                        cart: { ...params.cart, minSamplesSplit: Math.max(2, Number(e.target.value) || 2) },
                      })
                    }
                    className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 font-mono text-[12px] text-on-surface"
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <span className="font-label text-[11px] text-on-surface-variant">Min Samples Leaf</span>
                  <input
                    type="number"
                    min={1}
                    max={20}
                    value={params.cart.minSamplesLeaf}
                    onChange={(e) =>
                      onChangeParams({
                        ...params,
                        cart: { ...params.cart, minSamplesLeaf: Math.max(1, Number(e.target.value) || 1) },
                      })
                    }
                    className="rounded bg-surface-canvas border border-border-strong px-2.5 py-1.5 font-mono text-[12px] text-on-surface"
                  />
                </label>
              </div>
            </div>
          </div>

          <footer className="pt-3 border-t border-border-subtle flex flex-col gap-2.5">
            <div className="font-mono text-[12px] text-on-surface-variant tabular-nums">
              {results.cart.taskType === 'classification'
                ? `Best Max=${results.cart.selectedMaxDepth ?? params.cart.maxDepth} · Acc: ${pct(results.cart.accuracy)} · F1: ${pct(results.cart.f1Score)} · Leaves: ${results.cart.leafCount ?? '-'}`
                : `Best Max=${results.cart.selectedMaxDepth ?? params.cart.maxDepth} · R²: ${num(results.cart.r2Score)} · RMSE: ${num(results.cart.rmse)} · MAE: ${num(results.cart.mae)}`}
            </div>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => {
                  onOptimizeTreeDepth('cart');
                  setInspectedId('cart');
                }}
                className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded bg-secondary/15 border border-secondary/40 text-secondary font-label text-[12px] font-semibold hover:bg-secondary/25"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>Best Depth (CV)</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  onRunAlgorithm('cart');
                  setInspectedId('cart');
                }}
                className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded bg-primary text-on-primary font-label text-[12px] font-semibold hover:opacity-90"
              >
                <Play className="w-3.5 h-3.5" />
                <span>Train CART</span>
              </button>
            </div>
          </footer>
        </article>
      </section>

      {/* Detailed Model Evaluation Inspector */}
      <section className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">
              Detailed Supervised Evaluation — {activeRes.name}
            </h2>
            <p className="text-[13px] text-on-surface-variant">
              Target: <span className="font-mono text-on-surface">{split.targetColumn}</span> · {activeRes.paramsSummary}
            </p>
          </div>
          <div className="flex items-center gap-2">
            {(['knn', 'c45', 'cart'] as SupervisedAlgorithmId[]).map((id) => (
              <button
                key={id}
                type="button"
                onClick={() => setInspectedId(id)}
                className={`px-3 py-1.5 rounded text-[12px] font-label font-semibold transition-colors ${
                  inspectedId === id
                    ? 'bg-primary text-on-primary'
                    : 'bg-surface-elevated border border-border-subtle text-on-surface-variant hover:text-on-surface'
                }`}
              >
                {results[id].shortLabel}
              </button>
            ))}
          </div>
        </div>

        {activeRes.note && (
          <div className="rounded bg-surface-canvas border border-warning/40 p-4 text-[13px] text-warning">
            {activeRes.note}
          </div>
        )}

        {activeRes.taskType === 'classification' && activeRes.accuracy !== null && (
          <>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
              {[
                ['Accuracy', pct(activeRes.accuracy)],
                ['Precision (Macro)', pct(activeRes.precision)],
                ['Recall (Macro)', pct(activeRes.recall)],
                ['F1-Score (Macro)', pct(activeRes.f1Score)],
                ['ROC-AUC', activeRes.rocAuc !== null ? activeRes.rocAuc.toFixed(prec) : 'N/A'],
                [
                  `${activeRes.cvFolds}-Fold CV`,
                  activeRes.cvMean !== null
                    ? `${(activeRes.cvMean * 100).toFixed(1)}% ± ${((activeRes.cvStd ?? 0) * 100).toFixed(1)}%`
                    : 'N/A',
                ],
              ].map(([label, val]) => (
                <div key={label} className="rounded bg-surface-canvas border border-border-subtle p-3">
                  <span className="block text-[11px] text-on-surface-variant">{label}</span>
                  <span className="font-mono text-[15px] font-bold text-secondary tabular-nums mt-0.5 block">
                    {val}
                  </span>
                </div>
              ))}
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
              {/* Confusion Matrix */}
              {activeRes.confusionMatrix && (
                <div className="flex flex-col gap-2">
                  <h3 className="font-headline text-[14px] font-semibold text-on-surface">
                    Confusion Matrix (Rows = Actual, Cols = Predicted)
                  </h3>
                  <div className="overflow-x-auto border border-border-subtle rounded-md bg-surface-canvas p-3">
                    <table className="w-full text-center font-mono text-[12px] border-collapse">
                      <thead>
                        <tr>
                          <th className="p-2 text-left text-on-surface-variant">Actual \ Pred</th>
                          {activeRes.classLabels.map((lbl) => (
                            <th key={lbl} className="p-2 text-secondary truncate max-w-[90px]">
                              {lbl}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {activeRes.confusionMatrix.map((row, rIdx) => {
                          const rowMax = Math.max(1, ...row);
                          return (
                            <tr key={activeRes.classLabels[rIdx] ?? rIdx} className="border-t border-border-subtle/50">
                              <td className="p-2 text-left font-semibold text-on-surface">
                                {activeRes.classLabels[rIdx]}
                              </td>
                              {row.map((cell, cIdx) => {
                                const isDiag = rIdx === cIdx;
                                const alpha = Math.min(0.45, 0.08 + (cell / rowMax) * 0.37);
                                return (
                                  <td
                                    key={cIdx}
                                    className="p-2 font-bold tabular-nums"
                                    style={{
                                      backgroundColor: isDiag
                                        ? `rgba(16, 185, 129, ${alpha})`
                                        : cell > 0
                                          ? `rgba(244, 63, 94, ${alpha})`
                                          : 'transparent',
                                    }}
                                  >
                                    {cell}
                                  </td>
                                );
                              })}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Classification Report */}
              <div className="flex flex-col gap-2">
                <h3 className="font-headline text-[14px] font-semibold text-on-surface">
                  Classification Report
                </h3>
                <div className="overflow-x-auto border border-border-subtle rounded-md bg-surface-canvas">
                  <table className="w-full text-left font-mono text-[12px] border-collapse tabular-nums">
                    <thead className="bg-surface-elevated border-b border-border-subtle">
                      <tr>
                        <th className="px-3 py-2 text-on-surface-variant">Class</th>
                        <th className="px-3 py-2 text-right text-on-surface-variant">Precision</th>
                        <th className="px-3 py-2 text-right text-on-surface-variant">Recall</th>
                        <th className="px-3 py-2 text-right text-on-surface-variant">F1-Score</th>
                        <th className="px-3 py-2 text-right text-on-surface-variant">Support</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border-subtle/60">
                      {activeRes.classificationReport.map((cr) => (
                        <tr key={cr.label}>
                          <td className="px-3 py-2 font-sans font-semibold text-on-surface">{cr.label}</td>
                          <td className="px-3 py-2 text-right">{(cr.precision * 100).toFixed(1)}%</td>
                          <td className="px-3 py-2 text-right">{(cr.recall * 100).toFixed(1)}%</td>
                          <td className="px-3 py-2 text-right text-secondary font-semibold">
                            {(cr.f1Score * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-2 text-right text-on-surface-variant">{cr.support}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {activeRes.rootRuleSummary && (
                  <p className="text-[12px] font-mono text-on-surface-variant mt-1">
                    Root Split: <span className="text-secondary">{activeRes.rootRuleSummary}</span> · Depth{' '}
                    {activeRes.treeDepth} · {activeRes.leafCount} leaves
                  </p>
                )}
              </div>
            </div>
          </>
        )}

        {activeRes.taskType === 'regression' && activeRes.r2Score !== null && (
          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
              {[
                ['R² Score ↑', num(activeRes.r2Score)],
                ['RMSE ↓', num(activeRes.rmse)],
                ['MSE ↓', num(activeRes.mse)],
                ['MAE ↓', num(activeRes.mae)],
                [
                  `${activeRes.cvFolds}-Fold CV R²`,
                  activeRes.cvMean !== null ? `${activeRes.cvMean.toFixed(prec)}` : 'N/A',
                ],
              ].map(([label, val]) => (
                <div key={label} className="rounded bg-surface-canvas border border-border-subtle p-3">
                  <span className="block text-[11px] text-on-surface-variant">{label}</span>
                  <span className="font-mono text-[15px] font-bold text-secondary tabular-nums mt-0.5 block">
                    {val}
                  </span>
                </div>
              ))}
            </div>

            {activeRes.featureImportances && activeRes.featureImportances.length > 0 && (
              <div className="bg-surface-canvas border border-border-subtle rounded-md p-4 flex flex-col gap-2">
                <h3 className="font-headline text-[14px] font-semibold text-on-surface">
                  CART Feature Importances (Root: {activeRes.rootRuleSummary})
                </h3>
                {activeRes.featureImportances.slice(0, 6).map((fi) => (
                  <div key={fi.feature} className="flex items-center gap-3 text-[12px]">
                    <span className="w-36 truncate text-on-surface">{fi.feature}</span>
                    <div className="flex-1 h-2 rounded-full bg-surface-elevated overflow-hidden">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${Math.max(2, fi.importance * 100)}%`,
                          backgroundColor: MODEL_COLORS[activeRes.id],
                        }}
                      />
                    </div>
                    <span className="font-mono w-14 text-right text-secondary">
                      {(fi.importance * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
        {activeRes.id === 'knn' && activeRes.kSearchResults && activeRes.kSearchResults.length > 0 && (
          <div className="bg-surface-canvas border border-border-subtle rounded-md p-4 flex flex-col gap-3">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <div>
                <h3 className="font-headline text-[14px] font-semibold text-on-surface">
                  KNN Automatic Best-K Selection ({split.cvFolds}-Fold CV on Training Set · K = 1..
                  {activeRes.kSearchResults[activeRes.kSearchResults.length - 1].k})
                </h3>
                <p className="text-[12px] text-on-surface-variant">
                  Selected <span className="font-mono text-secondary font-semibold">K = {activeRes.selectedK}</span>{' '}
                  maximizing cross-validation{' '}
                  {activeRes.taskType === 'classification' ? 'Accuracy' : 'R² Score'} without touching the test split.
                </p>
              </div>
              <span className="font-mono text-[12px] font-semibold text-secondary">
                ★ Best K = {activeRes.selectedK} (
                {activeRes.taskType === 'classification'
                  ? `${((activeRes.cvMean ?? 0) * 100).toFixed(1)}%`
                  : (activeRes.cvMean ?? 0).toFixed(prec)}
                )
              </span>
            </div>
            {(() => {
              const cands = activeRes.kSearchResults!;
              const vals = cands.map((c) => c.cvMean);
              const minV = Math.min(...vals);
              const maxV = Math.max(...vals);
              const lo = activeRes.taskType === 'classification' ? Math.max(0, minV - 0.05) : minV - 0.05;
              const hi = maxV + 0.02;
              const span = Math.max(0.05, hi - lo);
              return (
                <div className="overflow-x-auto pb-1">
                  <div
                    className="grid gap-1.5 items-end pt-2 min-w-[520px]"
                    style={{ gridTemplateColumns: `repeat(${cands.length}, minmax(20px, 1fr))` }}
                  >
                    {cands.map((cand) => {
                      const isBest = cand.k === activeRes.selectedK;
                      const hPct = Math.max(12, Math.min(100, ((cand.cvMean - lo) / span) * 100));
                      return (
                        <div key={cand.k} className="flex flex-col items-center gap-1">
                          <span className="font-mono text-[9px] text-on-surface-variant tabular-nums">
                            {activeRes.taskType === 'classification'
                              ? `${(cand.cvMean * 100).toFixed(0)}%`
                              : cand.cvMean.toFixed(2)}
                          </span>
                          <div className="w-full h-20 flex items-end justify-center bg-surface-card/60 rounded-sm px-0.5 py-0.5">
                            <div
                              className="w-full rounded-sm transition-all"
                              style={{
                                height: `${hPct}%`,
                                backgroundColor: isBest ? '#22D3EE' : '#8B5CF6',
                                opacity: isBest ? 1 : 0.45,
                              }}
                              title={`K=${cand.k}: CV=${cand.cvMean} (±${cand.cvStd})`}
                            />
                          </div>
                          <span
                            className={`font-mono text-[10px] tabular-nums ${
                              isBest ? 'text-secondary font-bold' : 'text-on-surface-variant'
                            }`}
                          >
                            {cand.k}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })()}
          </div>
        )}

        {(activeRes.id === 'c45' || activeRes.id === 'cart') &&
          activeRes.depthSearchResults &&
          activeRes.depthSearchResults.length > 0 && (
            <div className="bg-surface-canvas border border-border-subtle rounded-md p-4 flex flex-col gap-3">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <h3 className="font-headline text-[14px] font-semibold text-on-surface">
                    {activeRes.shortLabel} Automatic Best Max Tree Depth Selection ({split.cvFolds}-Fold CV · Depth = 2..
                    {activeRes.depthSearchResults[activeRes.depthSearchResults.length - 1].depth})
                  </h3>
                  <p className="text-[12px] text-on-surface-variant">
                    Selected{' '}
                    <span className="font-mono text-secondary font-semibold">
                      Max Depth = {activeRes.selectedMaxDepth}
                    </span>{' '}
                    maximizing cross-validation{' '}
                    {activeRes.taskType === 'classification' ? 'Accuracy' : 'R² Score'} without touching the test split.
                  </p>
                </div>
                <span className="font-mono text-[12px] font-semibold text-secondary">
                  ★ Best Depth = {activeRes.selectedMaxDepth} (
                  {activeRes.taskType === 'classification'
                    ? `${((activeRes.cvMean ?? 0) * 100).toFixed(1)}%`
                    : (activeRes.cvMean ?? 0).toFixed(prec)}
                  )
                </span>
              </div>
              {(() => {
                const cands = activeRes.depthSearchResults!;
                const vals = cands.map((c) => c.cvMean);
                const minV = Math.min(...vals);
                const maxV = Math.max(...vals);
                const lo = activeRes.taskType === 'classification' ? Math.max(0, minV - 0.05) : minV - 0.05;
                const hi = maxV + 0.02;
                const span = Math.max(0.05, hi - lo);
                return (
                  <div className="overflow-x-auto pb-1">
                    <div
                      className="grid gap-1.5 items-end pt-2 min-w-[440px]"
                      style={{ gridTemplateColumns: `repeat(${cands.length}, minmax(26px, 1fr))` }}
                    >
                      {cands.map((cand) => {
                        const isBest = cand.depth === activeRes.selectedMaxDepth;
                        const hPct = Math.max(12, Math.min(100, ((cand.cvMean - lo) / span) * 100));
                        return (
                          <div key={cand.depth} className="flex flex-col items-center gap-1">
                            <span className="font-mono text-[9px] text-on-surface-variant tabular-nums">
                              {activeRes.taskType === 'classification'
                                ? `${(cand.cvMean * 100).toFixed(0)}%`
                                : cand.cvMean.toFixed(2)}
                            </span>
                            <div className="w-full h-20 flex items-end justify-center bg-surface-card/60 rounded-sm px-0.5 py-0.5">
                              <div
                                className="w-full rounded-sm transition-all"
                                style={{
                                  height: `${hPct}%`,
                                  backgroundColor: isBest ? '#22D3EE' : MODEL_COLORS[activeRes.id],
                                  opacity: isBest ? 1 : 0.45,
                                }}
                                title={`Max Depth=${cand.depth}: CV=${cand.cvMean} (±${cand.cvStd})`}
                              />
                            </div>
                            <span
                              className={`font-mono text-[10px] tabular-nums ${
                                isBest ? 'text-secondary font-bold' : 'text-on-surface-variant'
                              }`}
                            >
                              D={cand.depth}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })()}
            </div>
          )}
      </section>
    </div>
  );
};
