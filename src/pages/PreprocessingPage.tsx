import React from 'react';
import { ArrowRight, Play, Sparkles } from 'lucide-react';
import {
  DatasetInfo,
  MissingStrategy,
  OutlierStrategy,
  PageId,
  PreprocessingConfig,
  ProcessedDataset,
  ScalingMethod,
} from '../types/clustering';

interface PreprocessingPageProps {
  dataset: DatasetInfo;
  config: PreprocessingConfig;
  processed: ProcessedDataset;
  onChangeConfig: (next: PreprocessingConfig) => void;
  onToggleColumn: (colName: string) => void;
  onApplyPreprocessing: () => void;
  onNavigate: (page: PageId) => void;
}

export const PreprocessingPage: React.FC<PreprocessingPageProps> = ({
  dataset,
  config,
  processed,
  onChangeConfig,
  onToggleColumn,
  onApplyPreprocessing,
  onNavigate,
}) => {
  const selectedCount = dataset.columns.filter((c) => c.selected).length;

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-headline text-[24px] font-bold text-on-surface">
            Data Preprocessing
          </h1>
          <p className="text-[14px] text-on-surface-variant">
            Clean missing values, remove duplicates, encode categorical features, scale numeric distributions, and select model inputs.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={onApplyPreprocessing}
            className="inline-flex items-center gap-2 px-4 py-2 rounded bg-primary text-on-primary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
          >
            <Sparkles className="w-4 h-4" />
            <span>Apply & Recompute Pipeline</span>
          </button>
          <button
            type="button"
            onClick={() => onNavigate('algorithms')}
            className="inline-flex items-center gap-2 px-4 py-2 rounded bg-surface-elevated border border-border-strong text-on-surface font-label text-[14px] font-semibold hover:bg-surface-hover transition-colors duration-150 whitespace-nowrap"
          >
            <Play className="w-4 h-4" />
            <span>Run Algorithms</span>
          </button>
        </div>
      </div>

      {/* Pipeline Controls + Feature Selection */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <article className="lg:col-span-5 bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4">
          <h2 className="font-headline text-[16px] font-semibold text-on-surface">
            Cleaning & Transformation
          </h2>

          <label className="flex flex-col gap-1.5">
            <span className="font-label text-[12px] font-medium text-on-surface">
              Handle Missing Values
            </span>
            <select
              value={config.missingStrategy}
              onChange={(e) =>
                onChangeConfig({
                  ...config,
                  missingStrategy: e.target.value as MissingStrategy,
                })
              }
              className="rounded bg-surface-canvas border border-border-strong px-3 py-2 text-[13px] text-on-surface focus:border-primary focus:outline-none"
            >
              <option value="mean">Impute with Mean (Numeric) / Mode</option>
              <option value="median">Impute with Median (Numeric) / Mode</option>
              <option value="mode">Impute with Mode</option>
              <option value="drop">Remove Rows with Missing Values</option>
            </select>
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="font-label text-[12px] font-medium text-on-surface">
              Outlier Handling (Valeurs aberrantes)
            </span>
            <select
              value={config.outlierStrategy ?? 'none'}
              onChange={(e) =>
                onChangeConfig({
                  ...config,
                  outlierStrategy: e.target.value as OutlierStrategy,
                })
              }
              className="rounded bg-surface-canvas border border-border-strong px-3 py-2 text-[13px] text-on-surface focus:border-primary focus:outline-none"
            >
              <option value="none">Keep All Rows (No Outlier Removal)</option>
              <option value="iqr">Remove Outliers via IQR (1.5 × IQR)</option>
              <option value="zscore">Remove Outliers via Z-Score (|z| &gt; 3.0)</option>
            </select>
            <span className="text-[11px] text-on-surface-variant">
              {config.outlierStrategy === 'none'
                ? 'Enable IQR or Z-Score to automatically remove extreme numeric outlier rows.'
                : `${processed.outliersRemoved} outlier row${processed.outliersRemoved === 1 ? '' : 's'} removed via ${config.outlierStrategy === 'iqr' ? '1.5 × IQR' : 'Z-Score (|z| > 3)'}.`}
            </span>
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="font-label text-[12px] font-medium text-on-surface">
              Feature Scaling Method
            </span>
            <select
              value={config.scalingMethod}
              onChange={(e) =>
                onChangeConfig({
                  ...config,
                  scalingMethod: e.target.value as ScalingMethod,
                })
              }
              className="rounded bg-surface-canvas border border-border-strong px-3 py-2 text-[13px] text-on-surface focus:border-primary focus:outline-none"
            >
              <option value="standard">StandardScaler (Z-Score: μ = 0, σ = 1)</option>
              <option value="minmax">MinMaxScaler (Range [0, 1])</option>
              <option value="none">None (Raw Numeric Scale)</option>
            </select>
          </label>

          <div className="flex flex-col gap-3 pt-2 border-t border-border-subtle">
            <label className="flex items-center justify-between gap-3 cursor-pointer">
              <div>
                <span className="block font-label text-[13px] font-medium text-on-surface">
                  Encode Categorical Features
                </span>
                <span className="block text-[12px] text-on-surface-variant">
                  Convert text categories into numeric codes cleanly
                </span>
              </div>
              <input
                type="checkbox"
                checked={config.encodeCategorical}
                onChange={(e) =>
                  onChangeConfig({ ...config, encodeCategorical: e.target.checked })
                }
                className="rounded border-border-strong bg-surface-canvas text-primary focus:ring-primary"
              />
            </label>

            <label className="flex items-center justify-between gap-3 cursor-pointer">
              <div>
                <span className="block font-label text-[13px] font-medium text-on-surface">
                  Remove Duplicate Rows
                </span>
                <span className="block text-[12px] text-on-surface-variant">
                  Drop {dataset.duplicateCount} exact duplicate records
                </span>
              </div>
              <input
                type="checkbox"
                checked={config.removeDuplicates}
                onChange={(e) =>
                  onChangeConfig({ ...config, removeDuplicates: e.target.checked })
                }
                className="rounded border-border-strong bg-surface-canvas text-primary focus:ring-primary"
              />
            </label>
          </div>
        </article>

        {/* Feature Selection */}
        <article className="lg:col-span-7 bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4">
          <div className="flex items-center justify-between">
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">
              Feature Selection
            </h2>
            <span className="font-mono text-[12px] text-secondary tabular-nums">
              {selectedCount} / {dataset.columns.length} selected
            </span>
          </div>

          <div className="border border-border-subtle rounded-md overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead className="bg-surface-elevated border-b border-border-subtle">
                <tr>
                  <th className="px-4 py-3 text-[12px] font-medium text-on-surface-variant w-12">Use</th>
                  <th className="px-4 py-3 text-[12px] font-medium text-on-surface-variant">Feature</th>
                  <th className="px-4 py-3 text-[12px] font-medium text-on-surface-variant">Type</th>
                  <th className="px-4 py-3 text-[12px] font-medium text-on-surface-variant text-right">Missing</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-subtle">
                {dataset.columns.map((col) => (
                  <tr
                    key={col.name}
                    className={col.selected ? 'bg-primary/5' : 'hover:bg-surface-elevated/50'}
                  >
                    <td className="px-4 py-2.5">
                      <input
                        type="checkbox"
                        checked={col.selected}
                        aria-label={`Select ${col.name}`}
                        onChange={() => onToggleColumn(col.name)}
                        className="rounded border-border-strong bg-surface-canvas text-primary focus:ring-primary"
                      />
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[12px] text-on-surface">
                      {col.name}
                      {col.isTarget && (
                        <span className="ml-2 text-[11px] font-body text-secondary">
                          (Ground Truth)
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[12px] text-secondary">
                      {col.type}
                    </td>
                    <td
                      className={`px-4 py-2.5 font-mono text-[12px] text-right tabular-nums ${
                        col.missingCount > 0 ? 'text-warning' : 'text-success'
                      }`}
                    >
                      {col.missingCount}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </article>
      </section>

      {/* Before and After Dataset Statistics */}
      <section className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">
              Before & After Preprocessing Summary
            </h2>
            <p className="text-[13px] text-on-surface-variant">
              Live comparison of dataset integrity and scaled feature distributions passed to clustering algorithms.
            </p>
          </div>
          <div className="flex items-center gap-3 font-mono text-[12px] tabular-nums">
            <span className="text-on-surface-variant">
              Raw: {processed.totalRawRows} rows · {processed.missingBefore} missing
            </span>
            <ArrowRight className="w-4 h-4 text-secondary" />
            <span className="text-secondary font-semibold">
              Clean: {processed.netRows} rows · 0 missing · {processed.outliersRemoved} outliers removed · {processed.encodedColumns.length} encoded features
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="flex flex-col gap-2">
            <h3 className="font-label text-[13px] font-semibold text-on-surface-variant">
              Before Scaling (Raw Feature Ranges)
            </h3>
            <div className="border border-border-subtle rounded-md overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead className="bg-surface-elevated border-b border-border-subtle">
                  <tr>
                    <th className="px-3 py-2 text-[12px] text-on-surface-variant">Feature</th>
                    <th className="px-3 py-2 text-[12px] text-on-surface-variant text-right">Mean</th>
                    <th className="px-3 py-2 text-[12px] text-on-surface-variant text-right">Std</th>
                    <th className="px-3 py-2 text-[12px] text-on-surface-variant text-right">Min / Max</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-subtle font-mono text-[12px] tabular-nums">
                  {processed.beforeStats.map((st) => (
                    <tr key={st.name}>
                      <td className="px-3 py-2 text-on-surface">{st.name}</td>
                      <td className="px-3 py-2 text-right text-on-surface-variant">
                        {st.mean !== null ? st.mean.toFixed(2) : 'N/A'}
                      </td>
                      <td className="px-3 py-2 text-right text-on-surface-variant">
                        {st.std !== null ? st.std.toFixed(2) : 'N/A'}
                      </td>
                      <td className="px-3 py-2 text-right text-on-surface-variant">
                        {st.min !== null && st.max !== null
                          ? `${st.min.toFixed(1)} .. ${st.max.toFixed(1)}`
                          : 'N/A'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="flex flex-col gap-2">
            <h3 className="font-label text-[13px] font-semibold text-secondary">
              After Preprocessing ({config.scalingMethod === 'standard' ? 'StandardScaler' : config.scalingMethod === 'minmax' ? 'MinMaxScaler' : 'Unscaled'})
            </h3>
            <div className="border border-border-subtle rounded-md overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead className="bg-surface-elevated border-b border-border-subtle">
                  <tr>
                    <th className="px-3 py-2 text-[12px] text-on-surface-variant">Feature</th>
                    <th className="px-3 py-2 text-[12px] text-on-surface-variant text-right">Mean</th>
                    <th className="px-3 py-2 text-[12px] text-on-surface-variant text-right">Std</th>
                    <th className="px-3 py-2 text-[12px] text-on-surface-variant text-right">Min / Max</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-subtle font-mono text-[12px] tabular-nums">
                  {processed.afterStats.map((st) => (
                    <tr key={st.name}>
                      <td className="px-3 py-2 text-on-surface">{st.name}</td>
                      <td className="px-3 py-2 text-right text-secondary">
                        {st.mean !== null ? st.mean.toFixed(2) : 'N/A'}
                      </td>
                      <td className="px-3 py-2 text-right text-on-surface">
                        {st.std !== null ? st.std.toFixed(2) : 'N/A'}
                      </td>
                      <td className="px-3 py-2 text-right text-on-surface-variant">
                        {st.min !== null && st.max !== null
                          ? `${st.min.toFixed(2)} .. ${st.max.toFixed(2)}`
                          : 'N/A'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
