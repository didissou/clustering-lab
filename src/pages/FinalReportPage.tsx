import React, { useMemo, useState } from 'react';
import { Award, Check, Download, FileSpreadsheet, Image as ImageIcon, Package, Sparkles } from 'lucide-react';
import {
  AlgorithmId,
  AlgorithmRunResult,
  AutoKBenchmarkResult,
  DatasetInfo,
  PreprocessingConfig,
  ProcessedDataset,
  SupervisedAlgorithmId,
  SupervisedModelResult,
  SupervisedSplitData,
  WorkspaceSettings,
} from '../types/clustering';
import {
  renderComparisonAndDistributionImage,
  renderMetricsVsKImage,
  renderPCAProjectionImage,
  renderSupervisedSummaryImage,
} from '../utils/reportCharts';
import { buildAndDownloadClusteringPdf } from '../utils/pdfReportBuilder';
import { recommendBestSupervisedModel } from '../utils/supervisedEngine';

interface FinalReportPageProps {
  dataset: DatasetInfo;
  preprocessing: PreprocessingConfig;
  processed: ProcessedDataset;
  results: Record<AlgorithmId, AlgorithmRunResult>;
  autoKResult: AutoKBenchmarkResult;
  supervisedSplit: SupervisedSplitData;
  supervisedResults: Record<SupervisedAlgorithmId, SupervisedModelResult>;
  activeVizAlgo: AlgorithmId;
  settings: WorkspaceSettings;
  onToast: (msg: string) => void;
}

export const FinalReportPage: React.FC<FinalReportPageProps> = ({
  dataset,
  preprocessing,
  processed,
  results,
  autoKResult,
  supervisedSplit,
  supervisedResults,
  activeVizAlgo,
  settings,
  onToast,
}) => {
  const resultList = Object.values(results);
  const prec = settings.precision;
  const rec = autoKResult.recommendation;
  const supRec = useMemo(() => recommendBestSupervisedModel(supervisedResults), [supervisedResults]);
  const supBestModel = supRec.best ?? supervisedResults.knn;

  const [vizMode, setVizMode] = useState<'recommended' | 'active' | AlgorithmId>('recommended');

  const bestSil = resultList
    .filter((r) => r.silhouette !== null)
    .sort((a, b) => (b.silhouette ?? -1) - (a.silhouette ?? -1))[0];
  const bestDB = resultList
    .filter((r) => r.daviesBouldin !== null)
    .sort((a, b) => (a.daviesBouldin ?? 999) - (b.daviesBouldin ?? 999))[0];
  const fastest = [...resultList].sort((a, b) => a.runtimeMs - b.runtimeMs)[0];

  const sortedAutoK = useMemo(
    () => [...autoKResult.byAlgorithm].sort((a, b) => (b.bestEntry.score ?? -1) - (a.bestEntry.score ?? -1)),
    [autoKResult.byAlgorithm]
  );

  // Resolve active visualization model (either Auto-Recommended Algorithm+K, current Visualizations selection, or custom algorithm)
  const resolvedVisualization = useMemo(() => {
    if (vizMode === 'recommended') {
      const baseRes = results[rec.algorithmId] ?? bestSil ?? resultList[0];
      const clusterCounts = new Map<number, number>();
      for (const lbl of rec.labels) {
        clusterCounts.set(lbl, (clusterCounts.get(lbl) ?? 0) + 1);
      }
      const recClusterSizes = Array.from(clusterCounts.entries())
        .sort((a, b) => a[0] - b[0])
        .map(([cluster, count]) => ({ cluster, count, avgSilhouette: rec.silhouette }));

      const synthResult: AlgorithmRunResult = {
        ...baseRes,
        labels: rec.labels,
        clusterCount: rec.clusterCount,
        silhouette: rec.silhouette,
        daviesBouldin: rec.daviesBouldin,
        calinskiHarabasz: rec.calinskiHarabasz,
        ari: rec.ari,
        nmi: rec.nmi,
        clusterSizes: recClusterSizes,
      };
      const label = `★ Best Model: ${rec.algorithmName}${rec.bestK !== null ? ` (K=${rec.bestK})` : ` (${rec.clusterCount} clusters)`}`;
      const showCentroids =
        rec.algorithmId === 'kmeans' ||
        rec.algorithmId === 'kmedoids' ||
        rec.algorithmId === 'gmm' ||
        rec.algorithmId === 'meanshift';
      return { model: synthResult, label, showCentroids };
    }

    const targetId: AlgorithmId = vizMode === 'active' ? activeVizAlgo : vizMode;
    const chosen = results[targetId] ?? bestSil ?? resultList[0];
    const label = `${chosen.name} (${chosen.clusterCount} clusters)`;
    const showCentroids =
      chosen.id === 'kmeans' ||
      chosen.id === 'kmedoids' ||
      chosen.id === 'gmm' ||
      chosen.id === 'meanshift';
    return { model: chosen, label, showCentroids };
  }, [vizMode, rec, results, bestSil, resultList, activeVizAlgo]);

  // Generate high-DPI PNG data URLs for live preview + PDF embedding
  const reportImages = useMemo(() => {
    const pcaImage = renderPCAProjectionImage(
      processed,
      resolvedVisualization.model.labels,
      resolvedVisualization.label,
      resolvedVisualization.showCentroids
    );
    const metricsVsKImage = renderMetricsVsKImage(autoKResult);
    const comparisonImage = renderComparisonAndDistributionImage(
      results,
      resolvedVisualization.model,
      resolvedVisualization.label
    );
    const supervisedImage = renderSupervisedSummaryImage(
      supervisedSplit,
      supervisedResults,
      supBestModel
    );
    return { pcaImage, metricsVsKImage, comparisonImage, supervisedImage };
  }, [processed, resolvedVisualization, autoKResult, results, supervisedSplit, supervisedResults, supBestModel]);

  const triggerDownload = (filename: string, content: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const handleDownloadZip = async (urlPath: string, filename: string) => {
    try {
      const res = await fetch(urlPath);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      onToast(`Downloaded ${filename}.`);
    } catch {
      onToast(`Unable to fetch ${filename}. Please retry.`);
    }
  };

  const handleExportCSV = () => {
    const bestKMap = new Map(autoKResult.byAlgorithm.map((s) => [s.algorithmId, s.bestK]));
    const headers = [
      'Algorithm',
      'Parameters',
      'Clusters',
      'OptimalK_2_to_10',
      'NoisePoints',
      'Silhouette',
      'DaviesBouldin',
      'CalinskiHarabasz',
      'ARI',
      'NMI',
      'RuntimeMs',
    ];
    const lines = [headers.join(',')];
    for (const r of resultList) {
      lines.push(
        [
          `"${r.name}"`,
          `"${r.paramsSummary}"`,
          r.clusterCount,
          bestKMap.get(r.id) ?? 'N/A',
          r.noiseCount,
          r.silhouette !== null ? r.silhouette.toFixed(prec) : 'N/A',
          r.daviesBouldin !== null ? r.daviesBouldin.toFixed(prec) : 'N/A',
          r.calinskiHarabasz !== null ? r.calinskiHarabasz : 'N/A',
          r.ari !== null ? r.ari.toFixed(prec) : 'N/A',
          r.nmi !== null ? r.nmi.toFixed(prec) : 'N/A',
          r.runtimeMs,
        ].join(',')
      );
    }
    triggerDownload('clustering_lab_metrics.csv', lines.join('\n'), 'text/csv;charset=utf-8;');
    onToast('Exported metrics matrix with optimal K values to clustering_lab_metrics.csv.');
  };

  const handleDownloadJSON = () => {
    const payload = {
      metadata: {
        title: 'TP N°4 – FD1 – Data Mining: Clustering Lab Report',
        department: settings.department,
        program: settings.program,
        author: settings.authorName,
        generatedAt: new Date().toISOString(),
      },
      dataset: {
        name: dataset.name,
        rawRows: processed.totalRawRows,
        netRows: processed.netRows,
        selectedFeatures: processed.selectedFeatures,
        groundTruthColumn: processed.groundTruthColumn,
      },
      preprocessing,
      autoKRecommendation: {
        algorithm: rec.algorithmName,
        bestK: rec.bestK,
        clusterCount: rec.clusterCount,
        compositeScore: rec.compositeScore,
        silhouette: rec.silhouette,
        daviesBouldin: rec.daviesBouldin,
        calinskiHarabasz: rec.calinskiHarabasz,
        explanation: rec.explanation,
      },
      optimalKPerAlgorithm: sortedAutoK.map((s) => ({
        algorithm: s.algorithmName,
        bestK: s.bestK,
        silhouette: s.bestEntry.silhouette,
        daviesBouldin: s.bestEntry.daviesBouldin,
        calinskiHarabasz: s.bestEntry.calinskiHarabasz,
        compositeScore: s.bestEntry.score,
      })),
      results: resultList.map((r) => ({
        id: r.id,
        name: r.name,
        params: r.paramsSummary,
        clusterCount: r.clusterCount,
        noiseCount: r.noiseCount,
        silhouette: r.silhouette,
        daviesBouldin: r.daviesBouldin,
        calinskiHarabasz: r.calinskiHarabasz,
        ari: r.ari,
        nmi: r.nmi,
        runtimeMs: r.runtimeMs,
        clusterSizes: r.clusterSizes,
      })),
      supervisedEvaluation: {
        targetColumn: supervisedSplit.targetColumn,
        taskType: supervisedSplit.taskType,
        testRatio: supervisedSplit.testRatio,
        cvFolds: supervisedSplit.cvFolds,
        bestModel: supBestModel.name,
        models: supRec.ranked.map((m) => ({
          id: m.id,
          name: m.name,
          accuracy: m.accuracy,
          precision: m.precision,
          recall: m.recall,
          f1Score: m.f1Score,
          rocAuc: m.rocAuc,
          mae: m.mae,
          mse: m.mse,
          rmse: m.rmse,
          r2Score: m.r2Score,
          cvMean: m.cvMean,
          runtimeMs: m.runtimeMs,
        })),
      },
    };
    triggerDownload(
      'clustering_lab_results.json',
      JSON.stringify(payload, null, 2),
      'application/json'
    );
    onToast('Downloaded clustering_lab_results.json.');
  };

  const handleDownloadPDF = () => {
    buildAndDownloadClusteringPdf({
      dataset,
      preprocessing,
      processed,
      results,
      autoKResult,
      supervisedSplit,
      supervisedResults,
      settings,
      activeModel: resolvedVisualization.model,
      activeModelLabel: resolvedVisualization.label,
      images: reportImages,
    });
    onToast('Downloaded TP4_Clustering_Report.pdf with Unsupervised & Supervised sections.');
  };

  return (
    <div className="flex flex-col gap-6 max-w-6xl w-full mx-auto print-surface">
      {/* Header & Export Actions */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="font-headline text-[24px] font-bold text-on-surface">
            Final Experiment Report
          </h1>
          <p className="text-[14px] text-on-surface-variant">
            Dynamic academic &amp; quantitative summary for {settings.courseModule} ({settings.department}) with embedded visualizations.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 no-print">
          <button
            type="button"
            onClick={handleExportCSV}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded bg-surface-elevated border border-border-strong text-on-surface font-label text-[12px] font-medium hover:bg-surface-hover transition-colors duration-150 whitespace-nowrap"
          >
            <FileSpreadsheet className="w-4 h-4" />
            <span>Export CSV</span>
          </button>
          <button
            type="button"
            onClick={handleDownloadJSON}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded bg-surface-elevated border border-border-strong text-on-surface font-label text-[12px] font-medium hover:bg-surface-hover transition-colors duration-150 whitespace-nowrap"
          >
            <Package className="w-4 h-4" />
            <span>Download Results</span>
          </button>
          <button
            type="button"
            onClick={() =>
              void handleDownloadZip(
                '/downloads/clustering_lab_python.zip',
                'clustering_lab_python.zip'
              )
            }
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded bg-primary/15 border border-primary/40 text-on-surface font-label text-[12px] font-semibold hover:bg-primary/25 transition-colors duration-150 whitespace-nowrap"
          >
            <Download className="w-4 h-4 text-primary" />
            <span>Python ZIP</span>
          </button>
          <button
            type="button"
            onClick={() =>
              void handleDownloadZip('/downloads/clustering_lab_full.zip', 'clustering_lab_full.zip')
            }
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded bg-primary text-on-primary font-label text-[12px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
          >
            <Download className="w-4 h-4" />
            <span>Full Project ZIP</span>
          </button>
          <button
            type="button"
            onClick={handleDownloadPDF}
            className="inline-flex items-center gap-2 px-4 py-2 rounded bg-secondary text-on-secondary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
          >
            <Download className="w-4 h-4" />
            <span>Download PDF Report</span>
          </button>
        </div>
      </div>

      {/* 1. Project Information & 2. Dataset Description */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-3">
          <h2 className="font-headline text-[16px] font-semibold text-on-surface">
            1. Project Information
          </h2>
          <dl className="grid grid-cols-2 gap-y-2.5 text-[13px]">
            <dt className="text-on-surface-variant">Course Module</dt>
            <dd className="text-on-surface font-medium">{settings.courseModule}</dd>
            <dt className="text-on-surface-variant">Department</dt>
            <dd className="text-on-surface font-medium">{settings.department}</dd>
            <dt className="text-on-surface-variant">Section</dt>
            <dd className="text-on-surface font-medium">{settings.program}</dd>
            <dt className="text-on-surface-variant">Student / Author</dt>
            <dd className="text-on-surface font-medium">{settings.authorName}</dd>
          </dl>
        </article>

        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-3">
          <h2 className="font-headline text-[16px] font-semibold text-on-surface">
            2. Dataset Description
          </h2>
          <dl className="grid grid-cols-2 gap-y-2.5 text-[13px]">
            <dt className="text-on-surface-variant">Source File</dt>
            <dd className="font-mono text-[12px] text-on-surface">{dataset.name}</dd>
            <dt className="text-on-surface-variant">Dimensions</dt>
            <dd className="font-mono text-[12px] text-on-surface tabular-nums">
              {processed.totalRawRows} rows × {dataset.columns.length} columns ({processed.netRows} clean)
            </dd>
            <dt className="text-on-surface-variant">Active Features</dt>
            <dd className="text-on-surface truncate" title={processed.encodedColumns.join(', ')}>
              {processed.encodedColumns.join(', ')}
            </dd>
            <dt className="text-on-surface-variant">Ground Truth</dt>
            <dd className="font-mono text-[12px] text-secondary">
              {processed.groundTruthColumn ?? 'None (Unsupervised)'}
            </dd>
          </dl>
        </article>
      </section>

      {/* 3. Preprocessing Summary & 4. Algorithms & Parameters */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-3">
          <h2 className="font-headline text-[16px] font-semibold text-on-surface">
            3. Preprocessing Summary
          </h2>
          <ul className="flex flex-col gap-2 text-[13px] text-on-surface-variant">
            <li className="flex items-center gap-2">
              <Check className="w-4 h-4 text-success shrink-0" />
              Missing values strategy: {preprocessing.missingStrategy} ({processed.missingImputed} cells handled)
            </li>
            <li className="flex items-center gap-2">
              <Check className="w-4 h-4 text-success shrink-0" />
              Scaling applied: {preprocessing.scalingMethod === 'standard' ? 'StandardScaler (μ=0, σ=1)' : preprocessing.scalingMethod === 'minmax' ? 'MinMaxScaler [0, 1]' : 'None'}
            </li>
            <li className="flex items-center gap-2">
              <Check className="w-4 h-4 text-success shrink-0" />
              Duplicate removal: {preprocessing.removeDuplicates ? `${processed.duplicatesRemoved} rows removed (${processed.netRows} net rows)` : 'Disabled'}
            </li>
            <li className="flex items-center gap-2">
              <Check className="w-4 h-4 text-success shrink-0" />
              Categorical encoding: {preprocessing.encodeCategorical ? 'Enabled' : 'Numeric features only'}
            </li>
          </ul>
        </article>

        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-3">
          <h2 className="font-headline text-[16px] font-semibold text-on-surface">
            4. Algorithms &amp; Active Configurations
          </h2>
          <ul className="flex flex-col gap-1.5 font-mono text-[12px] text-on-surface-variant">
            {resultList.map((r) => (
              <li key={r.id}>
                <span className="text-on-surface font-semibold">{r.name}:</span> {r.paramsSummary}
              </li>
            ))}
          </ul>
        </article>
      </section>

      {/* 5. Dynamic Best Performing Models (Algorithm + K) */}
      <section className="bg-surface-card border border-primary/35 rounded-lg p-6 flex flex-col gap-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Award className="w-5 h-5 text-primary" />
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">
              5. Dynamic Best Performing Models (Algorithm + Optimal K)
            </h2>
          </div>
          <span className="inline-flex items-center gap-1.5 text-[12px] font-mono text-secondary">
            <Sparkles className="w-3.5 h-3.5" />
            Auto-K Evaluation (K = 2..10)
          </span>
        </div>

        {/* Winning Combination Highlight */}
        <div className="p-4 rounded-lg bg-surface-canvas border border-primary/40 flex flex-col gap-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-headline text-[15px] font-bold text-on-surface">
              ★ Recommended Combination: {rec.algorithmName}
              {rec.bestK !== null ? ` (Optimal K = ${rec.bestK})` : ` (${rec.clusterCount} clusters)`}
            </span>
            <span className="font-mono text-[12px] font-semibold text-primary">
              Composite Score: {rec.compositeScore.toFixed(3)}
            </span>
          </div>
          <p className="text-[13px] text-on-surface-variant leading-relaxed">{rec.explanation}</p>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-1">
            <div className="px-3 py-2 rounded bg-surface-card border border-border-subtle">
              <span className="text-[11px] text-on-surface-variant block">Silhouette ↑</span>
              <span className="font-mono text-[14px] font-semibold text-secondary">
                {rec.silhouette !== null ? rec.silhouette.toFixed(prec) : 'N/A'}
              </span>
            </div>
            <div className="px-3 py-2 rounded bg-surface-card border border-border-subtle">
              <span className="text-[11px] text-on-surface-variant block">Davies-Bouldin ↓</span>
              <span className="font-mono text-[14px] font-semibold text-secondary">
                {rec.daviesBouldin !== null ? rec.daviesBouldin.toFixed(prec) : 'N/A'}
              </span>
            </div>
            <div className="px-3 py-2 rounded bg-surface-card border border-border-subtle">
              <span className="text-[11px] text-on-surface-variant block">Calinski-Harabasz ↑</span>
              <span className="font-mono text-[14px] font-semibold text-secondary">
                {rec.calinskiHarabasz !== null ? rec.calinskiHarabasz.toFixed(1) : 'N/A'}
              </span>
            </div>
            <div className="px-3 py-2 rounded bg-surface-card border border-border-subtle">
              <span className="text-[11px] text-on-surface-variant block">Fastest Model ↓</span>
              <span className="font-mono text-[14px] font-semibold text-success">
                {fastest ? `${fastest.shortLabel} (${fastest.runtimeMs} ms)` : 'N/A'}
              </span>
            </div>
          </div>
        </div>

        {/* Optimal K per Algorithm Table */}
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-border-subtle text-[11px] font-semibold text-on-surface-variant uppercase">
                <th className="py-2.5 px-3">Algorithm</th>
                <th className="py-2.5 px-3">Best K</th>
                <th className="py-2.5 px-3 text-right">Silhouette ↑</th>
                <th className="py-2.5 px-3 text-right">Davies-Bouldin ↓</th>
                <th className="py-2.5 px-3 text-right">Calinski-Harabasz ↑</th>
                <th className="py-2.5 px-3 text-right">Score ↑</th>
                <th className="py-2.5 px-3 text-right">Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border-subtle/60 text-[12px] font-mono">
              {sortedAutoK.map((row) => {
                const isWinner = row.algorithmId === rec.algorithmId;
                return (
                  <tr
                    key={row.algorithmId}
                    className={isWinner ? 'bg-primary/10 text-on-surface font-semibold' : 'text-on-surface-variant'}
                  >
                    <td className="py-2 px-3 font-sans text-on-surface">
                      {isWinner ? `★ ${row.algorithmName}` : row.algorithmName}
                    </td>
                    <td className="py-2 px-3 text-secondary font-semibold">K = {row.bestK}</td>
                    <td className="py-2 px-3 text-right">
                      {row.bestEntry.silhouette !== null ? row.bestEntry.silhouette.toFixed(prec) : 'N/A'}
                    </td>
                    <td className="py-2 px-3 text-right">
                      {row.bestEntry.daviesBouldin !== null ? row.bestEntry.daviesBouldin.toFixed(prec) : 'N/A'}
                    </td>
                    <td className="py-2 px-3 text-right">
                      {row.bestEntry.calinskiHarabasz !== null ? row.bestEntry.calinskiHarabasz.toFixed(1) : 'N/A'}
                    </td>
                    <td className="py-2 px-3 text-right text-primary">
                      {row.bestEntry.score !== null ? row.bestEntry.score.toFixed(3) : 'N/A'}
                    </td>
                    <td className="py-2 px-3 text-right">{row.runtimeMs} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Summary KPIs across active runs */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
          <div className="p-3.5 rounded bg-surface-canvas border border-border-subtle">
            <span className="font-label text-[11px] font-semibold text-on-surface-variant">Best Active Silhouette</span>
            <p className="font-mono text-[14px] font-semibold text-secondary tabular-nums mt-1">
              {bestSil?.silhouette !== null && bestSil?.silhouette !== undefined
                ? `${bestSil.silhouette.toFixed(prec)} (${bestSil.shortLabel})`
                : 'N/A'}
            </p>
          </div>
          <div className="p-3.5 rounded bg-surface-canvas border border-border-subtle">
            <span className="font-label text-[11px] font-semibold text-on-surface-variant">Best Active Davies-Bouldin</span>
            <p className="font-mono text-[14px] font-semibold text-secondary tabular-nums mt-1">
              {bestDB?.daviesBouldin !== null && bestDB?.daviesBouldin !== undefined
                ? `${bestDB.daviesBouldin.toFixed(prec)} (${bestDB.shortLabel})`
                : 'N/A'}
            </p>
          </div>
          <div className="p-3.5 rounded bg-surface-canvas border border-border-subtle">
            <span className="font-label text-[11px] font-semibold text-on-surface-variant">External ARI / NMI</span>
            <p className="font-mono text-[14px] font-semibold text-secondary tabular-nums mt-1">
              {bestSil?.ari !== null && bestSil?.nmi !== null && bestSil
                ? `${bestSil.ari.toFixed(prec)} / ${bestSil.nmi.toFixed(prec)}`
                : 'N/A'}
            </p>
          </div>
          <div className="p-3.5 rounded bg-surface-canvas border border-border-subtle">
            <span className="font-label text-[11px] font-semibold text-on-surface-variant">PCA Variance Retained</span>
            <p className="font-mono text-[14px] font-semibold text-success tabular-nums mt-1">
              {(processed.pcaVariance[0] + processed.pcaVariance[1]).toFixed(1)}%
            </p>
          </div>
        </div>
      </section>

      {/* 6. Embedded Visualizations Preview (Rendered & Included as Images in PDF) */}
      <section className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <ImageIcon className="w-5 h-5 text-secondary" />
            <div>
              <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                6. Embedded Report Visualizations (Included in PDF)
              </h2>
              <p className="text-[12px] text-on-surface-variant">
                High-resolution PNG figures generated from your live session state and embedded directly into the exported PDF.
              </p>
            </div>
          </div>

          <label className="flex items-center gap-2 bg-surface-elevated border border-border-subtle rounded px-3 py-1.5 no-print">
            <span className="font-label text-[11px] font-semibold text-on-surface-variant">PCA Figure Model</span>
            <select
              value={vizMode}
              onChange={(e) => setVizMode(e.target.value as 'recommended' | 'active' | AlgorithmId)}
              className="bg-transparent border-0 text-[12px] text-on-surface focus:outline-none"
            >
              <option value="recommended" className="bg-surface-card">
                ★ Best Recommended: {rec.algorithmName}{rec.bestK !== null ? ` (K=${rec.bestK})` : ''}
              </option>
              <option value="active" className="bg-surface-card">
                Current Visualization ({results[activeVizAlgo]?.shortLabel ?? activeVizAlgo})
              </option>
              {resultList.map((r) => (
                <option key={r.id} value={r.id} className="bg-surface-card">
                  {r.name} (K={r.clusterCount})
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="grid grid-cols-1 gap-5">
          <figure className="bg-white rounded-lg p-2 border border-border-subtle overflow-hidden">
            <img
              src={reportImages.pcaImage}
              alt="PCA 2D Cluster Projection"
              className="w-full h-auto rounded"
            />
            <figcaption className="text-[12px] text-slate-600 px-2 pt-2 pb-1">
              <strong>Figure 1:</strong> ACP / PCA 2D cluster projection for {resolvedVisualization.label}.
            </figcaption>
          </figure>

          <figure className="bg-white rounded-lg p-2 border border-border-subtle overflow-hidden">
            <img
              src={reportImages.metricsVsKImage}
              alt="Validation Metrics Across K=2..10"
              className="w-full h-auto rounded"
            />
            <figcaption className="text-[12px] text-slate-600 px-2 pt-2 pb-1">
              <strong>Figure 2:</strong> Validation metrics evolution across K = 2..10 highlighting Best K per algorithm and the global winner.
            </figcaption>
          </figure>

          <figure className="bg-white rounded-lg p-2 border border-border-subtle overflow-hidden">
            <img
              src={reportImages.comparisonImage}
              alt="Algorithm Silhouette Comparison and Cluster Distribution"
              className="w-full h-auto rounded"
            />
            <figcaption className="text-[12px] text-slate-600 px-2 pt-2 pb-1">
              <strong>Figure 3:</strong> Silhouette score comparison across all executed models and cluster size breakdown for {resolvedVisualization.label}.
            </figcaption>
          </figure>
        </div>
      </section>

      {/* 7. Independent Supervised Learning Section (KNN, C4.5, CART) */}
      <section className="bg-surface-card border border-secondary/35 rounded-lg p-6 flex flex-col gap-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <span className="font-mono text-[11px] font-semibold uppercase text-secondary">
              Category 2 · Supervised Learning Summary
            </span>
            <h2 className="font-headline text-[16px] font-semibold text-on-surface mt-0.5">
              7. Supervised Models Evaluation (KNN · C4.5 · CART)
            </h2>
          </div>
          <span className="font-mono text-[12px] text-secondary">
            Target: {supervisedSplit.targetColumn} ({supervisedSplit.taskType}) · {Math.round(supervisedSplit.testRatio * 100)}% test · {supervisedSplit.cvFolds}-Fold CV
          </span>
        </div>

        <div className="p-4 rounded-lg bg-surface-canvas border border-secondary/40 flex flex-col gap-1.5">
          <div className="font-headline text-[15px] font-bold text-on-surface">
            ★ Best Supervised Model: {supBestModel.name}
          </div>
          <p className="text-[13px] text-on-surface-variant">{supRec.explanation}</p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-border-subtle text-[11px] font-semibold text-on-surface-variant uppercase">
                <th className="py-2 px-3">Model</th>
                {supervisedSplit.taskType === 'classification' ? (
                  <>
                    <th className="py-2 px-3 text-right">Accuracy</th>
                    <th className="py-2 px-3 text-right">Precision</th>
                    <th className="py-2 px-3 text-right">Recall</th>
                    <th className="py-2 px-3 text-right">F1-Score</th>
                    <th className="py-2 px-3 text-right">ROC-AUC</th>
                    <th className="py-2 px-3 text-right">CV Mean</th>
                  </>
                ) : (
                  <>
                    <th className="py-2 px-3 text-right">MAE ↓</th>
                    <th className="py-2 px-3 text-right">MSE ↓</th>
                    <th className="py-2 px-3 text-right">RMSE ↓</th>
                    <th className="py-2 px-3 text-right">R² ↑</th>
                    <th className="py-2 px-3 text-right">CV R²</th>
                  </>
                )}
                <th className="py-2 px-3 text-right">Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border-subtle/60 text-[12px] font-mono">
              {supRec.ranked.map((m, idx) => (
                <tr key={m.id} className={idx === 0 ? 'bg-secondary/10 text-on-surface font-semibold' : 'text-on-surface-variant'}>
                  <td className="py-2 px-3 font-sans text-on-surface">{idx === 0 ? `★ ${m.name}` : m.name}</td>
                  {supervisedSplit.taskType === 'classification' ? (
                    <>
                      <td className="py-2 px-3 text-right">{m.accuracy !== null ? `${(m.accuracy * 100).toFixed(1)}%` : 'N/A'}</td>
                      <td className="py-2 px-3 text-right">{m.precision !== null ? `${(m.precision * 100).toFixed(1)}%` : 'N/A'}</td>
                      <td className="py-2 px-3 text-right">{m.recall !== null ? `${(m.recall * 100).toFixed(1)}%` : 'N/A'}</td>
                      <td className="py-2 px-3 text-right text-secondary">{m.f1Score !== null ? `${(m.f1Score * 100).toFixed(1)}%` : 'N/A'}</td>
                      <td className="py-2 px-3 text-right">{m.rocAuc !== null ? m.rocAuc.toFixed(prec) : 'N/A'}</td>
                      <td className="py-2 px-3 text-right">{m.cvMean !== null ? `${(m.cvMean * 100).toFixed(1)}%` : 'N/A'}</td>
                    </>
                  ) : (
                    <>
                      <td className="py-2 px-3 text-right">{m.mae !== null ? m.mae.toFixed(prec) : 'N/A'}</td>
                      <td className="py-2 px-3 text-right">{m.mse !== null ? m.mse.toFixed(prec) : 'N/A'}</td>
                      <td className="py-2 px-3 text-right">{m.rmse !== null ? m.rmse.toFixed(prec) : 'N/A'}</td>
                      <td className="py-2 px-3 text-right text-secondary">{m.r2Score !== null ? m.r2Score.toFixed(prec) : 'N/A'}</td>
                      <td className="py-2 px-3 text-right">{m.cvMean !== null ? m.cvMean.toFixed(prec) : 'N/A'}</td>
                    </>
                  )}
                  <td className="py-2 px-3 text-right">{m.runtimeMs} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <figure className="bg-white rounded-lg p-2 border border-border-subtle overflow-hidden">
          <img
            src={reportImages.supervisedImage}
            alt="Supervised Learning Comparison and Confusion Matrix"
            className="w-full h-auto rounded"
          />
          <figcaption className="text-[12px] text-slate-600 px-2 pt-2 pb-1">
            <strong>Figure 4:</strong> Supervised Learning evaluation comparison (KNN, C4.5, CART) and Best Model diagnostics ({supBestModel.shortLabel}).
          </figcaption>
        </figure>
      </section>

      {/* 8. Final Analysis & Conclusion */}
      <section className="bg-surface-card border border-primary/30 rounded-lg p-6 flex flex-col gap-3">
        <h2 className="font-headline text-[16px] font-semibold text-on-surface">
          8. Dynamic Interpretation &amp; Final Conclusion
        </h2>
        <p className="text-[14px] text-on-surface-variant text-pretty leading-relaxed">
          Across the {processed.netRows.toLocaleString()} preprocessed records of{' '}
          <strong className="text-on-surface">{dataset.name}</strong>, unsupervised Auto-K optimization (K = 2..10) identified{' '}
          <strong className="text-on-surface">
            {rec.algorithmName}
            {rec.bestK !== null ? ` (K = ${rec.bestK})` : ''}
          </strong>{' '}
          as the top clustering model with a composite score of{' '}
          <strong className="text-secondary">{rec.compositeScore.toFixed(3)}</strong>
          {rec.silhouette !== null ? ` (Silhouette = ${rec.silhouette.toFixed(prec)})` : ''} and{' '}
          {rec.daviesBouldin !== null ? `Davies-Bouldin = ${rec.daviesBouldin.toFixed(prec)}` : 'internal cohesion validated'}.{' '}
          <strong className="text-on-surface">DBSCAN</strong> explicitly isolated{' '}
          {results.dbscan?.noiseCount ?? 0} density outliers. Independently, supervised evaluation on target{' '}
          <strong className="text-on-surface">{supervisedSplit.targetColumn}</strong> ({supervisedSplit.taskType}) ranked{' '}
          <strong className="text-secondary">{supBestModel.name}</strong> first on the {Math.round(supervisedSplit.testRatio * 100)}% test split.
        </p>
      </section>
    </div>
  );
};
