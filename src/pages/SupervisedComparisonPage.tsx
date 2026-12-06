import React, { useMemo, useState } from 'react';
import { FileText, Info, Play, Trophy } from 'lucide-react';
import {
  PageId,
  SupervisedAlgorithmId,
  SupervisedModelResult,
  SupervisedSplitData,
  WorkspaceSettings,
} from '../types/clustering';
import { recommendBestSupervisedModel } from '../utils/supervisedEngine';

interface SupervisedComparisonPageProps {
  split: SupervisedSplitData;
  results: Record<SupervisedAlgorithmId, SupervisedModelResult>;
  settings: WorkspaceSettings;
  onRunAll: () => void;
  onNavigate: (page: PageId) => void;
}

const SUP_COLORS: Record<SupervisedAlgorithmId, string> = {
  knn: '#22D3EE',
  c45: '#8B5CF6',
  cart: '#10B981',
};

export const SupervisedComparisonPage: React.FC<SupervisedComparisonPageProps> = ({
  split,
  results,
  settings,
  onRunAll,
  onNavigate,
}) => {
  const prec = settings.precision;
  const rows = useMemo(() => [results.knn, results.c45, results.cart], [results]);
  const { best, ranked, explanation } = useMemo(
    () => recommendBestSupervisedModel(results),
    [results]
  );

  const [reportTab, setReportTab] = useState<SupervisedAlgorithmId>('c45');
  const isClassification = split.taskType === 'classification';

  const bestAcc = isClassification
    ? Math.max(...rows.map((r) => r.accuracy ?? -1))
    : null;
  const bestF1 = isClassification
    ? Math.max(...rows.map((r) => r.f1Score ?? -1))
    : null;
  const bestR2 = !isClassification
    ? Math.max(...rows.filter((r) => r.r2Score !== null).map((r) => r.r2Score!))
    : null;
  const bestRmse = !isClassification
    ? Math.min(...rows.filter((r) => r.rmse !== null).map((r) => r.rmse!))
    : null;

  const pct = (v: number | null) => (v === null ? 'N/A' : `${(v * 100).toFixed(1)}%`);

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-secondary">
            Category 2 · Supervised Learning Only
          </span>
          <h1 className="font-headline text-[24px] font-bold text-on-surface mt-0.5">
            Supervised Comparison (KNN vs C4.5 vs CART)
          </h1>
          <p className="text-[14px] text-on-surface-variant">
            Fair comparison on the exact same {split.trainSize}/{split.testSize} train-test split ({Math.round(split.testRatio * 100)}% test, {split.cvFolds}-Fold CV) targeting{' '}
            <span className="font-mono text-on-surface">{split.targetColumn}</span>.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={onRunAll}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded bg-secondary text-on-secondary font-label text-[13px] font-semibold hover:opacity-90 whitespace-nowrap"
          >
            <Play className="w-4 h-4" />
            <span>Re-evaluate All 3</span>
          </button>
          <button
            type="button"
            onClick={() => onNavigate('final-report')}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded bg-primary text-on-primary font-label text-[13px] font-semibold hover:opacity-90 whitespace-nowrap"
          >
            <FileText className="w-4 h-4" />
            <span>Report</span>
          </button>
        </div>
      </div>

      {/* Best Supervised Model Recommendation Card */}
      {best && (
        <section className="bg-surface-card border border-secondary/40 rounded-lg p-6 flex flex-col gap-3">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div className="flex items-start gap-4">
              <div className="w-12 h-12 rounded-lg bg-secondary/15 text-secondary flex items-center justify-center shrink-0">
                <Trophy className="w-6 h-6" />
              </div>
              <div>
                <span className="font-mono text-[12px] font-semibold text-secondary">
                  Best Supervised Model ({isClassification ? 'Classification' : 'Regression'})
                </span>
                <h2 className="font-headline text-[20px] font-semibold text-on-surface mt-0.5">
                  ★ {best.name}
                </h2>
                <p className="font-mono text-[13px] text-on-surface-variant mt-0.5 tabular-nums">
                  {isClassification
                    ? `Accuracy: ${pct(best.accuracy)} · F1-Score: ${pct(best.f1Score)} · Precision: ${pct(best.precision)} · Recall: ${pct(best.recall)} · ROC-AUC: ${best.rocAuc !== null ? best.rocAuc.toFixed(prec) : 'N/A'}`
                    : `R² Score: ${best.r2Score?.toFixed(prec)} · RMSE: ${best.rmse?.toFixed(prec)} · MAE: ${best.mae?.toFixed(prec)}`}
                </p>
              </div>
            </div>

            <div className="text-left md:text-right shrink-0">
              <span className="block font-label text-[11px] font-semibold text-on-surface-variant">
                {split.cvFolds}-Fold CV Score
              </span>
              <span className="font-headline text-[24px] font-bold text-secondary tabular-nums">
                {best.cvMean !== null
                  ? isClassification
                    ? `${(best.cvMean * 100).toFixed(1)}%`
                    : best.cvMean.toFixed(prec)
                  : 'N/A'}
              </span>
            </div>
          </div>
          <p className="text-[13px] text-on-surface-variant border-t border-border-subtle pt-3">
            <strong className="text-on-surface">Evaluation Summary:</strong> {explanation}
          </p>
        </section>
      )}

      <section className="bg-surface-card border border-border-subtle rounded-lg px-5 py-3.5 flex items-start gap-3 text-[13px] text-on-surface-variant">
        <Info className="w-4 h-4 text-secondary shrink-0 mt-0.5" />
        <p>
          <strong className="text-on-surface">Strict Supervised Isolation:</strong> This benchmark evaluates only supervised models ({isClassification ? 'Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix' : 'MAE, MSE, RMSE, R² Score'}) on identical train/test partitions. Unsupervised clustering algorithms are compared separately on the Unsupervised Comparison page.
        </p>
      </section>

      {/* Quantitative Supervised Comparison Table */}
      <section className="bg-surface-card border border-border-subtle rounded-lg overflow-x-auto">
        {isClassification ? (
          <table className="w-full text-left border-collapse">
            <thead className="bg-surface-elevated border-b border-border-subtle">
              <tr>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">Algorithm</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">Accuracy ↑</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">Precision ↑</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">Recall ↑</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-secondary">F1-Score ↑</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">ROC-AUC ↑</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">{split.cvFolds}-Fold CV</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">Time ↓</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border-subtle font-mono text-[12px] tabular-nums">
              {ranked.map((r) => {
                const isBest = r.id === best?.id;
                return (
                  <tr key={r.id} className={isBest ? 'bg-primary/10' : 'hover:bg-surface-elevated/50'}>
                    <td className="px-4 py-3.5 font-body text-[14px] font-semibold text-on-surface">
                      {isBest ? `★ ${r.name}` : r.name}
                    </td>
                    <td className={`px-4 py-3.5 ${r.accuracy === bestAcc ? 'text-secondary font-bold' : ''}`}>
                      {pct(r.accuracy)}
                    </td>
                    <td className="px-4 py-3.5">{pct(r.precision)}</td>
                    <td className="px-4 py-3.5">{pct(r.recall)}</td>
                    <td className={`px-4 py-3.5 ${r.f1Score === bestF1 ? 'text-secondary font-bold' : ''}`}>
                      {pct(r.f1Score)}
                    </td>
                    <td className="px-4 py-3.5">{r.rocAuc !== null ? r.rocAuc.toFixed(prec) : 'N/A'}</td>
                    <td className="px-4 py-3.5">
                      {r.cvMean !== null ? `${(r.cvMean * 100).toFixed(1)}%` : 'N/A'}
                    </td>
                    <td className="px-4 py-3.5 text-on-surface-variant">{r.runtimeMs} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        ) : (
          <table className="w-full text-left border-collapse">
            <thead className="bg-surface-elevated border-b border-border-subtle">
              <tr>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">Algorithm</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">MAE ↓</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">MSE ↓</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">RMSE ↓</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-secondary">R² Score ↑</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">{split.cvFolds}-Fold CV R²</th>
                <th className="px-4 py-3.5 font-label text-[12px] font-medium text-on-surface-variant">Time ↓</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border-subtle font-mono text-[12px] tabular-nums">
              {rows.map((r) => {
                const isBest = r.id === best?.id;
                return (
                  <tr key={r.id} className={isBest ? 'bg-primary/10' : 'hover:bg-surface-elevated/50'}>
                    <td className="px-4 py-3.5 font-body text-[14px] font-semibold text-on-surface">
                      {isBest ? `★ ${r.name}` : r.name}
                    </td>
                    <td className="px-4 py-3.5">{r.mae !== null ? r.mae.toFixed(prec) : 'N/A (Cls only)'}</td>
                    <td className="px-4 py-3.5">{r.mse !== null ? r.mse.toFixed(prec) : 'N/A'}</td>
                    <td className={`px-4 py-3.5 ${r.rmse !== null && r.rmse === bestRmse ? 'text-secondary font-bold' : ''}`}>
                      {r.rmse !== null ? r.rmse.toFixed(prec) : 'N/A'}
                    </td>
                    <td className={`px-4 py-3.5 ${r.r2Score !== null && r.r2Score === bestR2 ? 'text-secondary font-bold' : ''}`}>
                      {r.r2Score !== null ? r.r2Score.toFixed(prec) : 'N/A'}
                    </td>
                    <td className="px-4 py-3.5">{r.cvMean !== null ? r.cvMean.toFixed(prec) : 'N/A'}</td>
                    <td className="px-4 py-3.5 text-on-surface-variant">{r.runtimeMs} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </section>

      {/* Comparison Charts: Bar Profile + ROC Curves (or Regression Fit) */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4 h-full">
          <header>
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">
              {isClassification ? 'Accuracy, F1-Score & ROC-AUC Comparison' : 'Regression Error & R² Comparison'}
            </h2>
            <p className="text-[13px] text-on-surface-variant">
              Side-by-side performance across KNN, C4.5, and CART on the shared test partition
            </p>
          </header>
          <div className="bg-surface-canvas border border-border-subtle rounded-md p-4 flex-1 flex flex-col justify-center gap-4">
            {rows.map((r) => {
              const score = isClassification
                ? Math.max(0, Math.min(1, r.f1Score ?? 0))
                : Math.max(0, Math.min(1, r.r2Score ?? 0));
              return (
                <div key={r.id} className="flex flex-col gap-1.5">
                  <div className="flex justify-between text-[13px]">
                    <span className="font-semibold text-on-surface">{r.name}</span>
                    <span className="font-mono text-secondary tabular-nums">
                      {isClassification
                        ? r.f1Score !== null
                          ? `F1: ${(r.f1Score * 100).toFixed(1)}% · Acc: ${pct(r.accuracy)}`
                          : 'N/A'
                        : r.r2Score !== null
                          ? `R²: ${r.r2Score.toFixed(prec)} · RMSE: ${r.rmse?.toFixed(prec)}`
                          : 'Classification only'}
                    </span>
                  </div>
                  <div className="w-full h-3 rounded-full bg-surface-elevated overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{
                        width: `${Math.max(4, score * 100)}%`,
                        backgroundColor: SUP_COLORS[r.id],
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </article>

        <article className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4 h-full">
          <header>
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">
              {isClassification ? 'Macro ROC Curves (KNN vs C4.5 vs CART)' : 'Predicted vs Actual (Best Regressor)'}
            </h2>
            <p className="text-[13px] text-on-surface-variant">
              {isClassification
                ? 'One-vs-Rest class discrimination curves across threshold cutoffs'
                : `Scatter alignment for ${best?.name ?? 'CART Regressor'}`}
            </p>
          </header>
          <div className="bg-surface-canvas border border-border-subtle rounded-md p-4 flex-1 flex flex-col items-center justify-center gap-2">
            {isClassification ? (
              <>
                <svg viewBox="0 0 320 210" className="w-full h-52" role="img" aria-label="ROC Curves comparison">
                  <line x1="40" y1="20" x2="40" y2="180" stroke="var(--chart-grid)" />
                  <line x1="40" y1="180" x2="290" y2="180" stroke="var(--chart-grid)" />
                  <line x1="40" y1="180" x2="290" y2="20" stroke="#64748B" strokeDasharray="4 4" />
                  {rows.map((r) => {
                    const curve = r.rocCurves[0];
                    if (!curve) return null;
                    const pts = curve.points
                      .map((p) => `${(40 + p.fpr * 250).toFixed(1)},${(180 - p.tpr * 160).toFixed(1)}`)
                      .join(' ');
                    return (
                      <polyline
                        key={r.id}
                        fill="none"
                        stroke={SUP_COLORS[r.id]}
                        strokeWidth="2.4"
                        points={pts}
                      />
                    );
                  })}
                  <text x="150" y="198" fill="var(--chart-text)" fontSize="10" fontFamily="JetBrains Mono">
                    False Positive Rate
                  </text>
                  <text x="8" y="25" fill="var(--chart-text)" fontSize="10" fontFamily="JetBrains Mono">
                    TPR
                  </text>
                </svg>
                <div className="flex flex-wrap gap-4 text-[12px] font-mono">
                  {rows.map((r) => (
                    <span key={r.id} className="inline-flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: SUP_COLORS[r.id] }} />
                      <span>
                        {r.shortLabel} (AUC={r.rocAuc !== null ? r.rocAuc.toFixed(3) : 'N/A'})
                      </span>
                    </span>
                  ))}
                </div>
              </>
            ) : (
              <svg viewBox="0 0 320 210" className="w-full h-52" role="img" aria-label="Predicted vs Actual Regression Fit">
                <line x1="40" y1="20" x2="40" y2="180" stroke="var(--chart-grid)" />
                <line x1="40" y1="180" x2="290" y2="180" stroke="var(--chart-grid)" />
                <line x1="40" y1="180" x2="290" y2="20" stroke="#F43F5E" strokeDasharray="4 4" />
                {(() => {
                  const pts = best?.regressionPoints ?? [];
                  if (pts.length === 0) return null;
                  const vals = pts.flatMap((p) => [p.actual, p.predicted]);
                  const minV = Math.min(...vals);
                  const maxV = Math.max(...vals);
                  const span = maxV - minV || 1;
                  return pts.slice(0, 180).map((p, idx) => (
                    <circle
                      key={idx}
                      cx={40 + ((p.actual - minV) / span) * 250}
                      cy={180 - ((p.predicted - minV) / span) * 160}
                      r={3.5}
                      fill="#10B981"
                      opacity={0.85}
                    />
                  ));
                })()}
                <text x="145" y="198" fill="var(--chart-text)" fontSize="10" fontFamily="JetBrains Mono">
                  Actual Target
                </text>
                <text x="8" y="24" fill="var(--chart-text)" fontSize="10" fontFamily="JetBrains Mono">
                  Pred
                </text>
              </svg>
            )}
          </div>
        </article>
      </section>

      {/* Side-by-Side Confusion Matrices + Classification Reports */}
      {isClassification && (
        <>
          <section className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {rows.map((r) => (
              <article key={r.id} className="bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col gap-3">
                <header className="flex items-center justify-between">
                  <h3 className="font-headline text-[15px] font-semibold text-on-surface">
                    {r.shortLabel} Confusion Matrix
                  </h3>
                  <span className="font-mono text-[12px] text-secondary">{pct(r.accuracy)}</span>
                </header>
                {r.confusionMatrix && (
                  <div className="overflow-x-auto bg-surface-canvas border border-border-subtle rounded p-2">
                    <table className="w-full text-center font-mono text-[11px] border-collapse">
                      <thead>
                        <tr>
                          <th className="p-1 text-left text-on-surface-variant">A \ P</th>
                          {r.classLabels.map((lbl) => (
                            <th key={lbl} className="p-1 text-secondary truncate max-w-[60px]">
                              {lbl.slice(0, 8)}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {r.confusionMatrix.map((row, ri) => {
                          const rMax = Math.max(1, ...row);
                          return (
                            <tr key={ri} className="border-t border-border-subtle/50">
                              <td className="p-1 text-left font-semibold text-on-surface">
                                {(r.classLabels[ri] ?? `C${ri}`).slice(0, 8)}
                              </td>
                              {row.map((cell, ci) => (
                                <td
                                  key={ci}
                                  className="p-1.5 font-bold"
                                  style={{
                                    backgroundColor:
                                      ri === ci
                                        ? `rgba(16, 185, 129, ${Math.min(0.45, 0.08 + (cell / rMax) * 0.37)})`
                                        : cell > 0
                                          ? `rgba(244, 63, 94, ${Math.min(0.45, 0.08 + (cell / rMax) * 0.37)})`
                                          : 'transparent',
                                  }}
                                >
                                  {cell}
                                </td>
                              ))}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </article>
            ))}
          </section>

          <section className="bg-surface-card border border-border-subtle rounded-lg p-5 flex flex-col gap-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                Classification Report Details ({results[reportTab].name})
              </h2>
              <div className="flex gap-2">
                {(['knn', 'c45', 'cart'] as SupervisedAlgorithmId[]).map((id) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setReportTab(id)}
                    className={`px-3 py-1.5 rounded text-[12px] font-label font-semibold ${
                      reportTab === id
                        ? 'bg-primary text-on-primary'
                        : 'bg-surface-elevated border border-border-subtle text-on-surface-variant'
                    }`}
                  >
                    {results[id].shortLabel}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto border border-border-subtle rounded-md bg-surface-canvas">
              <table className="w-full text-left font-mono text-[12px] border-collapse tabular-nums">
                <thead className="bg-surface-elevated border-b border-border-subtle">
                  <tr>
                    <th className="px-4 py-2.5 text-on-surface-variant">Class</th>
                    <th className="px-4 py-2.5 text-right text-on-surface-variant">Precision</th>
                    <th className="px-4 py-2.5 text-right text-on-surface-variant">Recall</th>
                    <th className="px-4 py-2.5 text-right text-on-surface-variant">F1-Score</th>
                    <th className="px-4 py-2.5 text-right text-on-surface-variant">Support</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-subtle/60">
                  {results[reportTab].classificationReport.map((cr) => (
                    <tr key={cr.label}>
                      <td className="px-4 py-2.5 font-sans font-semibold text-on-surface">{cr.label}</td>
                      <td className="px-4 py-2.5 text-right">{(cr.precision * 100).toFixed(1)}%</td>
                      <td className="px-4 py-2.5 text-right">{(cr.recall * 100).toFixed(1)}%</td>
                      <td className="px-4 py-2.5 text-right text-secondary font-semibold">
                        {(cr.f1Score * 100).toFixed(1)}%
                      </td>
                      <td className="px-4 py-2.5 text-right text-on-surface-variant">{cr.support}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
};
