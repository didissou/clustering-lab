import {
  AlgorithmId,
  AlgorithmRunResult,
  AutoKBenchmarkResult,
  ProcessedDataset,
  SupervisedAlgorithmId,
  SupervisedModelResult,
  SupervisedSplitData,
} from '../types/clustering';

export const REPORT_PALETTE = [
  '#8B5CF6',
  '#22D3EE',
  '#F59E0B',
  '#10B981',
  '#F472B6',
  '#60A5FA',
  '#A78BFA',
  '#34D399',
];

function createHiResCanvas(width: number, height: number, scale = 2) {
  const canvas = document.createElement('canvas');
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.scale(scale, scale);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, width, height);
  }
  return { canvas, ctx, width, height };
}

/**
 * Renders Figure 1: ACP / PCA 2D projection with cluster colors, counts, and optional centroids.
 */
export function renderPCAProjectionImage(
  processed: ProcessedDataset,
  labels: number[],
  modelTitle: string,
  showCentroids: boolean
): string {
  const W = 920;
  const H = 440;
  const { canvas, ctx } = createHiResCanvas(W, H, 2);
  if (!ctx) return '';

  const pts = processed.pcaPoints;
  // Frame & Title
  ctx.strokeStyle = '#E2E8F0';
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, W - 1, H - 1);

  ctx.fillStyle = '#0F172A';
  ctx.font = '700 16px Manrope, Inter, sans-serif';
  ctx.fillText(`Visualisation (projection ACP / PCA 2D) — ${modelTitle}`, 24, 30);

  ctx.fillStyle = '#64748B';
  ctx.font = '500 11px Inter, sans-serif';
  const totalVar = (processed.pcaVariance[0] + processed.pcaVariance[1]).toFixed(1);
  ctx.fillText(
    `Variance explained: ${totalVar}% (PC1 ${processed.pcaVariance[0]}% · PC2 ${processed.pcaVariance[1]}%)`,
    24,
    48
  );

  if (pts.length === 0) {
    ctx.fillStyle = '#64748B';
    ctx.font = '14px Inter, sans-serif';
    ctx.fillText('No PCA points available.', 24, H / 2);
    return canvas.toDataURL('image/png');
  }

  const plotL = 44;
  const plotR = W - 28;
  const plotT = 68;
  const plotB = H - 62;
  const plotW = plotR - plotL;
  const plotH = plotB - plotT;

  let minX = Infinity,
    maxX = -Infinity,
    minY = Infinity,
    maxY = -Infinity;
  for (let i = 0; i < pts.length; i++) {
    if (pts[i].x < minX) minX = pts[i].x;
    if (pts[i].x > maxX) maxX = pts[i].x;
    if (pts[i].y < minY) minY = pts[i].y;
    if (pts[i].y > maxY) maxY = pts[i].y;
  }
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;

  // Axis corner labels matching reference ACP 2D style
  ctx.fillStyle = '#64748B';
  ctx.font = '600 11px JetBrains Mono, monospace';
  ctx.fillText('PC2', 16, plotT + 8);
  ctx.fillText('PC1', plotR - 22, plotB + 14);

  // Subtle dashed center guides
  ctx.save();
  ctx.strokeStyle = '#E2E8F0';
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(plotL, plotT + plotH / 2);
  ctx.lineTo(plotR, plotT + plotH / 2);
  ctx.moveTo(plotL + plotW / 2, plotT);
  ctx.lineTo(plotL + plotW / 2, plotB);
  ctx.stroke();
  ctx.restore();

  const stride = Math.max(1, Math.floor(pts.length / 800));
  for (let i = 0; i < pts.length; i += stride) {
    const lbl = labels[i] ?? 0;
    const px = plotL + ((pts[i].x - minX) / spanX) * plotW;
    const py = plotB - ((pts[i].y - minY) / spanY) * plotH;
    ctx.beginPath();
    ctx.arc(px, py, 4.3, 0, Math.PI * 2);
    ctx.fillStyle = lbl < 0 ? '#F43F5E' : REPORT_PALETTE[lbl % REPORT_PALETTE.length];
    ctx.globalAlpha = 0.88;
    ctx.fill();
    ctx.globalAlpha = 1;
  }

  // Cluster counts & centroids
  const counts = new Map<number, number>();
  const sums = new Map<number, { x: number; y: number; n: number }>();
  for (let i = 0; i < pts.length; i++) {
    const lbl = labels[i] ?? 0;
    counts.set(lbl, (counts.get(lbl) ?? 0) + 1);
    if (lbl >= 0) {
      const acc = sums.get(lbl) ?? { x: 0, y: 0, n: 0 };
      acc.x += pts[i].x;
      acc.y += pts[i].y;
      acc.n += 1;
      sums.set(lbl, acc);
    }
  }

  const sortedClusters = Array.from(counts.keys()).sort((a, b) => a - b);

  if (showCentroids) {
    for (const c of sortedClusters) {
      if (c < 0) continue;
      const acc = sums.get(c);
      if (!acc || acc.n === 0) continue;
      const cx = plotL + ((acc.x / acc.n - minX) / spanX) * plotW;
      const cy = plotB - ((acc.y / acc.n - minY) / spanY) * plotH;
      ctx.beginPath();
      ctx.arc(cx, cy, 8.5, 0, Math.PI * 2);
      ctx.fillStyle = '#FFFFFF';
      ctx.fill();
      ctx.lineWidth = 2.6;
      ctx.strokeStyle = '#0F172A';
      ctx.stroke();
    }
  }

  // Bottom legend
  let lx = 24;
  const ly = H - 22;
  ctx.font = '500 11px Inter, sans-serif';
  for (const c of sortedClusters.slice(0, 8)) {
    const text = c < 0 ? `Noise (${counts.get(c)})` : `Cluster ${c} (${counts.get(c)})`;
    const color = c < 0 ? '#F43F5E' : REPORT_PALETTE[c % REPORT_PALETTE.length];
    ctx.beginPath();
    ctx.arc(lx + 5, ly - 4, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.fillStyle = '#1E293B';
    ctx.fillText(text, lx + 14, ly);
    lx += ctx.measureText(text).width + 26;
    if (lx > W - 160) break;
  }

  if (showCentroids) {
    ctx.beginPath();
    ctx.arc(lx + 5, ly - 4, 4.8, 0, Math.PI * 2);
    ctx.fillStyle = '#FFFFFF';
    ctx.fill();
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = '#0F172A';
    ctx.stroke();
    ctx.fillStyle = '#334155';
    ctx.fillText('white = centroids', lx + 14, ly);
  }

  return canvas.toDataURL('image/png');
}

/**
 * Renders Figure 2: Validation Metrics Across K = 2..10 (Silhouette ↑ and Davies-Bouldin ↓),
 * highlighting per-algorithm Best K and the globally recommended (Algorithm, Best K).
 */
export function renderMetricsVsKImage(autoK: AutoKBenchmarkResult): string {
  const W = 920;
  const H = 410;
  const { canvas, ctx } = createHiResCanvas(W, H, 2);
  if (!ctx) return '';

  ctx.strokeStyle = '#E2E8F0';
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, W - 1, H - 1);

  ctx.fillStyle = '#0F172A';
  ctx.font = '700 16px Manrope, Inter, sans-serif';
  ctx.fillText('Validation Metrics Evolution Across K = 2..10 (Auto-K Search)', 24, 30);

  const rec = autoK.recommendation;
  ctx.fillStyle = '#475569';
  ctx.font = '500 11px Inter, sans-serif';
  ctx.fillText(
    `Recommended Best Model: ${rec.algorithmName}${rec.bestK !== null ? ` (K = ${rec.bestK})` : ''} · Open circles = per-algorithm Best K · ★ = Global Winner`,
    24,
    48
  );

  const drawPanel = (
    metricKey: 'silhouette' | 'daviesBouldin',
    panelTitle: string,
    x0: number,
    y0: number,
    pw: number,
    ph: number
  ) => {
    const padL = 50;
    const padR = 16;
    const padT = 30;
    const padB = 34;
    const innerW = pw - padL - padR;
    const innerH = ph - padT - padB;

    ctx.fillStyle = '#F8FAFC';
    ctx.fillRect(x0, y0, pw, ph);
    ctx.strokeStyle = '#E2E8F0';
    ctx.strokeRect(x0, y0, pw, ph);

    ctx.fillStyle = '#0F172A';
    ctx.font = '700 12px Manrope, Inter, sans-serif';
    ctx.fillText(panelTitle, x0 + 12, y0 + 19);

    const vals: number[] = [];
    for (const algo of autoK.byAlgorithm) {
      for (const e of algo.entries) {
        const v = e[metricKey];
        if (v !== null && Number.isFinite(v)) vals.push(v);
      }
    }
    const minV = vals.length ? Math.min(...vals) : 0;
    const maxV = vals.length ? Math.max(...vals) : 1;
    const padV = (maxV - minV) * 0.14 || 0.1;
    const lo = metricKey === 'daviesBouldin' ? Math.max(0, minV - padV) : minV - padV;
    const hi = maxV + padV;
    const span = hi - lo || 1;
    const minK = autoK.kRange[0] ?? 2;
    const maxK = autoK.kRange[autoK.kRange.length - 1] ?? 10;
    const kSpan = Math.max(1, maxK - minK);

    // Gridlines
    ctx.font = '500 10px JetBrains Mono, monospace';
    for (let g = 0; g <= 4; g++) {
      const val = lo + (span * g) / 4;
      const py = y0 + padT + innerH - (g / 4) * innerH;
      ctx.strokeStyle = '#E2E8F0';
      ctx.beginPath();
      ctx.moveTo(x0 + padL, py);
      ctx.lineTo(x0 + padL + innerW, py);
      ctx.stroke();
      ctx.fillStyle = '#64748B';
      ctx.textAlign = 'right';
      ctx.fillText(val.toFixed(2), x0 + padL - 6, py + 3);
    }
    ctx.textAlign = 'center';
    for (const k of autoK.kRange) {
      const px = x0 + padL + ((k - minK) / kSpan) * innerW;
      ctx.fillStyle = '#64748B';
      ctx.fillText(`K=${k}`, px, y0 + padT + innerH + 16);
    }
    ctx.textAlign = 'left';

    // Algorithm lines
    autoK.byAlgorithm.forEach((algo, idx) => {
      const color = REPORT_PALETTE[idx % REPORT_PALETTE.length];
      const pts: Array<{ px: number; py: number; k: number }> = [];
      for (const e of algo.entries) {
        const v = e[metricKey];
        if (v === null || !Number.isFinite(v)) continue;
        pts.push({
          px: x0 + padL + ((e.k - minK) / kSpan) * innerW,
          py: y0 + padT + innerH - ((v - lo) / span) * innerH,
          k: e.k,
        });
      }
      if (pts.length === 0) return;

      ctx.strokeStyle = color;
      ctx.lineWidth = algo.algorithmId === rec.algorithmId ? 2.8 : 1.8;
      ctx.beginPath();
      pts.forEach((p, pi) => {
        if (pi === 0) ctx.moveTo(p.px, p.py);
        else ctx.lineTo(p.px, p.py);
      });
      ctx.stroke();

      for (const p of pts) {
        const isBestForAlgo = p.k === algo.bestK;
        const isGlobalWinner = algo.algorithmId === rec.algorithmId && p.k === rec.bestK;
        ctx.beginPath();
        ctx.arc(p.px, p.py, isGlobalWinner ? 6.5 : isBestForAlgo ? 5.2 : 3.2, 0, Math.PI * 2);
        ctx.fillStyle = isGlobalWinner ? '#F59E0B' : color;
        ctx.fill();
        if (isBestForAlgo) {
          ctx.lineWidth = 2;
          ctx.strokeStyle = isGlobalWinner ? '#0F172A' : '#FFFFFF';
          ctx.stroke();
        }
      }
    });

    // Global winner annotation
    const winnerSummary = autoK.byAlgorithm.find((a) => a.algorithmId === rec.algorithmId);
    const winnerEntry = winnerSummary?.entries.find((e) => e.k === rec.bestK);
    const winVal = winnerEntry?.[metricKey];
    if (winVal !== null && winVal !== undefined && rec.bestK !== null) {
      const wx = x0 + padL + ((rec.bestK - minK) / kSpan) * innerW;
      const wy = y0 + padT + innerH - ((winVal - lo) / span) * innerH;
      ctx.fillStyle = '#0F172A';
      ctx.font = '700 10px Inter, sans-serif';
      const label = `★ ${rec.shortLabel} K=${rec.bestK}`;
      ctx.fillText(label, Math.min(x0 + padL + innerW - 88, wx + 6), Math.max(y0 + padT + 12, wy - 8));
    }
  };

  drawPanel('silhouette', 'Silhouette Score vs K (Higher ↑ is Better)', 24, 66, 426, 286);
  drawPanel('daviesBouldin', 'Davies-Bouldin Index vs K (Lower ↓ is Better)', 470, 66, 426, 286);

  // Legend row
  let lx = 24;
  const ly = H - 22;
  ctx.font = '600 11px Inter, sans-serif';
  autoK.byAlgorithm.forEach((algo, idx) => {
    const color = REPORT_PALETTE[idx % REPORT_PALETTE.length];
    const txt = `${algo.shortLabel} (K*=${algo.bestK})`;
    ctx.fillStyle = color;
    ctx.fillRect(lx, ly - 8, 12, 4);
    ctx.fillStyle = '#1E293B';
    ctx.fillText(txt, lx + 16, ly);
    lx += ctx.measureText(txt).width + 28;
  });

  return canvas.toDataURL('image/png');
}

/**
 * Renders Figure 3: Executed Algorithms Silhouette Comparison + Winning Model Cluster Distribution.
 */
export function renderComparisonAndDistributionImage(
  results: Record<AlgorithmId, AlgorithmRunResult>,
  highlightResult: AlgorithmRunResult,
  highlightLabel: string
): string {
  const W = 920;
  const H = 370;
  const { canvas, ctx } = createHiResCanvas(W, H, 2);
  if (!ctx) return '';

  ctx.strokeStyle = '#E2E8F0';
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, W - 1, H - 1);

  ctx.fillStyle = '#0F172A';
  ctx.font = '700 16px Manrope, Inter, sans-serif';
  ctx.fillText('Algorithm Performance Comparison & Cluster Size Distribution', 24, 30);

  // Left Panel: Silhouette Bar Chart across all executed models
  const lx0 = 24;
  const ly0 = 52;
  const lW = 472;
  const lH = 294;
  ctx.fillStyle = '#F8FAFC';
  ctx.fillRect(lx0, ly0, lW, lH);
  ctx.strokeStyle = '#E2E8F0';
  ctx.strokeRect(lx0, ly0, lW, lH);
  ctx.fillStyle = '#0F172A';
  ctx.font = '700 12px Manrope, Inter, sans-serif';
  ctx.fillText('Silhouette Score by Algorithm (Higher ↑ is Better)', lx0 + 14, ly0 + 22);

  const items = Object.values(results);
  const maxSil = Math.max(0.1, ...items.map((r) => Math.max(0, r.silhouette ?? 0)));
  const rowStart = ly0 + 42;
  const rowGap = Math.min(28, Math.floor((lH - 56) / Math.max(1, items.length)));
  const barX = lx0 + 115;
  const barMaxW = lW - 185;

  items.forEach((r, idx) => {
    const ry = rowStart + idx * rowGap;
    const isWin = r.id === highlightResult.id;
    ctx.fillStyle = isWin ? '#4C1D95' : '#334155';
    ctx.font = isWin ? '700 11px Inter, sans-serif' : '500 11px Inter, sans-serif';
    ctx.fillText(`${r.shortLabel} (K=${r.clusterCount})`, lx0 + 12, ry + 12);

    const sil = r.silhouette;
    const ratio = sil !== null && sil > 0 ? sil / maxSil : 0;
    const bw = Math.max(2, ratio * barMaxW);
    ctx.fillStyle = isWin ? '#8B5CF6' : REPORT_PALETTE[idx % REPORT_PALETTE.length];
    ctx.fillRect(barX, ry + 2, bw, 14);

    ctx.fillStyle = '#0F172A';
    ctx.font = '600 10px JetBrains Mono, monospace';
    ctx.fillText(sil !== null ? sil.toFixed(3) : 'N/A', barX + bw + 8, ry + 13);
  });

  // Right Panel: Cluster Size Distribution of Winning/Active Model
  const rx0 = 514;
  const ry0 = 52;
  const rW = 382;
  const rH = 294;
  ctx.fillStyle = '#F8FAFC';
  ctx.fillRect(rx0, ry0, rW, rH);
  ctx.strokeStyle = '#E2E8F0';
  ctx.strokeRect(rx0, ry0, rW, rH);
  ctx.fillStyle = '#0F172A';
  ctx.font = '700 12px Manrope, Inter, sans-serif';
  ctx.fillText(`Cluster Distribution — ${highlightLabel}`, rx0 + 14, ry0 + 22);

  const sizes = highlightResult.clusterSizes.slice(0, 10);
  const maxCnt = Math.max(1, ...sizes.map((s) => s.count));
  const cPadL = 36;
  const cPadB = 40;
  const cPadT = 48;
  const cW = rW - cPadL - 20;
  const cH = rH - cPadT - cPadB;
  const slotW = cW / Math.max(1, sizes.length);
  const colW = Math.min(40, slotW * 0.66);

  sizes.forEach((s, idx) => {
    const cx = rx0 + cPadL + idx * slotW + (slotW - colW) / 2;
    const bh = (s.count / maxCnt) * cH;
    const cy = ry0 + cPadT + cH - bh;
    ctx.fillStyle = s.cluster < 0 ? '#F43F5E' : REPORT_PALETTE[s.cluster % REPORT_PALETTE.length];
    ctx.fillRect(cx, cy, colW, bh);

    ctx.fillStyle = '#0F172A';
    ctx.font = '600 10px JetBrains Mono, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(String(s.count), cx + colW / 2, cy - 5);
    ctx.fillStyle = '#475569';
    ctx.fillText(s.cluster < 0 ? 'Noise' : `C${s.cluster}`, cx + colW / 2, ry0 + cPadT + cH + 16);
  });
  ctx.textAlign = 'left';

  return canvas.toDataURL('image/png');
}

/**
 * Renders Figure 4: Independent Supervised Learning Comparison (KNN vs C4.5 vs CART)
 * + Best Model Confusion Matrix (Classification) or Predicted vs Actual scatter (Regression).
 */
export function renderSupervisedSummaryImage(
  split: SupervisedSplitData,
  results: Record<SupervisedAlgorithmId, SupervisedModelResult>,
  bestModel: SupervisedModelResult
): string {
  const W = 920;
  const H = 370;
  const { canvas, ctx } = createHiResCanvas(W, H, 2);
  if (!ctx) return '';

  ctx.strokeStyle = '#E2E8F0';
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, W - 1, H - 1);

  ctx.fillStyle = '#0F172A';
  ctx.font = '700 16px Manrope, Inter, sans-serif';
  ctx.fillText(
    `Supervised Learning Evaluation — Target: ${split.targetColumn} (${split.taskType.toUpperCase()})`,
    24,
    30
  );

  // Left Panel: Model Performance Bars
  const lx0 = 24;
  const ly0 = 52;
  const lW = 472;
  const lH = 294;
  ctx.fillStyle = '#F8FAFC';
  ctx.fillRect(lx0, ly0, lW, lH);
  ctx.strokeStyle = '#E2E8F0';
  ctx.strokeRect(lx0, ly0, lW, lH);

  const models = [results.knn, results.c45, results.cart];
  const supColors: Record<SupervisedAlgorithmId, string> = {
    knn: '#22D3EE',
    c45: '#8B5CF6',
    cart: '#10B981',
  };

  if (split.taskType === 'classification') {
    ctx.fillStyle = '#0F172A';
    ctx.font = '700 12px Manrope, Inter, sans-serif';
    ctx.fillText('Classification Accuracy & Macro F1-Score (KNN vs C4.5 vs CART)', lx0 + 14, ly0 + 22);

    models.forEach((m, idx) => {
      const ry = ly0 + 56 + idx * 72;
      const isBest = m.id === bestModel.id;
      ctx.fillStyle = isBest ? '#4C1D95' : '#1E293B';
      ctx.font = isBest ? '700 12px Inter, sans-serif' : '600 12px Inter, sans-serif';
      ctx.fillText(`${isBest ? '★ ' : ''}${m.name}`, lx0 + 16, ry);

      const acc = m.accuracy ?? 0;
      const f1 = m.f1Score ?? 0;
      const barW = lW - 140;

      // Accuracy bar
      ctx.fillStyle = '#E2E8F0';
      ctx.fillRect(lx0 + 16, ry + 10, barW, 12);
      ctx.fillStyle = supColors[m.id];
      ctx.fillRect(lx0 + 16, ry + 10, Math.max(4, acc * barW), 12);
      ctx.fillStyle = '#0F172A';
      ctx.font = '600 10px JetBrains Mono, monospace';
      ctx.fillText(`Acc ${(acc * 100).toFixed(1)}%`, lx0 + 24 + barW, ry + 20);

      // F1 bar
      ctx.fillStyle = '#E2E8F0';
      ctx.fillRect(lx0 + 16, ry + 28, barW, 12);
      ctx.fillStyle = '#6366F1';
      ctx.fillRect(lx0 + 16, ry + 28, Math.max(4, f1 * barW), 12);
      ctx.fillStyle = '#334155';
      ctx.fillText(`F1  ${(f1 * 100).toFixed(1)}%`, lx0 + 24 + barW, ry + 38);
    });
  } else {
    ctx.fillStyle = '#0F172A';
    ctx.font = '700 12px Manrope, Inter, sans-serif';
    ctx.fillText('Regression R² Score Comparison (CART vs KNN · C4.5 Classification-Only)', lx0 + 14, ly0 + 22);

    models.forEach((m, idx) => {
      const ry = ly0 + 62 + idx * 72;
      ctx.fillStyle = m.id === bestModel.id ? '#4C1D95' : '#1E293B';
      ctx.font = '600 12px Inter, sans-serif';
      ctx.fillText(`${m.id === bestModel.id ? '★ ' : ''}${m.name}`, lx0 + 16, ry);
      const r2 = m.r2Score !== null ? Math.max(0, Math.min(1, m.r2Score)) : 0;
      const barW = lW - 140;
      ctx.fillStyle = '#E2E8F0';
      ctx.fillRect(lx0 + 16, ry + 12, barW, 14);
      if (m.r2Score !== null) {
        ctx.fillStyle = supColors[m.id];
        ctx.fillRect(lx0 + 16, ry + 12, Math.max(4, r2 * barW), 14);
      }
      ctx.fillStyle = '#0F172A';
      ctx.font = '600 10px JetBrains Mono, monospace';
      ctx.fillText(
        m.r2Score !== null ? `R² ${m.r2Score.toFixed(3)}` : 'N/A (Cls)',
        lx0 + 24 + barW,
        ry + 23
      );
    });
  }

  // Right Panel: Best Model Confusion Matrix or Regression Fit
  const rx0 = 514;
  const ry0 = 52;
  const rW = 382;
  const rH = 294;
  ctx.fillStyle = '#F8FAFC';
  ctx.fillRect(rx0, ry0, rW, rH);
  ctx.strokeStyle = '#E2E8F0';
  ctx.strokeRect(rx0, ry0, rW, rH);

  ctx.fillStyle = '#0F172A';
  ctx.font = '700 12px Manrope, Inter, sans-serif';

  if (split.taskType === 'classification' && bestModel.confusionMatrix) {
    ctx.fillText(`Confusion Matrix — ★ ${bestModel.shortLabel}`, rx0 + 14, ry0 + 22);
    const cm = bestModel.confusionMatrix;
    const nCls = cm.length;
    const maxVal = Math.max(1, ...cm.flat());
    const gridLeft = rx0 + 78;
    const gridTop = ry0 + 58;
    const gridSize = Math.min(210, rW - 104);
    const cellW = gridSize / Math.max(1, nCls);
    const cellH = Math.min(48, (rH - 90) / Math.max(1, nCls));

    ctx.font = '600 10px JetBrains Mono, monospace';
    for (let r = 0; r < nCls; r++) {
      const lbl = bestModel.classLabels[r] ?? String(r);
      ctx.fillStyle = '#475569';
      ctx.textAlign = 'right';
      ctx.fillText(lbl.slice(0, 8), gridLeft - 8, gridTop + r * cellH + cellH / 2 + 4);
      ctx.textAlign = 'center';
      ctx.fillText(lbl.slice(0, 8), gridLeft + r * cellW + cellW / 2, gridTop - 8);

      for (let c = 0; c < nCls; c++) {
        const val = cm[r][c] ?? 0;
        const alpha = 0.14 + (val / maxVal) * 0.72;
        ctx.fillStyle =
          r === c
            ? `rgba(139, 92, 246, ${alpha.toFixed(2)})`
            : `rgba(244, 63, 94, ${(alpha * 0.55).toFixed(2)})`;
        ctx.fillRect(gridLeft + c * cellW, gridTop + r * cellH, cellW - 2, cellH - 2);
        ctx.fillStyle = alpha > 0.52 && r === c ? '#FFFFFF' : '#0F172A';
        ctx.font = '700 11px JetBrains Mono, monospace';
        ctx.fillText(String(val), gridLeft + c * cellW + cellW / 2, gridTop + r * cellH + cellH / 2 + 4);
      }
    }
    ctx.textAlign = 'left';
  } else {
    ctx.fillText(`Predicted vs Actual — ★ ${bestModel.shortLabel}`, rx0 + 14, ry0 + 22);
    const pts = bestModel.regressionPoints;
    if (pts.length > 0) {
      const vals = pts.flatMap((p) => [p.actual, p.predicted]);
      const lo = Math.min(...vals);
      const hi = Math.max(...vals);
      const span = hi - lo || 1;
      const pL = rx0 + 44;
      const pT = ry0 + 42;
      const pW = rW - 68;
      const pH = rH - 80;
      ctx.strokeStyle = '#F59E0B';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(pL, pT + pH);
      ctx.lineTo(pL + pW, pT);
      ctx.stroke();
      ctx.setLineDash([]);
      for (const pt of pts) {
        const x = pL + ((pt.actual - lo) / span) * pW;
        const y = pT + pH - ((pt.predicted - lo) / span) * pH;
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fillStyle = supColors[bestModel.id];
        ctx.fill();
      }
    }
  }

  return canvas.toDataURL('image/png');
}
