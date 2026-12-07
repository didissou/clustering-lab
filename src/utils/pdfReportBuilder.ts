import { jsPDF } from 'jspdf';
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
import { recommendBestSupervisedModel } from './supervisedEngine';

export interface PdfReportInput {
  dataset: DatasetInfo;
  preprocessing: PreprocessingConfig;
  processed: ProcessedDataset;
  results: Record<AlgorithmId, AlgorithmRunResult>;
  autoKResult: AutoKBenchmarkResult;
  supervisedSplit?: SupervisedSplitData;
  supervisedResults?: Record<SupervisedAlgorithmId, SupervisedModelResult>;
  settings: WorkspaceSettings;
  activeModel: AlgorithmRunResult;
  activeModelLabel: string;
  images: {
    pcaImage: string;
    metricsVsKImage: string;
    comparisonImage: string;
    supervisedImage?: string;
  };
}

export function buildAndDownloadClusteringPdf(input: PdfReportInput): void {
  const {
    dataset,
    preprocessing,
    processed,
    results,
    autoKResult,
    settings,
    activeModelLabel,
    images,
  } = input;

  const doc = new jsPDF({ orientation: 'portrait', unit: 'pt', format: 'a4' });
  const pageW = doc.internal.pageSize.getWidth();
  const pageH = doc.internal.pageSize.getHeight();
  const margin = 38;
  const contentW = pageW - margin * 2;
  const prec = settings.precision;
  const rec = autoKResult.recommendation;
  const resultList = Object.values(results);

  let y = 40;

  const ensureSpace = (needed: number) => {
    if (y + needed > pageH - 44) {
      doc.addPage();
      y = 42;
    }
  };

  const sectionHeading = (title: string) => {
    ensureSpace(34);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(12);
    doc.setTextColor(76, 29, 149);
    doc.text(title, margin, y);
    y += 5;
    doc.setDrawColor(203, 213, 225);
    doc.setLineWidth(0.7);
    doc.line(margin, y, pageW - margin, y);
    y += 14;
    doc.setTextColor(15, 23, 42);
  };

  const drawSimpleTable = (
    headers: string[],
    rows: string[][],
    colWidths: number[],
    highlightRowIdx: number | null = null
  ) => {
    const rowH = 19;
    ensureSpace(rowH * Math.min(rows.length + 1, 4));

    const drawHeader = () => {
      doc.setFillColor(30, 41, 59);
      doc.rect(margin, y, contentW, rowH, 'F');
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(8.2);
      doc.setTextColor(255, 255, 255);
      let x = margin + 5;
      headers.forEach((h, i) => {
        doc.text(h, x, y + 13);
        x += colWidths[i];
      });
      y += rowH;
    };

    drawHeader();

    rows.forEach((row, rIdx) => {
      if (y + rowH > pageH - 44) {
        doc.addPage();
        y = 42;
        drawHeader();
      }
      const isHighlight = highlightRowIdx === rIdx;
      if (isHighlight) {
        doc.setFillColor(237, 233, 254);
        doc.rect(margin, y, contentW, rowH, 'F');
      } else if (rIdx % 2 === 1) {
        doc.setFillColor(248, 250, 252);
        doc.rect(margin, y, contentW, rowH, 'F');
      }
      doc.setDrawColor(226, 232, 240);
      doc.rect(margin, y, contentW, rowH, 'S');
      doc.setFont('helvetica', isHighlight ? 'bold' : 'normal');
      doc.setFontSize(8.2);
      doc.setTextColor(isHighlight ? 76 : 15, isHighlight ? 29 : 23, isHighlight ? 149 : 42);

      let x = margin + 5;
      row.forEach((cell, i) => {
        const clipped = cell.length > 26 && i === 0 ? `${cell.slice(0, 24)}..` : cell;
        doc.text(clipped, x, y + 13);
        x += colWidths[i];
      });
      y += rowH;
    });

    y += 10;
  };

  // Top Banner
  doc.setFillColor(15, 23, 42);
  doc.roundedRect(margin, y, contentW, 64, 6, 6, 'F');
  doc.setTextColor(255, 255, 255);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(16);
  doc.text('Clustering Lab — TP N°4 Data Mining Report', margin + 16, y + 25);
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9.5);
  doc.setTextColor(148, 163, 184);
  doc.text(
    `${settings.courseModule} · Dept: ${settings.department} · Section: ${settings.program}`,
    margin + 16,
    y + 42
  );
  doc.setTextColor(34, 211, 238);
  doc.setFontSize(8.5);
  doc.text(`Generated: ${new Date().toLocaleString()}`, margin + 16, y + 55);
  y += 82;

  // 1. Project & Dataset Information
  sectionHeading('1. Dataset & Preprocessing Summary');
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9.5);
  const dsLines = [
    `Active Dataset: ${dataset.name} (${processed.totalRawRows} raw rows -> ${processed.netRows} clean rows × ${dataset.columns.length} columns)`,
    `Active Features (${processed.encodedColumns.length}): ${processed.encodedColumns.join(', ')}`,
    `Ground Truth Target: ${processed.groundTruthColumn ?? 'None (Unsupervised — ARI/NMI = N/A)'}`,
    `Preprocessing: Missing=${preprocessing.missingStrategy} (${processed.missingImputed} imputed) | Outliers=${preprocessing.outlierStrategy ?? 'none'} (${processed.outliersRemoved} removed) | Scaling=${preprocessing.scalingMethod} | Duplicates Removed=${preprocessing.removeDuplicates ? processed.duplicatesRemoved : 0}`,
    `PCA 2D Projection Variance Retained: ${(processed.pcaVariance[0] + processed.pcaVariance[1]).toFixed(1)}% (PC1: ${processed.pcaVariance[0]}%, PC2: ${processed.pcaVariance[1]}%)`,
  ];
  dsLines.forEach((line) => {
    const wrapped = doc.splitTextToSize(line, contentW);
    ensureSpace(wrapped.length * 13 + 2);
    doc.text(wrapped, margin, y);
    y += wrapped.length * 13;
  });
  y += 6;

  // 2. Dynamic Summary of Best Performing Models (Algorithm + K)
  sectionHeading('2. Best Performing Models Summary (Algorithm + Optimal K)');

  // Highlighted Winner Callout Box
  const recHeadline = `Recommended Best Model: ${rec.algorithmName}${rec.bestK !== null ? ` (Optimal K = ${rec.bestK})` : ` (${rec.clusterCount} clusters)`} · Composite Score: ${rec.compositeScore.toFixed(3)}`;
  const recExplLines = doc.splitTextToSize(rec.explanation, contentW - 24);
  const boxH = 44 + recExplLines.length * 12;
  ensureSpace(boxH + 10);

  doc.setFillColor(245, 243, 255);
  doc.setDrawColor(139, 92, 246);
  doc.setLineWidth(1);
  doc.roundedRect(margin, y, contentW, boxH, 5, 5, 'FD');

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10.5);
  doc.setTextColor(76, 29, 149);
  doc.text(recHeadline, margin + 12, y + 18);

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9);
  doc.setTextColor(30, 41, 59);
  doc.text(
    `Silhouette: ${rec.silhouette !== null ? rec.silhouette.toFixed(prec) : 'N/A'}   |   Davies-Bouldin: ${rec.daviesBouldin !== null ? rec.daviesBouldin.toFixed(prec) : 'N/A'}   |   Calinski-Harabasz: ${rec.calinskiHarabasz !== null ? rec.calinskiHarabasz.toFixed(1) : 'N/A'}`,
    margin + 12,
    y + 33
  );
  doc.text(recExplLines, margin + 12, y + 48);
  y += boxH + 12;

  // Optimal K per Algorithm Table (K=2..10)
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(9.5);
  doc.setTextColor(15, 23, 42);
  ensureSpace(22);
  doc.text('Optimal K Detected per K-Compatible Algorithm (Tested K = 2..10):', margin, y);
  y += 10;

  const autoKHeaders = ['Algorithm', 'Best K', 'Silhouette ↑', 'Davies-Bouldin ↓', 'Calinski-H ↑', 'Score ↑', 'Time (ms)'];
  const autoKWidths = [125, 52, 74, 88, 76, 54, 50];
  const sortedSummaries = [...autoKResult.byAlgorithm].sort(
    (a, b) => (b.bestEntry.score ?? -1) - (a.bestEntry.score ?? -1)
  );
  const autoKRows = sortedSummaries.map((s) => [
    s.algorithmName,
    `K = ${s.bestK}`,
    s.bestEntry.silhouette !== null ? s.bestEntry.silhouette.toFixed(prec) : 'N/A',
    s.bestEntry.daviesBouldin !== null ? s.bestEntry.daviesBouldin.toFixed(prec) : 'N/A',
    s.bestEntry.calinskiHarabasz !== null ? s.bestEntry.calinskiHarabasz.toFixed(1) : 'N/A',
    s.bestEntry.score !== null ? s.bestEntry.score.toFixed(3) : 'N/A',
    String(s.runtimeMs),
  ]);
  const winSummaryIdx = sortedSummaries.findIndex((s) => s.algorithmId === rec.algorithmId);
  drawSimpleTable(autoKHeaders, autoKRows, autoKWidths, winSummaryIdx >= 0 ? winSummaryIdx : null);

  // 3. Full Executed Algorithms Matrix
  sectionHeading('3. Executed Algorithms Evaluation Matrix');
  const fullHeaders = ['Algorithm', 'Clusters', 'Noise', 'Silhouette', 'DB Index', 'CH Index', 'ARI / NMI', 'Time'];
  const fullWidths = [115, 48, 42, 62, 58, 60, 82, 52];
  const sortedExecuted = [...resultList].sort((a, b) => (b.silhouette ?? -1) - (a.silhouette ?? -1));
  const fullRows = sortedExecuted.map((r) => [
    r.name,
    String(r.clusterCount),
    String(r.noiseCount),
    r.silhouette !== null ? r.silhouette.toFixed(prec) : 'N/A',
    r.daviesBouldin !== null ? r.daviesBouldin.toFixed(prec) : 'N/A',
    r.calinskiHarabasz !== null ? r.calinskiHarabasz.toFixed(1) : 'N/A',
    r.ari !== null && r.nmi !== null ? `${r.ari.toFixed(prec)} / ${r.nmi.toFixed(prec)}` : 'N/A',
    `${r.runtimeMs} ms`,
  ]);
  drawSimpleTable(fullHeaders, fullRows, fullWidths, 0);

  // 4. Embedded Current Visualizations
  sectionHeading('4. Embedded Clustering Visualizations');

  const addFigure = (imgData: string, caption: string, aspectHOverW: number) => {
    if (!imgData) return;
    const imgW = contentW;
    const imgH = imgW * aspectHOverW;
    ensureSpace(imgH + 26);
    doc.addImage(imgData, 'PNG', margin, y, imgW, imgH);
    y += imgH + 12;
    doc.setFont('helvetica', 'italic');
    doc.setFontSize(8.5);
    doc.setTextColor(71, 85, 105);
    doc.text(caption, margin, y);
    y += 16;
    doc.setTextColor(15, 23, 42);
  };

  addFigure(
    images.pcaImage,
    `Figure 1: ACP / PCA 2D Cluster Projection for ${activeModelLabel}.`,
    440 / 920
  );
  addFigure(
    images.metricsVsKImage,
    `Figure 2: Silhouette Score and Davies-Bouldin Index evolution across K = 2..10 (Best Model: ${rec.algorithmName}${rec.bestK !== null ? ` K=${rec.bestK}` : ''}).`,
    410 / 920
  );
  addFigure(
    images.comparisonImage,
    `Figure 3: Unsupervised Silhouette comparison across models and cluster size breakdown for ${activeModelLabel}.`,
    370 / 920
  );

  // 5. Independent Supervised Learning Evaluation (KNN, C4.5, CART)
  if (input.supervisedSplit && input.supervisedResults) {
    const supSplit = input.supervisedSplit;
    const supRes = input.supervisedResults;
    const supRec = recommendBestSupervisedModel(supRes);
    const supBest = supRec.best ?? supRes.knn;

    sectionHeading('5. Supervised Learning Evaluation & Comparison (KNN · C4.5 · CART)');
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(9.5);
    const supInfo = `Target Variable: ${supSplit.targetColumn}  |  Task: ${supSplit.taskType.toUpperCase()}  |  Split: ${supSplit.trainSize} train / ${supSplit.testSize} test (${Math.round(supSplit.testRatio * 100)}% test)  |  Cross-Validation: ${supSplit.cvFolds}-Fold`;
    doc.text(supInfo, margin, y);
    y += 14;

    const supBoxLines = doc.splitTextToSize(supRec.explanation, contentW - 24);
    const supBoxH = 30 + supBoxLines.length * 12;
    ensureSpace(supBoxH + 10);
    doc.setFillColor(236, 254, 255);
    doc.setDrawColor(34, 211, 238);
    doc.setLineWidth(1);
    doc.roundedRect(margin, y, contentW, supBoxH, 5, 5, 'FD');
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10);
    doc.setTextColor(14, 116, 144);
    doc.text(`Best Supervised Model: ${supBest.name}`, margin + 12, y + 17);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.8);
    doc.setTextColor(30, 41, 59);
    doc.text(supBoxLines, margin + 12, y + 31);
    y += supBoxH + 12;

    if (supSplit.taskType === 'classification') {
      const supHeaders = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'CV Mean', 'Time'];
      const supWidths = [115, 56, 56, 54, 58, 56, 74, 50];
      const supRows = supRec.ranked.map((r) => [
        r.name,
        r.accuracy !== null ? `${(r.accuracy * 100).toFixed(1)}%` : 'N/A',
        r.precision !== null ? `${(r.precision * 100).toFixed(1)}%` : 'N/A',
        r.recall !== null ? `${(r.recall * 100).toFixed(1)}%` : 'N/A',
        r.f1Score !== null ? `${(r.f1Score * 100).toFixed(1)}%` : 'N/A',
        r.rocAuc !== null ? r.rocAuc.toFixed(prec) : 'N/A',
        r.cvMean !== null ? `${(r.cvMean * 100).toFixed(1)}%` : 'N/A',
        `${r.runtimeMs} ms`,
      ]);
      drawSimpleTable(supHeaders, supRows, supWidths, 0);
    } else {
      const supHeaders = ['Model', 'MAE ↓', 'MSE ↓', 'RMSE ↓', 'R² ↑', 'CV R² ↑', 'Time'];
      const supWidths = [135, 65, 65, 65, 65, 74, 50];
      const supRows = supRec.ranked.map((r) => [
        r.name,
        r.mae !== null ? r.mae.toFixed(prec) : 'N/A (Cls)',
        r.mse !== null ? r.mse.toFixed(prec) : 'N/A',
        r.rmse !== null ? r.rmse.toFixed(prec) : 'N/A',
        r.r2Score !== null ? r.r2Score.toFixed(prec) : 'N/A',
        r.cvMean !== null ? r.cvMean.toFixed(prec) : 'N/A',
        `${r.runtimeMs} ms`,
      ]);
      drawSimpleTable(supHeaders, supRows, supWidths, 0);
    }

    if (images.supervisedImage) {
      addFigure(
        images.supervisedImage,
        `Figure 4: Supervised Learning Comparison (KNN, C4.5, CART) and Best Model Diagnostics (${supBest.shortLabel}).`,
        370 / 920
      );
    }
  }

  // 6. Final Interpretation & Conclusion
  sectionHeading(
    input.supervisedSplit ? '6. Dynamic Interpretation & Final Conclusion' : '5. Dynamic Interpretation & Final Conclusion'
  );
  const bestSil = sortedExecuted.find((r) => r.silhouette !== null);
  const fastest = [...resultList].sort((a, b) => a.runtimeMs - b.runtimeMs)[0];
  const conclusionText =
    `Across the ${processed.netRows.toLocaleString()} preprocessed records of ${dataset.name}, unsupervised Auto-K optimization (K = 2..10) identified ${rec.algorithmName}${rec.bestK !== null ? ` with K = ${rec.bestK}` : ''} as the top clustering configuration (Composite Score = ${rec.compositeScore.toFixed(3)}, Silhouette = ${rec.silhouette !== null ? rec.silhouette.toFixed(prec) : 'N/A'}, Davies-Bouldin = ${rec.daviesBouldin !== null ? rec.daviesBouldin.toFixed(prec) : 'N/A'}). ` +
    (bestSil && bestSil.id !== rec.algorithmId
      ? `Among currently configured runs, ${bestSil.name} leads in raw Silhouette (${bestSil.silhouette?.toFixed(prec)}). `
      : '') +
    `DBSCAN detected ${results.dbscan?.noiseCount ?? 0} density outliers, and fastest unsupervised execution was achieved by ${fastest?.name ?? 'N/A'} (${fastest?.runtimeMs ?? 'N/A'} ms).` +
    (input.supervisedSplit && input.supervisedResults
      ? ` Independently, supervised evaluation on target "${input.supervisedSplit.targetColumn}" (${input.supervisedSplit.taskType}) ranked ${(recommendBestSupervisedModel(input.supervisedResults).best ?? input.supervisedResults.knn).name} highest on the ${Math.round(input.supervisedSplit.testRatio * 100)}% holdout test split.`
      : '');

  const conclusionLines = doc.splitTextToSize(conclusionText, contentW);
  ensureSpace(conclusionLines.length * 14 + 16);
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9.5);
  doc.setTextColor(30, 41, 59);
  doc.text(conclusionLines, margin, y);

  // Page footer numbering
  const pageCount = doc.getNumberOfPages();
  for (let p = 1; p <= pageCount; p++) {
    doc.setPage(p);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8);
    doc.setTextColor(148, 163, 184);
    doc.text(
      `Clustering Lab · ${dataset.name} · Page ${p} / ${pageCount}`,
      pageW / 2,
      pageH - 18,
      { align: 'center' }
    );
  }

  doc.save('TP4_Clustering_Report.pdf');
}
