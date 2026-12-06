import { useEffect, useMemo, useState } from 'react';
import { Layout } from './components/Layout';
import { BUILTIN_DATASETS } from './data/datasets';
import { AlgorithmsPage } from './pages/AlgorithmsPage';
import { ComparisonPage } from './pages/ComparisonPage';
import { DashboardPage } from './pages/DashboardPage';
import { DatasetPage } from './pages/DatasetPage';
import { FinalReportPage } from './pages/FinalReportPage';
import { PreprocessingPage } from './pages/PreprocessingPage';
import { SettingsPage } from './pages/SettingsPage';
import { SupervisedComparisonPage } from './pages/SupervisedComparisonPage';
import { SupervisedLearningPage } from './pages/SupervisedLearningPage';
import { VisualizationsPage } from './pages/VisualizationsPage';
import {
  AlgorithmId,
  AlgorithmParams,
  AlgorithmRunResult,
  AutoKBenchmarkResult,
  DatasetInfo,
  DbscanOptimizationResult,
  ExperimentRecord,
  PageId,
  PreprocessingConfig,
  SupervisedAlgorithmId,
  SupervisedConfig,
  SupervisedExperimentRecord,
  SupervisedModelResult,
  SupervisedParams,
  SupervisedSplitData,
  WorkspaceSettings,
} from './types/clustering';
import {
  applyKToParams,
  executeAlgorithm,
  optimizeDBSCAN,
  preprocessDataset,
  runAllAlgorithmsSuite,
  runAutoKSearch,
} from './utils/clusteringEngine';
import {
  buildSupervisedSplit,
  executeSupervisedAlgorithm,
  getDefaultTargetColumn,
  runAllSupervisedSuite,
} from './utils/supervisedEngine';

const INITIAL_PARAMS: AlgorithmParams = {
  kmeans: { k: 4, initMethod: 'k-means++', maxIter: 300 },
  kmedoids: { k: 4, metric: 'euclidean', maxIter: 100 },
  agnes: { nClusters: 4, linkage: 'Average', metric: 'euclidean' },
  diana: { nClusters: 4, metric: 'euclidean', splitCriterion: 'diameter' },
  dbscan: { eps: 0.75, minSamples: 5, metric: 'euclidean', autoTune: true },
};

const INITIAL_PREPROCESSING: PreprocessingConfig = {
  missingStrategy: 'mean',
  scalingMethod: 'standard',
  encodeCategorical: true,
  removeDuplicates: true,
};

const INITIAL_SETTINGS: WorkspaceSettings = {
  authorName: 'Amine K.',
  initials: 'AK',
  department: 'IA & SD',
  program: '4 ING Software',
  courseModule: 'TP N°4 – FD1',
  randomSeed: 42,
  precision: 3,
  autoStandardize: true,
  theme: 'dark',
};

const INITIAL_SUPERVISED_PARAMS: SupervisedParams = {
  knn: { k: 5, autoK: true, metric: 'euclidean', weights: 'distance' },
  c45: { maxDepth: 6, autoDepth: true, minSamplesSplit: 4, minGainRatio: 0.01 },
  cart: { maxDepth: 6, autoDepth: true, minSamplesSplit: 4, minSamplesLeaf: 2 },
};

const formatSupExpMetric = (r: SupervisedModelResult, precision: number) => {
  if (r.taskType === 'classification') {
    return {
      label: 'F1-Score',
      value: r.f1Score !== null ? `${(r.f1Score * 100).toFixed(1)}%` : 'N/A',
    };
  }
  return {
    label: 'R² Score',
    value: r.r2Score !== null ? r.r2Score.toFixed(precision) : 'N/A',
  };
};

export default function App() {
  const [currentPage, setCurrentPage] = useState<PageId>('dashboard');
  const [datasets, setDatasets] = useState<DatasetInfo[]>(BUILTIN_DATASETS);
  const [activeDatasetId, setActiveDatasetId] = useState<string>(BUILTIN_DATASETS[0].id);
  const [preprocessing, setPreprocessing] = useState<PreprocessingConfig>(INITIAL_PREPROCESSING);
  const [settings, setSettings] = useState<WorkspaceSettings>(INITIAL_SETTINGS);
  const [toastMessage, setToastMessage] = useState<string | null>(null);

  const activeDataset = useMemo(
    () => datasets.find((d) => d.id === activeDatasetId) ?? datasets[0],
    [datasets, activeDatasetId]
  );

  const processed = useMemo(
    () => preprocessDataset(activeDataset, preprocessing),
    [activeDataset, preprocessing]
  );

  const [initialBoot] = useState(() => {
    const bootDs = BUILTIN_DATASETS[0];
    const initProc = preprocessDataset(bootDs, INITIAL_PREPROCESSING);
    const initDbscanOpt = optimizeDBSCAN(initProc, INITIAL_PARAMS.dbscan.metric);
    const syncedBootParams: AlgorithmParams = {
      ...INITIAL_PARAMS,
      dbscan: {
        ...INITIAL_PARAMS.dbscan,
        eps: initDbscanOpt.bestEps,
        minSamples: initDbscanOpt.bestMinSamples,
        autoTune: true,
      },
    };
    const initSuite = runAllAlgorithmsSuite(initProc, syncedBootParams, INITIAL_SETTINGS.randomSeed);
    const initAutoK = runAutoKSearch(initProc, syncedBootParams, INITIAL_SETTINGS.randomSeed, initSuite);
    const initExps: ExperimentRecord[] = Object.values(initSuite).map((r, i) => ({
      id: `EXP-04${8 - i}`,
      algorithmId: r.id,
      algorithmLabel: r.name,
      datasetName: bootDs.name,
      clusterCount: r.clusterCount,
      silhouette: r.silhouette,
      runtimeMs: r.runtimeMs,
      status: 'Completed',
      timestamp: 'Initial',
    }));

    const initSupConfig: SupervisedConfig = {
      targetColumn: getDefaultTargetColumn(bootDs),
      testRatio: 0.2,
      cvFolds: 5,
      taskOverride: 'auto',
    };
    const initSupSplit = buildSupervisedSplit(
      bootDs,
      INITIAL_PREPROCESSING,
      initSupConfig,
      INITIAL_SETTINGS.randomSeed
    );
    const initSupSuite = runAllSupervisedSuite(
      initSupSplit,
      INITIAL_SUPERVISED_PARAMS,
      INITIAL_SETTINGS.randomSeed
    );
    const bootBestK = initSupSuite.knn.selectedK ?? INITIAL_SUPERVISED_PARAMS.knn.k;
    const bootBestC45Depth =
      initSupSuite.c45.selectedMaxDepth ?? INITIAL_SUPERVISED_PARAMS.c45.maxDepth;
    const bootBestCartDepth =
      initSupSuite.cart.selectedMaxDepth ?? INITIAL_SUPERVISED_PARAMS.cart.maxDepth;
    const syncedBootSupParams: SupervisedParams = {
      knn: { ...INITIAL_SUPERVISED_PARAMS.knn, k: bootBestK },
      c45: { ...INITIAL_SUPERVISED_PARAMS.c45, maxDepth: bootBestC45Depth },
      cart: { ...INITIAL_SUPERVISED_PARAMS.cart, maxDepth: bootBestCartDepth },
    };
    const initSupExps: SupervisedExperimentRecord[] = (
      Object.values(initSupSuite) as SupervisedModelResult[]
    ).map((r, i) => {
      const m = formatSupExpMetric(r, INITIAL_SETTINGS.precision);
      return {
        id: `SUP-00${3 - i}`,
        algorithmId: r.id,
        algorithmLabel: r.name,
        datasetName: bootDs.name,
        targetColumn: initSupSplit.targetColumn,
        taskType: r.taskType,
        primaryMetricLabel: m.label,
        primaryMetricValue: m.value,
        runtimeMs: r.runtimeMs,
        timestamp: 'Initial',
      };
    });

    return {
      syncedBootParams,
      initSuite,
      initAutoK,
      initDbscanOpt,
      initExps,
      initSupConfig,
      initSupSplit,
      initSupSuite,
      initSupExps,
      syncedBootSupParams,
    };
  });

  const [params, setParams] = useState<AlgorithmParams>(() => initialBoot.syncedBootParams);

  const [results, setResults] = useState<Record<AlgorithmId, AlgorithmRunResult>>(
    () => initialBoot.initSuite
  );

  const [autoKResult, setAutoKResult] = useState<AutoKBenchmarkResult>(
    () => initialBoot.initAutoK
  );

  const [dbscanOpt, setDbscanOpt] = useState<DbscanOptimizationResult | null>(
    () => initialBoot.initDbscanOpt
  );

  const [activeVizAlgo, setActiveVizAlgo] = useState<AlgorithmId>(
    () => initialBoot.initAutoK.recommendation.algorithmId
  );

  const [experiments, setExperiments] = useState<ExperimentRecord[]>(
    () => initialBoot.initExps
  );

  const [supervisedConfig, setSupervisedConfig] = useState<SupervisedConfig>(
    () => initialBoot.initSupConfig
  );

  const [supervisedParams, setSupervisedParams] = useState<SupervisedParams>(
    () => initialBoot.syncedBootSupParams
  );

  const [supervisedSplit, setSupervisedSplit] = useState<SupervisedSplitData>(
    () => initialBoot.initSupSplit
  );

  const [supervisedResults, setSupervisedResults] = useState<
    Record<SupervisedAlgorithmId, SupervisedModelResult>
  >(() => initialBoot.initSupSuite);

  const [supervisedExperiments, setSupervisedExperiments] = useState<SupervisedExperimentRecord[]>(
    () => initialBoot.initSupExps
  );

  useEffect(() => {
    const root = document.documentElement;
    if (settings.theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
  }, [settings.theme]);

  const showToast = (msg: string) => {
    setToastMessage(msg);
    setTimeout(() => {
      setToastMessage((cur) => (cur === msg ? null : cur));
    }, 3200);
  };

  const refreshSuiteAndAutoK = (
    targetProcessed = processed,
    targetParams = params,
    targetSeed = settings.randomSeed
  ) => {
    const nextDbscan = optimizeDBSCAN(targetProcessed, targetParams.dbscan.metric);
    const effParams: AlgorithmParams = targetParams.dbscan.autoTune
      ? {
          ...targetParams,
          dbscan: {
            ...targetParams.dbscan,
            eps: nextDbscan.bestEps,
            minSamples: nextDbscan.bestMinSamples,
          },
        }
      : targetParams;
    if (targetParams.dbscan.autoTune) {
      setParams(effParams);
    }
    const nextSuite = runAllAlgorithmsSuite(targetProcessed, effParams, targetSeed);
    const nextAutoK = runAutoKSearch(targetProcessed, effParams, targetSeed, nextSuite);
    setResults(nextSuite);
    setAutoKResult(nextAutoK);
    setDbscanOpt(nextDbscan);
    setActiveVizAlgo(nextAutoK.recommendation.algorithmId);
  };

  const refreshSupervisedSuite = (
    targetDs = activeDataset,
    targetConfig = supervisedConfig,
    targetSupParams = supervisedParams,
    targetSeed = settings.randomSeed,
    targetPre = preprocessing
  ) => {
    const nextSplit = buildSupervisedSplit(targetDs, targetPre, targetConfig, targetSeed);
    const nextSupResults = runAllSupervisedSuite(nextSplit, targetSupParams, targetSeed);
    setSupervisedParams((prev) => ({
      knn:
        targetSupParams.knn.autoK && nextSupResults.knn.selectedK !== undefined
          ? { ...prev.knn, k: nextSupResults.knn.selectedK! }
          : prev.knn,
      c45:
        targetSupParams.c45.autoDepth && nextSupResults.c45.selectedMaxDepth !== undefined
          ? { ...prev.c45, maxDepth: nextSupResults.c45.selectedMaxDepth! }
          : prev.c45,
      cart:
        targetSupParams.cart.autoDepth && nextSupResults.cart.selectedMaxDepth !== undefined
          ? { ...prev.cart, maxDepth: nextSupResults.cart.selectedMaxDepth! }
          : prev.cart,
    }));
    setSupervisedSplit(nextSplit);
    setSupervisedResults(nextSupResults);
    return { nextSplit, nextSupResults };
  };

  const handleSelectDataset = (id: string) => {
    const nextDs = datasets.find((d) => d.id === id);
    if (!nextDs) return;
    setActiveDatasetId(id);
    const nextProcessed = preprocessDataset(nextDs, preprocessing);
    refreshSuiteAndAutoK(nextProcessed, params, settings.randomSeed);

    const nextSupCfg: SupervisedConfig = {
      ...supervisedConfig,
      targetColumn: getDefaultTargetColumn(nextDs),
      taskOverride: 'auto',
    };
    setSupervisedConfig(nextSupCfg);
    refreshSupervisedSuite(nextDs, nextSupCfg, supervisedParams, settings.randomSeed);
    showToast(`Switched active dataset to ${nextDs.label}.`);
  };

  const handleUploadDataset = (newDs: DatasetInfo) => {
    setDatasets((prev) => [newDs, ...prev]);
    setActiveDatasetId(newDs.id);
    const nextPre = settings.autoStandardize
      ? { ...preprocessing, scalingMethod: 'standard' as const }
      : preprocessing;
    setPreprocessing(nextPre);
    const nextProcessed = preprocessDataset(newDs, nextPre);
    refreshSuiteAndAutoK(nextProcessed, params, settings.randomSeed);

    const nextSupCfg: SupervisedConfig = {
      ...supervisedConfig,
      targetColumn: getDefaultTargetColumn(newDs),
      taskOverride: 'auto',
    };
    setSupervisedConfig(nextSupCfg);
    refreshSupervisedSuite(newDs, nextSupCfg, supervisedParams, settings.randomSeed);
  };

  const handleToggleColumn = (colName: string) => {
    setDatasets((prev) =>
      prev.map((ds) =>
        ds.id !== activeDataset.id
          ? ds
          : {
              ...ds,
              columns: ds.columns.map((c) =>
                c.name === colName ? { ...c, selected: !c.selected } : c
              ),
            }
      )
    );
  };

  const handleUpdateGroundTruth = (col: string | null) => {
    const nextDatasets = datasets.map((ds) =>
      ds.id !== activeDataset.id ? ds : { ...ds, groundTruthColumn: col }
    );
    setDatasets(nextDatasets);
    const updatedDs = nextDatasets.find((d) => d.id === activeDataset.id)!;
    const nextProcessed = preprocessDataset(updatedDs, preprocessing);
    refreshSuiteAndAutoK(nextProcessed, params, settings.randomSeed);
    showToast(
      col ? `Ground-truth target set to ${col}.` : 'Ground-truth target cleared (ARI/NMI = N/A).'
    );
  };

  const handleApplyPreprocessing = () => {
    refreshSuiteAndAutoK(processed, params, settings.randomSeed);
    refreshSupervisedSuite(activeDataset, supervisedConfig, supervisedParams, settings.randomSeed, preprocessing);
    showToast(
      `Preprocessing applied (${processed.netRows.toLocaleString()} clean rows × ${processed.encodedColumns.length} encoded features).`
    );
  };

  const handleRunAlgorithm = (id: AlgorithmId) => {
    let effParams = params;
    if (id === 'dbscan' && params.dbscan.autoTune) {
      const opt = optimizeDBSCAN(processed, params.dbscan.metric);
      setDbscanOpt(opt);
      effParams = {
        ...params,
        dbscan: {
          ...params.dbscan,
          eps: opt.bestEps,
          minSamples: opt.bestMinSamples,
          autoTune: true,
        },
      };
      setParams(effParams);
    }
    const res = executeAlgorithm(id, processed, effParams, settings.randomSeed);
    setResults((prev) => ({ ...prev, [id]: res }));
    const nextId = `EXP-${String(49 + experiments.length).padStart(3, '0')}`;
    setExperiments((prev) => [
      {
        id: nextId,
        algorithmId: id,
        algorithmLabel: res.name,
        datasetName: activeDataset.name,
        clusterCount: res.clusterCount,
        silhouette: res.silhouette,
        runtimeMs: res.runtimeMs,
        status: 'Completed',
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      },
      ...prev,
    ]);
    showToast(`${res.name} finished (${res.clusterCount} clusters, ${res.runtimeMs} ms).`);
  };

  const handleRunAll = () => {
    let effParams = params;
    if (params.dbscan.autoTune) {
      const opt = optimizeDBSCAN(processed, params.dbscan.metric);
      setDbscanOpt(opt);
      effParams = {
        ...params,
        dbscan: {
          ...params.dbscan,
          eps: opt.bestEps,
          minSamples: opt.bestMinSamples,
          autoTune: true,
        },
      };
      setParams(effParams);
    }
    const suite = runAllAlgorithmsSuite(processed, effParams, settings.randomSeed);
    setResults(suite);
    setAutoKResult(runAutoKSearch(processed, effParams, settings.randomSeed, suite));
    const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const newRecords: ExperimentRecord[] = Object.values(suite).map((r, i) => ({
      id: `EXP-${String(49 + experiments.length + i).padStart(3, '0')}`,
      algorithmId: r.id,
      algorithmLabel: r.name,
      datasetName: activeDataset.name,
      clusterCount: r.clusterCount,
      silhouette: r.silhouette,
      runtimeMs: r.runtimeMs,
      status: 'Completed',
      timestamp: now,
    }));
    setExperiments((prev) => [...newRecords, ...prev]);
    showToast('Executed all 5 clustering algorithms.');
  };

  const handleRunAutoK = () => {
    const autoRes = runAutoKSearch(processed, params, settings.randomSeed, results);
    setAutoKResult(autoRes);
    const rec = autoRes.recommendation;
    showToast(
      `Auto-K (2..10) complete in ${autoRes.totalDurationMs} ms · Recommended: ${rec.algorithmName}${rec.bestK ? ` (K=${rec.bestK})` : ''}.`
    );
  };

  const handleApplyOptimalKForAll = () => {
    const autoRes = runAutoKSearch(processed, params, settings.randomSeed, results);
    let nextParams = { ...params };
    for (const item of autoRes.byAlgorithm) {
      nextParams = applyKToParams(nextParams, item.algorithmId, item.bestK);
    }
    setParams(nextParams);
    const suite = runAllAlgorithmsSuite(processed, nextParams, settings.randomSeed);
    setResults(suite);
    setAutoKResult(runAutoKSearch(processed, nextParams, settings.randomSeed, suite));
    showToast('Applied optimal K (2..10) independently to each compatible algorithm.');
  };

  const handleApplyManualModel = (algoId: AlgorithmId, k: number | null) => {
    const nextParams = k !== null ? applyKToParams(params, algoId, k) : params;
    setParams(nextParams);
    const res = executeAlgorithm(algoId, processed, nextParams, settings.randomSeed);
    setResults((prev) => ({ ...prev, [algoId]: res }));
    setActiveVizAlgo(algoId);
    const nextId = `EXP-${String(49 + experiments.length).padStart(3, '0')}`;
    setExperiments((prev) => [
      {
        id: nextId,
        algorithmId: algoId,
        algorithmLabel: res.name,
        datasetName: activeDataset.name,
        clusterCount: res.clusterCount,
        silhouette: res.silhouette,
        runtimeMs: res.runtimeMs,
        status: 'Completed',
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      },
      ...prev,
    ]);
    showToast(`Applied ${res.name} (${res.clusterCount} clusters) to active results.`);
  };

  const handleOptimizeDBSCAN = () => {
    const opt = optimizeDBSCAN(processed, params.dbscan.metric);
    setDbscanOpt(opt);
    const nextParams: AlgorithmParams = {
      ...params,
      dbscan: {
        ...params.dbscan,
        eps: opt.bestEps,
        minSamples: opt.bestMinSamples,
        autoTune: true,
      },
    };
    setParams(nextParams);
    const dbRes = executeAlgorithm('dbscan', processed, nextParams, settings.randomSeed);
    setResults((prev) => ({ ...prev, dbscan: dbRes }));
    const nextId = `EXP-${String(49 + experiments.length).padStart(3, '0')}`;
    setExperiments((prev) => [
      {
        id: nextId,
        algorithmId: 'dbscan',
        algorithmLabel: dbRes.name,
        datasetName: activeDataset.name,
        clusterCount: dbRes.clusterCount,
        silhouette: dbRes.silhouette,
        runtimeMs: dbRes.runtimeMs,
        status: 'Completed',
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      },
      ...prev,
    ]);
    showToast(
      `DBSCAN optimized: ε=${opt.bestEps}, minSamples=${opt.bestMinSamples} (${dbRes.clusterCount} clusters, ${dbRes.noiseCount} noise) in ${opt.durationMs} ms.`
    );
  };

  const handleChangeSupervisedConfig = (nextCfg: SupervisedConfig) => {
    setSupervisedConfig(nextCfg);
    const { nextSplit } = refreshSupervisedSuite(
      activeDataset,
      nextCfg,
      supervisedParams,
      settings.randomSeed
    );
    showToast(
      `Updated supervised split: Target=${nextSplit.targetColumn} (${nextSplit.taskType}), ${Math.round(nextSplit.testRatio * 100)}% test, ${nextSplit.cvFolds}-Fold CV.`
    );
  };

  const handleRunSupervisedAlgorithm = (id: SupervisedAlgorithmId) => {
    const res = executeSupervisedAlgorithm(id, supervisedSplit, supervisedParams, settings.randomSeed);
    setSupervisedResults((prev) => ({ ...prev, [id]: res }));
    if (id === 'knn' && supervisedParams.knn.autoK && res.selectedK !== undefined) {
      setSupervisedParams((prev) => ({
        ...prev,
        knn: { ...prev.knn, k: res.selectedK! },
      }));
    } else if (id === 'c45' && supervisedParams.c45.autoDepth && res.selectedMaxDepth !== undefined) {
      setSupervisedParams((prev) => ({
        ...prev,
        c45: { ...prev.c45, maxDepth: res.selectedMaxDepth! },
      }));
    } else if (id === 'cart' && supervisedParams.cart.autoDepth && res.selectedMaxDepth !== undefined) {
      setSupervisedParams((prev) => ({
        ...prev,
        cart: { ...prev.cart, maxDepth: res.selectedMaxDepth! },
      }));
    }
    const m = formatSupExpMetric(res, settings.precision);
    const nextId = `SUP-${String(4 + supervisedExperiments.length).padStart(3, '0')}`;
    setSupervisedExperiments((prev) => [
      {
        id: nextId,
        algorithmId: id,
        algorithmLabel: res.name,
        datasetName: activeDataset.name,
        targetColumn: supervisedSplit.targetColumn,
        taskType: res.taskType,
        primaryMetricLabel: m.label,
        primaryMetricValue: m.value,
        runtimeMs: res.runtimeMs,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      },
      ...prev,
    ]);
    showToast(`${res.name} finished (${m.label} = ${m.value}, ${res.runtimeMs} ms).`);
  };

  const handleOptimizeKNN = () => {
    const autoParams: SupervisedParams = {
      ...supervisedParams,
      knn: { ...supervisedParams.knn, autoK: true },
    };
    const res = executeSupervisedAlgorithm('knn', supervisedSplit, autoParams, settings.randomSeed);
    const bestK = res.selectedK ?? autoParams.knn.k;
    setSupervisedParams({
      ...autoParams,
      knn: { ...autoParams.knn, k: bestK },
    });
    setSupervisedResults((prev) => ({ ...prev, knn: res }));
    const m = formatSupExpMetric(res, settings.precision);
    const nextId = `SUP-${String(4 + supervisedExperiments.length).padStart(3, '0')}`;
    setSupervisedExperiments((prev) => [
      {
        id: nextId,
        algorithmId: 'knn',
        algorithmLabel: res.name,
        datasetName: activeDataset.name,
        targetColumn: supervisedSplit.targetColumn,
        taskType: res.taskType,
        primaryMetricLabel: m.label,
        primaryMetricValue: m.value,
        runtimeMs: res.runtimeMs,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      },
      ...prev,
    ]);
    const cvTxt =
      res.cvMean !== null
        ? supervisedSplit.taskType === 'classification'
          ? `CV=${(res.cvMean * 100).toFixed(1)}%`
          : `CV R²=${res.cvMean.toFixed(settings.precision)}`
        : '';
    showToast(`KNN Auto-K selected best K=${bestK} (${cvTxt}, ${m.label}=${m.value}).`);
  };

  const handleOptimizeTreeDepth = (id: 'c45' | 'cart') => {
    const autoParams: SupervisedParams =
      id === 'c45'
        ? { ...supervisedParams, c45: { ...supervisedParams.c45, autoDepth: true } }
        : { ...supervisedParams, cart: { ...supervisedParams.cart, autoDepth: true } };
    const res = executeSupervisedAlgorithm(id, supervisedSplit, autoParams, settings.randomSeed);
    const bestDepth =
      res.selectedMaxDepth ?? (id === 'c45' ? autoParams.c45.maxDepth : autoParams.cart.maxDepth);
    setSupervisedParams(
      id === 'c45'
        ? { ...autoParams, c45: { ...autoParams.c45, maxDepth: bestDepth } }
        : { ...autoParams, cart: { ...autoParams.cart, maxDepth: bestDepth } }
    );
    setSupervisedResults((prev) => ({ ...prev, [id]: res }));
    const m = formatSupExpMetric(res, settings.precision);
    const nextId = `SUP-${String(4 + supervisedExperiments.length).padStart(3, '0')}`;
    setSupervisedExperiments((prev) => [
      {
        id: nextId,
        algorithmId: id,
        algorithmLabel: res.name,
        datasetName: activeDataset.name,
        targetColumn: supervisedSplit.targetColumn,
        taskType: res.taskType,
        primaryMetricLabel: m.label,
        primaryMetricValue: m.value,
        runtimeMs: res.runtimeMs,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      },
      ...prev,
    ]);
    const cvTxt =
      res.cvMean !== null
        ? supervisedSplit.taskType === 'classification'
          ? `CV=${(res.cvMean * 100).toFixed(1)}%`
          : `CV R²=${res.cvMean.toFixed(settings.precision)}`
        : '';
    showToast(
      `${id === 'c45' ? 'C4.5' : 'CART'} selected best Max Depth=${bestDepth}${cvTxt ? ` (${cvTxt}, ${m.label}=${m.value})` : ''}.`
    );
  };

  const handleRunAllSupervised = () => {
    const suite = runAllSupervisedSuite(supervisedSplit, supervisedParams, settings.randomSeed);
    setSupervisedResults(suite);
    setSupervisedParams((prev) => ({
      knn:
        supervisedParams.knn.autoK && suite.knn.selectedK !== undefined
          ? { ...prev.knn, k: suite.knn.selectedK! }
          : prev.knn,
      c45:
        supervisedParams.c45.autoDepth && suite.c45.selectedMaxDepth !== undefined
          ? { ...prev.c45, maxDepth: suite.c45.selectedMaxDepth! }
          : prev.c45,
      cart:
        supervisedParams.cart.autoDepth && suite.cart.selectedMaxDepth !== undefined
          ? { ...prev.cart, maxDepth: suite.cart.selectedMaxDepth! }
          : prev.cart,
    }));
    const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const newRecords: SupervisedExperimentRecord[] = (
      Object.values(suite) as SupervisedModelResult[]
    ).map((r, i) => {
      const m = formatSupExpMetric(r, settings.precision);
      return {
        id: `SUP-${String(4 + supervisedExperiments.length + i).padStart(3, '0')}`,
        algorithmId: r.id,
        algorithmLabel: r.name,
        datasetName: activeDataset.name,
        targetColumn: supervisedSplit.targetColumn,
        taskType: r.taskType,
        primaryMetricLabel: m.label,
        primaryMetricValue: m.value,
        runtimeMs: r.runtimeMs,
        timestamp: now,
      };
    });
    setSupervisedExperiments((prev) => [...newRecords, ...prev]);
    showToast(`Trained KNN, C4.5 & CART on target "${supervisedSplit.targetColumn}".`);
  };

  const handleToggleTheme = () => {
    setSettings((prev) => ({
      ...prev,
      theme: prev.theme === 'dark' ? 'light' : 'dark',
    }));
  };

  const handleSaveSettings = (next: WorkspaceSettings) => {
    setSettings(next);
    refreshSuiteAndAutoK(processed, params, next.randomSeed);
    refreshSupervisedSuite(activeDataset, supervisedConfig, supervisedParams, next.randomSeed);
    showToast('Workspace preferences saved.');
  };

  return (
    <Layout
      currentPage={currentPage}
      onNavigate={setCurrentPage}
      datasetName={activeDataset.name}
      rowCount={processed.netRows}
      settings={settings}
      onToggleTheme={handleToggleTheme}
      toastMessage={toastMessage}
    >
      {currentPage === 'dashboard' && (
        <DashboardPage
          dataset={activeDataset}
          processed={processed}
          results={results}
          experiments={experiments}
          supervisedSplit={supervisedSplit}
          supervisedResults={supervisedResults}
          supervisedExperiments={supervisedExperiments}
          settings={settings}
          onNavigate={setCurrentPage}
        />
      )}
      {currentPage === 'dataset' && (
        <DatasetPage
          datasets={datasets}
          activeDataset={activeDataset}
          processed={processed}
          onSelectDataset={handleSelectDataset}
          onUploadDataset={handleUploadDataset}
          onUpdateGroundTruth={handleUpdateGroundTruth}
          onNavigate={setCurrentPage}
          onToast={showToast}
        />
      )}
      {currentPage === 'preprocessing' && (
        <PreprocessingPage
          dataset={activeDataset}
          config={preprocessing}
          processed={processed}
          onChangeConfig={setPreprocessing}
          onToggleColumn={handleToggleColumn}
          onApplyPreprocessing={handleApplyPreprocessing}
          onNavigate={setCurrentPage}
        />
      )}
      {currentPage === 'algorithms' && (
        <AlgorithmsPage
          params={params}
          results={results}
          autoKResult={autoKResult}
          dbscanOpt={dbscanOpt}
          settings={settings}
          onChangeParams={setParams}
          onRunAlgorithm={handleRunAlgorithm}
          onRunAll={handleRunAll}
          onRunAutoK={handleRunAutoK}
          onApplyOptimalKForAll={handleApplyOptimalKForAll}
          onApplyManualModel={handleApplyManualModel}
          onOptimizeDBSCAN={handleOptimizeDBSCAN}
        />
      )}
      {currentPage === 'supervised' && (
        <SupervisedLearningPage
          dataset={activeDataset}
          config={supervisedConfig}
          params={supervisedParams}
          split={supervisedSplit}
          results={supervisedResults}
          settings={settings}
          onChangeConfig={handleChangeSupervisedConfig}
          onChangeParams={setSupervisedParams}
          onRunAlgorithm={handleRunSupervisedAlgorithm}
          onOptimizeKNN={handleOptimizeKNN}
          onOptimizeTreeDepth={handleOptimizeTreeDepth}
          onRunAll={handleRunAllSupervised}
        />
      )}
      {currentPage === 'visualizations' && (
        <VisualizationsPage
          datasets={datasets}
          activeDataset={activeDataset}
          processed={processed}
          results={results}
          autoKResult={autoKResult}
          supervisedSplit={supervisedSplit}
          supervisedResults={supervisedResults}
          settings={settings}
          onSelectDataset={handleSelectDataset}
          onApplyManualModel={handleApplyManualModel}
          selectedAlgo={activeVizAlgo}
          onSelectAlgo={setActiveVizAlgo}
        />
      )}
      {currentPage === 'comparison' && (
        <ComparisonPage
          results={results}
          autoKResult={autoKResult}
          dbscanOpt={dbscanOpt}
          processed={processed}
          settings={settings}
          onNavigate={setCurrentPage}
          onRunAutoK={handleRunAutoK}
          onOptimizeDBSCAN={handleOptimizeDBSCAN}
          onApplyOptimalKForAll={handleApplyOptimalKForAll}
          onApplyManualModel={handleApplyManualModel}
        />
      )}
      {currentPage === 'supervised-comparison' && (
        <SupervisedComparisonPage
          split={supervisedSplit}
          results={supervisedResults}
          settings={settings}
          onRunAll={handleRunAllSupervised}
          onNavigate={setCurrentPage}
        />
      )}
      {currentPage === 'final-report' && (
        <FinalReportPage
          dataset={activeDataset}
          preprocessing={preprocessing}
          processed={processed}
          results={results}
          autoKResult={autoKResult}
          supervisedSplit={supervisedSplit}
          supervisedResults={supervisedResults}
          activeVizAlgo={activeVizAlgo}
          settings={settings}
          onToast={showToast}
        />
      )}
      {currentPage === 'settings' && (
        <SettingsPage settings={settings} onSaveSettings={handleSaveSettings} />
      )}
    </Layout>
  );
}
