export type PageId =
  | 'dashboard'
  | 'dataset'
  | 'preprocessing'
  | 'algorithms'
  | 'supervised'
  | 'comparison'
  | 'supervised-comparison'
  | 'visualizations'
  | 'final-report'
  | 'settings';

export type AlgorithmId =
  | 'kmeans'
  | 'kmedoids'
  | 'agnes'
  | 'diana'
  | 'dbscan';

export type MissingStrategy = 'mean' | 'median' | 'mode' | 'drop';

export type OutlierStrategy = 'none' | 'iqr' | 'zscore';

export type ScalingMethod = 'none' | 'standard' | 'minmax';

export type DistanceMetric = 'euclidean' | 'manhattan' | 'cosine';

export type ColumnType = 'int64 (ID)' | 'int64' | 'float64' | 'category';

export interface FeatureColumn {
  name: string;
  type: ColumnType;
  missingCount: number;
  selected: boolean;
  isNumeric: boolean;
  isIdentifier: boolean;
  isTarget?: boolean;
}

export type DataCell = string | number | null;
export type DataRow = Record<string, DataCell>;

export interface DatasetInfo {
  id: string;
  name: string;
  label: string;
  format: 'CSV' | 'ARFF' | 'XLSX';
  rows: DataRow[];
  columns: FeatureColumn[];
  duplicateCount: number;
  groundTruthColumn: string | null;
  defaultXAxis: string;
  defaultYAxis: string;
  defaultZAxis: string;
}

export interface PreprocessingConfig {
  missingStrategy: MissingStrategy;
  outlierStrategy: OutlierStrategy;
  scalingMethod: ScalingMethod;
  encodeCategorical: boolean;
  removeDuplicates: boolean;
}

export interface ColumnSummaryStat {
  name: string;
  count: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
}

export interface ProcessedDataset {
  rawName: string;
  totalRawRows: number;
  netRows: number;
  missingBefore: number;
  missingImputed: number;
  duplicatesRemoved: number;
  outliersRemoved: number;
  selectedFeatures: string[];
  numericFeatures: string[];
  encodedColumns: string[];
  matrix: number[][];
  rawNumericValues: number[][];
  groundTruth: number[] | null;
  groundTruthColumn: string | null;
  xValues: number[];
  yValues: number[];
  zValues: number[];
  xLabel: string;
  yLabel: string;
  zLabel: string;
  pcaPoints: Array<{ x: number; y: number }>;
  pcaVariance: [number, number];
  beforeStats: ColumnSummaryStat[];
  afterStats: ColumnSummaryStat[];
}

export interface AlgorithmParams {
  kmeans: {
    k: number;
    initMethod: 'k-means++' | 'random';
    maxIter: number;
  };
  kmedoids: {
    k: number;
    metric: DistanceMetric;
    maxIter: number;
  };
  agnes: {
    nClusters: number;
    linkage: 'Average' | 'Single' | 'Complete' | 'Ward';
    metric: DistanceMetric;
  };
  diana: {
    nClusters: number;
    metric: DistanceMetric;
    splitCriterion: 'diameter' | 'dispersion';
  };
  dbscan: {
    eps: number;
    minSamples: number;
    metric: DistanceMetric;
    autoTune?: boolean;
  };
}

export interface DendrogramMerge {
  left: number;
  right: number;
  distance: number;
  size: number;
}

export interface DendrogramSegment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  cluster: number;
}

export interface DendrogramLayout {
  segments: DendrogramSegment[];
  cutY: number;
  maxHeight: number;
  leafCount: number;
  subtitle: string;
}

export interface AlgorithmRunResult {
  id: AlgorithmId;
  name: string;
  shortLabel: string;
  paramsSummary: string;
  status: 'Completed' | 'Running';
  labels: number[];
  clusterCount: number;
  noiseCount: number;
  centroids2D: Array<{ x: number; y: number; cluster: number }>;
  clusterSizes: Array<{ cluster: number; count: number; avgSilhouette: number | null }>;
  silhouette: number | null;
  daviesBouldin: number | null;
  calinskiHarabasz: number | null;
  ari: number | null;
  nmi: number | null;
  hierarchicalCoeff?: number;
  runtimeMs: number;
  compositeScore: number | null;
  elbowCurve: Array<{ k: number; inertia: number }>;
  elbowMeta?: {
    mode: 'wcss' | 'kdist';
    xLabel: string;
    yLabel: string;
    activeValue?: number;
    subtitle: string;
  };
  silhouetteProfile?: Array<{ cluster: number; scores: number[] }>;
  dendrogramMerges?: DendrogramMerge[];
}

export interface ExperimentRecord {
  id: string;
  algorithmId: AlgorithmId;
  algorithmLabel: string;
  datasetName: string;
  clusterCount: number;
  silhouette: number | null;
  runtimeMs: number;
  status: 'Completed';
  timestamp: string;
}

export interface WorkspaceSettings {
  department: string;
  program: string;
  courseModule: string;
  randomSeed: number;
  precision: 3 | 4;
  autoStandardize: boolean;
  theme: 'dark' | 'light';
}

export interface AutoKEntry {
  k: number;
  silhouette: number | null;
  daviesBouldin: number | null;
  calinskiHarabasz: number | null;
  ari: number | null;
  nmi: number | null;
  score: number | null;
  labels: number[];
}

export interface AutoKAlgorithmSummary {
  algorithmId: AlgorithmId;
  algorithmName: string;
  shortLabel: string;
  bestK: number;
  bestEntry: AutoKEntry;
  entries: AutoKEntry[];
  runtimeMs: number;
}

export interface AutoKRecommendation {
  algorithmId: AlgorithmId;
  algorithmName: string;
  shortLabel: string;
  bestK: number | null;
  clusterCount: number;
  silhouette: number | null;
  daviesBouldin: number | null;
  calinskiHarabasz: number | null;
  ari: number | null;
  nmi: number | null;
  compositeScore: number;
  explanation: string;
  labels: number[];
}

export interface AutoKBenchmarkResult {
  kRange: number[];
  byAlgorithm: AutoKAlgorithmSummary[];
  recommendation: AutoKRecommendation;
  totalDurationMs: number;
}

export interface DbscanGridEntry {
  eps: number;
  minSamples: number;
  clusterCount: number;
  noiseCount: number;
  noiseRatio: number;
  silhouette: number | null;
  daviesBouldin: number | null;
  calinskiHarabasz: number | null;
  score: number | null;
}

export interface DbscanOptimizationResult {
  bestEps: number;
  bestMinSamples: number;
  bestEntry: DbscanGridEntry;
  candidates: DbscanGridEntry[];
  durationMs: number;
}

export type SupervisedAlgorithmId = 'knn' | 'c45' | 'cart';

export type SupervisedTaskType = 'classification' | 'regression';

export interface SupervisedConfig {
  targetColumn: string;
  testRatio: 0.2 | 0.25 | 0.3;
  cvFolds: 3 | 5 | 10;
  taskOverride: 'auto' | SupervisedTaskType;
}

export interface KnnKCandidate {
  k: number;
  cvMean: number;
  cvStd: number;
}

export interface DepthCandidate {
  depth: number;
  cvMean: number;
  cvStd: number;
}

export interface SupervisedParams {
  knn: {
    k: number;
    autoK: boolean;
    metric: 'euclidean' | 'manhattan' | 'cosine';
    weights: 'uniform' | 'distance';
  };
  c45: {
    maxDepth: number;
    autoDepth: boolean;
    minSamplesSplit: number;
    minGainRatio: number;
  };
  cart: {
    maxDepth: number;
    autoDepth: boolean;
    minSamplesSplit: number;
    minSamplesLeaf: number;
  };
}

export interface ClassificationClassMetric {
  label: string;
  precision: number;
  recall: number;
  f1Score: number;
  support: number;
}

export interface RocCurveData {
  classLabel: string;
  auc: number;
  points: Array<{ fpr: number; tpr: number }>;
}

export interface SupervisedSplitData {
  datasetName: string;
  targetColumn: string;
  taskType: SupervisedTaskType;
  testRatio: number;
  cvFolds: number;
  featureNames: string[];
  featureIsNumeric: boolean[];
  classLabels: string[];
  trainSize: number;
  testSize: number;
  // Scaled matrix (fit on train only) for KNN
  XTrainScaled: number[][];
  XTestScaled: number[][];
  // Unscaled encoded matrix for CART
  XTrainNumeric: number[][];
  XTestNumeric: number[][];
  // Typed raw feature rows for C4.5 (keeps categorical strings & raw numbers)
  XTrainRaw: Array<Array<string | number>>;
  XTestRaw: Array<Array<string | number>>;
  yTrain: number[];
  yTest: number[];
}

export interface SupervisedModelResult {
  id: SupervisedAlgorithmId;
  name: string;
  shortLabel: string;
  taskType: SupervisedTaskType;
  paramsSummary: string;
  status: 'Completed';
  runtimeMs: number;
  trainSize: number;
  testSize: number;
  cvFolds: number;
  cvMean: number | null;
  cvStd: number | null;
  // Classification metrics
  accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1Score: number | null;
  rocAuc: number | null;
  confusionMatrix: number[][] | null;
  classLabels: string[];
  classificationReport: ClassificationClassMetric[];
  rocCurves: RocCurveData[];
  // Regression metrics (CART / KNN)
  mae: number | null;
  mse: number | null;
  rmse: number | null;
  r2Score: number | null;
  regressionPoints: Array<{ actual: number; predicted: number }>;
  // Tree inspection / feature importances / KNN Auto-K diagnostics
  treeDepth?: number;
  leafCount?: number;
  rootRuleSummary?: string;
  featureImportances?: Array<{ feature: string; importance: number }>;
  selectedK?: number;
  autoKSelected?: boolean;
  kSearchResults?: KnnKCandidate[];
  selectedMaxDepth?: number;
  autoDepthSelected?: boolean;
  depthSearchResults?: DepthCandidate[];
  note?: string;
}

export interface SupervisedExperimentRecord {
  id: string;
  algorithmId: SupervisedAlgorithmId;
  algorithmLabel: string;
  datasetName: string;
  targetColumn: string;
  taskType: SupervisedTaskType;
  primaryMetricLabel: string;
  primaryMetricValue: string;
  runtimeMs: number;
  timestamp: string;
}
