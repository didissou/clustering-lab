import { DataRow, DatasetInfo, FeatureColumn } from '../types/clustering';
import {
  BREAST_CSV,
  ECOLI_CSV,
  HEART_CSV,
  HEPATITIS_CSV,
  HORSE_COLIC_CSV,
  IRIS_1_CSV,
} from './attachedDatasetsRaw';

function createRng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function gaussian(rng: () => number, mean: number, std: number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return mean + z * std;
}

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

export function generateIrisDataset(): DatasetInfo {
  const rng = createRng(4211);
  const profiles = [
    { name: 'Iris-setosa', sl: [5.01, 0.34], sw: [3.43, 0.37], pl: [1.46, 0.17], pw: [0.25, 0.10] },
    { name: 'Iris-versicolor', sl: [5.94, 0.48], sw: [2.77, 0.31], pl: [4.26, 0.44], pw: [1.33, 0.19] },
    { name: 'Iris-virginica', sl: [6.59, 0.52], sw: [2.97, 0.32], pl: [5.55, 0.50], pw: [2.03, 0.25] },
  ];

  const rows: DataRow[] = [];
  for (let i = 0; i < 150; i++) {
    const p = profiles[Math.floor(i / 50)];
    rows.push({
      SepalLengthCm: Number(clamp(gaussian(rng, p.sl[0], p.sl[1]), 4.3, 7.9).toFixed(2)),
      SepalWidthCm: Number(clamp(gaussian(rng, p.sw[0], p.sw[1]), 2.0, 4.4).toFixed(2)),
      PetalLengthCm: Number(clamp(gaussian(rng, p.pl[0], p.pl[1]), 1.0, 6.9).toFixed(2)),
      PetalWidthCm: Number(clamp(gaussian(rng, p.pw[0], p.pw[1]), 0.1, 2.5).toFixed(2)),
      Species: p.name,
    });
  }

  return {
    id: 'iris',
    name: 'iris.csv',
    label: 'Iris',
    format: 'CSV',
    rows,
    columns: [
      { name: 'SepalLengthCm', type: 'float64', missingCount: 0, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'SepalWidthCm', type: 'float64', missingCount: 0, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'PetalLengthCm', type: 'float64', missingCount: 0, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'PetalWidthCm', type: 'float64', missingCount: 0, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'Species', type: 'category', missingCount: 0, selected: false, isNumeric: false, isIdentifier: false, isTarget: true },
    ],
    duplicateCount: 0,
    groundTruthColumn: 'Species',
    defaultXAxis: 'PetalLengthCm',
    defaultYAxis: 'PetalWidthCm',
    defaultZAxis: 'SepalLengthCm',
  };
}

export function generateCarsDataset(): DatasetInfo {
  const rng = createRng(8842);
  const origins = [
    { name: 'USA', cyl: [8, 6], mpg: [15.5, 2.8], disp: [340, 55], hp: [162, 28], weight: [4120, 420], acc: [12.8, 1.7] },
    { name: 'Europe', cyl: [4, 5], mpg: [28.2, 4.2], disp: [115, 22], hp: [82, 16], weight: [2420, 310], acc: [16.4, 2.1] },
    { name: 'Japan', cyl: [4, 4], mpg: [31.5, 4.4], disp: [104, 18], hp: [76, 14], weight: [2190, 260], acc: [16.1, 1.8] },
  ];

  const rows: DataRow[] = [];
  for (let i = 0; i < 388; i++) {
    const cls = i % 3;
    const o = origins[cls];
    rows.push({
      CarID: 2001 + i,
      MPG: Number(clamp(gaussian(rng, o.mpg[0], o.mpg[1]), 10, 46).toFixed(1)),
      Cylinders: o.cyl[rng() > 0.25 ? 0 : 1],
      Displacement: Number(clamp(gaussian(rng, o.disp[0], o.disp[1]), 68, 455).toFixed(0)),
      Horsepower: Number(clamp(gaussian(rng, o.hp[0], o.hp[1]), 46, 230).toFixed(0)),
      Weight: Math.round(clamp(gaussian(rng, o.weight[0], o.weight[1]), 1613, 5140)),
      Acceleration: Number(clamp(gaussian(rng, o.acc[0], o.acc[1]), 8.0, 24.8).toFixed(1)),
      Origin: o.name,
    });
  }

  // Inject 6 missing values in Horsepower & 4 exact duplicates = 392 rows
  [14, 72, 138, 211, 289, 341].forEach((idx) => {
    rows[idx].Horsepower = null;
  });
  [5, 19, 33, 47].forEach((idx) => {
    rows.push({ ...rows[idx] });
  });

  return {
    id: 'cars',
    name: 'cars.csv',
    label: 'Cars',
    format: 'CSV',
    rows,
    columns: [
      { name: 'CarID', type: 'int64 (ID)', missingCount: 0, selected: false, isNumeric: true, isIdentifier: true },
      { name: 'MPG', type: 'float64', missingCount: 0, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'Cylinders', type: 'int64', missingCount: 0, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'Displacement', type: 'float64', missingCount: 0, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'Horsepower', type: 'float64', missingCount: 6, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'Weight', type: 'int64', missingCount: 0, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'Acceleration', type: 'float64', missingCount: 0, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'Origin', type: 'category', missingCount: 0, selected: false, isNumeric: false, isIdentifier: false, isTarget: true },
    ],
    duplicateCount: 4,
    groundTruthColumn: 'Origin',
    defaultXAxis: 'Weight',
    defaultYAxis: 'MPG',
    defaultZAxis: 'Horsepower',
  };
}

export function generateAbsenteeismDataset(): DatasetInfo {
  const rng = createRng(7319);
  const segments = [
    { label: 'Low_Absence', trans: [155, 22], dist: [14, 5], age: [31, 4.5], bmi: [23.5, 2.2], hours: [2.5, 1.2], workload: [242, 18] },
    { label: 'Moderate_Medical', trans: [235, 28], dist: [28, 7], age: [38, 5.0], bmi: [27.0, 2.6], hours: [8.0, 2.4], workload: [278, 22] },
    { label: 'High_Commute', trans: [330, 32], dist: [44, 8], age: [45, 5.5], bmi: [30.2, 2.8], hours: [16.5, 4.5], workload: [315, 26] },
    { label: 'Extended_Leave', trans: [215, 25], dist: [22, 6], age: [41, 4.8], bmi: [26.4, 2.4], hours: [36.0, 7.5], workload: [260, 20] },
  ];

  const rows: DataRow[] = [];
  for (let i = 0; i < 734; i++) {
    const segIdx = i < 230 ? 0 : i < 460 ? 1 : i < 610 ? 2 : 3;
    const s = segments[segIdx];
    rows.push({
      EmployeeID: 1 + (i % 36),
      ReasonCode: segIdx === 0 ? 23 : segIdx === 1 ? 13 : segIdx === 2 ? 27 : 19,
      TransportationExpense: Math.round(clamp(gaussian(rng, s.trans[0], s.trans[1]), 118, 388)),
      DistanceToWork: Math.round(clamp(gaussian(rng, s.dist[0], s.dist[1]), 5, 52)),
      Age: Math.round(clamp(gaussian(rng, s.age[0], s.age[1]), 27, 58)),
      WorkLoadAvg: Math.round(clamp(gaussian(rng, s.workload[0], s.workload[1]), 205, 378)),
      BodyMassIndex: Number(clamp(gaussian(rng, s.bmi[0], s.bmi[1]), 19, 38).toFixed(1)),
      AbsenteeismHours: Math.round(clamp(gaussian(rng, s.hours[0], s.hours[1]), 0, 64)),
      EducationLevel: rng() > 0.35 ? 'High School' : 'Graduate',
      RiskSegment: s.label,
    });
  }

  // Inject 14 missing values and 6 duplicate rows = 740 rows
  [15, 92, 184, 305, 512].forEach((idx) => {
    rows[idx].BodyMassIndex = null;
  });
  [28, 141, 267, 419, 588, 690].forEach((idx) => {
    rows[idx].TransportationExpense = null;
  });
  [64, 333, 618].forEach((idx) => {
    rows[idx].AbsenteeismHours = null;
  });
  [10, 22, 34, 48, 61, 75].forEach((idx) => {
    rows.push({ ...rows[idx] });
  });

  return {
    id: 'absenteeism',
    name: 'Absenteeism_at_work.csv',
    label: 'Absenteeism at Work',
    format: 'CSV',
    rows,
    columns: [
      { name: 'EmployeeID', type: 'int64 (ID)', missingCount: 0, selected: false, isNumeric: true, isIdentifier: true },
      { name: 'ReasonCode', type: 'int64', missingCount: 0, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'TransportationExpense', type: 'int64', missingCount: 6, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'DistanceToWork', type: 'int64', missingCount: 0, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'Age', type: 'int64', missingCount: 0, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'WorkLoadAvg', type: 'int64', missingCount: 0, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'BodyMassIndex', type: 'float64', missingCount: 5, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'AbsenteeismHours', type: 'int64', missingCount: 3, selected: true, isNumeric: true, isIdentifier: false },
      { name: 'EducationLevel', type: 'category', missingCount: 0, selected: true, isNumeric: false, isIdentifier: false },
      { name: 'RiskSegment', type: 'category', missingCount: 0, selected: false, isNumeric: false, isIdentifier: false, isTarget: true },
    ],
    duplicateCount: 6,
    groundTruthColumn: 'RiskSegment',
    defaultXAxis: 'TransportationExpense',
    defaultYAxis: 'AbsenteeismHours',
    defaultZAxis: 'Age',
  };
}

function createBuiltinCsvDataset(opts: {
  id: string;
  fileName: string;
  label: string;
  csv: string;
  groundTruthColumn: string;
  identifierColumns?: string[];
  defaultXAxis: string;
  defaultYAxis: string;
  defaultZAxis: string;
}): DatasetInfo {
  const parsed = parseUploadedDataset(opts.fileName, opts.csv);
  const idSet = new Set(opts.identifierColumns ?? []);
  const columns: FeatureColumn[] = parsed.columns.map((c) => {
    const isTarget = c.name === opts.groundTruthColumn;
    const isIdentifier = c.isIdentifier || idSet.has(c.name);
    const nonNull = parsed.rows.length - c.missingCount;
    return {
      ...c,
      type: isIdentifier ? 'int64 (ID)' : c.type,
      isTarget,
      isIdentifier,
      selected: !isTarget && !isIdentifier && nonNull > 0,
    };
  });

  return {
    ...parsed,
    id: opts.id,
    name: opts.fileName,
    label: opts.label,
    format: 'CSV',
    columns,
    groundTruthColumn: opts.groundTruthColumn,
    defaultXAxis: opts.defaultXAxis,
    defaultYAxis: opts.defaultYAxis,
    defaultZAxis: opts.defaultZAxis,
  };
}

export const BUILTIN_DATASETS: DatasetInfo[] = [
  generateAbsenteeismDataset(),
  generateIrisDataset(),
  generateCarsDataset(),
  createBuiltinCsvDataset({
    id: 'ecoli',
    fileName: 'ecoli.csv',
    label: 'E. coli',
    csv: ECOLI_CSV,
    groundTruthColumn: 'class',
    defaultXAxis: 'mcg',
    defaultYAxis: 'gvh',
    defaultZAxis: 'alm1',
  }),
  createBuiltinCsvDataset({
    id: 'breast',
    fileName: 'breast.csv',
    label: 'Breast Cancer',
    csv: BREAST_CSV,
    groundTruthColumn: 'diagnosis',
    defaultXAxis: 'radius_mean',
    defaultYAxis: 'perimeter_mean',
    defaultZAxis: 'concavity_mean',
  }),
  createBuiltinCsvDataset({
    id: 'horse-colic',
    fileName: 'horse-colic.csv',
    label: 'Horse Colic',
    csv: HORSE_COLIC_CSV,
    groundTruthColumn: 'outcome',
    identifierColumns: ['Hospital Number'],
    defaultXAxis: 'rectal temperature',
    defaultYAxis: 'pulse',
    defaultZAxis: 'packed cell volume',
  }),
  createBuiltinCsvDataset({
    id: 'iris-1',
    fileName: 'IRIS_1.csv',
    label: 'Iris (Numeric)',
    csv: IRIS_1_CSV,
    groundTruthColumn: 'species',
    defaultXAxis: 'petal_length',
    defaultYAxis: 'petal_width',
    defaultZAxis: 'sepal_length',
  }),
  createBuiltinCsvDataset({
    id: 'hepatitis',
    fileName: 'hepatitis.csv',
    label: 'Hepatitis',
    csv: HEPATITIS_CSV,
    groundTruthColumn: 'class',
    defaultXAxis: 'age',
    defaultYAxis: 'bilirubin',
    defaultZAxis: 'albumin',
  }),
  createBuiltinCsvDataset({
    id: 'heart',
    fileName: 'heart.csv',
    label: 'Heart Disease',
    csv: HEART_CSV,
    groundTruthColumn: 'output',
    defaultXAxis: 'age',
    defaultYAxis: 'thalachh',
    defaultZAxis: 'chol',
  }),
];

function splitDelimitedLine(line: string, sep: string): string[] {
  const result: string[] = [];
  let cur = '';
  let inQuotes = false;
  let quoteChar = '';
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === quoteChar) {
        if (i + 1 < line.length && line[i + 1] === quoteChar) {
          cur += quoteChar;
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cur += ch;
      }
    } else if (ch === '"' || ch === "'") {
      inQuotes = true;
      quoteChar = ch;
    } else if (ch === sep) {
      result.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  result.push(cur.trim());
  return result;
}

export function parseUploadedDataset(fileName: string, content: string): DatasetInfo {
  const lower = fileName.toLowerCase();
  const rawHeaders: string[] = [];
  const rawLines: string[][] = [];

  if (lower.endsWith('.arff')) {
    const lines = content.split(/\r?\n/);
    let inData = false;
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line || line.startsWith('%')) continue;
      if (!inData) {
        const attrMatch = line.match(
          /^@attribute\s+(?:'((?:\\.|[^'])*)'|"((?:\\.|[^"])*)"|([^\s{]+))/i
        );
        if (attrMatch) {
          const name = (attrMatch[1] ?? attrMatch[2] ?? attrMatch[3] ?? '').replace(/\\(['"])/g, '$1').trim();
          rawHeaders.push(name);
        } else if (/^@data\b/i.test(line)) {
          inData = true;
        }
      } else if (line.startsWith('{') && line.endsWith('}')) {
        // Sparse ARFF instance: {idx val, idx val, ...}
        const sparseParts = new Array(rawHeaders.length).fill('0');
        const inner = line.slice(1, -1).trim();
        if (inner.length > 0) {
          for (const token of splitDelimitedLine(inner, ',')) {
            const sp = token.match(/^(\d+)\s+(.+)$/);
            if (sp) {
              const colIdx = Number(sp[1]);
              if (colIdx >= 0 && colIdx < rawHeaders.length) {
                sparseParts[colIdx] = sp[2].trim().replace(/^['"]|['"]$/g, '');
              }
            }
          }
        }
        if (rawHeaders.length > 0) rawLines.push(sparseParts);
      } else {
        const parts = splitDelimitedLine(line, ',');
        if (parts.length === rawHeaders.length) rawLines.push(parts);
      }
    }
  } else {
    const lines = content.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) {
      throw new Error('Dataset must include a header row and at least one data record.');
    }
    const sep = lines[0].includes(';') && !lines[0].includes(',') ? ';' : ',';
    rawHeaders.push(...splitDelimitedLine(lines[0], sep));
    for (let i = 1; i < lines.length; i++) {
      const parts = splitDelimitedLine(lines[i], sep);
      if (parts.length === rawHeaders.length) {
        rawLines.push(parts);
      }
    }
  }

  // Guarantee unique non-empty column names so React keys and row lookups never collide
  const seenHeaders = new Map<string, number>();
  const headers: string[] = rawHeaders.map((rawH, idx) => {
    const base = rawH.trim() || `col_${idx + 1}`;
    const count = seenHeaders.get(base) ?? 0;
    seenHeaders.set(base, count + 1);
    return count === 0 ? base : `${base}_${count + 1}`;
  });

  if (headers.length === 0 || rawLines.length === 0) {
    throw new Error('No valid tabular records found in the uploaded file.');
  }

  const rows: DataRow[] = [];
  const missingCounts: Record<string, number> = {};
  const numericVotes: Record<string, number> = {};
  const floatVotes: Record<string, number> = {};

  headers.forEach((h) => {
    missingCounts[h] = 0;
    numericVotes[h] = 0;
    floatVotes[h] = 0;
  });

  const seenRowKeys = new Set<string>();
  let duplicateCount = 0;

  for (const parts of rawLines) {
    const row: DataRow = {};
    const keyParts: string[] = [];
    headers.forEach((h, idx) => {
      const raw = parts[idx];
      keyParts.push(raw);
      if (raw === '' || raw === '?' || raw.toLowerCase() === 'nan' || raw.toLowerCase() === 'null') {
        row[h] = null;
        missingCounts[h] += 1;
      } else {
        const num = Number(raw);
        if (!Number.isNaN(num) && Number.isFinite(num)) {
          row[h] = num;
          numericVotes[h] += 1;
          if (!Number.isInteger(num)) floatVotes[h] += 1;
        } else {
          row[h] = raw;
        }
      }
    });
    const key = keyParts.join('|');
    if (seenRowKeys.has(key)) {
      duplicateCount += 1;
    } else {
      seenRowKeys.add(key);
    }
    rows.push(row);
  }

  const columns: FeatureColumn[] = headers.map((h, idx) => {
    const nonNull = rows.length - missingCounts[h];
    const isNumeric = nonNull > 0 && numericVotes[h] >= nonNull * 0.85;
    const isId = idx === 0 && /^(id|.*id|index)$/i.test(h);
    const isLikelyTarget = /^(species|class|label|target|origin|category|segment|diagnosis|outcome|output)$/i.test(h);
    const type = isId
      ? 'int64 (ID)'
      : !isNumeric
        ? 'category'
        : floatVotes[h] > 0
          ? 'float64'
          : 'int64';
    return {
      name: h,
      type,
      missingCount: missingCounts[h],
      selected: !isId && !isLikelyTarget && nonNull > 0,
      isNumeric,
      isIdentifier: isId,
      isTarget: isLikelyTarget,
    };
  });

  const targetCol = columns.find((c) => c.isTarget)?.name ?? null;
  const numericCols = columns.filter((c) => c.isNumeric && !c.isIdentifier).map((c) => c.name);
  const fallbackCols = columns.map((c) => c.name);

  return {
    id: `upload-${Date.now()}`,
    name: fileName,
    label: fileName.replace(/\.(csv|arff|xlsx|xls)$/i, ''),
    format: lower.endsWith('.arff') ? 'ARFF' : lower.endsWith('.xlsx') || lower.endsWith('.xls') ? 'XLSX' : 'CSV',
    rows,
    columns,
    duplicateCount,
    groundTruthColumn: targetCol,
    defaultXAxis: numericCols[0] || fallbackCols[0],
    defaultYAxis: numericCols[1] || numericCols[0] || fallbackCols[0],
    defaultZAxis: numericCols[2] || numericCols[0] || fallbackCols[0],
  };
}
