import React, { useMemo, useState } from 'react';
import {
  FileQuestion,
  FolderOpen,
  Search,
  Sparkles,
  UploadCloud,
} from 'lucide-react';
import { DatasetInfo, PageId, ProcessedDataset } from '../types/clustering';
import { parseUploadedDataset } from '../data/datasets';

interface DatasetPageProps {
  datasets: DatasetInfo[];
  activeDataset: DatasetInfo;
  processed: ProcessedDataset;
  onSelectDataset: (id: string) => void;
  onUploadDataset: (newDataset: DatasetInfo) => void;
  onUpdateGroundTruth: (col: string | null) => void;
  onNavigate: (page: PageId) => void;
  onToast: (msg: string) => void;
}

export const DatasetPage: React.FC<DatasetPageProps> = ({
  datasets,
  activeDataset,
  processed,
  onSelectDataset,
  onUploadDataset,
  onUpdateGroundTruth,
  onNavigate,
  onToast,
}) => {
  const [showEmpty, setShowEmpty] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [searchTerm, setSearchTerm] = useState('');
  const [pageIdx, setPageIdx] = useState(0);

  const totalMissing = activeDataset.columns.reduce((sum, c) => sum + c.missingCount, 0);
  const totalCells = activeDataset.rows.length * Math.max(1, activeDataset.columns.length);
  const missingPct = ((totalMissing / totalCells) * 100).toFixed(2);

  const numericColumns = activeDataset.columns.filter((c) => c.isNumeric);
  const categoricalColumns = activeDataset.columns.filter((c) => !c.isNumeric);

  const handleFile = async (file: File) => {
    const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
    if (ext === 'xlsx' || ext === 'xls') {
      onToast(
        'Excel binary parsing requires the Python/openpyxl backend; export as CSV/ARFF for instant browser preview or switch to Cars / Iris / Absenteeism.'
      );
      return;
    }
    try {
      const text = await file.text();
      const parsed = parseUploadedDataset(file.name, text);
      onUploadDataset(parsed);
      setShowEmpty(false);
      setPageIdx(0);
      onToast(`Loaded ${parsed.name} (${parsed.rows.length.toLocaleString()} rows × ${parsed.columns.length} columns).`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Unable to parse dataset file.');
    }
  };

  const filteredRows = useMemo(() => {
    if (!searchTerm.trim()) return activeDataset.rows;
    const q = searchTerm.toLowerCase();
    return activeDataset.rows.filter((row) =>
      activeDataset.columns.some((col) =>
        String(row[col.name] ?? '').toLowerCase().includes(q)
      )
    );
  }, [activeDataset, searchTerm]);

  const pageSize = 8;
  const maxPage = Math.max(0, Math.ceil(filteredRows.length / pageSize) - 1);
  const clampedPage = Math.min(pageIdx, maxPage);
  const pageRows = filteredRows.slice(clampedPage * pageSize, (clampedPage + 1) * pageSize);

  return (
    <div className="flex flex-col gap-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-headline text-[24px] font-bold text-on-surface">
            Dataset Management
          </h1>
          <p className="text-[14px] text-on-surface-variant">
            Upload CSV, Excel, or ARFF datasets, switch built-in TP N°4 benchmarks, inspect missing values, and review descriptive statistics.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => setShowEmpty((p) => !p)}
            className="px-3.5 py-2 rounded bg-surface-elevated border border-border-strong text-on-surface-variant hover:text-on-surface font-label text-[12px] font-medium transition-colors duration-150 whitespace-nowrap"
          >
            {showEmpty ? 'Show Active Dataset' : 'Toggle Empty State'}
          </button>
          <button
            type="button"
            onClick={() => onNavigate('preprocessing')}
            className="inline-flex items-center gap-2 px-4 py-2 rounded bg-primary text-on-primary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150 whitespace-nowrap"
          >
            <Sparkles className="w-4 h-4" />
            <span>Go to Preprocessing</span>
          </button>
        </div>
      </div>

      {/* Built-in & Uploaded Dataset Switcher */}
      <section className="bg-surface-card border border-border-subtle rounded-lg p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-label text-[12px] font-semibold text-on-surface-variant mr-2">
            Available Datasets:
          </span>
          {datasets.map((ds) => {
            const active = ds.id === activeDataset.id;
            return (
              <button
                key={ds.id}
                type="button"
                onClick={() => {
                  onSelectDataset(ds.id);
                  setShowEmpty(false);
                  setPageIdx(0);
                }}
                className={`px-3 py-1.5 rounded text-[13px] font-medium transition-colors duration-150 whitespace-nowrap ${
                  active
                    ? 'bg-primary text-on-primary'
                    : 'bg-surface-elevated border border-border-subtle text-on-surface-variant hover:text-on-surface'
                }`}
              >
                {ds.label} ({ds.rows.length})
              </button>
            );
          })}
        </div>
        <span className="font-mono text-[12px] text-secondary shrink-0">
          Format: {activeDataset.format} · {activeDataset.name}
        </span>
      </section>

      {/* Drag & Drop Upload Zone */}
      <section
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          const file = e.dataTransfer.files?.[0];
          if (file) void handleFile(file);
        }}
        className={`bg-surface-card border-2 border-dashed rounded-lg p-7 text-center flex flex-col items-center gap-3 transition-colors duration-150 ${
          isDragging ? 'border-primary bg-primary/5' : 'border-border-strong hover:border-primary/70'
        }`}
      >
        <div className="w-12 h-12 rounded-full bg-primary/15 text-secondary flex items-center justify-center">
          <UploadCloud className="w-6 h-6" />
        </div>
        <div className="flex flex-col gap-1">
          <h2 className="font-headline text-[16px] font-semibold text-on-surface">
            Drag and drop your dataset file here
          </h2>
          <p className="text-[13px] text-on-surface-variant">
            Supports .csv, .xlsx, .xls, and .arff datasets
          </p>
        </div>
        <label className="mt-1 inline-flex items-center gap-2 px-4 py-2 rounded bg-surface-elevated border border-border-strong text-on-surface font-label text-[14px] font-semibold hover:bg-surface-hover cursor-pointer transition-colors duration-150">
          <FolderOpen className="w-4 h-4" />
          <span>Browse Files</span>
          <input
            type="file"
            accept=".csv,.xlsx,.xls,.arff"
            className="sr-only"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void handleFile(file);
            }}
          />
        </label>
      </section>

      {showEmpty ? (
        <section className="bg-surface-card border border-border-subtle rounded-lg p-12 text-center flex flex-col items-center gap-3">
          <div className="w-12 h-12 rounded-full bg-surface-elevated text-on-surface-variant flex items-center justify-center">
            <FileQuestion className="w-6 h-6" />
          </div>
          <h2 className="font-headline text-[16px] font-semibold text-on-surface">No dataset loaded</h2>
          <p className="text-[13px] text-on-surface-variant max-w-md">
            Upload a CSV, Excel, or ARFF file above or select Iris, Cars, or Absenteeism at Work to inspect schema quality and run clustering algorithms.
          </p>
          <button
            type="button"
            onClick={() => setShowEmpty(false)}
            className="mt-2 px-4 py-2 rounded bg-primary text-on-primary text-[13px] font-semibold"
          >
            Restore Active Dataset
          </button>
        </section>
      ) : (
        <div className="flex flex-col gap-6">
          {/* Summary Metrics */}
          <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-surface-card border border-border-subtle rounded-lg p-4">
              <span className="font-label text-[12px] text-on-surface-variant">Total Rows</span>
              <p className="font-headline text-[20px] font-semibold text-on-surface tabular-nums mt-1">
                {activeDataset.rows.length.toLocaleString()}
              </p>
            </div>
            <div className="bg-surface-card border border-border-subtle rounded-lg p-4">
              <span className="font-label text-[12px] text-on-surface-variant">Columns (Num / Cat)</span>
              <p className="font-headline text-[20px] font-semibold text-on-surface tabular-nums mt-1">
                {activeDataset.columns.length} ({numericColumns.length} / {categoricalColumns.length})
              </p>
            </div>
            <div className="bg-surface-card border border-border-subtle rounded-lg p-4">
              <span className="font-label text-[12px] text-on-surface-variant">Missing Values</span>
              <p className="font-headline text-[20px] font-semibold text-warning tabular-nums mt-1">
                {totalMissing} ({missingPct}%)
              </p>
            </div>
            <div className="bg-surface-card border border-border-subtle rounded-lg p-4">
              <span className="font-label text-[12px] text-on-surface-variant">Duplicate Rows</span>
              <p className="font-headline text-[20px] font-semibold text-secondary tabular-nums mt-1">
                {activeDataset.duplicateCount} rows
              </p>
            </div>
          </section>

          {/* Column Schema + Descriptive Statistics */}
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <article className="lg:col-span-5 bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4">
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                  Schema & Ground-Truth Target
                </h2>
                <span className="font-mono text-[12px] text-secondary">
                  {activeDataset.columns.length} cols
                </span>
              </div>

              <label className="flex flex-col gap-1.5">
                <span className="font-label text-[12px] font-medium text-on-surface-variant">
                  Ground-Truth Column (used only for ARI & NMI)
                </span>
                <select
                  value={activeDataset.groundTruthColumn ?? ''}
                  onChange={(e) => onUpdateGroundTruth(e.target.value || null)}
                  className="rounded bg-surface-canvas border border-border-strong px-3 py-2 text-[13px] text-on-surface focus:border-primary focus:outline-none"
                >
                  <option value="">None (Unsupervised — ARI/NMI = N/A)</option>
                  {activeDataset.columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name} ({c.type})
                    </option>
                  ))}
                </select>
              </label>

              <div className="border border-border-subtle rounded-md overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead className="bg-surface-elevated border-b border-border-subtle">
                    <tr>
                      <th className="px-3 py-2.5 text-[12px] font-medium text-on-surface-variant">Column</th>
                      <th className="px-3 py-2.5 text-[12px] font-medium text-on-surface-variant">Type</th>
                      <th className="px-3 py-2.5 text-[12px] font-medium text-on-surface-variant text-right">Missing</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border-subtle font-mono text-[12px]">
                    {activeDataset.columns.map((col) => (
                      <tr key={col.name} className="hover:bg-surface-elevated/50">
                        <td className="px-3 py-2 text-on-surface">{col.name}</td>
                        <td className="px-3 py-2 text-secondary">{col.type}</td>
                        <td
                          className={`px-3 py-2 text-right tabular-nums ${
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

            <article className="lg:col-span-7 bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-4">
              <div className="flex items-center justify-between">
                <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                  Descriptive Statistics (Raw Numeric Features)
                </h2>
                <span className="text-[12px] text-on-surface-variant">Computed live</span>
              </div>

              <div className="border border-border-subtle rounded-md overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead className="bg-surface-elevated border-b border-border-subtle">
                    <tr>
                      <th className="px-3.5 py-2.5 text-[12px] font-medium text-on-surface-variant">Feature</th>
                      <th className="px-3.5 py-2.5 text-[12px] font-medium text-on-surface-variant text-right">Count</th>
                      <th className="px-3.5 py-2.5 text-[12px] font-medium text-on-surface-variant text-right">Mean</th>
                      <th className="px-3.5 py-2.5 text-[12px] font-medium text-on-surface-variant text-right">Std</th>
                      <th className="px-3.5 py-2.5 text-[12px] font-medium text-on-surface-variant text-right">Min</th>
                      <th className="px-3.5 py-2.5 text-[12px] font-medium text-on-surface-variant text-right">Max</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border-subtle font-mono text-[12px] tabular-nums">
                    {processed.beforeStats.map((st) => (
                      <tr key={st.name} className="hover:bg-surface-elevated/50">
                        <td className="px-3.5 py-2.5 text-on-surface font-medium">{st.name}</td>
                        <td className="px-3.5 py-2.5 text-right text-on-surface-variant">{st.count}</td>
                        <td className="px-3.5 py-2.5 text-right text-secondary">
                          {st.mean !== null ? st.mean.toFixed(2) : 'N/A'}
                        </td>
                        <td className="px-3.5 py-2.5 text-right text-on-surface">
                          {st.std !== null ? st.std.toFixed(2) : 'N/A'}
                        </td>
                        <td className="px-3.5 py-2.5 text-right text-on-surface-variant">
                          {st.min !== null ? st.min.toFixed(2) : 'N/A'}
                        </td>
                        <td className="px-3.5 py-2.5 text-right text-on-surface-variant">
                          {st.max !== null ? st.max.toFixed(2) : 'N/A'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </article>
          </section>

          {/* Interactive Dataset Preview */}
          <section className="flex flex-col gap-3">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <h2 className="font-headline text-[16px] font-semibold text-on-surface">
                Interactive Dataset Preview
              </h2>
              <div className="flex items-center gap-3">
                <div className="relative">
                  <Search className="w-4 h-4 text-on-surface-variant absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={searchTerm}
                    onChange={(e) => {
                      setSearchTerm(e.target.value);
                      setPageIdx(0);
                    }}
                    placeholder="Filter rows..."
                    className="pl-9 pr-3 py-1.5 rounded bg-surface-card border border-border-strong text-[13px] text-on-surface placeholder:text-on-surface-variant focus:border-primary focus:outline-none"
                  />
                </div>
                <span className="font-mono text-[12px] text-on-surface-variant tabular-nums whitespace-nowrap">
                  {filteredRows.length === 0
                    ? '0 rows'
                    : `Rows ${clampedPage * pageSize + 1}–${Math.min(
                        (clampedPage + 1) * pageSize,
                        filteredRows.length
                      )} of ${filteredRows.length}`}
                </span>
              </div>
            </div>

            <div className="bg-surface-card border border-border-subtle rounded-lg overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead className="bg-surface-elevated border-b border-border-subtle">
                  <tr>
                    {activeDataset.columns.map((col) => (
                      <th
                        key={col.name}
                        scope="col"
                        className="px-4 py-3 font-label text-[12px] font-medium text-on-surface-variant whitespace-nowrap"
                      >
                        {col.name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-subtle font-mono text-[12px] tabular-nums">
                  {pageRows.map((row, rIdx) => (
                    <tr key={rIdx} className="hover:bg-surface-elevated/60">
                      {activeDataset.columns.map((col) => {
                        const val = row[col.name];
                        return (
                          <td
                            key={col.name}
                            className={`px-4 py-2.5 whitespace-nowrap ${
                              val === null || val === undefined
                                ? 'text-warning italic'
                                : col.isTarget
                                  ? 'text-secondary font-body'
                                  : col.isNumeric
                                    ? 'text-on-surface'
                                    : 'text-on-surface font-body'
                            }`}
                          >
                            {val === null || val === undefined ? 'NaN' : String(val)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {maxPage > 0 && (
              <div className="flex items-center justify-end gap-2">
                <button
                  type="button"
                  disabled={clampedPage === 0}
                  onClick={() => setPageIdx((p) => Math.max(0, p - 1))}
                  className="px-3 py-1.5 rounded bg-surface-card border border-border-subtle text-[12px] text-on-surface disabled:opacity-40"
                >
                  Previous
                </button>
                <span className="font-mono text-[12px] text-on-surface-variant tabular-nums">
                  Page {clampedPage + 1} / {maxPage + 1}
                </span>
                <button
                  type="button"
                  disabled={clampedPage >= maxPage}
                  onClick={() => setPageIdx((p) => Math.min(maxPage, p + 1))}
                  className="px-3 py-1.5 rounded bg-surface-card border border-border-subtle text-[12px] text-on-surface disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
};
