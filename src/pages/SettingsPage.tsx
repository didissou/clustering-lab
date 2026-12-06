import React, { useState } from 'react';
import { Save } from 'lucide-react';
import { WorkspaceSettings } from '../types/clustering';

interface SettingsPageProps {
  settings: WorkspaceSettings;
  onSaveSettings: (next: WorkspaceSettings) => void;
}

export const SettingsPage: React.FC<SettingsPageProps> = ({ settings, onSaveSettings }) => {
  const [draft, setDraft] = useState<WorkspaceSettings>(settings);

  const handleSave = () => {
    const parts = draft.authorName.trim().split(/\s+/);
    const initials =
      parts.length >= 2
        ? `${parts[0][0]}${parts[1][0]}`.toUpperCase()
        : draft.authorName.slice(0, 2).toUpperCase() || 'AK';
    onSaveSettings({ ...draft, initials });
  };

  return (
    <div className="flex flex-col gap-6 max-w-4xl w-full mx-auto">
      <div>
        <h1 className="font-headline text-[24px] font-bold text-on-surface">Workspace Settings</h1>
        <p className="text-[14px] text-on-surface-variant">
          Configure studio appearance, reproducibility seeds, and academic profile metadata.
        </p>
      </div>

      {/* Profile Block */}
      <section className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <div className="w-14 h-14 rounded-full bg-primary/20 border border-primary/40 text-on-primary-container flex items-center justify-center font-headline text-[20px] font-semibold shrink-0">
            {draft.initials}
          </div>
          <div>
            <h2 className="font-headline text-[16px] font-semibold text-on-surface">
              {draft.authorName}
            </h2>
            <p className="text-[13px] text-on-surface-variant">
              {draft.department} · {draft.program} · {draft.courseModule}
            </p>
          </div>
        </div>
        <span className="font-label text-[12px] font-semibold text-secondary">
          Academic Workspace
        </span>
      </section>

      {/* Profile & Reproducibility */}
      <section className="bg-surface-card border border-border-subtle rounded-lg p-6 flex flex-col gap-5">
        <h2 className="font-headline text-[16px] font-semibold text-on-surface">
          Academic Metadata & Compute Reproducibility
        </h2>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <label className="flex flex-col gap-1.5">
            <span className="font-label text-[12px] font-medium text-on-surface">Student / Author Name</span>
            <input
              type="text"
              value={draft.authorName}
              onChange={(e) => setDraft({ ...draft, authorName: e.target.value })}
              className="rounded bg-surface-canvas border border-border-strong px-3.5 py-2 text-[13px] text-on-surface focus:border-primary focus:outline-none"
            />
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="font-label text-[12px] font-medium text-on-surface">Department</span>
            <input
              type="text"
              value={draft.department}
              onChange={(e) => setDraft({ ...draft, department: e.target.value })}
              className="rounded bg-surface-canvas border border-border-strong px-3.5 py-2 text-[13px] text-on-surface focus:border-primary focus:outline-none"
            />
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="font-label text-[12px] font-medium text-on-surface">Random State Seed</span>
            <input
              type="number"
              value={draft.randomSeed}
              onChange={(e) =>
                setDraft({ ...draft, randomSeed: Number(e.target.value) || 42 })
              }
              className="rounded bg-surface-canvas border border-border-strong px-3.5 py-2 font-mono text-[12px] text-on-surface focus:border-primary focus:outline-none"
            />
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="font-label text-[12px] font-medium text-on-surface">Metric Precision</span>
            <select
              value={draft.precision}
              onChange={(e) =>
                setDraft({ ...draft, precision: Number(e.target.value) as 3 | 4 })
              }
              className="rounded bg-surface-canvas border border-border-strong px-3.5 py-2 text-[13px] text-on-surface focus:border-primary focus:outline-none"
            >
              <option value={3}>3 decimal places (0.718)</option>
              <option value={4}>4 decimal places (0.7184)</option>
            </select>
          </label>
        </div>

        <div className="flex items-center justify-between pt-3 border-t border-border-subtle">
          <div>
            <span className="block font-label text-[13px] font-medium text-on-surface">
              Auto-Standardize Numeric Features
            </span>
            <span className="block text-[12px] text-on-surface-variant">
              Apply StandardScaler automatically on dataset upload
            </span>
          </div>
          <input
            type="checkbox"
            checked={draft.autoStandardize}
            onChange={(e) => setDraft({ ...draft, autoStandardize: e.target.checked })}
            className="rounded border-border-strong bg-surface-canvas text-primary focus:ring-primary"
          />
        </div>
      </section>

      {/* Save Bar */}
      <div className="flex items-center justify-end gap-3">
        <button
          type="button"
          onClick={handleSave}
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded bg-primary text-on-primary font-label text-[14px] font-semibold hover:opacity-90 transition-opacity duration-150"
        >
          <Save className="w-4 h-4" />
          <span>Save Preferences</span>
        </button>
      </div>
    </div>
  );
};
