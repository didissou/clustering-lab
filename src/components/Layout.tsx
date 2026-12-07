import React, { useState } from 'react';
import {
  BarChart3,
  CheckCircle2,
  Cpu,
  Database,
  FileText,
  GitBranch,
  GitCompare,
  LayoutDashboard,
  Menu,
  Moon,
  Network,
  ScatterChart,
  SlidersHorizontal,
  Sun,
  X,
} from 'lucide-react';
import { PageId, WorkspaceSettings } from '../types/clustering';

interface LayoutProps {
  currentPage: PageId;
  onNavigate: (page: PageId) => void;
  datasetName: string;
  settings: WorkspaceSettings;
  onToggleTheme: () => void;
  toastMessage: string | null;
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{
  id: PageId;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'dataset', label: 'Dataset Management', icon: Database },
  { id: 'preprocessing', label: 'Data Preprocessing', icon: SlidersHorizontal },
  { id: 'algorithms', label: 'Unsupervised Learning', icon: Cpu },
  { id: 'supervised', label: 'Supervised Learning', icon: GitBranch },
  { id: 'comparison', label: 'Unsupervised Comparison', icon: GitCompare },
  { id: 'supervised-comparison', label: 'Supervised Comparison', icon: BarChart3 },
  { id: 'visualizations', label: 'Visualizations', icon: ScatterChart },
  { id: 'final-report', label: 'Reports & Export', icon: FileText },
];

export const Layout: React.FC<LayoutProps> = ({
  currentPage,
  onNavigate,
  datasetName,
  settings,
  onToggleTheme,
  toastMessage,
  children,
}) => {
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const currentItem = NAV_ITEMS.find((item) => item.id === currentPage);

  const handleNavClick = (page: PageId) => {
    onNavigate(page);
    setMobileNavOpen(false);
  };

  return (
    <div className="min-h-screen bg-surface text-on-surface flex flex-col lg:flex-row">
      {/* Persistent Fixed Sidebar */}
      <aside className="w-full lg:w-64 sticky top-0 z-30 lg:h-screen lg:overflow-y-auto shrink-0 bg-surface-card border-b lg:border-b-0 lg:border-r border-border-subtle flex flex-col p-4 gap-6 no-print">
        <div className="flex flex-col gap-6">
          <div className="flex items-center justify-between px-2 pt-1">
            <button
              type="button"
              onClick={() => handleNavClick('dashboard')}
              className="flex items-center gap-3 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary rounded-md"
            >
              <div className="w-9 h-9 rounded-md bg-primary/15 border border-primary/30 text-secondary flex items-center justify-center shrink-0">
                <Network className="w-5 h-5" />
              </div>
              <div>
                <span className="block font-headline text-[16px] font-bold text-on-surface leading-tight whitespace-nowrap">
                  Clustering Lab
                </span>
                <span className="block font-label text-[11px] text-on-surface-variant whitespace-nowrap">
                  Data Mining Platform
                </span>
              </div>
            </button>

            <button
              type="button"
              onClick={() => setMobileNavOpen((p) => !p)}
              className="lg:hidden p-2 rounded text-on-surface-variant hover:text-on-surface hover:bg-surface-elevated"
              aria-label="Toggle navigation"
            >
              {mobileNavOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
          </div>

          <nav
            aria-label="Primary navigation"
            className={`${mobileNavOpen ? 'flex' : 'hidden'} lg:flex flex-col gap-1`}
          >
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = currentPage === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNavClick(item.id)}
                  aria-current={active ? 'page' : undefined}
                  className={`flex items-center gap-3 px-3 py-2.5 rounded-md text-left transition-colors duration-150 ${
                    active
                      ? 'bg-primary/15 border border-primary/30 text-secondary'
                      : 'border border-transparent text-on-surface-variant hover:text-on-surface hover:bg-surface-elevated'
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" />
                  <span className="font-label text-[13px] font-semibold leading-tight truncate">
                    {item.label}
                  </span>
                </button>
              );
            })}
          </nav>
        </div>
      </aside>

      {/* Main Workspace */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-16 bg-surface-card border-b border-border-subtle px-6 flex items-center justify-between gap-4 lg:sticky lg:top-0 z-20 no-print">
          <div className="flex items-center gap-3 min-w-0">
            <span className="font-headline text-[15px] font-semibold text-on-surface truncate">
              {currentPage === 'settings'
                ? 'Workspace Settings'
                : currentItem?.label ?? 'Clustering Lab'}
            </span>
            <span className="hidden sm:inline font-mono text-[12px] text-on-surface-variant truncate">
              · {datasetName}
            </span>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={onToggleTheme}
              aria-label="Toggle color theme"
              className="inline-flex items-center gap-2 px-3 py-1.5 rounded bg-surface-elevated border border-border-subtle text-[12px] font-medium text-on-surface-variant hover:text-on-surface transition-colors whitespace-nowrap"
            >
              {settings.theme === 'dark' ? (
                <>
                  <Sun className="w-3.5 h-3.5" />
                  <span className="hidden sm:inline">Light Mode</span>
                </>
              ) : (
                <>
                  <Moon className="w-3.5 h-3.5" />
                  <span className="hidden sm:inline">Dark Mode</span>
                </>
              )}
            </button>
          </div>
        </header>

        <main className="flex-1 p-6 lg:p-8 flex flex-col gap-6 max-w-6xl w-full mx-auto">
          {children}
        </main>
      </div>

      {toastMessage && (
        <div
          role="status"
          aria-live="polite"
          className="fixed bottom-6 right-6 z-50 bg-surface-elevated border border-secondary/50 text-on-surface px-4 py-3 rounded-lg shadow-xl flex items-center gap-3 no-print"
        >
          <CheckCircle2 className="w-4 h-4 text-secondary shrink-0" />
          <span className="text-[13px]">{toastMessage}</span>
        </div>
      )}
    </div>
  );
};
