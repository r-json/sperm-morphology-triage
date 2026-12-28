"use client";

import React, { useRef, useState, useEffect } from "react";
import {
  CheckCircle2,
  ChevronDown,
  Download,
  FileJson,
  FileSpreadsheet,
  FileText,
  FolderOpen,
  HelpCircle,
  Info,
  Moon,
  ShieldAlert,
  Sun,
  Upload,
} from "lucide-react";
import type { ModelSummary } from "@/lib/types";

interface TopBarProps {
  softwareVersion: string;
  models: ModelSummary[];
  selectedModel: ModelSummary | null;
  onSelectModel: (modelId: string) => void;
  onPickFiles: () => void;
  onPickFolder: () => void;
  onExportCsv: () => void;
  onExportReport: () => void;
  onExportJson: () => void;
  hasResults: boolean;
  isBusy: boolean;
  darkMode: boolean;
  onToggleTheme: () => void;
  onOpenModelCard: () => void;
  onOpenShortcuts: () => void;
}

export function TopBar({
  softwareVersion,
  models,
  selectedModel,
  onSelectModel,
  onPickFiles,
  onPickFolder,
  onExportCsv,
  onExportReport,
  onExportJson,
  hasResults,
  isBusy,
  darkMode,
  onToggleTheme,
  onOpenModelCard,
  onOpenShortcuts,
}: TopBarProps) {
  const [exportOpen, setExportOpen] = useState(false);
  const exportRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (exportRef.current && !exportRef.current.contains(e.target as Node)) {
        setExportOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  const certified = selectedModel?.selective.threshold !== null;

  return (
    <header className="h-12 shrink-0 border-b border-hairline bg-panel px-3.5 flex items-center justify-between gap-3">
      {/* Left: Brand + Governance Pill */}
      <div className="flex items-center gap-2.5 min-w-0">
        <div className="flex items-center gap-2 shrink-0">
          <svg
            width="22"
            height="22"
            viewBox="0 0 24 24"
            fill="none"
            aria-hidden="true"
            className="text-accent"
          >
            <rect
              x="2"
              y="2"
              width="20"
              height="20"
              rx="4"
              stroke="currentColor"
              strokeWidth="1.75"
            />
            <circle cx="12" cy="12" r="4.5" stroke="currentColor" strokeWidth="1.5" />
            <path
              d="M12 4.5V7M12 17V19.5M4.5 12H7M17 12H19.5"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          </svg>
          <span className="font-semibold tracking-tight text-[14px] text-ink">SpermTriage</span>
          <span className="hidden sm:inline-block rounded border border-hairline bg-subtle px-1.5 py-0.5 font-mono text-[10px] text-inkSecondary">
            v{softwareVersion || "1.0"}
          </span>
        </div>

        <div className="hidden xl:flex items-center gap-1.5 rounded-full border border-referBorder bg-referBg px-2.5 py-0.5 text-[11px] font-medium text-referFg whitespace-nowrap">
          <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
          <span>Research Decision Support · Not a Medical Device</span>
        </div>
      </div>

      {/* Center: Model Selector + Certification Status */}
      <div className="flex items-center gap-2 min-w-0">
        <div className="flex items-center rounded-md border border-hairline bg-subtle/70 px-2 py-1 gap-2">
          <label htmlFor="model-select" className="sr-only">
            Registered model
          </label>
          <select
            id="model-select"
            value={selectedModel?.id ?? ""}
            onChange={(e) => onSelectModel(e.target.value)}
            disabled={isBusy || models.length === 0}
            className="bg-transparent text-[12.5px] font-medium text-ink focus:outline-none pr-1 max-w-[230px] sm:max-w-[290px] truncate cursor-pointer"
          >
            {models.map((m) => (
              <option key={m.id} value={m.id} className="bg-panel text-ink">
                {m.dataset.toUpperCase()} — {m.backbone} (fold 0, v{m.version})
              </option>
            ))}
          </select>

          {selectedModel && (
            <span
              className={`hidden md:inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10.5px] font-semibold whitespace-nowrap ${
                certified
                  ? "border-autoBorder bg-autoBg text-autoFg"
                  : "border-uncertBorder bg-uncertBg text-uncertFg"
              }`}
            >
              {certified ? (
                <>
                  <CheckCircle2 className="h-3 w-3" />
                  CERTIFIED SGR ≥ {(selectedModel.selective.target_accuracy * 100).toFixed(0)}%
                </>
              ) : (
                <>⊘ UNCERTIFIED · REFER ALL</>
              )}
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={onOpenModelCard}
          disabled={!selectedModel}
          title="Model provenance, metrics & limits"
          className="inline-flex items-center gap-1 rounded-md border border-hairline bg-panel px-2.5 py-1.5 text-xs font-medium text-inkSecondary hover:bg-hover hover:text-ink transition-colors disabled:opacity-50"
        >
          <Info className="h-3.5 w-3.5" />
          <span className="hidden lg:inline">Model Card</span>
        </button>
      </div>

      {/* Right: Upload, Export, Theme, Help */}
      <div className="flex items-center gap-1.5 shrink-0">
        <button
          type="button"
          onClick={onPickFiles}
          disabled={isBusy || !selectedModel}
          className="inline-flex items-center gap-1.5 rounded-md bg-accent px-2.5 py-1.5 text-xs font-medium text-white hover:bg-accentHover transition-colors disabled:opacity-50"
        >
          <Upload className="h-3.5 w-3.5" />
          <span>Upload</span>
        </button>

        <button
          type="button"
          onClick={onPickFolder}
          disabled={isBusy || !selectedModel}
          title="Analyse folder of cell images"
          className="hidden sm:inline-flex items-center gap-1.5 rounded-md border border-hairline bg-panel px-2.5 py-1.5 text-xs font-medium text-ink hover:bg-hover transition-colors disabled:opacity-50"
        >
          <FolderOpen className="h-3.5 w-3.5 text-inkSecondary" />
          <span className="hidden md:inline">Folder</span>
        </button>

        <div className="relative" ref={exportRef}>
          <button
            type="button"
            onClick={() => setExportOpen((v) => !v)}
            disabled={!hasResults}
            className="inline-flex items-center gap-1 rounded-md border border-hairline bg-panel px-2.5 py-1.5 text-xs font-medium text-ink hover:bg-hover transition-colors disabled:opacity-45"
          >
            <Download className="h-3.5 w-3.5 text-inkSecondary" />
            <span className="hidden md:inline">Export</span>
            <ChevronDown className="h-3 w-3 text-inkMuted" />
          </button>

          {exportOpen && hasResults && (
            <div className="absolute right-0 mt-1.5 w-52 rounded-md border border-hairline bg-elevated shadow-lg py-1 z-50">
              <button
                type="button"
                onClick={() => {
                  setExportOpen(false);
                  onExportReport();
                }}
                className="w-full px-3 py-2 text-left text-xs text-ink hover:bg-hover flex items-center gap-2"
              >
                <FileText className="h-3.5 w-3.5 text-accent" />
                <div>
                  <div className="font-medium">Audit HTML / PDF Report</div>
                  <div className="text-[10.5px] text-inkMuted">Print-ready clinical batch sheet</div>
                </div>
              </button>
              <button
                type="button"
                onClick={() => {
                  setExportOpen(false);
                  onExportCsv();
                }}
                className="w-full px-3 py-2 text-left text-xs text-ink hover:bg-hover flex items-center gap-2"
              >
                <FileSpreadsheet className="h-3.5 w-3.5 text-autoFg" />
                <div>
                  <div className="font-medium">Predictions CSV</div>
                  <div className="text-[10.5px] text-inkMuted">Canonical CLI / GUI schema</div>
                </div>
              </button>
              <button
                type="button"
                onClick={() => {
                  setExportOpen(false);
                  onExportJson();
                }}
                className="w-full px-3 py-2 text-left text-xs text-ink hover:bg-hover flex items-center gap-2"
              >
                <FileJson className="h-3.5 w-3.5 text-inkSecondary" />
                <div>
                  <div className="font-medium">JSON Bundle</div>
                  <div className="text-[10.5px] text-inkMuted">Machine-readable metadata</div>
                </div>
              </button>
            </div>
          )}
        </div>

        <div className="h-5 w-px bg-hairline mx-0.5" />

        <button
          type="button"
          onClick={onOpenShortcuts}
          title="Keyboard shortcuts (?)"
          aria-label="Keyboard shortcuts"
          className="rounded-md border border-hairline bg-panel p-1.5 text-inkSecondary hover:bg-hover hover:text-ink transition-colors"
        >
          <HelpCircle className="h-3.5 w-3.5" />
        </button>

        <button
          type="button"
          onClick={onToggleTheme}
          title={darkMode ? "Switch to Precision Light mode (D)" : "Switch to Darkroom mode (D)"}
          aria-label="Toggle color theme"
          className="rounded-md border border-hairline bg-panel p-1.5 text-inkSecondary hover:bg-hover hover:text-ink transition-colors"
        >
          {darkMode ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
        </button>
      </div>
    </header>
  );
}
