"use client";

import React, { useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  FlaskConical,
  Search,
  Trash2,
  UploadCloud,
  XCircle,
} from "lucide-react";
import type { FilterTab, QueueItem, SortMode } from "@/lib/types";

interface TriageQueueProps {
  items: QueueItem[];
  filteredItems: QueueItem[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  filter: FilterTab;
  onFilterChange: (f: FilterTab) => void;
  sortMode: SortMode;
  onSortChange: (s: SortMode) => void;
  searchQuery: string;
  onSearchChange: (q: string) => void;
  onFilesDropped: (files: File[]) => void;
  onPickFiles: () => void;
  onRunPhantoms: (preset: "oval" | "tapered" | "debris" | "all") => void;
  onClearQueue: () => void;
  isBusy: boolean;
  progress: { done: number; total: number } | null;
}

export function TriageQueue({
  items,
  filteredItems,
  selectedId,
  onSelect,
  filter,
  onFilterChange,
  sortMode,
  onSortChange,
  searchQuery,
  onSearchChange,
  onFilesDropped,
  onPickFiles,
  onRunPhantoms,
  onClearQueue,
  isBusy,
  progress,
}: TriageQueueProps) {
  const [dragActive, setDragActive] = useState(false);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    const files = Array.from(e.dataTransfer.files || []);
    if (files.length > 0) onFilesDropped(files);
  };

  const counts = {
    all: items.length,
    refer: items.filter((i) => i.decision === "Refer to expert").length,
    auto: items.filter((i) => i.decision === "Auto-classified").length,
    error: items.filter((i) => Boolean(i.error)).length,
  };

  return (
    <aside
      aria-label="Batch triage queue"
      onDragOver={(e) => {
        e.preventDefault();
        setDragActive(true);
      }}
      onDragLeave={() => setDragActive(false)}
      onDrop={handleDrop}
      className={`w-full lg:w-[312px] shrink-0 border-r border-hairline bg-panel flex flex-col min-h-0 transition-colors ${
        dragActive ? "ring-2 ring-inset ring-accent bg-accentSoft/30" : ""
      }`}
    >
      {/* Queue Header */}
      <div className="px-3 py-2.5 border-b border-hairline flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-inkSecondary">
            Triage Queue
          </span>
          <span className="rounded-full bg-subtle border border-hairline px-1.5 py-0.2 font-mono tabular-nums text-[10.5px] text-inkSecondary">
            {items.length}
          </span>
        </div>
        {items.length > 0 && (
          <button
            type="button"
            onClick={onClearQueue}
            disabled={isBusy}
            title="Clear current session queue"
            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-inkMuted hover:bg-hover hover:text-uncertFg transition-colors disabled:opacity-40"
          >
            <Trash2 className="h-3 w-3" />
            <span>Clear</span>
          </button>
        )}
      </div>

      {/* Streaming Progress */}
      {isBusy && progress && (
        <div className="px-3 py-2 border-b border-hairline bg-accentSoft/40">
          <div className="flex items-center justify-between text-[11px] font-medium text-accent mb-1">
            <span>Processing batch in memory…</span>
            <span className="font-mono tabular-nums">
              {progress.done} / {progress.total}
            </span>
          </div>
          <div className="h-1.5 w-full rounded-full bg-hairline overflow-hidden">
            <div
              className="h-full bg-accent transition-all duration-150"
              style={{
                width: `${progress.total ? Math.round((progress.done / progress.total) * 100) : 0}%`,
              }}
            />
          </div>
        </div>
      )}

      {/* Search, Filter Tabs, Sort */}
      {items.length > 0 && (
        <div className="p-2.5 border-b border-hairline space-y-2 bg-subtle/40">
          <div className="flex items-center gap-1.5">
            <div className="relative flex-1">
              <Search className="h-3.5 w-3.5 text-inkMuted absolute left-2 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => onSearchChange(e.target.value)}
                placeholder="Filter filename or class…"
                aria-label="Filter queue"
                className="w-full rounded-md border border-hairline bg-panel pl-7 pr-2 py-1 text-xs text-ink placeholder:text-inkMuted focus:border-accent focus:outline-none"
              />
            </div>
            <select
              value={sortMode}
              onChange={(e) => onSortChange(e.target.value as SortMode)}
              aria-label="Sort queue"
              className="rounded-md border border-hairline bg-panel px-1.5 py-1 text-[11px] text-inkSecondary focus:border-accent focus:outline-none cursor-pointer"
            >
              <option value="order">Order</option>
              <option value="conf_asc">Lowest conf.</option>
              <option value="name">Filename</option>
            </select>
          </div>

          <div className="grid grid-cols-4 gap-1 rounded-md bg-subtle p-0.5 border border-hairline">
            {(
              [
                ["all", "All", counts.all],
                ["refer", "Refer", counts.refer],
                ["auto", "Auto", counts.auto],
                ["error", "Err", counts.error],
              ] as Array<[FilterTab, string, number]>
            ).map(([key, label, count]) => (
              <button
                key={key}
                type="button"
                onClick={() => onFilterChange(key)}
                className={`rounded px-1.5 py-1 text-[10.5px] font-medium transition-colors flex items-center justify-center gap-1 ${
                  filter === key
                    ? "bg-panel text-ink shadow-sm border border-hairline"
                    : "text-inkSecondary hover:text-ink"
                }`}
              >
                <span>{label}</span>
                <span className="font-mono tabular-nums text-[10px] opacity-75">{count}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Queue List OR Onboarding Dropzone */}
      <div className="flex-1 overflow-y-auto min-h-0">
        {items.length === 0 ? (
          <div className="p-3.5 space-y-3.5">
            <button
              type="button"
              onClick={onPickFiles}
              disabled={isBusy}
              className="w-full rounded-lg border border-dashed border-strong bg-subtle/50 hover:bg-hover hover:border-accent px-4 py-6 text-center transition-colors group"
            >
              <UploadCloud className="h-7 w-7 mx-auto text-inkMuted group-hover:text-accent transition-colors mb-2" />
              <div className="text-xs font-semibold text-ink">
                Drop single-cell microscopy patches
              </div>
              <div className="text-[11px] text-inkMuted mt-1">
                PNG, BMP, JPG, TIFF · 16–8192 px · Strictly in-memory
              </div>
            </button>

            {/* Zero-friction Synthetic Pipeline Check */}
            <div className="rounded-md border border-hairline bg-subtle/40 p-3 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
                  <FlaskConical className="h-3.5 w-3.5 text-accent" />
                  <span>Pipeline Smoke Test</span>
                </span>
                <span className="rounded border border-referBorder bg-referBg px-1.5 py-0.5 text-[9.5px] font-semibold text-referFg">
                  SYNTHETIC ONLY
                </span>
              </div>
              <p className="text-[11px] text-inkSecondary leading-relaxed">
                No local microscopy patches on hand? Generate procedural phantom images to test SGR
                thresholds, Grad-CAM blending, and HuSHeM uncertified behavior.
              </p>
              <div className="grid grid-cols-2 gap-1.5 pt-0.5">
                <button
                  type="button"
                  onClick={() => onRunPhantoms("all")}
                  disabled={isBusy}
                  className="col-span-2 rounded-md border border-accentBorder bg-accentSoft px-2.5 py-1.5 text-[11.5px] font-medium text-accent hover:bg-accent hover:text-white transition-colors disabled:opacity-50"
                >
                  Load 3 Synthetic Test Patches
                </button>
                <button
                  type="button"
                  onClick={() => onRunPhantoms("oval")}
                  disabled={isBusy}
                  className="rounded border border-hairline bg-panel px-2 py-1 text-[11px] text-inkSecondary hover:bg-hover hover:text-ink transition-colors disabled:opacity-50"
                >
                  Oval phantom
                </button>
                <button
                  type="button"
                  onClick={() => onRunPhantoms("debris")}
                  disabled={isBusy}
                  className="rounded border border-hairline bg-panel px-2 py-1 text-[11px] text-inkSecondary hover:bg-hover hover:text-ink transition-colors disabled:opacity-50"
                >
                  Debris phantom
                </button>
              </div>
            </div>

            {/* Official Benchmark Links */}
            <div className="rounded-md border border-hairline p-2.5 text-[11px] text-inkMuted space-y-1">
              <div className="font-medium text-inkSecondary">Official Benchmarks (CC BY 4.0)</div>
              <p>
                HuSHeM &amp; SMIDS images are not bundled in git. Download official patches via{" "}
                <code className="font-mono text-[10.5px] text-ink">spermtriage data</code> or
                Mendeley Data:{" "}
                <a
                  href="https://doi.org/10.17632/6xvdhc9fyb.1"
                  target="_blank"
                  rel="noreferrer"
                  className="text-accent underline hover:opacity-80"
                >
                  SMIDS
                </a>
                {" · "}
                <a
                  href="https://doi.org/10.17632/tt3yj2pf38.3"
                  target="_blank"
                  rel="noreferrer"
                  className="text-accent underline hover:opacity-80"
                >
                  HuSHeM
                </a>
                .
              </p>
            </div>
          </div>
        ) : filteredItems.length === 0 ? (
          <div className="p-6 text-center text-xs text-inkMuted">
            No cells match the current filter.
          </div>
        ) : (
          <ul className="divide-y divide-hairline" role="listbox" aria-label="Processed cells">
            {filteredItems.map((item) => {
              const active = item.id === selectedId;
              const isAuto = item.decision === "Auto-classified";
              const isErr = Boolean(item.error);
              return (
                <li key={item.id} role="option" aria-selected={active}>
                  <button
                    type="button"
                    onClick={() => onSelect(item.id)}
                    className={`w-full px-3 py-2 text-left flex items-center gap-2.5 transition-colors border-l-2 ${
                      active
                        ? "bg-selected border-l-accent"
                        : "border-l-transparent hover:bg-hover"
                    }`}
                  >
                    {/* Thumbnail */}
                    <div className="h-10 w-10 rounded bg-stage border border-hairline shrink-0 overflow-hidden flex items-center justify-center">
                      {item.preprocessed_png_b64 ? (
                        <img
                          src={`data:image/png;base64,${item.preprocessed_png_b64}`}
                          alt={item.filename}
                          className="h-full w-full object-cover"
                        />
                      ) : (
                        <XCircle className="h-4 w-4 text-uncertFg" />
                      )}
                    </div>

                    {/* Text block */}
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-1.5">
                        <span className="truncate font-mono text-[11.5px] font-medium text-ink">
                          {item.filename}
                        </span>
                        <span className="font-mono tabular-nums text-[11px] font-semibold text-ink shrink-0">
                          {item.calibrated_confidence === null
                            ? "—"
                            : item.calibrated_confidence.toFixed(3)}
                        </span>
                      </div>

                      <div className="mt-1 flex items-center justify-between gap-1.5">
                        <span
                          className={`inline-flex items-center gap-1 rounded-full border px-1.5 py-0.2 text-[10px] font-semibold ${
                            isErr
                              ? "border-uncertBorder bg-uncertBg text-uncertFg"
                              : isAuto
                                ? "border-autoBorder bg-autoBg text-autoFg"
                                : "border-referBorder bg-referBg text-referFg"
                          }`}
                        >
                          {isErr ? (
                            <XCircle className="h-2.5 w-2.5" />
                          ) : isAuto ? (
                            <CheckCircle2 className="h-2.5 w-2.5" />
                          ) : (
                            <AlertTriangle className="h-2.5 w-2.5" />
                          )}
                          <span>{isErr ? "Error" : isAuto ? "Auto" : "Refer"}</span>
                        </span>

                        <div className="flex items-center gap-1.5 min-w-0">
                          <span className="truncate text-[11px] text-inkSecondary">
                            {item.label ?? "Invalid"}
                          </span>
                          {!isErr && item.prediction_set.length > 0 && (
                            <span
                              title={`90% LAC conformal set size: ${item.prediction_set.join(", ")}`}
                              className="rounded bg-subtle border border-hairline px-1 font-mono tabular-nums text-[10px] text-inkMuted"
                            >
                              {`{${item.prediction_set.length}}`}
                            </span>
                          )}
                          {item.reviewed && (
                            <span
                              title="Marked reviewed in this session"
                              className="inline-flex items-center text-autoFg"
                            >
                              <Check className="h-3 w-3" />
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      {/* Footer drop hint when populated */}
      {items.length > 0 && (
        <div className="px-3 py-2 border-t border-hairline bg-subtle/40 flex items-center justify-between text-[10.5px] text-inkMuted">
          <span>Drop more images to append</span>
          <span className="font-mono">↑ / ↓ step</span>
        </div>
      )}
    </aside>
  );
}
