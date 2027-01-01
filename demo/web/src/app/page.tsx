"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertOctagon, CheckCircle2, AlertTriangle, Layers, XCircle } from "lucide-react";
import { DecisionPanel } from "@/components/DecisionPanel";
import { ModelCardModal } from "@/components/ModelCardModal";
import { SpecimenInspector } from "@/components/SpecimenInspector";
import { TopBar } from "@/components/TopBar";
import { TriageQueue } from "@/components/TriageQueue";
import {
  downloadExport,
  downloadJsonBundle,
  fetchModels,
  fetchOnDemandGradcam,
  runPhantomPreset,
  streamPredictBatch,
} from "@/lib/api";
import type {
  FilterTab,
  InspectorMode,
  ModelsResponse,
  ModelSummary,
  QueueItem,
  SortMode,
} from "@/lib/types";

const ACCEPTED_EXT = /\.(bmp|png|jpe?g|tiff?)$/i;

export default function WorkbenchPage() {
  const [registry, setRegistry] = useState<ModelsResponse | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>("");

  const [items, setItems] = useState<QueueItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [filter, setFilter] = useState<FilterTab>("all");
  const [sortMode, setSortMode] = useState<SortMode>("order");
  const [searchQuery, setSearchQuery] = useState("");

  const [inspectorMode, setInspectorMode] = useState<InspectorMode>("original");
  const [camOpacity, setCamOpacity] = useState<number>(0.45);
  const [gradcamLoading, setGradcamLoading] = useState(false);

  const [isBusy, setIsBusy] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const [darkMode, setDarkMode] = useState(false);
  const [modalMode, setModalMode] = useState<"model" | "shortcuts" | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);
  const seqRef = useRef(0);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((curr) => (curr === msg ? null : curr));
    }, 3600);
  }, []);

  // Load model registry on mount
  useEffect(() => {
    fetchModels()
      .then((data) => {
        setRegistry(data);
        if (data.models.length > 0) {
          setSelectedModelId(data.models[0].id);
        }
      })
      .catch((err) => {
        setLoadError(err instanceof Error ? err.message : "Failed to connect to SpermTriage API");
      });
  }, []);

  // Sync light/darkroom theme attribute
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", darkMode ? "dark" : "light");
  }, [darkMode]);

  const selectedModel: ModelSummary | null = useMemo(() => {
    if (!registry) return null;
    return registry.models.find((m) => m.id === selectedModelId) ?? registry.models[0] ?? null;
  }, [registry, selectedModelId]);

  const filteredItems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const list = items.filter((it) => {
      if (filter === "refer" && it.decision !== "Refer to expert") return false;
      if (filter === "auto" && it.decision !== "Auto-classified") return false;
      if (filter === "error" && !it.error) return false;
      if (q) {
        const hay = `${it.filename} ${it.label ?? ""} ${it.decision}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const sorted = [...list];
    if (sortMode === "conf_asc") {
      sorted.sort(
        (a, b) => (a.calibrated_confidence ?? -1) - (b.calibrated_confidence ?? -1)
      );
    } else if (sortMode === "name") {
      sorted.sort((a, b) => a.filename.localeCompare(b.filename));
    } else {
      sorted.sort((a, b) => a.seq - b.seq);
    }
    return sorted;
  }, [items, filter, sortMode, searchQuery]);

  const selectedItem = useMemo(
    () => items.find((i) => i.id === selectedId) ?? filteredItems[0] ?? null,
    [items, selectedId, filteredItems]
  );

  // When model changes, clear stale predictions from the prior model so provenance stays exact
  const handleSelectModel = useCallback(
    (modelId: string) => {
      if (modelId === selectedModelId) return;
      setSelectedModelId(modelId);
      if (items.length > 0) {
        setItems([]);
        setSelectedId(null);
        showToast("Switched model — queue reset so every result matches the active model.");
      }
    },
    [selectedModelId, items.length, showToast]
  );

  const handleFiles = useCallback(
    async (rawFiles: File[]) => {
      if (!selectedModel || rawFiles.length === 0) return;
      const validFiles = rawFiles.filter(
        (f) => ACCEPTED_EXT.test(f.name) || f.type.startsWith("image/")
      );
      const files = validFiles.length > 0 ? validFiles : rawFiles;
      const includeCam = files.length <= 4 || inspectorMode !== "original";

      setIsBusy(true);
      setProgress({ done: 0, total: files.length });

      const fileByIndex = files;
      let firstNewId: string | null = null;
      let completed = 0;

      try {
        await streamPredictBatch(files, selectedModel.id, includeCam, {
          onStart: (total) => setProgress({ done: 0, total }),
          onItem: (payload, index, total) => {
            completed += 1;
            const nextItem: QueueItem = {
              ...payload,
              sourceFile: fileByIndex[index],
              reviewed: false,
              reviewerNote: "",
              seq: ++seqRef.current,
            };
            if (!firstNewId) firstNewId = nextItem.id;
            setItems((prev) => [...prev, nextItem]);
            setSelectedId((curr) => curr ?? nextItem.id);
            setProgress({ done: completed, total });
          },
          onDone: (summary) => {
            showToast(
              `Analysed ${summary.total} cell${summary.total === 1 ? "" : "s"}: ` +
                `${summary.auto} auto, ${summary.refer} referred, ${summary.errors} error${summary.errors === 1 ? "" : "s"}.`
            );
          },
        });
      } catch (err) {
        showToast(err instanceof Error ? err.message : "Batch analysis failed");
      } finally {
        setIsBusy(false);
        setProgress(null);
      }
    },
    [selectedModel, inspectorMode, showToast]
  );

  const handleRunPhantoms = useCallback(
    async (preset: "oval" | "tapered" | "debris" | "all") => {
      if (!selectedModel) return;
      const presets: Array<"oval" | "tapered" | "debris"> =
        preset === "all" ? ["oval", "tapered", "debris"] : [preset];
      setIsBusy(true);
      setProgress({ done: 0, total: presets.length });
      try {
        for (let i = 0; i < presets.length; i++) {
          const payload = await runPhantomPreset(presets[i], selectedModel.id);
          const nextItem: QueueItem = {
            ...payload,
            reviewed: false,
            reviewerNote: "",
            seq: ++seqRef.current,
          };
          setItems((prev) => [...prev, nextItem]);
          if (i === 0) setSelectedId((curr) => curr ?? nextItem.id);
          setProgress({ done: i + 1, total: presets.length });
        }
        setInspectorMode("split");
        showToast("Loaded synthetic pipeline-check patch(es) — NOT real microscopy.");
      } catch (err) {
        showToast(err instanceof Error ? err.message : "Synthetic phantom failed");
      } finally {
        setIsBusy(false);
        setProgress(null);
      }
    },
    [selectedModel, showToast]
  );

  const handleRequestGradcam = useCallback(async () => {
    if (!selectedItem || !selectedModel || selectedItem.gradcam_png_b64 || !selectedItem.sourceFile) {
      return;
    }
    setGradcamLoading(true);
    try {
      const b64 = await fetchOnDemandGradcam(selectedItem.sourceFile, selectedModel.id);
      setItems((prev) =>
        prev.map((it) => (it.id === selectedItem.id ? { ...it, gradcam_png_b64: b64 } : it))
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Grad-CAM computation failed");
    } finally {
      setGradcamLoading(false);
    }
  }, [selectedItem, selectedModel, showToast]);

  const handleToggleReviewed = useCallback((id: string) => {
    setItems((prev) =>
      prev.map((it) => (it.id === id ? { ...it, reviewed: !it.reviewed } : it))
    );
  }, []);

  const handleNoteChange = useCallback((id: string, note: string) => {
    setItems((prev) =>
      prev.map((it) => (it.id === id ? { ...it, reviewerNote: note } : it))
    );
  }, []);

  // Keyboard shortcuts for clinical triage speed
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT");

      if (e.key === "Escape") {
        setModalMode(null);
        return;
      }
      if (inInput) return;

      if (e.key === "?") {
        e.preventDefault();
        setModalMode((m) => (m === "shortcuts" ? null : "shortcuts"));
      } else if (e.key === "d" || e.key === "D") {
        setDarkMode((v) => !v);
      } else if (e.key === "g" || e.key === "G") {
        setInspectorMode((m) => (m === "original" ? "overlay" : "original"));
      } else if (e.key === "1") {
        setInspectorMode("original");
      } else if (e.key === "2") {
        setInspectorMode("overlay");
      } else if (e.key === "3") {
        setInspectorMode("split");
      } else if ((e.key === "r" || e.key === "R") && selectedItem) {
        handleToggleReviewed(selectedItem.id);
      } else if (e.key === "ArrowDown" || e.key === "j" || e.key === "J") {
        if (filteredItems.length === 0) return;
        e.preventDefault();
        const idx = filteredItems.findIndex((i) => i.id === selectedItem?.id);
        const next = filteredItems[Math.min(filteredItems.length - 1, idx + 1)];
        if (next) setSelectedId(next.id);
      } else if (e.key === "ArrowUp" || e.key === "k" || e.key === "K") {
        if (filteredItems.length === 0) return;
        e.preventDefault();
        const idx = filteredItems.findIndex((i) => i.id === selectedItem?.id);
        const prev = filteredItems[Math.max(0, idx - 1)];
        if (prev) setSelectedId(prev.id);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [filteredItems, selectedItem, handleToggleReviewed]);

  const kpis = useMemo(() => {
    const total = items.length;
    const auto = items.filter((i) => i.decision === "Auto-classified").length;
    const refer = items.filter((i) => i.decision === "Refer to expert").length;
    const errors = items.filter((i) => Boolean(i.error)).length;
    const reviewed = items.filter((i) => i.reviewed).length;
    return {
      total,
      auto,
      refer,
      errors,
      reviewed,
      autoPct: total ? ((auto / total) * 100).toFixed(1) : "0.0",
      referPct: total ? ((refer / total) * 100).toFixed(1) : "0.0",
    };
  }, [items]);

  const isUncertified = selectedModel !== null && selectedModel.selective.threshold === null;

  return (
    <div className="h-screen flex flex-col bg-canvas text-ink overflow-hidden">
      {/* Hidden File & Folder Pickers */}
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept=".bmp,.png,.jpg,.jpeg,.tif,.tiff,image/*"
        className="hidden"
        onChange={(e) => {
          const files = Array.from(e.target.files || []);
          if (files.length) handleFiles(files);
          e.target.value = "";
        }}
      />
      <input
        ref={folderInputRef}
        type="file"
        multiple
        webkitdirectory=""
        className="hidden"
        onChange={(e) => {
          const files = Array.from(e.target.files || []);
          if (files.length) handleFiles(files);
          e.target.value = "";
        }}
      />

      {/* Top Governance & Context Bar */}
      <TopBar
        softwareVersion={registry?.software_version ?? "1.0"}
        models={registry?.models ?? []}
        selectedModel={selectedModel}
        onSelectModel={handleSelectModel}
        onPickFiles={() => fileInputRef.current?.click()}
        onPickFolder={() => folderInputRef.current?.click()}
        onExportCsv={() => selectedModel && downloadExport("csv", selectedModel.id, items)}
        onExportReport={() => selectedModel && downloadExport("report", selectedModel.id, items)}
        onExportJson={() => selectedModel && downloadJsonBundle(selectedModel.id, items)}
        hasResults={items.length > 0}
        isBusy={isBusy}
        darkMode={darkMode}
        onToggleTheme={() => setDarkMode((v) => !v)}
        onOpenModelCard={() => setModalMode("model")}
        onOpenShortcuts={() => setModalMode("shortcuts")}
      />

      {/* API Connection Error Banner */}
      {loadError && (
        <div className="px-4 py-2.5 bg-uncertBg border-b border-uncertBorder text-uncertFg text-xs font-medium flex items-center gap-2">
          <AlertOctagon className="h-4 w-4 shrink-0" />
          <span>
            Backend connection error: {loadError}. Start the API via{" "}
            <code className="font-mono">uvicorn demo.api.main:app --port 8000</code>.
          </span>
        </div>
      )}

      {/* Explicit Uncertified Dataset Strip (e.g., HuSHeM threshold: null) */}
      {isUncertified && selectedModel && (
        <div
          role="alert"
          className="px-4 py-2 bg-uncertBg border-b border-uncertBorder text-uncertFg text-xs flex items-center justify-between gap-3"
        >
          <div className="flex items-center gap-2 min-w-0">
            <AlertOctagon className="h-4 w-4 shrink-0" />
            <span>
              <strong>UNCERTIFIED DATASET ({selectedModel.dataset.toUpperCase()}):</strong>{" "}
              Calibration split is too small to certify ≥{" "}
              {(selectedModel.selective.target_accuracy * 100).toFixed(0)}% selective accuracy
              (HuSHeM folds hold 24–26 cells vs. ≥ 59 LTT / 94–104 SGR floor).{" "}
              <strong>Every image is referred to an expert</strong> — zero silent plug-in fallback.
            </span>
          </div>
          <button
            type="button"
            onClick={() => setModalMode("model")}
            className="shrink-0 rounded border border-uncertBorder bg-panel/80 px-2 py-0.5 text-[11px] font-semibold text-uncertFg hover:bg-panel"
          >
            Why?
          </button>
        </div>
      )}

      {/* Batch KPI Summary Strip (visible once ≥ 1 cell analysed) */}
      {items.length > 0 && (
        <div className="px-3.5 py-2 border-b border-hairline bg-panel grid grid-cols-2 sm:grid-cols-4 gap-2.5 shrink-0">
          <div className="rounded border border-hairline bg-subtle/50 px-3 py-1.5 flex items-center justify-between">
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-inkMuted">
                Total Cells
              </div>
              <div className="font-mono tabular-nums text-base font-bold text-ink">
                {kpis.total}
              </div>
            </div>
            <Layers className="h-4 w-4 text-inkMuted" />
          </div>

          <div className="rounded border border-autoBorder/70 bg-autoBg/50 px-3 py-1.5 flex items-center justify-between">
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-autoFg">
                Auto-Classified
              </div>
              <div className="font-mono tabular-nums text-base font-bold text-autoFg">
                {kpis.auto}{" "}
                <span className="text-xs font-medium opacity-80">({kpis.autoPct}%)</span>
              </div>
            </div>
            <CheckCircle2 className="h-4 w-4 text-autoFg" />
          </div>

          <div className="rounded border border-referBorder/70 bg-referBg/50 px-3 py-1.5 flex items-center justify-between">
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-referFg">
                Referred to Expert
              </div>
              <div className="font-mono tabular-nums text-base font-bold text-referFg">
                {kpis.refer}{" "}
                <span className="text-xs font-medium opacity-80">({kpis.referPct}%)</span>
              </div>
            </div>
            <AlertTriangle className="h-4 w-4 text-referFg" />
          </div>

          <div className="rounded border border-hairline bg-subtle/50 px-3 py-1.5 flex items-center justify-between">
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-inkMuted">
                Errors · Reviewed
              </div>
              <div className="font-mono tabular-nums text-base font-bold text-ink">
                <span className={kpis.errors > 0 ? "text-uncertFg" : ""}>{kpis.errors}</span>
                <span className="text-inkMuted font-normal mx-1.5">·</span>
                <span className="text-autoFg">{kpis.reviewed}</span>
              </div>
            </div>
            <XCircle className="h-4 w-4 text-inkMuted" />
          </div>
        </div>
      )}

      {/* Main 3-Pane Clinical-Research Workbench */}
      <main className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-y-auto lg:overflow-hidden">
        <TriageQueue
          items={items}
          filteredItems={filteredItems}
          selectedId={selectedItem?.id ?? null}
          onSelect={setSelectedId}
          filter={filter}
          onFilterChange={setFilter}
          sortMode={sortMode}
          onSortChange={setSortMode}
          searchQuery={searchQuery}
          onSearchChange={setSearchQuery}
          onFilesDropped={handleFiles}
          onPickFiles={() => fileInputRef.current?.click()}
          onRunPhantoms={handleRunPhantoms}
          onClearQueue={() => {
            setItems([]);
            setSelectedId(null);
          }}
          isBusy={isBusy}
          progress={progress}
        />

        <SpecimenInspector
          item={selectedItem}
          mode={inspectorMode}
          onModeChange={setInspectorMode}
          opacity={camOpacity}
          onOpacityChange={setCamOpacity}
          gradcamLoading={gradcamLoading}
          onRequestGradcam={handleRequestGradcam}
        />

        <DecisionPanel
          item={selectedItem}
          model={selectedModel}
          provenanceNotice={registry?.provenance_notice ?? ""}
          onToggleReviewed={handleToggleReviewed}
          onNoteChange={handleNoteChange}
        />
      </main>

      {/* Bottom Subtle Governance & Privacy Footer */}
      <footer className="h-7 shrink-0 border-t border-hairline bg-panel px-3.5 flex items-center justify-between text-[10.5px] text-inkMuted">
        <span className="truncate">
          Strictly in-memory processing · Demo model: CPU MobileNetV3-Large fold 0 (not Paper D
          ensemble T*)
        </span>
        <span className="hidden sm:inline font-mono">
          ↑/↓ step · G Grad-CAM · 1/2/3 view · R reviewed · ? help
        </span>
      </footer>

      {/* Toast Notification */}
      {toast && (
        <div
          role="status"
          className="fixed bottom-10 right-4 z-40 rounded-md border border-strong bg-elevated px-3.5 py-2 text-xs font-medium text-ink shadow-lg"
        >
          {toast}
        </div>
      )}

      {/* Model Provenance & Keyboard Shortcuts Modal */}
      <ModelCardModal
        open={modalMode !== null}
        onClose={() => setModalMode(null)}
        model={selectedModel}
        provenanceNotice={registry?.provenance_notice ?? ""}
        privacyNotice={registry?.privacy_notice ?? ""}
        intendedUse={registry?.intended_use ?? ""}
        mode={modalMode ?? "model"}
      />
    </div>
  );
}
