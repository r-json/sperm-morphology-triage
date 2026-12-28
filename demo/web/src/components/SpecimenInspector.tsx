"use client";

import React, { useEffect, useRef, useState } from "react";
import { Eye, Layers, Loader2, Maximize2, Microscope, SplitSquareHorizontal } from "lucide-react";
import { loadBase64Image, renderBlendedCanvas } from "@/lib/gradcam-blend";
import type { InspectorMode, QueueItem } from "@/lib/types";

interface SpecimenInspectorProps {
  item: QueueItem | null;
  mode: InspectorMode;
  onModeChange: (m: InspectorMode) => void;
  opacity: number;
  onOpacityChange: (v: number) => void;
  gradcamLoading: boolean;
  onRequestGradcam: () => void;
}

const ZOOM_OPTIONS: Array<{ label: string; value: number | "fit" }> = [
  { label: "Fit", value: "fit" },
  { label: "1×", value: 1 },
  { label: "2×", value: 2 },
  { label: "4×", value: 4 },
];

export function SpecimenInspector({
  item,
  mode,
  onModeChange,
  opacity,
  onOpacityChange,
  gradcamLoading,
  onRequestGradcam,
}: SpecimenInspectorProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const stageBoxRef = useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = useState<number | "fit">("fit");
  const [splitRatio, setSplitRatio] = useState<number>(0.5);
  const [draggingSplit, setDraggingSplit] = useState(false);

  const baseImgRef = useRef<HTMLImageElement | null>(null);
  const camImgRef = useRef<HTMLImageElement | null>(null);
  const [renderTick, setRenderTick] = useState(0);

  // Decode base and Grad-CAM PNGs whenever the selected item or its Grad-CAM updates.
  useEffect(() => {
    let cancelled = false;
    baseImgRef.current = null;
    camImgRef.current = null;

    const load = async () => {
      if (!item?.preprocessed_png_b64) {
        setRenderTick((t) => t + 1);
        return;
      }
      try {
        const base = await loadBase64Image(item.preprocessed_png_b64);
        if (cancelled) return;
        baseImgRef.current = base;
        if (item.gradcam_png_b64) {
          const cam = await loadBase64Image(item.gradcam_png_b64);
          if (cancelled) return;
          camImgRef.current = cam;
        }
        setRenderTick((t) => t + 1);
      } catch {
        // Ignore decode cancellation
      }
    };
    load();
    return () => {
      cancelled = true;
    };
  }, [item?.id, item?.preprocessed_png_b64, item?.gradcam_png_b64]);

  // Composite canvas synchronously at 60fps whenever mode, opacity, or split curtain moves.
  useEffect(() => {
    const canvas = canvasRef.current;
    const base = baseImgRef.current;
    if (!canvas || !base) return;
    const effectiveOpacity = mode === "original" ? 0 : opacity;
    const effectiveSplit = mode === "split" ? splitRatio : null;
    renderBlendedCanvas(canvas, base, camImgRef.current, effectiveOpacity, effectiveSplit);
  }, [renderTick, mode, opacity, splitRatio]);

  // Trigger on-demand Grad-CAM when user selects Overlay or Split and item lacks it.
  useEffect(() => {
    if (
      item &&
      !item.error &&
      !item.gradcam_png_b64 &&
      !gradcamLoading &&
      (mode === "overlay" || mode === "split")
    ) {
      onRequestGradcam();
    }
  }, [item, mode, gradcamLoading, onRequestGradcam]);

  const updateSplitFromClientX = (clientX: number) => {
    const box = stageBoxRef.current;
    if (!box) return;
    const rect = box.getBoundingClientRect();
    const ratio = (clientX - rect.left) / Math.max(rect.width, 1);
    setSplitRatio(Math.max(0.05, Math.min(0.95, ratio)));
  };

  useEffect(() => {
    if (!draggingSplit) return;
    const onMove = (e: MouseEvent) => updateSplitFromClientX(e.clientX);
    const onUp = () => setDraggingSplit(false);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [draggingSplit]);

  const canvasStyle: React.CSSProperties =
    zoom === "fit"
      ? { width: "min(440px, 72vw)", height: "min(440px, 72vw)", maxWidth: "100%", maxHeight: "100%" }
      : { width: `${224 * zoom}px`, height: `${224 * zoom}px` };

  return (
    <section
      aria-label="Optical specimen and Grad-CAM inspector"
      className="flex-1 min-w-0 flex flex-col bg-canvas min-h-[380px]"
    >
      {/* Inspector Toolbar */}
      <div className="px-3.5 py-2 border-b border-hairline bg-panel flex flex-wrap items-center justify-between gap-2">
        {/* Viewing Mode Segmented Control */}
        <div className="inline-flex rounded-md border border-hairline bg-subtle p-0.5">
          {(
            [
              ["original", "Original", Eye],
              ["overlay", "Grad-CAM", Layers],
              ["split", "Split Compare", SplitSquareHorizontal],
            ] as const
          ).map(([key, label, Icon]) => (
            <button
              key={key}
              type="button"
              onClick={() => onModeChange(key)}
              disabled={!item || Boolean(item.error)}
              className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-[11.5px] font-medium transition-colors disabled:opacity-40 ${
                mode === key
                  ? "bg-panel text-ink shadow-sm border border-hairline"
                  : "text-inkSecondary hover:text-ink"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              <span>{label}</span>
            </button>
          ))}
        </div>

        {/* Opacity Slider (when Overlay or Split active) */}
        <div className="flex items-center gap-3">
          {(mode === "overlay" || mode === "split") && item && !item.error && (
            <div className="flex items-center gap-2">
              <label
                htmlFor="cam-opacity"
                className="text-[11px] font-medium text-inkSecondary whitespace-nowrap"
              >
                Opacity
              </label>
              <input
                id="cam-opacity"
                type="range"
                min={0}
                max={100}
                value={Math.round(opacity * 100)}
                onChange={(e) => onOpacityChange(Number(e.target.value) / 100)}
                className="w-24 accent-[var(--accent-primary)] cursor-pointer"
              />
              <span className="font-mono tabular-nums text-[11px] text-ink w-8 text-right">
                {Math.round(opacity * 100)}%
              </span>
            </div>
          )}

          {/* Zoom Controls */}
          <div className="inline-flex items-center rounded-md border border-hairline bg-subtle p-0.5">
            {ZOOM_OPTIONS.map((z) => (
              <button
                key={String(z.value)}
                type="button"
                onClick={() => setZoom(z.value)}
                disabled={!item || Boolean(item.error)}
                className={`rounded px-2 py-0.5 font-mono text-[11px] transition-colors disabled:opacity-40 ${
                  zoom === z.value
                    ? "bg-panel text-ink shadow-sm border border-hairline font-semibold"
                    : "text-inkSecondary hover:text-ink"
                }`}
              >
                {z.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Darkroom Optical Stage */}
      <div className="flex-1 min-h-0 p-4 flex flex-col items-center justify-center overflow-auto">
        {!item ? (
          <div className="text-center max-w-sm space-y-2.5">
            <div className="h-12 w-12 rounded-lg border border-hairline bg-panel mx-auto flex items-center justify-center">
              <Microscope className="h-6 w-6 text-inkMuted" />
            </div>
            <h2 className="text-sm font-semibold text-ink">Optical Specimen Stage</h2>
            <p className="text-xs text-inkSecondary leading-relaxed">
              Upload one or more single-cell microscopy patches—or run the synthetic pipeline check
              from the left rail—to inspect calibrated probabilities, certified SGR referral
              thresholds, and Grad-CAM saliency maps.
            </p>
          </div>
        ) : item.error ? (
          <div className="rounded-lg border border-uncertBorder bg-uncertBg p-5 max-w-md text-center space-y-1.5">
            <div className="text-xs font-semibold uppercase tracking-wider text-uncertFg">
              Input Validation Error
            </div>
            <div className="font-mono text-xs text-ink">{item.filename}</div>
            <p className="text-xs text-uncertFg">{item.error}</p>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-3 max-w-full">
            {/* Darkroom Matte Frame */}
            <div className="rounded-lg bg-stage p-3.5 border border-black/30 shadow-sm relative">
              {/* Top corner metadata overlay */}
              <div className="flex items-center justify-between gap-3 mb-2 text-[10.5px] font-mono text-slate-300">
                <span className="truncate max-w-[240px]">{item.filename}</span>
                <span className="tabular-nums text-slate-400">
                  {item.image_width && item.image_height
                    ? `${item.image_width}×${item.image_height} → 224² px`
                    : "224×224 px"}
                </span>
              </div>

              {/* Canvas Container */}
              <div
                ref={stageBoxRef}
                className="relative overflow-hidden rounded border border-white/10 select-none bg-black flex items-center justify-center"
                style={canvasStyle}
                onMouseDown={(e) => {
                  if (mode === "split") {
                    setDraggingSplit(true);
                    updateSplitFromClientX(e.clientX);
                  }
                }}
              >
                <canvas
                  ref={canvasRef}
                  className={`w-full h-full block ${zoom !== "fit" && zoom >= 2 ? "pixelated" : ""}`}
                />

                {/* Synthetic Phantom Badge */}
                {item.synthetic_phantom && (
                  <div className="absolute top-2 left-2 rounded bg-amber-950/90 border border-amber-500/60 px-2 py-0.5 text-[10px] font-mono font-semibold text-amber-200 pointer-events-none">
                    SYNTHETIC PHANTOM · NOT REAL MICROSCOPY
                  </div>
                )}

                {/* Split Compare Draggable Divider */}
                {mode === "split" && (
                  <>
                    <div
                      className="absolute inset-y-0 w-0.5 bg-white/90 shadow pointer-events-none"
                      style={{ left: `${splitRatio * 100}%` }}
                    >
                      <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 h-7 w-7 rounded-full bg-white text-slate-900 shadow-md flex items-center justify-center cursor-ew-resize pointer-events-auto">
                        <Maximize2 className="h-3.5 w-3.5 rotate-45" />
                      </div>
                    </div>
                    <span className="absolute bottom-2 left-2 rounded bg-black/75 px-1.5 py-0.5 text-[10px] font-mono text-slate-200 pointer-events-none">
                      Original
                    </span>
                    <span className="absolute bottom-2 right-2 rounded bg-black/75 px-1.5 py-0.5 text-[10px] font-mono text-slate-200 pointer-events-none">
                      Grad-CAM
                    </span>
                  </>
                )}

                {/* Lazy Grad-CAM Loading Overlay */}
                {gradcamLoading && (mode === "overlay" || mode === "split") && (
                  <div className="absolute inset-0 bg-black/60 flex flex-col items-center justify-center gap-2 text-slate-200 text-xs">
                    <Loader2 className="h-5 w-5 animate-spin" />
                    <span>Computing Grad-CAM saliency…</span>
                  </div>
                )}
              </div>

              {/* Magma Legend Strip */}
              {(mode === "overlay" || mode === "split") && item.gradcam_png_b64 && (
                <div className="mt-2.5 flex items-center gap-2 text-[10px] font-mono text-slate-400">
                  <span>Low</span>
                  <div
                    className="h-1.5 flex-1 rounded-full"
                    style={{
                      background:
                        "linear-gradient(90deg, #000004 0%, #3b0f70 25%, #8c2981 50%, #de4968 75%, #fcfdbf 100%)",
                    }}
                  />
                  <span>High (magma)</span>
                </div>
              )}
            </div>

            {/* Honest Scientific Micro-Caption */}
            <p className="text-[11px] text-inkMuted text-center max-w-md">
              Grad-CAM highlights spatial regions influencing model logits; visual aid only, not
              evidence of embryological morphology criteria.
            </p>
          </div>
        )}
      </div>
    </section>
  );
}
