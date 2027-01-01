"use client";

import React from "react";
import { CheckCircle2, Lock, ShieldAlert, X } from "lucide-react";
import type { ModelSummary } from "@/lib/types";

interface ModelCardModalProps {
  open: boolean;
  onClose: () => void;
  model: ModelSummary | null;
  provenanceNotice: string;
  privacyNotice: string;
  intendedUse: string;
  mode: "model" | "shortcuts";
}

export function ModelCardModal({
  open,
  onClose,
  model,
  provenanceNotice,
  privacyNotice,
  intendedUse,
  mode,
}: ModelCardModalProps) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      role="dialog"
      aria-modal="true"
      onClick={onClose}
    >
      <div
        className="w-full max-w-2xl max-h-[86vh] overflow-y-auto rounded-lg border border-hairline bg-panel shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-hairline px-5 py-3.5">
          <div>
            <h2 className="text-[15px] font-semibold text-ink">
              {mode === "model"
                ? "Model Provenance, Certification & Governance"
                : "Workbench Keyboard Shortcuts"}
            </h2>
            <p className="text-xs text-inkMuted mt-0.5">
              {mode === "model"
                ? "Verified directly from models/registry.yaml"
                : "Designed for rapid pathology-style batch triage"}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close modal"
            className="rounded-md p-1.5 text-inkSecondary hover:bg-hover hover:text-ink"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {mode === "shortcuts" ? (
          <div className="p-5 grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
            {[
              ["↓ / J", "Next cell in filtered queue"],
              ["↑ / K", "Previous cell in filtered queue"],
              ["G", "Toggle Grad-CAM overlay / original"],
              ["1 / 2 / 3", "Original / Overlay / Split Compare"],
              ["R", "Toggle Reviewed flag on selected cell"],
              ["D", "Toggle Light / Darkroom theme"],
              ["?", "Open keyboard shortcuts"],
              ["Esc", "Close active modal"],
            ].map(([key, desc]) => (
              <div
                key={key}
                className="flex items-center justify-between rounded-md border border-hairline bg-subtle/60 px-3 py-2"
              >
                <span className="text-inkSecondary">{desc}</span>
                <kbd className="rounded border border-strong bg-panel px-1.5 py-0.5 font-mono text-[11px] font-semibold text-ink">
                  {key}
                </kbd>
              </div>
            ))}
          </div>
        ) : (
          model && (
            <div className="p-5 space-y-4 text-xs">
              {/* Governance + Privacy */}
              <div className="rounded-md border border-referBorder bg-referBg p-3 text-referFg space-y-1">
                <div className="flex items-center gap-1.5 font-semibold">
                  <ShieldAlert className="h-4 w-4 shrink-0" />
                  <span>Intended Use &amp; Limitations</span>
                </div>
                <p>{intendedUse}</p>
              </div>

              <div className="rounded-md border border-hairline bg-subtle/70 p-3 flex items-start gap-2.5">
                <Lock className="h-4 w-4 text-autoFg shrink-0 mt-0.5" />
                <div>
                  <div className="font-semibold text-ink">Strictly In-Memory Privacy</div>
                  <p className="text-inkSecondary mt-0.5">{privacyNotice}</p>
                </div>
              </div>

              {/* Provenance Scope */}
              <div className="rounded-md border border-accentBorder bg-accentSoft/60 p-3">
                <div className="font-semibold text-accent mb-1">
                  Demo Prototype vs. Paper D System T*
                </div>
                <p className="text-inkSecondary leading-relaxed">{provenanceNotice}</p>
              </div>

              {/* Registry Metadata Grid */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="rounded-md border border-hairline p-3 space-y-1.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-inkMuted">
                    Model Specification
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-inkSecondary">Registry ID</span>
                    <span className="font-mono text-ink">{model.id}</span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-inkSecondary">Backbone / Mode</span>
                    <span className="font-mono text-ink">
                      {model.backbone} ({model.mode})
                    </span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-inkSecondary">Input Size</span>
                    <span className="font-mono tabular-nums text-ink">
                      {model.image_size} × {model.image_size} px
                    </span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-inkSecondary">Temperature (T)</span>
                    <span className="font-mono tabular-nums text-ink">
                      {model.temperature.toFixed(4)}
                    </span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-inkSecondary">Classes</span>
                    <span className="text-ink text-right">{model.classes.join(", ")}</span>
                  </div>
                </div>

                <div className="rounded-md border border-hairline p-3 space-y-1.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-inkMuted">
                    Risk Control &amp; 5-Fold CV Reference
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-inkSecondary">Selective Policy</span>
                    <span
                      className={`font-mono font-semibold ${
                        model.selective.threshold !== null ? "text-autoFg" : "text-uncertFg"
                      }`}
                    >
                      {model.selective.threshold !== null
                        ? `${model.selective.method.toUpperCase()} ≥ ${model.selective.threshold.toFixed(3)}`
                        : "UNCERTIFIED (Refer All)"}
                    </span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-inkSecondary">Conformal Set</span>
                    <span className="font-mono text-ink">
                      {model.conformal.method.toUpperCase()} ({((1 - model.conformal.alpha) * 100).toFixed(0)}%)
                    </span>
                  </div>
                  {typeof model.metrics.accuracy_mean === "number" && (
                    <div className="flex justify-between gap-2">
                      <span className="text-inkSecondary">5-Fold Accuracy</span>
                      <span className="font-mono tabular-nums text-ink">
                        {(model.metrics.accuracy_mean * 100).toFixed(1)}%
                        {typeof model.metrics.accuracy_sd === "number"
                          ? ` ± ${(model.metrics.accuracy_sd * 100).toFixed(1)}%`
                          : ""}
                      </span>
                    </div>
                  )}
                  {typeof model.metrics.ece_ts_mean === "number" && (
                    <div className="flex justify-between gap-2">
                      <span className="text-inkSecondary">Calibrated ECE</span>
                      <span className="font-mono tabular-nums text-ink">
                        {model.metrics.ece_ts_mean.toFixed(3)}
                      </span>
                    </div>
                  )}
                  {typeof model.metrics.sgr_test_coverage_mean === "number" && (
                    <div className="flex justify-between gap-2">
                      <span className="text-inkSecondary">SGR Coverage</span>
                      <span className="font-mono tabular-nums text-ink">
                        {(model.metrics.sgr_test_coverage_mean * 100).toFixed(1)}%
                      </span>
                    </div>
                  )}
                </div>
              </div>

              {/* Cryptographic Integrity */}
              <div className="rounded-md border border-hairline bg-subtle/50 p-3 space-y-1">
                <div className="flex items-center gap-1.5 font-semibold text-ink">
                  <CheckCircle2 className="h-3.5 w-3.5 text-autoFg" />
                  <span>SHA-256 Verified Weights &amp; Run Provenance</span>
                </div>
                <div className="font-mono text-[11px] text-inkSecondary break-all">
                  SHA-256: {model.weights_sha256}
                </div>
                <div className="font-mono text-[11px] text-inkMuted">
                  Source run: {model.source_run} · Commit: {model.source_commit.slice(0, 12)}
                </div>
              </div>

              {/* Honest Limitations */}
              <div className="text-[11.5px] text-inkSecondary space-y-1 border-t border-hairline pt-3">
                <div className="font-semibold text-ink">Key Scientific Caveats</div>
                <ul className="list-disc pl-4 space-y-1">
                  <li>
                    Statistical risk control holds per image under exchangeability; it is not regulatory clearance.
                  </li>
                  <li>
                    Public benchmarks (HuSHeM, SMIDS) lack donor/slide IDs, so patient-grouped splits are not possible.
                  </li>
                  <li>
                    Overall selective accuracy does not uniformly protect the <code>Abnormal</code> class.
                  </li>
                  <li>
                    Official datasets are CC BY 4.0 and not redistributed in git — download via Mendeley Data
                    (HuSHeM <code>10.17632/tt3yj2pf38.3</code>, SMIDS <code>10.17632/6xvdhc9fyb.1</code>).
                  </li>
                </ul>
              </div>
            </div>
          )
        )}
      </div>
    </div>
  );
}
