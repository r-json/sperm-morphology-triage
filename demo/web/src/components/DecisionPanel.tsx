"use client";

import React, { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import type { ModelSummary, QueueItem } from "@/lib/types";
import { ConfidenceGauge } from "./ConfidenceGauge";

interface DecisionPanelProps {
  item: QueueItem | null;
  model: ModelSummary | null;
  provenanceNotice: string;
  onToggleReviewed: (id: string) => void;
  onNoteChange: (id: string, note: string) => void;
}

export function DecisionPanel({
  item,
  model,
  provenanceNotice,
  onToggleReviewed,
  onNoteChange,
}: DecisionPanelProps) {
  const [auditOpen, setAuditOpen] = useState(false);

  if (!model) {
    return (
      <aside className="w-full lg:w-[372px] shrink-0 border-l border-hairline bg-panel p-5 text-xs text-inkMuted">
        Loading model registry…
      </aside>
    );
  }

  if (!item) {
    return (
      <aside
        aria-label="Statistical decision evidence"
        className="w-full lg:w-[372px] shrink-0 border-l border-hairline bg-panel p-4 flex flex-col gap-3.5 overflow-y-auto"
      >
        <div className="text-[11px] font-semibold uppercase tracking-wider text-inkSecondary">
          Active Policy Summary
        </div>
        <ConfidenceGauge
          confidence={null}
          threshold={model.selective.threshold}
          targetAccuracy={model.selective.target_accuracy}
          delta={model.selective.delta}
          method={model.selective.method}
          dataset={model.dataset}
        />
        <div className="rounded-md border border-hairline bg-subtle/50 p-3 text-xs space-y-1.5">
          <div className="font-semibold text-ink">How Triage Decisions Work</div>
          <p className="text-inkSecondary leading-relaxed">
            <strong>Auto-classified</strong> requires calibrated maximum softmax probability (MSP)
            to clear the finite-sample SGR threshold. Otherwise—or whenever calibration data is too
            small to certify (e.g., HuSHeM)—the cell is routed to <strong>Refer to expert</strong>.
          </p>
          <p className="text-inkSecondary leading-relaxed">
            The <strong>90% LAC conformal set</strong> is reported alongside as decision support
            and intentionally does not drive referral.
          </p>
        </div>
      </aside>
    );
  }

  const isAuto = item.decision === "Auto-classified";
  const isErr = Boolean(item.error);
  const sortedProbs = Object.entries(item.probabilities).sort((a, b) => b[1] - a[1]);
  const psetLookup = new Set(item.prediction_set);
  const conformalCov = Math.round((1 - model.conformal.alpha) * 100);

  return (
    <aside
      aria-label="Statistical decision evidence"
      className="w-full lg:w-[372px] shrink-0 border-l border-hairline bg-panel flex flex-col min-h-0 overflow-y-auto"
    >
      <div className="p-3.5 space-y-3.5">
        {/* 1. Hero Decision Card */}
        <div
          className={`rounded-md border p-3.5 ${
            isErr
              ? "border-uncertBorder bg-uncertBg"
              : isAuto
                ? "border-autoBorder bg-autoBg"
                : "border-referBorder bg-referBg"
          }`}
        >
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-2">
              {isErr ? (
                <XCircle className="h-5 w-5 text-uncertFg shrink-0" />
              ) : isAuto ? (
                <CheckCircle2 className="h-5 w-5 text-autoFg shrink-0" />
              ) : (
                <AlertTriangle className="h-5 w-5 text-referFg shrink-0" />
              )}
              <div>
                <div
                  className={`text-xs font-bold uppercase tracking-wide ${
                    isErr ? "text-uncertFg" : isAuto ? "text-autoFg" : "text-referFg"
                  }`}
                >
                  {item.decision}
                </div>
                <div className="text-[15px] font-semibold text-ink mt-0.5">
                  {isErr ? "No Prediction Produced" : item.label}
                </div>
              </div>
            </div>
            {item.latency_ms > 0 && (
              <span className="inline-flex items-center gap-1 rounded bg-panel/80 border border-hairline px-1.5 py-0.5 font-mono tabular-nums text-[10.5px] text-inkSecondary">
                <Clock className="h-2.5 w-2.5" />
                {item.latency_ms.toFixed(0)} ms
              </span>
            )}
          </div>
          <p className="mt-2 text-[11.5px] text-inkSecondary leading-snug">
            {item.error || item.reason}
          </p>
        </div>

        {/* 2. Confidence vs Threshold Gauge */}
        {!isErr && (
          <ConfidenceGauge
            confidence={item.calibrated_confidence}
            threshold={model.selective.threshold}
            targetAccuracy={model.selective.target_accuracy}
            delta={model.selective.delta}
            method={model.selective.method}
            dataset={model.dataset}
          />
        )}

        {/* 3. Calibrated Class Probabilities */}
        {!isErr && sortedProbs.length > 0 && (
          <div className="rounded-md border border-hairline p-3 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-inkSecondary">
                Calibrated Probabilities
              </span>
              <span className="font-mono tabular-nums text-[10.5px] text-inkMuted">
                T = {model.temperature.toFixed(3)}
              </span>
            </div>

            <div className="space-y-2">
              {sortedProbs.map(([cls, prob], idx) => {
                const inSet = psetLookup.has(cls);
                const pct = Math.max(0, Math.min(100, prob * 100));
                return (
                  <div key={cls} className="space-y-1">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span
                          className={`truncate ${
                            idx === 0 ? "font-semibold text-ink" : "text-inkSecondary"
                          }`}
                        >
                          {cls}
                        </span>
                        {inSet && (
                          <span className="rounded border border-accentBorder bg-accentSoft px-1 py-0.2 text-[9.5px] font-medium text-accent whitespace-nowrap">
                            In {conformalCov}% LAC
                          </span>
                        )}
                      </div>
                      <span className="font-mono tabular-nums text-xs font-medium text-ink">
                        {pct.toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-1.5 w-full rounded-full bg-subtle overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-200"
                        style={{
                          width: `${pct}%`,
                          backgroundColor:
                            idx === 0
                              ? isAuto
                                ? "var(--status-auto-bar)"
                                : "var(--accent-primary)"
                              : "var(--border-strong)",
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* 4. Conformal Plausible Set Card */}
        {!isErr && (
          <div className="rounded-md border border-hairline p-3 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-inkSecondary">
                Plausible Classes ({model.conformal.method.toUpperCase()} {conformalCov}%)
              </span>
              <span className="font-mono tabular-nums text-[11px] text-inkMuted">
                |S| = {item.prediction_set.length}
              </span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {item.prediction_set.length > 0 ? (
                item.prediction_set.map((cls) => (
                  <span
                    key={cls}
                    className="rounded-md border border-accentBorder bg-accentSoft px-2 py-0.5 text-xs font-medium text-accent"
                  >
                    {cls}
                  </span>
                ))
              ) : (
                <span className="text-xs text-inkMuted">(empty set)</span>
              )}
            </div>
            <p className="text-[11px] text-inkMuted leading-snug">
              Split-conformal set shown strictly as decision support; deferral is governed
              exclusively by the SGR certified rule.
            </p>
          </div>
        )}

        {/* 5. Session-Only Human Reviewer Annotation */}
        <div className="rounded-md border border-hairline bg-subtle/40 p-3 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-inkSecondary">
              Session Review Annotation
            </span>
            <button
              type="button"
              onClick={() => onToggleReviewed(item.id)}
              className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10.5px] font-semibold transition-colors ${
                item.reviewed
                  ? "border-autoBorder bg-autoBg text-autoFg"
                  : "border-hairline bg-panel text-inkSecondary hover:bg-hover"
              }`}
            >
              <ShieldCheck className="h-3 w-3" />
              <span>{item.reviewed ? "Reviewed" : "Mark Reviewed"}</span>
            </button>
          </div>
          <textarea
            rows={2}
            value={item.reviewerNote}
            onChange={(e) => onNoteChange(item.id, e.target.value)}
            placeholder="Optional local research note (included in CSV/HTML report, never sent to server storage)…"
            className="w-full rounded border border-hairline bg-panel px-2.5 py-1.5 text-xs text-ink placeholder:text-inkMuted focus:border-accent focus:outline-none resize-none"
          />
        </div>

        {/* 6. Collapsible Technical Provenance & Audit */}
        <div className="rounded-md border border-hairline overflow-hidden">
          <button
            type="button"
            onClick={() => setAuditOpen((v) => !v)}
            className="w-full px-3 py-2 bg-subtle/60 hover:bg-hover flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-inkSecondary transition-colors"
          >
            <span>Provenance &amp; Audit Metadata</span>
            {auditOpen ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" />
            )}
          </button>
          {auditOpen && (
            <div className="p-3 text-[11px] space-y-1.5 border-t border-hairline bg-panel">
              <div className="flex justify-between gap-2">
                <span className="text-inkMuted">Model</span>
                <span className="font-mono text-ink">
                  {model.id} v{model.version}
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-inkMuted">Source run</span>
                <span className="font-mono text-ink truncate max-w-[200px]" title={model.source_run}>
                  {model.source_run}
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-inkMuted">Weights SHA-256</span>
                <span className="font-mono text-ink">{model.weights_sha256.slice(0, 16)}…</span>
              </div>
              <p className="pt-1.5 border-t border-hairline text-inkSecondary leading-relaxed">
                {provenanceNotice}
              </p>
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
