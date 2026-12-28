"use client";

import React from "react";

interface ConfidenceGaugeProps {
  confidence: number | null;
  threshold: number | null;
  targetAccuracy: number;
  delta: number;
  method: string;
  dataset: string;
}

export function ConfidenceGauge({
  confidence,
  threshold,
  targetAccuracy,
  delta,
  method,
  dataset,
}: ConfidenceGaugeProps) {
  const certified = threshold !== null;
  const clampedConf = confidence === null ? null : Math.max(0, Math.min(1, confidence));
  const clampedThr = threshold === null ? null : Math.max(0, Math.min(1, threshold));
  const passed = certified && clampedConf !== null && clampedThr !== null && clampedConf >= clampedThr;
  const margin =
    certified && clampedConf !== null && clampedThr !== null ? clampedConf - clampedThr : null;

  // Map [0, 1] into SVG track coordinates [12, 308] (width 296)
  const trackX = 12;
  const trackW = 296;
  const toX = (v: number) => trackX + v * trackW;

  const confX = clampedConf !== null ? toX(clampedConf) : null;
  const thrX = clampedThr !== null ? toX(clampedThr) : null;

  return (
    <div className="rounded-md border border-hairline bg-subtle/60 p-3">
      <div className="flex items-baseline justify-between gap-2 mb-1.5">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-inkSecondary">
          Calibrated Confidence vs. {method.toUpperCase()} Threshold
        </span>
        <span className="font-mono tabular-nums text-xs font-semibold text-ink">
          {clampedConf === null ? "—" : clampedConf.toFixed(3)}
        </span>
      </div>

      <svg
        viewBox="0 0 320 62"
        className="w-full h-[62px] block select-none"
        role="img"
        aria-label={
          certified
            ? `Calibrated confidence ${clampedConf?.toFixed(3) ?? "none"} versus certified threshold ${clampedThr?.toFixed(3)}`
            : `Uncertified dataset ${dataset.toUpperCase()}; no acceptance threshold`
        }
      >
        <defs>
          <pattern
            id="uncertHatch"
            width="6"
            height="6"
            patternUnits="userSpaceOnUse"
            patternTransform="rotate(45)"
          >
            <rect width="6" height="6" fill="var(--gauge-uncert)" />
            <line
              x1="0"
              y1="0"
              x2="0"
              y2="6"
              stroke="var(--status-uncert-border)"
              strokeWidth="1.5"
            />
          </pattern>
        </defs>

        {/* Base track */}
        <rect
          x={trackX}
          y={20}
          width={trackW}
          height={12}
          rx={3}
          fill={certified ? "var(--gauge-refer)" : "url(#uncertHatch)"}
          stroke="var(--border-hairline)"
          strokeWidth={1}
        />

        {/* Certified acceptance zone */}
        {certified && thrX !== null && (
          <rect
            x={thrX}
            y={20}
            width={Math.max(0, trackX + trackW - thrX)}
            height={12}
            rx={2}
            fill="var(--gauge-accept)"
          />
        )}

        {/* Confidence fill bar */}
        {confX !== null && (
          <rect
            x={trackX}
            y={23}
            width={Math.max(2, confX - trackX)}
            height={6}
            rx={2}
            fill={
              !certified
                ? "var(--status-uncert-bar)"
                : passed
                  ? "var(--status-auto-bar)"
                  : "var(--status-refer-bar)"
            }
          />
        )}

        {/* Certified threshold tick */}
        {certified && thrX !== null && (
          <g>
            <line
              x1={thrX}
              y1={12}
              x2={thrX}
              y2={38}
              stroke="var(--gauge-threshold)"
              strokeWidth={1.75}
              strokeDasharray="2 1.5"
            />
            <text
              x={Math.min(thrX, 276)}
              y={10}
              textAnchor="middle"
              className="font-mono"
              fontSize="9.5"
              fontWeight="600"
              fill="var(--text-primary)"
            >
              τ={clampedThr?.toFixed(3)}
            </text>
          </g>
        )}

        {/* Confidence marker needle */}
        {confX !== null && (
          <g>
            <circle
              cx={confX}
              cy={26}
              r={5}
              fill="var(--surface-panel)"
              stroke={
                !certified
                  ? "var(--status-uncert-fg)"
                  : passed
                    ? "var(--status-auto-fg)"
                    : "var(--status-refer-fg)"
              }
              strokeWidth={2.25}
            />
          </g>
        )}

        {/* Scale ticks */}
        {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
          const x = toX(tick);
          return (
            <g key={tick}>
              <line
                x1={x}
                y1={34}
                x2={x}
                y2={38}
                stroke="var(--border-strong)"
                strokeWidth={1}
              />
              <text
                x={x}
                y={50}
                textAnchor={tick === 0 ? "start" : tick === 1 ? "end" : "middle"}
                className="font-mono"
                fontSize="9.5"
                fill="var(--text-muted)"
              >
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="mt-1 flex items-center justify-between gap-2 text-[11px]">
        {certified ? (
          <>
            <span className="text-inkSecondary">
              Target ≥ {(targetAccuracy * 100).toFixed(0)}% (1−δ ={" "}
              {((1 - delta) * 100).toFixed(0)}%)
            </span>
            {margin !== null && (
              <span
                className={`font-mono tabular-nums font-semibold ${
                  passed ? "text-autoFg" : "text-referFg"
                }`}
              >
                {margin >= 0 ? "+" : ""}
                {margin.toFixed(3)} vs τ
              </span>
            )}
          </>
        ) : (
          <span className="font-medium text-uncertFg">
            Uncertified ({dataset.toUpperCase()}): no finite-sample acceptance zone — 100% referred.
          </span>
        )}
      </div>
    </div>
  );
}
