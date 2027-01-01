"""The Predictor: load a registered model once, then classify, calibrate and triage images.

``predict`` returns a :class:`Prediction` with the calibrated probabilities, the conformal
prediction set, and a ``defer`` flag. The deferral decision uses only the certified
selective-prediction threshold (SGR); the conformal set is reported alongside as the set of
plausible classes and is deliberately *not* used to decide, because conformal sets do not
control the error rate of the predictions they accept (Mehrtens et al., 2025).
"""

from __future__ import annotations

import csv
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from spermtriage import __version__
from spermtriage.data.images import (
    MAX_SIDE,
    MIN_SIDE,
    ImageValidationError,
    load_square,
    square_resize,
)
from spermtriage.evaluation.conformal import predict_sets
from spermtriage.evaluation.metrics import softmax
from spermtriage.inference.model_registry import ModelRegistry, RegisteredModel
from spermtriage.models.backbones import get_spec
from spermtriage.models.heads import Classifier

log = logging.getLogger(__name__)

REFER = "Refer to expert"
AUTO = "Auto-classified"


@dataclass
class Prediction:
    source: str
    model_id: str
    model_version: str
    label: str | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    calibrated_confidence: float | None = None
    prediction_set: list[str] = field(default_factory=list)
    defer: bool = True
    reason: str = ""
    error: str | None = None
    explanation: np.ndarray | None = field(default=None, repr=False)

    @property
    def decision(self) -> str:
        if self.error:
            return "Error"
        return REFER if self.defer else AUTO

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "software_version": __version__,
            "label": self.label,
            "calibrated_confidence": self.calibrated_confidence,
            "probabilities": self.probabilities,
            "prediction_set": self.prediction_set,
            "decision": self.decision,
            "reason": self.reason,
            "error": self.error,
        }


class Predictor:
    """Wraps one registered model. Construct once; reuse for every image."""

    def __init__(self, entry: RegisteredModel, model: Classifier) -> None:
        self.entry = entry
        self.model = model.eval()
        self.classes = entry.classes

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_registry(
        cls, registry: ModelRegistry, model_id: str, pretrained_backbone: bool = True
    ) -> Predictor:
        entry = registry.get(model_id)
        weights = entry.verify_weights()
        model = Classifier.build(
            entry.backbone,
            len(entry.classes),
            entry.image_size,
            dropout=0.0,
            pretrained=pretrained_backbone and entry.mode == "linear_probe",
        )
        if entry.mode == "finetune":
            state = torch.load(weights, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
        else:
            head = np.load(weights)
            linear = model.head[-1]
            assert isinstance(linear, nn.Linear)
            with torch.no_grad():
                linear.weight.copy_(torch.from_numpy(head["weight"]))
                linear.bias.copy_(torch.from_numpy(head["bias"]))
        log.info("Loaded model %s (sha256 verified)", entry.id)
        return cls(entry, model)

    # ------------------------------------------------------------------ inference
    def _tensor(self, image: str | Path | np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
        if isinstance(image, np.ndarray):
            rgb = self._normalize_array(image)
            arr = square_resize(rgb, self.entry.image_size)
        else:
            arr = load_square(image, self.entry.image_size)
        return torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0).contiguous(), arr

    @staticmethod
    def _normalize_array(image: np.ndarray) -> np.ndarray:
        """Accept HxW grayscale, HxWx3 RGB, or HxWx4 RGBA arrays with size validation."""
        if image.ndim == 2:
            rgb = np.stack([image, image, image], axis=-1)
        elif image.ndim == 3 and image.shape[2] == 3:
            rgb = image
        elif image.ndim == 3 and image.shape[2] == 4:
            rgb = image[..., :3]
        else:
            raise ImageValidationError("Array input must be H x W grayscale or H x W x 3/4 RGB(A)")
        h, w = rgb.shape[:2]
        if min(h, w) < MIN_SIDE or max(h, w) > MAX_SIDE:
            raise ImageValidationError(f"Image size {w}x{h} is outside {MIN_SIDE}-{MAX_SIDE} px")
        if np.issubdtype(rgb.dtype, np.floating):
            mx = float(np.nanmax(rgb)) if rgb.size else 0.0
            scaled = rgb * 255.0 if mx <= 1.0 else rgb
            rgb = np.clip(np.nan_to_num(scaled), 0.0, 255.0).astype(np.uint8)
        elif rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        return rgb

    def predict(self, image: str | Path | np.ndarray, explain: bool = False) -> Prediction:
        source = str(image) if not isinstance(image, np.ndarray) else "<array>"
        pred = Prediction(source, self.entry.id, self.entry.version)
        try:
            x, _ = self._tensor(image)
        except ImageValidationError as exc:
            pred.error, pred.reason = str(exc), "Invalid input"
            return pred
        with torch.no_grad():
            logits = self.model(x).numpy()
        probs = softmax(logits, self.entry.temperature)[0]
        top = int(probs.argmax())
        pred.label = self.classes[top]
        pred.probabilities = {c: float(p) for c, p in zip(self.classes, probs, strict=True)}
        pred.calibrated_confidence = float(probs[top])
        q = self.entry.conformal.threshold
        q_arr: float | np.ndarray = (
            np.array([math.inf if v is None else v for v in q])
            if len(q) > 1
            else (math.inf if q[0] is None else q[0])
        )
        members = predict_sets(self.entry.conformal.method, probs[None, :], q_arr)[0]
        pred.prediction_set = [c for c, m in zip(self.classes, members, strict=True) if m]
        pred.defer, pred.reason = self._triage(pred.calibrated_confidence)
        if explain:
            from spermtriage.explain.gradcam import gradcam

            pred.explanation = gradcam(
                self.model, x, get_spec(self.entry.backbone).gradcam_layer, top
            )
        return pred

    def _triage(self, confidence: float) -> tuple[bool, str]:
        pol = self.entry.selective
        if pol.threshold is None:
            return True, (
                f"No threshold could certify {100 * pol.target_accuracy:.0f}% accuracy on this "
                "model's calibration data; every image is referred."
            )
        if confidence >= pol.threshold:
            return (
                False,
                f"Calibrated confidence {confidence:.3f} >= certified threshold "
                f"{pol.threshold:.3f}",
            )
        return (
            True,
            f"Calibrated confidence {confidence:.3f} < certified threshold {pol.threshold:.3f}",
        )

    def predict_paths(self, paths: list[Path], explain: bool = False) -> list[Prediction]:
        return [self.predict(p, explain=explain) for p in paths]

    # ------------------------------------------------------------------ export
    def render_csv(
        self,
        rows: list[Prediction],
        *,
        reviewer_notes: dict[str, str] | None = None,
        reviewed_flags: dict[str, bool] | None = None,
    ) -> str:
        """Render batch predictions as a canonical CSV string (strictly in memory)."""
        import io

        buf = io.StringIO()
        w = csv.writer(buf)
        include_review = bool(reviewer_notes or reviewed_flags)
        header = [
            "file",
            "model_id",
            "model_version",
            "software_version",
            "label",
            "calibrated_confidence",
            "prediction_set",
            "decision",
            "reason",
            "error",
            *[f"p_{c}" for c in self.classes],
        ]
        if include_review:
            header.extend(["reviewer_reviewed", "reviewer_note"])
        w.writerow(header)
        for r in rows:
            row = [
                r.source,
                r.model_id,
                r.model_version,
                __version__,
                r.label or "",
                "" if r.calibrated_confidence is None else f"{r.calibrated_confidence:.4f}",
                "|".join(r.prediction_set),
                r.decision,
                r.reason,
                r.error or "",
                *[f"{r.probabilities.get(c, float('nan')):.4f}" for c in self.classes],
            ]
            if include_review:
                key = r.source
                alt_key = Path(r.source).name
                flagged = bool(
                    (reviewed_flags or {}).get(key, (reviewed_flags or {}).get(alt_key, False))
                )
                note = (reviewer_notes or {}).get(key, (reviewer_notes or {}).get(alt_key, ""))
                row.extend(["yes" if flagged else "no", note])
            w.writerow(row)
        return buf.getvalue()

    def write_csv(
        self,
        rows: list[Prediction],
        path: Path,
        *,
        reviewer_notes: dict[str, str] | None = None,
        reviewed_flags: dict[str, bool] | None = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            self.render_csv(rows, reviewer_notes=reviewer_notes, reviewed_flags=reviewed_flags),
            encoding="utf-8",
            newline="",
        )

    def render_html_report(
        self,
        rows: list[Prediction],
        *,
        reviewer_notes: dict[str, str] | None = None,
        reviewed_flags: dict[str, bool] | None = None,
    ) -> str:
        """Render a standalone, print-ready clinical-research HTML audit report."""
        import html as html_lib
        from datetime import UTC, datetime

        n_total = len(rows)
        n_auto = sum(1 for r in rows if r.decision == AUTO)
        n_refer = sum(1 for r in rows if r.decision == REFER)
        n_err = sum(1 for r in rows if r.error)
        auto_pct = (100.0 * n_auto / n_total) if n_total else 0.0
        refer_pct = (100.0 * n_refer / n_total) if n_total else 0.0
        pol = self.entry.selective
        certified = pol.threshold is not None
        thr_str = (
            f"≥ {pol.threshold:.3f} (certified {pol.method.upper()}, "
            f"target ≥ {100 * pol.target_accuracy:.0f}%, δ = {pol.delta})"
            if pol.threshold is not None
            else "None — UNCERTIFIED (every image referred to expert; zero silent plug-in fallback)"
        )
        esc = html_lib.escape
        include_review = bool(reviewer_notes or reviewed_flags)
        generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

        class_counts: dict[str, int] = {c: 0 for c in self.classes}
        for r in rows:
            if r.label in class_counts and not r.error:
                class_counts[r.label] += 1
        class_summary = " · ".join(f"{c}: {class_counts[c]}" for c in self.classes)

        tr_lines = []
        for idx, r in enumerate(rows, start=1):
            conf = "—" if r.calibrated_confidence is None else f"{r.calibrated_confidence:.3f}"
            if r.decision == AUTO:
                badge = "<span class='pill pill-auto'>✓ Auto-classified</span>"
            elif r.decision == REFER:
                badge = "<span class='pill pill-refer'>⚠ Refer to expert</span>"
            else:
                badge = "<span class='pill pill-err'>✖ Error</span>"
            probs_s = ", ".join(
                f"{c}: {100 * r.probabilities.get(c, 0.0):.1f}%" for c in self.classes
            )
            review_td = ""
            if include_review:
                key = r.source
                alt_key = Path(r.source).name
                flagged = bool(
                    (reviewed_flags or {}).get(key, (reviewed_flags or {}).get(alt_key, False))
                )
                note = (reviewer_notes or {}).get(key, (reviewer_notes or {}).get(alt_key, ""))
                flag_txt = "Reviewed" if flagged else "Pending"
                review_cell = f"{flag_txt}: {note}" if note else flag_txt
                review_td = f"<td>{esc(review_cell)}</td>"
            tr_lines.append(
                f"<tr><td class='num'>{idx}</td>"
                f"<td class='mono'>{esc(Path(r.source).name)}</td>"
                f"<td>{badge}</td>"
                f"<td><strong>{esc(r.label or r.error or '—')}</strong></td>"
                f"<td class='num'>{conf}</td>"
                f"<td>{esc(', '.join(r.prediction_set) or '—')}</td>"
                f"<td class='mono small'>{esc(probs_s if r.probabilities else '—')}</td>"
                f"<td class='small'>{esc(r.error or r.reason)}</td>"
                f"{review_td}</tr>"
            )

        cert_pill = (
            "<span class='pill pill-auto'>✓ CERTIFIED SGR</span>"
            if certified
            else "<span class='pill pill-err'>⊘ UNCERTIFIED · REFER ALL</span>"
        )
        review_th = "<th>Reviewer Note</th>" if include_review else ""
        return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>SpermTriage Batch Triage Report — {esc(self.entry.id)}</title>
<style>
  :root {{
    --canvas: #F7F8FA; --panel: #FFFFFF; --subtle: #F1F4F8; --border: #E2E6EC;
    --text: #111827; --muted: #4B5563; --accent: #1E40AF;
    --auto-fg: #0E6B3C; --auto-bg: #E7F5EE; --auto-bd: #A6D9BE;
    --refer-fg: #924D00; --refer-bg: #FEF3E2; --refer-bd: #E8BE7D;
    --err-fg: #9B1C1C; --err-bg: #FDECEC; --err-bd: #E7A1A1;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: Inter, 'IBM Plex Sans', system-ui, -apple-system, sans-serif;
    margin: 0; padding: 28px; background: var(--canvas); color: var(--text);
    font-size: 13px; line-height: 1.5;
  }}
  .sheet {{
    max-width: 1180px; margin: 0 auto; background: var(--panel);
    border: 1px solid var(--border); border-radius: 8px; padding: 28px 32px;
  }}
  header {{
    display: flex; justify-content: space-between; align-items: flex-start;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 16px;
  }}
  h1 {{ margin: 0 0 4px 0; font-size: 20px; letter-spacing: -0.01em; }}
  .subtitle {{ color: var(--muted); font-size: 12px; }}
  .notice {{
    margin: 16px 0; padding: 10px 14px; border-radius: 6px;
    background: var(--refer-bg); border: 1px solid var(--refer-bd);
    color: var(--refer-fg); font-size: 12.5px;
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px; margin: 16px 0;
  }}
  .kpi {{
    background: var(--subtle); border: 1px solid var(--border);
    border-radius: 6px; padding: 12px 14px;
  }}
  .kpi-label {{
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em;
    color: var(--muted); font-weight: 600;
  }}
  .kpi-val {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-variant-numeric: tabular-nums; font-size: 20px; font-weight: 700; margin-top: 4px;
  }}
  .meta-grid {{
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px 24px; background: var(--subtle); border: 1px solid var(--border);
    border-radius: 6px; padding: 14px 16px; margin-bottom: 18px; font-size: 12px;
  }}
  .meta-grid dt {{ color: var(--muted); font-weight: 600; }}
  .meta-grid dd {{ margin: 0 0 6px 0; }}
  .mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; }}
  .num {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap;
  }}
  .small {{ font-size: 11.5px; color: var(--muted); }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 12.5px; }}
  th, td {{
    border-bottom: 1px solid var(--border); padding: 8px 10px;
    text-align: left; vertical-align: top;
  }}
  th {{
    background: var(--subtle); font-size: 11px; text-transform: uppercase;
    letter-spacing: 0.04em; color: var(--muted); font-weight: 600;
  }}
  .pill {{
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 11.5px; font-weight: 600; white-space: nowrap; border: 1px solid transparent;
  }}
  .pill-auto {{ color: var(--auto-fg); background: var(--auto-bg); border-color: var(--auto-bd); }}
  .pill-refer {{
    color: var(--refer-fg); background: var(--refer-bg); border-color: var(--refer-bd);
  }}
  .pill-err {{ color: var(--err-fg); background: var(--err-bg); border-color: var(--err-bd); }}
  footer {{
    margin-top: 20px; padding-top: 12px; border-top: 1px solid var(--border);
    font-size: 11px; color: var(--muted); display: flex; justify-content: space-between;
  }}
  @media print {{
    body {{ background: #FFF; padding: 0; }}
    .sheet {{ border: none; padding: 0; max-width: none; }}
    thead {{ display: table-header-group; }}
    tr {{ break-inside: avoid; }}
  }}
</style></head><body>
<div class="sheet">
  <header>
    <div>
      <h1>SpermTriage Batch Triage Report</h1>
      <div class="subtitle">
        Generated {esc(generated_at)} · SpermTriage v{esc(__version__)} ·
        Dataset: {esc(self.entry.dataset.upper())}
      </div>
    </div>
    <div>{cert_pill}</div>
  </header>
  <div class="notice">
    <strong>Intended Use &amp; Governance:</strong> {esc(self.entry.intended_use)}
  </div>
  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Total Cells</div>
      <div class="kpi-val">{n_total}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Auto-Classified</div>
      <div class="kpi-val" style="color:var(--auto-fg)">{n_auto} ({auto_pct:.1f}%)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Referred to Expert</div>
      <div class="kpi-val" style="color:var(--refer-fg)">{n_refer} ({refer_pct:.1f}%)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Input Errors</div>
      <div class="kpi-val" style="color:var(--err-fg)">{n_err}</div>
    </div>
  </div>
  <dl class="meta-grid">
    <div>
      <dt>Registered Model</dt>
      <dd>
        <span class="mono">{esc(self.entry.id)}</span> v{esc(self.entry.version)}
        ({esc(self.entry.backbone)}, {esc(self.entry.mode)})
      </dd>
      <dt>Provenance Scope</dt>
      <dd>
        CPU-feasible MobileNetV3 fold-0 prototype (not Paper D's multi-member GPU ensemble T*)
      </dd>
      <dt>Source Run &amp; Weights SHA-256</dt>
      <dd>
        <span class="mono">{esc(self.entry.source_run)}</span> ·
        <span class="mono">{esc(self.entry.weights_sha256[:16])}…</span>
      </dd>
    </div>
    <div>
      <dt>Selective Referral Rule</dt>
      <dd>{esc(thr_str)}</dd>
      <dt>Calibration &amp; Conformal Set</dt>
      <dd>
        Temperature <span class="mono">T = {self.entry.temperature:.3f}</span> ·
        {esc(self.entry.conformal.method.upper())}
        (target coverage {100 * (1 - self.entry.conformal.alpha):.0f}%)
      </dd>
      <dt>Top-Class Distribution</dt>
      <dd>{esc(class_summary)}</dd>
    </div>
  </dl>
  <table><thead><tr>
    <th class="num">#</th><th>File</th><th>Decision</th><th>Top Class</th>
    <th class="num">Conf. (MSP)</th><th>Plausible Set</th><th>Calibrated Probabilities</th>
    <th>Rule Rationale</th>{review_th}
  </tr></thead><tbody>
{"".join(tr_lines)}
  </tbody></table>
  <footer>
    <span>SpermTriage Research Decision-Support Workbench · Strictly in-memory inference</span>
    <span>Source commit: {esc(self.entry.source_commit[:12])}</span>
  </footer>
</div></body></html>
"""

    def write_html_report(
        self,
        rows: list[Prediction],
        path: Path,
        *,
        reviewer_notes: dict[str, str] | None = None,
        reviewed_flags: dict[str, bool] | None = None,
    ) -> None:
        """Write a standalone, print-ready HTML batch triage report (printable to PDF)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            self.render_html_report(
                rows, reviewer_notes=reviewer_notes, reviewed_flags=reviewed_flags
            ),
            encoding="utf-8",
        )
