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
    def write_csv(self, rows: list[Prediction], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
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
            )
            for r in rows:
                w.writerow(
                    [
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
                )

    def write_html_report(self, rows: list[Prediction], path: Path) -> None:
        """Write a standalone, print-ready HTML batch triage report (printable to PDF)."""
        import html as html_lib

        path.parent.mkdir(parents=True, exist_ok=True)
        n_total = len(rows)
        n_auto = sum(1 for r in rows if r.decision == AUTO)
        n_refer = sum(1 for r in rows if r.decision == REFER)
        n_err = sum(1 for r in rows if r.error)
        pol = self.entry.selective
        thr_str = (
            f"{pol.threshold:.3f} (certified {pol.method.upper()}, "
            f"target >= {100 * pol.target_accuracy:.0f}%, delta={pol.delta})"
            if pol.threshold is not None
            else "None (UNCERTIFIED -- every image referred to expert)"
        )
        esc = html_lib.escape
        tr_lines = []
        for r in rows:
            conf = "-" if r.calibrated_confidence is None else f"{r.calibrated_confidence:.3f}"
            cls = "auto" if r.decision == AUTO else ("refer" if r.decision == REFER else "err")
            probs_s = ", ".join(
                f"{c}: {100 * r.probabilities.get(c, 0.0):.1f}%" for c in self.classes
            )
            tr_lines.append(
                f"<tr><td>{esc(Path(r.source).name)}</td>"
                f"<td class='{cls}'>{esc(r.decision)}</td>"
                f"<td>{esc(r.label or r.error or '-')}</td>"
                f"<td>{conf}</td>"
                f"<td>{esc(', '.join(r.prediction_set) or '-')}</td>"
                f"<td>{esc(probs_s if r.probabilities else '-')}</td>"
                f"<td>{esc(r.error or r.reason)}</td></tr>"
            )
        doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>SpermTriage Batch Report - {esc(self.entry.id)}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;margin:24px;color:#111;max-width:1100px}}
.warn{{background:#fdf0dc;border:1px solid #d9a04b;padding:10px 14px;
       border-radius:6px;color:#5c3300}}
.meta{{margin:14px 0;font-size:14px;line-height:1.5}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin-top:12px}}
th,td{{border:1px solid #d0d7de;padding:6px 8px;text-align:left;vertical-align:top}}
th{{background:#f6f8fa}}
.auto{{color:#0f6b32;font-weight:600;background:#e3f3e8}}
.refer{{color:#8a4b00;font-weight:600;background:#fdf0dc}}
.err{{color:#9b1c1c;font-weight:600;background:#fbe4e4}}
</style></head><body>
<h1>SpermTriage Batch Triage Report</h1>
<div class="warn"><strong>Notice:</strong> {esc(self.entry.intended_use)}</div>
<div class="meta">
  <strong>Model:</strong> {esc(self.entry.id)} v{esc(self.entry.version)}
  ({esc(self.entry.dataset.upper())}, {esc(self.entry.backbone)}, {esc(self.entry.mode)};
  source run: <code>{esc(self.entry.source_run)}</code>)<br>
  <strong>Demo provenance:</strong> CPU-feasible MobileNetV3 fold-0 prototype (not the fused GPU
  system T* reported in Paper D).<br>
  <strong>Referral threshold:</strong> {esc(thr_str)}<br>
  <strong>Conformal set:</strong> {esc(self.entry.conformal.method.upper())}
  (target coverage {100 * (1 - self.entry.conformal.alpha):.0f}%)<br>
  <strong>Summary:</strong> {n_total} images | {n_auto} auto-classified |
  {n_refer} referred to expert | {n_err} errors | SpermTriage v{esc(__version__)}
</div>
<table><thead><tr>
  <th>File</th><th>Decision</th><th>Label</th><th>Confidence</th>
  <th>Plausible classes</th><th>Probabilities</th><th>Reason</th>
</tr></thead><tbody>
{"".join(tr_lines)}
</tbody></table></body></html>
"""
        path.write_text(doc, encoding="utf-8")
