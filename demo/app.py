"""CPU Gradio web demo for SpermTriage.

Reuses ``spermtriage.inference`` directly so preprocessing, calibration, SGR certified
referral, conformal prediction sets, and Grad-CAM match the CLI and desktop app verbatim.
Uploaded images are processed in memory and are never stored on disk.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from spermtriage.data.images import ImageValidationError, square_resize
from spermtriage.explain.gradcam import overlay
from spermtriage.inference.fetch import fetch_model_weights
from spermtriage.inference.model_registry import INTENDED_USE, ModelRegistry, RegisteredModel
from spermtriage.inference.predictor import AUTO, Prediction, Predictor

log = logging.getLogger(__name__)

PRIVACY_NOTICE = (
    "Uploaded images are processed strictly in memory for the current request and are "
    "never stored, logged, or redistributed."
)
DEMO_PROVENANCE_NOTICE = (
    "Demo model: CPU-feasible MobileNetV3-Large (fold 0) from the main reliability study "
    "(models/registry.yaml) — NOT the multi-member GPU ensemble T* evaluated in Paper D."
)


def default_registry_path() -> Path:
    env = os.environ.get("SPERMTRIAGE_REGISTRY")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "models" / "registry.yaml"


@lru_cache(maxsize=4)
def load_predictor(model_id: str, registry_path: str | None = None) -> Predictor:
    reg = ModelRegistry.load(registry_path or default_registry_path())
    entry = reg.get(model_id)
    if not entry.resolved_weights().exists():
        fetch_model_weights(entry)
    return Predictor.from_registry(reg, model_id, pretrained_backbone=False)


def format_decision_markdown(entry: RegisteredModel, pred: Prediction) -> str:
    """Format a structured, reviewer-readable summary of a single prediction."""
    if pred.error:
        return f"### Input Error\n\n`{pred.error}`\n\nNo prediction was produced."

    pol = entry.selective
    target = 100.0 * pol.target_accuracy
    conf_level = 100.0 * (1.0 - pol.delta)
    if pol.threshold is None:
        cert_line = (
            f"**Referral policy:** UNCERTIFIED ({entry.dataset.upper()} calibration size is too "
            f"small to certify >= {target:.0f}% accuracy) — **every image is referred to an "
            "expert** (no silent plug-in fallback)."
        )
    else:
        cert_line = (
            f"**Referral policy:** Certified {pol.method.upper()} threshold "
            f"`>= {pol.threshold:.3f}` (target accepted accuracy >= {target:.0f}% with "
            f"probability >= {conf_level:.0f}%; source `{entry.source_run}`)."
        )

    badge = (
        f"AUTO-CLASSIFIED (`{pred.label}`)"
        if pred.decision == AUTO
        else f"REFER TO EXPERT (top class: `{pred.label}`)"
    )
    conf = "-" if pred.calibrated_confidence is None else f"{pred.calibrated_confidence:.3f}"
    pset = ", ".join(pred.prediction_set) if pred.prediction_set else "(empty)"
    coverage = 100.0 * (1.0 - entry.conformal.alpha)
    return "\n\n".join(
        [
            f"### Decision: {badge}",
            f"- **Calibrated confidence (MSP):** `{conf}` "
            f"(temperature `T = {entry.temperature:.3f}`)",
            f"- **Plausible classes ({entry.conformal.method.upper()}, "
            f"{coverage:.0f}% target):** `{pset}`",
            f"- **Reason:** {pred.reason}",
            cert_line,
            f"*{DEMO_PROVENANCE_NOTICE}*",
        ]
    )


def run_inference(
    image: np.ndarray | None,
    model_id: str,
    show_gradcam: bool = False,
    *,
    predictor: Predictor | None = None,
) -> tuple[str, dict[str, float], np.ndarray | None]:
    """Run shared ``spermtriage.inference`` pipeline on an uploaded numpy image."""
    if image is None:
        return "Upload a single-cell microscopy image to begin.", {}, None
    try:
        pred_obj = predictor or load_predictor(model_id)
    except Exception as exc:
        return (
            f"### Model unavailable\n\n`{exc}`\n\n"
            "Ensure weights are downloaded (`spermtriage fetch-weights`).",
            {},
            None,
        )

    res = pred_obj.predict(image, explain=show_gradcam)
    md = format_decision_markdown(pred_obj.entry, res)
    if res.error:
        return md, {}, None

    vis: np.ndarray | None = None
    try:
        rgb = Predictor._normalize_array(image)
        vis = square_resize(rgb, pred_obj.entry.image_size)
        if show_gradcam and res.explanation is not None:
            vis = overlay(vis, np.asarray(res.explanation))
    except ImageValidationError:
        vis = None
    return md, dict(res.probabilities), vis


def build_demo() -> Any:
    import gradio as gr

    reg = ModelRegistry.load(default_registry_path())
    choices = [(m.display_name, m.id) for m in reg.models]
    default_id = choices[0][1] if choices else ""

    with gr.Blocks(title="SpermTriage — Certified Expert Referral Demo") as demo:
        gr.Markdown(
            f"# SpermTriage: Calibrated & Certified Expert Referral\n\n"
            f"> **Warning:** {INTENDED_USE}\n>\n"
            f"> **Privacy:** {PRIVACY_NOTICE}\n>\n"
            f"> **Model scope:** {DEMO_PROVENANCE_NOTICE}"
        )
        with gr.Row():
            with gr.Column(scale=1):
                model_dd = gr.Dropdown(
                    choices=choices,
                    value=default_id,
                    label="Registered model (CPU MobileNetV3 fold 0)",
                )
                img_in = gr.Image(
                    type="numpy",
                    label="Upload single-cell microscopy image (RGB/grayscale, 16--8192 px)",
                )
                cam_cb = gr.Checkbox(value=False, label="Overlay Grad-CAM saliency map")
                run_btn = gr.Button("Classify & triage", variant="primary")
            with gr.Column(scale=1):
                decision_md = gr.Markdown("Upload an image and click **Classify & triage**.")
                probs_lbl = gr.Label(label="Calibrated class probabilities")
                vis_out = gr.Image(type="numpy", label="Preprocessed input / Grad-CAM overlay")

        with gr.Accordion("How to read these outputs (and honest limitations)", open=False):
            gr.Markdown(
                "- **Calibrated confidence:** temperature-scaled maximum softmax probability "
                "(fitted on a held-out calibration split).\n"
                "- **Certified referral (Auto-classified vs. Refer to expert):** accepts a "
                "prediction only when calibrated confidence clears a finite-sample risk-controlled "
                "threshold (SGR / Learn-then-Test). When a dataset's calibration split is too "
                "small to certify >= 95% accuracy (as on HuSHeM), **every image is referred**.\n"
                "- **Plausible classes (Conformal set):** split-conformal LAC set at 90% marginal "
                "coverage target, shown as decision support alongside the referral decision.\n"
                "- **Limitations:** statistical risk control is not regulatory clearance; public "
                "benchmarks lack patient IDs; per-class accuracy on Abnormal cells can fall below "
                "the overall target; and this demo runs MobileNetV3 rather than Paper D's fused "
                "GPU ensemble `T*`.\n"
                "- **Datasets (CC BY 4.0):** official HuSHeM (`10.17632/tt3yj2pf38.3`) and SMIDS "
                "(`10.17632/6xvdhc9fyb.1`) images are not bundled in the repository."
            )

        run_btn.click(
            fn=run_inference,
            inputs=[img_in, model_dd, cam_cb],
            outputs=[decision_md, probs_lbl, vis_out],
        )
    return demo


if __name__ == "__main__":
    build_demo().launch()
