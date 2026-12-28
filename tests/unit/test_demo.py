"""Unit tests for the Gradio web demo inference wrapper (no Gradio server required)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

from spermtriage.inference.model_registry import (
    ConformalPolicy,
    ModelRegistry,
    RegisteredModel,
    SelectivePolicy,
)
from spermtriage.inference.predictor import Predictor
from spermtriage.models.heads import Classifier
from spermtriage.repro import sha256_file


def _load_demo_module():
    path = Path(__file__).resolve().parents[2] / "demo" / "app.py"
    spec = importlib.util.spec_from_file_location("spermtriage_demo_app", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_predictor(tmp_path: Path, threshold: float | None) -> Predictor:
    net = Classifier.build("tiny_test", 3, 32, dropout=0.0, pretrained=False)
    w = tmp_path / "tiny.pt"
    torch.save(net.state_dict(), w)
    entry = RegisteredModel(
        id="demo-tiny",
        version="1.0.0",
        dataset="hushem" if threshold is None else "smids",
        classes=["Normal", "Abnormal", "Non-sperm"],
        backbone="tiny_test",
        timm_name="test_efficientnet",
        mode="finetune",
        image_size=32,
        preprocessing="RGB",
        temperature=1.0,
        selective=SelectivePolicy("msp", threshold, 0.95, 0.05, "sgr", threshold is not None),
        conformal=ConformalPolicy("lac", 0.1, [0.6]),
        weights_path=str(w),
        weights_sha256=sha256_file(w),
        source_run="results/runs/main/smids/mobilenetv3-ft/fold0",
        source_commit="deadbeef",
    )
    reg = ModelRegistry([entry])
    return Predictor.from_registry(reg, "demo-tiny", pretrained_backbone=False)


def test_demo_run_inference_certified_uncertified_and_invalid(
    tiny_project: Path, tmp_path: Path
) -> None:
    mod = _load_demo_module()

    # Empty upload
    md, probs, vis = mod.run_inference(None, "demo-tiny")
    assert "Upload" in md and probs == {} and vis is None

    # Certified model with valid RGB upload + Grad-CAM
    pred_cert = _make_predictor(tiny_project, threshold=0.0)
    rgb = np.full((40, 40, 3), 128, dtype=np.uint8)
    md, probs, vis = mod.run_inference(rgb, "demo-tiny", show_gradcam=True, predictor=pred_cert)
    assert "AUTO-CLASSIFIED" in md
    assert "NOT the multi-member GPU ensemble" in md
    assert len(probs) == 3
    assert vis is not None and vis.shape == (32, 32, 3)

    # Uncertified model (HuSHeM) explicitly flags UNCERTIFIED and refers
    pred_uncert = _make_predictor(tmp_path, threshold=None)
    md_u, _, _ = mod.run_inference(rgb, "demo-tiny", predictor=pred_uncert)
    assert "REFER TO EXPERT" in md_u and "UNCERTIFIED" in md_u

    # Invalid array size never crashes with traceback
    md_err, probs_err, vis_err = mod.run_inference(
        np.zeros((4, 4, 3), dtype=np.uint8), "demo-tiny", predictor=pred_cert
    )
    assert "Input Error" in md_err and probs_err == {} and vis_err is None
