"""Unit tests for the FastAPI enterprise workbench backend (in-memory, offline)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from spermtriage.inference.model_registry import (
    ConformalPolicy,
    ModelRegistry,
    RegisteredModel,
    SelectivePolicy,
)
from spermtriage.inference.predictor import Predictor
from spermtriage.models.heads import Classifier
from spermtriage.repro import sha256_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.api.main import create_app  # noqa: E402


def _make_predictor(tmp_path: Path, model_id: str, threshold: float | None) -> Predictor:
    net = Classifier.build("tiny_test", 3, 32, dropout=0.0, pretrained=False)
    w = tmp_path / f"{model_id}.pt"
    torch.save(net.state_dict(), w)
    entry = RegisteredModel(
        id=model_id,
        version="1.0.0",
        dataset="hushem" if threshold is None else "smids",
        classes=["Normal", "Abnormal", "Non-sperm"],
        backbone="tiny_test",
        timm_name="test_efficientnet",
        mode="finetune",
        image_size=32,
        preprocessing="RGB",
        temperature=1.1,
        selective=SelectivePolicy("msp", threshold, 0.95, 0.05, "sgr", threshold is not None),
        conformal=ConformalPolicy("lac", 0.1, [0.6]),
        weights_path=str(w),
        weights_sha256=sha256_file(w),
        source_run="results/runs/main/smids/mobilenetv3-ft/fold0",
        source_commit="deadbeef1234",
        metrics={"accuracy_mean": 0.878},
    )
    reg = ModelRegistry([entry])
    return Predictor.from_registry(reg, model_id, pretrained_backbone=False)


def _png_bytes(size: tuple[int, int] = (40, 40), color: int = 128) -> bytes:
    arr = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_api_models_predict_batch_gradcam_phantom_and_exports(
    tiny_project: Path, tmp_path: Path
) -> None:
    pred_cert = _make_predictor(tiny_project, "smids-tiny", threshold=0.0)
    pred_uncert = _make_predictor(tmp_path, "hushem-tiny", threshold=None)
    app = create_app(predictor_override={"smids-tiny": pred_cert, "hushem-tiny": pred_uncert})
    client = TestClient(app)

    # Health & models
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.headers["cache-control"].startswith("no-store")
    assert r_health.json()["in_memory_only"] is True

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    body = r_models.json()
    assert len(body["models"]) == 2
    assert "Not a medical device" in body["intended_use"]

    # Single certified prediction with Grad-CAM
    r_single = client.post(
        "/api/predict",
        data={"model_id": "smids-tiny", "include_gradcam": "true"},
        files={"file": ("cell_01.png", _png_bytes(), "image/png")},
    )
    assert r_single.status_code == 200
    item = r_single.json()
    assert item["decision"] == "Auto-classified"
    assert item["preprocessed_png_b64"] is not None
    assert item["gradcam_png_b64"] is not None

    # Uncertified model always refers
    r_uncert = client.post(
        "/api/predict",
        data={"model_id": "hushem-tiny", "include_gradcam": "false"},
        files={"file": ("cell_02.png", _png_bytes(), "image/png")},
    )
    assert r_uncert.status_code == 200
    u_item = r_uncert.json()
    assert u_item["decision"] == "Refer to expert"
    assert "No threshold could certify" in u_item["reason"]

    # Invalid image reports structured error rather than 500
    r_bad = client.post(
        "/api/predict",
        data={"model_id": "smids-tiny", "include_gradcam": "false"},
        files={"file": ("tiny.png", _png_bytes((4, 4)), "image/png")},
    )
    assert r_bad.status_code == 200
    assert r_bad.json()["decision"] == "Error"

    # Streaming batch endpoint
    r_batch = client.post(
        "/api/predict/batch",
        data={"model_id": "smids-tiny", "include_gradcam": "false"},
        files=[
            ("files", ("a.png", _png_bytes(), "image/png")),
            ("files", ("corrupt.png", b"not-a-png", "image/png")),
        ],
    )
    assert r_batch.status_code == 200
    events = [json.loads(line) for line in r_batch.text.strip().splitlines()]
    assert events[0]["type"] == "start" and events[0]["total"] == 2
    assert events[-1]["type"] == "done" and events[-1]["summary"]["errors"] == 1
    assert events[-1]["summary"]["auto"] == 1

    # On-demand Grad-CAM
    r_cam = client.post(
        "/api/gradcam",
        data={"model_id": "smids-tiny"},
        files={"file": ("a.png", _png_bytes(), "image/png")},
    )
    assert r_cam.status_code == 200
    assert r_cam.json()["gradcam_png_b64"]

    # Synthetic phantom pipeline test
    r_ph = client.post(
        "/api/phantom/oval",
        data={"model_id": "smids-tiny", "include_gradcam": "true"},
    )
    assert r_ph.status_code == 200
    assert r_ph.json()["synthetic_phantom"] is True
    assert r_ph.json()["gradcam_png_b64"] is not None

    # CSV and HTML audit report export with session reviewer notes
    export_payload = {
        "model_id": "smids-tiny",
        "rows": [
            {
                "filename": item["filename"],
                "model_id": item["model_id"],
                "model_version": item["model_version"],
                "label": item["label"],
                "probabilities": item["probabilities"],
                "calibrated_confidence": item["calibrated_confidence"],
                "prediction_set": item["prediction_set"],
                "defer": item["defer"],
                "reason": item["reason"],
                "error": item["error"],
            }
        ],
        "reviewer_notes": {item["filename"]: "Checked acrosome outline"},
        "reviewed_flags": {item["filename"]: True},
    }
    r_csv = client.post("/api/export/csv", json=export_payload)
    assert r_csv.status_code == 200
    assert "reviewer_note" in r_csv.text and "Checked acrosome outline" in r_csv.text

    r_html = client.post("/api/export/report", json=export_payload)
    assert r_html.status_code == 200
    assert "SpermTriage Batch Triage Report" in r_html.text
    assert "Checked acrosome outline" in r_html.text
