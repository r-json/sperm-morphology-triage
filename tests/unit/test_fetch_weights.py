"""Unit tests for weight fetching and SHA-256 verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from spermtriage.cli import build_parser
from spermtriage.data.download import IntegrityError
from spermtriage.inference.fetch import (
    DEFAULT_BASE_URL,
    asset_url,
    fetch_model_weights,
    fetch_weights,
    resolve_base_url,
)
from spermtriage.inference.model_registry import (
    ConformalPolicy,
    ModelRegistry,
    RegisteredModel,
    SelectivePolicy,
)


def _entry(weight_bytes: bytes, model_id: str = "demo-fold0") -> RegisteredModel:
    return RegisteredModel(
        id=model_id,
        version="1.0.0",
        dataset="smids",
        classes=["Normal", "Abnormal", "Non-sperm"],
        backbone="mobilenetv3_large",
        timm_name="mobilenetv3_large_100.ra_in1k",
        mode="finetune",
        image_size=224,
        preprocessing="RGB",
        temperature=1.0,
        selective=SelectivePolicy("msp", 0.95, 0.95, 0.05, "sgr", True),
        conformal=ConformalPolicy("lac", 0.1, [0.5]),
        weights_path=f"models/weights/{model_id}-v1.0.0.pt",
        weights_sha256=hashlib.sha256(weight_bytes).hexdigest(),
        source_run="results/runs/main/smids/mobilenetv3-ft/fold0",
        source_commit="deadbeef",
    )


def test_resolve_base_url_and_asset_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPERMTRIAGE_WEIGHTS_URL", raising=False)
    assert resolve_base_url() == DEFAULT_BASE_URL
    monkeypatch.setenv("SPERMTRIAGE_WEIGHTS_URL", "https://example.org/assets/")
    assert resolve_base_url() == "https://example.org/assets"
    assert resolve_base_url("https://override.test/r/") == "https://override.test/r"
    e = _entry(b"abc")
    assert asset_url(e, "https://override.test/r/") == (
        "https://override.test/r/demo-fold0-v1.0.0.pt"
    )


def test_fetch_weights_downloads_verifies_and_skips_cached(tmp_path: Path) -> None:
    payload = b"fake-weights-payload-v1"
    entry = _entry(payload)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "demo-fold0-v1.0.0.pt").write_bytes(payload)

    root = tmp_path / "proj"
    reg = ModelRegistry([entry])
    out = fetch_weights(reg, base_url=mirror.as_uri(), root=root)
    assert out["demo-fold0"].read_bytes() == payload

    # Second call with a broken mirror still succeeds because the local copy is verified.
    cached = fetch_model_weights(entry, base_url=(tmp_path / "missing").as_uri(), root=root)
    assert cached == out["demo-fold0"]


def test_fetch_weights_rejects_corrupt_download_and_redownloads_corrupt_local(
    tmp_path: Path,
) -> None:
    payload = b"good-weights"
    entry = _entry(payload)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "demo-fold0-v1.0.0.pt").write_bytes(b"corrupt")

    root = tmp_path / "proj"
    with pytest.raises(IntegrityError):
        fetch_model_weights(entry, base_url=mirror.as_uri(), root=root)
    assert not entry.resolved_weights(root).exists()

    # Corrupt local copy gets replaced when mirror is fixed.
    dest = entry.resolved_weights(root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"stale-corrupt")
    (mirror / "demo-fold0-v1.0.0.pt").write_bytes(payload)
    repaired = fetch_model_weights(entry, base_url=mirror.as_uri(), root=root)
    assert repaired.read_bytes() == payload


def test_fetch_weights_missing_remote_and_empty_registry(tmp_path: Path) -> None:
    entry = _entry(b"payload")
    with pytest.raises(RuntimeError, match="Could not download weights"):
        fetch_model_weights(entry, base_url=(tmp_path / "nope").as_uri(), root=tmp_path)
    with pytest.raises(ValueError, match="No models found"):
        fetch_weights(ModelRegistry([]), root=tmp_path)


def test_cli_parses_fetch_weights() -> None:
    args = build_parser().parse_args(
        ["fetch-weights", "--model", "smids-mobilenetv3-ft-fold0", "--force"]
    )
    assert args.command == "fetch-weights"
    assert args.model == ["smids-mobilenetv3-ft-fold0"]
    assert args.force is True
