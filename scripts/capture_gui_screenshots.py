"""Regenerate desktop GUI screenshots headlessly via PySide6 offscreen rendering.

Uses the real registered MobileNetV3 fold-0 models when weights are present (or a synthetic
preview fallback if weights are absent) and synthetic microscopy-style cell images so no
raw dataset images are redistributed. The confidences shown are the models' outputs on those
drawings and say nothing about their accuracy.

Usage:
    QT_QPA_PLATFORM=offscreen python scripts/capture_gui_screenshots.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from PySide6.QtWidgets import QApplication

from spermtriage.app.presenter import Presenter
from spermtriage.app.view import MainWindow
from spermtriage.config import project_root
from spermtriage.inference.model_registry import ModelRegistry
from spermtriage.inference.predictor import Predictor


def _synthetic_cell(path: Path, seed: int) -> Path:
    """Draw a sperm-like cell with varied shape, stain, angle and focus (no dataset pixels)."""
    rng = np.random.default_rng(seed)
    side, middle, ground = 160, 80, (226, 222, 232)
    img = Image.new("RGB", (side, side), ground)
    draw = ImageDraw.Draw(img)
    a, b, stain = rng.uniform(16, 30), rng.uniform(26, 42), int(rng.integers(0, 40))
    tail_end = (middle + rng.uniform(-25, 25), side + 5)
    draw.line([(middle, middle + b - 4), tail_end], fill=(140, 120, 165), width=5)
    draw.ellipse(
        (middle - a, middle - b, middle + a, middle + b), fill=(92 + stain, 68 + stain, 118 + stain)
    )
    draw.ellipse(
        (middle - 0.7 * a, middle - 0.85 * b, middle + 0.7 * a, middle - 0.05 * b),
        fill=(150, 125, 175),
    )
    img = img.rotate(
        float(rng.uniform(0, 360)), resample=Image.Resampling.BICUBIC, fillcolor=ground
    ).filter(ImageFilter.GaussianBlur(float(rng.uniform(0.8, 2.2))))
    noise = rng.integers(-6, 7, size=(side, side, 3))
    arr = np.clip(np.asarray(img, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return path


def capture_screenshots(out_dir: Path | None = None) -> list[Path]:
    root = project_root()
    target_dir = out_dir or (root / "docs" / "img")
    target_dir.mkdir(parents=True, exist_ok=True)
    registry = ModelRegistry.load(root / "models" / "registry.yaml")
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")  # type: ignore[attr-defined]

    written: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "Synthetic cells"
        folder.mkdir()
        samples = [_synthetic_cell(folder / f"cell_{i + 1:02d}.png", i) for i in range(12)]
        for model_id, filename in [
            ("smids-mobilenetv3-ft-fold0", "gui_smids.png"),
            ("hushem-mobilenetv3-ft-fold0", "gui_hushem.png"),
        ]:
            if model_id not in registry.ids():
                continue
            window = MainWindow()
            presenter = Presenter(
                window,
                registry,
                lambda mid: Predictor.from_registry(registry, mid, pretrained_backbone=False),
            )
            idx = window.model_combo.findData(model_id)
            if idx >= 0:
                window.model_combo.setCurrentIndex(idx)
            presenter.select_model(model_id)
            if presenter.predictor is None:
                continue
            window.show()  # shown first, so that the list has the focus
            window.activateWindow()
            presenter.analyse_folder(str(folder))
            for _ in range(1200):
                app.processEvents()
                if len(presenter.results) == len(samples) and window.btn_open.isEnabled():
                    break
                time.sleep(0.05)
            presenter.wait(5_000)
            app.processEvents()
            window.select_row(0)
            app.processEvents()
            out_path = target_dir / filename
            window.grab().save(str(out_path))
            window.close()
            written.append(out_path)
            print(f"wrote {out_path}")
    return written


if __name__ == "__main__":
    capture_screenshots()
