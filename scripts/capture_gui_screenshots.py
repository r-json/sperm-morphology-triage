"""Regenerate desktop GUI screenshots headlessly via PySide6 offscreen rendering.

Uses the real registered MobileNetV3 fold-0 models when weights are present (or a synthetic
preview fallback if weights are absent) and a synthetic microscopy-style cell image so no
raw dataset images are redistributed.

Usage:
    QT_QPA_PLATFORM=offscreen python scripts/capture_gui_screenshots.py
"""

from __future__ import annotations

import os
import sys
import tempfile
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


def _synthetic_cell(path: Path, elongated: bool = False) -> Path:
    """Create a synthetic stained sperm-head-like RGB microscopy patch (no dataset pixels)."""
    img = Image.new("RGB", (160, 160), color=(226, 222, 232))
    draw = ImageDraw.Draw(img)
    box = (52, 26, 108, 126) if elongated else (46, 36, 114, 118)
    draw.ellipse(box, fill=(92, 68, 118), outline=(64, 46, 88), width=3)
    draw.ellipse((62, 44, 98, 78), fill=(138, 112, 162))
    img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    rng = np.random.default_rng(42 if not elongated else 99)
    arr = np.clip(
        np.asarray(img, dtype=np.int16) + rng.integers(-6, 7, size=(160, 160, 3)), 0, 255
    ).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return path


def capture_screenshots(out_dir: Path | None = None) -> list[Path]:
    root = project_root()
    target_dir = out_dir or (root / "docs" / "img")
    target_dir.mkdir(parents=True, exist_ok=True)
    registry = ModelRegistry.load(root / "models" / "registry.yaml")
    app = QApplication.instance() or QApplication(sys.argv)

    written: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        samples = [
            _synthetic_cell(tmp_dir / "cell_01_normal_like.png", elongated=False),
            _synthetic_cell(tmp_dir / "cell_02_elongated_like.png", elongated=True),
        ]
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
            presenter.analyse(samples)
            for _ in range(300):
                app.processEvents()
                if len(presenter.results) == len(samples) and window.btn_open.isEnabled():
                    break
                import time

                time.sleep(0.05)
            presenter.wait(5_000)
            app.processEvents()
            presenter.show_row(0)
            app.processEvents()
            window.show()
            app.processEvents()
            out_path = target_dir / filename
            window.grab().save(str(out_path))
            window.close()
            written.append(out_path)
            print(f"wrote {out_path}")
    return written


if __name__ == "__main__":
    capture_screenshots()
