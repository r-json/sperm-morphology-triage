"""Darkroom optical specimen & Grad-CAM inspector with live opacity & split compare."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


def to_pixmap(rgb: np.ndarray, size: int = 360) -> QPixmap:
    rgb = np.ascontiguousarray(rgb.astype(np.uint8))
    h, w, _ = rgb.shape
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(img).scaled(
        size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
    )


class SpecimenInspectorWidget(QWidget):
    """Darkroom-framed microscopy inspector supporting Original, Overlay, and Split Compare."""

    mode_changed = Signal(str)  # "original" | "overlay" | "split"
    opacity_changed = Signal(float)  # 0.0 .. 1.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = "original"
        self._opacity = 0.45
        self._zoom_px = 360
        self._base_rgb: np.ndarray | None = None
        self._cam: np.ndarray | None = None

        # Top toolbar
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(6)

        self.btn_orig = QPushButton("Original")
        self.btn_overlay = QPushButton("Grad-CAM")
        self.btn_split = QPushButton("Split Compare")
        for btn, key in (
            (self.btn_orig, "original"),
            (self.btn_overlay, "overlay"),
            (self.btn_split, "split"),
        ):
            btn.setCheckable(True)
            btn.clicked.connect(lambda _c, k=key: self.set_mode(k))
            bar.addWidget(btn)
        self.btn_orig.setChecked(True)

        bar.addStretch(1)

        self.opacity_lbl = QLabel("Opacity 45%")
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(45)
        self.opacity_slider.setFixedWidth(100)
        self.opacity_slider.valueChanged.connect(self._on_slider)
        bar.addWidget(self.opacity_lbl)
        bar.addWidget(self.opacity_slider)

        self.zoom_btns: dict[int, QPushButton] = {}
        for label, px in (("Fit", 360), ("1×", 224), ("2×", 448)):
            zb = QPushButton(label)
            zb.setCheckable(True)
            zb.setFixedWidth(38)
            zb.clicked.connect(lambda _c, sz=px: self._set_zoom(sz))
            self.zoom_btns[px] = zb
            bar.addWidget(zb)
        self.zoom_btns[360].setChecked(True)

        # Darkroom matte stage frame
        stage = QFrame()
        stage.setStyleSheet(
            "QFrame { background-color: #111418; border: 1px solid #2A313C; border-radius: 8px; }"
        )
        stage_layout = QVBoxLayout(stage)
        stage_layout.setContentsMargins(14, 10, 14, 12)
        stage_layout.setSpacing(6)

        self.meta_lbl = QLabel("Optical Specimen Stage · 224×224 px")
        self.meta_lbl.setStyleSheet("color: #9CA3AF; font-size: 11px; border: none;")
        stage_layout.addWidget(self.meta_lbl)

        self.image_label = QLabel("Open a microscopy cell image or folder to begin")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(340, 340)
        self.image_label.setStyleSheet("color: #9CA3AF; border: none; background: transparent;")
        stage_layout.addWidget(self.image_label, 1)

        caption = QLabel(
            "Grad-CAM highlights regions influencing model logits; visual aid only, "
            "not embryological proof."
        )
        caption.setWordWrap(True)
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        caption.setStyleSheet("color: #6B7280; font-size: 11px;")

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)
        root.setSpacing(8)
        root.addLayout(bar)
        root.addWidget(stage, 1)
        root.addWidget(caption)

    def set_mode(self, mode: str, *, emit: bool = True) -> None:
        if mode not in ("original", "overlay", "split"):
            return
        self._mode = mode
        self.btn_orig.setChecked(mode == "original")
        self.btn_overlay.setChecked(mode == "overlay")
        self.btn_split.setChecked(mode == "split")
        self._render()
        if emit:
            self.mode_changed.emit(mode)

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def opacity(self) -> float:
        return self._opacity

    def _on_slider(self, val: int) -> None:
        self._opacity = val / 100.0
        self.opacity_lbl.setText(f"Opacity {val}%")
        self._render()
        self.opacity_changed.emit(self._opacity)

    def _set_zoom(self, px: int) -> None:
        self._zoom_px = px
        for sz, btn in self.zoom_btns.items():
            btn.setChecked(sz == px)
        self._render()

    def set_specimen(
        self,
        rgb: np.ndarray | None,
        cam: np.ndarray | None = None,
        filename: str = "",
    ) -> None:
        self._base_rgb = rgb
        self._cam = cam
        self.meta_lbl.setText(
            f"{filename} · 224×224 px" if filename else "Optical Specimen Stage · 224×224 px"
        )
        self._render()

    def _render(self) -> None:
        if self._base_rgb is None:
            self.image_label.setText("Image preview unavailable")
            return

        if self._mode == "original" or self._cam is None:
            self.image_label.setPixmap(to_pixmap(self._base_rgb, self._zoom_px))
            return

        from spermtriage.explain.gradcam import overlay

        blended = overlay(self._base_rgb, np.asarray(self._cam), strength=self._opacity)
        if self._mode == "overlay":
            self.image_label.setPixmap(to_pixmap(blended, self._zoom_px))
            return

        # Side-by-side Split Compare: Original | divider | Grad-CAM Overlay
        h = self._base_rgb.shape[0]
        divider = np.full((h, 3, 3), 235, dtype=np.uint8)
        combined = np.concatenate([self._base_rgb, divider, blended], axis=1)
        rgb = np.ascontiguousarray(combined.astype(np.uint8))
        ch, cw, _ = rgb.shape
        qimg = QImage(rgb.data, cw, ch, 3 * cw, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            min(self._zoom_px * 2, 680),
            self._zoom_px,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setPixmap(pix)
