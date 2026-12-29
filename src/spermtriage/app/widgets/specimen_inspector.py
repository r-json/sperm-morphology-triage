"""Cell image viewer: original, Grad-CAM overlay or side-by-side, with zoom and pan."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

from spermtriage.app.widgets.controls import SegmentedControl


def to_pixmap(rgb: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(rgb.astype(np.uint8))
    h, w, _ = rgb.shape
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())


class ImageCanvas(QWidget):
    """Light-table stage that fits the image to the space; wheel zooms, drag pans."""

    zoom_changed = Signal(str)  # "fit" or a percentage such as "150%"

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("canvas")
        self.setMinimumSize(300, 200)
        self.setMouseTracking(False)
        self.pixmap: QPixmap | None = None
        self.message = ""
        self.scale: float | None = None  # None: fit to the stage
        self._offset = QPointF()
        self._grab: QPointF | None = None
        self._stage, self._text = QColor("#E9E9EF"), QColor("#54545F")

    def set_stage(self, color: str, text: str) -> None:
        self._stage, self._text = QColor(color), QColor(text)
        self.update()

    def stage_rgb(self) -> tuple[int, int, int]:
        return self._stage.red(), self._stage.green(), self._stage.blue()

    def set_pixmap(self, pixmap: QPixmap | None, message: str = "") -> None:
        self.pixmap, self.message = pixmap, message
        self.update()

    def fit_scale(self) -> float:
        if self.pixmap is None:
            return 1.0
        return min(
            (self.width() - 48) / self.pixmap.width(), (self.height() - 40) / self.pixmap.height()
        )

    def set_scale(self, scale: float | None) -> None:
        self.scale = None if scale is None else max(0.25, min(16.0, scale))
        self._offset = QPointF()
        self.zoom_changed.emit("fit" if self.scale is None else f"{100 * self.scale:.0f}%")
        self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self.pixmap is not None and event.angleDelta().y():
            now = self.scale if self.scale is not None else self.fit_scale()
            offset = self._offset
            self.set_scale(now * (1.15 if event.angleDelta().y() > 0 else 1 / 1.15))
            self._offset = offset
            event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self.scale is not None:
            self._grab = event.position() - self._offset
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._grab is not None:
            self._offset = event.position() - self._grab
            self.update()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:  # noqa: N802
        self._grab = None
        self.unsetCursor()

    def mouseDoubleClickEvent(self, _event: QMouseEvent) -> None:  # noqa: N802
        self.set_scale(None)

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), self._stage)
        if self.pixmap is None:
            p.setPen(self._text)
            p.drawText(self.rect(), int(Qt.AlignmentFlag.AlignCenter), self.message)
        else:
            k = self.scale if self.scale is not None else self.fit_scale()
            w, h = self.pixmap.width() * k, self.pixmap.height() * k
            x = (self.width() - w) / 2 + self._offset.x()
            y = (self.height() - h) / 2 + self._offset.y()
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            frame = QRectF(x, y, w, h)
            clip = QPainterPath()
            clip.addRoundedRect(frame, 6, 6)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setClipPath(clip)
            p.drawPixmap(frame, self.pixmap, QRectF(self.pixmap.rect()))
        p.end()


class SpecimenInspectorWidget(QWidget):
    mode_changed = Signal(str)  # "original" | "overlay" | "split"

    def __init__(self) -> None:
        super().__init__()
        self.mode = "original"
        self.opacity = 0.45
        self.message = "Select a cell to see it here"
        self._base: np.ndarray | None = None
        self._cam: np.ndarray | None = None

        self.modes = SegmentedControl(
            [("original", "Original"), ("overlay", "Grad-CAM"), ("split", "Compare")], "View"
        )
        self.modes.set_current("original")
        self.modes.changed.connect(self.set_mode)
        self.opacity_label = QLabel("Strength 45%")
        self.opacity_label.setObjectName("caption")
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setAccessibleName("Grad-CAM overlay strength")
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(45)
        self.opacity_slider.setFixedWidth(90)
        self.opacity_slider.valueChanged.connect(self._on_opacity)
        self.zooms = SegmentedControl([("fit", "Fit"), ("100%", "1×"), ("200%", "2×")], "Zoom")
        self.zooms.set_current("fit")

        self.canvas = ImageCanvas()
        self.zooms.changed.connect(
            lambda key: self.canvas.set_scale({"fit": None, "100%": 1.0, "200%": 2.0}[key])
        )
        self.canvas.zoom_changed.connect(self._on_zoom)
        self.caption = QLabel(
            "Grad-CAM shows the regions that influenced the model. It is a visual aid, "
            "not evidence about the cell."
        )
        self.caption.setObjectName("caption")
        self.caption.setWordWrap(True)
        # The controls sit under the image they act on, not in the window's toolbar.
        self.strength = QWidget()
        cam = QHBoxLayout(self.strength)
        cam.setContentsMargins(0, 0, 0, 0)
        cam.setSpacing(10)
        cam.addWidget(self.caption, 1)
        cam.addWidget(self.opacity_label)
        cam.addWidget(self.opacity_slider)
        controls = QHBoxLayout()
        controls.setSpacing(12)
        controls.addWidget(self.modes)
        controls.addStretch(1)
        controls.addWidget(self.zooms)
        bar = QFrame()
        bar.setObjectName("stageBar")
        col = QVBoxLayout(bar)
        col.setContentsMargins(20, 0, 20, 14)
        col.setSpacing(10)
        col.addWidget(self.strength)
        col.addLayout(controls)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self.canvas, 1)
        root.addWidget(bar)
        self._sync()

    def apply_theme(self, tokens: dict[str, Any]) -> None:
        self.canvas.set_stage(tokens["surface"]["stage"], tokens["text"]["secondary"])
        self._sync()

    def set_mode(self, mode: str, *, emit: bool = True) -> None:
        self.mode = mode
        self.modes.set_current(mode)
        self._sync()
        if emit:
            self.mode_changed.emit(mode)

    def set_specimen(self, rgb: np.ndarray | None, cam: np.ndarray | None, filename: str) -> None:
        self._base, self._cam = rgb, cam
        self.canvas.setAccessibleName(f"Cell image {filename}" if filename else "No cell selected")
        self._sync()

    def _on_opacity(self, value: int) -> None:
        self.opacity = value / 100.0
        self.opacity_label.setText(f"Strength {value}%")
        self._sync()

    def _on_zoom(self, key: str) -> None:
        self.zooms.set_current(key if key in self.zooms.buttons else None)

    def _sync(self) -> None:
        with_cam = self.mode != "original"
        self.strength.setVisible(with_cam)
        if self._base is None:
            self.canvas.set_pixmap(None, self.message)
            return
        if not with_cam or self._cam is None:
            self.canvas.set_pixmap(to_pixmap(self._base))
            return
        from spermtriage.explain.gradcam import overlay

        blended = overlay(self._base, np.asarray(self._cam), strength=self.opacity)
        if self.mode == "split":
            gap = np.empty((self._base.shape[0], 4, 3), dtype=np.uint8)
            gap[:] = self.canvas.stage_rgb()
            blended = np.concatenate([self._base, gap, blended], axis=1)
        self.canvas.set_pixmap(to_pixmap(blended))
