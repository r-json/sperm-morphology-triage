"""Calibrated class probabilities, highest first, with the plausible-class set marked."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from spermtriage.app.theme import load_theme_tokens, sized, tabular

_ROW = 36


class ProbabilityBarsWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._rows: list[tuple[str, float, bool]] = []
        self._tokens: dict[str, Any] = load_theme_tokens()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(_ROW)

    def set_probabilities(self, probabilities: dict[str, float], prediction_set: list[str]) -> None:
        ordered = sorted(probabilities.items(), key=lambda kv: -kv[1])
        self._rows = [(name, p, name in prediction_set) for name, p in ordered]
        self.setFixedHeight(_ROW * max(1, len(self._rows)))
        self.setAccessibleName(
            "Class probabilities: "
            + "; ".join(
                f"{n} {100 * p:.1f}%" + (" (plausible)" if s else "") for n, p, s in self._rows
            )
        )
        self.update()

    def apply_theme(self, tokens: dict[str, Any]) -> None:
        self._tokens = tokens
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = float(self.width())
        base = sized(self.font(), 12)
        left = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        right = int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if not self._rows:
            p.setFont(base)
            p.setPen(QColor(t["text"]["muted"]))
            p.drawText(QRectF(0, 0, w, _ROW), left, "No probabilities for this image")
        for i, (name, prob, plausible) in enumerate(self._rows):
            y = i * _ROW
            font = QFont(base)
            font.setWeight(QFont.Weight.DemiBold if i == 0 else QFont.Weight.Normal)
            p.setFont(font)
            p.setPen(QColor(t["text"]["primary"]))
            p.drawText(QRectF(0, y, w, 22), left, name)
            x = p.fontMetrics().horizontalAdvance(name) + 8
            p.setFont(tabular(base, 12, font.weight()))
            p.drawText(QRectF(0, y, w, 22), right, f"{100 * prob:.1f}%")
            if plausible:
                tag = QFont(base)
                tag.setPixelSize(11)
                p.setFont(tag)
                tw = p.fontMetrics().horizontalAdvance("Plausible") + 12
                box = QRectF(x, y + 3, tw, 16)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(t["surface"]["track"]))
                p.drawRoundedRect(box, 8, 8)
                p.setPen(QColor(t["text"]["secondary"]))
                p.drawText(box, int(Qt.AlignmentFlag.AlignCenter), "Plausible")
            bar = QRectF(0, y + 23, w, 4)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t["surface"]["track"]))
            p.drawRoundedRect(bar, 2, 2)
            bar.setWidth(max(4.0, w * max(0.0, min(1.0, prob))))
            p.setBrush(QColor(t["text"]["primary"] if i == 0 else t["border"]["strong"]))
            p.drawRoundedRect(bar, 2, 2)
        p.end()
