"""Calibrated class probability bar chart widget with conformal-set indicators."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget


class ProbabilityBarsWidget(QWidget):
    """Displays sorted calibrated probabilities with visual progress bars & LAC set tags."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(6)
        self._placeholder = QLabel("No prediction selected")
        self._placeholder.setStyleSheet("color: #6B7280; font-size: 12px;")
        self._layout.addWidget(self._placeholder)

    def _clear(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def set_probabilities(
        self,
        probabilities: dict[str, float],
        prediction_set: list[str],
        auto_accepted: bool = False,
    ) -> None:
        self._clear()
        if not probabilities:
            lbl = QLabel("—")
            self._layout.addWidget(lbl)
            return

        pset = set(prediction_set)
        ordered = sorted(probabilities.items(), key=lambda kv: -kv[1])
        for idx, (cls, prob) in enumerate(ordered):
            row_w = QWidget()
            row_l = QVBoxLayout(row_w)
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(2)

            top = QHBoxLayout()
            top.setContentsMargins(0, 0, 0, 0)
            name_txt = f"<b>{cls}</b>" if idx == 0 else cls
            if cls in pset:
                name_txt += "  <span style='color:#1E40AF;font-size:10px;'>[In 90% LAC]</span>"
            name_lbl = QLabel(name_txt)
            name_lbl.setTextFormat(Qt.TextFormat.RichText)
            pct_lbl = QLabel(f"{100.0 * prob:.1f}%")
            pct_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            pct_lbl.setStyleSheet("font-family: 'JetBrains Mono', monospace; font-weight: 600;")
            top.addWidget(name_lbl, 1)
            top.addWidget(pct_lbl)
            row_l.addLayout(top)

            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(round(max(0.0, min(1.0, prob)) * 1000))
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            chunk_color = (
                "#15803D"
                if (idx == 0 and auto_accepted)
                else ("#1E40AF" if idx == 0 else "#9CA3AF")
            )
            bar.setStyleSheet(
                f"QProgressBar {{ border: none; border-radius: 3px; background: #E5E9F0; }}"
                f"QProgressBar::chunk {{ background: {chunk_color}; border-radius: 3px; }}"
            )
            row_l.addWidget(bar)
            self._layout.addWidget(row_w)
