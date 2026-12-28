"""Custom QPainter confidence-vs-threshold gauge matching the web ConfidenceGauge."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from spermtriage.app.theme import load_theme_tokens


class ConfidenceGaugeWidget(QWidget):
    """Visualizes calibrated MSP confidence relative to the certified SGR threshold."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.confidence: float | None = None
        self.threshold: float | None = None
        self.target_accuracy: float = 0.95
        self.delta: float = 0.05
        self.dataset: str = ""
        self.dark_mode: bool = False
        self.setMinimumHeight(82)
        self.setMaximumHeight(92)

    def set_policy(
        self,
        threshold: float | None,
        target_accuracy: float,
        delta: float,
        dataset: str,
    ) -> None:
        self.threshold = threshold
        self.target_accuracy = target_accuracy
        self.delta = delta
        self.dataset = dataset
        self.update()

    def set_confidence(self, confidence: float | None) -> None:
        self.confidence = confidence
        self.update()

    def set_dark_mode(self, dark: bool) -> None:
        self.dark_mode = dark
        self.update()

    def paintEvent(self, _event: object) -> None:  # noqa: N802
        tokens = load_theme_tokens(self.dark_mode)
        gauge = tokens["gauge"]
        status = tokens["status"]
        text_t = tokens["text"]
        border_t = tokens["border"]
        surf_t = tokens["surface"]

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = float(self.width())
        h = float(self.height())
        # Card background
        p.setPen(QPen(QColor(border_t["hairline"]), 1.0))
        p.setBrush(QBrush(QColor(surf_t["subtle"])))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 6.0, 6.0)

        pad_x = 12.0
        track_w = max(w - 2 * pad_x, 40.0)
        track_y = 32.0
        track_h = 12.0

        certified = self.threshold is not None
        conf = None if self.confidence is None else max(0.0, min(1.0, self.confidence))
        thr = None if self.threshold is None else max(0.0, min(1.0, self.threshold))
        passed = certified and conf is not None and thr is not None and conf >= thr

        # Header row
        header_font = QFont("Inter", 8)
        header_font.setBold(True)
        p.setFont(header_font)
        p.setPen(QColor(text_t["secondary"]))
        p.drawText(
            QRectF(pad_x, 6, track_w * 0.72, 16),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "CONFIDENCE VS. SGR THRESHOLD",
        )

        mono_font = QFont("JetBrains Mono", 9)
        mono_font.setBold(True)
        p.setFont(mono_font)
        p.setPen(QColor(text_t["primary"]))
        val_txt = "—" if conf is None else f"{conf:.3f}"
        p.drawText(
            QRectF(pad_x + track_w * 0.7, 6, track_w * 0.3, 16),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            val_txt,
        )

        # Base track
        track_rect = QRectF(pad_x, track_y, track_w, track_h)
        if certified:
            p.setBrush(QBrush(QColor(gauge["referZone"])))
        else:
            hatch = QBrush(QColor(status["uncertified"]["border"]), Qt.BrushStyle.BDiagPattern)
            p.fillRect(track_rect, QColor(gauge["uncertHatch"]))
            p.setBrush(hatch)
        p.setPen(QPen(QColor(border_t["hairline"]), 1.0))
        p.drawRoundedRect(track_rect, 3.0, 3.0)

        # Certified acceptance region
        if certified and thr is not None:
            thr_x = pad_x + thr * track_w
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(QColor(gauge["acceptZone"])))
            p.drawRoundedRect(
                QRectF(thr_x, track_y + 0.5, max(0.0, pad_x + track_w - thr_x), track_h - 1.0),
                2.0,
                2.0,
            )

        # Confidence bar fill
        if conf is not None:
            fill_color = (
                status["uncertified"]["bar"]
                if not certified
                else (status["auto"]["bar"] if passed else status["refer"]["bar"])
            )
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(QColor(fill_color)))
            p.drawRoundedRect(
                QRectF(pad_x, track_y + 3.0, max(3.0, conf * track_w), track_h - 6.0), 2.0, 2.0
            )

        # Threshold tick line
        if certified and thr is not None:
            thr_x = pad_x + thr * track_w
            pen = QPen(QColor(gauge["thresholdLine"]), 1.6, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(int(thr_x), int(track_y - 5), int(thr_x), int(track_y + track_h + 5))

        # Confidence marker circle
        if conf is not None:
            cx = pad_x + conf * track_w
            ring_color = (
                status["uncertified"]["fg"]
                if not certified
                else (status["auto"]["fg"] if passed else status["refer"]["fg"])
            )
            p.setPen(QPen(QColor(ring_color), 2.2))
            p.setBrush(QBrush(QColor(surf_t["panel"])))
            p.drawEllipse(QRectF(cx - 5.0, track_y + track_h / 2.0 - 5.0, 10.0, 10.0))

        # Footer text
        small_font = QFont("Inter", 8)
        p.setFont(small_font)
        if certified and thr is not None:
            p.setPen(QColor(text_t["secondary"]))
            left_txt = (
                f"τ = {thr:.3f} · target ≥ {100 * self.target_accuracy:.0f}% (δ={self.delta:g})"
            )
            p.drawText(
                QRectF(pad_x, h - 22, track_w * 0.68, 16),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                left_txt,
            )
            if conf is not None:
                diff = conf - thr
                p.setFont(mono_font)
                p.setPen(QColor(status["auto"]["fg"] if passed else status["refer"]["fg"]))
                p.drawText(
                    QRectF(pad_x + track_w * 0.65, h - 22, track_w * 0.35, 16),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    f"{diff:+.3f} vs τ",
                )
        else:
            p.setPen(QColor(status["uncertified"]["fg"]))
            ds_name = self.dataset.upper() or "model"
            p.drawText(
                QRectF(pad_x, h - 22, track_w, 16),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"Uncertified ({ds_name}): no acceptance zone — 100% referred",
            )
        p.end()
