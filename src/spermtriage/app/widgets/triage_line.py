"""The triage line: every analysed cell placed on the confidence axis, cut by the threshold.

Position alone carries the decision. Cells to the right of the certified threshold are
auto-classified and all others are referred. Without a certified threshold there is no line.
Small batches show cell images, larger ones dots, and the largest a histogram.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QHelpEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from spermtriage.app.theme import load_theme_tokens, sized, tabular

SIDE, TOP, BOTTOM = 20, 30, 28  # margins around the marks
# Mark size and the least distance between neighbours: cell images may overlap a little.
THUMBS, DOT = ((28, 19), (20, 13)), (8, 10)
BARS, BAR_WIDTH = 0, 6  # mark size that stands for the histogram, and pixels per bar


class TriageLineWidget(QWidget):
    picked = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self._tokens: dict[str, Any] = load_theme_tokens()
        self._threshold: float | None = None
        self._cells: dict[int, tuple[float, str, QPixmap | None]] = {}
        self._reviewed: set[int] = set()
        self._current = -1
        self._lowest = 0.5  # least confidence or threshold on the axis
        self._auto = 0
        self._layout: tuple[int, dict[int, QPointF], int] | None = None  # width, spots, size
        self._bars: list[tuple[float, float, int]] = []  # left, right, number of cells
        self.setFixedHeight(148)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self._describe()

    # ------------------------------------------------------------------ data
    def set_threshold(self, threshold: float | None) -> None:
        self._threshold = threshold
        self._recount()

    def clear(self) -> None:
        self._cells.clear()
        self._reviewed.clear()
        self._current = -1
        self._recount()

    def set_cell(
        self, row: int, confidence: float | None, name: str, thumb: QPixmap | None
    ) -> None:
        if confidence is None:
            return
        replaced = row in self._cells
        self._cells[row] = (confidence, name, thumb)
        if replaced:
            self._recount()
            return
        self._lowest = min(self._lowest, confidence)
        self._auto += self._threshold is not None and confidence >= self._threshold
        self._describe()

    def set_reviewed(self, row: int, reviewed: bool) -> None:
        (self._reviewed.add if reviewed else self._reviewed.discard)(row)
        self.update()

    def set_current(self, row: int) -> None:
        self._current = row
        self.update()

    def apply_theme(self, tokens: dict[str, Any]) -> None:
        self._tokens = tokens
        self.update()

    def _recount(self) -> None:
        cut = self._threshold
        values = [c for c, _n, _t in self._cells.values()]
        self._auto = 0 if cut is None else sum(c >= cut for c in values)
        self._lowest = min([0.5, *values] if cut is None else [0.5, cut, *values])
        self._describe()

    def _describe(self) -> None:
        self._layout = None
        if self._threshold is None:
            text = f"Triage line: no certified threshold, {len(self._cells)} cells all referred"
        else:
            text = (
                f"Triage line: threshold {self._threshold:.3f}, {self._auto} cells at or above it, "
                f"{len(self._cells) - self._auto} below. "
                "Use the cell list to select with the keyboard."
            )
        self.setAccessibleName(text)
        self.update()

    # ------------------------------------------------------------------ geometry
    def lower_bound(self) -> float:
        """Axis start: 0.5, or the tenth below the least confident cell, so none is cut off."""
        return min(0.5, math.floor(10 * self._lowest) / 10)

    def _x(self, confidence: float) -> float:
        lo = self.lower_bound()
        return SIDE + (self.width() - 2 * SIDE) * (confidence - lo) / (1.0 - lo)

    def _confidence(self, x: float) -> float:
        lo = self.lower_bound()
        return lo + (1.0 - lo) * (x - SIDE) / (self.width() - 2 * SIDE)

    def _pack(self, size: int, apart: int) -> dict[int, QPointF] | None:
        """Stack marks upwards from the axis where they would overlap; None if they do not fit."""
        rows = max(1, int((self.height() - TOP - BOTTOM) // (size + 2)))
        last = [-math.inf] * rows
        spots: dict[int, QPointF] = {}
        for row, (conf, _n, _t) in sorted(self._cells.items(), key=lambda kv: (kv[1][0], kv[0])):
            x = self._x(conf)
            level = next((k for k in range(rows) if x - last[k] >= apart), None)
            if level is None:
                return None
            last[level] = x
            spots[row] = QPointF(x, self.height() - BOTTOM - 3 - size / 2 - level * (size + 2))
        return spots

    def layout_marks(self) -> tuple[dict[int, QPointF], int]:
        """Mark centres and size: cell images while they fit, then dots, then ``BARS``."""
        if self._layout is None or self._layout[0] != self.width():
            self._bars = []
            for size, apart in (*THUMBS, DOT):
                spots = self._pack(size, apart)
                if spots is not None:
                    break
            else:
                size, axis = BARS, self.height() - BOTTOM
                spots = {row: QPointF(self._x(c[0]), axis) for row, c in self._cells.items()}
                self._bars = self._count_bars()
            self._layout = (self.width(), spots, size)
        return self._layout[1], self._layout[2]

    def _count_bars(self) -> list[tuple[float, float, int]]:
        """Histogram whose bars start at the threshold, so that none lies on both sides."""
        anchor = self.lower_bound() if self._threshold is None else self._threshold
        start = self._x(anchor)
        counts = Counter(
            math.floor((self._x(conf) - start) / BAR_WIDTH) for conf, _n, _t in self._cells.values()
        )
        return [
            (start + k * BAR_WIDTH, start + (k + 1) * BAR_WIDTH, n)
            for k, n in sorted(counts.items())
        ]

    def bar_at(self, pos: QPointF) -> tuple[float, float, int] | None:
        self.layout_marks()
        if not TOP <= pos.y() <= self.height() - BOTTOM + 4:
            return None
        return next((b for b in self._bars if b[0] <= pos.x() < b[1]), None)

    def cell_at(self, pos: QPointF) -> int | None:
        spots, size = self.layout_marks()
        if size == BARS:
            if self.bar_at(pos) is None:
                return None
            return min(spots, key=lambda row: abs(spots[row].x() - pos.x()))
        reach = max(12.0, size / 2 + 2)
        best = min(
            spots.items(),
            key=lambda kv: math.hypot(kv[1].x() - pos.x(), kv[1].y() - pos.y()),
            default=None,
        )
        if best is None or math.hypot(best[1].x() - pos.x(), best[1].y() - pos.y()) > reach:
            return None
        return best[0]

    # ------------------------------------------------------------------ events
    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        row = self.cell_at(event.position())
        if row is not None:
            self.picked.emit(row)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        over = self.cell_at(event.position()) is not None
        self.setCursor(Qt.CursorShape.PointingHandCursor if over else Qt.CursorShape.ArrowCursor)

    def event(self, event: QEvent) -> bool:
        if isinstance(event, QHelpEvent) and event.type() == QEvent.Type.ToolTip:
            bar = self.bar_at(QPointF(event.pos()))
            row = self.cell_at(QPointF(event.pos()))
            if bar is not None:
                noun = "cell" if bar[2] == 1 else "cells"
                low, high = (self._confidence(x) for x in bar[:2])
                text = f"{bar[2]} {noun}\nConfidence {low:.3f} to {min(high, 1.0):.3f}"
                QToolTip.showText(event.globalPos(), text, self)
            elif row is None:
                QToolTip.hideText()
            else:
                conf, name, _t = self._cells[row]
                QToolTip.showText(event.globalPos(), f"{name}\nConfidence {conf:.3f}", self)
            return True
        return super().event(event)

    # ------------------------------------------------------------------ paint
    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        t = self._tokens
        ink, quiet = QColor(t["text"]["primary"]), QColor(t["text"]["secondary"])
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(t["surface"]["canvas"]))
        axis = self.height() - BOTTOM
        end = float(self.width() - SIDE)
        small = tabular(self.font(), 11)
        strong = sized(self.font(), 11, QFont.Weight.DemiBold)
        left = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        right = int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        center = int(Qt.AlignmentFlag.AlignCenter)

        cut = None if self._threshold is None else self._x(self._threshold)
        if cut is not None:
            p.fillRect(QRectF(cut, 0, self.width() - cut, axis), QColor(t["status"]["auto"]["bg"]))
        p.setPen(QPen(QColor(t["border"]["strong"]), 1))
        p.drawLine(QPointF(SIDE, axis + 0.5), QPointF(end, axis + 0.5))

        p.setFont(strong)
        p.setPen(QColor(t["status"]["refer"]["fg"]))
        referred = "Refer to expert" if cut is not None else "Refer to expert: every image"
        p.drawText(QRectF(SIDE, 8, 260, 16), left, referred)
        if cut is not None:
            p.setPen(QColor(t["status"]["auto"]["fg"]))
            room = self.width() - cut - 12
            for text in ("Auto-classified", "Auto"):
                if p.fontMetrics().horizontalAdvance(text) <= room:
                    p.drawText(QRectF(cut + 7, 8, room, 16), left, text)
                    break

        # Axis labels, leaving room for the threshold's own label.
        p.setFont(small)
        lo = self.lower_bound()
        cut_label = "" if self._threshold is None else f"Certified threshold {self._threshold:.3f}"
        cut_box = QRectF()
        if cut is not None:
            p.setFont(strong)
            tw = p.fontMetrics().horizontalAdvance(cut_label) + 4
            cut_box = QRectF(min(cut - tw / 2, end - tw), axis + 6, tw, 16)
            p.setPen(ink)
            p.drawText(cut_box, center, cut_label)
            p.setFont(small)
        p.setPen(quiet)
        for k in range(round(10 * lo), 11):
            box = QRectF(self._x(k / 10) - 16, axis + 6, 32, 16)
            if k == 10:
                box.moveRight(end)
            if k == round(10 * lo):
                box.moveLeft(SIDE)
            if cut is None or not box.adjusted(-6, 0, 6, 0).intersects(cut_box):
                align = right if k == 10 else left if k == round(10 * lo) else center
                p.drawText(box, align, f"{k / 10:.1f}")

        spots, size = self.layout_marks()
        if size == BARS:
            self._draw_bars(p, spots.get(self._current), axis)
            spots = {}
        for row, spot in spots.items():
            if row != self._current:
                self._draw_mark(p, row, spot, size)
        if self._current in spots:
            self._draw_mark(p, self._current, spots[self._current], size)
        if cut is not None:
            p.setPen(QPen(ink, 1.5))
            p.drawLine(QPointF(cut, 6), QPointF(cut, axis + 5))
        p.end()

    def _draw_bars(self, p: QPainter, current: QPointF | None, axis: int) -> None:
        t = self._tokens
        tallest = max(n for _a, _b, n in self._bars)
        room = axis - TOP - 2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(t["text"]["secondary"]))
        for x0, x1, n in self._bars:
            height = max(1.0, room * n / tallest)
            p.drawRect(QRectF(x0 + 0.5, axis - height, x1 - x0 - 1, height))
        if current is not None:  # the selected cell, on the axis
            p.setPen(QPen(QColor(t["surface"]["canvas"]), 1.5))
            p.setBrush(QColor(t["accent"]["icon"]))
            p.drawEllipse(current, 5.5, 5.5)
        p.setPen(QColor(t["text"]["secondary"]))
        note = f"Tallest bar: {tallest} cells"
        p.drawText(QRectF(SIDE + 180, 8, 160, 16), int(Qt.AlignmentFlag.AlignVCenter), note)

    def _draw_mark(self, p: QPainter, row: int, spot: QPointF, size: int) -> None:
        t = self._tokens
        current = row == self._current
        _conf, _name, thumb = self._cells[row]
        r = size / 2 + (1 if current and size == DOT[0] else 0)
        disc = QRectF(spot.x() - r, spot.y() - r, 2 * r, 2 * r)
        accent = QColor(t["accent"]["icon"])
        p.save()
        if thumb is not None and size != DOT[0]:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t["surface"]["canvas"]))
            p.drawEllipse(disc.adjusted(-2, -2, 2, 2))  # separates overlapping cells
            clip = QPainterPath()
            clip.addEllipse(disc)
            p.save()
            p.setClipPath(clip)
            p.setOpacity(0.45 if row in self._reviewed and not current else 1.0)
            p.drawPixmap(disc, thumb, QRectF(thumb.rect()))
            p.restore()
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(accent, 2.5) if current else QPen(QColor(t["border"]["strong"]), 1))
        else:
            color = accent if current else QColor(t["text"]["secondary"])
            p.setPen(QPen(color, 1.5))
            hollow = row in self._reviewed and not current
            p.setBrush(QColor(t["surface"]["canvas"]) if hollow else color)
        p.drawEllipse(disc)
        p.restore()
