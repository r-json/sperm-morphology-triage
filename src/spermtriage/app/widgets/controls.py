"""Small reusable controls modelled on SwiftUI's: segmented picker, pop-up, list rows."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QModelIndex, QPersistentModelIndex, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionComboBox,
    QStyleOptionViewItem,
    QStylePainter,
    QWidget,
)

from spermtriage.app.theme import sized, tabular
from spermtriage.app.widgets.icons import icon_pixmap


class SegmentedControl(QFrame):
    """Mutually exclusive choices in one rounded track (SwiftUI ``.pickerStyle(.segmented)``)."""

    changed = Signal(str)

    def __init__(self, segments: list[tuple[str, str]], label: str) -> None:
        super().__init__()
        self.setObjectName("segmented")
        self.setAccessibleName(label)
        row = QHBoxLayout(self)
        row.setContentsMargins(2, 2, 2, 2)
        row.setSpacing(2)
        self._group = QButtonGroup(self)
        self.buttons: dict[str, QPushButton] = {}
        for key, text in segments:
            b = QPushButton(text)
            b.setObjectName("segment")
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # a click selects without a focus ring
            b.setMinimumWidth(b.fontMetrics().horizontalAdvance(text) + 30)
            b.setAccessibleName(f"{label}: {text}")
            b.clicked.connect(lambda _c, k=key: self.changed.emit(k))
            self._group.addButton(b)
            row.addWidget(b)
            self.buttons[key] = b

    def set_current(self, key: str | None) -> None:
        """Select a segment, or none (for example a zoom level between the presets)."""
        if key is not None:
            self.buttons[key].setChecked(True)
            return
        self._group.setExclusive(False)
        for b in self.buttons.values():
            b.setChecked(False)
        self._group.setExclusive(True)


class PopUpButton(QComboBox):
    """Combo box with the up/down chevron of a macOS pop-up button."""

    chevron = QColor("#6E6E73")

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        opt.currentText = self.fontMetrics().elidedText(  # type: ignore[attr-defined]
            self.currentText(), Qt.TextElideMode.ElideRight, self.width() - 62
        )
        p = QStylePainter(self)
        p.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
        p.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, opt)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(self.chevron, 1.6, c=Qt.PenCapStyle.RoundCap))
        x, y = self.width() - 15.0, self.height() / 2.0
        for s in (-1, 1):
            p.drawLine(int(x - 3), int(y + s * 2), int(x), int(y + s * 5))
            p.drawLine(int(x), int(y + s * 5), int(x + 3), int(y + s * 2))
        p.end()


class SidebarRow(QPushButton):
    """Source-list row: icon, title and a live count."""

    def __init__(self, icon_name: str, title: str, status: str | None = None) -> None:
        super().__init__()
        self.icon_name, self.title, self.status = icon_name, title, status
        self.setObjectName("sidebarRow")
        self.setCheckable(True)
        self.setFixedHeight(30)
        row = QHBoxLayout(self)
        row.setContentsMargins(9, 0, 10, 0)
        row.setSpacing(9)
        self._icon = QLabel()
        self._title = QLabel(title)
        self._title.setObjectName("rowTitle")
        self._count = QLabel("0")
        self._count.setObjectName("rowCount")
        for w in (self._icon, self._title, self._count):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        row.addWidget(self._icon)
        row.addWidget(self._title, 1)
        row.addWidget(self._count)
        self.set_count(0)

    def set_count(self, n: int) -> None:
        self.count = n
        self._count.setText(str(n))
        self.setAccessibleName(f"{self.title}, {n} images")

    def apply_theme(self, tokens: dict[str, Any]) -> None:
        # Only the queue that needs a person has a colour of its own.
        color = tokens["status"][self.status]["fg"] if self.status else tokens["text"]["secondary"]
        self._icon.setPixmap(icon_pixmap(self.icon_name, color, 17))


class Role:
    """Item data of the cell list."""

    NAME, STATUS, LABEL, CONFIDENCE, REVIEWED, THUMB = (
        int(Qt.ItemDataRole.UserRole) + i for i in range(6)
    )


class CellListDelegate(QStyledItemDelegate):
    """Two-line row: cell image, file name and confidence, then decision and suggested class.

    An icon and words always carry the decision, never colour alone. The selection is filled
    with the accent while the list has the keyboard focus and grey otherwise, as on macOS.
    """

    HEIGHT, THUMB = 60, 44

    def __init__(self, parent: QWidget, tokens: dict[str, Any]) -> None:
        super().__init__(parent)
        self.tokens = tokens

    def sizeHint(  # noqa: N802
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QSize:
        return QSize(super().sizeHint(option, index).width(), self.HEIGHT)

    @staticmethod
    def summary(status: str | None, label: str, reviewed: bool) -> tuple[str, str]:
        """Icon name and words for the second line."""
        if status is None:
            return "clock", "Waiting"
        if status == "error":
            return "error", "Cannot be analysed"
        if reviewed:
            return "check", f"Reviewed · {label}"
        words = {"refer": "Refer to expert", "auto": "Auto-classified"}[status]
        return {"refer": "refer", "auto": "check"}[status], f"{words} · {label}"

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        t = self.tokens
        state, widget = option.state, option.widget  # type: ignore[attr-defined]
        selected = bool(state & QStyle.StateFlag.State_Selected)
        focused = selected and widget is not None and widget.hasFocus()
        rect = QRectF(option.rect).adjusted(8, 1, -8, -1)  # type: ignore[attr-defined]
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        fill = None
        if selected:
            fill = t["accent"]["primary"] if focused else t["surface"]["selected"]
        elif state & QStyle.StateFlag.State_MouseOver:
            fill = t["surface"]["hover"]
        painter.setPen(Qt.PenStyle.NoPen)
        if fill:
            painter.setBrush(QColor(fill))
            painter.drawRoundedRect(rect, 9, 9)

        status, reviewed = index.data(Role.STATUS), bool(index.data(Role.REVIEWED))
        main = QColor(t["accent"]["onPrimary"] if focused else t["text"]["primary"])
        quiet = QColor(t["accent"]["onPrimary"] if focused else t["text"]["secondary"])
        box = QRectF(rect.left() + 7, rect.center().y() - self.THUMB / 2, self.THUMB, self.THUMB)
        clip = QPainterPath()
        clip.addRoundedRect(box, 5, 5)
        painter.save()
        painter.setClipPath(clip)
        thumb = index.data(Role.THUMB)
        if thumb is not None:
            painter.drawPixmap(box, thumb, QRectF(thumb.rect()))
        else:
            painter.fillRect(box, QColor(t["surface"]["track"]))
        painter.restore()

        x, right_edge = box.right() + 11, rect.right() - 11
        font = tabular(option.font, 13)  # type: ignore[attr-defined]
        conf = index.data(Role.CONFIDENCE)
        number = "" if conf is None else f"{conf:.3f}"
        painter.setFont(font)
        painter.setPen(main)
        top = QRectF(x, rect.top() + 9, right_edge - x, 20)
        painter.drawText(
            top, int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), number
        )
        room = top.width() - painter.fontMetrics().horizontalAdvance(number) - 10
        weight = QFont.Weight.Normal if reviewed else QFont.Weight.DemiBold
        painter.setFont(sized(option.font, 13, weight))  # type: ignore[attr-defined]
        left = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        name = painter.fontMetrics().elidedText(
            index.data(Role.NAME) or "", Qt.TextElideMode.ElideMiddle, int(room)
        )
        painter.drawText(top, left, name)

        icon_name, words = self.summary(status, index.data(Role.LABEL) or "", reviewed)
        needs_person = status in ("refer", "error") and not reviewed
        tint = QColor(t["status"][status]["fg"]) if needs_person and not focused else quiet
        painter.drawPixmap(QPointF(x, rect.top() + 32), icon_pixmap(icon_name, tint.name(), 14))
        painter.setFont(sized(option.font, 12))  # type: ignore[attr-defined]
        painter.setPen(quiet)
        line = QRectF(x + 19, rect.top() + 30, right_edge - x - 19, 18)
        painter.drawText(
            line,
            left,
            painter.fontMetrics().elidedText(words, Qt.TextElideMode.ElideRight, int(line.width())),
        )
        painter.restore()
