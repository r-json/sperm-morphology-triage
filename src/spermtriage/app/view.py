"""Main window: queues, cell list, cell image with the triage line, and inspector.

The layout is a three-column SwiftUI ``NavigationSplitView`` with an ``.inspector``, like Mail.
The one primary action is marking a referred cell as reviewed. User actions emit signals.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QImageReader,
    QKeySequence,
    QPixmap,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from spermtriage.app.theme import build_stylesheet, load_theme_tokens
from spermtriage.app.widgets.controls import CellListDelegate, PopUpButton, Role, SidebarRow
from spermtriage.app.widgets.icons import icon, icon_pixmap
from spermtriage.app.widgets.prob_bars import ProbabilityBarsWidget
from spermtriage.app.widgets.specimen_inspector import SpecimenInspectorWidget
from spermtriage.app.widgets.triage_line import TriageLineWidget
from spermtriage.data.images import SUPPORTED_SUFFIXES
from spermtriage.inference.model_registry import INTENDED_USE
from spermtriage.inference.predictor import AUTO, REFER, Prediction

ERROR = "Error"
# Status key per decision. The words and an icon always accompany the colour.
STATUS = {AUTO: "auto", REFER: "refer", ERROR: "error"}
QUEUES = [
    ("pending", "clock", "Awaiting review", "refer"),
    ("all", "tray", "All cells", None),
    ("refer", "refer", "Refer to expert", None),
    ("auto", "check", "Auto-classified", None),
    ("error", "error", "Errors", None),
]
THUMB_PX = 2 * CellListDelegate.THUMB
NARROW = 1240  # below this width the sidebar gives its room to the image

__all__ = ["STATUS", "MainWindow"]


def _label(text: str, name: str, *, wrap: bool = False) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName(name)
    lbl.setWordWrap(wrap)
    return lbl


def _rule() -> QFrame:
    line = QFrame()
    line.setObjectName("rule")
    line.setFixedHeight(1)
    return line


def _thumbnail(path: str) -> QPixmap | None:
    """Square crop decoded at reduced size, so long folders stay responsive."""
    reader = QImageReader(path)
    size = reader.size()
    if not size.isValid():
        return None
    side = THUMB_PX
    reader.setScaledSize(size.scaled(side, side, Qt.AspectRatioMode.KeepAspectRatioByExpanding))
    pixmap = QPixmap.fromImage(reader.read())
    if pixmap.isNull():
        return None
    return pixmap.copy((pixmap.width() - side) // 2, (pixmap.height() - side) // 2, side, side)


class MainWindow(QMainWindow):
    model_selected = Signal(str)
    model_card_requested = Signal()
    open_images_requested = Signal(list)
    open_folder_requested = Signal(str)
    export_requested = Signal(str)
    export_report_requested = Signal(str)
    cancel_requested = Signal()
    row_selected = Signal(int)
    gradcam_toggled = Signal(bool)
    reviewer_state_changed = Signal(bool, str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SpermTriage")
        self.resize(1400, 880)
        self.setMinimumSize(1100, 680)
        self.setAcceptDrops(True)
        self.dark_mode = False
        self._filter = "all"
        self._decisions: dict[int, str] = {}
        self._reviewed: set[int] = set()
        self._loading_review = False
        self._narrow: bool | None = None

        self._build_actions()
        root = QVBoxLayout()
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_toolbar())
        # The intended-use notice spans the window and cannot be hidden with a pane.
        self.notice = _label(INTENDED_USE, "notice", wrap=True)
        root.addWidget(self.notice)

        self.sidebar = self._build_sidebar()
        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_empty_state())
        self.pages.addWidget(self._build_workspace())
        body = QSplitter(Qt.Orientation.Horizontal)
        body.setChildrenCollapsible(False)
        body.setHandleWidth(1)
        body.addWidget(self.sidebar)
        body.addWidget(self.pages)
        body.setStretchFactor(1, 1)
        body.setSizes([212, 1188])
        root.addWidget(body, 1)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)
        self.statusBar().setSizeGripEnabled(False)

        self.set_batch_summary(0, 0, 0, 0)
        self.set_queue_filter("all")
        self._apply_theme()
        self.btn_empty_open.setFocus()

    # ------------------------------------------------------------------ construction
    def _action(self, text: str, keys: str, slot: object, *, checkable: bool = False) -> QAction:
        a = QAction(text, self)
        if keys:
            a.setShortcut(QKeySequence(keys))
            native = a.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            a.setToolTip(f"{text.rstrip('…')} ({native})")
        a.setCheckable(checkable)
        a.triggered.connect(slot)
        return a

    def _build_actions(self) -> None:
        self.act_open = self._action("Open Images…", "Ctrl+O", lambda: self._ask_images())
        self.act_folder = self._action("Open Folder…", "Ctrl+Shift+O", lambda: self._ask_folder())
        self.act_csv = self._action("Export Results as CSV…", "Ctrl+E", lambda: self._ask_export())
        self.act_report = self._action(
            "Export Audit Report…", "Ctrl+R", lambda: self._ask_export_report()
        )
        self.act_quit = self._action("Quit", "Ctrl+Q", self.close)
        self.act_sidebar = self._action(
            "Show Sidebar", "Ctrl+Alt+S", lambda on: self.sidebar.setVisible(on), checkable=True
        )
        self.act_inspector = self._action(
            "Show Inspector",
            "Ctrl+Alt+I",
            lambda on: self.inspector_pane.setVisible(on),
            checkable=True,
        )
        self.act_sidebar.setChecked(True)
        self.act_inspector.setChecked(True)
        self.act_gradcam = self._action(
            "Show Grad-CAM Overlay",
            "Ctrl+G",
            lambda on: self.viewer.set_mode("overlay" if on else "original"),
            checkable=True,
        )
        self.act_dark = self._action(
            "Dark Appearance", "Ctrl+D", lambda: self.toggle_theme(), checkable=True
        )
        self.act_find = self._action("Find Cell", "Ctrl+F", lambda: self.search.setFocus())
        self.act_next = self._action(
            "Next Cell Awaiting Review", "Ctrl+J", lambda: self.select_next_pending()
        )
        self.act_reviewed = self._action(
            "Mark as Reviewed", "Ctrl+Return", lambda: self.btn_review.click()
        )
        self.act_card = self._action("Model Card", "Ctrl+I", self.model_card_requested.emit)
        bar = self.menuBar()
        for title, items in (
            (
                "File",
                [
                    self.act_open,
                    self.act_folder,
                    None,
                    self.act_csv,
                    self.act_report,
                    None,
                    self.act_quit,
                ],
            ),
            (
                "View",
                [self.act_sidebar, self.act_inspector, None, self.act_gradcam, self.act_dark],
            ),
            ("Review", [self.act_next, self.act_reviewed, None, self.act_find]),
            ("Model", [self.act_card]),
        ):
            menu = bar.addMenu(title)
            for a in items:
                if a is None:
                    menu.addSeparator()
                else:
                    menu.addAction(a)

    def _tool_button(self, action: QAction, name: str, label: str) -> QPushButton:
        b = QPushButton()
        b.setObjectName("toolBtn")
        b.setAccessibleName(label)
        b.setToolTip(action.toolTip())
        b.setIconSize(QSize(19, 19))
        b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        b.clicked.connect(action.trigger)
        self._tool_icons.append((b, name))
        return b

    def _build_toolbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("toolbar")
        bar.setFixedHeight(50)
        row = QHBoxLayout(bar)
        row.setContentsMargins(10, 0, 12, 0)
        row.setSpacing(6)
        self._tool_icons: list[tuple[QPushButton, str]] = []
        self.title = _label("SpermTriage", "windowTitle")
        self.subtitle = _label("No model loaded", "windowSubtitle")
        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.addStretch(1)
        titles.addWidget(self.title)
        titles.addWidget(self.subtitle)
        titles.addStretch(1)

        self.btn_open = QPushButton("Open Images…")
        self.btn_open.setToolTip(self.act_open.toolTip())
        self.btn_open.clicked.connect(self.act_open.trigger)
        self.btn_export = QPushButton()
        self.btn_export.setObjectName("toolBtn")
        self.btn_export.setAccessibleName("Export")
        self.btn_export.setToolTip("Export results")
        self.btn_export.setIconSize(QSize(19, 19))
        self._tool_icons.append((self.btn_export, "export"))
        menu = QMenu(self)
        menu.addActions([self.act_csv, self.act_report])
        self.btn_export.setMenu(menu)

        row.addWidget(self._tool_button(self.act_sidebar, "sidebar", "Show or hide sidebar"))
        row.addSpacing(6)
        row.addLayout(titles)
        row.addStretch(1)
        row.addWidget(self.btn_open)
        row.addWidget(self.btn_export)
        self.btn_inspector = self._tool_button(
            self.act_inspector, "inspector", "Show or hide inspector"
        )
        row.addWidget(self.btn_inspector)
        return bar

    def _build_sidebar(self) -> QFrame:
        side = QFrame()
        side.setObjectName("sidebar")
        side.setMinimumWidth(200)
        side.setMaximumWidth(280)
        col = QVBoxLayout(side)
        col.setContentsMargins(10, 14, 10, 14)
        col.setSpacing(2)
        col.addWidget(self._section("Queues"))
        self.queue_rows: dict[str, SidebarRow] = {}
        for key, icon_name, title, status in QUEUES:
            r = SidebarRow(icon_name, title, status)
            r.clicked.connect(lambda _c, k=key: self.set_queue_filter(k))
            self.queue_rows[key] = r
            col.addWidget(r)
        col.addSpacing(24)
        col.addWidget(self._section("Model"))
        self.model_combo = PopUpButton()
        self.model_combo.setAccessibleName("Model")
        self.model_combo.setSizeAdjustPolicy(
            PopUpButton.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.model_combo.currentIndexChanged.connect(
            lambda _i: self.model_selected.emit(self.model_combo.currentData() or "")
        )
        self.model_info = _label("No model loaded", "caption", wrap=True)
        self.model_info.setTextFormat(Qt.TextFormat.RichText)
        self.model_info.setContentsMargins(6, 4, 6, 4)
        self.btn_model_card = QPushButton("Model Card…")
        self.btn_model_card.setObjectName("linkBtn")
        self.btn_model_card.clicked.connect(self.act_card.trigger)
        col.addWidget(self.model_combo)
        col.addSpacing(4)
        col.addWidget(self.model_info)
        col.addWidget(self.btn_model_card, 0, Qt.AlignmentFlag.AlignLeft)
        col.addStretch(1)
        return side

    @staticmethod
    def _section(title: str) -> QLabel:
        lbl = _label(title, "sidebarHeader")
        lbl.setContentsMargins(8, 0, 0, 5)
        return lbl

    def _build_workspace(self) -> QSplitter:
        self.alert = _label("", "alert", wrap=True)
        self.alert.setVisible(False)
        self.viewer = SpecimenInspectorWidget()
        self.viewer.mode_changed.connect(self._on_view_mode)
        self.triage_line = TriageLineWidget()
        self.triage_line.picked.connect(self._pick)
        stage = QWidget()
        stage.setMinimumWidth(440)
        col = QVBoxLayout(stage)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(self.alert)
        col.addWidget(self.viewer, 1)
        col.addWidget(_rule())
        col.addWidget(self.triage_line)
        self.inspector_pane = self._build_inspector_pane()
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(1)
        for i, w in enumerate((self._build_cell_list(), stage, self.inspector_pane)):
            split.addWidget(w)
            split.setStretchFactor(i, int(i == 1))
        split.setSizes([296, 584, 308])
        return split

    def _build_empty_state(self) -> QWidget:
        zone = QFrame()
        zone.setObjectName("dropZone")
        zone.setFixedSize(520, 316)
        col = QVBoxLayout(zone)
        col.setContentsMargins(44, 32, 44, 32)
        col.setSpacing(8)
        self._empty_icon = QLabel()
        self._empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title = _label("Drop cell images or a folder", "largeTitle")
        text = _label(
            "Each cell is classified automatically only when its confidence reaches the "
            "certified threshold. Every other cell waits here for an expert.",
            "body",
            wrap=True,
        )
        kinds = _label(
            "One cropped cell per image: "
            + ", ".join(sorted({s.lstrip(".").upper() for s in SUPPORTED_SUFFIXES})),
            "caption",
        )
        text.setMinimumHeight(3 * text.fontMetrics().lineSpacing() + 6)
        for w in (title, text, kinds):
            w.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.btn_empty_open = QPushButton("Open Images…")
        self.btn_empty_open.setObjectName("primaryBtn")
        self.btn_empty_open.clicked.connect(self.act_open.trigger)
        self.btn_empty_folder = QPushButton("Open Folder…")
        self.btn_empty_folder.clicked.connect(self.act_folder.trigger)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.btn_empty_open)
        buttons.addWidget(self.btn_empty_folder)
        buttons.addStretch(1)
        col.addStretch(1)
        col.addWidget(self._empty_icon)
        col.addWidget(title)
        col.addWidget(text)
        col.addSpacing(4)
        col.addLayout(buttons)
        col.addSpacing(8)
        col.addWidget(kinds)
        col.addStretch(1)
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.addWidget(zone, 0, Qt.AlignmentFlag.AlignCenter)
        return page

    def _build_cell_list(self) -> QFrame:
        # The heading is also a menu, so queues stay reachable while the sidebar is hidden.
        self.queue_title = QPushButton("All cells")
        self.queue_title.setObjectName("titleMenu")
        self.queue_title.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self._tool_icons.append((self.queue_title, "chevron"))
        queues = QMenu(self)
        for key, _icon, title, _status in QUEUES:
            queues.addAction(title, lambda k=key: self.set_queue_filter(k))
        self.queue_title.setMenu(queues)
        self.queue_count = _label("", "caption")
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.clicked.connect(self.cancel_requested.emit)
        for w in (self.progress, self.btn_stop):
            w.setVisible(False)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search file names")
        self.search.setAccessibleName("Search file names")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _t: self._refresh_visibility())

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(8)
        head.addWidget(self.queue_title)
        head.addStretch(1)
        head.addWidget(self.queue_count)
        head.addWidget(self.btn_stop)
        top = QVBoxLayout()
        top.setContentsMargins(12, 10, 14, 8)
        top.setSpacing(8)
        top.addLayout(head)
        top.addWidget(self.search)
        top.addWidget(self.progress)

        self.cells = QListWidget()
        self.cells.setAccessibleName("Cells")
        self.cells.setUniformItemSizes(True)
        self.cells.setMouseTracking(True)
        self.cells.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.cells.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self._delegate = CellListDelegate(self.cells, load_theme_tokens())
        self.cells.setItemDelegate(self._delegate)
        self.cells.currentRowChanged.connect(self._on_current_row)
        self.no_rows = _label("", "body", wrap=True)
        self.no_rows.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.no_rows.setContentsMargins(24, 0, 24, 60)
        self.no_rows.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.no_rows.setVisible(False)

        pane = QFrame()
        pane.setObjectName("cellList")
        pane.setMinimumWidth(268)
        pane.setMaximumWidth(420)
        col = QVBoxLayout(pane)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addLayout(top)
        col.addWidget(self.cells, 1)
        col.addWidget(self.no_rows, 1)
        return pane

    def _build_inspector_pane(self) -> QFrame:
        self.file_label = _label("", "caption")
        self.decision_icon = QLabel()
        self.decision = _label("No cell selected", "largeTitle")
        heading = QHBoxLayout()
        heading.setSpacing(8)
        heading.addWidget(self.decision_icon)
        heading.addWidget(self.decision, 1)
        self.reason = _label("", "reason", wrap=True)
        self.reason.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.btn_review = QPushButton("Mark as Reviewed")
        self.btn_review.setObjectName("reviewBtn")
        self.btn_review.setCheckable(True)
        self.btn_review.setToolTip(self.act_reviewed.toolTip())
        self.note_edit = QPlainTextEdit()
        self.note_edit.setAccessibleName("Reviewer note")
        self.note_edit.setPlaceholderText("Add a note. It is saved only in the files you export.")
        self.note_edit.setTabChangesFocus(True)
        self.note_edit.setFixedHeight(64)
        self.btn_review.toggled.connect(self._on_review_toggled)
        self.note_edit.textChanged.connect(self._emit_review_state)
        self.btn_next = QPushButton("Next Awaiting Review")
        self.btn_next.setObjectName("nextBtn")
        self.btn_next.setToolTip(self.act_next.toolTip())
        self.btn_next.clicked.connect(self.act_next.trigger)
        self.review_box = QWidget()
        review = QVBoxLayout(self.review_box)
        review.setContentsMargins(0, 0, 0, 0)
        review.setSpacing(8)
        for w in (self.note_edit, self.btn_review, self.btn_next):
            review.addWidget(w)

        self.prob_bars = ProbabilityBarsWidget()
        self.plausible_note = _label("", "caption", wrap=True)
        details = QGridLayout()
        details.setContentsMargins(0, 0, 0, 0)
        details.setHorizontalSpacing(14)
        details.setVerticalSpacing(6)
        details.setColumnStretch(1, 1)
        self.result_label, self.confidence_label, self.threshold_label = (
            _label("–", "fieldValue", wrap=True) for _ in range(3)
        )
        for i, (name, value) in enumerate(
            (
                ("Suggested class", self.result_label),
                ("Confidence", self.confidence_label),
                ("Policy", self.threshold_label),
            )
        ):
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            details.addWidget(_label(name, "fieldName"), i, 0, Qt.AlignmentFlag.AlignTop)
            details.addWidget(value, i, 1)

        inner = QWidget()
        col = QVBoxLayout(inner)
        col.setContentsMargins(20, 14, 20, 20)
        col.setSpacing(0)
        col.addWidget(self.file_label)
        col.addSpacing(4)
        col.addLayout(heading)
        col.addSpacing(4)
        col.addWidget(self.reason)
        col.addSpacing(16)
        col.addWidget(self.review_box)
        for title, body in (
            ("Class probabilities", self.prob_bars),
            ("Details", details),
        ):
            col.addSpacing(20)
            col.addWidget(_rule())
            col.addSpacing(16)
            col.addWidget(_label(title, "sectionHeader"))
            col.addSpacing(8)
            if isinstance(body, QWidget):
                col.addWidget(body)
                col.addSpacing(4)
                col.addWidget(self.plausible_note)
            else:
                col.addLayout(body)
        col.addStretch(1)
        self.review_box.setEnabled(False)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(inner)
        pane = QFrame()
        pane.setObjectName("inspectorPane")
        pane.setMinimumWidth(288)
        pane.setMaximumWidth(400)
        outer = QVBoxLayout(pane)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        return pane

    # ------------------------------------------------------------------ theme
    def toggle_theme(self) -> None:
        self.dark_mode = not self.dark_mode
        self.act_dark.setChecked(self.dark_mode)
        self._apply_theme()

    def _apply_theme(self) -> None:
        t = load_theme_tokens(self.dark_mode)
        self.setStyleSheet(build_stylesheet(self.dark_mode))
        for b, name in self._tool_icons:
            b.setIcon(icon(name, t["text"]["secondary"], 19 if name != "chevron" else 16))
        for r in self.queue_rows.values():
            r.apply_theme(t)
        self._empty_icon.setPixmap(icon_pixmap("photo", t["text"]["muted"], 44))
        self.model_combo.chevron = QColor(t["text"]["secondary"])
        for w in (self.prob_bars, self.viewer, self.triage_line):
            w.apply_theme(t)
        self._delegate.tokens = t
        self.cells.viewport().update()
        self._style_decision()

    def _style_decision(self) -> None:
        """Icon beside the decision, and which of the two review buttons leads."""
        t = load_theme_tokens(self.dark_mode)
        row = self.cells.currentRow()
        decision = self._decisions.get(row)
        self.decision_icon.setVisible(decision is not None)
        if decision is not None:
            key = STATUS[decision]
            name = "check" if key == "auto" else key
            self.decision_icon.setPixmap(icon_pixmap(name, t["status"][key]["fg"], 22))
        done = self.btn_review.isChecked()
        self.btn_review.setText("✓ Reviewed" if done else "Mark as Reviewed")
        needed = decision == REFER and not done
        self.btn_review.setProperty("needed", "true" if needed else "false")
        self.btn_review.style().unpolish(self.btn_review)
        self.btn_review.style().polish(self.btn_review)

    # ------------------------------------------------------------------ cell list
    def set_queue_filter(self, key: str) -> None:
        self._filter = key
        for k, r in self.queue_rows.items():
            r.setChecked(k == key)
        self.queue_title.setText(self.queue_rows[key].title)
        self._refresh_visibility()

    def _is_visible(self, row: int) -> bool:
        decision = self._decisions.get(row)
        wanted = {"refer": REFER, "pending": REFER, "auto": AUTO, "error": ERROR}.get(self._filter)
        if wanted is not None and decision != wanted:
            return False
        if self._filter == "pending" and row in self._reviewed:
            return False
        needle = self.search.text().strip().lower()
        return not needle or needle in self.cells.item(row).data(Role.NAME).lower()

    def _refresh_visibility(self) -> None:
        for row in range(self.cells.count()):
            self.cells.setRowHidden(row, not self._is_visible(row))
        self._summarise_list()

    def _summarise_list(self) -> None:
        total = self.cells.count()
        shown = sum(1 for r in range(total) if not self.cells.isRowHidden(r))
        self.queue_count.setText(f"{shown} of {total}" if shown != total else f"{total}")
        empty = bool(total) and not shown
        if self.search.text().strip():
            message = "No file name matches your search."
        elif self._filter == "pending":
            message = "Nothing is waiting for an expert."
        else:
            message = "No cells in this queue."
        self.no_rows.setText(message)
        self.cells.setVisible(not empty)
        self.no_rows.setVisible(empty)

    def _pending(self) -> list[int]:
        return [
            r for r, d in sorted(self._decisions.items()) if d == REFER and r not in self._reviewed
        ]

    def select_next_pending(self) -> None:
        """Move to the next referred image without a review, wrapping at the end."""
        pending = self._pending()
        if not pending:
            self.show_status("No cells are awaiting review")
            return
        now = self.cells.currentRow()
        row = next((r for r in pending if r > now), pending[0])
        if self.cells.isRowHidden(row):
            self.search.clear()
            self.set_queue_filter("pending")
        self.select_row(row)

    def select_row(self, row: int) -> None:
        self.cells.setCurrentRow(row)

    def current_row(self) -> int:
        return self.cells.currentRow()

    def _pick(self, row: int) -> None:
        """Select a cell from the triage line, leaving the queue only if it hides the cell."""
        if self.cells.isRowHidden(row):
            self.search.clear()
            self.set_queue_filter("all")
        self.select_row(row)
        self.cells.setFocus()

    def _on_current_row(self, row: int) -> None:
        self.triage_line.set_current(row)
        if row >= 0:
            self.row_selected.emit(row)

    def _on_view_mode(self, mode: str) -> None:
        on = mode != "original"
        if self.act_gradcam.isChecked() != on:
            self.act_gradcam.setChecked(on)
        self.gradcam_toggled.emit(on)

    def _on_review_toggled(self) -> None:
        self._style_decision()
        self._emit_review_state()

    def _emit_review_state(self) -> None:
        if not self._loading_review:
            self.reviewer_state_changed.emit(
                self.btn_review.isChecked(), self.note_edit.toPlainText()
            )

    def set_row_reviewed(self, row: int, reviewed: bool) -> None:
        """Update one row. It stays in view until the queue is opened again."""
        (self._reviewed.add if reviewed else self._reviewed.discard)(row)
        item = self.cells.item(row)
        if item is not None:
            item.setData(Role.REVIEWED, reviewed)
            self._describe_item(item)
        self.triage_line.set_reviewed(row, reviewed)
        self.queue_rows["pending"].set_count(len(self._pending()))

    @staticmethod
    def _describe_item(item: QListWidgetItem) -> None:
        """Plain text of a row for screen readers and type-ahead."""
        _icon, words = CellListDelegate.summary(
            item.data(Role.STATUS), item.data(Role.LABEL) or "", bool(item.data(Role.REVIEWED))
        )
        conf = item.data(Role.CONFIDENCE)
        parts = [item.data(Role.NAME), words]
        if conf is not None:
            parts.append(f"confidence {conf:.3f}")
        item.setText(", ".join(parts))

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        narrow = self.width() < NARROW
        if narrow != self._narrow:  # only on crossing, so a manual choice is kept
            self._narrow = narrow
            self.act_sidebar.setChecked(not narrow)
            self.sidebar.setVisible(not narrow)

    # ------------------------------------------------------------------ dialogs and drops
    def _ask_images(self) -> None:
        patterns = " ".join(f"*{s}" for s in sorted(SUPPORTED_SUFFIXES))
        files, _ = QFileDialog.getOpenFileNames(self, "Open Images", "", f"Images ({patterns})")
        if files:
            self.open_images_requested.emit(files)

    def _ask_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open Folder")
        if folder:
            self.open_folder_requested.emit(folder)

    def _ask_export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Results", "spermtriage_results.csv", "CSV (*.csv)"
        )
        if path:
            self.export_requested.emit(path)

    def _ask_export_report(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Audit Report", "spermtriage_report.html", "HTML report (*.html)"
        )
        if path:
            self.export_report_requested.emit(path)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if self.act_open.isEnabled() and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        self.open_paths([Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()])

    def open_paths(self, paths: list[Path]) -> None:
        """Open dropped items: one folder, or the supported images among the files."""
        files = [str(p) for p in paths if p.suffix.lower() in SUPPORTED_SUFFIXES and p.is_file()]
        if len(paths) == 1 and paths[0].is_dir():
            self.open_folder_requested.emit(str(paths[0]))
        elif files:
            self.open_images_requested.emit(files)
        else:
            self.show_status("Nothing opened: drop image files or one folder")

    # ------------------------------------------------------------------ display
    def set_models(self, items: list[tuple[str, str]]) -> None:
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for model_id, name in items:
            self.model_combo.addItem(name, model_id)
        self.model_combo.blockSignals(False)
        self.set_actions_enabled(bool(items))
        if not items:
            self.model_info.setText(
                "No registered models. Run <code>spermtriage fetch-weights</code>."
            )

    def set_actions_enabled(self, enabled: bool) -> None:
        for a in (self.act_open, self.act_folder, self.act_csv, self.act_report, self.act_card):
            a.setEnabled(enabled)
        for w in (
            self.btn_open,
            self.btn_export,
            self.btn_model_card,
            self.btn_empty_open,
            self.btn_empty_folder,
        ):
            w.setEnabled(enabled)

    def set_model_info(self, html: str, subtitle: str = "No model loaded") -> None:
        self.model_info.setText(html)
        self.model_combo.setToolTip(self.model_combo.currentText())
        self.subtitle.setText(subtitle)

    def set_model_policy(self, threshold: float | None, plausible_note: str = "") -> None:
        self.triage_line.set_threshold(threshold)
        self.plausible_note.setText(plausible_note)

    def set_alert(self, text: str) -> None:
        """A standing warning above the image, or none for an empty text."""
        self.alert.setText(text)
        self.alert.setVisible(bool(text))

    def set_threshold_summary(self, text: str) -> None:
        self.threshold_label.setText(text)

    def clear_results(self, sources: list[str], title: str = "SpermTriage") -> None:
        self._decisions.clear()
        self._reviewed.clear()
        self.title.setText(title)
        self.triage_line.clear()
        self.cells.blockSignals(True)
        self.cells.clear()
        for source in sources:
            item = QListWidgetItem()
            item.setData(Role.NAME, Path(source).name)
            item.setToolTip(source)
            self._describe_item(item)
            self.cells.addItem(item)
        self.cells.blockSignals(False)
        self.search.clear()
        self.pages.setCurrentIndex(1 if sources else 0)
        self.btn_inspector.setVisible(bool(sources))
        (self.cells if sources else self.btn_empty_open).setFocus()
        self.review_box.setEnabled(False)
        self.set_review_fields(False, "")
        self.file_label.setText("")
        self.decision.setText("No cell selected")
        self.reason.setText("")
        self.prob_bars.set_probabilities({}, [])
        self.viewer.set_specimen(None, None, "")
        self.result_label.setText("–")
        self.confidence_label.setText("–")
        self._style_decision()
        self.set_batch_summary(len(sources), 0, 0, 0)
        self.set_queue_filter("all")

    def set_batch_summary(self, total: int, auto: int, refer: int, errors: int) -> None:
        for key, n in (("all", total), ("auto", auto), ("refer", refer), ("error", errors)):
            self.queue_rows[key].set_count(n)
        self.queue_rows["pending"].set_count(len(self._pending()))

    def set_row(self, i: int, p: Prediction) -> None:
        self._decisions[i] = p.decision
        thumb = _thumbnail(p.source)
        item = self.cells.item(i)
        item.setData(Role.STATUS, STATUS[p.decision])
        item.setData(Role.LABEL, p.label or "")
        item.setData(Role.CONFIDENCE, p.calibrated_confidence)
        item.setData(Role.THUMB, thumb)
        item.setToolTip(p.error or p.source)
        self._describe_item(item)
        self.triage_line.set_cell(i, p.calibrated_confidence, item.data(Role.NAME), thumb)
        self.cells.setRowHidden(i, not self._is_visible(i))
        if self._filter != "all" or self.search.text():
            self._summarise_list()

    def set_review_fields(self, reviewed: bool, note: str) -> None:
        self._loading_review = True
        self.btn_review.setChecked(reviewed)
        self.note_edit.setPlainText(note)
        self._loading_review = False
        self._style_decision()

    def show_prediction(
        self, p: Prediction, image: np.ndarray | None, *, cam: np.ndarray | None = None
    ) -> None:
        self.review_box.setEnabled(True)
        name = Path(p.source).name
        self.file_label.setText(name)
        self.decision.setText(p.decision)
        self.reason.setText(p.error or p.reason or "")
        self.prob_bars.set_probabilities(p.probabilities, p.prediction_set)
        self.result_label.setText(p.label or "–")
        conf = p.calibrated_confidence
        self.confidence_label.setText("–" if conf is None else f"{conf:.3f}, calibrated")
        self.viewer.message = "This image cannot be shown"
        self.viewer.set_specimen(image, cam, name)
        self._style_decision()

    def set_busy(self, busy: bool, total: int = 0) -> None:
        self.set_actions_enabled(not busy)
        self.act_card.setEnabled(True)
        self.btn_model_card.setEnabled(True)
        self.model_combo.setEnabled(not busy)
        self.btn_stop.setEnabled(busy)
        for w in (self.progress, self.btn_stop):
            w.setVisible(busy)
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(0)

    def set_progress(self, done: int, total: int) -> None:
        self.progress.setValue(done)
        self.show_status(f"Analysed {done} of {total}")

    def confirm(self, title: str, message: str) -> bool:
        yes = QMessageBox.StandardButton.Discard
        no = QMessageBox.StandardButton.Cancel
        return QMessageBox.warning(self, title, message, yes | no, no) == yes

    def select_model(self, model_id: str) -> None:
        """Show ``model_id`` in the pop-up without announcing a new selection."""
        self.model_combo.blockSignals(True)
        self.model_combo.setCurrentIndex(self.model_combo.findData(model_id))
        self.model_combo.blockSignals(False)

    def show_error(self, title: str, message: str) -> None:
        QMessageBox.critical(self, title, message)

    def show_status(self, message: str) -> None:
        self.statusBar().showMessage(message)
