"""Main window: Precision Clinical-Editorial layout and display. User actions emit signals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from spermtriage.app.theme import build_stylesheet, load_theme_tokens
from spermtriage.app.widgets.confidence_gauge import ConfidenceGaugeWidget
from spermtriage.app.widgets.prob_bars import ProbabilityBarsWidget
from spermtriage.app.widgets.specimen_inspector import SpecimenInspectorWidget, to_pixmap
from spermtriage.inference.model_registry import INTENDED_USE
from spermtriage.inference.predictor import AUTO, REFER, Prediction

# Status colours carry an icon and a text label, never colour alone.
STATUS = {
    AUTO: ("✔", "#0E6B3C", "#E7F5EE"),
    REFER: ("⚠", "#924D00", "#FEF3E2"),
    "Error": ("✖", "#9B1C1C", "#FDECEC"),
}
TABLE_COLUMNS = ["File", "Decision", "Label", "Confidence", "Plausible classes"]

__all__ = ["STATUS", "TABLE_COLUMNS", "MainWindow", "to_pixmap"]


class MainWindow(QMainWindow):
    model_selected = Signal(str)
    model_card_requested = Signal()
    open_images_requested = Signal(list)
    open_folder_requested = Signal(str)
    export_requested = Signal(str)
    export_report_requested = Signal(str)
    row_selected = Signal(int)
    gradcam_toggled = Signal(bool)
    inspector_mode_changed = Signal(str)
    reviewer_state_changed = Signal(bool, str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SpermTriage — Certified Expert Referral Workbench")
        self.resize(1340, 840)
        self.dark_mode = False
        self._active_filter = "all"
        self._row_decisions: dict[int, str] = {}
        self._suppress_review_emit = False

        # Governance notice banner (objectName="notice" verified by GUI tests)
        notice = QLabel("⚠ " + INTENDED_USE)
        notice.setObjectName("notice")
        notice.setWordWrap(True)
        notice.setStyleSheet(
            "background:#FEF3E2;color:#924D00;padding:7px 12px;"
            "border:1px solid #E8BE7D;border-radius:5px;font-weight:500;font-size:12px;"
        )

        self.cert_banner = QLabel("")
        self.cert_banner.setObjectName("cert_banner")
        self.cert_banner.setWordWrap(True)
        self.cert_banner.setVisible(False)

        # Batch KPI & Queue Filter Bar
        kpi_bar = QFrame()
        kpi_bar.setObjectName("panelCard")
        kpi_layout = QHBoxLayout(kpi_bar)
        kpi_layout.setContentsMargins(10, 6, 10, 6)
        kpi_layout.setSpacing(14)

        self.kpi_total = QLabel("Total: 0")
        self.kpi_auto = QLabel("Auto: 0")
        self.kpi_refer = QLabel("Refer: 0")
        self.kpi_err = QLabel("Errors: 0")
        for lbl, color in (
            (self.kpi_total, "#111827"),
            (self.kpi_auto, "#0E6B3C"),
            (self.kpi_refer, "#924D00"),
            (self.kpi_err, "#9B1C1C"),
        ):
            lbl.setStyleSheet(
                f"font-family:'JetBrains Mono',monospace;"
                f"font-weight:600;font-size:12px;color:{color};"
            )
            kpi_layout.addWidget(lbl)
        kpi_layout.addStretch(1)

        self.filter_btns: dict[str, QPushButton] = {}
        for key, label in (
            ("all", "All"),
            ("refer", "Refer to expert"),
            ("auto", "Auto-classified"),
            ("error", "Errors"),
        ):
            fb = QPushButton(label)
            fb.setCheckable(True)
            fb.clicked.connect(lambda _c, k=key: self.set_queue_filter(k))
            self.filter_btns[key] = fb
            kpi_layout.addWidget(fb)
        self.filter_btns["all"].setChecked(True)

        # Left Rail: Model selector, provenance card, and batch actions
        self.model_combo = QComboBox()
        self.model_combo.setAccessibleName("Registered model selector")
        self.model_combo.currentIndexChanged.connect(
            lambda _i: self.model_selected.emit(self.model_combo.currentData() or "")
        )
        self.model_info = QLabel("No model loaded")
        self.model_info.setWordWrap(True)
        self.model_info.setTextFormat(Qt.TextFormat.RichText)
        self.model_info.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.model_info.setMinimumHeight(130)

        self.btn_model_card = QPushButton("Model Card & Provenance…")
        self.btn_open = QPushButton("Open image(s)… (Ctrl+O)")
        self.btn_open.setObjectName("primaryBtn")
        self.btn_folder = QPushButton("Analyse folder… (Ctrl+Shift+O)")
        self.btn_export = QPushButton("Export CSV… (Ctrl+E)")
        self.btn_report = QPushButton("Export Audit HTML/PDF… (Ctrl+R)")
        self.chk_gradcam = QCheckBox("Overlay Grad-CAM saliency (Ctrl+G)")
        self.btn_theme = QPushButton("Switch to Darkroom mode (Ctrl+D)")

        self.btn_model_card.clicked.connect(self.model_card_requested.emit)
        self.btn_open.clicked.connect(self._ask_images)
        self.btn_folder.clicked.connect(self._ask_folder)
        self.btn_export.clicked.connect(self._ask_export)
        self.btn_report.clicked.connect(self._ask_export_report)
        self.chk_gradcam.toggled.connect(self._on_gradcam_checkbox)
        self.btn_theme.clicked.connect(self.toggle_theme)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(8)

        box = QGroupBox("Registered Model (Demo Fold 0)")
        bl = QVBoxLayout(box)
        bl.setSpacing(8)
        bl.addWidget(self.model_combo)
        bl.addWidget(self.model_info)
        bl.addWidget(self.btn_model_card)
        left.addWidget(box)

        actions_box = QGroupBox("Triage & Export")
        al = QVBoxLayout(actions_box)
        al.setSpacing(6)
        for w in (
            self.btn_open,
            self.btn_folder,
            self.chk_gradcam,
            self.btn_export,
            self.btn_report,
            self.btn_theme,
        ):
            al.addWidget(w)
        left.addWidget(actions_box)
        left.addStretch(1)

        left_w = QWidget()
        left_w.setLayout(left)
        left_w.setMinimumWidth(290)
        left_w.setMaximumWidth(355)

        # Center Stage: Darkroom Optical Specimen & Grad-CAM Inspector
        self.inspector = SpecimenInspectorWidget()
        self.image_label = self.inspector.image_label
        self.inspector.mode_changed.connect(self._on_inspector_mode)

        # Right Rail: Statistical Decision, Confidence Gauge, Probability Bars & Review Notes
        self.decision = QLabel("—")
        self.decision.setObjectName("decision")
        self.decision.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.decision.setStyleSheet(
            "font-size:15px;font-weight:700;padding:10px;border-radius:6px;"
            "border:1px solid #E2E6EC;background:#F1F4F8;"
        )

        self.confidence_gauge = ConfidenceGaugeWidget()
        self.prob_bars = ProbabilityBarsWidget()

        self.result_label = QLabel("-")
        self.result_label.setStyleSheet("font-weight:600;")
        self.confidence = QLabel("-")
        self.confidence.setStyleSheet("font-family:'JetBrains Mono',monospace;")
        self.threshold_label = QLabel("-")
        self.threshold_label.setWordWrap(True)
        self.pset = QLabel("-")
        self.pset.setWordWrap(True)
        self.reason = QLabel("-")
        self.reason.setWordWrap(True)
        self.probs = QLabel("-")
        self.probs.setTextFormat(Qt.TextFormat.RichText)
        self.probs.setVisible(False)

        form = QFormLayout()
        form.setSpacing(6)
        form.addRow("Predicted class:", self.result_label)
        form.addRow("Calibrated MSP:", self.confidence)
        form.addRow("Referral policy:", self.threshold_label)
        form.addRow("Plausible set:", self.pset)
        form.addRow("Rationale:", self.reason)

        details_box = QGroupBox("Statistical Decision")
        dl = QVBoxLayout(details_box)
        dl.setSpacing(8)
        dl.addWidget(self.decision)
        dl.addWidget(self.confidence_gauge)
        dl.addLayout(form)

        probs_box = QGroupBox("Calibrated Class Probabilities")
        pl = QVBoxLayout(probs_box)
        pl.addWidget(self.prob_bars)
        pl.addWidget(self.probs)

        # Session-only human reviewer annotation
        review_box = QGroupBox("Session Review Note (Local Only)")
        rl = QVBoxLayout(review_box)
        rl.setSpacing(6)
        self.chk_reviewed = QCheckBox("Mark cell as reviewed in this session")
        self.note_edit = QPlainTextEdit()
        self.note_edit.setPlaceholderText(
            "Optional reviewer note (included in exported CSV / HTML report)…"
        )
        self.note_edit.setMaximumHeight(64)
        self.chk_reviewed.toggled.connect(self._emit_review_state)
        self.note_edit.textChanged.connect(self._emit_review_state)
        rl.addWidget(self.chk_reviewed)
        rl.addWidget(self.note_edit)

        right_inner = QWidget()
        right_l = QVBoxLayout(right_inner)
        right_l.setContentsMargins(2, 0, 2, 0)
        right_l.setSpacing(8)
        right_l.addWidget(details_box)
        right_l.addWidget(probs_box)
        right_l.addWidget(review_box)
        right_l.addStretch(1)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setWidget(right_inner)
        right_scroll.setMinimumWidth(330)

        top = QSplitter()
        top.addWidget(left_w)
        top.addWidget(self.inspector)
        top.addWidget(right_scroll)
        top.setStretchFactor(0, 0)
        top.setStretchFactor(1, 1)
        top.setStretchFactor(2, 0)

        # Bottom Batch Triage Table
        self.table = QTableWidget(0, len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels(TABLE_COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.currentCellChanged.connect(
            lambda r, *_: self.row_selected.emit(r) if r >= 0 else None
        )

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setFixedWidth(180)
        self.statusBar().addPermanentWidget(self.progress)

        header = QVBoxLayout()
        header.setSpacing(6)
        header.addWidget(notice)
        header.addWidget(self.cert_banner)
        header.addWidget(kpi_bar)

        footer = QHBoxLayout()
        footer_lbl = QLabel(
            "Shortcuts: Ctrl+O open · Ctrl+Shift+O folder · Ctrl+G Grad-CAM · "
            "Ctrl+E CSV · Ctrl+R HTML/PDF report · Ctrl+D theme"
        )
        footer_lbl.setStyleSheet("font-size:11px;color:#6B7280;")
        footer.addWidget(footer_lbl)
        footer.addStretch(1)

        root = QVBoxLayout()
        root.setContentsMargins(10, 8, 10, 6)
        root.setSpacing(8)
        root.addLayout(header)
        root.addWidget(top, 3)
        root.addWidget(self.table, 2)
        root.addLayout(footer)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

        # Apply Precision Clinical-Editorial Light theme on startup
        self.setStyleSheet(build_stylesheet(dark=False))

        # Keyboard shortcuts for accessibility
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self._ask_images)
        QShortcut(QKeySequence("Ctrl+Shift+O"), self, activated=self._ask_folder)
        QShortcut(QKeySequence("Ctrl+E"), self, activated=self._ask_export)
        QShortcut(QKeySequence("Ctrl+R"), self, activated=self._ask_export_report)
        QShortcut(QKeySequence("Ctrl+G"), self, activated=self.chk_gradcam.toggle)
        QShortcut(QKeySequence("Ctrl+D"), self, activated=self.toggle_theme)

    # ------------------------------------------------------------------ internal sync
    def _on_gradcam_checkbox(self, checked: bool) -> None:
        if checked and self.inspector.mode == "original":
            self.inspector.set_mode("overlay", emit=False)
        elif not checked and self.inspector.mode != "original":
            self.inspector.set_mode("original", emit=False)
        self.gradcam_toggled.emit(checked)

    def _on_inspector_mode(self, mode: str) -> None:
        want_cam = mode != "original"
        if self.chk_gradcam.isChecked() != want_cam:
            self.chk_gradcam.blockSignals(True)
            self.chk_gradcam.setChecked(want_cam)
            self.chk_gradcam.blockSignals(False)
            self.gradcam_toggled.emit(want_cam)
        self.inspector_mode_changed.emit(mode)

    def _emit_review_state(self) -> None:
        if not self._suppress_review_emit:
            self.reviewer_state_changed.emit(
                self.chk_reviewed.isChecked(), self.note_edit.toPlainText()
            )

    # ------------------------------------------------------------------ theme
    def toggle_theme(self) -> None:
        self.dark_mode = not self.dark_mode
        self.setStyleSheet(build_stylesheet(dark=self.dark_mode))
        self.confidence_gauge.set_dark_mode(self.dark_mode)
        self.btn_theme.setText(
            "Switch to Precision Light (Ctrl+D)"
            if self.dark_mode
            else "Switch to Darkroom mode (Ctrl+D)"
        )

    # ------------------------------------------------------------------ queue filtering
    def set_queue_filter(self, key: str) -> None:
        self._active_filter = key
        for k, btn in self.filter_btns.items():
            btn.setChecked(k == key)
        for row in range(self.table.rowCount()):
            dec = self._row_decisions.get(row, "")
            hidden = False
            if key == "refer":
                hidden = dec != REFER
            elif key == "auto":
                hidden = dec != AUTO
            elif key == "error":
                hidden = dec != "Error"
            self.table.setRowHidden(row, hidden)

    def set_batch_summary(self, total: int, auto: int, refer: int, errors: int) -> None:
        self.kpi_total.setText(f"Total: {total}")
        self.kpi_auto.setText(f"Auto: {auto}")
        self.kpi_refer.setText(f"Refer: {refer}")
        self.kpi_err.setText(f"Errors: {errors}")

    # ------------------------------------------------------------------ dialogs
    def _ask_images(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Open images", "", "Images (*.bmp *.png *.jpg *.jpeg *.tif *.tiff)"
        )
        if files:
            self.open_images_requested.emit(files)

    def _ask_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Analyse folder")
        if folder:
            self.open_folder_requested.emit(folder)

    def _ask_export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export results CSV", "spermtriage_results.csv", "CSV (*.csv)"
        )
        if path:
            self.export_requested.emit(path)

    def _ask_export_report(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export HTML triage report",
            "spermtriage_report.html",
            "HTML report (*.html)",
        )
        if path:
            self.export_report_requested.emit(path)

    # ------------------------------------------------------------------ display
    def set_models(self, items: list[tuple[str, str]]) -> None:
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for model_id, name in items:
            self.model_combo.addItem(name, model_id)
        self.model_combo.blockSignals(False)
        enabled = bool(items)
        self.set_actions_enabled(enabled)
        if not enabled:
            self.model_info.setText(
                "No registered models. Run `spermtriage fetch-weights` or register a model."
            )

    def set_actions_enabled(self, enabled: bool) -> None:
        for w in (
            self.btn_open,
            self.btn_folder,
            self.btn_export,
            self.btn_report,
            self.btn_model_card,
        ):
            w.setEnabled(enabled)

    def set_model_info(self, html: str) -> None:
        self.model_info.setText(html)

    def set_model_policy(
        self, threshold: float | None, target_accuracy: float, delta: float, dataset: str
    ) -> None:
        self.confidence_gauge.set_policy(threshold, target_accuracy, delta, dataset)

    def set_certification_banner(self, certified: bool, text: str) -> None:
        tokens = load_theme_tokens(self.dark_mode)["status"]
        st = tokens["auto"] if certified else tokens["uncertified"]
        self.cert_banner.setText(text)
        weight = "500" if certified else "600"
        self.cert_banner.setStyleSheet(
            f"background:{st['bg']};color:{st['fg']};padding:6px 10px;"
            f"border:1px solid {st['border']};border-radius:5px;"
            f"font-weight:{weight};font-size:12px;"
        )
        self.cert_banner.setVisible(bool(text))

    def set_threshold_summary(self, text: str) -> None:
        self.threshold_label.setText(text)

    def clear_results(self, n: int) -> None:
        self._row_decisions.clear()
        self.table.setRowCount(0)
        self.table.setRowCount(n)
        self.set_batch_summary(n, 0, 0, 0)
        self.set_queue_filter("all")

    def set_row(self, i: int, p: Prediction) -> None:
        self._row_decisions[i] = p.decision
        conf = "" if p.calibrated_confidence is None else f"{p.calibrated_confidence:.3f}"
        icon, fg, bg = STATUS[p.decision]
        values = [
            Path(p.source).name,
            f"{icon} {p.decision}",
            p.label or p.error or "",
            conf,
            ", ".join(p.prediction_set),
        ]
        for j, v in enumerate(values):
            item = QTableWidgetItem(v)
            if j == 1:
                item.setForeground(QColor(fg))
                item.setBackground(QColor(bg))
            elif j == 3:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(i, j, item)
        # Re-apply active filter cleanly
        self.set_queue_filter(self._active_filter)

    def set_review_fields(self, reviewed: bool, note: str) -> None:
        self._suppress_review_emit = True
        self.chk_reviewed.setChecked(reviewed)
        self.note_edit.setPlainText(note)
        self._suppress_review_emit = False

    def show_prediction(
        self,
        p: Prediction,
        image: np.ndarray | None,
        *,
        cam: np.ndarray | None = None,
    ) -> None:
        icon, fg, bg = STATUS[p.decision]
        self.decision.setText(f"{icon}  {p.decision}")
        self.decision.setStyleSheet(
            f"font-size:15px;font-weight:700;padding:10px;border-radius:6px;"
            f"color:{fg};background:{bg};border:1px solid {fg};"
        )
        self.result_label.setText(p.label or "-")
        self.confidence.setText(
            "-" if p.calibrated_confidence is None else f"{p.calibrated_confidence:.3f}"
        )
        self.confidence_gauge.set_confidence(p.calibrated_confidence)
        self.pset.setText(", ".join(p.prediction_set) or "-")
        self.reason.setText(p.error or p.reason)
        self.probs.setText(
            "<br>".join(
                f"{c}: {100 * v:.1f}%"
                for c, v in sorted(p.probabilities.items(), key=lambda kv: -kv[1])
            )
            or "-"
        )
        self.prob_bars.set_probabilities(
            p.probabilities, p.prediction_set, auto_accepted=(p.decision == AUTO)
        )
        self.inspector.set_specimen(image, cam=cam, filename=Path(p.source).name)

    def set_busy(self, busy: bool, total: int = 0) -> None:
        for w in (
            self.btn_open,
            self.btn_folder,
            self.btn_export,
            self.btn_report,
            self.model_combo,
        ):
            w.setEnabled(not busy)
        self.progress.setVisible(busy)
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(0)

    def set_progress(self, done: int, total: int) -> None:
        self.progress.setValue(done)
        self.statusBar().showMessage(f"Analysed {done} / {total}")

    def show_error(self, title: str, message: str) -> None:
        QMessageBox.critical(self, title, message)

    def show_status(self, message: str) -> None:
        self.statusBar().showMessage(message)
