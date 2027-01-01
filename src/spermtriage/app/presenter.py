"""Presenter: application logic between the view and the Predictor."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QThread

from spermtriage.app.view import MainWindow
from spermtriage.app.widgets.model_card_dialog import ModelCardDialog
from spermtriage.app.worker import PredictorLike, PredictWorker
from spermtriage.data.images import SUPPORTED_SUFFIXES, ImageValidationError, load_square
from spermtriage.inference.model_registry import ModelRegistry
from spermtriage.inference.predictor import AUTO, REFER, Prediction

log = logging.getLogger(__name__)


class Presenter(QObject):
    def __init__(
        self,
        view: MainWindow,
        registry: ModelRegistry,
        predictor_factory: Callable[[str], PredictorLike],
        writer: Callable[[list[Prediction], Path], None] | None = None,
        report_writer: Callable[[list[Prediction], Path], None] | None = None,
    ) -> None:
        super().__init__()
        self.view = view
        self.registry = registry
        self.factory = predictor_factory
        self.writer = writer
        self.report_writer = report_writer
        self.predictor: PredictorLike | None = None
        self.model_id = ""
        self.paths: list[Path] = []
        self.results: dict[int, Prediction] = {}
        self.reviewed_flags: dict[str, bool] = {}
        self.reviewer_notes: dict[str, str] = {}
        self.current_row: int = -1
        self.show_cam = False
        self._thread: QThread | None = None
        self._worker: PredictWorker | None = None

        view.model_selected.connect(self.select_model)
        view.model_card_requested.connect(self.open_model_card)
        view.open_images_requested.connect(lambda files: self.analyse([Path(f) for f in files]))
        view.open_folder_requested.connect(self.analyse_folder)
        view.export_requested.connect(lambda p: self.export(Path(p)))
        view.export_report_requested.connect(lambda p: self.export_report(Path(p)))
        view.cancel_requested.connect(self.cancel)
        view.row_selected.connect(self.show_row)
        view.gradcam_toggled.connect(self.toggle_cam)
        view.reviewer_state_changed.connect(self.update_review_state)

        view.set_models([(m.id, m.display_name) for m in registry.models])
        if registry.models:
            self.select_model(registry.models[0].id)

    # ------------------------------------------------------------------ model
    def select_model(self, model_id: str) -> None:
        if not model_id or model_id == self.model_id:
            return
        if not self._may_discard():
            self.view.select_model(self.model_id)
            return
        # Results belong to the model that made them: never show them against another threshold.
        self._reset([])
        try:
            self.predictor = self.factory(model_id)
            self.model_id = model_id
        except Exception as exc:
            log.exception("model load failed")
            self.predictor = None
            self.model_id = ""
            self.view.set_actions_enabled(False)
            self.view.set_model_info(
                "<b>Model weights unavailable.</b><br>"
                "Run <code>spermtriage fetch-weights</code> to download verified weights."
            )
            self.view.set_alert("Weights missing or invalid. Analysis is off until this is fixed.")
            self.view.show_error("Cannot load model", str(exc))
            return

        self.view.set_actions_enabled(True)
        m = self.registry.get(model_id)
        thr = m.selective.threshold
        target = 100 * m.selective.target_accuracy
        confidence_level = 100 * (1 - m.selective.delta)
        coverage = 100 * (1 - m.conformal.alpha)
        self.view.set_model_policy(
            thr,
            f"Plausible classes form a {m.conformal.method.upper()} set with {coverage:.0f}% "
            "target coverage.",
        )
        if thr is not None:
            rule = (
                f"Auto-classifies at confidence ≥ {thr:.3f}, certified for ≥ {target:.0f}% "
                f"selective accuracy with probability ≥ {confidence_level:.0f}% "
                f"({m.selective.method.upper()})."
            )
            self.view.set_threshold_summary(
                f"≥ {thr:.3f} ({m.selective.method.upper()}, {m.dataset.upper()}, {m.source_run})"
            )
            self.view.set_alert("")
        else:
            rule = (
                "No certified threshold for this model: every image is referred to an expert "
                "(no silent plug-in fallback)."
            )
            self.view.set_threshold_summary(
                f"UNCERTIFIED ({m.dataset.upper()}, {m.source_run}) — refer all images"
            )
            self.view.set_alert(
                f"UNCERTIFIED DATASET ({m.dataset.upper()}): calibration size is too small to "
                f"certify ≥ {target:.0f}% accuracy. Every image is referred to an expert."
            )
        self.view.set_model_info(
            f"Demo model (fold 0; not paper T*).<br><br>{rule}",
            f"{m.dataset.upper()} · {m.backbone}",
        )
        self.view.show_status(f"Loaded {model_id}")
        log.info("selected model %s", model_id)

    def open_model_card(self) -> None:
        if not self.model_id:
            return
        dlg = ModelCardDialog(
            self.registry.get(self.model_id), dark=self.view.dark_mode, parent=self.view
        )
        dlg.exec()

    # ------------------------------------------------------------------ analysis
    def analyse_folder(self, folder: str) -> None:
        folder_path = Path(folder)
        if not folder_path.is_dir():
            self.view.show_error("Invalid folder", f"Folder not found: {folder}")
            return
        paths = sorted(p for p in folder_path.iterdir() if p.suffix.lower() in SUPPORTED_SUFFIXES)
        if not paths:
            self.view.show_error("No images", f"No supported images found in {folder}")
            return
        self.analyse(paths, title=folder_path.name)

    def _may_discard(self) -> bool:
        """Ask before dropping review marks or notes, which exist only in this session."""
        if not (self.reviewed_flags or self.reviewer_notes):
            return True
        return self.view.confirm(
            "Discard reviews?",
            "Your review marks and notes for the current images will be lost. "
            "Export them first if you want to keep them.",
        )

    def _reset(self, paths: list[Path], title: str = "SpermTriage") -> None:
        self.paths, self.results = list(paths), {}
        self.reviewed_flags.clear()
        self.reviewer_notes.clear()
        self.current_row = -1
        self.view.clear_results([str(p) for p in paths], title)

    def analyse(self, paths: list[Path], title: str | None = None) -> None:
        if self.predictor is None:
            self.view.show_error("No model", "Select a model with verified weights first.")
            return
        if not self._may_discard():
            return
        n = len(paths)
        self._reset(paths, title or (paths[0].name if n == 1 else f"{n} images"))
        self.view.set_busy(True, len(paths))
        self._thread = QThread()
        self._worker = PredictWorker(
            self.predictor, self.paths, explain=self.show_cam and len(paths) == 1
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.result.connect(self._on_result)
        self._worker.progress.connect(self.view.set_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.finished.connect(self._thread.quit)
        self._thread.start()
        log.info("analysing %d images with %s", len(paths), self.model_id)

    def _update_kpis(self) -> None:
        vals = list(self.results.values())
        n_auto = sum(1 for p in vals if p.decision == AUTO)
        n_refer = sum(1 for p in vals if p.decision == REFER)
        n_err = sum(1 for p in vals if p.error)
        self.view.set_batch_summary(len(self.paths), n_auto, n_refer, n_err)

    def _on_result(self, i: int, pred: Prediction) -> None:
        self.results[i] = pred
        self.view.set_row(i, pred)
        self._update_kpis()
        if self.view.current_row() < 0:
            self.view.select_row(i)
        elif i == self.view.current_row():  # selected while it was still waiting
            self.show_row(i)

    def cancel(self) -> None:
        """Stop after the image in progress; results so far are kept and can be exported."""
        if self._worker is not None:
            self._worker.cancel()

    def _on_finished(self) -> None:
        self.view.set_busy(False)
        self._update_kpis()
        referred = sum(1 for p in self.results.values() if p.defer and not p.error)
        errors = sum(1 for p in self.results.values() if p.error)
        stopped = len(self.results) < len(self.paths)
        state = f"Stopped after {len(self.results)} of" if stopped else "Done:"
        self.view.show_status(
            f"{state} {len(self.paths)} images, {referred} referred to expert, "
            f"{errors} {'error' if errors == 1 else 'errors'}"
        )

    def wait(self, ms: int = 30000) -> None:
        """Block until the current batch is done (used by tests and the CLI)."""
        if self._thread is not None:
            self._thread.wait(ms)

    # ------------------------------------------------------------------ display
    def show_row(self, i: int) -> None:
        pred = self.results.get(i)
        if pred is None:
            return
        self.current_row = i
        image = None
        try:
            size = self.registry.get(self.model_id).image_size if self.model_id else 224
            image = load_square(self.paths[i], size)
        except (ImageValidationError, IndexError, KeyError, OSError):
            pass
        if (
            self.show_cam
            and image is not None
            and pred.explanation is None
            and self.predictor
            and not pred.error
        ):
            try:
                pred.explanation = self.predictor.predict(self.paths[i], explain=True).explanation
            except Exception:
                log.exception("Grad-CAM computation failed for %s", self.paths[i])

        cam_arr = np.asarray(pred.explanation) if pred.explanation is not None else None
        self.view.show_prediction(pred, image, cam=cam_arr)
        self.view.set_review_fields(
            self.reviewed_flags.get(pred.source, False),
            self.reviewer_notes.get(pred.source, ""),
        )

    def update_review_state(self, reviewed: bool, note: str) -> None:
        pred = self.results.get(self.current_row)
        if pred is None:
            return
        if reviewed:
            self.reviewed_flags[pred.source] = True
        else:
            self.reviewed_flags.pop(pred.source, None)
        cleaned = note.strip()
        if cleaned:
            self.reviewer_notes[pred.source] = cleaned
        else:
            self.reviewer_notes.pop(pred.source, None)
        self.view.set_row_reviewed(self.current_row, reviewed)

    def toggle_cam(self, on: bool) -> None:
        self.show_cam = on
        current = self.view.current_row()
        self.show_row(current if current >= 0 else 0)

    def _call_exporter(
        self,
        writer: Callable[..., None],
        rows: list[Prediction],
        path: Path,
    ) -> None:
        sig = inspect.signature(writer)
        if "reviewer_notes" in sig.parameters:
            writer(
                rows,
                path,
                reviewer_notes=self.reviewer_notes or None,
                reviewed_flags=self.reviewed_flags or None,
            )
        else:
            writer(rows, path)

    def export(self, path: Path) -> None:
        if not self.results:
            self.view.show_error("Nothing to export", "Analyse at least one image first.")
            return
        rows = [self.results[i] for i in sorted(self.results)]
        writer = self.writer or getattr(self.predictor, "write_csv", None)
        if writer is None:
            self.view.show_error("Export failed", "The current predictor cannot write CSV.")
            return
        try:
            self._call_exporter(writer, rows, path)
        except OSError as exc:
            self.view.show_error("Export failed", str(exc))
            return
        self.view.show_status(f"Exported {len(rows)} rows to {path}")
        log.info("exported %d rows to %s", len(rows), path)

    def export_report(self, path: Path) -> None:
        if not self.results:
            self.view.show_error("Nothing to export", "Analyse at least one image first.")
            return
        rows = [self.results[i] for i in sorted(self.results)]
        writer = self.report_writer or getattr(self.predictor, "write_html_report", None)
        if writer is None:
            self.view.show_error(
                "Export failed", "The current predictor cannot write HTML reports."
            )
            return
        try:
            self._call_exporter(writer, rows, path)
        except OSError as exc:
            self.view.show_error("Export failed", str(exc))
            return
        self.view.show_status(f"Exported HTML report ({len(rows)} rows) to {path}")
        log.info("exported HTML report (%d rows) to %s", len(rows), path)
