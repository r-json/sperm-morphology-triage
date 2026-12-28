"""GUI smoke test (pytest-qt, offscreen). The Predictor is faked: the GUI is tested as a view
of whatever the Predictor returns, which is tested separately."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from spermtriage.inference.model_registry import (
    ConformalPolicy,
    ModelRegistry,
    RegisteredModel,
    SelectivePolicy,
)
from spermtriage.inference.predictor import Prediction

pytestmark = pytest.mark.gui


class FakePredictor:
    def __init__(self):
        self.calls = 0
        self.written = None

    def predict(self, image, explain=False):
        self.calls += 1
        name = str(image)
        if name.endswith("bad.bmp"):
            return Prediction(
                name, "fake", "1", error="Cannot decode bad.bmp", reason="Invalid input"
            )
        defer = "refer" in name
        return Prediction(
            name,
            "fake",
            "1",
            label="Normal",
            probabilities={"Normal": 0.9, "Abnormal": 0.1},
            calibrated_confidence=0.9,
            prediction_set=["Normal"],
            defer=defer,
            reason="fake reason",
        )

    def write_csv(self, rows, path):
        self.written = (rows, path)

    def write_html_report(self, rows, path):
        path.write_text("<html>report</html>", encoding="utf-8")


def _registry(threshold=0.8, dataset="smids"):
    m = RegisteredModel(
        id="fake",
        version="1",
        dataset=dataset,
        classes=["Normal", "Abnormal"],
        backbone="mobilenetv3_large",
        timm_name="x",
        mode="finetune",
        image_size=32,
        preprocessing="x",
        temperature=1.0,
        selective=SelectivePolicy("msp", threshold, 0.95, 0.05, "sgr", threshold is not None),
        conformal=ConformalPolicy("lac", 0.1, [0.5]),
        weights_path="x",
        weights_sha256="x",
        source_run="results/runs/main/smids/mobilenetv3-ft/fold0",
        source_commit="x",
    )
    return ModelRegistry([m])


def test_main_window_shows_triage_decisions(qtbot, tmp_path):
    from spermtriage.app.presenter import Presenter
    from spermtriage.app.view import MainWindow

    for name in ("auto.bmp", "refer.bmp", "bad.bmp"):
        (tmp_path / name).write_bytes(b"x")
    fake = FakePredictor()
    window = MainWindow()
    qtbot.addWidget(window)
    presenter = Presenter(window, _registry(), lambda _id: fake)
    assert (
        "research decision support"
        in window.findChild(type(window.decision), "notice").text().lower()
    )
    assert window.model_combo.count() == 1
    assert "certified" in window.model_info.text()
    assert not window.cert_banner.isHidden()
    assert "fold 0" in window.model_info.text().lower()

    presenter.analyse_folder(str(tmp_path))
    qtbot.waitUntil(
        lambda: len(presenter.results) == 3 and window.btn_open.isEnabled(), timeout=10000
    )
    decisions = sorted(window.table.item(r, 1).text() for r in range(3))
    assert any("Auto-classified" in d for d in decisions)
    assert any("Refer to expert" in d for d in decisions)
    assert any("Error" in d for d in decisions)

    presenter.show_row(1)
    assert window.result_label.text() in ("Normal", "-")
    presenter.export(tmp_path / "out.csv")
    assert fake.written is not None and len(fake.written[0]) == 3

    report_path = tmp_path / "report.html"
    presenter.export_report(report_path)
    assert report_path.exists() and "report" in report_path.read_text(encoding="utf-8")

    # Dark theme toggle works cleanly without error
    assert window.dark_mode is False
    window.toggle_theme()
    assert window.dark_mode is True
    window.toggle_theme()
    assert window.dark_mode is False


def test_uncertified_dataset_banner_and_missing_weights_recovery(qtbot, monkeypatch):
    from spermtriage.app.presenter import Presenter
    from spermtriage.app.view import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    fake = FakePredictor()
    Presenter(window, _registry(threshold=None, dataset="hushem"), lambda _id: fake)
    assert "UNCERTIFIED" in window.cert_banner.text()
    assert "no silent plug-in" in window.model_info.text().lower()
    assert "UNCERTIFIED" in window.threshold_label.text()

    # Missing weights disables actions cleanly instead of crashing.
    errors: list[tuple[str, str]] = []
    window2 = MainWindow()
    qtbot.addWidget(window2)
    monkeypatch.setattr(window2, "show_error", lambda t, m: errors.append((t, m)))

    def broken(_id: str):
        raise FileNotFoundError("weights missing")

    Presenter(window2, _registry(), broken)
    assert errors and "Cannot load model" in errors[0][0]
    assert not window2.btn_open.isEnabled()
    assert "fetch-weights" in window2.model_info.text()


def test_enterprise_queue_filtering_inspector_and_review_notes(qtbot, tmp_path):
    from spermtriage.app.presenter import Presenter
    from spermtriage.app.view import MainWindow

    for name in ("auto.bmp", "refer.bmp", "bad.bmp"):
        (tmp_path / name).write_bytes(b"x")
    fake = FakePredictor()
    window = MainWindow()
    qtbot.addWidget(window)
    presenter = Presenter(window, _registry(), lambda _id: fake)

    presenter.analyse_folder(str(tmp_path))
    qtbot.waitUntil(
        lambda: len(presenter.results) == 3 and window.btn_open.isEnabled(), timeout=10000
    )

    assert "Total: 3" in window.kpi_total.text()
    assert "Auto: 1" in window.kpi_auto.text()
    assert "Refer: 1" in window.kpi_refer.text()
    assert "Errors: 1" in window.kpi_err.text()

    # Queue filter hides non-matching rows without mutating row indices
    window.set_queue_filter("refer")
    visible_rows = [r for r in range(3) if not window.table.isRowHidden(r)]
    assert len(visible_rows) == 1
    assert "Refer to expert" in window.table.item(visible_rows[0], 1).text()
    window.set_queue_filter("all")

    # Inspector split-compare mode syncs with Grad-CAM checkbox
    window.inspector.set_mode("split")
    assert window.chk_gradcam.isChecked() is True
    window.inspector.set_mode("original")
    assert window.chk_gradcam.isChecked() is False

    # Session reviewer note updates presenter state cleanly
    presenter.show_row(0)
    window.chk_reviewed.setChecked(True)
    window.note_edit.setPlainText("Borderline head contour")
    src = presenter.results[0].source
    assert presenter.reviewed_flags.get(src) is True
    assert presenter.reviewer_notes.get(src) == "Borderline head contour"
