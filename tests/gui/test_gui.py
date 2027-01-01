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
    assert "certified" in window.model_info.text() and "0.800" in window.model_info.text()
    assert window.alert.isHidden()  # a warning only for models without a certificate
    assert "fold 0" in window.model_info.text().lower()

    presenter.analyse_folder(str(tmp_path))
    qtbot.waitUntil(
        lambda: len(presenter.results) == 3 and window.btn_open.isEnabled(), timeout=10000
    )
    decisions = [window.cells.item(r).text() for r in range(3)]
    assert any("Auto-classified" in d for d in decisions)
    assert any("Refer to expert" in d for d in decisions)
    assert any("Cannot be analysed" in d for d in decisions)

    # Files are sorted by name: auto, bad, refer. An unreadable file never shows a class.
    presenter.show_row(1)
    assert window.result_label.text() == "–" and "Error" in window.decision.text()
    presenter.show_row(2)
    assert window.result_label.text() == "Normal"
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
    assert "UNCERTIFIED" in window.alert.text() and not window.alert.isHidden()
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

    counts = {key: row.count for key, row in window.queue_rows.items()}
    assert counts == {"pending": 1, "all": 3, "refer": 1, "auto": 1, "error": 1}

    # Queue filter hides non-matching rows without mutating row indices
    window.set_queue_filter("refer")
    visible_rows = [r for r in range(3) if not window.cells.isRowHidden(r)]
    assert len(visible_rows) == 1
    assert "Refer to expert" in window.cells.item(visible_rows[0]).text()
    window.set_queue_filter("all")

    # Inspector split-compare mode syncs with the Grad-CAM menu command
    window.viewer.set_mode("split")
    assert window.act_gradcam.isChecked() is True
    window.viewer.set_mode("original")
    assert window.act_gradcam.isChecked() is False

    # Session reviewer note updates presenter state cleanly
    presenter.show_row(0)
    window.btn_review.setChecked(True)
    window.note_edit.setPlainText("Borderline head contour")
    src = presenter.results[0].source
    assert presenter.reviewed_flags.get(src) is True
    assert presenter.reviewer_notes.get(src) == "Borderline head contour"


def _open_batch(qtbot, tmp_path, names, registry=None):
    from spermtriage.app.presenter import Presenter
    from spermtriage.app.view import MainWindow

    for name in names:
        (tmp_path / name).write_bytes(b"x")
    window = MainWindow()
    qtbot.addWidget(window)
    presenter = Presenter(window, registry or _registry(), lambda _id: FakePredictor())
    presenter.analyse_folder(str(tmp_path))
    qtbot.waitUntil(
        lambda: len(presenter.results) == len(names) and window.btn_open.isEnabled(), timeout=10000
    )
    return window, presenter


def _shown(window):
    return [
        window.cells.item(r).text().split(",")[0]
        for r in range(window.cells.count())
        if not window.cells.isRowHidden(r)
    ]


def test_builtin_theme_matches_design_tokens():
    import json

    from spermtriage.app.theme import DEFAULT_TOKENS
    from spermtriage.config import project_root

    themes = json.loads((project_root() / "design" / "tokens.json").read_text(encoding="utf-8"))[
        "themes"
    ]
    assert themes["desktopLight"] == DEFAULT_TOKENS["light"]
    assert themes["desktopDark"] == DEFAULT_TOKENS["dark"]


@pytest.mark.parametrize("dark", [False, True])
def test_text_contrast_meets_wcag_aa(dark):
    from spermtriage.app.theme import load_theme_tokens

    def luminance(color):
        channels = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def contrast(a, b):
        hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
        return (hi + 0.05) / (lo + 0.05)

    t = load_theme_tokens(dark)
    s = t["surface"]
    pairs = [
        (t["text"][ink], s[bg])
        for ink in ("primary", "secondary", "muted")
        for bg in ("canvas", "sidebar", "toolbar", "panel", "subtle")
    ]
    pairs += [(t["text"]["primary"], s[bg]) for bg in ("selected", "hover", "track", "raised")]
    pairs += [(t["text"]["secondary"], s[bg]) for bg in ("selected", "hover", "track", "stage")]
    pairs += [(st["fg"], bg) for st in t["status"].values() for bg in (st["bg"], s["canvas"])]
    pairs += [(t["accent"]["icon"], s["sidebar"])]
    pairs += [(t["accent"]["onPrimary"], t["accent"][k]) for k in ("primary", "primaryHover")]
    low = [(a, b, round(contrast(a, b), 2)) for a, b in pairs if contrast(a, b) < 4.5]
    assert not low


def test_awaiting_review_queue_and_search(qtbot, tmp_path):
    window, presenter = _open_batch(
        qtbot, tmp_path, ["auto.bmp", "refer_a.bmp", "refer_b.bmp", "bad.bmp"]
    )
    window.set_queue_filter("pending")
    assert _shown(window) == ["refer_a.bmp", "refer_b.bmp"]

    # A note alone is not a review; the switch is.
    window.select_next_pending()
    first = window.current_row()
    window.note_edit.setPlainText("Unclear outline")
    assert "Refer to expert" in window.cells.item(first).text()
    window.btn_review.setChecked(True)
    assert "Reviewed" in window.cells.item(first).text()
    window.select_next_pending()
    second = window.current_row()
    assert second != first
    assert not window.btn_review.isChecked() and window.note_edit.toPlainText() == ""
    window.btn_review.setChecked(True)
    window.set_queue_filter("pending")
    assert _shown(window) == []
    assert not window.no_rows.isHidden() and window.cells.isHidden()
    assert "Nothing is waiting" in window.no_rows.text()

    window.set_queue_filter("all")
    assert not window.cells.isHidden() and window.no_rows.isHidden()
    window.search.setText("REFER_B")
    assert _shown(window) == ["refer_b.bmp"]
    # The counts describe the batch, not the search.
    assert window.queue_rows["all"].count == 4 and window.queue_count.text() == "1 of 4"
    assert len(presenter.results) == 4


def test_model_switch_clears_results_and_protects_reviews(qtbot, tmp_path, monkeypatch):
    from dataclasses import replace

    first = _registry().models[0]
    registry = ModelRegistry([first, replace(first, id="other")])
    window, presenter = _open_batch(qtbot, tmp_path, ["auto.bmp", "refer.bmp"], registry)
    window.select_row(1)
    window.btn_review.setChecked(True)

    answers = iter([False, True])
    asked = []
    monkeypatch.setattr(window, "confirm", lambda t, _m: asked.append(t) or next(answers))
    window.model_combo.setCurrentIndex(1)
    assert presenter.model_id == "fake" and window.model_combo.currentData() == "fake"
    assert len(presenter.results) == 2 and presenter.reviewed_flags

    window.model_combo.setCurrentIndex(1)
    assert presenter.model_id == "other" and len(asked) == 2
    # No result of the first model stays on screen beside the second model's threshold.
    assert not presenter.results and not presenter.reviewed_flags
    assert window.cells.count() == 0 and window.decision.text() == "No cell selected"


def test_stop_keeps_finished_results(qtbot, tmp_path):
    import threading

    from spermtriage.app.presenter import Presenter
    from spermtriage.app.view import MainWindow

    entered, release = threading.Event(), threading.Event()

    class SlowPredictor(FakePredictor):
        def predict(self, image, explain=False):
            entered.set()
            release.wait(10)
            return super().predict(image, explain)

    paths = [tmp_path / f"auto_{i}.bmp" for i in range(5)]
    for path in paths:
        path.write_bytes(b"x")
    window = MainWindow()
    qtbot.addWidget(window)
    presenter = Presenter(window, _registry(), lambda _id: SlowPredictor())
    presenter.analyse(paths)
    assert entered.wait(10)
    assert not window.btn_stop.isHidden() and not window.btn_open.isEnabled()
    window.btn_stop.click()
    release.set()
    qtbot.waitUntil(window.btn_open.isEnabled, timeout=10000)
    assert len(presenter.results) == 1
    assert "Stopped after 1 of 5" in window.statusBar().currentMessage()


def test_dropped_items_open_images_or_one_folder(qtbot, tmp_path):
    from spermtriage.app.view import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    images, folders = [], []
    window.open_images_requested.connect(images.append)
    window.open_folder_requested.connect(folders.append)
    cell, text = tmp_path / "cell.BMP", tmp_path / "notes.txt"
    cell.write_bytes(b"x")
    text.write_bytes(b"x")

    window.open_paths([cell, text])
    assert images == [[str(cell)]]
    window.open_paths([tmp_path])
    assert folders == [str(tmp_path)]
    window.open_paths([text])
    assert len(images) == 1 and "Nothing opened" in window.statusBar().currentMessage()


def test_triage_line_places_cells_against_the_threshold(qtbot):
    from PySide6.QtCore import QPointF, Qt

    from spermtriage.app.widgets.triage_line import BARS, DOT, THUMBS, TriageLineWidget

    line = TriageLineWidget()
    qtbot.addWidget(line)
    line.resize(600, line.height())
    line.set_threshold(0.8)
    for row, conf in enumerate((0.31, 0.79, 0.8, 1.0)):
        line.set_cell(row, conf, f"{row}.png", None)
    line.set_cell(9, None, "damaged.bmp", None)  # no confidence, so no place on the axis
    spots, size = line.layout_marks()
    assert set(spots) == {0, 1, 2, 3} and size == THUMBS[0][0]
    cut = line._x(0.8)
    assert spots[1].x() < cut <= spots[2].x()
    assert all(0 <= p.x() <= 600 and 0 <= p.y() <= line.height() for p in spots.values())
    assert "2 cells at or above it, 2 below" in line.accessibleName()

    with qtbot.waitSignal(line.picked) as picked:
        qtbot.mouseClick(line, Qt.MouseButton.LeftButton, pos=spots[0].toPoint())
    assert picked.args == [0]
    assert line.cell_at(QPointF(cut - 60, 40)) is None

    # Larger batches use dots and keep every cell at its true confidence.
    line.clear()
    for row in range(200):
        line.set_cell(row, 0.5 + row / 400, f"{row}.png", None)
    spots, size = line.layout_marks()
    assert size == DOT[0] and len(spots) == 200
    assert all(abs(p.x() - line._x(0.5 + row / 400)) < 1e-6 for row, p in spots.items())

    # The largest become a histogram that counts every cell on its own side of the threshold.
    line.clear()
    for row in range(3000):
        line.set_cell(row, 0.4 + 0.6 * row / 2999, f"{row}.png", None)
    spots, size = line.layout_marks()
    cut = line._x(0.8)
    assert size == BARS and len(spots) == 3000
    assert all(b <= cut + 1e-6 or a >= cut - 1e-6 for a, b, _n in line._bars)
    below = sum(n for a, _b, n in line._bars if a < cut - 1e-6)
    assert below == sum(0.4 + 0.6 * row / 2999 < 0.8 for row in range(3000))
    assert sum(n for _a, _b, n in line._bars) == 3000
    row = line.cell_at(QPointF(line._x(0.6), line.height() - 40))
    assert row is not None and abs(0.4 + 0.6 * row / 2999 - 0.6) < 0.001
    line.set_current(5)
    line.grab()

    line.set_threshold(None)
    assert "no certified threshold" in line.accessibleName()
    line.grab()  # paints without a threshold


def test_triage_line_selects_a_cell_hidden_by_the_queue(qtbot, tmp_path):
    window, _ = _open_batch(qtbot, tmp_path, ["auto.bmp", "refer.bmp"])
    window.set_queue_filter("refer")
    window.triage_line.picked.emit(0)
    assert window.current_row() == 0 and not window.cells.isRowHidden(0)


def test_review_button_leads_only_where_a_person_is_needed(qtbot, tmp_path):
    window, _ = _open_batch(qtbot, tmp_path, ["auto.bmp", "refer.bmp"])
    window.select_row(0)
    assert window.btn_review.property("needed") == "false"
    window.select_row(1)
    assert window.btn_review.property("needed") == "true"
    window.act_reviewed.trigger()
    assert window.btn_review.property("needed") == "false"
    assert "Reviewed" in window.btn_review.text() and window.queue_rows["pending"].count == 0


def test_sidebar_gives_way_in_a_narrow_window(qtbot):
    from spermtriage.app.view import MainWindow
    from spermtriage.inference.model_registry import INTENDED_USE

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    window.resize(1400, 800)
    assert window.sidebar.isVisible()
    window.resize(1100, 700)
    assert not window.sidebar.isVisible() and not window.act_sidebar.isChecked()
    window.act_sidebar.trigger()
    window.resize(1120, 700)
    assert window.sidebar.isVisible()  # a manual choice is kept
    # The intended-use notice never hides with a pane.
    assert window.notice.isVisible() and window.notice.text() == INTENDED_USE


def test_cell_selected_while_waiting_is_shown_when_its_result_arrives(qtbot, tmp_path):
    from spermtriage.app.presenter import Presenter
    from spermtriage.app.view import MainWindow

    paths = [tmp_path / "auto.bmp", tmp_path / "refer.bmp"]
    for path in paths:
        path.write_bytes(b"x")
    window = MainWindow()
    qtbot.addWidget(window)
    presenter = Presenter(window, _registry(), lambda _id: FakePredictor())
    presenter._reset(paths)
    window.select_row(1)  # as the list does by itself when it receives the keyboard focus
    assert window.decision.text() == "No cell selected"
    fake = FakePredictor()
    presenter._on_result(0, fake.predict(paths[0]))
    assert window.decision.text() == "No cell selected"
    presenter._on_result(1, fake.predict(paths[1]))
    assert window.decision.text() == "Refer to expert"
    assert window.file_label.text() == "refer.bmp"
