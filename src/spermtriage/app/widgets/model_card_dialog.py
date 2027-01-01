"""Model provenance, cryptographic integrity, and scientific limitations modal dialog."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QTextBrowser, QVBoxLayout, QWidget

from spermtriage.app.theme import load_theme_tokens
from spermtriage.inference.model_registry import RegisteredModel


class ModelCardDialog(QDialog):
    """Displays verified registry metadata, CV metrics, and Demo vs. Paper D scope."""

    def __init__(
        self, model: RegisteredModel, *, dark: bool = False, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Model Card — {model.id}")
        self.resize(620, 520)

        tokens = load_theme_tokens(dark)
        refer, surface = tokens["status"]["refer"], tokens["surface"]
        pol = model.selective
        thr_str = (
            f"Certified {pol.method.upper()} ≥ {pol.threshold:.3f} "
            f"(target ≥ {100 * pol.target_accuracy:.0f}%, δ = {pol.delta})"
            if pol.threshold is not None
            else "UNCERTIFIED — every image referred to expert (zero silent plug-in fallback)"
        )
        cov = 100.0 * (1.0 - model.conformal.alpha)
        metrics_rows = "".join(
            f"<tr><td><b>{k}</b></td><td><code>{v}</code></td></tr>"
            for k, v in model.metrics.items()
        )

        html = f"""
        <h3>{model.dataset.upper()} — {model.backbone} ({model.mode}) v{model.version}</h3>
        <p style="background:{refer["bg"]};color:{refer["fg"]};">
          <b>Intended Use:</b> {model.intended_use}
        </p>
        <p style="background:{surface["subtle"]};">
          <b>Demo Scope vs. Paper D:</b> Ships CPU-feasible <code>MobileNetV3-Large</code> fold-0
          weights from <code>models/registry.yaml</code> — NOT the multi-member GPU ensemble
          <code>T*</code> evaluated in Paper D.
        </p>
        <table cellpadding="4" cellspacing="0" width="100%">
          <tr><td><b>Registry ID</b></td><td><code>{model.id}</code></td></tr>
          <tr><td><b>Classes</b></td><td>{", ".join(model.classes)}</td></tr>
          <tr><td><b>Input Size</b></td><td>{model.image_size} × {model.image_size} px</td></tr>
          <tr><td><b>Temperature (T)</b></td><td><code>{model.temperature:.4f}</code></td></tr>
          <tr><td><b>Selective Referral</b></td><td>{thr_str}</td></tr>
          <tr>
            <td><b>Conformal Set</b></td>
            <td>{model.conformal.method.upper()} ({cov:.0f}% target)</td>
          </tr>
          <tr><td><b>Source Run</b></td><td><code>{model.source_run}</code></td></tr>
          <tr><td><b>Source Commit</b></td><td><code>{model.source_commit}</code></td></tr>
          <tr><td><b>Weights SHA-256</b></td><td><code>{model.weights_sha256}</code></td></tr>
        </table>
        <h4>Reference 5-Fold CV Metrics</h4>
        <table cellpadding="4" cellspacing="0" width="100%">
          {metrics_rows or "<tr><td>None</td></tr>"}
        </table>
        """

        title = QLabel("Verified Model Provenance & Governance")
        title.setStyleSheet("font-size: 15px; font-weight: 600;")

        browser = QTextBrowser()
        browser.setHtml(html)
        browser.setOpenExternalLinks(True)
        browser.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(browser, 1)
        layout.addWidget(buttons)
