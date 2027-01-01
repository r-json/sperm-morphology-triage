# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the SpermTriage desktop prototype (PySide6 + CPU PyTorch)."""

from pathlib import Path

ROOT = Path(SPECPATH).parent

a = Analysis(
    [str(ROOT / "src" / "spermtriage" / "cli.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=[
        (str(ROOT / "models" / "registry.yaml"), "models"),
        (str(ROOT / "models" / "release_manifest.json"), "models"),
        (str(ROOT / "design" / "tokens.json"), "design"),
    ],
    hiddenimports=[
        "spermtriage.app.main",
        "spermtriage.app.presenter",
        "spermtriage.app.theme",
        "spermtriage.app.view",
        "spermtriage.app.worker",
        "spermtriage.app.widgets",
        "spermtriage.app.widgets.controls",
        "spermtriage.app.widgets.icons",
        "spermtriage.app.widgets.model_card_dialog",
        "spermtriage.app.widgets.prob_bars",
        "spermtriage.app.widgets.specimen_inspector",
        "spermtriage.app.widgets.triage_line",
        "timm.models.mobilenetv3",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "mypy", "ruff", "IPython", "jupyter"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="spermtriage",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="spermtriage",
)
