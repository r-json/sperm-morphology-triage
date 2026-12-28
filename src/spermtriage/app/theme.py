"""Shared Precision Clinical-Editorial Light & Darkroom QSS themes for PySide6.

Reads canonical color tokens from ``design/tokens.json`` when present (falling back to the
identical built-in tokens for standalone PyInstaller bundles) so the Desktop GUI and Next.js
web workbench share one unified visual language.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from spermtriage.config import project_root

DEFAULT_TOKENS: dict[str, dict[str, Any]] = {
    "light": {
        "surface": {
            "canvas": "#F7F8FA",
            "panel": "#FFFFFF",
            "subtle": "#F1F4F8",
            "hover": "#EEF2F7",
            "selected": "#EBF2FE",
            "stage": "#111418",
        },
        "border": {"hairline": "#E2E6EC", "strong": "#CBD2DC", "focus": "#1E40AF"},
        "text": {"primary": "#111827", "secondary": "#4B5563", "muted": "#6B7280"},
        "accent": {
            "primary": "#1E40AF",
            "primaryHover": "#1D3A9C",
            "primarySoft": "#EBF2FE",
            "primaryBorder": "#BFDBFE",
        },
        "status": {
            "auto": {"fg": "#0E6B3C", "bg": "#E7F5EE", "border": "#A6D9BE", "bar": "#15803D"},
            "refer": {"fg": "#924D00", "bg": "#FEF3E2", "border": "#E8BE7D", "bar": "#D97706"},
            "uncertified": {
                "fg": "#9B1C1C",
                "bg": "#FDECEC",
                "border": "#E7A1A1",
                "bar": "#DC2626",
            },
            "error": {"fg": "#9B1C1C", "bg": "#FDECEC", "border": "#E7A1A1", "bar": "#DC2626"},
        },
        "gauge": {
            "track": "#E5E9F0",
            "acceptZone": "#DCFCE7",
            "referZone": "#FEF3C7",
            "uncertHatch": "#FEE2E2",
            "thresholdLine": "#111827",
        },
    },
    "dark": {
        "surface": {
            "canvas": "#0F1216",
            "panel": "#161B22",
            "subtle": "#1C222B",
            "hover": "#232B36",
            "selected": "#182742",
            "stage": "#090B0E",
        },
        "border": {"hairline": "#2A313C", "strong": "#3B4554", "focus": "#60A5FA"},
        "text": {"primary": "#E6EDF3", "secondary": "#9CA3AF", "muted": "#7D8590"},
        "accent": {
            "primary": "#3B82F6",
            "primaryHover": "#60A5FA",
            "primarySoft": "#172554",
            "primaryBorder": "#1E3A8A",
        },
        "status": {
            "auto": {"fg": "#4ADE80", "bg": "#0F291E", "border": "#1F5A3D", "bar": "#22C55E"},
            "refer": {"fg": "#FBBF24", "bg": "#2D1F0B", "border": "#6B4712", "bar": "#F59E0B"},
            "uncertified": {
                "fg": "#F87171",
                "bg": "#2E1215",
                "border": "#6E2329",
                "bar": "#EF4444",
            },
            "error": {"fg": "#F87171", "bg": "#2E1215", "border": "#6E2329", "bar": "#EF4444"},
        },
        "gauge": {
            "track": "#252C37",
            "acceptZone": "#123524",
            "referZone": "#35240C",
            "uncertHatch": "#3B1518",
            "thresholdLine": "#F3F4F6",
        },
    },
}


def load_theme_tokens(dark: bool = False) -> dict[str, Any]:
    """Load the active light or darkroom token palette from ``design/tokens.json``."""
    key = "dark" if dark else "light"
    try:
        path = Path(project_root()) / "design" / "tokens.json"
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            themes = raw.get("themes", {})
            if key in themes:
                return dict(themes[key])
    except Exception:
        pass
    return DEFAULT_TOKENS[key]


def build_stylesheet(dark: bool = False) -> str:
    """Compile a Precision Clinical-Editorial QSS stylesheet from shared design tokens."""
    t = load_theme_tokens(dark)
    s = t["surface"]
    b = t["border"]
    tx = t["text"]
    ac = t["accent"]
    return f"""
QMainWindow, QDialog {{
    background-color: {s["canvas"]};
    color: {tx["primary"]};
    font-family: "Inter", "IBM Plex Sans", "Segoe UI", system-ui, sans-serif;
    font-size: 13px;
}}
QWidget {{
    color: {tx["primary"]};
}}
QFrame#panelCard, QGroupBox {{
    background-color: {s["panel"]};
    border: 1px solid {b["hairline"]};
    border-radius: 6px;
}}
QGroupBox {{
    margin-top: 10px;
    padding-top: 12px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    color: {tx["secondary"]};
    font-size: 11px;
}}
QPushButton {{
    background-color: {s["panel"]};
    color: {tx["primary"]};
    border: 1px solid {b["hairline"]};
    border-radius: 5px;
    padding: 6px 11px;
    font-weight: 500;
}}
QPushButton:hover {{
    background-color: {s["hover"]};
    border-color: {b["strong"]};
}}
QPushButton:disabled {{
    color: {tx["muted"]};
    background-color: {s["subtle"]};
}}
QPushButton#primaryBtn {{
    background-color: {ac["primary"]};
    color: #FFFFFF;
    border: 1px solid {ac["primary"]};
    font-weight: 600;
}}
QPushButton#primaryBtn:hover {{
    background-color: {ac["primaryHover"]};
}}
QPushButton#primaryBtn:disabled {{
    background-color: {s["subtle"]};
    color: {tx["muted"]};
    border-color: {b["hairline"]};
}}
QPushButton[checked="true"] {{
    background-color: {ac["primarySoft"]};
    color: {ac["primary"]};
    border-color: {ac["primaryBorder"]};
    font-weight: 600;
}}
QComboBox, QLineEdit, QPlainTextEdit {{
    background-color: {s["panel"]};
    color: {tx["primary"]};
    border: 1px solid {b["hairline"]};
    border-radius: 5px;
    padding: 5px 8px;
}}
QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus {{
    border-color: {b["focus"]};
}}
QTableWidget {{
    background-color: {s["panel"]};
    alternate-background-color: {s["subtle"]};
    gridline-color: {b["hairline"]};
    border: 1px solid {b["hairline"]};
    border-radius: 6px;
    selection-background-color: {s["selected"]};
    selection-color: {tx["primary"]};
}}
QHeaderView::section {{
    background-color: {s["subtle"]};
    color: {tx["secondary"]};
    padding: 6px 8px;
    border: none;
    border-bottom: 1px solid {b["hairline"]};
    border-right: 1px solid {b["hairline"]};
    font-size: 11px;
    font-weight: 600;
}}
QSplitter::handle {{
    background-color: {b["hairline"]};
    width: 1px;
    height: 1px;
}}
QStatusBar {{
    background-color: {s["panel"]};
    border-top: 1px solid {b["hairline"]};
    color: {tx["secondary"]};
    font-size: 11px;
}}
QProgressBar {{
    border: 1px solid {b["hairline"]};
    border-radius: 4px;
    background-color: {s["subtle"]};
    text-align: center;
    font-size: 11px;
}}
QProgressBar::chunk {{
    background-color: {ac["primary"]};
    border-radius: 3px;
}}
QCheckBox {{
    spacing: 6px;
}}
"""
