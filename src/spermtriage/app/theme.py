"""Light and dark themes for the desktop app, in the visual language of SwiftUI on macOS.

Surfaces are neutral, like the light table that slides are viewed on. The one accent is the
blue-violet of the azure dye in a Diff-Quick stain and marks selection and the primary action.
Amber means that a person is needed. Text is 11, 12, 13, 15 or 20 pixels.

The colours live in the ``desktopLight`` and ``desktopDark`` themes of ``design/tokens.json``.
``DEFAULT_TOKENS`` repeats them for installs without that file. GUI tests check that the two
copies agree and that text colours meet the WCAG AA contrast ratio.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from PySide6.QtGui import QFont

from spermtriage.config import project_root

DEFAULT_TOKENS: dict[str, dict[str, Any]] = {
    "light": {
        "surface": {
            "canvas": "#FFFFFF",
            "sidebar": "#F4F4F7",
            "toolbar": "#FFFFFF",
            "panel": "#FFFFFF",
            "subtle": "#F4F4F7",
            "hover": "#ECECF1",
            "pressed": "#E0E0E8",
            "selected": "#E2E3EC",
            "track": "#E6E6ED",
            "raised": "#FFFFFF",
            "stage": "#E9E9EF",
        },
        "border": {"hairline": "#E1E1E8", "strong": "#C3C3CF", "focus": "#3949A3"},
        "text": {"primary": "#17171F", "secondary": "#54545F", "muted": "#5F5F6B"},
        "accent": {
            "primary": "#3949A3",
            "primaryHover": "#2E3C8A",
            "onPrimary": "#FFFFFF",
            "icon": "#3949A3",
        },
        "status": {
            "auto": {"fg": "#0E6B3C", "bg": "#ECF6F0", "border": "#A6D9BE", "bar": "#15803D"},
            "refer": {"fg": "#924D00", "bg": "#FDF3E3", "border": "#E8BE7D", "bar": "#D97706"},
            "uncertified": {
                "fg": "#9B1C1C",
                "bg": "#FCECEC",
                "border": "#E7A1A1",
                "bar": "#DC2626",
            },
            "error": {"fg": "#9B1C1C", "bg": "#FCECEC", "border": "#E7A1A1", "bar": "#DC2626"},
        },
    },
    "dark": {
        "surface": {
            "canvas": "#1A1A1F",
            "sidebar": "#222228",
            "toolbar": "#1A1A1F",
            "panel": "#27272E",
            "subtle": "#27272E",
            "hover": "#303039",
            "pressed": "#3B3B46",
            "selected": "#363641",
            "track": "#34343E",
            "raised": "#565664",
            "stage": "#101014",
        },
        "border": {"hairline": "#33333D", "strong": "#51515F", "focus": "#A5B2FF"},
        "text": {"primary": "#F3F3F7", "secondary": "#B8B8C4", "muted": "#ABABB8"},
        "accent": {
            "primary": "#4F62CC",
            "primaryHover": "#4455B8",
            "onPrimary": "#FFFFFF",
            "icon": "#A5B2FF",
        },
        "status": {
            "auto": {"fg": "#5FD997", "bg": "#14271D", "border": "#1F5A3D", "bar": "#22C55E"},
            "refer": {"fg": "#F5BE4F", "bg": "#2C2110", "border": "#6B4712", "bar": "#F59E0B"},
            "uncertified": {
                "fg": "#F98A8A",
                "bg": "#2E1518",
                "border": "#6E2329",
                "bar": "#EF4444",
            },
            "error": {"fg": "#F98A8A", "bg": "#2E1518", "border": "#6E2329", "bar": "#EF4444"},
        },
    },
}

FONT = '"SF Pro Text", "Inter", "Adwaita Sans", "Segoe UI", "Noto Sans", sans-serif'
MONO = '"SF Mono", "JetBrains Mono", "Adwaita Mono", "Consolas", "Noto Sans Mono", monospace'


@lru_cache(maxsize=2)
def load_theme_tokens(dark: bool = False) -> dict[str, Any]:
    """The active palette from ``design/tokens.json``, or the built-in copy."""
    key = "dark" if dark else "light"
    try:
        path = Path(project_root()) / "design" / "tokens.json"
        themes = json.loads(path.read_text(encoding="utf-8"))["themes"]
        return dict(themes[f"desktop{key.capitalize()}"])
    except (OSError, KeyError, ValueError):
        return DEFAULT_TOKENS[key]


def sized(base: QFont, pixels: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    font = QFont(base)
    font.setPixelSize(pixels)
    font.setWeight(weight)
    return font


def tabular(base: QFont, pixels: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """For numbers only: equal-width digits, so that columns of values align."""
    font = sized(base, pixels, weight)
    if hasattr(font, "setFeature"):  # Qt 6.7 and later
        font.setFeature(QFont.Tag("tnum"), 1)
    return font


def build_stylesheet(dark: bool = False) -> str:
    t = load_theme_tokens(dark)
    s, b, tx, ac = t["surface"], t["border"], t["text"], t["accent"]
    alert = t["status"]["uncertified"]
    return f"""
* {{ font-family: {FONT}; font-size: 13px; outline: none; }}
QMainWindow, QDialog {{ background: {s["canvas"]}; }}
QWidget {{ color: {tx["primary"]}; }}
QLabel {{ background: transparent; }}
QMenuBar {{ background: {s["toolbar"]}; padding: 2px 6px; }}
QMenuBar::item {{ padding: 4px 9px; border-radius: 5px; background: transparent; }}
QMenuBar::item:selected {{ background: {s["hover"]}; }}
QMenu {{
    background: {s["panel"]}; border: 1px solid {b["strong"]}; border-radius: 8px; padding: 5px;
}}
QMenu::item {{ padding: 5px 26px 5px 14px; border-radius: 5px; }}
QMenu::item:selected {{ background: {ac["primary"]}; color: {ac["onPrimary"]}; }}
QMenu::item:disabled {{ color: {tx["muted"]}; background: transparent; }}
QMenu::separator {{ height: 1px; background: {b["hairline"]}; margin: 5px 10px; }}
QToolTip {{
    background: {s["panel"]}; color: {tx["primary"]}; border: 1px solid {b["strong"]};
    padding: 4px 7px;
}}

QFrame#toolbar {{ background: {s["toolbar"]}; }}
QLabel#notice {{
    background: {s["toolbar"]}; color: {tx["secondary"]}; font-size: 11px;
    padding: 0 16px 8px 16px; border-bottom: 1px solid {b["hairline"]};
}}
QFrame#sidebar {{ background: {s["sidebar"]}; }}
QFrame#cellList, QFrame#inspectorPane {{ background: {s["canvas"]}; }}
QFrame#stageBar {{ background: {s["stage"]}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QFrame#rule {{ background: {b["hairline"]}; border: none; }}
QFrame#dropZone {{
    background: {s["sidebar"]}; border: 1px dashed {b["strong"]}; border-radius: 14px;
}}
QLabel#windowTitle {{ font-size: 15px; font-weight: 600; }}
QLabel#windowSubtitle, QLabel#caption {{ font-size: 11px; color: {tx["secondary"]}; }}
QLabel#sectionHeader {{ font-size: 12px; font-weight: 600; }}
QLabel#sidebarHeader {{ font-size: 11px; font-weight: 600; color: {tx["secondary"]}; }}
QLabel#largeTitle {{ font-size: 20px; font-weight: 600; }}
QLabel#body, QLabel#reason {{ color: {tx["secondary"]}; }}
QLabel#fieldName {{ font-size: 12px; color: {tx["secondary"]}; }}
QLabel#fieldValue {{ font-size: 12px; }}
QLabel#alert {{
    background: {alert["bg"]}; color: {alert["fg"]}; font-size: 12px; font-weight: 600;
    padding: 9px 20px; border-bottom: 1px solid {alert["border"]};
}}

QPushButton {{
    background: {s["panel"]}; border: 1px solid {b["strong"]}; border-radius: 7px;
    padding: 5px 13px; min-height: 18px; font-weight: 500;
}}
QPushButton:hover {{ background: {s["hover"]}; }}
QPushButton:pressed {{ background: {s["pressed"]}; }}
QPushButton:focus {{ border: 2px solid {b["focus"]}; padding: 4px 12px; }}
QPushButton:disabled {{
    color: {tx["muted"]}; background: {s["subtle"]}; border-color: {b["hairline"]};
}}
QPushButton#primaryBtn, QPushButton#reviewBtn[needed="true"] {{
    background: {ac["primary"]}; color: {ac["onPrimary"]}; border: 1px solid {ac["primary"]};
    font-weight: 600;
}}
QPushButton#primaryBtn:hover, QPushButton#reviewBtn[needed="true"]:hover {{
    background: {ac["primaryHover"]};
}}
QPushButton#primaryBtn:focus, QPushButton#reviewBtn[needed="true"]:focus {{
    border: 2px solid {tx["primary"]};
}}
QPushButton#primaryBtn:disabled, QPushButton#reviewBtn[needed="true"]:disabled {{
    background: {s["subtle"]}; color: {tx["muted"]}; border-color: {b["hairline"]};
}}
QPushButton#reviewBtn, QPushButton#nextBtn {{ min-height: 22px; }}
QPushButton#toolBtn, QPushButton#titleMenu, QPushButton#linkBtn {{
    background: transparent; border: 1px solid transparent; padding: 5px 7px;
}}
QPushButton#titleMenu {{ font-size: 15px; font-weight: 600; padding: 3px 0; }}
QPushButton#linkBtn {{
    color: {ac["icon"]}; font-size: 12px; padding: 3px 6px; text-align: left;
}}
QPushButton#toolBtn:hover, QPushButton#titleMenu:hover, QPushButton#linkBtn:hover {{
    background: {s["hover"]};
}}
QPushButton#toolBtn:focus, QPushButton#titleMenu:focus, QPushButton#linkBtn:focus {{
    border: 1px solid {b["focus"]};
}}
QPushButton#linkBtn:disabled {{ color: {tx["muted"]}; }}
QPushButton#toolBtn::menu-indicator, QPushButton#titleMenu::menu-indicator {{
    image: none; width: 0;
}}
QPushButton#sidebarRow {{
    background: transparent; border: 1px solid transparent; border-radius: 7px; padding: 0;
    min-height: 28px;
}}
QPushButton#sidebarRow:hover {{ background: {s["hover"]}; }}
QPushButton#sidebarRow:checked {{ background: {s["selected"]}; }}
QPushButton#sidebarRow:focus {{ border: 1px solid {b["focus"]}; }}
QLabel#rowCount {{ font-size: 12px; color: {tx["secondary"]}; }}
QFrame#segmented {{ background: {s["track"]}; border-radius: 8px; }}
QFrame#stageBar QFrame#segmented {{ background: {s["canvas"]}; }}
QPushButton#segment {{
    background: transparent; border: 1px solid transparent; border-radius: 6px;
    padding: 3px 12px; font-size: 12px;
}}
QPushButton#segment:hover {{ background: {s["hover"]}; }}
QPushButton#segment:checked {{ background: {s["selected"]}; font-weight: 600; }}
QPushButton#segment:focus {{ border: 1px solid {b["focus"]}; }}

QComboBox, QLineEdit, QPlainTextEdit {{
    background: {s["panel"]}; border: 1px solid {b["strong"]}; border-radius: 7px;
    padding: 5px 9px; selection-background-color: {ac["primary"]};
    selection-color: {ac["onPrimary"]}; placeholder-text-color: {tx["muted"]};
}}
QComboBox {{ padding-right: 22px; font-size: 12px; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: none; }}
QComboBox QAbstractItemView {{
    background: {s["panel"]}; border: 1px solid {b["strong"]}; padding: 4px;
    selection-background-color: {ac["primary"]}; selection-color: {ac["onPrimary"]};
}}
QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus {{
    border: 2px solid {b["focus"]}; padding: 4px 8px;
}}

QListWidget {{ background: transparent; border: none; }}
QSplitter::handle {{ background: {b["hairline"]}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {b["strong"]}; border-radius: 3px; }}
QScrollBar::handle:vertical {{ min-height: 30px; }}
QScrollBar::handle:horizontal {{ min-width: 30px; }}
QScrollBar::handle:hover {{ background: {tx["muted"]}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {b["strong"]}; }}
QSlider::sub-page:horizontal {{ background: {ac["primary"]}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    width: 14px; height: 14px; margin: -6px 0; border-radius: 8px;
    background: #FFFFFF; border: 1px solid {b["strong"]};
}}
QProgressBar {{
    background: {s["track"]}; border: none; border-radius: 2px; max-height: 4px;
}}
QProgressBar::chunk {{ background: {ac["primary"]}; border-radius: 2px; }}
QStatusBar {{
    background: {s["canvas"]}; border-top: 1px solid {b["hairline"]};
    color: {tx["secondary"]}; font-size: 11px; padding-left: 10px;
}}
QStatusBar::item {{ border: none; }}
QTextBrowser {{ background: {s["panel"]}; border: 1px solid {b["hairline"]}; border-radius: 8px; }}
"""
