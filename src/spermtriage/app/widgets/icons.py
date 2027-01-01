"""Line icons drawn from inline SVG, tinted to the active theme (no image files to bundle)."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

# 24-unit grid, 1.7 stroke, round caps: one visual weight for the whole app.
_PATHS = {
    "sidebar": '<rect x="3" y="4.5" width="18" height="15" rx="3"/><path d="M9 4.5v15"/>',
    "inspector": '<rect x="3" y="4.5" width="18" height="15" rx="3"/><path d="M15 4.5v15"/>',
    "photo": (
        '<rect x="3" y="4.5" width="18" height="15" rx="3"/><circle cx="8.5" cy="9.5" r="1.6"/>'
        '<path d="M4 17l5-4.5 3.5 3 3.5-3.5 4.5 4"/>'
    ),
    "tray": (
        '<path d="M3 13l3-7.5h12L21 13v5a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 18z"/>'
        '<path d="M3 13h5l1.5 2.5h5L16 13h5"/>'
    ),
    "refer": '<path d="M12 4l9 15.5H3z"/><path d="M12 10v4.5"/><path d="M12 17v.2"/>',
    "check": '<circle cx="12" cy="12" r="8.5"/><path d="M8 12.3l2.8 2.8L16 9.6"/>',
    "error": '<circle cx="12" cy="12" r="8.5"/><path d="M9 9l6 6M15 9l-6 6"/>',
    "clock": '<circle cx="12" cy="12" r="8.5"/><path d="M12 7v5.3l3.3 2"/>',
    "export": ('<path d="M12 14.5V3.5M8 7.2l4-3.7 4 3.7"/><path d="M7 11H5.5v9.5h13V11H17"/>'),
    "chevron": '<path d="M7 10l5 5 5-5"/>',
}


@lru_cache(maxsize=256)
def icon_pixmap(name: str, color: str, size: int = 18) -> QPixmap:
    """Render one icon at twice its logical size so it stays sharp on high-density screens."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
        f"{_PATHS[name]}</svg>"
    )
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    QSvgRenderer(QByteArray(svg.encode())).render(painter, QRectF(0, 0, size * 2, size * 2))
    painter.end()
    pix.setDevicePixelRatio(2.0)
    return pix


def icon(name: str, color: str, size: int = 18) -> QIcon:
    return QIcon(icon_pixmap(name, color, size))
