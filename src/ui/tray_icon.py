"""Windows 11 System Tray icon with programmatic status badge and context menu."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from src.core.events import EngineState


def _build_status_icon(color_hex: str) -> QIcon:
    """Create a crisp 32x32 circular badge icon programmatically."""
    pixmap = QPixmap(32, 32)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QColor("#111827"))
    painter.setBrush(QColor(color_hex))
    painter.drawEllipse(3, 3, 26, 26)
    painter.end()
    return QIcon(pixmap)


class TrayIcon(QSystemTrayIcon):
    """System tray controller for ChildSafe Audio Censor."""

    toggle_protection_requested = Signal()
    toggle_overlay_requested = Signal()
    settings_requested = Signal()
    quit_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._icons = {
            EngineState.RUNNING: _build_status_icon("#22C55E"),
            EngineState.PAUSED: _build_status_icon("#9CA3AF"),
            EngineState.STOPPED: _build_status_icon("#6B7280"),
            EngineState.STARTING: _build_status_icon("#F59E0B"),
            EngineState.ERROR: _build_status_icon("#EF4444"),
        }
        self.setIcon(self._icons[EngineState.STOPPED])
        self.setToolTip("ChildSafe Audio Censor — Антимат для Windows 11")

        menu = QMenu()
        self.action_toggle = QAction("Ребёнок рядом: ВКЛ / ВЫКЛ (Ctrl+Shift+M)", menu)
        self.action_toggle.triggered.connect(self.toggle_protection_requested.emit)
        menu.addAction(self.action_toggle)

        self.action_overlay = QAction("Показать / скрыть панель поверх окон", menu)
        self.action_overlay.triggered.connect(self.toggle_overlay_requested.emit)
        menu.addAction(self.action_overlay)

        self.action_settings = QAction("Настройки...", menu)
        self.action_settings.triggered.connect(self.settings_requested.emit)
        menu.addAction(self.action_settings)

        menu.addSeparator()

        self.action_quit = QAction("Выход", menu)
        self.action_quit.triggered.connect(self.quit_requested.emit)
        menu.addAction(self.action_quit)

        self.setContextMenu(menu)
        self.activated.connect(self._on_activated)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.toggle_overlay_requested.emit()

    def set_engine_status(self, state: EngineState, message: str = "") -> None:
        self.setIcon(self._icons.get(state, self._icons[EngineState.STOPPED]))
        tooltip = f"ChildSafe Audio Censor — {message}" if message else "ChildSafe Audio Censor"
        self.setToolTip(tooltip)
