"""Always-on-Top floating pill overlay widget for Windows 11."""
from __future__ import annotations

import sys
from typing import Optional

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.core.events import EngineState


def _enforce_win32_topmost(hwnd: int) -> None:
    """Reinforce HWND_TOPMOST via Win32 API so the overlay stays above borderless apps."""
    if sys.platform != "win32" or not hwnd:
        return
    try:
        import ctypes

        HWND_TOPMOST = -1
        SWP_NOMOVE = 0x0002
        SWP_NOSIZE = 0x0001
        SWP_NOACTIVATE = 0x0010
        ctypes.windll.user32.SetWindowPos(
            hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
        )
    except Exception:
        pass


class OverlayWidget(QWidget):
    """Compact floating Windows 11 pill displayed on top of all applications."""

    toggle_requested = Signal()
    censor_type_toggled = Signal()
    settings_requested = Signal()
    hide_requested = Signal()
    position_changed = Signal(int, int)

    def __init__(self, initial_x: int = 40, initial_y: int = 40, opacity: float = 0.92) -> None:
        super().__init__()
        self._drag_offset: Optional[QPoint] = None
        self._current_state: EngineState = EngineState.STOPPED
        self._censor_count: int = 0
        self._is_active: bool = False
        self._censor_type: str = "beep"

        self.setWindowTitle("ChildSafe Audio Censor")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setWindowOpacity(opacity)

        self._build_ui()
        self.move(initial_x, initial_y)

        # Flash timer for visual feedback when a word is censored
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._clear_censor_flash)

        # Keep HWND_TOPMOST active on Windows 11
        self._topmost_timer = QTimer(self)
        self._topmost_timer.setInterval(3000)
        self._topmost_timer.timeout.connect(self._refresh_topmost)
        self._topmost_timer.start()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.container = QFrame(self)
        self.container.setObjectName("OverlayContainer")
        self.container.setProperty("censorFlash", False)

        row = QHBoxLayout(self.container)
        row.setContentsMargins(12, 8, 10, 8)
        row.setSpacing(8)

        self.status_dot = QLabel(self.container)
        self.status_dot.setObjectName("StatusDot")
        self.status_dot.setProperty("state", "paused")
        row.addWidget(self.status_dot)

        self.toggle_btn = QPushButton("Ребёнок рядом: ВЫКЛ", self.container)
        self.toggle_btn.setObjectName("ToggleBtn")
        self.toggle_btn.setProperty("active", False)
        self.toggle_btn.setToolTip("Включить / выключить антимат (Ctrl+Shift+M)")
        self.toggle_btn.clicked.connect(self.toggle_requested.emit)
        row.addWidget(self.toggle_btn)

        self.mode_btn = QPushButton("Бип", self.container)
        self.mode_btn.setObjectName("ModeBtn")
        self.mode_btn.setToolTip("Переключить эффект: Бип 1000 Гц / Тишина")
        self.mode_btn.clicked.connect(self.censor_type_toggled.emit)
        row.addWidget(self.mode_btn)

        self.counter_label = QLabel("0", self.container)
        self.counter_label.setObjectName("CounterLabel")
        self.counter_label.setToolTip("Количество запиканных слов за сессию")
        row.addWidget(self.counter_label)

        self.settings_btn = QPushButton("⚙", self.container)
        self.settings_btn.setObjectName("IconBtn")
        self.settings_btn.setToolTip("Настройки")
        self.settings_btn.clicked.connect(self.settings_requested.emit)
        row.addWidget(self.settings_btn)

        self.hide_btn = QPushButton("—", self.container)
        self.hide_btn.setObjectName("IconBtn")
        self.hide_btn.setToolTip("Свернуть в системный трей")
        self.hide_btn.clicked.connect(self.hide_requested.emit)
        row.addWidget(self.hide_btn)

        outer.addWidget(self.container)
        self.adjustSize()

    def set_censor_type(self, censor_type: str) -> None:
        self._censor_type = censor_type
        self.mode_btn.setText("Бип" if censor_type == "beep" else "Тишина")
        self.adjustSize()

    def set_engine_status(self, state: EngineState, message: str = "") -> None:
        self._current_state = state
        self._is_active = state == EngineState.RUNNING

        self.toggle_btn.setProperty("active", self._is_active)
        if state == EngineState.RUNNING:
            self.toggle_btn.setText("Ребёнок рядом: ВКЛ")
            self.status_dot.setProperty("state", "running")
        elif state == EngineState.STARTING:
            self.toggle_btn.setText("Запуск...")
            self.status_dot.setProperty("state", "starting")
        elif state == EngineState.ERROR:
            self.toggle_btn.setText("Ошибка (нажмите ⚙)")
            self.status_dot.setProperty("state", "error")
        else:
            self.toggle_btn.setText("Ребёнок рядом: ВЫКЛ")
            self.status_dot.setProperty("state", "paused")

        if message:
            self.setToolTip(message)

        self._repolish(self.toggle_btn)
        self._repolish(self.status_dot)
        self.adjustSize()

    def set_download_progress(self, pct: int, message: str) -> None:
        self.toggle_btn.setText(f"Модель: {pct}%")
        self.status_dot.setProperty("state", "starting")
        self.setToolTip(message)
        self._repolish(self.status_dot)
        self.adjustSize()

    def trigger_censor_flash(self, word_hint: str = "") -> None:
        self._censor_count += 1
        self.counter_label.setText(str(self._censor_count))
        self.container.setProperty("censorFlash", True)
        self.status_dot.setProperty("state", "flash")
        self._repolish(self.container)
        self._repolish(self.status_dot)
        self._flash_timer.start(750)

    def _clear_censor_flash(self) -> None:
        self.container.setProperty("censorFlash", False)
        state_str = "running" if self._is_active else "paused"
        self.status_dot.setProperty("state", state_str)
        self._repolish(self.container)
        self._repolish(self.status_dot)

    def _refresh_topmost(self) -> None:
        if self.isVisible():
            _enforce_win32_topmost(int(self.winId()))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        _enforce_win32_topmost(int(self.winId()))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            new_pos = event.globalPosition().toPoint() - self._drag_offset
            self.move(new_pos)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None:
            self._drag_offset = None
            pos = self.pos()
            self.position_changed.emit(pos.x(), pos.y())
            event.accept()

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()
