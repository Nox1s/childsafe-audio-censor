"""Entry point for ChildSafe Audio Censor v2.0 (Faster-Whisper + Spectral Vocal Isolation + LRCLIB)."""
from __future__ import annotations

import logging
import sys
import threading
from typing import Optional

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon

from src.asr.model_manager import ensure_model_installed, is_model_installed
from src.audio.devices import find_vbcable_capture_device
from src.audio.lookahead_engine import LookaheadAudioEngine
from src.audio.loopback_engine import LoopbackAudioEngine
from src.core.config import ConfigManager, get_resource_path
from src.core.events import CensorEvent, EngineState, StatusEvent
from src.core.hotkeys import GlobalHotkeyManager
from src.filter.profanity_filter import ProfanityFilter
from src.ui.overlay_widget import OverlayWidget
from src.ui.settings_dialog import SettingsDialog
from src.ui.tray_icon import TrayIcon

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ChildSafeAudio")


def _has_faster_whisper() -> bool:
    try:
        import faster_whisper  # noqa: F401

        return True
    except ImportError:
        return False


class AppController(QObject):
    """Coordinates audio engine, Faster-Whisper / Vosk ASR, global hotkeys, overlay, and tray UI."""

    status_signal = Signal(object)  # StatusEvent
    censor_signal = Signal(object)  # CensorEvent
    transcript_signal = Signal(str)  # Live ASR text / LRCLIB track info
    download_progress_signal = Signal(int, str)
    download_finished_signal = Signal(str, str)  # (model_path, error_msg)
    hotkey_signal = Signal()

    def __init__(self, app: QApplication) -> None:
        super().__init__()
        self.app = app
        self.config_manager = ConfigManager()
        self.config = self.config_manager.config

        self.profanity_filter = ProfanityFilter(
            languages=("ru", "en"),
            custom_blacklist=self.config.custom_blacklist,
            custom_whitelist=self.config.custom_whitelist,
        )

        self.engine: Optional[LookaheadAudioEngine | LoopbackAudioEngine] = None
        self._model_path: Optional[str] = None
        self._downloading_model = False
        self._pending_activate_after_download = False
        self._active_settings_dialog: Optional[SettingsDialog] = None

        self.overlay = OverlayWidget(
            initial_x=self.config.overlay_x,
            initial_y=self.config.overlay_y,
            opacity=self.config.overlay_opacity,
        )
        self.overlay.set_censor_type(self.config.censor_type)
        self.tray = TrayIcon()

        self.status_signal.connect(self._on_status_ui)
        self.censor_signal.connect(self._on_censor_ui)
        self.transcript_signal.connect(self._on_transcript_ui)
        self.download_progress_signal.connect(self.overlay.set_download_progress)
        self.download_finished_signal.connect(self._on_model_ready)
        self.hotkey_signal.connect(self.toggle_protection)

        self.overlay.toggle_requested.connect(self.toggle_protection)
        self.overlay.censor_type_toggled.connect(self.toggle_censor_type)
        self.overlay.settings_requested.connect(self.open_settings)
        self.overlay.hide_requested.connect(self.overlay.hide)
        self.overlay.position_changed.connect(self._save_overlay_position)

        self.tray.toggle_protection_requested.connect(self.toggle_protection)
        self.tray.toggle_overlay_requested.connect(self._toggle_overlay_visibility)
        self.tray.settings_requested.connect(self.open_settings)
        self.tray.quit_requested.connect(self.shutdown)

        self.hotkeys = GlobalHotkeyManager(
            self.config.hotkey,
            callback=lambda: self.hotkey_signal.emit(),
        )
        self.hotkeys.start()

        self.tray.show()
        self.overlay.show()

        if self.config.asr_engine == "vosk" or not _has_faster_whisper():
            self._ensure_vosk_model_async(activate_when_done=False)
        else:
            self.overlay.set_engine_status(
                EngineState.STOPPED,
                "Faster-Whisper готов. Нажмите для включения защиты на песнях и видео.",
            )

    def _ensure_vosk_model_async(self, activate_when_done: bool) -> None:
        if is_model_installed(self.config.language):
            path = str(ensure_model_installed(self.config.language))
            self._model_path = path
            if activate_when_done:
                self._start_or_toggle_engine(force_active=True)
            return

        if self._downloading_model:
            self._pending_activate_after_download = (
                self._pending_activate_after_download or activate_when_done
            )
            return

        self._downloading_model = True
        self._pending_activate_after_download = activate_when_done

        def _worker() -> None:
            try:
                path = ensure_model_installed(
                    self.config.language,
                    progress_callback=lambda pct, msg: self.download_progress_signal.emit(pct, msg),
                )
                self.download_finished_signal.emit(str(path), "")
            except Exception as exc:
                self.download_finished_signal.emit("", str(exc))

        threading.Thread(target=_worker, name="VoskModelDownload", daemon=True).start()

    def _on_model_ready(self, model_path: str, error_msg: str) -> None:
        self._downloading_model = False
        if error_msg:
            self.overlay.set_engine_status(EngineState.ERROR, f"Ошибка загрузки модели: {error_msg}")
            self.tray.showMessage(
                "ChildSafe Audio Censor",
                f"Не удалось скачать модель речи:\n{error_msg}",
                QSystemTrayIcon.MessageIcon.Warning,
                5000,
            )
            return

        self._model_path = model_path
        self.overlay.set_engine_status(EngineState.STOPPED, "Модель речи готова. Нажмите для включения.")
        if self._pending_activate_after_download:
            self._pending_activate_after_download = False
            self._start_or_toggle_engine(force_active=True)

    def toggle_protection(self) -> None:
        use_whisper = self.config.asr_engine == "whisper" and _has_faster_whisper()
        if not use_whisper and (not self._model_path or not is_model_installed(self.config.language)):
            self._ensure_vosk_model_async(activate_when_done=True)
            return
        self._start_or_toggle_engine(force_active=None)

    def _start_or_toggle_engine(self, force_active: Optional[bool]) -> None:
        if self.engine is not None and self.engine.is_running:
            new_state = (not self.engine.is_active) if force_active is None else force_active
            self.engine.set_active(new_state)
            return

        selected_mode = self.config.mode
        if selected_mode == "lookahead" and not self.config.input_device and find_vbcable_capture_device() is None:
            selected_mode = "fallback"
            self.tray.showMessage(
                "ChildSafe Audio Censor",
                "VB-Cable не обнаружен — запущен Быстрый режим (WASAPI Loopback). "
                "Для 100% вырезания мата ДО его звучания в песнях установите VB-Cable в Настройках.",
                QSystemTrayIcon.MessageIcon.Information,
                6000,
            )

        if selected_mode == "lookahead":
            self.engine = LookaheadAudioEngine(
                config=self.config,
                profanity_filter=self.profanity_filter,
                model_path=self._model_path,
                on_censor=lambda ev: self.censor_signal.emit(ev),
                on_status=lambda ev: self.status_signal.emit(ev),
                on_transcript=lambda txt: self.transcript_signal.emit(txt),
            )
        else:
            self.engine = LoopbackAudioEngine(
                config=self.config,
                profanity_filter=self.profanity_filter,
                model_path=self._model_path,
                on_censor=lambda ev: self.censor_signal.emit(ev),
                on_status=lambda ev: self.status_signal.emit(ev),
                on_transcript=lambda txt: self.transcript_signal.emit(txt),
            )

        try:
            self.engine.start(active=True)
        except Exception as exc:
            logger.error("Engine start failed: %s", exc)
            self.engine = None
            QMessageBox.warning(
                self.overlay,
                "Ошибка запуска аудио",
                str(exc),
            )

    def toggle_censor_type(self) -> None:
        self.config.censor_type = "mute" if self.config.censor_type == "beep" else "beep"
        self.config_manager.save(self.config)
        self.overlay.set_censor_type(self.config.censor_type)
        if self.engine is not None:
            self.engine.update_runtime_settings(self.config)

    def open_settings(self) -> None:
        dialog = SettingsDialog(self.config, parent=self.overlay)
        self._active_settings_dialog = dialog
        try:
            if dialog.exec():
                new_cfg = dialog.get_config()
                needs_restart = (
                    new_cfg.mode != self.config.mode
                    or new_cfg.asr_engine != self.config.asr_engine
                    or new_cfg.whisper_model_size != self.config.whisper_model_size
                    or new_cfg.lyrics_assist != self.config.lyrics_assist
                    or new_cfg.input_device != self.config.input_device
                    or new_cfg.output_device != self.config.output_device
                    or new_cfg.language != self.config.language
                )
                self.config = new_cfg
                self.config_manager.save(self.config)
                self.overlay.set_censor_type(self.config.censor_type)
                self.profanity_filter.update_custom_lists(
                    self.config.custom_blacklist,
                    self.config.custom_whitelist,
                )

                was_active = self.engine is not None and self.engine.is_active
                if needs_restart:
                    if self.engine is not None:
                        self.engine.stop()
                        self.engine = None
                    if self.config.asr_engine == "vosk" or not _has_faster_whisper():
                        self._model_path = None
                        self._ensure_vosk_model_async(activate_when_done=was_active)
                    elif was_active:
                        self._start_or_toggle_engine(force_active=True)
                elif self.engine is not None:
                    self.engine.update_runtime_settings(self.config)
        finally:
            self._active_settings_dialog = None

    def _save_overlay_position(self, x: int, y: int) -> None:
        self.config.overlay_x = x
        self.config.overlay_y = y
        self.config_manager.save(self.config)

    def _toggle_overlay_visibility(self) -> None:
        if self.overlay.isVisible():
            self.overlay.hide()
        else:
            self.overlay.show()
            self.overlay.raise_()

    def _on_status_ui(self, event: StatusEvent) -> None:
        self.overlay.set_engine_status(event.state, event.message)
        self.tray.set_engine_status(event.state, event.message)

    def _on_censor_ui(self, event: CensorEvent) -> None:
        self.overlay.trigger_censor_flash(event.word)
        if self._active_settings_dialog is not None:
            self._active_settings_dialog.notify_censored_word(event.word)

    def _on_transcript_ui(self, text: str) -> None:
        if self._active_settings_dialog is not None:
            self._active_settings_dialog.update_live_transcript(text)

    def shutdown(self) -> None:
        self.hotkeys.stop()
        if self.engine is not None:
            self.engine.stop()
            self.engine = None
        self.tray.hide()
        self.app.quit()


def load_stylesheet(app: QApplication) -> None:
    qss_path = get_resource_path("src/ui/styles.qss")
    if qss_path.exists():
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))


def main() -> int:
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("ChildSafe Audio Censor")
    load_stylesheet(app)

    controller = AppController(app)
    app.aboutToQuit.connect(controller.hotkeys.stop)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
