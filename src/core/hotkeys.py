"""Global hotkey listener using pynput (no admin rights required on Windows 11)."""
from __future__ import annotations

import logging
from typing import Callable

logger = logging.getLogger(__name__)


class GlobalHotkeyManager:
    """Registers a system-wide hotkey to toggle censorship on/off."""

    def __init__(self, hotkey: str, callback: Callable[[], None]) -> None:
        self.hotkey = hotkey
        self.callback = callback
        self._listener = None

    def start(self) -> bool:
        """Start listening for the configured hotkey. Returns True on success."""
        self.stop()
        try:
            from pynput import keyboard

            self._listener = keyboard.GlobalHotKeys({self.hotkey: self._on_trigger})
            self._listener.daemon = True
            self._listener.start()
            logger.info("Registered global hotkey: %s", self.hotkey)
            return True
        except Exception as exc:
            logger.warning("Failed to register global hotkey '%s': %s", self.hotkey, exc)
            self._listener = None
            return False

    def _on_trigger(self) -> None:
        try:
            self.callback()
        except Exception as exc:
            logger.exception("Error inside hotkey callback: %s", exc)

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
