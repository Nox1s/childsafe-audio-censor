"""Configuration manager persisting user settings in %APPDATA%\\ChildSafeAudio."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List


def get_resource_path(relative_path: str) -> Path:
    """Resolve resource path both in development and inside a PyInstaller bundle."""
    base_path = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
    return base_path / relative_path


def get_app_data_dir() -> Path:
    """Return platform-appropriate user data directory."""
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg) if xdg else Path.home() / ".config"
    app_dir = base / "ChildSafeAudio"
    app_dir.mkdir(parents=True, exist_ok=True)
    return app_dir


@dataclass
class AppConfig:
    mode: str = "lookahead"  # "lookahead" | "fallback"
    asr_engine: str = "whisper"  # "whisper" | "vosk"
    whisper_model_size: str = "auto"  # "auto" | "base" | "small" | "tiny"
    lyrics_assist: bool = True
    censor_type: str = "beep"  # "beep" | "mute"
    delay_sec: float = 2.4
    padding_before_ms: int = 150
    padding_after_ms: int = 220
    beep_freq_hz: int = 1000
    beep_volume: float = 0.45
    ducking_level: float = 0.0
    ducking_duration_ms: int = 700
    music_mode: bool = True
    language: str = "ru"  # "ru" | "en"
    input_device: str = ""
    output_device: str = ""
    hotkey: str = "<ctrl>+<shift>+m"
    overlay_x: int = 40
    overlay_y: int = 40
    overlay_opacity: float = 0.92
    custom_blacklist: List[str] = field(default_factory=list)
    custom_whitelist: List[str] = field(default_factory=list)

    def clamp(self) -> None:
        """Ensure numeric configuration values stay within safe bounds."""
        self.delay_sec = max(0.8, min(4.5, float(self.delay_sec)))
        self.padding_before_ms = max(0, min(600, int(self.padding_before_ms)))
        self.padding_after_ms = max(0, min(600, int(self.padding_after_ms)))
        self.beep_freq_hz = max(300, min(3000, int(self.beep_freq_hz)))
        self.beep_volume = max(0.05, min(1.0, float(self.beep_volume)))
        self.ducking_level = max(0.0, min(0.5, float(self.ducking_level)))
        self.ducking_duration_ms = max(200, min(2500, int(self.ducking_duration_ms)))
        self.overlay_opacity = max(0.4, min(1.0, float(self.overlay_opacity)))
        if self.mode not in ("lookahead", "fallback"):
            self.mode = "lookahead"
        if self.asr_engine not in ("whisper", "vosk"):
            self.asr_engine = "whisper"
        if self.whisper_model_size not in ("auto", "tiny", "base", "small"):
            self.whisper_model_size = "auto"
        if self.censor_type not in ("beep", "mute"):
            self.censor_type = "beep"
        if self.language not in ("ru", "en"):
            self.language = "ru"


class ConfigManager:
    """Loads and saves AppConfig JSON."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = config_path or (get_app_data_dir() / "config.json")
        self.config = self.load()

    def load(self) -> AppConfig:
        data: dict = {}
        default_file = get_resource_path("config/default_config.json")
        if default_file.exists():
            try:
                data.update(json.loads(default_file.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                pass

        if self.config_path.exists():
            try:
                user_data = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(user_data, dict):
                    data.update(user_data)
            except (OSError, json.JSONDecodeError):
                pass

        valid_fields = set(AppConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        cfg = AppConfig(**filtered)
        cfg.clamp()
        return cfg

    def save(self, config: AppConfig | None = None) -> None:
        if config is not None:
            self.config = config
        self.config.clamp()
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            json.dumps(asdict(self.config), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
