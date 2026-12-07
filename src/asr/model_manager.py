"""Automatic download and caching of Vosk offline speech recognition models."""
from __future__ import annotations

import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional

from src.core.config import get_app_data_dir

logger = logging.getLogger(__name__)

VOSK_MODELS = {
    "ru": {
        "name": "vosk-model-small-ru-0.22",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip",
    },
    "en": {
        "name": "vosk-model-small-en-us-0.15",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
    },
}


def get_models_dir() -> Path:
    models_dir = get_app_data_dir() / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def get_model_path(language: str = "ru") -> Path:
    info = VOSK_MODELS.get(language, VOSK_MODELS["ru"])
    return get_models_dir() / info["name"]


def is_model_installed(language: str = "ru") -> bool:
    model_dir = get_model_path(language)
    return model_dir.exists() and (model_dir / "conf").exists()


def ensure_model_installed(
    language: str = "ru",
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Path:
    """Download and extract the requested Vosk model if it is not already cached locally."""
    info = VOSK_MODELS.get(language, VOSK_MODELS["ru"])
    target_dir = get_model_path(language)
    if is_model_installed(language):
        if progress_callback:
            progress_callback(100, f"Модель {info['name']} готова")
        return target_dir

    models_dir = get_models_dir()
    zip_path = models_dir / f"{info['name']}.zip"
    url = info["url"]

    logger.info("Downloading Vosk model from %s", url)
    if progress_callback:
        progress_callback(0, f"Скачивание модели {info['name']}...")

    def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
        if progress_callback and total_size > 0:
            pct = min(90, int((block_num * block_size * 90) / total_size))
            progress_callback(pct, f"Скачивание {info['name']}: {pct}%")

    try:
        urllib.request.urlretrieve(url, str(zip_path), reporthook=_reporthook)
        if progress_callback:
            progress_callback(92, f"Распаковка {info['name']}...")

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(models_dir)

        if not is_model_installed(language):
            raise RuntimeError(f"Распакованная модель {info['name']} повреждена.")

        if progress_callback:
            progress_callback(100, f"Модель {info['name']} установлена")
        return target_dir
    except Exception:
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        raise
    finally:
        if zip_path.exists():
            try:
                zip_path.unlink()
            except OSError:
                pass
