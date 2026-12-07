"""Fallback audio censorship engine (WASAPI Loopback + Per-App Volume Ducking + Loud Beep)."""
from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from typing import Callable, Dict, Optional, Union

import numpy as np
import sounddevice as sd

from src.asr.vosk_worker import VoskWorker
from src.asr.whisper_worker import WhisperWorker
from src.audio.dsp import apply_censor_with_crossfade
from src.audio.lookahead_engine import build_asr_worker
from src.core.config import AppConfig
from src.core.events import CensorEvent, EngineState, StatusEvent
from src.filter.profanity_filter import ProfanityFilter

logger = logging.getLogger(__name__)


class _AppSessionDucker:
    """
    Ducks ONLY other applications' Windows audio sessions (browsers, music players, games)
    via WASAPI AudioSessionManager (`ISimpleAudioVolume`), keeping Windows Master Volume
    and our own process's 1000 Hz censor beep at 100% full clarity.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._own_pid = os.getpid()
        self._saved_sessions: Dict[str, float] = {}
        self._restore_timer: Optional[threading.Timer] = None

    def duck(self, target_level: float, duration_ms: int) -> None:
        if sys.platform != "win32":
            return
        with self._lock:
            self._apply_duck_locked(float(target_level))
            if self._restore_timer is not None:
                self._restore_timer.cancel()
            self._restore_timer = threading.Timer(duration_ms / 1000.0, self.restore)
            self._restore_timer.daemon = True
            self._restore_timer.start()

    def _apply_duck_locked(self, target_level: float) -> None:
        try:
            import comtypes
            from pycaw.pycaw import AudioUtilities

            comtypes.CoInitialize()
            try:
                sessions = AudioUtilities.GetAllSessions()
                for session in sessions:
                    proc = session.Process
                    if proc is not None and proc.pid == self._own_pid:
                        continue
                    vol = session.SimpleAudioVolume
                    if vol is None:
                        continue
                    sid = str(getattr(session, "Identifier", "") or id(session))
                    current = float(vol.GetMasterVolume())
                    if sid not in self._saved_sessions:
                        self._saved_sessions[sid] = current
                    vol.SetMasterVolume(min(current, max(0.0, target_level)), None)
            finally:
                comtypes.CoUninitialize()
        except Exception as exc:
            logger.debug("Per-app session ducking error: %s", exc)

    def restore(self) -> None:
        if sys.platform != "win32":
            return
        with self._lock:
            if self._restore_timer is not None:
                self._restore_timer.cancel()
                self._restore_timer = None
            if not self._saved_sessions:
                return
            saved_copy = dict(self._saved_sessions)
            self._saved_sessions.clear()

            try:
                import comtypes
                from pycaw.pycaw import AudioUtilities

                comtypes.CoInitialize()
                try:
                    for session in AudioUtilities.GetAllSessions():
                        proc = session.Process
                        if proc is not None and proc.pid == self._own_pid:
                            continue
                        sid = str(getattr(session, "Identifier", "") or "")
                        if sid in saved_copy and session.SimpleAudioVolume is not None:
                            session.SimpleAudioVolume.SetMasterVolume(saved_copy[sid], None)
                finally:
                    comtypes.CoUninitialize()
            except Exception as exc:
                logger.debug("Session volume restore error: %s", exc)


class LoopbackAudioEngine:
    """
    Zero-driver fallback engine for Windows 11.
    Captures desktop audio via PyAudioWPatch WASAPI Loopback, detects profanity via Faster-Whisper/Vosk,
    instantly mutes other apps' audio sessions, and plays a clean audible censor beep.
    """

    def __init__(
        self,
        config: AppConfig,
        profanity_filter: ProfanityFilter,
        model_path: Optional[str] = None,
        on_censor: Optional[Callable[[CensorEvent], None]] = None,
        on_status: Optional[Callable[[StatusEvent], None]] = None,
        on_transcript: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config
        self.profanity_filter = profanity_filter
        self.model_path = model_path
        self.on_censor = on_censor
        self.on_status = on_status
        self.on_transcript = on_transcript

        self._running = False
        self._active = threading.Event()
        self._stop_event = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None
        self._asr_queue: queue.Queue = queue.Queue(maxsize=128)
        self._asr_worker: Optional[Union[WhisperWorker, VoskWorker]] = None
        self._ducker = _AppSessionDucker()
        self._last_beep_time = 0.0
        self._ignore_capture_until = 0.0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_active(self) -> bool:
        return self._active.is_set()

    def set_active(self, enabled: bool) -> None:
        if enabled:
            self._active.set()
            self._emit_status(EngineState.RUNNING, "Защита активна (Быстрый режим)")
        else:
            self._active.clear()
            self._ducker.restore()
            self._emit_status(EngineState.PAUSED, "Защита на паузе")

    def update_runtime_settings(self, config: AppConfig) -> None:
        self.config = config
        if self._asr_worker is not None:
            self._asr_worker.set_music_mode(config.music_mode)

    def start(self, active: bool = True) -> None:
        if self._running:
            return
        self._emit_status(EngineState.STARTING, "Запуск быстрого режима (WASAPI Loopback)...")

        if sys.platform != "win32":
            msg = "WASAPI Loopback доступен только на Windows 11."
            self._emit_status(EngineState.ERROR, msg)
            raise RuntimeError(msg)

        try:
            import pyaudiowpatch as pyaudio
        except ImportError as exc:
            msg = "Библиотека PyAudioWPatch не установлена. Выполните: pip install PyAudioWPatch"
            self._emit_status(EngineState.ERROR, msg)
            raise RuntimeError(msg) from exc

        self._stop_event.clear()
        if active:
            self._active.set()
        else:
            self._active.clear()

        self._running = True
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            args=(pyaudio,),
            name="WASAPILoopbackCapture",
            daemon=True,
        )
        self._capture_thread.start()

    def _capture_loop(self, pyaudio_mod) -> None:
        p = pyaudio_mod.PyAudio()
        stream = None
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio_mod.paWASAPI)
            default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            if not default_speakers.get("isLoopbackDevice", False):
                loopback = None
                for dev in p.get_loopback_device_info_generator():
                    if default_speakers["name"] in dev["name"]:
                        loopback = dev
                        break
                if loopback is None:
                    raise RuntimeError("Не найдено WASAPI Loopback устройство для текущих динамиков.")
                default_speakers = loopback

            sample_rate = int(default_speakers["defaultSampleRate"])
            channels = int(default_speakers["maxInputChannels"])
            chunk_frames = 2048

            self._asr_queue = queue.Queue(maxsize=128)
            self._asr_worker = build_asr_worker(
                config=self.config,
                audio_queue=self._asr_queue,
                profanity_filter=self.profanity_filter,
                vosk_model_path=self.model_path,
                source_sample_rate=sample_rate,
                padding_before_ms=0,
                padding_after_ms=0,
                on_profanity=self._handle_profanity,
                on_transcript=self.on_transcript,
            )
            self._asr_worker.start()

            stream = p.open(
                format=pyaudio_mod.paInt16,
                channels=channels,
                rate=sample_rate,
                frames_per_buffer=chunk_frames,
                input=True,
                input_device_index=default_speakers["index"],
            )

            self._emit_status(
                EngineState.RUNNING if self._active.is_set() else EngineState.PAUSED,
                f"Быстрый режим: {default_speakers['name']}",
            )

            frame_counter = 0
            while not self._stop_event.is_set():
                if stream.get_read_available() < chunk_frames:
                    time.sleep(0.01)
                    continue
                raw = stream.read(chunk_frames, exception_on_overflow=False)
                frame_counter += chunk_frames
                if not self._active.is_set():
                    continue
                if time.monotonic() < self._ignore_capture_until:
                    continue

                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if channels > 1:
                    samples = samples.reshape(-1, channels)
                try:
                    self._asr_queue.put_nowait((samples, frame_counter - chunk_frames, frame_counter))
                except queue.Full:
                    pass
        except Exception as exc:
            logger.exception("Loopback capture error: %s", exc)
            self._emit_status(EngineState.ERROR, f"Ошибка WASAPI Loopback: {exc}")
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            p.terminate()
            self._ducker.restore()
            self._running = False

    def _handle_profanity(self, event: CensorEvent) -> None:
        if not self._active.is_set():
            return

        now = time.monotonic()
        if now - self._last_beep_time < 0.35:
            return
        self._last_beep_time = now

        duration_ms = self.config.ducking_duration_ms
        duck_to = 0.0 if self.config.censor_type == "mute" else min(0.02, self.config.ducking_level)
        self._ducker.duck(duck_to, duration_ms)

        if self.config.censor_type == "beep":
            self._ignore_capture_until = now + (duration_ms / 1000.0) + 0.12
            threading.Thread(
                target=self._play_beep_async,
                args=(duration_ms,),
                daemon=True,
            ).start()

        if self.on_censor is not None:
            self.on_censor(event)

    def _play_beep_async(self, duration_ms: int) -> None:
        try:
            sr = 48000
            frames = int(sr * (duration_ms / 1000.0))
            silent = np.zeros((frames, 2), dtype=np.float32)
            beep, _ = apply_censor_with_crossfade(
                silent,
                mode="beep",
                sample_rate=sr,
                freq_hz=self.config.beep_freq_hz,
                volume=max(0.45, self.config.beep_volume),
                fade_ms=15.0,
            )
            sd.play(beep, samplerate=sr, blocking=False)
        except Exception as exc:
            logger.debug("Fallback beep playback error: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()
        self._active.clear()
        if self._asr_worker is not None:
            self._asr_worker.stop()
            self._asr_worker = None
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2.0)
        self._ducker.restore()
        self._running = False
        self._emit_status(EngineState.STOPPED, "Остановлено")

    def _emit_status(self, state: EngineState, message: str) -> None:
        if self.on_status is not None:
            self.on_status(StatusEvent(state=state, message=message, mode="fallback"))
