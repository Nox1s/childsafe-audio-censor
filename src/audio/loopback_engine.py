"""Fallback audio censorship engine (WASAPI Loopback + Windows Volume Ducking + Beep)."""
from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

from src.asr.vosk_worker import VoskWorker
from src.audio.dsp import VoicePreprocessor, apply_censor_with_crossfade
from src.core.config import AppConfig
from src.core.events import CensorEvent, EngineState, StatusEvent
from src.filter.profanity_filter import ProfanityFilter

logger = logging.getLogger(__name__)


class _SystemVolumeDucker:
    """Temporarily lowers Windows master volume using pycaw during a censor event."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._saved_volume: Optional[float] = None
        self._restore_timer: Optional[threading.Timer] = None
        self._endpoint = None
        self._init_pycaw()

    def _init_pycaw(self) -> None:
        if sys.platform != "win32":
            return
        try:
            from ctypes import POINTER, cast
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            self._endpoint = cast(interface, POINTER(IAudioEndpointVolume))
        except Exception as exc:
            logger.warning("pycaw volume control unavailable: %s", exc)
            self._endpoint = None

    def duck(self, target_level: float, duration_ms: int) -> None:
        if self._endpoint is None:
            return
        with self._lock:
            try:
                if self._saved_volume is None:
                    self._saved_volume = float(self._endpoint.GetMasterVolumeLevelScalar())
                ducks_to = min(self._saved_volume, max(0.0, float(target_level)))
                self._endpoint.SetMasterVolumeLevelScalar(ducks_to, None)

                if self._restore_timer is not None:
                    self._restore_timer.cancel()
                self._restore_timer = threading.Timer(duration_ms / 1000.0, self.restore)
                self._restore_timer.daemon = True
                self._restore_timer.start()
            except Exception as exc:
                logger.debug("Volume ducking error: %s", exc)

    def restore(self) -> None:
        with self._lock:
            if self._restore_timer is not None:
                self._restore_timer.cancel()
                self._restore_timer = None
            if self._endpoint is not None and self._saved_volume is not None:
                try:
                    self._endpoint.SetMasterVolumeLevelScalar(self._saved_volume, None)
                except Exception:
                    pass
                self._saved_volume = None


class LoopbackAudioEngine:
    """
    Zero-driver fallback engine for Windows 11.
    Captures desktop audio via PyAudioWPatch WASAPI Loopback, detects profanity via Vosk,
    instantly ducks system volume, and plays a censor beep.
    """

    def __init__(
        self,
        config: AppConfig,
        profanity_filter: ProfanityFilter,
        model_path: str,
        on_censor: Optional[Callable[[CensorEvent], None]] = None,
        on_status: Optional[Callable[[StatusEvent], None]] = None,
    ) -> None:
        self.config = config
        self.profanity_filter = profanity_filter
        self.model_path = model_path
        self.on_censor = on_censor
        self.on_status = on_status

        self._running = False
        self._active = threading.Event()
        self._stop_event = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None
        self._asr_queue: queue.Queue = queue.Queue(maxsize=64)
        self._asr_worker: Optional[VoskWorker] = None
        self._ducker = _SystemVolumeDucker()
        self._preprocessor: Optional[VoicePreprocessor] = None
        self._last_beep_time = 0.0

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
        if self._preprocessor is not None:
            self._preprocessor.music_mode = config.music_mode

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
            chunk_frames = 1024

            self._preprocessor = VoicePreprocessor(
                input_sample_rate=sample_rate,
                target_sample_rate=16000,
                music_mode=self.config.music_mode,
            )
            self._asr_queue = queue.Queue(maxsize=64)
            self._asr_worker = VoskWorker(
                model_path=self.model_path,
                audio_queue=self._asr_queue,
                profanity_filter=self.profanity_filter,
                source_sample_rate=sample_rate,
                padding_before_ms=0,
                padding_after_ms=0,
                on_profanity=self._handle_profanity,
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
                raw = stream.read(chunk_frames, exception_on_overflow=False)
                if not self._active.is_set():
                    continue
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if channels > 1:
                    samples = samples.reshape(-1, channels)
                pcm16 = self._preprocessor.process(samples)
                start_f = frame_counter
                frame_counter += chunk_frames
                try:
                    self._asr_queue.put_nowait((pcm16, start_f, frame_counter))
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
        self._ducker.duck(self.config.ducking_level, duration_ms)

        if self.config.censor_type == "beep":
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
                volume=self.config.beep_volume,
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
