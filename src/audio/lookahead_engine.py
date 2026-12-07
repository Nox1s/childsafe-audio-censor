"""Lookahead audio censorship engine (VB-Cable -> RingBuffer -> Speakers) supporting Faster-Whisper & Vosk."""
from __future__ import annotations

import logging
import queue
import threading
from typing import Callable, Optional, Union

import numpy as np
import sounddevice as sd

from src.asr.vosk_worker import VoskWorker
from src.asr.whisper_worker import WhisperWorker
from src.audio.devices import (
    find_default_speakers_excluding_vbcable,
    find_device_by_name,
    find_vbcable_capture_device,
)
from src.audio.ring_buffer import LookaheadRingBuffer
from src.core.config import AppConfig
from src.core.events import CensorEvent, EngineState, StatusEvent
from src.filter.profanity_filter import ProfanityFilter

logger = logging.getLogger(__name__)


def build_asr_worker(
    config: AppConfig,
    audio_queue: queue.Queue,
    profanity_filter: ProfanityFilter,
    vosk_model_path: Optional[str],
    source_sample_rate: int,
    padding_before_ms: int,
    padding_after_ms: int,
    on_profanity: Callable[[CensorEvent], None],
    on_transcript: Optional[Callable[[str], None]],
) -> Union[WhisperWorker, VoskWorker]:
    """Create Faster-Whisper worker (preferred for songs) or fallback to VoskWorker."""
    if config.asr_engine == "whisper":
        try:
            import faster_whisper  # noqa: F401

            return WhisperWorker(
                audio_queue=audio_queue,
                profanity_filter=profanity_filter,
                language=config.language,
                model_size=config.whisper_model_size,
                lyrics_assist=config.lyrics_assist,
                source_sample_rate=source_sample_rate,
                music_mode=config.music_mode,
                padding_before_ms=padding_before_ms,
                padding_after_ms=padding_after_ms,
                on_profanity=on_profanity,
                on_transcript=on_transcript,
            )
        except ImportError:
            logger.warning("faster-whisper not installed; falling back to VoskWorker")

    if not vosk_model_path:
        raise RuntimeError("Не установлен пакет faster-whisper и не указана модель Vosk.")

    return VoskWorker(
        model_path=vosk_model_path,
        audio_queue=audio_queue,
        profanity_filter=profanity_filter,
        source_sample_rate=source_sample_rate,
        music_mode=config.music_mode,
        padding_before_ms=padding_before_ms,
        padding_after_ms=padding_after_ms,
        on_profanity=on_profanity,
        on_transcript=on_transcript,
    )


class LookaheadAudioEngine:
    """
    Captures system audio from VB-Cable Output, delays playback via LookaheadRingBuffer,
    runs Faster-Whisper (or Vosk) on a spectral vocal-isolated stream, and replaces profane segments before output.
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

        self._sample_rate = 48000
        self._channels = 2
        self._blocksize = 2048

        self._ring_buffer: Optional[LookaheadRingBuffer] = None
        self._asr_queue: queue.Queue = queue.Queue(maxsize=128)
        self._asr_worker: Optional[Union[WhisperWorker, VoskWorker]] = None

        self._input_stream: Optional[sd.InputStream] = None
        self._output_stream: Optional[sd.OutputStream] = None
        self._active = threading.Event()
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_active(self) -> bool:
        return self._active.is_set()

    def set_active(self, enabled: bool) -> None:
        if enabled:
            self._active.set()
            self._emit_status(EngineState.RUNNING, "Защита активна (Точный режим)")
        else:
            self._active.clear()
            self._emit_status(EngineState.PAUSED, "Защита на паузе (Байпас)")

    def update_runtime_settings(self, config: AppConfig) -> None:
        self.config = config
        if self._ring_buffer is not None:
            self._ring_buffer.censor_mode = config.censor_type
            self._ring_buffer.beep_freq_hz = config.beep_freq_hz
            self._ring_buffer.beep_volume = config.beep_volume
            self._ring_buffer.set_delay(config.delay_sec)
        if self._asr_worker is not None:
            self._asr_worker.set_music_mode(config.music_mode)

    def start(self, active: bool = True) -> None:
        if self._running:
            return
        self._emit_status(EngineState.STARTING, "Запуск точного режима (VB-Cable)...")

        in_dev = (
            find_device_by_name(self.config.input_device, is_input=True)
            or find_vbcable_capture_device()
        )
        out_dev = (
            find_device_by_name(self.config.output_device, is_input=False)
            or find_default_speakers_excluding_vbcable()
        )

        if in_dev is None:
            msg = "Не найдено устройство захвата VB-Cable (CABLE Output). Установите VB-Cable или переключитесь на Быстрый режим."
            self._emit_status(EngineState.ERROR, msg)
            raise RuntimeError(msg)

        if out_dev is None:
            msg = "Не найдено устройство вывода звука (колонки/наушники)."
            self._emit_status(EngineState.ERROR, msg)
            raise RuntimeError(msg)

        self._sample_rate = int(out_dev.default_samplerate) or int(in_dev.default_samplerate) or 48000
        self._channels = min(2, in_dev.max_input_channels, out_dev.max_output_channels)

        self._ring_buffer = LookaheadRingBuffer(
            sample_rate=self._sample_rate,
            channels=self._channels,
            delay_sec=self.config.delay_sec,
            max_buffer_sec=10.0,
        )
        self._ring_buffer.censor_mode = self.config.censor_type
        self._ring_buffer.beep_freq_hz = self.config.beep_freq_hz
        self._ring_buffer.beep_volume = self.config.beep_volume

        self._asr_queue = queue.Queue(maxsize=128)
        self._asr_worker = build_asr_worker(
            config=self.config,
            audio_queue=self._asr_queue,
            profanity_filter=self.profanity_filter,
            vosk_model_path=self.model_path,
            source_sample_rate=self._sample_rate,
            padding_before_ms=self.config.padding_before_ms,
            padding_after_ms=self.config.padding_after_ms,
            on_profanity=self._handle_profanity,
            on_transcript=self.on_transcript,
        )
        self._asr_worker.start()

        if active:
            self._active.set()
        else:
            self._active.clear()

        try:
            self._input_stream = sd.InputStream(
                device=in_dev.index,
                samplerate=self._sample_rate,
                channels=self._channels,
                dtype="float32",
                blocksize=self._blocksize,
                latency="high",
                callback=self._input_callback,
            )
            self._output_stream = sd.OutputStream(
                device=out_dev.index,
                samplerate=self._sample_rate,
                channels=self._channels,
                dtype="float32",
                blocksize=self._blocksize,
                latency="high",
                callback=self._output_callback,
            )
            self._input_stream.start()
            self._output_stream.start()
        except Exception as exc:
            self.stop()
            msg = f"Ошибка открытия аудиопотока: {exc}"
            self._emit_status(EngineState.ERROR, msg)
            raise RuntimeError(msg) from exc

        self._running = True
        if active:
            self._emit_status(EngineState.RUNNING, f"Точный режим: {in_dev.name} → {out_dev.name}")
        else:
            self._emit_status(EngineState.PAUSED, "Защита на паузе (Байпас)")

    def _input_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if self._ring_buffer is None:
            return

        start_frame, end_frame = self._ring_buffer.write(indata)

        if self._active.is_set():
            try:
                self._asr_queue.put_nowait((indata.copy(), start_frame, end_frame))
            except queue.Full:
                pass

    def _output_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        if self._ring_buffer is None:
            outdata.fill(0.0)
            return

        chunk = self._ring_buffer.read(frames, bypass=not self._active.is_set())
        outdata[:] = chunk

    def _handle_profanity(self, event: CensorEvent) -> None:
        if self._ring_buffer is not None and self._active.is_set():
            self._ring_buffer.mark_censor_range(event.start_frame, event.end_frame)
        if self.on_censor is not None:
            self.on_censor(event)

    def stop(self) -> None:
        self._running = False
        self._active.clear()

        for stream_attr in ("_input_stream", "_output_stream"):
            stream = getattr(self, stream_attr, None)
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
                setattr(self, stream_attr, None)

        if self._asr_worker is not None:
            self._asr_worker.stop()
            self._asr_worker = None

        self._emit_status(EngineState.STOPPED, "Остановлено")

    def _emit_status(self, state: EngineState, message: str) -> None:
        if self.on_status is not None:
            self.on_status(StatusEvent(state=state, message=message, mode="lookahead"))
