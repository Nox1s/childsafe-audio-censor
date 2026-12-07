"""Streaming Vosk ASR worker running in a dedicated background thread."""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
from typing import Callable, Optional

from src.core.events import CensorEvent
from src.filter.profanity_filter import ProfanityFilter

logger = logging.getLogger(__name__)


class VoskWorker:
    """
    Consumes 16kHz int16 mono PCM chunks along with their source stream frame bounds
    and invokes `on_profanity` whenever a profane word is detected in Partial or Final results.
    """

    ASR_SAMPLE_RATE = 16000

    def __init__(
        self,
        model_path: str,
        audio_queue: queue.Queue,
        profanity_filter: ProfanityFilter,
        source_sample_rate: int = 48000,
        padding_before_ms: int = 140,
        padding_after_ms: int = 180,
        on_profanity: Optional[Callable[[CensorEvent], None]] = None,
    ) -> None:
        self.model_path = model_path
        self.audio_queue = audio_queue
        self.profanity_filter = profanity_filter
        self.source_sample_rate = int(source_sample_rate)
        self.padding_before_frames = int(round(self.source_sample_rate * (padding_before_ms / 1000.0)))
        self.padding_after_frames = int(round(self.source_sample_rate * (padding_after_ms / 1000.0)))
        self.on_profanity = on_profanity

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_partial_word: str = ""
        self._last_partial_time: float = 0.0
        self._fed_16k_samples: int = 0

    def start(self) -> None:
        self._stop_event.clear()
        self._fed_16k_samples = 0
        self._thread = threading.Thread(target=self._run, name="VoskASRWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        try:
            from vosk import KaldiRecognizer, Model, SetLogLevel

            SetLogLevel(-1)
            model = Model(self.model_path)
            recognizer = KaldiRecognizer(model, self.ASR_SAMPLE_RATE)
            recognizer.SetWords(True)
        except Exception as exc:
            logger.exception("Failed to initialize Vosk model at %s: %s", self.model_path, exc)
            return

        logger.info("VoskWorker started with model: %s", self.model_path)

        while not self._stop_event.is_set():
            try:
                pcm16, _chunk_start_frame, chunk_end_frame = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if not pcm16:
                continue

            try:
                self._fed_16k_samples += len(pcm16) // 2
                fed_total_sec = self._fed_16k_samples / float(self.ASR_SAMPLE_RATE)

                is_final = recognizer.AcceptWaveform(pcm16)
                if is_final:
                    result = json.loads(recognizer.Result())
                    self._process_final(result, chunk_end_frame, fed_total_sec)
                    self._last_partial_word = ""
                else:
                    partial = json.loads(recognizer.PartialResult())
                    self._process_partial(partial, chunk_end_frame)
            except Exception as exc:
                logger.debug("Vosk recognition step error: %s", exc)

    def _process_partial(self, partial: dict, current_frame: int) -> None:
        text = str(partial.get("partial", "")).strip()
        if not text:
            return
        words = text.split()
        if not words:
            return

        # Inspect last 2 words in partial hypothesis for fast reaction
        for token in words[-2:]:
            if not self.profanity_filter.is_profane(token):
                continue

            now = time.monotonic()
            if token == self._last_partial_word and (now - self._last_partial_time) < 0.7:
                continue

            self._last_partial_word = token
            self._last_partial_time = now

            # Estimate word window ending at current_frame (~550ms back + padding)
            est_start = max(
                0,
                current_frame - int(0.55 * self.source_sample_rate) - self.padding_before_frames,
            )
            est_end = current_frame + self.padding_after_frames

            if self.on_profanity is not None:
                self.on_profanity(
                    CensorEvent(
                        word=token,
                        start_frame=est_start,
                        end_frame=est_end,
                        is_partial=True,
                    )
                )

    def _process_final(self, result: dict, current_frame: int, fed_total_sec: float) -> None:
        word_items = result.get("result", [])
        if not word_items:
            return

        for item in self.profanity_filter.find_profanity_in_vosk_words(word_items):
            start_sec = float(item.get("start", 0.0))
            end_sec = float(item.get("end", start_sec + 0.35))

            # Map Vosk cumulative audio seconds relative to fed_total_sec -> immune to pause/resume drift
            ago_start_sec = max(0.0, fed_total_sec - start_sec)
            ago_end_sec = max(0.0, fed_total_sec - end_sec)

            start_frame = max(
                0,
                current_frame - int(round(ago_start_sec * self.source_sample_rate)) - self.padding_before_frames,
            )
            end_frame = (
                current_frame - int(round(ago_end_sec * self.source_sample_rate)) + self.padding_after_frames
            )

            if end_frame <= start_frame or end_frame < current_frame - int(4.5 * self.source_sample_rate):
                continue

            if self.on_profanity is not None:
                self.on_profanity(
                    CensorEvent(
                        word=str(item.get("word", "")),
                        start_frame=start_frame,
                        end_frame=end_frame,
                        is_partial=False,
                    )
                )
