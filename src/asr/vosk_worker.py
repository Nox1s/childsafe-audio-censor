"""Streaming Vosk ASR worker with partial word timestamps and continuous-music lattice reset."""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np

from src.audio.dsp import VoicePreprocessor
from src.core.events import CensorEvent
from src.filter.profanity_filter import ProfanityFilter, normalize_word

logger = logging.getLogger(__name__)


class VoskWorker:
    """
    Runs DSP preprocessing + Vosk speech recognition in a dedicated background thread
    (keeping realtime audio callbacks 100% free of heavy math).
    Supports `SetPartialWords(True)` so profanity inside continuous non-stop songs
    is detected with exact word timestamps without waiting for silence.
    """

    ASR_SAMPLE_RATE = 16000
    MAX_CONTINUOUS_SEC = 9.0

    def __init__(
        self,
        model_path: str,
        audio_queue: queue.Queue,
        profanity_filter: ProfanityFilter,
        source_sample_rate: int = 48000,
        music_mode: bool = True,
        padding_before_ms: int = 140,
        padding_after_ms: int = 200,
        on_profanity: Optional[Callable[[CensorEvent], None]] = None,
        on_transcript: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.model_path = model_path
        self.audio_queue = audio_queue
        self.profanity_filter = profanity_filter
        self.source_sample_rate = int(source_sample_rate)
        self.padding_before_frames = int(round(self.source_sample_rate * (padding_before_ms / 1000.0)))
        self.padding_after_frames = int(round(self.source_sample_rate * (padding_after_ms / 1000.0)))
        self.on_profanity = on_profanity
        self.on_transcript = on_transcript

        self.preprocessor = VoicePreprocessor(
            input_sample_rate=self.source_sample_rate,
            target_sample_rate=self.ASR_SAMPLE_RATE,
            music_mode=music_mode,
        )

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._fed_16k_samples: int = 0
        self._utterance_16k_samples: int = 0
        self._seen_word_slots: dict[tuple[str, int], int] = {}
        self._last_partial_word: str = ""
        self._last_partial_time: float = 0.0
        self._last_transcript_emit: float = 0.0

    def set_music_mode(self, enabled: bool) -> None:
        self.preprocessor.music_mode = enabled

    def start(self) -> None:
        self._stop_event.clear()
        self._fed_16k_samples = 0
        self._utterance_16k_samples = 0
        self._seen_word_slots.clear()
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
            try:
                recognizer.SetPartialWords(True)
            except Exception:
                pass
        except Exception as exc:
            logger.exception("Failed to initialize Vosk model at %s: %s", self.model_path, exc)
            return

        logger.info("VoskWorker started with model: %s", self.model_path)

        while not self._stop_event.is_set():
            try:
                item, _chunk_start_frame, chunk_end_frame = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                if isinstance(item, np.ndarray):
                    pcm16 = self.preprocessor.process(item)
                else:
                    pcm16 = bytes(item)

                if not pcm16:
                    continue

                num_16k = len(pcm16) // 2
                self._fed_16k_samples += num_16k
                self._utterance_16k_samples += num_16k
                fed_total_sec = self._fed_16k_samples / float(self.ASR_SAMPLE_RATE)

                is_final = recognizer.AcceptWaveform(pcm16)
                if is_final:
                    result = json.loads(recognizer.Result())
                    self._process_word_items(
                        result.get("result", []),
                        chunk_end_frame,
                        fed_total_sec,
                        is_partial=False,
                    )
                    txt = str(result.get("text", "")).strip()
                    if txt:
                        self._emit_transcript(txt)
                    self._utterance_16k_samples = 0
                    self._last_partial_word = ""
                    self._prune_slots(chunk_end_frame)
                else:
                    partial = json.loads(recognizer.PartialResult())
                    self._process_partial(partial, chunk_end_frame, fed_total_sec)

                    # Prevent Kaldi lattice bloat during non-stop songs without silence
                    if self._utterance_16k_samples >= int(self.MAX_CONTINUOUS_SEC * self.ASR_SAMPLE_RATE):
                        flushed = json.loads(recognizer.FinalResult())
                        self._process_word_items(
                            flushed.get("result", []),
                            chunk_end_frame,
                            fed_total_sec,
                            is_partial=False,
                        )
                        self._utterance_16k_samples = 0
                        self._prune_slots(chunk_end_frame)
            except Exception as exc:
                logger.debug("Vosk recognition step error: %s", exc)

    def _emit_transcript(self, text: str, *, throttle: bool = False) -> None:
        if self.on_transcript is None or not text:
            return
        now = time.monotonic()
        if throttle and (now - self._last_transcript_emit) < 0.25:
            return
        self._last_transcript_emit = now
        self.on_transcript(text)

    def _prune_slots(self, current_frame: int) -> None:
        cutoff = current_frame - int(8.0 * self.source_sample_rate)
        self._seen_word_slots = {
            k: end_f for k, end_f in self._seen_word_slots.items() if end_f > cutoff
        }

    def _process_partial(self, partial: dict, current_frame: int, fed_total_sec: float) -> None:
        text = str(partial.get("partial", "")).strip()
        if text:
            self._emit_transcript(text, throttle=True)

        partial_words = partial.get("partial_result")
        if isinstance(partial_words, list) and partial_words:
            self._process_word_items(partial_words, current_frame, fed_total_sec, is_partial=True)
            return

        if not text:
            return
        words = text.split()
        for token in words[-4:]:
            if not self.profanity_filter.is_profane(token):
                continue

            now = time.monotonic()
            if token == self._last_partial_word and (now - self._last_partial_time) < 0.65:
                continue

            self._last_partial_word = token
            self._last_partial_time = now

            est_start = max(
                0,
                current_frame - int(0.6 * self.source_sample_rate) - self.padding_before_frames,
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

    def _process_word_items(
        self,
        word_items: list,
        current_frame: int,
        fed_total_sec: float,
        *,
        is_partial: bool,
    ) -> None:
        if not word_items:
            return

        for item in self.profanity_filter.find_profanity_in_vosk_words(word_items):
            raw_word = str(item.get("word", ""))
            start_sec = float(item.get("start", 0.0))
            end_sec = float(item.get("end", start_sec + 0.35))

            ago_start_sec = max(0.0, fed_total_sec - start_sec)
            ago_end_sec = max(0.0, fed_total_sec - end_sec)

            start_frame = max(
                0,
                current_frame - int(round(ago_start_sec * self.source_sample_rate)) - self.padding_before_frames,
            )
            end_frame = (
                current_frame - int(round(ago_end_sec * self.source_sample_rate)) + self.padding_after_frames
            )

            if end_frame <= start_frame or end_frame < current_frame - int(5.0 * self.source_sample_rate):
                continue

            # Bucket by (normalized_word, ~0.5s timestamp slot) so partial->final updates extend range cleanly without duplicate spam
            slot_key = (normalize_word(raw_word), int(round(start_sec * 2.0)))
            prev_end = self._seen_word_slots.get(slot_key)
            if prev_end is not None and end_frame <= prev_end + int(0.05 * self.source_sample_rate):
                continue
            self._seen_word_slots[slot_key] = end_frame

            if self.on_profanity is not None:
                self.on_profanity(
                    CensorEvent(
                        word=raw_word,
                        start_frame=start_frame,
                        end_frame=end_frame,
                        is_partial=is_partial,
                    )
                )
