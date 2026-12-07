"""Real-time sliding-window Faster-Whisper ASR worker optimized for songs and noisy audio."""
from __future__ import annotations

import logging
import os
import queue
import threading
import time
from typing import Callable, List, Optional

import numpy as np

from src.asr.lyrics_helper import LyricsAssistWorker
from src.asr.model_manager import get_models_dir
from src.audio.dsp import VoicePreprocessor
from src.core.events import CensorEvent
from src.filter.profanity_filter import ProfanityFilter, normalize_word

logger = logging.getLogger(__name__)

DEFAULT_HOTWORDS_RU = (
    "бля блять блядь сука суки сукой сучка хуй хуя нахуй похуй нихуя охуеть ахуеть "
    "пизда пиздец ебать ебаный заебал заебись уебок долбоеб пидор пидорас гандон "
    "шлюха шалава хер нахер похер дрочить залупа трахать мазафака"
)

DEFAULT_HOTWORDS_EN = (
    "fuck fucking motherfucker shit bullshit bitch bitches asshole dickhead cunt whore slut"
)


class WhisperWorker:
    """
    High-accuracy streaming profanity recognizer powered by `faster-whisper` (CTranslate2):
    - Isolates center vocals via STFT Mid/Side spectral subtraction before inference
    - Runs overlapping sliding windows (2.3s window every ~0.5s) with queue draining so it NEVER lags
    - Uses `word_timestamps=True` + `hotwords` (profanity + live LRCLIB song lyrics)
    - Disables aggressive VAD (`vad_filter=False`, `no_speech_threshold=0.85`) so loud beats never mask vocals
    - Auto-selects NVIDIA CUDA (`small`) if available, with safe fallback to multi-core CPU `int8` (`base`)
    """

    ASR_SAMPLE_RATE = 16000
    WINDOW_SEC = 2.3
    STEP_SEC = 0.50

    def __init__(
        self,
        audio_queue: queue.Queue,
        profanity_filter: ProfanityFilter,
        language: str = "ru",
        model_size: str = "auto",
        lyrics_assist: bool = True,
        source_sample_rate: int = 48000,
        music_mode: bool = True,
        padding_before_ms: int = 150,
        padding_after_ms: int = 220,
        on_profanity: Optional[Callable[[CensorEvent], None]] = None,
        on_transcript: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.audio_queue = audio_queue
        self.profanity_filter = profanity_filter
        self.language = language if language in ("ru", "en") else "ru"
        self.model_size = model_size
        self.lyrics_assist = lyrics_assist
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
        self._lyrics_worker: Optional[LyricsAssistWorker] = None
        self._song_hotwords: List[str] = []
        self._hotwords_lock = threading.Lock()
        self._seen_slots: dict[tuple[str, int], int] = {}

    def set_music_mode(self, enabled: bool) -> None:
        self.preprocessor.music_mode = enabled

    def start(self) -> None:
        self._stop_event.clear()
        self._seen_slots.clear()
        if self.lyrics_assist:
            self._lyrics_worker = LyricsAssistWorker(
                profanity_filter=self.profanity_filter,
                on_song_hotwords=self._on_song_hotwords,
            )
            self._lyrics_worker.start()

        self._thread = threading.Thread(target=self._run, name="FasterWhisperWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._lyrics_worker is not None:
            self._lyrics_worker.stop()
            self._lyrics_worker = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)

    def _on_song_hotwords(self, words: List[str], info_msg: str) -> None:
        with self._hotwords_lock:
            self._song_hotwords = list(words)
        if self.on_transcript is not None and info_msg:
            self.on_transcript(info_msg)

    def _build_hotwords_string(self) -> str:
        base = DEFAULT_HOTWORDS_RU if self.language == "ru" else DEFAULT_HOTWORDS_EN
        with self._hotwords_lock:
            extra = " ".join(self._song_hotwords)
        return f"{extra} {base}".strip() if extra else base

    def _load_whisper_model(self):
        from faster_whisper import WhisperModel
        import ctranslate2

        models_root = str(get_models_dir())
        has_cuda = False
        try:
            has_cuda = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            has_cuda = False

        if has_cuda:
            chosen_size = "small" if self.model_size == "auto" else self.model_size
            try:
                if self.on_transcript:
                    self.on_transcript(f"Загрузка нейросети Faster-Whisper ({chosen_size}, NVIDIA GPU)...")
                model = WhisperModel(
                    chosen_size,
                    device="cuda",
                    compute_type="int8_float16",
                    download_root=models_root,
                )
                # Smoke test CUDA DLLs (cublas/cudnn) so we fall back cleanly if missing
                list(model.transcribe(np.zeros(3200, dtype=np.float32), language=self.language, beam_size=1)[0])
                logger.info("Loaded Faster-Whisper '%s' on CUDA", chosen_size)
                if self.on_transcript:
                    self.on_transcript(f"Faster-Whisper ({chosen_size}, GPU) активен — готов ловить мат в песнях!")
                return model
            except Exception as exc:
                logger.warning("CUDA init failed (%s), falling back to CPU int8", exc)

        chosen_size = "base" if self.model_size == "auto" else self.model_size
        cpu_threads = max(4, min(8, os.cpu_count() or 4))
        if self.on_transcript:
            self.on_transcript(
                f"Подготовка нейросети Faster-Whisper ({chosen_size}, CPU int8, потоков: {cpu_threads})..."
            )
        model = WhisperModel(
            chosen_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
            download_root=models_root,
        )
        logger.info("Loaded Faster-Whisper '%s' on CPU int8 (%d threads)", chosen_size, cpu_threads)
        if self.on_transcript:
            self.on_transcript(f"Faster-Whisper ({chosen_size}, CPU int8) активен — слушаю песни и видео!")
        return model

    def _run(self) -> None:
        try:
            model = self._load_whisper_model()
        except Exception as exc:
            logger.exception("Failed to initialize Faster-Whisper: %s", exc)
            if self.on_transcript:
                self.on_transcript(f"Ошибка загрузки Faster-Whisper: {exc}")
            return

        window_frames = int(round(self.WINDOW_SEC * self.source_sample_rate))
        step_frames = int(round(self.STEP_SEC * self.source_sample_rate))

        rolling_buf = np.zeros((0, 2), dtype=np.float32)
        latest_end_frame = 0
        frames_since_last_infer = 0

        while not self._stop_event.is_set():
            try:
                first_chunk, _s, end_f = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            chunks = [self._to_stereo(first_chunk)]
            latest_end_frame = end_f
            added_frames = chunks[0].shape[0]

            # Drain all queued chunks so inference NEVER lags behind live playback
            while True:
                try:
                    c, _cs, ce = self.audio_queue.get_nowait()
                    st = self._to_stereo(c)
                    chunks.append(st)
                    latest_end_frame = ce
                    added_frames += st.shape[0]
                except queue.Empty:
                    break

            new_audio = np.vstack(chunks) if len(chunks) > 1 else chunks[0]
            rolling_buf = np.vstack([rolling_buf, new_audio]) if rolling_buf.size else new_audio
            if rolling_buf.shape[0] > window_frames:
                rolling_buf = rolling_buf[-window_frames:]

            frames_since_last_infer += added_frames
            if frames_since_last_infer < step_frames or rolling_buf.shape[0] < int(0.6 * self.source_sample_rate):
                continue
            frames_since_last_infer = 0

            # Skip silent windows (0% CPU when nothing is playing)
            raw_rms = float(np.sqrt(np.mean(rolling_buf * rolling_buf)))
            if raw_rms < 0.002:
                continue

            window_snapshot = rolling_buf.copy()
            window_end_frame = latest_end_frame
            window_start_frame = window_end_frame - window_snapshot.shape[0]

            try:
                audio_16k = self.preprocessor.process_float32(
                    window_snapshot,
                    use_spectral_isolation=self.preprocessor.music_mode,
                )
                if audio_16k.size < 3200:
                    continue

                segments, _ = model.transcribe(
                    audio_16k,
                    language=self.language,
                    beam_size=1,
                    best_of=1,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    vad_filter=False,
                    no_speech_threshold=0.86,
                    log_prob_threshold=-1.4,
                    compression_ratio_threshold=2.4,
                    word_timestamps=True,
                    hotwords=self._build_hotwords_string(),
                )

                collected_text: List[str] = []
                for seg in segments:
                    if seg.no_speech_prob > 0.90:
                        continue
                    if seg.text:
                        collected_text.append(seg.text.strip())
                    if not seg.words:
                        continue

                    for w in seg.words:
                        token = str(w.word or "").strip()
                        if not token or not self.profanity_filter.is_profane(token):
                            continue

                        w_start_frame = max(
                            0,
                            window_start_frame
                            + int(round(float(w.start) * self.source_sample_rate))
                            - self.padding_before_frames,
                        )
                        w_end_frame = (
                            window_start_frame
                            + int(round(float(w.end) * self.source_sample_rate))
                            + self.padding_after_frames
                        )
                        if w_end_frame <= w_start_frame:
                            w_end_frame = w_start_frame + int(0.35 * self.source_sample_rate)

                        abs_start_sec = w_start_frame / float(self.source_sample_rate)
                        slot_key = (normalize_word(token), int(round(abs_start_sec * 1.6)))
                        prev_end = self._seen_slots.get(slot_key)
                        if prev_end is not None and w_end_frame <= prev_end + int(0.06 * self.source_sample_rate):
                            continue
                        self._seen_slots[slot_key] = w_end_frame

                        if self.on_profanity is not None:
                            self.on_profanity(
                                CensorEvent(
                                    word=token,
                                    start_frame=w_start_frame,
                                    end_frame=w_end_frame,
                                    is_partial=False,
                                )
                            )

                if collected_text and self.on_transcript is not None:
                    joined = " ".join(collected_text).strip()
                    if joined:
                        self.on_transcript(joined)

                # Prune old deduplication slots
                cutoff = window_end_frame - int(10.0 * self.source_sample_rate)
                self._seen_slots = {k: ef for k, ef in self._seen_slots.items() if ef > cutoff}
            except Exception as exc:
                logger.debug("Whisper window inference error: %s", exc)
                time.sleep(0.05)

    @staticmethod
    def _to_stereo(chunk: np.ndarray) -> np.ndarray:
        if chunk.ndim == 1:
            col = chunk.astype(np.float32, copy=False)[:, np.newaxis]
            return np.repeat(col, 2, axis=1)
        if chunk.shape[1] == 1:
            return np.repeat(chunk.astype(np.float32, copy=False), 2, axis=1)
        return chunk[:, :2].astype(np.float32, copy=False)
