"""Thread-safe Lookahead Ring Buffer with timestamp-indexed censorship."""
from __future__ import annotations

import threading
from typing import List, Tuple

import numpy as np

from src.audio.dsp import apply_censor_with_crossfade


class LookaheadRingBuffer:
    """
    Circular audio buffer that delays playback by `delay_sec` seconds, allowing
    the ASR worker to censor [start_frame, end_frame] intervals *before* samples
    are read out to the speakers.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        channels: int = 2,
        delay_sec: float = 1.6,
        max_buffer_sec: float = 6.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.delay_frames = int(round(delay_sec * self.sample_rate))
        self.capacity = max(int(round(max_buffer_sec * self.sample_rate)), self.delay_frames * 2 + 8192)

        self._buffer = np.zeros((self.capacity, self.channels), dtype=np.float32)
        self._lock = threading.Lock()

        # Monotonic absolute frame counters since stream start
        self._write_pos: int = 0
        self._read_pos: int = 0

        # Censor ranges [start_frame, end_frame) that still need to be applied as frames arrive or are read
        self._censor_intervals: List[Tuple[int, int]] = []
        self._beep_phase: float = 0.0

        self.censor_mode: str = "beep"  # "beep" | "mute"
        self.beep_freq_hz: float = 1000.0
        self.beep_volume: float = 0.35
        self.fade_ms: float = 15.0

    @property
    def write_pos(self) -> int:
        with self._lock:
            return self._write_pos

    @property
    def read_pos(self) -> int:
        with self._lock:
            return self._read_pos

    @property
    def buffered_frames(self) -> int:
        with self._lock:
            return self._write_pos - self._read_pos

    def set_delay(self, delay_sec: float) -> None:
        with self._lock:
            self.delay_frames = int(round(max(0.1, delay_sec) * self.sample_rate))

    def reset(self) -> None:
        with self._lock:
            self._buffer.fill(0.0)
            self._write_pos = 0
            self._read_pos = 0
            self._censor_intervals.clear()
            self._beep_phase = 0.0

    def write(self, frames: np.ndarray) -> Tuple[int, int]:
        """Write incoming audio frames and return their absolute (start_frame, end_frame) range."""
        if frames.ndim == 1:
            data = frames[:, np.newaxis].astype(np.float32, copy=False)
        else:
            data = frames.astype(np.float32, copy=False)

        n = data.shape[0]
        if n == 0:
            with self._lock:
                return self._write_pos, self._write_pos

        with self._lock:
            start_frame = self._write_pos
            end_frame = start_frame + n

            # Prevent overflow by advancing read_pos if writer laps reader
            if end_frame - self._read_pos > self.capacity:
                self._read_pos = end_frame - self.capacity

            idx = start_frame % self.capacity
            first_part = min(n, self.capacity - idx)
            self._buffer[idx : idx + first_part] = data[:first_part]
            if first_part < n:
                self._buffer[0 : n - first_part] = data[first_part:]

            self._write_pos = end_frame
            return start_frame, end_frame

    def mark_censor_range(self, start_frame: int, end_frame: int) -> None:
        """Schedule [start_frame, end_frame) to be replaced with beep/mute before playback."""
        if end_frame <= start_frame:
            return
        with self._lock:
            # Drop intervals completely in the past (already played)
            if end_frame <= self._read_pos:
                return
            clamped_start = max(start_frame, self._read_pos)
            self._censor_intervals.append((clamped_start, end_frame))
            self._merge_intervals_locked()

    def _merge_intervals_locked(self) -> None:
        if len(self._censor_intervals) <= 1:
            return
        self._censor_intervals.sort(key=lambda x: x[0])
        merged: List[Tuple[int, int]] = [self._censor_intervals[0]]
        for s, e in self._censor_intervals[1:]:
            prev_s, prev_e = merged[-1]
            if s <= prev_e:
                merged[-1] = (prev_s, max(prev_e, e))
            else:
                merged.append((s, e))
        self._censor_intervals = merged

    def read(self, num_frames: int, *, bypass: bool = False) -> np.ndarray:
        """
        Read `num_frames` delayed frames for playback.
        If `bypass=True`, skips censorship and drains immediately when possible.
        """
        out = np.zeros((num_frames, self.channels), dtype=np.float32)
        if num_frames <= 0:
            return out

        with self._lock:
            available = self._write_pos - self._read_pos
            required = num_frames if bypass else (self.delay_frames + num_frames)

            if available < required:
                # Still priming the lookahead buffer -> output silence
                if bypass and available > 0:
                    to_read = min(available, num_frames)
                    self._copy_out_locked(self._read_pos, to_read, out[:to_read])
                    self._read_pos += to_read
                return out

            # If bypass is turned on after running delayed, jump closer to live audio
            if bypass and available > num_frames * 4:
                self._read_pos = self._write_pos - num_frames

            chunk_start = self._read_pos
            chunk_end = chunk_start + num_frames
            self._copy_out_locked(chunk_start, num_frames, out)
            self._read_pos = chunk_end

            if not bypass and self._censor_intervals:
                self._apply_intervals_to_chunk_locked(out, chunk_start, chunk_end)

            # Prune expired censor intervals
            self._censor_intervals = [
                (s, e) for (s, e) in self._censor_intervals if e > self._read_pos
            ]

        return out

    def _copy_out_locked(self, start_frame: int, count: int, dest: np.ndarray) -> None:
        idx = start_frame % self.capacity
        first_part = min(count, self.capacity - idx)
        dest[:first_part] = self._buffer[idx : idx + first_part]
        if first_part < count:
            dest[first_part:count] = self._buffer[0 : count - first_part]

    def _apply_intervals_to_chunk_locked(
        self,
        chunk: np.ndarray,
        chunk_start: int,
        chunk_end: int,
    ) -> None:
        for iv_start, iv_end in self._censor_intervals:
            overlap_start = max(chunk_start, iv_start)
            overlap_end = min(chunk_end, iv_end)
            if overlap_end <= overlap_start:
                continue

            local_s = overlap_start - chunk_start
            local_e = overlap_end - chunk_start

            # Apply fade-in ONLY at iv_start and fade-out ONLY at iv_end so multi-chunk words never leak mid-word
            is_interval_start = overlap_start == iv_start
            is_interval_end = overlap_end == iv_end

            censored, self._beep_phase = apply_censor_with_crossfade(
                chunk[local_s:local_e],
                mode=self.censor_mode,
                sample_rate=self.sample_rate,
                freq_hz=self.beep_freq_hz,
                volume=self.beep_volume,
                fade_ms=self.fade_ms,
                phase_offset=self._beep_phase,
                fade_in=is_interval_start,
                fade_out=is_interval_end,
            )
            chunk[local_s:local_e] = censored
