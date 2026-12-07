"""DSP utilities: voice bandpass filter for music, resampling to 16kHz, beep generator, and crossfade."""
from __future__ import annotations

import math
import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi


def generate_beep(
    num_frames: int,
    sample_rate: int,
    freq_hz: float = 1000.0,
    volume: float = 0.35,
    channels: int = 2,
    phase_offset: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Generate a sine-wave censor beep without clipping and return (samples, next_phase)."""
    if num_frames <= 0:
        return np.zeros((0, channels), dtype=np.float32), phase_offset

    t = np.arange(num_frames, dtype=np.float64) / float(sample_rate)
    omega = 2.0 * math.pi * float(freq_hz)
    phases = phase_offset + omega * t
    wave = (np.sin(phases) * float(np.clip(volume, 0.0, 1.0))).astype(np.float32)
    next_phase = float((phase_offset + omega * (num_frames / float(sample_rate))) % (2.0 * math.pi))

    if channels == 1:
        return wave[:, np.newaxis], next_phase
    return np.repeat(wave[:, np.newaxis], channels, axis=1), next_phase


def apply_censor_with_crossfade(
    audio: np.ndarray,
    mode: str = "beep",
    sample_rate: int = 48000,
    freq_hz: float = 1000.0,
    volume: float = 0.35,
    fade_ms: float = 15.0,
    phase_offset: float = 0.0,
    fade_in: bool = True,
    fade_out: bool = True,
) -> tuple[np.ndarray, float]:
    """Replace an audio segment with a beep or silence using smooth crossfade edges to prevent clicks."""
    if audio.size == 0:
        return audio.copy(), phase_offset

    is_1d = audio.ndim == 1
    buf = audio[:, np.newaxis].astype(np.float32, copy=True) if is_1d else audio.astype(np.float32, copy=True)
    num_frames, channels = buf.shape

    if mode == "beep":
        replacement, next_phase = generate_beep(
            num_frames=num_frames,
            sample_rate=sample_rate,
            freq_hz=freq_hz,
            volume=volume,
            channels=channels,
            phase_offset=phase_offset,
        )
    else:
        replacement = np.zeros_like(buf, dtype=np.float32)
        next_phase = phase_offset

    fade_frames = int(round(sample_rate * (fade_ms / 1000.0)))
    if fade_in and fade_out:
        fade_frames = min(fade_frames, num_frames // 2)
    else:
        fade_frames = min(fade_frames, num_frames)

    if fade_frames > 1 and (fade_in or fade_out):
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_frames, dtype=np.float32)))
        mask = np.ones(num_frames, dtype=np.float32)
        if fade_in:
            mask[:fade_frames] = ramp
        if fade_out:
            mask[-fade_frames:] = ramp[::-1]
        mask_2d = mask[:, np.newaxis]
        result = buf * (1.0 - mask_2d) + replacement * mask_2d
    else:
        result = replacement

    result = np.clip(result, -1.0, 1.0)
    return (result[:, 0] if is_1d else result), next_phase


class VoicePreprocessor:
    """
    Prepares a copy of the audio stream for ASR:
    - Center-channel (Mid) extraction for stereo music where vocals sit in the center
    - Bandpass 250-3800Hz to cut sub-bass kick drums while preserving Russian consonants
    - Smooth EMA automatic gain control (no per-chunk pumping)
    - Polyphase resampling to 16kHz int16 PCM
    """

    def __init__(
        self,
        input_sample_rate: int = 48000,
        target_sample_rate: int = 16000,
        music_mode: bool = True,
        lowcut_hz: float = 250.0,
        highcut_hz: float = 3800.0,
        order: int = 4,
    ) -> None:
        self.input_sample_rate = int(input_sample_rate)
        self.target_sample_rate = int(target_sample_rate)
        self.music_mode = music_mode
        self._smoothed_rms: float = 0.08

        nyq = 0.5 * self.input_sample_rate
        low = max(20.0, min(lowcut_hz, nyq * 0.8)) / nyq
        high = max(low + 0.05, min(highcut_hz, nyq * 0.95)) / nyq
        self._sos = butter(order, [low, high], btype="bandpass", output="sos")
        self._zi = sosfilt_zi(self._sos) * 0.0

        gcd = math.gcd(self.input_sample_rate, self.target_sample_rate)
        self._up = self.target_sample_rate // gcd
        self._down = self.input_sample_rate // gcd

    def reset(self) -> None:
        self._zi = sosfilt_zi(self._sos) * 0.0
        self._smoothed_rms = 0.08

    def process(self, audio: np.ndarray) -> bytes:
        """Convert float32 stereo/mono chunk to 16kHz mono int16 PCM bytes for Vosk."""
        if audio.size == 0:
            return b""

        if audio.ndim == 2 and audio.shape[1] >= 2:
            # Mid-channel extraction emphasizes center-panned lead vocals over wide stereo instruments
            mono = 0.5 * (audio[:, 0].astype(np.float32) + audio[:, 1].astype(np.float32))
        else:
            mono = audio.reshape(-1).astype(np.float32, copy=False)

        if self.music_mode:
            filtered, self._zi = sosfilt(self._sos, mono, zi=self._zi)
            mono = filtered.astype(np.float32, copy=False)

        # Smooth AGC so Kaldi MFCC features stay stable across drum hits
        chunk_rms = float(np.sqrt(np.mean(mono * mono))) if mono.size > 0 else 0.0
        if chunk_rms > 1e-4:
            self._smoothed_rms = 0.92 * self._smoothed_rms + 0.08 * chunk_rms
            gain = min(3.5, max(0.5, 0.12 / max(self._smoothed_rms, 1e-3)))
            mono = np.tanh(mono * gain)

        if self.input_sample_rate != self.target_sample_rate:
            resampled = resample_poly(mono, self._up, self._down).astype(np.float32, copy=False)
        else:
            resampled = mono

        pcm16 = np.clip(resampled * 32767.0, -32768.0, 32767.0).astype(np.int16)
        return pcm16.tobytes()
