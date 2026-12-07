"""DSP utilities: STFT spectral center-vocal isolation for songs, resampling to 16kHz, beep generator, and crossfade."""
from __future__ import annotations

import math
import numpy as np
from scipy.signal import butter, istft, resample_poly, sosfilt, sosfilt_zi, stft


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


def isolate_vocals_spectral(audio: np.ndarray, sample_rate: int = 48000) -> np.ndarray:
    """
    Fast STFT Mid/Side spectral vocal isolation for stereo songs.
    Suppresses wide stereo accompaniment (guitars, synths, pads), 808 sub-bass (<180Hz),
    and harsh cymbals (>5500Hz) while preserving center-panned lead vocals for Whisper/Vosk.
    """
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)

    if audio.ndim != 2 or audio.shape[1] < 2 or audio.shape[0] < 512:
        return (
            audio.reshape(-1).astype(np.float32, copy=False)
            if audio.ndim == 1
            else np.mean(audio, axis=1, dtype=np.float32)
        )

    left = audio[:, 0].astype(np.float32, copy=False)
    right = audio[:, 1].astype(np.float32, copy=False)
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)

    # If signal is essentially dual-mono (e.g. podcast/speech video), skip stereo subtraction
    side_energy = float(np.mean(side * side))
    mid_energy = float(np.mean(mid * mid)) + 1e-9
    if side_energy / mid_energy < 0.015:
        return mid

    nperseg = min(1024, audio.shape[0])
    noverlap = (nperseg * 3) // 4
    freqs, _, zm = stft(mid, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
    _, _, zs = stft(side, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)

    mag_m = np.abs(zm)
    mag_s = np.abs(zs)

    # Soft Wiener center mask: attenuates stereo instruments while keeping vocals natural
    center_mask = mag_m / (mag_m + 1.45 * mag_s + 1e-7)
    center_mask = np.clip(center_mask, 0.14, 1.0)

    # Suppress kick/808 sub-bass (<180Hz) and hi-hat sizzle (>5800Hz)
    freq_mask = np.ones_like(freqs, dtype=np.float32)
    freq_mask[freqs < 180.0] = 0.08
    freq_mask[freqs > 5800.0] = 0.22
    total_mask = center_mask * freq_mask[:, np.newaxis]

    _, isolated = istft(zm * total_mask, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
    out = isolated[: audio.shape[0]].astype(np.float32, copy=False)
    if out.shape[0] < audio.shape[0]:
        out = np.pad(out, (0, audio.shape[0] - out.shape[0]))
    return out


class VoicePreprocessor:
    """
    Prepares a copy of the audio stream for ASR (Faster-Whisper float32 or Vosk int16).
    """

    def __init__(
        self,
        input_sample_rate: int = 48000,
        target_sample_rate: int = 16000,
        music_mode: bool = True,
        lowcut_hz: float = 220.0,
        highcut_hz: float = 4200.0,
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

    def process_float32(self, audio: np.ndarray, *, use_spectral_isolation: bool = True) -> np.ndarray:
        """Convert stereo/mono chunk or window to 16kHz mono float32 [-1, 1] for Faster-Whisper."""
        if audio.size == 0:
            return np.zeros(0, dtype=np.float32)

        if self.music_mode and use_spectral_isolation and audio.ndim == 2 and audio.shape[1] >= 2 and audio.shape[0] >= 2048:
            mono = isolate_vocals_spectral(audio, sample_rate=self.input_sample_rate)
        else:
            if audio.ndim == 2 and audio.shape[1] >= 2:
                mono = 0.5 * (audio[:, 0].astype(np.float32) + audio[:, 1].astype(np.float32))
            else:
                mono = audio.reshape(-1).astype(np.float32, copy=False)
            if self.music_mode:
                filtered, self._zi = sosfilt(self._sos, mono, zi=self._zi)
                mono = filtered.astype(np.float32, copy=False)

        rms = float(np.sqrt(np.mean(mono * mono))) if mono.size > 0 else 0.0
        if rms > 1e-4:
            self._smoothed_rms = 0.88 * self._smoothed_rms + 0.12 * rms
            gain = min(3.5, max(0.5, 0.14 / max(self._smoothed_rms, 1e-3)))
            mono = np.tanh(mono * gain).astype(np.float32, copy=False)

        if self.input_sample_rate != self.target_sample_rate:
            resampled = resample_poly(mono, self._up, self._down).astype(np.float32, copy=False)
        else:
            resampled = mono
        return np.clip(resampled, -1.0, 1.0)

    def process(self, audio: np.ndarray) -> bytes:
        """Convert float32 stereo/mono chunk to 16kHz mono int16 PCM bytes for Vosk."""
        resampled = self.process_float32(audio, use_spectral_isolation=False)
        if resampled.size == 0:
            return b""
        pcm16 = np.clip(resampled * 32767.0, -32768.0, 32767.0).astype(np.int16)
        return pcm16.tobytes()
