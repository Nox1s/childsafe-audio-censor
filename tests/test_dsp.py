"""Unit tests for DSP utilities: beep generator, crossfade click prevention, and STFT vocal isolation."""
from __future__ import annotations

import numpy as np

from src.audio.dsp import (
    VoicePreprocessor,
    apply_censor_with_crossfade,
    generate_beep,
    isolate_vocals_spectral,
)


def test_generate_beep_shape_and_amplitude() -> None:
    beep, next_phase = generate_beep(4800, 48000, freq_hz=1000.0, volume=0.35, channels=2)
    assert beep.shape == (4800, 2)
    assert beep.dtype == np.float32
    assert float(np.max(np.abs(beep))) <= 0.351
    assert 0.0 <= next_phase < 2.0 * np.pi


def test_crossfade_prevents_hard_discontinuity() -> None:
    sr = 48000
    audio = np.full((9600, 2), 0.8, dtype=np.float32)
    censored, _ = apply_censor_with_crossfade(
        audio, mode="mute", sample_rate=sr, fade_ms=15.0
    )
    assert abs(float(censored[0, 0]) - 0.8) < 0.01
    assert abs(float(censored[-1, 0]) - 0.8) < 0.01
    assert abs(float(censored[4800, 0])) < 1e-5
    max_step = float(np.max(np.abs(np.diff(censored[:, 0]))))
    assert max_step < 0.01


def test_spectral_vocal_isolation_suppresses_side_instruments_and_subbass() -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr

    # Center vocal at 1000 Hz (in-phase L == R)
    vocal = 0.4 * np.sin(2 * np.pi * 1000.0 * t)
    # Wide stereo guitar at 1800 Hz (out-of-phase L == -R) + 60 Hz sub-bass kick
    guitar_side = 0.6 * np.sin(2 * np.pi * 1800.0 * t)
    sub_bass = 0.7 * np.sin(2 * np.pi * 60.0 * t)

    stereo = np.column_stack([
        vocal + guitar_side + sub_bass,
        vocal - guitar_side + sub_bass,
    ]).astype(np.float32)

    isolated = isolate_vocals_spectral(stereo, sample_rate=sr)
    assert isolated.shape == (sr,)

    # Compare correlation with clean vocal vs suppressed sub-bass
    vocal_energy = float(np.abs(np.mean(isolated * vocal)))
    bass_leakage = float(np.abs(np.mean(isolated * sub_bass)))
    assert vocal_energy > bass_leakage * 5.0


def test_voice_preprocessor_resamples_and_filters_bass() -> None:
    sr = 48000
    duration_sec = 0.5
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / sr

    bass_stereo = np.column_stack([np.sin(2 * np.pi * 60.0 * t)] * 2).astype(np.float32)
    voice_stereo = np.column_stack([np.sin(2 * np.pi * 1000.0 * t)] * 2).astype(np.float32)

    pre_bass = VoicePreprocessor(input_sample_rate=sr, target_sample_rate=16000, music_mode=True)
    pre_voice = VoicePreprocessor(input_sample_rate=sr, target_sample_rate=16000, music_mode=True)

    pcm_bass = np.frombuffer(pre_bass.process(bass_stereo), dtype=np.int16).astype(np.float32)
    pcm_voice = np.frombuffer(pre_voice.process(voice_stereo), dtype=np.int16).astype(np.float32)

    assert len(pcm_voice) == 8000
    assert len(pcm_bass) == 8000

    rms_bass = float(np.sqrt(np.mean(pcm_bass ** 2)))
    rms_voice = float(np.sqrt(np.mean(pcm_voice ** 2)))
    assert rms_voice > rms_bass * 5.0
