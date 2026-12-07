"""Unit tests for DSP utilities: beep generator, crossfade click prevention, and voice bandpass."""
from __future__ import annotations

import numpy as np

from src.audio.dsp import VoicePreprocessor, apply_censor_with_crossfade, generate_beep


def test_generate_beep_shape_and_amplitude() -> None:
    beep, next_phase = generate_beep(4800, 48000, freq_hz=1000.0, volume=0.35, channels=2)
    assert beep.shape == (4800, 2)
    assert beep.dtype == np.float32
    assert float(np.max(np.abs(beep))) <= 0.351
    assert 0.0 <= next_phase < 2.0 * np.pi


def test_crossfade_prevents_hard_discontinuity() -> None:
    sr = 48000
    # Constant DC signal +0.8 censored with mute + 15ms crossfade
    audio = np.full((9600, 2), 0.8, dtype=np.float32)
    censored, _ = apply_censor_with_crossfade(
        audio, mode="mute", sample_rate=sr, fade_ms=15.0
    )
    # Edges should start/end smoothly at the original 0.8 level (no abrupt jump from 0.8 to 0.0)
    assert abs(float(censored[0, 0]) - 0.8) < 0.01
    assert abs(float(censored[-1, 0]) - 0.8) < 0.01
    # Middle should be completely muted
    assert abs(float(censored[4800, 0])) < 1e-5
    # Max sample-to-sample step should be tiny
    max_step = float(np.max(np.abs(np.diff(censored[:, 0]))))
    assert max_step < 0.01


def test_voice_preprocessor_resamples_and_filters_bass() -> None:
    sr = 48000
    duration_sec = 0.5
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / sr

    # Sub-bass 60 Hz (music kick) vs 1000 Hz (voice band)
    bass_stereo = np.column_stack([np.sin(2 * np.pi * 60.0 * t)] * 2).astype(np.float32)
    voice_stereo = np.column_stack([np.sin(2 * np.pi * 1000.0 * t)] * 2).astype(np.float32)

    pre_bass = VoicePreprocessor(input_sample_rate=sr, target_sample_rate=16000, music_mode=True)
    pre_voice = VoicePreprocessor(input_sample_rate=sr, target_sample_rate=16000, music_mode=True)

    pcm_bass = np.frombuffer(pre_bass.process(bass_stereo), dtype=np.int16).astype(np.float32)
    pcm_voice = np.frombuffer(pre_voice.process(voice_stereo), dtype=np.int16).astype(np.float32)

    # Expected 16kHz length = 8000 samples
    assert len(pcm_voice) == 8000
    assert len(pcm_bass) == 8000

    # Bandpass 300-3400 Hz should attenuate 60 Hz dramatically compared to 1000 Hz
    rms_bass = float(np.sqrt(np.mean(pcm_bass ** 2)))
    rms_voice = float(np.sqrt(np.mean(pcm_voice ** 2)))
    assert rms_voice > rms_bass * 10.0
