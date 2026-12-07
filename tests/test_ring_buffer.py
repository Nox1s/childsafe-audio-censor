"""Unit tests for LookaheadRingBuffer delay and exact timestamp-based censorship."""
from __future__ import annotations

import numpy as np

from src.audio.ring_buffer import LookaheadRingBuffer


def test_ring_buffer_priming_and_passthrough() -> None:
    sr = 1000
    buf = LookaheadRingBuffer(sample_rate=sr, channels=2, delay_sec=0.5)

    # Write 400 frames (< 500 delay) -> read should return silence
    in_chunk = np.full((400, 2), 0.25, dtype=np.float32)
    s, e = buf.write(in_chunk)
    assert (s, e) == (0, 400)
    out = buf.read(100)
    assert np.allclose(out, 0.0)
    assert buf.read_pos == 0

    # Write 300 more frames (total 700 >= 500 + 100) -> read should return original audio
    buf.write(np.full((300, 2), 0.5, dtype=np.float32))
    out = buf.read(100)
    assert np.allclose(out, 0.25)
    assert buf.read_pos == 100


def test_ring_buffer_censors_exact_interval_mute() -> None:
    sr = 1000
    buf = LookaheadRingBuffer(sample_rate=sr, channels=1, delay_sec=0.2)
    buf.censor_mode = "mute"
    buf.fade_ms = 0.0

    # Write 1000 frames of constant 0.5 signal
    buf.write(np.full((1000, 1), 0.5, dtype=np.float32))

    # Mark [200, 400) for censorship before it is read
    buf.mark_censor_range(200, 400)

    # Read frames [0, 500) in 100-frame chunks
    chunks = [buf.read(100) for _ in range(5)]
    full = np.vstack(chunks).reshape(-1)

    assert np.allclose(full[:200], 0.5)
    assert np.allclose(full[200:400], 0.0)
    assert np.allclose(full[400:500], 0.5)


def test_ring_buffer_multi_chunk_crossfade_no_mid_word_leakage() -> None:
    """Ensure fade-in/out only happen at interval boundaries, never at chunk boundaries mid-word."""
    sr = 10000
    buf = LookaheadRingBuffer(sample_rate=sr, channels=1, delay_sec=0.1)
    buf.censor_mode = "mute"
    buf.fade_ms = 15.0  # 150 frames fade

    # Constant loud signal 0.9; censor [500, 2500) and read in small 256-frame chunks
    buf.write(np.full((4000, 1), 0.9, dtype=np.float32))
    buf.mark_censor_range(500, 2500)

    chunks = [buf.read(256) for _ in range(11)]  # 2816 frames read
    full = np.vstack(chunks).reshape(-1)

    # Interior [700, 2300) spanning multiple 256-frame chunk boundaries must stay 100% muted (0.0)
    assert np.allclose(full[700:2300], 0.0, atol=1e-6)
    # Outside [0, 500) and [2500, 2816) must stay untouched (0.9)
    assert np.allclose(full[:500], 0.9)
    assert np.allclose(full[2500:2816], 0.9)


def test_ring_buffer_censors_with_beep_no_clipping() -> None:
    sr = 48000
    buf = LookaheadRingBuffer(sample_rate=sr, channels=2, delay_sec=0.1)
    buf.censor_mode = "beep"
    buf.beep_freq_hz = 1000.0
    buf.beep_volume = 0.4
    buf.fade_ms = 15.0

    # Write 0.5 sec of silence
    buf.write(np.zeros((24000, 2), dtype=np.float32))
    buf.mark_censor_range(4000, 14000)

    out = buf.read(18000)
    assert np.max(np.abs(out)) <= 0.41
    # Before censor range should remain silent
    assert np.allclose(out[:4000], 0.0)
    # Inside censor range should contain non-zero beep energy
    assert float(np.sqrt(np.mean(out[5000:13000] ** 2))) > 0.2
    # After censor range should return to silence
    assert np.allclose(out[14000:], 0.0)


def test_ring_buffer_merges_overlapping_intervals() -> None:
    buf = LookaheadRingBuffer(sample_rate=1000, channels=1, delay_sec=0.1)
    buf.censor_mode = "mute"
    buf.fade_ms = 0.0
    buf.write(np.ones((600, 1), dtype=np.float32))

    buf.mark_censor_range(100, 200)
    buf.mark_censor_range(150, 300)

    out = buf.read(400).reshape(-1)
    assert np.allclose(out[:100], 1.0)
    assert np.allclose(out[100:300], 0.0)
    assert np.allclose(out[300:400], 1.0)
