"""Pitch estimator on synthetic tones/noise (no real audio)."""

import numpy as np
import pytest

from autoclip.pitch import HOP, frame_summary, yin_f0

SR = 16000


def tone(freq: float, seconds: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    # a little harmonic content, like a voice, so it's not a pure sine
    return (amp * (np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t))).astype(np.float32)


@pytest.mark.parametrize("freq", [100.0, 220.0, 440.0, 550.0])
def test_yin_finds_tone_frequency(freq):
    f0 = yin_f0(tone(freq, 1.0))
    voiced = f0[np.isfinite(f0)]
    assert voiced.size > 0.9 * f0.size
    assert np.median(voiced) == pytest.approx(freq, rel=0.02)


def test_noise_and_silence_are_unvoiced():
    rng = np.random.default_rng(0)
    noise = (0.3 * rng.standard_normal(SR)).astype(np.float32)
    assert np.isfinite(yin_f0(noise)).mean() < 0.2
    assert not np.isfinite(yin_f0(np.zeros(SR, dtype=np.float32))).any()


def test_below_range_pitch_is_unvoiced():
    # 60 Hz is below FMIN: not pinned to the 75 Hz edge. (Above FMAX, YIN reports the
    # octave below, which is inside the range; that's normal pitch-tracker behavior.)
    assert np.isfinite(yin_f0(tone(60.0, 1.0))).mean() < 0.2


def test_too_short_input():
    assert yin_f0(np.zeros(100, dtype=np.float32)).size == 0


def test_frame_summary_is_relative_semitones():
    # 2 s at 220 Hz then 1 s at 440 Hz: the window's median pitch is 220 Hz, so the last part
    # sits +12 semitones above it; absolute pitch is never returned.
    x = np.concatenate([tone(220.0, 2.0), tone(440.0, 1.0)])
    hop, flen = 7680, 15600  # YAMNet frame layout
    n = 1 + (x.size - flen) // hop
    s = frame_summary(yin_f0(x), n, hop, flen)
    assert set(s) == {"pitch", "pitch_range", "voiced"}
    assert all(v.shape == (n,) and v.dtype == np.float32 for v in s.values())
    assert s["pitch"][0] == pytest.approx(0.0, abs=0.3)
    assert s["pitch"][-1] == pytest.approx(12.0, abs=0.5)
    assert s["voiced"][0] > 0.9
    assert np.nanmax(s["pitch"]) < 13  # relative, not Hz


def test_frame_summary_all_unvoiced():
    s = frame_summary(np.full(300, np.nan), 3, 7680, 15600)
    assert np.isnan(s["pitch"]).all() and (s["voiced"] == 0).all()


def test_hop_is_10ms():
    assert HOP == SR // 100
