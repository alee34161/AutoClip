"""Classifier inputs for one labeled moment, from its saved ±10 s data. Pure numpy, no I/O.

The ±10 s loudness inputs are RELATIVE (within the window): mic gain differs between sessions.
The level inputs (feature set v2) add the peak's absolute dBFS and the peak vs the recording's
typical level, read from the whole-track score file, so quiet sessions can be told apart.
Track roles ("mic" = the user's microphone track, "friends" = the other
scored track, i.e. Discord) come from OBS track routing via config, never from voices.
"""

from __future__ import annotations

import numpy as np

from autoclip.score import DB_FLOOR

# before / peak / after, in seconds relative to the clip's peak
SEGMENTS = (("before", -10.0, -2.0), ("peak", -2.0, 2.0), ("after", 2.0, 10.0))
EMB_DIM = 1024
ACTIVE_DB_ABOVE_P20 = 10.0  # a frame counts as "someone speaking" this far above the quiet level
SILENCE_MARGIN_DB = 0.5  # within this of DB_FLOOR = digital silence (float rounding in the CSV)


def _mask(times: np.ndarray, peak: float, lo: float, hi: float) -> np.ndarray:
    rel = times - peak
    return (rel >= lo) & (rel < hi)


def _nanmean(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else np.nan


def _nanmedian(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else np.nan


def pooled_embeddings(emb: np.ndarray, times: np.ndarray, peak: float) -> np.ndarray:
    """Mean YAMNet embedding per segment (before / peak / after): 3 * 1024 values; NaN where a
    segment has no frames (moments near the recording's start or end)."""
    out = []
    for _, lo, hi in SEGMENTS:
        m = _mask(times, peak, lo, hi)
        out.append(emb[m].astype(np.float64).mean(axis=0) if m.any() else np.full(EMB_DIM, np.nan))
    return np.concatenate(out)


def activity(db: np.ndarray) -> np.ndarray:
    """Frames where the track is clearly active, relative to its own quiet level in the window."""
    if db.size == 0:
        return np.zeros(0, dtype=bool)
    return db > np.percentile(db, 20) + ACTIVE_DB_ABOVE_P20


LOUDNESS_NAMES = ("jump", "peak_vs_window", "after_active", "bursts")


def loudness_shape(db: np.ndarray, times: np.ndarray, peak: float) -> np.ndarray:
    """jump: peak level minus the level before (surprise); peak_vs_window: peak minus the
    window's median; after_active: share of the 8 s after the peak that stays active;
    bursts: number of separate active bursts in the window."""
    before = _nanmedian(db[_mask(times, peak, -10, -2)])
    pk = _mask(times, peak, -2, 2)
    peak_db = float(db[pk].max()) if pk.any() else np.nan
    act = activity(db)
    after = _mask(times, peak, 2, 10)
    bursts = float(np.count_nonzero(np.diff(act.astype(np.int8)) == 1) + (1 if act.size and act[0] else 0))
    return np.array([
        peak_db - before,
        peak_db - _nanmedian(db),
        float(act[after].mean()) if after.any() else np.nan,
        bursts,
    ])


PITCH_NAMES = ("rise", "range_peak", "voiced_peak", "voiced_change")


def pitch_features(pitch: np.ndarray, prange: np.ndarray, voiced: np.ndarray,
                   times: np.ndarray, peak: float) -> np.ndarray:
    """rise: pitch at the peak minus before (semitones, relative); range_peak: pitch swing at the
    peak; voiced_peak / voiced_change: how much voice there is at the peak, and vs before."""
    b, p = _mask(times, peak, -10, -2), _mask(times, peak, -2, 2)
    vp = _nanmean(voiced[p])
    return np.array([
        _nanmedian(pitch[p]) - _nanmedian(pitch[b]),
        _nanmean(prange[p]),
        vp,
        vp - _nanmean(voiced[b]),
    ])


TIMING_NAMES = ("friends_before", "friends_after", "overlap", "switches", "mic_at_peak")


def cross_track(db_mic: np.ndarray, db_friends: np.ndarray, times: np.ndarray, peak: float) -> np.ndarray:
    """Back-and-forth between the user's mic track and the friends' track: did friends speak in
    the 3 s before / 5 s after the peak, how often both talk at once, how often the active side
    switches, and whether the mic is active at the peak. Track level only."""
    n = min(db_mic.size, db_friends.size, times.size)
    am, af, t = activity(db_mic[:n]), activity(db_friends[:n]), times[:n]

    def share(a: np.ndarray, lo: float, hi: float) -> float:
        m = _mask(t, peak, lo, hi)
        return float(a[m].mean()) if m.any() else np.nan

    solo = np.where(am & ~af, 1, np.where(af & ~am, 2, 0))
    seq = solo[solo > 0]
    return np.array([
        share(af, -3, 0),
        share(af, 0, 5),
        float((am & af).mean()) if n else np.nan,
        float(np.count_nonzero(np.diff(seq) != 0)) if seq.size > 1 else 0.0,
        share(am, -2, 2),
    ])


LEVEL_NAMES = ("abs_peak_db", "peak_vs_speech")


def above_silence(db: np.ndarray) -> np.ndarray:
    """Frames above digital silence (the score file floors silence at DB_FLOOR)."""
    return np.isfinite(db) & (db > DB_FLOOR + SILENCE_MARGIN_DB)


def active_share(db: np.ndarray) -> float:
    """Share of a whole track's frames above digital silence; NaN for an empty track."""
    return float(above_silence(db).mean()) if db.size else np.nan


def level_features(db: np.ndarray, times: np.ndarray, peak: float) -> np.ndarray:
    """From a WHOLE track (score file): abs_peak_db = loudest non-silent frame within ±2 s of the
    peak (absolute dBFS); peak_vs_speech = that minus the recording's typical level (median of
    its non-silent frames). Silent frames are ignored; NaN when there is nothing to measure."""
    act = above_silence(db)
    pk = _mask(times, peak, -2, 2) & act
    if not pk.any():
        return np.array([np.nan, np.nan])
    peak_db = float(db[pk].max())
    return np.array([peak_db, peak_db - float(np.median(db[act]))])


def class_peaks(class_probs: dict[str, np.ndarray], times: np.ndarray, peak: float,
                names: list[str]) -> np.ndarray:
    """Highest YAMNet probability of each class within ±2 s of the peak (from the score file)."""
    m = _mask(times, peak, -2, 2)
    return np.array([float(class_probs[n][m].max()) if m.any() and n in class_probs else np.nan
                     for n in names])
