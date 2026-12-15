"""Pitch (voice fundamental frequency) for labeled moments, pure numpy, no I/O.

YIN estimator (de Cheveigné & Kawahara, 2002): difference function, cumulative mean
normalization, absolute threshold, parabolic interpolation. Computed every 10 ms, then
summarized per YAMNet frame as values RELATIVE to the track's own median pitch in the window
(semitones), never absolute pitch (CLAUDE.md §1: pitch relative to a track's own level).
Says nothing about what was said or who said it.
"""

from __future__ import annotations

import numpy as np

# These settings define the saved data format (like the ±10 s window): changing any of them
# requires bumping labels.EMB_VERSION so older saved data is recomputed.
SR = 16000
HOP = 160  # 10 ms
WINDOW = 640  # 40 ms integration window
FMIN = 75.0  # Hz; covers low voices
FMAX = 600.0  # Hz; covers laughter and shouts
THRESHOLD = 0.15  # YIN absolute threshold: lower = stricter voicing
MIN_RMS = 1e-3  # ~ -60 dBFS: quieter frames count as unvoiced


def yin_f0(x: np.ndarray, sr: int = SR, hop: int = HOP, window: int = WINDOW,
           fmin: float = FMIN, fmax: float = FMAX, threshold: float = THRESHOLD) -> np.ndarray:
    """Pitch per hop in Hz (NaN = unvoiced/silent). Frame i starts at sample i * hop."""
    x = np.asarray(x, dtype=np.float64)
    tau_min = max(2, int(sr / fmax))
    tau_max = int(np.ceil(sr / fmin))
    span = window + tau_max
    if x.size < span:
        return np.full(0, np.nan)
    n_frames = 1 + (x.size - span) // hop
    starts = np.arange(n_frames) * hop
    segs = x[starts[:, None] + np.arange(span)[None, :]]  # (frames, span)

    # difference function d(tau) = e0 + e_tau - 2 r(tau), cross term via FFT
    nfft = 1 << int(np.ceil(np.log2(span + window)))
    a = np.fft.rfft(segs[:, :window], nfft)
    b = np.fft.rfft(segs, nfft)
    r = np.fft.irfft(np.conj(a) * b, nfft)[:, : tau_max + 1]
    cs = np.concatenate([np.zeros((n_frames, 1)), np.cumsum(segs**2, axis=1)], axis=1)
    taus = np.arange(tau_max + 1)
    e0 = cs[:, window][:, None]
    e_tau = cs[:, taus + window] - cs[:, taus]
    d = np.maximum(e0 + e_tau - 2 * r, 0.0)

    # cumulative mean normalized difference
    cmnd = np.ones_like(d)
    running = np.cumsum(d[:, 1:], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cmnd[:, 1:] = np.where(running > 0, d[:, 1:] * taus[1:] / running, 1.0)

    f0 = np.full(n_frames, np.nan)
    rms = np.sqrt(e0[:, 0] / window)
    for i in range(n_frames):
        if rms[i] < MIN_RMS:
            continue
        c = cmnd[i]
        below = np.flatnonzero(c[tau_min: tau_max] < threshold)
        if below.size == 0:
            continue
        t = tau_min + below[0]
        while t + 1 < tau_max and c[t + 1] < c[t]:  # walk to the local minimum
            t += 1
        if t == tau_min or t >= tau_max - 1:  # minimum at the range edge: pitch out of range
            continue
        if 1 <= t < tau_max:  # parabolic interpolation around the minimum
            y0, y1, y2 = c[t - 1], c[t], c[t + 1]
            denom = y0 - 2 * y1 + y2
            shift = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
            t_est = t + float(np.clip(shift, -1.0, 1.0))
        else:
            t_est = float(t)
        f0[i] = sr / t_est
    return f0


def frame_summary(f0: np.ndarray, n_frames: int, frame_hop: int, frame_len: int,
                  hop: int = HOP, window: int = WINDOW) -> dict[str, np.ndarray]:
    """Summarize 10 ms pitch values per YAMNet frame (frame k = samples
    [k*frame_hop, k*frame_hop + frame_len)), relative to this track's median pitch here.

    Returns float32 arrays of length n_frames:
      pitch        median pitch in semitones relative to the window's median (NaN if unvoiced)
      pitch_range  p90 - p10 in semitones within the frame (NaN if < 2 voiced values)
      voiced       fraction of 10 ms steps with a pitch (0..1)
    """
    centers = np.arange(f0.size) * hop + window / 2
    voiced_all = f0[np.isfinite(f0)]
    ref = float(np.median(voiced_all)) if voiced_all.size else np.nan
    rel = 12.0 * np.log2(f0 / ref) if np.isfinite(ref) else np.full(f0.size, np.nan)

    pitch = np.full(n_frames, np.nan, dtype=np.float32)
    prange = np.full(n_frames, np.nan, dtype=np.float32)
    voiced = np.zeros(n_frames, dtype=np.float32)
    for k in range(n_frames):
        lo, hi = k * frame_hop, k * frame_hop + frame_len
        sel = (centers >= lo) & (centers < hi)
        if not sel.any():
            continue
        vals = rel[sel]
        ok = vals[np.isfinite(vals)]
        voiced[k] = ok.size / sel.sum()
        if ok.size:
            pitch[k] = np.median(ok)
        if ok.size >= 2:
            prange[k] = np.percentile(ok, 90) - np.percentile(ok, 10)
    return {"pitch": pitch, "pitch_range": prange, "voiced": voiced}
