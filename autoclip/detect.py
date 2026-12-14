"""Turn per-frame scores into ranked clip windows. Small pure functions, no I/O.

Per track:  score = sum(class_weight * prob) + loudness_weight * loudness(0..1, per track)
Combined:   max over tracks, frame by frame
Smoothed:   centered moving average over smooth_seconds
Threshold:  max(threshold_floor, percentile(smoothed, threshold_percentile)) / sensitivity
Events:     runs of frames above threshold; each event's peak = its highest smoothed frame
Merge:      peaks closer than merge_gap_seconds (chained) -> one group
Windows:    [first peak - pre, last peak + post] clamped to the recording; overlapping
            windows merged; spans longer than max_clip_seconds split at their strongest peaks
Rank:       by the strongest peak's score, highest first (it also sets the timestamp)
Unsure:     moments above the recording's unsure_percentile score (no floor) whose peak isn't
            in a main clip; written separately for labeling
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Peak:
    time: float  # seconds into the recording
    score: float


@dataclass(frozen=True)
class Clip:
    start: float
    end: float
    peak_time: float
    score: float


@dataclass(frozen=True)
class PlannedClip:
    rank: int
    filename: str
    clip: Clip


@dataclass(frozen=True)
class DetectParams:
    class_weights: dict[str, float]
    loudness_weight: float
    loudness_low_percentile: float
    loudness_high_percentile: float
    smooth_seconds: float
    threshold_percentile: float
    threshold_floor: float
    sensitivity: float
    merge_gap_seconds: float
    pre_seconds: float
    post_seconds: float
    max_clip_seconds: float = 0.0  # 0 = no cap
    unsure_percentile: float = 100.0  # 100 = no Unsure clips


@dataclass(frozen=True)
class Detection:
    times: np.ndarray  # frame center times (s)
    combined: np.ndarray  # max over tracks, before smoothing
    smoothed: np.ndarray
    winner: np.ndarray  # index into the track list that won each frame
    threshold: float
    groups: list["PeakGroup"]
    clips: list[Clip]
    unsure_threshold: float | None = None
    unsure_clips: list[Clip] = field(default_factory=list)


def normalize_loudness(db: np.ndarray, low_pct: float, high_pct: float) -> np.ndarray:
    """Scale dBFS to 0..1 relative to this track's own low/high percentiles."""
    if db.size == 0:
        return np.zeros(0)
    lo, hi = np.percentile(db, [low_pct, high_pct])
    if hi - lo < 1e-6:
        return np.zeros_like(db, dtype=np.float64)
    return np.clip((db - lo) / (hi - lo), 0.0, 1.0)


def weighted_score(
    class_probs: dict[str, np.ndarray],
    weights: dict[str, float],
    loudness: np.ndarray,
    loudness_weight: float,
) -> np.ndarray:
    """sum(weight * prob) + loudness_weight * loudness, per frame."""
    score = loudness_weight * np.asarray(loudness, dtype=np.float64)
    for name, w in weights.items():
        if w != 0.0:
            score = score + w * class_probs[name]
    return score


def combine_tracks(scores: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Frame-wise max over tracks. Returns (combined, index of the winning track).

    Tracks are aligned by frame index; if lengths differ by a frame, the longer one wins
    the extra frames.
    """
    if not scores:
        raise ValueError("no tracks to combine")
    n = max(s.size for s in scores)
    stack = np.full((len(scores), n), -np.inf)
    for i, s in enumerate(scores):
        stack[i, : s.size] = s
    winner = np.argmax(stack, axis=0)
    return stack[winner, np.arange(n)], winner


def smoothing_width(smooth_seconds: float, hop_seconds: float) -> int:
    """Moving-average width in frames (odd, >= 1)."""
    w = max(1, int(round(smooth_seconds / hop_seconds))) if hop_seconds > 0 else 1
    return w if w % 2 == 1 else w + 1


def moving_average(x: np.ndarray, width: int) -> np.ndarray:
    """Centered moving average; edges average over the frames that exist."""
    if width <= 1 or x.size == 0:
        return x.astype(np.float64, copy=True)
    kernel = np.ones(width)
    sums = np.convolve(x, kernel, mode="same")
    counts = np.convolve(np.ones_like(x, dtype=np.float64), kernel, mode="same")
    return sums / counts


def effective_threshold(scores: np.ndarray, percentile: float, floor: float, sensitivity: float) -> float:
    if sensitivity <= 0:
        raise ValueError("sensitivity must be > 0")
    rel = float(np.percentile(scores, percentile)) if scores.size else 0.0
    return max(floor, rel) / sensitivity


def find_events(scores: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Runs of consecutive frames strictly above threshold, as (start, end_exclusive)."""
    above = np.concatenate(([False], scores > threshold, [False]))
    edges = np.flatnonzero(np.diff(above.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def event_peaks(scores: np.ndarray, times: np.ndarray, events: list[tuple[int, int]]) -> list[Peak]:
    peaks = []
    for a, b in events:
        i = a + int(np.argmax(scores[a:b]))
        peaks.append(Peak(time=float(times[i]), score=float(scores[i])))
    return peaks


@dataclass(frozen=True)
class PeakGroup:
    first: float  # time of the earliest peak in the group
    last: float  # time of the latest peak in the group
    peak: Peak  # strongest peak: sets the clip's rank and timestamp
    peaks: tuple[Peak, ...] = field(default=(), compare=False)  # all peaks, by time

    @property
    def all_peaks(self) -> tuple[Peak, ...]:
        return self.peaks or (self.peak,)


def merge_peaks(peaks: list[Peak], gap: float) -> list[PeakGroup]:
    """Chain peaks whose consecutive spacing is < gap into groups. A group becomes one clip
    spanning all its peaks, so nothing in a burst of reactions is lost."""
    if not peaks:
        return []
    ordered = sorted(peaks, key=lambda p: p.time)
    groups: list[PeakGroup] = []
    members = [ordered[0]]
    for p in ordered[1:]:
        if p.time - members[-1].time < gap:
            members.append(p)
        else:
            groups.append(_group(members))
            members = [p]
    groups.append(_group(members))
    return groups


def _group(members: list[Peak]) -> PeakGroup:
    best = max(members, key=lambda p: p.score)  # ties: earliest
    return PeakGroup(members[0].time, members[-1].time, best, tuple(members))


def split_span(peaks: list[Peak], pre: float, post: float, lo: float, hi: float) -> list[Clip]:
    """Split a too-long span at its strongest peaks: clip the strongest peak, then the
    next-strongest peak not already inside a clip, and so on. A new clip is trimmed so it
    never overlaps an earlier one; each is at most pre + post long."""
    made: list[Clip] = []
    for p in sorted(peaks, key=lambda p: (-p.score, p.time)):
        t = min(max(p.time, lo), hi)
        if any(c.start <= t <= c.end for c in made):
            continue
        start, end = max(lo, t - pre), min(hi, t + post)
        for c in made:
            if c.end <= t:
                start = max(start, c.end)
            if c.start >= t:
                end = min(end, c.start)
        if end > start:
            made.append(Clip(start=start, end=end, peak_time=t, score=p.score))
    return made


def build_windows(
    groups: list[PeakGroup], pre: float, post: float, duration: float, max_len: float = 0.0
) -> list[Clip]:
    """Window [first - pre, last + post] per group, clamped to [0, duration]; overlapping
    windows are merged. A merged span longer than max_len (> 0) is split at its strongest
    peaks (see split_span). Each clip keeps its strongest peak's time and score."""
    spans: list[tuple[float, float, list[Peak]]] = []
    for g in sorted(groups, key=lambda g: g.first):
        start = max(0.0, min(g.first, duration) - pre)
        end = min(duration, max(g.last, 0.0) + post)
        if end <= start:
            continue
        if spans and start <= spans[-1][1]:
            s0, e0, ps = spans[-1]
            spans[-1] = (s0, max(e0, end), ps + list(g.all_peaks))
        else:
            spans.append((start, end, list(g.all_peaks)))

    clips: list[Clip] = []
    for start, end, peaks in spans:
        if max_len <= 0 or end - start <= max_len:
            best = max(peaks, key=lambda p: p.score)  # peaks are in time order: ties -> earliest
            clips.append(Clip(start, end, min(max(best.time, 0.0), duration), best.score))
        else:
            clips.extend(split_span(peaks, pre, post, start, end))
    return sorted(clips, key=lambda c: c.start)


def unsure_threshold(scores: np.ndarray, percentile: float) -> float | None:
    """Bar for Unsure clips: the recording's own percentile score (no floor, no sensitivity).
    None when percentile >= 100 (Unsure turned off)."""
    if percentile >= 100 or scores.size == 0:
        return None
    return float(np.percentile(scores, percentile))


def find_unsure(
    scores: np.ndarray,
    times: np.ndarray,
    threshold: float,
    main: list[Clip],
    pre: float,
    post: float,
    duration: float,
    merge_gap: float,
    max_len: float,
) -> list[Clip]:
    """Moments above the Unsure bar whose peak isn't already inside a main clip."""
    peaks = event_peaks(scores, times, find_events(scores, threshold))
    peaks = [p for p in peaks if not any(c.start <= p.time <= c.end for c in main)]
    return build_windows(merge_peaks(peaks, merge_gap), pre, post, duration, max_len)


def top_moments(scores: np.ndarray, times: np.ndarray, n: int, gap: float) -> list[Peak]:
    """The n strongest moments regardless of threshold (for calibration): repeatedly take the
    highest frame and ignore frames within `gap` seconds of it."""
    remaining = np.asarray(scores, dtype=np.float64).copy()
    out: list[Peak] = []
    while len(out) < n and remaining.size and np.isfinite(remaining).any():
        i = int(np.nanargmax(np.where(np.isfinite(remaining), remaining, -np.inf)))
        out.append(Peak(time=float(times[i]), score=float(scores[i])))
        remaining[np.abs(times - times[i]) < max(gap, 1e-9)] = -np.inf
    return out


def format_timestamp(seconds: float) -> str:
    """HH-MM-SS (Windows-safe, sorts correctly)."""
    s = max(0, int(seconds))
    return f"{s // 3600:02d}-{s % 3600 // 60:02d}-{s % 60:02d}"


def rank_clips(clips: list[Clip], extension: str) -> list[PlannedClip]:
    """Rank by score (highest = 1, ties broken by earlier time); zero-padded names."""
    ordered = sorted(clips, key=lambda c: (-c.score, c.peak_time))
    width = max(2, len(str(len(ordered))))
    ext = extension if extension.startswith(".") else "." + extension
    return [
        PlannedClip(rank=i, filename=f"{i:0{width}d}_{format_timestamp(c.peak_time)}{ext}", clip=c)
        for i, c in enumerate(ordered, start=1)
    ]


def hop_seconds(times: np.ndarray, default: float) -> float:
    if times.size < 2:
        return default
    return float(np.median(np.diff(times)))


def detect(
    track_probs: Sequence[dict[str, np.ndarray]],
    track_db: Sequence[np.ndarray],
    times: np.ndarray,
    duration: float,
    params: DetectParams,
    default_hop: float = 0.48,
) -> Detection:
    """Full detection from per-track class probabilities + loudness to merged clip windows.

    `times` are frame center times for the longest track.
    """
    per_track = [
        weighted_score(
            probs,
            params.class_weights,
            normalize_loudness(db, params.loudness_low_percentile, params.loudness_high_percentile),
            params.loudness_weight,
        )
        for probs, db in zip(track_probs, track_db)
    ]
    combined, winner = combine_tracks(per_track)
    width = smoothing_width(params.smooth_seconds, hop_seconds(times, default_hop))
    smoothed = moving_average(combined, width)
    thr = effective_threshold(smoothed, params.threshold_percentile, params.threshold_floor, params.sensitivity)
    peaks = event_peaks(smoothed, times, find_events(smoothed, thr))
    merged = merge_peaks(peaks, params.merge_gap_seconds)
    clips = build_windows(merged, params.pre_seconds, params.post_seconds, duration, params.max_clip_seconds)
    u_thr = unsure_threshold(smoothed, params.unsure_percentile)
    unsure = [] if u_thr is None else find_unsure(
        smoothed, times, u_thr, clips, params.pre_seconds, params.post_seconds, duration,
        params.merge_gap_seconds, params.max_clip_seconds,
    )
    return Detection(
        times=times, combined=combined, smoothed=smoothed, winner=winner,
        threshold=thr, groups=merged, clips=clips, unsure_threshold=u_thr, unsure_clips=unsure,
    )
