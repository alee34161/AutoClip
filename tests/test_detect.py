import numpy as np
import pytest

from autoclip.detect import (
    Clip, DetectParams, Peak, PeakGroup, build_windows, combine_tracks, detect,
    effective_threshold, event_peaks, find_events, format_timestamp, merge_peaks,
    find_unsure, moving_average, normalize_loudness, rank_clips, smoothing_width, split_span,
    top_moments, unsure_threshold, weighted_score,
)

HOP = 0.48


def params(**kw) -> DetectParams:
    base = dict(
        class_weights={"Laughter": 1.0, "Music": -0.5},
        loudness_weight=0.5,
        loudness_low_percentile=10.0,
        loudness_high_percentile=99.0,
        smooth_seconds=1.5,
        threshold_percentile=95.0,
        threshold_floor=0.2,
        sensitivity=1.0,
        merge_gap_seconds=30.0,
        pre_seconds=20.0,
        post_seconds=10.0,
    )
    base.update(kw)
    return DetectParams(**base)


def frames(seconds: float) -> np.ndarray:
    n = int(seconds / HOP)
    return np.arange(n) * HOP + 0.4875


def test_loud_burst_in_silence_gives_one_clip_at_right_time():
    times = frames(600)  # 10 minutes
    db = np.full(times.size, -70.0)
    laugh = np.zeros(times.size)
    burst = (times > 300) & (times < 304)
    db[burst] = -10.0
    laugh[burst] = 0.9
    det = detect([{"Laughter": laugh, "Music": np.zeros(times.size)}], [db], times, 600.0, params())
    assert len(det.clips) == 1
    clip = det.clips[0]
    assert 300 <= clip.peak_time <= 304
    assert clip.start == pytest.approx(clip.peak_time - 20.0)
    assert clip.end == pytest.approx(clip.peak_time + 10.0)


def test_silence_gives_no_clips():
    times = frames(120)
    zeros = np.zeros(times.size)
    det = detect([{"Laughter": zeros, "Music": zeros}], [np.full(times.size, -90.0)], times, 120.0, params())
    assert det.clips == []


def test_reaction_on_either_track_counts():
    times = frames(300)
    z = np.zeros(times.size)
    quiet = np.full(times.size, -60.0)
    mic_laugh = z.copy()
    mic_laugh[(times > 100) & (times < 103)] = 1.0
    det = detect(
        [{"Laughter": z, "Music": z}, {"Laughter": mic_laugh, "Music": z}],
        [quiet, quiet], times, 300.0, params(loudness_weight=0.0),
    )
    assert len(det.clips) == 1 and 100 <= det.clips[0].peak_time <= 103
    assert det.winner[np.argmax(det.combined)] == 1


def test_normalize_loudness_is_relative_and_bounded():
    db = np.linspace(-80, -20, 101)
    n = normalize_loudness(db, 10, 90)
    assert n.min() == 0.0 and n.max() == 1.0
    # same shape at a different absolute level -> same normalized values
    np.testing.assert_allclose(normalize_loudness(db - 15, 10, 90), n)
    np.testing.assert_array_equal(normalize_loudness(np.full(10, -40.0), 10, 90), np.zeros(10))


def test_weighted_score_subtracts_negative_weights():
    s = weighted_score(
        {"Laughter": np.array([1.0, 0.0]), "Music": np.array([0.0, 1.0])},
        {"Laughter": 1.0, "Music": -0.5},
        np.array([0.5, 0.5]),
        0.4,
    )
    np.testing.assert_allclose(s, [1.2, -0.3])


def test_combine_tracks_max_and_unequal_lengths():
    c, w = combine_tracks([np.array([1.0, 0.0, 2.0]), np.array([0.5, 3.0])])
    np.testing.assert_array_equal(c, [1.0, 3.0, 2.0])
    np.testing.assert_array_equal(w, [0, 1, 0])


def test_moving_average():
    assert smoothing_width(1.5, HOP) == 3
    assert smoothing_width(0.1, HOP) == 1
    assert smoothing_width(2.0, HOP) % 2 == 1
    np.testing.assert_allclose(moving_average(np.full(7, 2.0), 3), np.full(7, 2.0))
    np.testing.assert_allclose(moving_average(np.array([0, 0, 3.0, 0, 0]), 3), [0, 1, 1, 1, 0])


def test_effective_threshold_floor_percentile_sensitivity():
    scores = np.linspace(0, 1, 101)
    assert effective_threshold(scores, 90, 0.0, 1.0) == pytest.approx(0.9)
    assert effective_threshold(scores, 90, 0.95, 1.0) == pytest.approx(0.95)  # floor wins
    assert effective_threshold(scores, 90, 0.0, 2.0) == pytest.approx(0.45)  # higher = lower bar
    with pytest.raises(ValueError):
        effective_threshold(scores, 90, 0.0, 0.0)


def test_find_events_and_peaks():
    s = np.array([0, 2, 3, 0, 0, 5, 0, 1, 1])
    ev = find_events(s, 0.5)
    assert ev == [(1, 3), (5, 6), (7, 9)]
    peaks = event_peaks(s.astype(float), np.arange(9.0), ev)
    assert [p.time for p in peaks] == [2.0, 5.0, 7.0]


def test_merge_peaks_chains_into_groups():
    peaks = [Peak(10, 1.0), Peak(30, 2.0), Peak(55, 0.5), Peak(200, 1.0)]
    groups = merge_peaks(peaks, 30.0)
    assert groups == [PeakGroup(10, 55, Peak(30, 2.0)), PeakGroup(200, 200, Peak(200, 1.0))]
    assert groups[0].peaks == (Peak(10, 1.0), Peak(30, 2.0), Peak(55, 0.5))
    assert [g.peak for g in merge_peaks(peaks, 0.0)] == peaks
    assert merge_peaks([], 30.0) == []


def single(*peaks):
    return [PeakGroup(p.time, p.time, p) for p in peaks]


def test_build_windows_clamps_and_merges_overlaps():
    clips = build_windows(single(Peak(5, 1.0), Peak(30, 3.0), Peak(100, 1.0), Peak(118, 0.5)), 20, 10, 120)
    assert clips[0] == Clip(0.0, 40.0, 30.0, 3.0)  # clamped at 0, merged with 30 s peak
    assert clips[1] == Clip(80.0, 120.0, 100.0, 1.0)  # clamped at end, 118 merged in


def hectic():
    # a reaction every 20 s from 100 s to 400 s, strongest at 260 s
    return [Peak(float(t), 2.0 if t == 260 else 1.0) for t in range(100, 401, 20)]


def test_hectic_stretch_becomes_one_spanning_clip_without_cap():
    assert build_windows(merge_peaks(hectic(), 30.0), 20, 10, 3600) == [Clip(80.0, 410.0, 260.0, 2.0)]
    assert build_windows(merge_peaks(hectic(), 30.0), 20, 10, 3600, max_len=0) == [Clip(80.0, 410.0, 260.0, 2.0)]


def test_long_group_split_at_strongest_peaks():
    clips = build_windows(merge_peaks(hectic(), 30.0), 20, 10, 3600, max_len=90)
    assert Clip(240.0, 270.0, 260.0, 2.0) in clips  # strongest peak gets a full pre/post clip
    assert all(c.end - c.start <= 30.0 for c in clips)
    assert all(a.end <= b.start for a, b in zip(clips, clips[1:]))  # sorted, no overlaps
    # every peak gets its own clip except 240 s, which is already inside the 240-270 clip
    assert {c.peak_time for c in clips} == {float(t) for t in range(100, 401, 20)} - {240.0}
    assert clips[0].start == 80.0 and clips[-1].end == 410.0


def test_split_skips_peaks_inside_existing_clip():
    clips = split_span([Peak(100, 1.0), Peak(105, 3.0), Peak(150, 0.5)], 20, 10, 0, 1000)
    assert clips == [Clip(85.0, 115.0, 105.0, 3.0), Clip(130.0, 160.0, 150.0, 0.5)]


def test_group_under_cap_stays_whole():
    peaks = [Peak(100, 1.0), Peak(120, 2.0), Peak(140, 1.0)]  # span 80..150 = 70 s
    assert build_windows(merge_peaks(peaks, 30.0), 20, 10, 3600, max_len=90) == [Clip(80.0, 150.0, 120.0, 2.0)]


def test_cap_applies_to_windows_merged_across_groups():
    # groups at 100-150 and 180-230 (30 s apart, not chained): windows 80-160 and 160-240
    # touch and merge into a 160 s span > 90 s -> split
    peaks = [Peak(t, 1.0) for t in (100.0, 125.0, 150.0, 180.0, 205.0, 230.0)]
    clips = build_windows(merge_peaks(peaks, 30.0), 20, 10, 3600, max_len=90)
    assert len(clips) > 1 and all(c.end - c.start <= 30.0 for c in clips)


def test_unsure_threshold():
    s = np.linspace(0, 1, 101)
    assert unsure_threshold(s, 95) == pytest.approx(0.95)
    assert unsure_threshold(s, 100) is None
    assert unsure_threshold(np.zeros(0), 95) is None


def test_find_unsure_skips_peaks_inside_main_clips():
    times = np.arange(0, 600, 0.5)
    s = np.zeros(times.size)
    for t, v in [(100, 0.9), (300, 0.4), (500, 0.45)]:
        s[np.argmin(np.abs(times - t))] = v
    main = [Clip(80.0, 110.0, 100.0, 0.9)]
    unsure = find_unsure(s, times, 0.3, main, 20, 10, 600, 30, 90)
    assert [c.peak_time for c in unsure] == [300.0, 500.0]


def test_detect_puts_weaker_moments_in_unsure():
    times = frames(600)
    z = np.zeros(times.size)
    db = np.full(times.size, -70.0)
    laugh = z.copy()
    laugh[(times > 100) & (times < 103)] = 1.0  # strong reaction -> main
    # loud but no reaction -> unsure only (10 s, so it's within the loudest 1% of frames)
    db[(times > 400) & (times < 410)] = -10.0
    det = detect([{"Laughter": laugh, "Music": z}], [db], times, 600.0,
                 params(threshold_floor=0.52, unsure_percentile=95.0))
    assert len(det.clips) == 1 and 100 <= det.clips[0].peak_time <= 103
    assert len(det.unsure_clips) == 1 and 400 <= det.unsure_clips[0].peak_time <= 410
    none = detect([{"Laughter": laugh, "Music": z}], [db], times, 600.0,
                  params(threshold_floor=0.52, unsure_percentile=100.0))
    assert none.unsure_clips == [] and none.unsure_threshold is None


def test_top_moments_ignores_noise_chaining():
    times = np.arange(0, 300, 0.48)
    rng = np.random.default_rng(0)
    s = 0.001 * rng.random(times.size)
    for t, v in [(62, 0.5), (122, 0.6), (200, 0.4)]:
        s[np.argmin(np.abs(times - t))] = v
    tops = top_moments(s, times, 5, 30.0)
    assert [round(p.time) for p in tops[:3]] == [122, 62, 200]
    assert all(abs(a.time - b.time) >= 30 for a in tops for b in tops if a is not b)


def test_rank_and_names():
    clips = [Clip(0, 30, 10.0, 0.5), Clip(100, 130, 2472.0, 0.9), Clip(200, 230, 3725.4, 0.7)]
    planned = rank_clips(clips, ".mp4")
    assert [p.filename for p in planned] == ["01_00-41-12.mp4", "02_01-02-05.mp4", "03_00-00-10.mp4"]
    many = rank_clips([Clip(i, i + 1, float(i), 1.0) for i in range(120)], ".mkv")
    assert many[0].filename == "001_00-00-00.mkv"


def test_format_timestamp():
    assert format_timestamp(0) == "00-00-00"
    assert format_timestamp(2472.9) == "00-41-12"
    assert format_timestamp(36000) == "10-00-00"
