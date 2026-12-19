"""REQ-13: silent friends track note in the run summary (synthetic dB arrays / audio only)."""

from pathlib import Path

import numpy as np
import pytest

from autoclip.cli import format_summary
from autoclip.pipeline import RecordingResult, detect_params, process_recording, silent_friends_note
from autoclip.score import TrackScores
from conftest import burst_expr, make_config, make_video, needs_ffmpeg, needs_model


def track(index, db):
    db = np.asarray(db, dtype=float)
    t = np.arange(db.size) * 0.48
    return TrackScores(index, t, t + 0.4875, db, {"Laughter": np.zeros(db.size)})


def active(n_active, n=100, level=-40.0):
    db = np.full(n, -100.0)
    db[:n_active] = level
    return db


def test_req13_all_silent_friends_track_is_noted():
    note = silent_friends_note([track(1, active(0)), track(2, active(100))], 2, 0.01)
    assert note and "friends" in note and "#1" in note


def test_req13_exactly_at_threshold_is_not_silent():
    tracks = [track(1, active(1, n=100)), track(2, active(100))]  # active exactly 1%
    assert silent_friends_note(tracks, 2, 0.01) == ""
    below = [track(1, active(1, n=101)), track(2, active(101, n=101))]  # just under 1%
    assert silent_friends_note(below, 2, 0.01) != ""


def test_req13_only_the_friends_track_counts():
    assert silent_friends_note([track(1, active(100)), track(2, active(0))], 2, 0.01) == ""  # mic silent
    assert silent_friends_note([track(1, active(50)), track(2, active(100))], 2, 0.01) == ""
    assert silent_friends_note([track(1, active(0)), track(2, active(0))], 2, 0.0) == ""  # 0 = never


@pytest.mark.parametrize("tracks, mic", [
    ([track(1, active(0)), track(2, active(100))], -1),  # mic track unknown
    ([track(1, active(0)), track(2, active(100))], 5),  # mic track not among scored tracks
    ([track(1, active(0))], 1),  # single-track recording: friends track missing
    ([track(1, active(0))], 2),
    ([track(0, active(0)), track(1, active(0)), track(2, active(100))], 2),  # unexpected layout
    ([track(1, []), track(2, active(100))], 2),  # empty friends track
])
def test_req13_missing_or_unknown_layout_no_note_no_crash(tracks, mic):
    assert silent_friends_note(tracks, mic, 0.01) == ""


def test_req13_note_shown_in_run_summary_only_when_set():
    rec = Path("session.mp4")
    noted = RecordingResult(rec, "ok", clips_written=2, note="friends track (audio #1) silent 100% of the time")
    plain = RecordingResult(rec, "ok", clips_written=2)
    text = format_summary([noted, plain], False)
    assert text.count("note:") == 1 and "silent 100% of the time" in text
    assert "2 recording(s)" in text and "4 clip(s)" in text  # counts unaffected


def test_req13_threshold_is_not_a_detection_setting():
    a = make_config()
    b = a.with_overrides(silent_track_active_share=0.9)
    assert detect_params(a) == detect_params(b)


@needs_ffmpeg
@needs_model
def test_req13_note_does_not_change_planned_clips(tmp_path, yamnet):
    # audio #0 = friends (digital silence all session), audio #1 = mic with one loud reaction
    rec = make_video(tmp_path / "solo.mp4", 60, ["0", burst_expr(30, 32)])
    base = make_config(score_tracks=[0, 1], mic_track=1, threshold_percentile=50.0, threshold_floor=0.2,
                       pre_seconds=5.0, post_seconds=3.0, disk_margin_gb=0.0, unsure_percentile=100.0)
    results = []
    for share in (0.01, 0.0):
        cfg = base.with_overrides(silent_track_active_share=share)
        results.append(process_recording(rec, cfg, lambda: yamnet, tmp_path / "review", tmp_path / "work",
                                         dry_run=True, keep_work=False))
    noted, plain = results
    assert noted.note and "#0" in noted.note and plain.note == ""
    assert noted.planned and [(p.filename, p.clip.peak_time) for p in noted.planned] == \
        [(p.filename, p.clip.peak_time) for p in plain.planned]
    assert len(noted.planned_unsure) == len(plain.planned_unsure)
    assert not (tmp_path / "review").exists()
