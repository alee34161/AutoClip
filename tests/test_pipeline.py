"""End-to-end on synthetic recordings (ffmpeg + real YAMNet; synthetic audio only)."""

import hashlib

import pytest

from autoclip.cli import find_recordings, format_summary, run
from autoclip.extract import probe
from conftest import burst_expr, make_config, make_video, needs_ffmpeg, needs_model, quiet_expr

pytestmark = [needs_ffmpeg, needs_model]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns


@pytest.fixture
def cfg():
    # threshold tuned for a short synthetic clip with one loud event
    return make_config(score_tracks=[0, 1], threshold_percentile=50.0, threshold_floor=0.2,
                       pre_seconds=5.0, post_seconds=3.0, disk_margin_gb=0.0, unsure_percentile=100.0)


@pytest.fixture
def sessions(tmp_path):
    src = tmp_path / "ShadowPlay"
    src.mkdir()
    make_video(src / "game 2026.12.01.mp4", 60, [quiet_expr(), burst_expr(30, 32)])
    make_video(src / "single.mkv", 40, [burst_expr(12, 14)])
    (src / "broken.mp4").write_bytes(b"not a video")
    (src / "notes.txt").write_text("ignored")
    (src / "sub").mkdir()
    return src


def test_batch_run(sessions, tmp_path, cfg, yamnet):
    review, work = tmp_path / "review", tmp_path / "work"
    recs = find_recordings(sessions, cfg.recording_extensions)
    assert [r.name for r in recs] == ["broken.mp4", "game 2026.12.01.mp4", "single.mkv"]
    before = {r: digest(r) for r in recs}

    results = {r.recording.name: r for r in run(recs, cfg, review, work, dry_run=False, keep_work=False)}

    assert results["broken.mp4"].status == "error"  # did not stop the batch
    game = results["game 2026.12.01.mp4"]
    assert game.status == "ok" and game.clips_written == 1
    clip = review / "game 2026.12.01" / game.planned[0].filename
    assert clip.name.startswith("01_00-00-3") and clip.suffix == ".mp4"
    assert len(probe(clip).audio_streams) == 2  # both tracks kept
    assert 29.0 <= game.planned[0].clip.peak_time <= 33.0

    single = results["single.mkv"]  # single-track recording scored alone
    assert single.status == "ok" and single.clips_written == 1
    assert (review / "single" / single.planned[0].filename).suffix == ".mkv"
    assert 11.0 <= single.planned[0].clip.peak_time <= 15.0
    # candidate list records the track actually scored ([0]), not config score_tracks ([0, 1])
    from autoclip.labels import load_candidates

    assert load_candidates(tmp_path / "labels", "single", cfg.recording_extensions).score_tracks == (0,)

    assert all(digest(r) == before[r] for r in recs)  # sources untouched
    assert not list(work.rglob("*.wav"))  # temp WAVs cleaned
    assert (work / "game 2026.12.01" / "scores.csv").is_file()
    assert "1 error(s)" in format_summary(list(results.values()), False)

    # re-run: existing subfolders are not touched
    again = run(recs[1:], cfg, review, work, dry_run=False, keep_work=False)
    assert [r.status for r in again] == ["skipped", "skipped"]
    assert len(list((review / "game 2026.12.01").iterdir())) == 1


def test_dry_run_writes_nothing(sessions, tmp_path, cfg, yamnet):
    review, work = tmp_path / "review", tmp_path / "work"
    recs = [sessions / "game 2026.12.01.mp4"]
    results = run(recs, cfg, review, work, dry_run=True, keep_work=False)
    assert results[0].status == "planned" and len(results[0].planned) == 1
    assert not review.exists()
    assert not work.exists() or not any(work.rglob("*"))
    assert not (tmp_path / "labels").exists()  # no candidate list on dry runs


def test_unsure_clips_and_candidate_list(tmp_path, yamnet):
    import json

    # loud tone (no reaction sound) on the scored track: below the main bar, so Unsure only
    rec = make_video(tmp_path / "quiet night.mp4", 60, [quiet_expr(), burst_expr(30, 33)])
    cfg = make_config(score_tracks=[0, 1], threshold_floor=0.6, unsure_percentile=90.0,
                      pre_seconds=5.0, post_seconds=3.0, disk_margin_gb=0.0)
    review, work = tmp_path / "review", tmp_path / "work"
    (r,) = run([rec], cfg, review, work, dry_run=False, keep_work=False)
    assert r.status == "ok" and r.clips_written == 0 and r.unsure_written >= 1
    unsure_dir = review / "quiet night" / "unsure"
    assert [p.name for p in (review / "quiet night").iterdir()] == ["unsure"]
    assert any(29.0 <= pc.clip.peak_time <= 34.0 for pc in r.planned_unsure)
    assert sorted(p.name for p in unsure_dir.iterdir()) == sorted(pc.filename for pc in r.planned_unsure)

    cand = json.loads((tmp_path / "labels" / "quiet night" / "candidates.json").read_text(encoding="utf-8"))
    assert cand["recording"] == str(rec.resolve()) and cand["score_tracks"] == [0, 1]
    assert {c["set"] for c in cand["clips"]} == {"unsure"}
    assert len(cand["clips"]) == r.unsure_written
    from autoclip.labels import load_candidates  # the Label view can read what the run wrote

    assert len(load_candidates(tmp_path / "labels", "quiet night", cfg.recording_extensions).clips) \
        == r.unsure_written

    # the recording's folder now has files -> a re-run skips it
    (again,) = run([rec], cfg, review, work, dry_run=False, keep_work=False)
    assert again.status == "skipped"


def test_unconfirmed_tracks_refused_for_two_track_recording(sessions, tmp_path, yamnet):
    cfg = make_config(score_tracks=[], disk_margin_gb=0.0)
    results = run([sessions / "game 2026.12.01.mp4"], cfg, tmp_path / "r", tmp_path / "w", False, False)
    assert results[0].status == "error" and "not set" in results[0].message
    assert not (tmp_path / "r").exists()


def test_obs_layout_scores_only_listed_tracks(tmp_path, yamnet):
    # track 0 = full mix with a loud game explosion at 15 s (must NOT trigger),
    # track 1 = Discord with a reaction at 40 s, track 2 = mic (quiet)
    rec = make_video(tmp_path / "obs session.mkv", 60,
                     [burst_expr(15, 18), burst_expr(40, 42), quiet_expr()])
    cfg = make_config(score_tracks=[1, 2], threshold_percentile=50.0, threshold_floor=0.2,
                      pre_seconds=5.0, post_seconds=3.0, disk_margin_gb=0.0)
    results = run([rec], cfg, tmp_path / "review", tmp_path / "work", dry_run=True, keep_work=False)
    planned = results[0].planned
    assert len(planned) == 1 and 39.0 <= planned[0].clip.peak_time <= 43.0
    assert planned[0].filename.endswith(".mkv")
