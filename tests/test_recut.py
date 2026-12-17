"""REQ-10: re-cut the moments labeled Clip with a new pre/post window (synthetic media only)."""

import json
import math
import os
import queue
import threading
import subprocess
import time
from pathlib import Path

import pytest

import autoclip.cut as cut_mod
import autoclip.recut as recut_mod
from autoclip.config import ConfigError
from autoclip.extract import probe
from autoclip.labels import LabelStore, load_candidates
from autoclip.paths import DiskSpaceError, UnsafePathError
from autoclip.recut import (
    RECUT_DIR, RecutClip, RecutError, check_durations, part_path, plan_recut, recut_window,
    run_recut,
)
from conftest import base_config_data, burst_expr, make_config, make_video, needs_ffmpeg, quiet_expr

EXTS = (".mp4", ".mkv")

CLIPS = [
    {"set": "main", "rank": 1, "filename": "01_00-00-30.mp4", "start": 25, "end": 40, "peak_time": 30.0, "score": 0.9},
    {"set": "main", "rank": 2, "filename": "02_00-00-10.mp4", "start": 5, "end": 20, "peak_time": 10.0, "score": 0.8},
    {"set": "main", "rank": 3, "filename": "03_00-00-50.mp4", "start": 45, "end": 60, "peak_time": 50.0, "score": 0.7},
    {"set": "unsure", "rank": 1, "filename": "01_00-00-45.mp4", "start": 40, "end": 55, "peak_time": 45.0, "score": 0.4},
    {"set": "unsure", "rank": 2, "filename": "02_00-00-03.mp4", "start": 0, "end": 13, "peak_time": 3.0, "score": 0.3},
]


def write_candidates(labels_dir: Path, stem: str, recording: Path, clips: list[dict],
                     duration: float = 60.0, size: int | None = None):
    d = labels_dir / stem
    d.mkdir(parents=True, exist_ok=True)
    if size is None:
        size = recording.stat().st_size if recording.exists() else 0
    (d / "candidates.json").write_text(json.dumps({
        "version": 1, "recording": str(recording), "recording_size": size, "duration": duration,
        "score_tracks": [1, 2], "created": "2026-12-14T00:00:00+00:00", "clips": clips,
    }), encoding="utf-8")
    return load_candidates(labels_dir, stem, EXTS)


def labeled(cands, by_name: dict[str, str]) -> dict[str, str]:
    """labels mapping keyed like LabelStore: '<set>/<filename>' -> label."""
    return {c.key: by_name[c.key] for c in cands.clips if c.key in by_name}


def fake_recording(tmp_path: Path, name: str = "night.mp4", content: bytes = b"synthetic") -> Path:
    rec = tmp_path / "rec" / name
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_bytes(content)
    return rec


def fake_cut(calls: list | None = None, fail_for: set[str] = frozenset(), partial: bool = True):
    """Stand-in for cut_clip: writes a small file at dst (the temp name), or fails after
    leaving a partial file when dst's final name is in fail_for."""

    def run(src, dst, start, end, allowed_root):
        dst = Path(dst)
        if calls is not None:
            calls.append((Path(src), dst, start, end, Path(allowed_root)))
        final = dst.name.split(".")[0]
        if any(f.startswith(final + ".") for f in fail_for):
            if partial:
                dst.write_bytes(b"partial")
            raise cut_mod.CutError(f"ffmpeg failed for {dst.name}: boom")
        dst.write_bytes(f"clip {start:.1f}-{end:.1f}".encode())
        return dst

    return run


def tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


# -- durations and window math ---------------------------------------------------------------

@pytest.mark.parametrize("pre,post", [(20, 10), (0, 5), (5, 0), (0.5, 0.25)])
def test_req10_valid_durations_accepted(pre, post):
    check_durations(pre, post)


@pytest.mark.parametrize("pre,post", [(-1, 10), (10, -0.1), (0, 0), (-5, 5), (math.inf, 10),
                                      (10, math.inf), (math.nan, 10), (10, math.nan),
                                      (-math.inf, math.inf)])
def test_req10_invalid_durations_refused(pre, post):
    with pytest.raises(RecutError):
        check_durations(pre, post)


def test_req10_invalid_durations_refused_by_plan_before_anything(tmp_path):
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS)
    lab = {c.key: "clip" for c in cands.clips}
    for pre, post in ((-1, 10), (10, -1), (0, 0)):
        with pytest.raises(RecutError):
            plan_recut(cands, lab, pre, post)


def test_req10_window_is_peak_minus_pre_to_peak_plus_post():
    assert recut_window(30.0, 20.0, 10.0, 60.0) == (10.0, 40.0)
    assert recut_window(30.0, 0.0, 5.0, 60.0) == (30.0, 35.0)


def test_req10_window_clamped_to_zero_and_recording_length():
    assert recut_window(5.0, 20.0, 10.0, 60.0) == (0.0, 15.0)  # start clamped to 0
    assert recut_window(55.0, 20.0, 10.0, 60.0) == (35.0, 60.0)  # end clamped to length
    assert recut_window(5.0, 20.0, 100.0, 60.0) == (0.0, 60.0)  # both


def test_req10_window_uses_peak_not_original_start_end(tmp_path):
    clip = dict(CLIPS[0], start=0, end=59, peak_time=30.0)  # original window far from peak +- x
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), [clip])
    plan = plan_recut(cands, {cands.clips[0].key: "clip"}, 3.0, 4.0)
    assert plan == [RecutClip("01_00-00-30.mp4", 27.0, 34.0)]


# -- Clip-only selection ---------------------------------------------------------------------

def test_req10_only_clip_labels_are_planned(tmp_path):
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS)
    lab = labeled(cands, {
        "main/01_00-00-30.mp4": "clip",
        "main/02_00-00-10.mp4": "include",
        "main/03_00-00-50.mp4": "no",
        "unsure/01_00-00-45.mp4": "clip",
        # unsure/02_00-00-03.mp4 unlabeled
    })
    plan = plan_recut(cands, lab, 20.0, 10.0)
    assert [p.filename for p in plan] == ["01_00-00-30.mp4", "01_00-00-45.mp4"]  # list order
    assert plan[0] == RecutClip("01_00-00-30.mp4", 10.0, 40.0)
    assert plan[1] == RecutClip("01_00-00-45.mp4", 25.0, 55.0)


def test_req10_no_clip_labels_gives_empty_plan(tmp_path):
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS)
    lab = {c.key: "include" for c in cands.clips}
    assert plan_recut(cands, lab, 20.0, 10.0) == []
    assert plan_recut(cands, {}, 20.0, 10.0) == []


def test_req10_plan_works_with_label_store(tmp_path):
    labels = tmp_path / "labels"
    cands = write_candidates(labels, "night", fake_recording(tmp_path), CLIPS)
    store = LabelStore(labels, cands)
    store.set(cands.clips[1], "clip")
    store.set(cands.clips[4], "clip")
    store.set(cands.clips[0], "no")
    plan = plan_recut(cands, {c.key: store.get(c.key) for c in cands.clips}, 20.0, 10.0)
    assert [(p.filename, p.start, p.end) for p in plan] == [
        ("02_00-00-10.mp4", 0.0, 20.0), ("02_00-00-03.mp4", 0.0, 13.0)]


# -- run_recut with a stubbed cutter (no ffmpeg needed) ---------------------------------------

def setup_review(tmp_path, cands):
    """Review folder with the original short clips (main + unsure) as placeholder files."""
    review = tmp_path / "review"
    for c in cands.clips:
        d = review / cands.stem / ("unsure" if c.set == "unsure" else "")
        d.mkdir(parents=True, exist_ok=True)
        (d / c.filename).write_bytes(b"original " + c.key.encode())
    return review


def test_req10_flat_recut_folder_includes_unsure_moments(tmp_path, monkeypatch):
    rec = fake_recording(tmp_path)
    cands = write_candidates(tmp_path / "labels", "night", rec, CLIPS)
    review = setup_review(tmp_path, cands)
    before = tree(review)
    calls = []
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut(calls))
    lab = labeled(cands, {"main/01_00-00-30.mp4": "clip", "unsure/01_00-00-45.mp4": "clip"})
    res = run_recut(cands, plan_recut(cands, lab, 20.0, 10.0), review, 0.0)

    out = review / "night" / RECUT_DIR
    assert res.out_dir == out.resolve()
    assert sorted(res.written) == ["01_00-00-30.mp4", "01_00-00-45.mp4"]
    assert res.skipped == [] and res.errors == []
    assert sorted(p.name for p in out.iterdir()) == ["01_00-00-30.mp4", "01_00-00-45.mp4"]
    assert not (out / "unsure").exists()
    # windows from the plan reach the cutter; source = the recording from candidates.json
    assert [(c[0], c[2], c[3]) for c in calls] == [(rec, 10.0, 40.0), (rec, 25.0, 55.0)]
    # originals untouched: everything that existed before is byte-identical
    after = tree(review)
    assert {k: v for k, v in after.items() if not k.startswith("night\\recut") and
            not k.startswith("night/recut")} == before
    assert rec.read_bytes() == b"synthetic"


def test_req10_written_via_temp_part_name_then_renamed(tmp_path, monkeypatch):
    rec = fake_recording(tmp_path)
    cands = write_candidates(tmp_path / "labels", "night", rec, CLIPS[:1])
    review = tmp_path / "review"
    calls = []
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut(calls))
    monkeypatch.setattr(recut_mod.secrets, "token_hex", lambda n: "abcd1234")
    res = run_recut(cands, plan_recut(cands, {cands.clips[0].key: "clip"}, 5, 5), review, 0.0)
    out = review / "night" / RECUT_DIR
    dst_given = calls[0][1]
    assert dst_given == part_path(out.resolve(), "01_00-00-30.mp4", "abcd1234")
    assert dst_given.name == f"01_00-00-30.{os.getpid()}.abcd1234.part.mp4"  # ext kept for ffmpeg
    assert res.written == ["01_00-00-30.mp4"]
    assert [p.name for p in out.iterdir()] == ["01_00-00-30.mp4"]  # no .part left behind


def test_req10_temp_names_are_unique_per_clip(tmp_path, monkeypatch):
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS)
    review = tmp_path / "review"
    calls = []
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut(calls))
    lab = {c.key: "clip" for c in cands.clips}
    run_recut(cands, plan_recut(cands, lab, 20.0, 10.0), review, 0.0)
    tokens = [c[1].name.split(".")[2] for c in calls]
    assert len(tokens) == 5 and len(set(tokens)) == 5
    assert all(len(t) == 8 and all(ch in "0123456789abcdef" for ch in t) for t in tokens)
    a = part_path(tmp_path, "01_00-00-30.mp4", "aaaa0000")
    assert a != part_path(tmp_path, "01_00-00-30.mp4", "bbbb1111") and a.suffix == ".mp4"


def test_req10_existing_file_in_recut_is_skipped_not_overwritten(tmp_path, monkeypatch):
    rec = fake_recording(tmp_path)
    cands = write_candidates(tmp_path / "labels", "night", rec, CLIPS)
    review = tmp_path / "review"
    out = review / "night" / RECUT_DIR
    out.mkdir(parents=True)
    (out / "01_00-00-30.mp4").write_bytes(b"user's earlier recut")
    calls = []
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut(calls))
    lab = labeled(cands, {"main/01_00-00-30.mp4": "clip", "main/02_00-00-10.mp4": "clip"})
    res = run_recut(cands, plan_recut(cands, lab, 20.0, 10.0), review, 0.0)
    assert res.skipped == ["01_00-00-30.mp4"]
    assert res.written == ["02_00-00-10.mp4"] and res.errors == []
    assert (out / "01_00-00-30.mp4").read_bytes() == b"user's earlier recut"
    assert [c[1].name.split(".")[0] for c in calls] == ["02_00-00-10"]  # never cut the skipped one


def test_req10_all_existing_skipped_does_not_touch_recording(tmp_path, monkeypatch):
    """Everything already re-cut: nothing to write, so the recording isn't needed."""
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS[:1])
    review = tmp_path / "review"
    out = review / "night" / RECUT_DIR
    out.mkdir(parents=True)
    (out / "01_00-00-30.mp4").write_bytes(b"old")
    cands.recording.unlink()  # would be refused if it were checked
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut())
    res = run_recut(cands, plan_recut(cands, {cands.clips[0].key: "clip"}, 5, 5), review, 0.0)
    assert res.skipped == ["01_00-00-30.mp4"] and res.written == [] and res.errors == []
    assert (out / "01_00-00-30.mp4").read_bytes() == b"old"


def test_req10_recut_folder_not_created_when_nothing_to_write(tmp_path, monkeypatch):
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS)
    review = setup_review(tmp_path, cands)
    before = tree(review)
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut())
    res = run_recut(cands, [], review, 0.0)
    assert res.written == res.skipped == res.errors == []
    assert not (review / "night" / RECUT_DIR).exists()
    assert tree(review) == before


def test_req10_peak_outside_recording_is_an_error_not_a_file(tmp_path, monkeypatch):
    clip = dict(CLIPS[0], peak_time=100.0)  # past the 60 s recording -> empty window
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), [clip])
    review = tmp_path / "review"
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut())
    res = run_recut(cands, plan_recut(cands, {cands.clips[0].key: "clip"}, 20, 10), review, 0.0)
    assert res.written == [] and len(res.errors) == 1
    assert not (review / "night" / RECUT_DIR).exists()


@pytest.mark.parametrize("problem", ["missing", "size"])
def test_req10_refused_when_recording_missing_or_changed(tmp_path, monkeypatch, problem):
    rec = fake_recording(tmp_path)
    cands = write_candidates(tmp_path / "labels", "night", rec, CLIPS)
    review = setup_review(tmp_path, cands)
    before = tree(review)
    if problem == "missing":
        rec.unlink()
    else:
        rec.write_bytes(b"synthetic but longer")  # size differs from recording_size
    calls = []
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut(calls))
    lab = {c.key: "clip" for c in cands.clips}
    with pytest.raises(RecutError):
        run_recut(cands, plan_recut(cands, lab, 20.0, 10.0), review, 0.0)
    assert calls == []
    assert not (review / "night" / RECUT_DIR).exists()
    assert tree(review) == before


def test_req10_refused_when_disk_space_too_low(tmp_path, monkeypatch):
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS)
    review = setup_review(tmp_path, cands)
    before = tree(review)
    calls = []
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut(calls))
    with pytest.raises(DiskSpaceError):
        run_recut(cands, plan_recut(cands, {cands.clips[0].key: "clip"}, 20, 10), review, 1e9)
    assert calls == [] and not (review / "night" / RECUT_DIR).exists()
    assert tree(review) == before


def test_req10_one_failure_does_not_stop_others_and_leaves_no_partial(tmp_path, monkeypatch):
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS)
    review = setup_review(tmp_path, cands)
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut(fail_for={"02_00-00-10.mp4"}))
    lab = labeled(cands, {"main/01_00-00-30.mp4": "clip", "main/02_00-00-10.mp4": "clip",
                          "main/03_00-00-50.mp4": "clip"})
    res = run_recut(cands, plan_recut(cands, lab, 20.0, 10.0), review, 0.0)
    out = review / "night" / RECUT_DIR
    assert res.written == ["01_00-00-30.mp4", "03_00-00-50.mp4"]
    assert len(res.errors) == 1 and res.errors[0].startswith("02_00-00-10.mp4")
    assert sorted(p.name for p in out.iterdir()) == ["01_00-00-30.mp4", "03_00-00-50.mp4"]
    # the original short clip with that name is untouched
    assert (review / "night" / "02_00-00-10.mp4").read_bytes() == b"original main/02_00-00-10.mp4"


def test_req10_ffmpeg_failure_deletes_only_its_temp_file(tmp_path, monkeypatch):
    """Real cut_clip, subprocess.run faked: ffmpeg writes a partial file then fails."""
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS)
    review = tmp_path / "review"
    out = review / "night" / RECUT_DIR
    out.mkdir(parents=True)
    (out / "unrelated.txt").write_bytes(b"keep me")
    other_part = out / "02_00-00-10.99999.part.mp4"  # someone else's temp-like file
    other_part.write_bytes(b"not ours")
    cmds = []

    def fake_run(cmd, **kwargs):
        cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"half a clip")
        raise subprocess.CalledProcessError(1, cmd, output="", stderr="disk on fire")

    monkeypatch.setattr(cut_mod.subprocess, "run", fake_run)
    lab = labeled(cands, {"main/01_00-00-30.mp4": "clip", "main/02_00-00-10.mp4": "clip"})
    res = run_recut(cands, plan_recut(cands, lab, 20.0, 10.0), review, 0.0)
    assert res.written == [] and len(res.errors) == 2
    assert len(cmds) == 2  # second clip still attempted
    assert sorted(p.name for p in out.iterdir()) == ["02_00-00-10.99999.part.mp4", "unrelated.txt"]
    assert other_part.read_bytes() == b"not ours"


def test_req10_ffmpeg_command_is_safe_stream_copy(tmp_path, monkeypatch):
    rec = fake_recording(tmp_path)
    cands = write_candidates(tmp_path / "labels", "night", rec, CLIPS[:1])
    review = tmp_path / "review"
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append((cmd, kwargs))
        Path(cmd[-1]).write_bytes(b"clip")

    monkeypatch.setattr(cut_mod.subprocess, "run", fake_run)
    res = run_recut(cands, plan_recut(cands, {cands.clips[0].key: "clip"}, 20, 10), review, 0.0)
    assert res.written == ["01_00-00-30.mp4"]
    cmd, kwargs = seen[0]
    assert isinstance(cmd, list) and not kwargs.get("shell")
    assert kwargs.get("check") is True
    assert "-nostdin" in cmd and "-n" in cmd and "-y" not in cmd
    i = cmd.index("-map")
    assert cmd[i + 1] == "0" and cmd[cmd.index("-c") + 1] == "copy"
    assert cmd[cmd.index("-protocol_whitelist") + 1] == "file"
    assert cmd[cmd.index("-i") + 1] == str(rec)
    assert cmd[cmd.index("-ss") + 1] == "10.000" and cmd[cmd.index("-to") + 1] == "40.000"


def test_req10_preexisting_part_file_is_never_touched(tmp_path, monkeypatch):
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS)
    review = tmp_path / "review"
    out = review / "night" / RECUT_DIR
    out.mkdir(parents=True)
    stale = part_path(out.resolve(), "01_00-00-30.mp4", "deadbeef")
    stale.write_bytes(b"someone else's temp")
    calls = []
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut(calls))
    monkeypatch.setattr(recut_mod.secrets, "token_hex", lambda n: "deadbeef")  # force a clash
    lab = labeled(cands, {"main/01_00-00-30.mp4": "clip", "main/02_00-00-10.mp4": "clip"})
    res = run_recut(cands, plan_recut(cands, lab, 20.0, 10.0), review, 0.0)
    assert stale.read_bytes() == b"someone else's temp"
    assert not (out / "01_00-00-30.mp4").exists()
    assert len(res.errors) == 1 and res.errors[0].startswith("01_00-00-30.mp4")
    assert res.written == ["02_00-00-10.mp4"]
    assert [c[1].name.split(".")[0] for c in calls] == ["02_00-00-10"]


def test_req10_final_file_appearing_during_cut_is_kept(tmp_path, monkeypatch):
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS[:1])
    review = tmp_path / "review"
    out = review / "night" / RECUT_DIR
    inner = fake_cut()

    def racing_cut(src, dst, start, end, root):
        (out / "01_00-00-30.mp4").write_bytes(b"appeared meanwhile")
        return inner(src, dst, start, end, root)

    monkeypatch.setattr(recut_mod, "cut_clip", racing_cut)
    res = run_recut(cands, plan_recut(cands, {cands.clips[0].key: "clip"}, 5, 5), review, 0.0)
    assert res.written == [] and len(res.errors) == 1
    assert (out / "01_00-00-30.mp4").read_bytes() == b"appeared meanwhile"
    assert [p.name for p in out.iterdir()] == ["01_00-00-30.mp4"]  # temp file removed


def test_req10_unsafe_stem_refused(tmp_path, monkeypatch):
    from dataclasses import replace

    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS[:1])
    evil = replace(cands, stem="..\\..\\escape")
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut())
    with pytest.raises(UnsafePathError):
        run_recut(evil, plan_recut(evil, {evil.clips[0].key: "clip"}, 5, 5), tmp_path / "review", 0.0)
    assert not (tmp_path / "escape").exists()


# -- real ffmpeg on a synthetic video --------------------------------------------------------

@needs_ffmpeg
def test_req10_real_recut_on_synthetic_video(tmp_path):
    (tmp_path / "rec").mkdir()
    rec = make_video(tmp_path / "rec" / "night.mp4", 20, [quiet_expr(), burst_expr(8, 10)])
    rec_bytes = rec.read_bytes()
    clips = [
        {"set": "main", "rank": 1, "filename": "01_00-00-09.mp4", "start": 7, "end": 12, "peak_time": 9.0, "score": 0.9},
        {"set": "unsure", "rank": 1, "filename": "01_00-00-02.mp4", "start": 0, "end": 5, "peak_time": 2.0, "score": 0.4},
        {"set": "main", "rank": 2, "filename": "02_00-00-15.mp4", "start": 13, "end": 18, "peak_time": 15.0, "score": 0.5},
    ]
    cands = write_candidates(tmp_path / "labels", "night", rec, clips, duration=20.0)
    review = setup_review(tmp_path, cands)
    before = tree(review)
    lab = labeled(cands, {"main/01_00-00-09.mp4": "clip", "unsure/01_00-00-02.mp4": "clip",
                          "main/02_00-00-15.mp4": "include"})
    plan = plan_recut(cands, lab, 6.0, 4.0)
    assert [(p.start, p.end) for p in plan] == [(3.0, 13.0), (0.0, 6.0)]  # second clamped at 0
    res = run_recut(cands, plan, review, 0.0)
    out = review / "night" / RECUT_DIR
    assert sorted(res.written) == ["01_00-00-02.mp4", "01_00-00-09.mp4"] and res.errors == []
    assert sorted(p.name for p in out.iterdir()) == ["01_00-00-02.mp4", "01_00-00-09.mp4"]
    long_clip = probe(out / "01_00-00-09.mp4")
    assert len(long_clip.audio_streams) == 2  # all tracks kept
    assert 8.0 <= long_clip.duration <= 14.0  # ~10 s, keyframe snapping may extend it
    assert len(probe(out / "01_00-00-02.mp4").audio_streams) == 2
    after = tree(review)
    assert {k: v for k, v in after.items() if "recut" not in k} == before  # originals unchanged
    assert rec.read_bytes() == rec_bytes  # recording unchanged

    first = (out / "01_00-00-09.mp4").read_bytes()
    again = run_recut(cands, plan, review, 0.0)  # second run: all skipped, nothing rewritten
    assert sorted(again.skipped) == ["01_00-00-02.mp4", "01_00-00-09.mp4"] and again.written == []
    assert (out / "01_00-00-09.mp4").read_bytes() == first


# -- background thread in the Label window (no display needed) --------------------------------

class _Stub:
    def __init__(self):
        self.calls = []

    def state(self, s):
        self.calls.append(s)

    def config(self, **kw):
        self.calls.append(kw)


def _bare_window(cands, review, margin):
    from autoclip.label_gui import LabelWindow

    w = LabelWindow.__new__(LabelWindow)  # skip the tkinter UI setup
    w.cands = cands
    w.get_review_dir = lambda: review
    w.disk_margin_gb = margin
    w.recut_events = queue.Queue()
    w.recut_lock = threading.Lock()
    w.win = None
    w.recut_btn = _Stub()
    w.status = _Stub()
    return w


def _wait_event(q):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            return q.get_nowait()
        except queue.Empty:
            time.sleep(0.02)
    raise AssertionError("re-cut thread posted no result")


def _wait_unlocked(lock):
    deadline = time.monotonic() + 10
    while lock.locked() and time.monotonic() < deadline:
        time.sleep(0.02)
    return not lock.locked()


def test_req10_label_window_recut_runs_in_background_thread(tmp_path, monkeypatch):
    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS[:1])
    review = tmp_path / "review"
    threads = []
    inner = fake_cut()

    def cut_in_thread(*a):
        threads.append(threading.current_thread())
        return inner(*a)

    monkeypatch.setattr(recut_mod, "cut_clip", cut_in_thread)
    w = _bare_window(cands, review, 0.0)
    w.start_recut(plan_recut(cands, {cands.clips[0].key: "clip"}, 5, 5))
    assert ["disabled"] in w.recut_btn.calls  # button disabled while running
    kind, result = _wait_event(w.recut_events)
    assert kind == "done" and result.written == ["01_00-00-30.mp4"]
    assert threads and threads[0] is not threading.main_thread()
    assert _wait_unlocked(w.recut_lock)  # released after success


def test_req10_label_window_reports_refusal_as_error_event(tmp_path, monkeypatch):
    rec = fake_recording(tmp_path)
    cands = write_candidates(tmp_path / "labels", "night", rec, CLIPS[:1])
    rec.unlink()
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut())
    w = _bare_window(cands, tmp_path / "review", 0.0)
    w.start_recut(plan_recut(cands, {cands.clips[0].key: "clip"}, 5, 5))
    kind, msg = _wait_event(w.recut_events)
    assert kind == "error" and "RecutError" in msg
    assert not (tmp_path / "review" / "night" / RECUT_DIR).exists()
    assert _wait_unlocked(w.recut_lock)  # released after the error path too


def test_req10_label_window_second_recut_blocked_while_running(tmp_path, monkeypatch):
    from tkinter import messagebox

    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS[:1])
    shown = []
    monkeypatch.setattr(messagebox, "showinfo", lambda *a, **k: shown.append(a))
    calls = []
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut(calls))
    w = _bare_window(cands, tmp_path / "review", 0.0)
    shared = threading.Lock()
    w.recut_lock = shared
    other = _bare_window(cands, tmp_path / "review", 0.0)  # a reopened Label window
    other.recut_lock = shared
    shared.acquire()  # a re-cut is already running
    try:
        for win in (w, other):
            win.start_recut(plan_recut(cands, {cands.clips[0].key: "clip"}, 5, 5))
        time.sleep(0.2)
        assert len(shown) == 2 and "still running" in shown[0][1]
        assert calls == [] and w.recut_events.empty() and other.recut_events.empty()
        assert w.recut_btn.calls == [] and w.status.calls == []
        assert not (tmp_path / "review" / "night" / RECUT_DIR).exists()
        assert shared.locked()  # the blocked attempt didn't release someone else's lock
    finally:
        shared.release()
    w.start_recut(plan_recut(cands, {cands.clips[0].key: "clip"}, 5, 5))  # free again -> runs
    kind, result = _wait_event(w.recut_events)
    assert kind == "done" and result.written == ["01_00-00-30.mp4"]
    assert _wait_unlocked(shared)


# -- config keys ------------------------------------------------------------------------------

def test_req10_config_recut_defaults_in_repo_config():
    cfg = make_config()
    assert cfg.recut_pre_seconds == 20.0 and cfg.recut_post_seconds == 10.0


def test_req10_config_recut_keys_documented_with_comment():
    from autoclip.paths import REPO_ROOT

    lines = (REPO_ROOT / "config.toml").read_text(encoding="utf-8").splitlines()
    for key in ("recut_pre_seconds", "recut_post_seconds"):
        i = next(n for n, line in enumerate(lines) if line.strip().startswith(key + " "))
        above = [l for l in lines[max(0, i - 8):i] if l.strip()]
        assert any(l.lstrip().startswith("#") for l in above), key


@pytest.mark.parametrize("pre,post", [(-1.0, 10.0), (20.0, -0.5), (0.0, 0.0), (math.inf, 10.0),
                                      (20.0, math.inf), (math.nan, 10.0), (20.0, math.nan)])
def test_req10_config_recut_values_validated(pre, post):
    with pytest.raises(ConfigError, match="recut"):
        make_config(recut_pre_seconds=pre, recut_post_seconds=post)


def test_req10_config_recut_edge_values_accepted():
    assert make_config(recut_pre_seconds=0.0, recut_post_seconds=5).recut_post_seconds == 5.0
    assert make_config(recut_pre_seconds=3, recut_post_seconds=0.0).recut_pre_seconds == 3.0


@pytest.mark.parametrize("bad", ["20", True, [20]])
def test_req10_config_recut_must_be_number(bad):
    with pytest.raises(ConfigError, match="must be a number"):
        make_config(recut_pre_seconds=bad)


@pytest.mark.parametrize("key", ["recut_pre_seconds", "recut_post_seconds"])
def test_req10_config_recut_keys_required(key):
    from autoclip.config import parse_config

    data = base_config_data()
    del data[key]
    with pytest.raises(ConfigError, match=key):
        parse_config(data)


@pytest.mark.parametrize("failure", ["review_dir", "thread_start"])
def test_req10_label_window_start_failure_releases_lock(tmp_path, monkeypatch, failure):
    """If the worker never starts, the lock is released and the error is reported."""
    import autoclip.label_gui as label_gui_mod

    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS[:1])
    calls = []
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut(calls))
    w = _bare_window(cands, tmp_path / "review", 0.0)
    finished = []
    w.recut_finished = lambda kind, payload: finished.append((kind, payload))
    if failure == "review_dir":
        def bad_review_dir():
            raise OSError("review folder unavailable")
        w.get_review_dir = bad_review_dir
    else:
        class NoStartThread(threading.Thread):
            def start(self):
                raise RuntimeError("can't start new thread")
        monkeypatch.setattr(label_gui_mod.threading, "Thread", NoStartThread)

    w.start_recut(plan_recut(cands, {cands.clips[0].key: "clip"}, 5, 5))
    assert not w.recut_lock.locked()
    assert len(finished) == 1 and finished[0][0] == "error"
    expected = "OSError" if failure == "review_dir" else "RuntimeError"
    assert finished[0][1].startswith(expected + ":")
    time.sleep(0.1)
    assert calls == [] and w.recut_events.empty()
    assert not (tmp_path / "review" / "night" / RECUT_DIR).exists()


def test_req10_label_window_start_failure_reenables_button_and_shows_error(tmp_path, monkeypatch):
    """Real recut_finished on the start-failure path: button re-enabled, error message shown."""
    from tkinter import messagebox

    cands = write_candidates(tmp_path / "labels", "night", fake_recording(tmp_path), CLIPS[:1])
    monkeypatch.setattr(recut_mod, "cut_clip", fake_cut())
    errors = []
    monkeypatch.setattr(messagebox, "showerror", lambda *a, **k: errors.append(a))
    w = _bare_window(cands, tmp_path / "review", 0.0)
    w.recut_btn.winfo_exists = lambda: True
    w.update_status = lambda: None

    def bad_review_dir():
        raise OSError("review folder unavailable")

    w.get_review_dir = bad_review_dir
    w.start_recut(plan_recut(cands, {cands.clips[0].key: "clip"}, 5, 5))
    assert not w.recut_lock.locked()
    assert w.recut_btn.calls[-1] == ["!disabled"]
    assert len(errors) == 1 and "review folder unavailable" in errors[0][1]
