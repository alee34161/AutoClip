"""Labels and labeled-moment embeddings (synthetic media only)."""

import json
from pathlib import Path

import numpy as np
import pytest

from autoclip.label_gui import clip_path
from autoclip.labels import (
    Candidate, LabelError, LabelStore, embed_moment, embedding_path, has_embedding,
    list_recordings, load_candidates, needs_embedding, pending_embeddings, read_audio_segment,
    save_embedding,
)
from autoclip.paths import UnsafePathError
from conftest import burst_expr, make_video, needs_ffmpeg, needs_model, quiet_expr

EXTS = (".mp4", ".mkv")
from autoclip.labels import EMB_VERSION  # noqa: E402


def write_candidates(labels_dir: Path, stem: str, recording: Path, clips: list[dict], tracks=(1, 2)):
    d = labels_dir / stem
    d.mkdir(parents=True, exist_ok=True)
    size = recording.stat().st_size if recording.exists() else 0
    (d / "candidates.json").write_text(json.dumps({
        "version": 1, "recording": str(recording), "recording_size": size, "duration": 60.0,
        "score_tracks": list(tracks), "created": "2026-12-14T00:00:00+00:00", "clips": clips,
    }), encoding="utf-8")


CLIPS = [
    {"set": "main", "rank": 1, "filename": "01_00-00-30.mp4", "start": 20, "end": 40, "peak_time": 30.2, "score": 0.9},
    {"set": "unsure", "rank": 1, "filename": "01_00-00-45.mp4", "start": 35, "end": 55, "peak_time": 45.0, "score": 0.4},
]


def test_candidates_and_store_roundtrip(tmp_path):
    labels = tmp_path / "labels"
    write_candidates(labels, "night", tmp_path / "night.mp4", CLIPS)
    assert list_recordings(labels) == ["night"]
    cands = load_candidates(labels, "night", EXTS)
    assert [c.key for c in cands.clips] == ["main/01_00-00-30.mp4", "unsure/01_00-00-45.mp4"]

    store = LabelStore(labels, cands)
    store.set(cands.clips[0], "clip")
    store.set(cands.clips[1], "no")
    store.set(cands.clips[1], "include")  # relabel
    again = LabelStore(labels, cands)
    assert again.get("main/01_00-00-30.mp4") == "clip"
    assert again.get("unsure/01_00-00-45.mp4") == "include"
    assert again.counts() == {"clip": 1, "include": 1, "no": 0}
    again.clear("main/01_00-00-30.mp4")
    assert LabelStore(labels, cands).get("main/01_00-00-30.mp4") is None
    with pytest.raises(ValueError):
        again.set(cands.clips[0], "maybe")
    assert not list((labels / "night").glob("*.part"))


def test_bad_candidate_list(tmp_path):
    (tmp_path / "labels" / "x").mkdir(parents=True)
    (tmp_path / "labels" / "x" / "candidates.json").write_text("{nope", encoding="utf-8")
    with pytest.raises(LabelError):
        load_candidates(tmp_path / "labels", "x", EXTS)


@pytest.mark.parametrize("bad", [
    {"set": "..", "filename": "01_00-00-30.mp4"},
    {"set": "main", "filename": "..\\..\\evil.bat"},
    {"set": "main", "filename": "sub/01.mp4"},
    {"set": "main", "filename": "01_00-00-30.bat"},
    {"set": "unsure", "filename": ".."},
])
def test_tampered_candidate_list_refused(tmp_path, bad):
    clip = dict(CLIPS[0], **bad)
    write_candidates(tmp_path / "labels", "night", tmp_path / "night.mp4", [clip])
    with pytest.raises(LabelError):
        load_candidates(tmp_path / "labels", "night", EXTS)


NON_FINITE = [float("inf"), float("-inf"), float("nan")]


@pytest.mark.parametrize("bad", NON_FINITE)
@pytest.mark.parametrize("field", ["start", "end", "peak_time", "score"])
def test_non_finite_clip_values_refused(tmp_path, field, bad):
    """REQ-10 follow-up: inf/-inf/nan (JSON Infinity/NaN) in a clip is refused."""
    write_candidates(tmp_path / "labels", "night", tmp_path / "night.mp4", [dict(CLIPS[0], **{field: bad})])
    with pytest.raises(LabelError):
        load_candidates(tmp_path / "labels", "night", EXTS)


@pytest.mark.parametrize("bad", NON_FINITE)
def test_non_finite_duration_refused(tmp_path, bad):
    write_candidates(tmp_path / "labels", "night", tmp_path / "night.mp4", CLIPS)
    path = tmp_path / "labels" / "night" / "candidates.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["duration"] = bad
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(LabelError):
        load_candidates(tmp_path / "labels", "night", EXTS)


def test_clip_names_must_match_the_tools_own_naming(tmp_path):
    for name in ("01:evil.mp4", "01_00-00-30.mp4:x", "x01_00-00-30.mp4", "01_00-00-30 .mp4"):
        write_candidates(tmp_path / "labels", "night", tmp_path / "night.mp4", [dict(CLIPS[0], filename=name)])
        with pytest.raises(LabelError):
            load_candidates(tmp_path / "labels", "night", EXTS)
    ok = [dict(CLIPS[0], filename="001_100-02-03.MP4")]  # 3-digit rank, 100+ hours, any case
    write_candidates(tmp_path / "labels", "night", tmp_path / "night.mp4", ok)
    assert load_candidates(tmp_path / "labels", "night", EXTS).clips[0].filename == "001_100-02-03.MP4"


def test_saving_retries_while_file_is_busy(tmp_path, monkeypatch):
    """Windows refuses os.replace while another thread reads labels.json: retry, don't lose it."""
    import autoclip.labels as labels_mod

    real_replace, calls = labels_mod.os.replace, []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) <= 2:
            raise PermissionError("in use")
        real_replace(src, dst)

    monkeypatch.setattr(labels_mod.os, "replace", flaky)
    labels = tmp_path / "labels"
    write_candidates(labels, "night", tmp_path / "night.mp4", CLIPS)
    cands = load_candidates(labels, "night", EXTS)
    LabelStore(labels, cands).set(cands.clips[0], "clip")
    assert len(calls) == 3 and LabelStore(labels, cands).get(cands.clips[0].key) == "clip"


def test_temp_names_differ_per_thread(tmp_path):
    import threading

    from autoclip.labels import _part_path

    names = []
    t = threading.Thread(target=lambda: names.append(_part_path(tmp_path / "a.npz")))
    t.start()
    t.join()
    names.append(_part_path(tmp_path / "a.npz"))
    assert names[0] != names[1] and all(n.name.endswith(".part") for n in names)


def test_recording_type_must_be_allowed(tmp_path):
    clip = dict(CLIPS[0], filename="01_00-00-30.m3u")
    write_candidates(tmp_path / "labels", "night", tmp_path / "night.m3u", [clip])
    with pytest.raises(LabelError, match="not a"):
        load_candidates(tmp_path / "labels", "night", EXTS)


def test_needs_embedding_only_while_labeled(tmp_path):
    labels = tmp_path / "labels"
    write_candidates(labels, "night", tmp_path / "night.mp4", CLIPS)
    cands = load_candidates(labels, "night", EXTS)
    key = cands.clips[0].key
    assert not needs_embedding(labels, cands, key)  # not labeled
    store = LabelStore(labels, cands)
    store.set(cands.clips[0], "no")
    assert needs_embedding(labels, cands, key)
    store.clear(key)  # cleared before the background job ran -> skipped
    assert not needs_embedding(labels, cands, key)
    store.set(cands.clips[0], "clip")
    save_embedding(labels, "night", key, {"a": np.zeros(1)})  # old format (no version)
    assert needs_embedding(labels, cands, key)  # -> recomputed
    save_embedding(labels, "night", key, {"version": np.int16(EMB_VERSION), "a": np.zeros(1)})
    assert not needs_embedding(labels, cands, key)  # current format saved


def test_outdated_saved_data_is_pending_for_recompute(tmp_path):
    from autoclip.labels import embedding_version

    labels = tmp_path / "labels"
    write_candidates(labels, "night", tmp_path / "night.mp4", CLIPS)
    cands = load_candidates(labels, "night", EXTS)
    store = LabelStore(labels, cands)
    for c in cands.clips:
        store.set(c, "clip")
    save_embedding(labels, "night", cands.clips[0].key, {"a": np.zeros(1)})  # v1
    save_embedding(labels, "night", cands.clips[1].key, {"version": np.int16(EMB_VERSION)})
    assert embedding_version(labels, "night", cands.clips[0].key) == 1
    assert embedding_version(labels, "night", cands.clips[1].key) == EMB_VERSION
    assert embedding_version(labels, "night", "main/none.mp4") == 0
    assert [c.key for c in pending_embeddings(store)] == [cands.clips[0].key]
    for junk in (b"", b"PK\x03\x04truncated"):  # unreadable -> outdated -> recomputed
        embedding_path(labels, "night", cands.clips[1].key).write_bytes(junk)
        assert embedding_version(labels, "night", cands.clips[1].key) == 0
    assert len(pending_embeddings(store)) == 2


def test_clearing_a_label_deletes_its_embedding(tmp_path):
    from autoclip.labels import clear_label

    labels = tmp_path / "labels"
    write_candidates(labels, "night", tmp_path / "night.mp4", CLIPS)
    cands = load_candidates(labels, "night", EXTS)
    store = LabelStore(labels, cands)
    key = cands.clips[0].key
    store.set(cands.clips[0], "clip")
    save_embedding(labels, "night", key, {"a": np.zeros(1)})
    other = cands.clips[1].key
    store.set(cands.clips[1], "no")
    save_embedding(labels, "night", other, {"a": np.zeros(1)})
    clear_label(store, key)
    assert store.get(key) is None and not has_embedding(labels, "night", key)
    assert has_embedding(labels, "night", other)  # only that moment's file
    clear_label(store, key)  # clearing again (no file) is harmless


def test_clear_label_survives_worker_saving_mid_clear(tmp_path, monkeypatch):
    """The worker saves the embedding right between clear_label's first delete and the clear."""
    from autoclip.labels import clear_label

    labels = tmp_path / "labels"
    write_candidates(labels, "night", tmp_path / "night.mp4", CLIPS)
    cands = load_candidates(labels, "night", EXTS)
    store = LabelStore(labels, cands)
    key = cands.clips[0].key
    store.set(cands.clips[0], "clip")
    real_clear = store.clear

    def clear_after_worker_saved(k):
        save_embedding(labels, "night", k, {"a": np.zeros(1)})  # worker wins the race
        real_clear(k)

    monkeypatch.setattr(store, "clear", clear_after_worker_saved)
    clear_label(store, key)
    assert LabelStore(labels, cands).get(key) is None
    assert not has_embedding(labels, "night", key)  # no embedding without a label


def test_embedding_not_kept_if_label_cleared_meanwhile(tmp_path):
    from autoclip.labels import save_embedding_if_labeled

    labels = tmp_path / "labels"
    write_candidates(labels, "night", tmp_path / "night.mp4", CLIPS)
    cands = load_candidates(labels, "night", EXTS)
    key = cands.clips[0].key
    assert not save_embedding_if_labeled(labels, cands, key, {"a": np.zeros(1)})
    assert not has_embedding(labels, "night", key)
    LabelStore(labels, cands).set(cands.clips[0], "include")
    assert save_embedding_if_labeled(labels, cands, key, {"a": np.zeros(1)})
    assert has_embedding(labels, "night", key)


def test_counts_ignore_labels_not_in_current_list(tmp_path):
    labels = tmp_path / "labels"
    write_candidates(labels, "night", tmp_path / "night.mp4", CLIPS)
    cands = load_candidates(labels, "night", EXTS)
    LabelStore(labels, cands).set(cands.clips[1], "clip")
    write_candidates(labels, "night", tmp_path / "night.mp4", CLIPS[:1])  # re-run dropped clip 2
    store = LabelStore(labels, load_candidates(labels, "night", EXTS))
    assert store.counts() == {"clip": 0, "include": 0, "no": 0} and store.current_keys() == []


def test_clip_path_and_embedding_path(tmp_path):
    main = Candidate("main", 1, "01_00-00-30.mp4", 20, 40, 30, 0.9)
    unsure = Candidate("unsure", 2, "02_00-01-00.mp4", 50, 70, 60, 0.3)
    review = tmp_path / "review"
    assert clip_path(review, "night", main) == review / "night" / "01_00-00-30.mp4"
    assert clip_path(review, "night", unsure) == review / "night" / "unsure" / "02_00-01-00.mp4"
    p = embedding_path(tmp_path, "night", unsure.key)
    assert p.parent.name == "embeddings" and p.name == "unsure__02_00-01-00.mp4.npz"
    with pytest.raises(UnsafePathError):
        save_embedding(tmp_path / "labels", "../../escape", "main/x", {"a": np.zeros(1)})


@needs_ffmpeg
def test_read_audio_segment_length(tmp_path):
    rec = make_video(tmp_path / "s.mp4", 30, [quiet_expr(), burst_expr(10, 12)])
    x = read_audio_segment(rec, 1, 5.0, 10.0)
    assert x.dtype == np.float32 and abs(x.size - 10 * 16000) <= 1600
    assert np.abs(x).max() > 0.3  # the loud tone is inside the segment


@needs_ffmpeg
@needs_model
def test_embed_labeled_moments(tmp_path, yamnet):
    rec = make_video(tmp_path / "night.mp4", 60, [quiet_expr(), burst_expr(28, 32), quiet_expr()])
    labels = tmp_path / "labels"
    write_candidates(labels, "night", rec, CLIPS)
    cands = load_candidates(labels, "night", EXTS)
    store = LabelStore(labels, cands)
    store.set(cands.clips[0], "clip")
    assert [c.key for c in pending_embeddings(store)] == ["main/01_00-00-30.mp4"]

    arrays = embed_moment(yamnet, cands, cands.clips[0], mix_track=0)
    n = arrays["emb_1"].shape[0]
    for a in (1, 2):
        emb, times = arrays[f"emb_{a}"], arrays[f"times_{a}"]
        assert emb.dtype == np.float16 and emb.shape[1] == 1024 and 38 <= emb.shape[0] <= 44
        assert times[0] >= 20.0 and times[-1] <= 41.0
        for name in ("pitch", "pitch_range", "voiced"):
            assert arrays[f"{name}_{a}"].shape == (n,)
    assert arrays[f"db_1"].max() > arrays[f"db_2"].max() + 20  # loud tone only on track 1
    # the 440 Hz tone (28-32 s) is voiced on track 1 (it is also the window's median pitch there)
    tone = (arrays["times_1"] > 28.5) & (arrays["times_1"] < 31.5)
    assert arrays["voiced_1"][tone].mean() > 0.8
    assert int(arrays["version"]) == EMB_VERSION and int(arrays["mix_track"]) == 0
    assert arrays["db_mix"].shape == (n,)
    save_embedding(labels, "night", cands.clips[0].key, arrays)
    assert has_embedding(labels, "night", cands.clips[0].key) and pending_embeddings(store) == []
    with np.load(embedding_path(labels, "night", cands.clips[0].key)) as z:
        assert set(z.files) >= {"version", "peak_time", "start", "tracks", "emb_1", "emb_2",
                                "pitch_1", "voiced_2", "db_mix", "mix_track"}

    no_mix = embed_moment(yamnet, cands, cands.clips[0], mix_track=-1)
    assert "db_mix" not in no_mix and int(no_mix["mix_track"]) == -1
    scored = embed_moment(yamnet, cands, cands.clips[0], mix_track=1)  # a scored track: skipped
    assert "db_mix" not in scored
    absent = embed_moment(yamnet, cands, cands.clips[0], mix_track=5)  # not in the file: skipped
    assert "db_mix" not in absent

    rec.write_bytes(b"changed")  # recording replaced -> refuse
    with pytest.raises(LabelError, match="changed"):
        embed_moment(yamnet, cands, cands.clips[1], mix_track=0)


# -- REQ-21: unlabeled moments whose clip was deleted are hidden in the Label window ------------
# Clip files are empty placeholder files under tmp_path (never real media).

HIDE_CLIPS = [
    {"set": "main", "rank": 1, "filename": "01_00-00-30.mp4", "start": 20, "end": 40, "peak_time": 30.0, "score": 0.9},
    {"set": "main", "rank": 2, "filename": "02_00-01-30.mp4", "start": 80, "end": 100, "peak_time": 90.0, "score": 0.8},
    {"set": "main", "rank": 3, "filename": "03_00-02-30.mp4", "start": 140, "end": 160, "peak_time": 150.0, "score": 0.7},
    {"set": "main", "rank": 4, "filename": "04_00-03-30.mp4", "start": 200, "end": 220, "peak_time": 210.0, "score": 0.6},
    {"set": "unsure", "rank": 1, "filename": "01_00-04-30.mp4", "start": 260, "end": 280, "peak_time": 270.0, "score": 0.4},
    {"set": "unsure", "rank": 2, "filename": "02_00-05-30.mp4", "start": 320, "end": 340, "peak_time": 330.0, "score": 0.3},
]


def _hide_setup(tmp_path, present: bool = True):
    """Candidate list + empty label store. The review folder always exists (REQ-21: a missing
    review folder hides nothing); with present=True every clip file exists as an empty
    placeholder, with present=False the recording's subfolder review/night does not exist."""
    from autoclip.label_gui import clip_path

    labels = tmp_path / "labels"
    write_candidates(labels, "night", tmp_path / "night.mp4", HIDE_CLIPS)
    cands = load_candidates(labels, "night", EXTS)
    store = LabelStore(labels, cands)
    review = tmp_path / "review"
    review.mkdir()
    if present:
        for c in cands.clips:
            p = clip_path(review, "night", c)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"")
    return labels, cands, store, review


def _snapshot(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*")) if p.is_file()}


def test_req21_missing_unlabeled_clip_is_hidden(tmp_path):
    from autoclip.label_gui import deleted_unlabeled

    labels, cands, store, review = _hide_setup(tmp_path)
    assert deleted_unlabeled(review, cands, store) == set()  # all present -> nothing hidden
    gone = [cands.clips[1], cands.clips[4]]  # one main, one unsure
    for c in gone:
        clip_path(review, "night", c).unlink()
    assert deleted_unlabeled(review, cands, store) == {c.key for c in gone}


def test_req21_present_clips_are_not_hidden_even_if_unlabeled(tmp_path):
    from autoclip.label_gui import deleted_unlabeled

    labels, cands, store, review = _hide_setup(tmp_path)
    assert all(store.get(c.key) is None for c in cands.clips)
    assert deleted_unlabeled(review, cands, store) == set()


@pytest.mark.parametrize("label", ["clip", "include", "no"])
def test_req21_missing_but_labeled_clip_is_not_hidden(tmp_path, label):
    from autoclip.label_gui import deleted_unlabeled

    labels, cands, store, review = _hide_setup(tmp_path, present=False)
    store.set(cands.clips[0], label)  # main
    store.set(cands.clips[4], label)  # unsure
    hidden = deleted_unlabeled(review, cands, store)
    assert cands.clips[0].key not in hidden and cands.clips[4].key not in hidden
    assert hidden == {c.key for c in cands.clips} - {cands.clips[0].key, cands.clips[4].key}


def test_req21_mixed_labels_only_unlabeled_missing_are_hidden(tmp_path):
    from autoclip.label_gui import deleted_unlabeled

    labels, cands, store, review = _hide_setup(tmp_path)
    for c, label in zip(cands.clips[:3], ("clip", "include", "no")):
        store.set(c, label)
    for c in cands.clips:  # user deletes every clip in Explorer
        clip_path(review, "night", c).unlink()
    assert deleted_unlabeled(review, cands, store) == {c.key for c in cands.clips[3:]}


def test_req21_unsure_clip_is_looked_up_in_unsure_subfolder(tmp_path):
    from autoclip.label_gui import deleted_unlabeled

    labels, cands, store, review = _hide_setup(tmp_path, present=False)
    main, unsure = cands.clips[0], cands.clips[4]
    # each file sits in the WRONG folder: unsure clip in the main folder, main clip in unsure/
    (review / "night" / "unsure").mkdir(parents=True)
    (review / "night" / unsure.filename).write_bytes(b"")
    (review / "night" / "unsure" / main.filename).write_bytes(b"")
    hidden = deleted_unlabeled(review, cands, store)
    assert main.key in hidden and unsure.key in hidden
    # now in the right places
    (review / "night" / main.filename).write_bytes(b"")
    (review / "night" / "unsure" / unsure.filename).write_bytes(b"")
    hidden = deleted_unlabeled(review, cands, store)
    assert main.key not in hidden and unsure.key not in hidden


def test_req21_same_filename_in_main_and_unsure_checked_separately(tmp_path):
    """main/01_... and unsure/01_... can share a file name; deleting one hides only that one."""
    from autoclip.label_gui import deleted_unlabeled

    labels = tmp_path / "labels"
    same = [dict(HIDE_CLIPS[0]), dict(HIDE_CLIPS[0], set="unsure", score=0.4)]
    write_candidates(labels, "night", tmp_path / "night.mp4", same)
    cands = load_candidates(labels, "night", EXTS)
    store = LabelStore(labels, cands)
    review = tmp_path / "review"
    (review / "night" / "unsure").mkdir(parents=True)
    (review / "night" / "01_00-00-30.mp4").write_bytes(b"")
    assert deleted_unlabeled(review, cands, store) == {"unsure/01_00-00-30.mp4"}


def test_req21_reappearing_clip_shows_again(tmp_path):
    from autoclip.label_gui import deleted_unlabeled

    labels, cands, store, review = _hide_setup(tmp_path)
    c = cands.clips[2]
    p = clip_path(review, "night", c)
    before = _snapshot(labels)
    p.unlink()
    assert deleted_unlabeled(review, cands, store) == {c.key}
    p.write_bytes(b"")  # restored from the Recycle Bin
    assert deleted_unlabeled(review, cands, store) == set()
    p.unlink()
    assert deleted_unlabeled(review, cands, store) == {c.key}
    assert _snapshot(labels) == before  # no "hidden"/"ignored" state stored anywhere


def test_req21_whole_recording_folder_deleted_hides_all_unlabeled(tmp_path):
    from autoclip.label_gui import deleted_unlabeled

    labels, cands, store, review = _hide_setup(tmp_path, present=False)
    store.set(cands.clips[0], "clip")
    assert not (review / "night").exists()
    assert deleted_unlabeled(review, cands, store) == {c.key for c in cands.clips[1:]}
    assert not (review / "night").exists()  # checking never creates the folder


def test_req21_hiding_writes_nothing_and_adds_no_label(tmp_path):
    from autoclip.label_gui import deleted_unlabeled

    labels, cands, store, review = _hide_setup(tmp_path)
    store.set(cands.clips[0], "include")
    clip_path(review, "night", cands.clips[0]).unlink()  # labeled + deleted
    clip_path(review, "night", cands.clips[1]).unlink()  # unlabeled + deleted -> hidden
    labels_before, review_before = _snapshot(labels), _snapshot(review)
    entries_before = json.loads((labels / "night" / "labels.json").read_text(encoding="utf-8"))
    counts_before = store.counts()

    assert deleted_unlabeled(review, cands, store) == {cands.clips[1].key}

    assert _snapshot(labels) == labels_before and _snapshot(review) == review_before
    assert json.loads((labels / "night" / "labels.json").read_text(encoding="utf-8")) == entries_before
    reloaded = LabelStore(labels, cands)
    assert reloaded.get(cands.clips[1].key) is None  # not a "No" label, no "ignored" mark
    assert reloaded.counts() == counts_before == {"clip": 0, "include": 1, "no": 0}
    assert reloaded.current_keys() == [cands.clips[0].key]  # never training data
    assert pending_embeddings(reloaded) == [cands.clips[0]]
    assert not has_embedding(labels, "night", cands.clips[1].key)


def test_req21_without_labels_json_none_is_created(tmp_path):
    from autoclip.label_gui import deleted_unlabeled

    labels, cands, store, review = _hide_setup(tmp_path, present=False)
    assert deleted_unlabeled(review, cands, store) == {c.key for c in cands.clips}
    assert not (labels / "night" / "labels.json").exists()


def test_req21_clip_files_are_only_checked_for_existence(tmp_path, monkeypatch):
    """No clip file is opened or read; only Path.is_file inside the recording's clip folder."""
    import builtins
    import os

    from autoclip.label_gui import deleted_unlabeled
    from autoclip.paths import is_within

    labels, cands, store, review = _hide_setup(tmp_path)
    clip_path(review, "night", cands.clips[0]).unlink()
    probed = []
    real_is_file = Path.is_file

    def record_is_file(self):
        probed.append(self)
        return real_is_file(self)

    def refuse(*a, **k):
        raise AssertionError("a clip file must not be opened or read")

    monkeypatch.setattr(Path, "is_file", record_is_file)
    for name in ("open", "read_bytes", "read_text"):
        monkeypatch.setattr(Path, name, refuse)
    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(os, "startfile", refuse, raising=False)
    assert deleted_unlabeled(review, cands, store) == {cands.clips[0].key}
    assert probed and all(is_within(p, review / "night") for p in probed)


def test_req21_clip_path_outside_clip_folder_is_never_probed(tmp_path, monkeypatch):
    """A hand-built (unvalidated) candidate pointing outside the clip folder is not checked."""
    from autoclip.label_gui import deleted_unlabeled
    from autoclip.labels import CandidateList

    labels, cands, store, review = _hide_setup(tmp_path)
    evil = Candidate("main", 9, "../../outside.mp4", 0, 10, 5, 0.5)
    bad = CandidateList(cands.stem, cands.recording, cands.recording_size, cands.duration,
                        cands.score_tracks, cands.created, cands.clips + (evil,))
    probed = []
    real_is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda self: probed.append(self) or real_is_file(self))
    hidden = deleted_unlabeled(review, bad, LabelStore(labels, bad))
    assert all("outside" not in p.name for p in probed)
    assert hidden <= {c.key for c in bad.clips}


# -- REQ-21 in the Label window (no Tk window: bare LabelWindow with stub widgets) ---------------

class _FakeTree:
    def __init__(self):
        self.rows: list[str] = []

    def delete(self, *iids):
        self.rows = [r for r in self.rows if r not in iids]

    def get_children(self):
        return tuple(self.rows)

    def insert(self, parent, index, iid, values):
        self.rows.append(iid)

    def selection_set(self, iid):
        pass

    def focus(self, iid):
        pass

    def see(self, iid):
        pass

    def focus_set(self):
        pass


class _FakeVar:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


class _FakeStatus:
    def __init__(self):
        self.text = ""

    def config(self, text):
        self.text = text


def _bare_label_window(labels, cands, store, get_review_dir, only_unlabeled=False):
    from collections import Counter

    from autoclip.label_gui import LabelWindow

    w = LabelWindow.__new__(LabelWindow)  # skip the tkinter UI setup
    w.cands, w.store, w.labels_dir = cands, store, labels
    w.get_review_dir = get_review_dir
    w.hidden = set()
    w.pending, w.errors = Counter(), {}
    w.tree, w.status = _FakeTree(), _FakeStatus()
    w.only_unlabeled = _FakeVar(only_unlabeled)
    w.win = None
    return w


@pytest.mark.parametrize("only_unlabeled", [False, True])
def test_req21_window_hides_deleted_unlabeled_regardless_of_checkbox(tmp_path, only_unlabeled):
    labels, cands, store, review = _hide_setup(tmp_path)
    for c, label in zip(cands.clips[:3], ("clip", "include", "no")):
        store.set(c, label)
    for c in (cands.clips[0], cands.clips[3], cands.clips[5]):  # labeled main, unlabeled main + unsure
        clip_path(review, "night", c).unlink()
    w = _bare_label_window(labels, cands, store, lambda: review, only_unlabeled)
    w.fill()
    shown = set(w.tree.get_children())
    hidden = {cands.clips[3].key, cands.clips[5].key}
    assert w.hidden == hidden and not shown & hidden
    assert cands.clips[4].key in shown  # unlabeled, present
    if only_unlabeled:
        assert shown == {cands.clips[4].key}
    else:  # labeled moments stay listed even though clip 0's file is gone
        assert shown == {c.key for c in cands.clips[:3]} | {cands.clips[4].key}


def test_req21_window_status_counts_hidden_moments(tmp_path):
    labels, cands, store, review = _hide_setup(tmp_path)
    w = _bare_label_window(labels, cands, store, lambda: review)
    w.fill()
    assert "hidden" not in w.status.text  # nothing deleted -> no hidden note
    for c in cands.clips[1:4]:
        clip_path(review, "night", c).unlink()
    w.fill()
    assert "3 hidden: clip deleted" in w.status.text
    assert w.status.text.startswith("0/6 labeled")  # hidden moments are not counted as labeled


def test_req21_window_shows_moment_again_when_clip_returns(tmp_path):
    labels, cands, store, review = _hide_setup(tmp_path)
    c = cands.clips[2]
    p = clip_path(review, "night", c)
    p.unlink()
    w = _bare_label_window(labels, cands, store, lambda: review)
    w.fill()
    assert c.key not in w.tree.get_children() and "1 hidden" in w.status.text
    p.write_bytes(b"")
    w.fill()
    assert c.key in w.tree.get_children() and w.hidden == set() and "hidden" not in w.status.text


@pytest.mark.parametrize("review_value", ["relative review", ""])
def test_req21_window_hides_nothing_if_review_dir_invalid(tmp_path, review_value):
    from autoclip.cli import check_review_dir

    labels, cands, store, review = _hide_setup(tmp_path, present=False)  # every clip "missing"
    w = _bare_label_window(labels, cands, store, lambda: check_review_dir(Path(review_value)))
    w.fill()  # no exception
    assert w.hidden == set()
    assert set(w.tree.get_children()) == {c.key for c in cands.clips}
    assert "hidden" not in w.status.text


def test_req21_window_opening_labeled_deleted_clip_says_not_found(tmp_path, monkeypatch):
    import os
    from tkinter import messagebox

    labels, cands, store, review = _hide_setup(tmp_path)
    store.set(cands.clips[0], "clip")
    clip_path(review, "night", cands.clips[0]).unlink()
    shown = []
    for kind in ("showerror", "showinfo", "showwarning"):
        monkeypatch.setattr(messagebox, kind, lambda title, text, _k=kind, **kw: shown.append((_k, text)))

    def no_open(*a, **k):
        raise AssertionError("must not open a missing clip")

    monkeypatch.setattr(os, "startfile", no_open, raising=False)
    w = _bare_label_window(labels, cands, store, lambda: review)
    w.fill()
    assert cands.clips[0].key in w.tree.get_children()
    w.current = lambda: cands.clips[0]
    w.open_clip()
    assert len(shown) == 1 and shown[0][0] == "showinfo" and "Clip not found" in shown[0][1]


def test_req21_missing_review_folder_hides_nothing(tmp_path):
    """Drive unplugged / review folder renamed: nothing is hidden (user decision 2026-12-23)."""
    from autoclip.label_gui import deleted_unlabeled

    labels, cands, store, review = _hide_setup(tmp_path)
    unplugged = tmp_path / "unplugged drive" / "review"
    assert deleted_unlabeled(unplugged, cands, store) == set()
    assert not unplugged.exists()  # checking never creates it
    renamed = tmp_path / "review renamed"
    review.rename(renamed)
    assert deleted_unlabeled(review, cands, store) == set()
    renamed.rename(review)  # folder back -> only now is a deleted clip hidden
    clip_path(review, "night", cands.clips[0]).unlink()
    assert deleted_unlabeled(review, cands, store) == {cands.clips[0].key}


def test_req21_review_folder_path_is_a_file_hides_nothing(tmp_path):
    from autoclip.label_gui import deleted_unlabeled

    labels, cands, store, _ = _hide_setup(tmp_path, present=False)
    not_a_folder = tmp_path / "review.txt"
    not_a_folder.write_bytes(b"")
    assert deleted_unlabeled(not_a_folder, cands, store) == set()


def test_req21_window_missing_review_folder_hides_nothing(tmp_path):
    labels, cands, store, review = _hide_setup(tmp_path)
    w = _bare_label_window(labels, cands, store, lambda: tmp_path / "unplugged drive" / "review")
    w.fill()
    assert w.hidden == set()
    assert set(w.tree.get_children()) == {c.key for c in cands.clips}
    assert "hidden" not in w.status.text


def test_req21_window_refresh_rechecks_current_recording(tmp_path):
    labels, cands, store, review = _hide_setup(tmp_path)
    w = _bare_label_window(labels, cands, store, lambda: review)
    w.rec_box = {}
    w.rec_var = _FakeVar("night")
    w.rec_var.set = lambda v: setattr(w.rec_var, "value", v)
    w.fill()
    assert w.hidden == set() and len(w.tree.get_children()) == 6
    gone = cands.clips[1]
    clip_path(review, "night", gone).unlink()  # deleted in Explorer while the window is open
    w.refresh_recordings()
    assert w.rec_var.get() == "night"  # same recording stays selected
    assert w.hidden == {gone.key} and gone.key not in w.tree.get_children()
    assert "1 hidden: clip deleted" in w.status.text
    clip_path(review, "night", gone).write_bytes(b"")  # restored
    w.refresh_recordings()
    assert w.hidden == set() and gone.key in w.tree.get_children()
    assert "hidden" not in w.status.text


def test_req21_window_unreadable_clip_folder_hides_nothing(tmp_path, monkeypatch):
    """OSError (e.g. permission denied) while checking clips: nothing hidden, list still fills."""
    from autoclip.paths import is_within

    labels, cands, store, review = _hide_setup(tmp_path)
    clip_path(review, "night", cands.clips[0]).unlink()  # would be hidden if readable
    real_is_file = Path.is_file

    def denied(self):
        if is_within(self, review / "night"):
            raise PermissionError(13, "Access is denied", str(self))
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", denied)
    w = _bare_label_window(labels, cands, store, lambda: review)
    w.fill()  # no exception
    assert w.hidden == set()
    assert set(w.tree.get_children()) == {c.key for c in cands.clips}
    assert w.status.text.startswith("0/6 labeled") and "hidden" not in w.status.text
