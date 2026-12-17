"""Classifier phase 3 on synthetic data only (no real labels, audio or embeddings)."""

import json

import numpy as np
import pytest

from autoclip import features as F
from autoclip.classifier import (
    Example, LogisticRegression, build_report, cross_validate, label_weights, load_dataset,
    pairwise, prepare_fold, rule_baseline, track_roles,
)
from autoclip.labels import EMB_VERSION, embedding_path

T = np.arange(42) * 0.48 + 20.4875 - 10  # frame centers around a peak at 20.5 s
PEAK = 20.5


def test_track_roles():
    assert track_roles([1, 2], 2) == {"mic": 2, "friends": 1}
    assert track_roles([0], 2) == {"mic": None, "friends": None}
    assert track_roles([1, 2], -1) == {"mic": None, "friends": None}


def test_loudness_shape_sees_a_sudden_jump():
    db = np.full(T.size, -40.0)
    db[np.abs(T - PEAK) < 1] = -15.0
    jump, peak_vs_window, after_active, bursts = F.loudness_shape(db, T, PEAK)
    assert jump == pytest.approx(25.0) and peak_vs_window == pytest.approx(25.0)
    assert after_active == pytest.approx(0.0) and bursts == 1
    # relative: the same shape 20 dB quieter gives the same inputs
    np.testing.assert_allclose(F.loudness_shape(db - 20, T, PEAK), [jump, peak_vs_window, after_active, bursts])


def test_cross_track_friend_answers_after_mic_reaction():
    mic = np.full(T.size, -60.0)
    friends = np.full(T.size, -60.0)
    mic[np.abs(T - PEAK) < 1] = -20.0
    friends[(T - PEAK > 1) & (T - PEAK < 4)] = -20.0
    before, after, overlap, switches, mic_peak = F.cross_track(mic, friends, T, PEAK)
    assert before == 0.0 and after > 0.4 and overlap == 0.0 and switches == 1
    assert 0.3 < mic_peak < 0.7  # mic active for ~1 s each side of the peak, of the ±2 s window
    alone = F.cross_track(mic, np.full(T.size, -60.0), T, PEAK)
    assert alone[1] == 0.0 and alone[3] == 0  # solo reaction: nobody answers


def test_pitch_features_rise():
    pitch = np.where(np.abs(T - PEAK) < 2, 5.0, 0.0).astype(float)
    voiced = np.where(np.abs(T - PEAK) < 2, 1.0, 0.5)
    rise, rng, vpk, vchg = F.pitch_features(pitch, np.full(T.size, 2.0), voiced, T, PEAK)
    assert rise == pytest.approx(5.0) and rng == pytest.approx(2.0) and vpk == 1.0 and vchg == 0.5


def test_pooled_embeddings_segments_and_edges():
    emb = np.zeros((T.size, F.EMB_DIM))
    emb[T - PEAK >= 2] = 1.0  # "after" segment only
    pooled = F.pooled_embeddings(emb, T, PEAK)
    assert pooled.shape == (3 * F.EMB_DIM,) and pooled[-1] == 1.0 and pooled[0] == 0.0
    near_start = F.pooled_embeddings(emb[T >= PEAK], T[T >= PEAK], PEAK)  # no "before" frames
    assert np.isnan(near_start[0])


def test_label_weights_balance_and_clip_weight():
    y, w = label_weights(["clip", "include", "no", "no", "no"], 2.0)
    assert list(y) == [1, 1, 0, 0, 0]
    assert w[y == 1].sum() == pytest.approx(w[y == 0].sum())
    assert w[0] == pytest.approx(2 * w[1])


def test_logistic_regression_learns_separable_data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((80, 3))
    y = (X[:, 0] > 0).astype(float)
    model = LogisticRegression(0.01).fit(X, y, np.ones(80))
    assert ((model.decision(X) > 0) == (y == 1)).mean() > 0.9
    assert abs(model.coef[0]) > 5 * max(abs(model.coef[1]), abs(model.coef[2]))


def test_pairwise():
    assert pairwise(np.array([3.0, 1.0, 2.0]), ["clip", "no", "no"], ("clip",)) == (2.0, 2)
    assert pairwise(np.array([1.0, 1.0]), ["clip", "no"], ("clip",)) == (0.5, 1)
    assert pairwise(np.array([1.0]), ["no"], ("clip",)) == (0.0, 0)


def fake_example(rec, label, signal, rng):
    g = {"rule": np.array([rng.random()]), "classes": rng.random(4), "loudness": rng.random(8),
         "pitch": rng.random(8), "timing": np.array([signal + 0.1 * rng.random(), 0, 0, 0, 0])}
    return Example(rec, label, g, rng.random(3 * F.EMB_DIM * 2))


def test_cross_validation_finds_a_real_signal_and_beats_random_rules():
    rng = np.random.default_rng(1)
    exs = [fake_example(r, lab, 1.0 if lab != "no" else 0.0, rng)
           for r in (1, 2, 3) for lab in ["clip", "include", "include"] + ["no"] * 6]
    from autoclip.classifier import Dataset, GROUPS
    ds = Dataset(examples=exs, recordings=3)
    full = cross_validate(ds, GROUPS, 2.0, 1.0, 4, "all")
    assert full.rate() > 0.9 and full.pairs == 3 * 3 * 6
    assert rule_baseline(ds).rate() < full.rate()  # rule score here is random noise


def test_prepare_fold_fits_on_training_only_and_handles_missing():
    rng = np.random.default_rng(2)
    train = [fake_example(1, "no", 0, rng) for _ in range(5)]
    test = [fake_example(2, "clip", 0, rng)]
    test[0].groups["timing"][:] = np.nan  # missing inputs -> training mean (0 after scaling)
    Ztr, Zte = prepare_fold(train, test, ("timing", "embeddings"), 3)
    assert Ztr.shape == (5, 5 + 3) and np.isfinite(Zte).all()
    assert np.allclose(Zte[0, :5], 0.0)


def write_recording(labels_dir, work_dir, stem, moments, csv=True):
    """Synthetic saved data for one recording: candidates, labels, v2 npz, optional score file."""
    d = labels_dir / stem
    d.mkdir(parents=True)
    clips, labels = [], {}
    for i, (label, peak) in enumerate(moments, 1):
        fn = f"{i:02d}_00-00-{i:02d}.mp4"
        clips.append({"set": "main", "rank": i, "filename": fn, "start": peak - 10, "end": peak + 10,
                      "peak_time": peak, "score": 0.6})
        labels[f"main/{fn}"] = {"label": label, "set": "main", "filename": fn, "peak_time": peak, "score": 0.6}
        t = np.arange(42) * 0.48 + peak - 10
        z = {"version": np.int16(EMB_VERSION), "peak_time": np.float64(peak), "start": np.float64(peak - 10),
             "tracks": np.array([1, 2], dtype=np.int16), "mix_track": np.int16(0), "db_mix": np.zeros(42)}
        for a in (1, 2):
            z.update({f"emb_{a}": np.zeros((42, 1024), np.float16), f"db_{a}": np.full(42, -40.0),
                      f"times_{a}": t, f"pitch_{a}": np.zeros(42), f"pitch_range_{a}": np.zeros(42),
                      f"voiced_{a}": np.zeros(42)})
        p = embedding_path(labels_dir, stem, f"main/{fn}")
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, **z)
    if csv:
        w = work_dir / stem
        w.mkdir(parents=True)
        rows = ["track,frame,start_s,center_s,db,Laughter,top_class,top_prob"]
        for a in (1, 2):
            rows += [f"{a},{k},{k*0.48:.3f},{k*0.48+0.4875:.3f},-40,0.5,Speech,0.9" for k in range(200)]
        (w / "scores.csv").write_text("\n".join(rows), encoding="utf-8")
    (d / "candidates.json").write_text(json.dumps({"version": 1, "recording": "x.mp4", "recording_size": 1,
                                                   "duration": 100.0, "score_tracks": [1, 2], "clips": clips}))
    (d / "labels.json").write_text(json.dumps({"version": 1, "recording": "x.mp4", "labels": labels}))


def test_load_dataset_and_report(tmp_path):
    labels_dir, work_dir = tmp_path / "labels", tmp_path / "work"
    write_recording(labels_dir, work_dir, "a", [("clip", 30.0), ("no", 60.0)])
    write_recording(labels_dir, work_dir, "b", [("include", 30.0), ("no", 60.0)], csv=False)
    ds = load_dataset(labels_dir, work_dir, 2, ["Laughter"])
    assert len(ds.examples) == 4 and ds.recordings == 2 and ds.recordings_without_classes == 1
    ex = ds.examples[0]
    assert ex.groups["classes"].tolist() == [0.5, 0.5]  # mic + friends, from the score file
    assert ex.emb.shape == (2 * 3 * 1024,)
    report = build_report(ds, 2.0, 1.0, 2, "abc123")
    assert "PROVISIONAL" in report and "hand-set rules" in report and "abc123" in report
    assert "a" not in [line.strip() for line in report.splitlines()]  # no recording names


def test_load_dataset_skips_old_or_mismatched_data(tmp_path):
    labels_dir, work_dir = tmp_path / "labels", tmp_path / "work"
    write_recording(labels_dir, work_dir, "a", [("clip", 30.0), ("no", 60.0)])
    p = embedding_path(labels_dir, "a", "main/01_00-00-01.mp4")
    np.savez(p, peak_time=np.float64(30.0))  # old format (no version)
    lab = json.loads((labels_dir / "a" / "labels.json").read_text())
    lab["labels"]["main/02_00-00-02.mp4"]["peak_time"] = 99.0  # doesn't match the clip list
    (labels_dir / "a" / "labels.json").write_text(json.dumps(lab))
    ds = load_dataset(labels_dir, work_dir, 2, ["Laughter"])
    assert ds.examples == [] and ds.skipped == {"saved data in old format": 1,
                                                "saved data doesn't match the clip list": 1}
    assert "Not enough data" in build_report(ds, 2.0, 1.0, 2)


def test_score_file_must_be_from_the_same_run(tmp_path):
    import os

    labels_dir, work_dir = tmp_path / "labels", tmp_path / "work"
    write_recording(labels_dir, work_dir, "a", [("clip", 30.0), ("no", 60.0)])
    cand = labels_dir / "a" / "candidates.json"
    csv = work_dir / "a" / "scores.csv"
    t = cand.stat().st_mtime
    for csv_time in (t + 60, t - 3600):  # rescored later / from an older run
        os.utime(csv, (csv_time, csv_time))
        ds = load_dataset(labels_dir, work_dir, 2, ["Laughter"])
        assert ds.recordings_without_classes == 1 and np.isnan(ds.examples[0].groups["classes"]).all()
    os.utime(csv, (t - 30, t - 30))  # same run
    assert load_dataset(labels_dir, work_dir, 2, ["Laughter"]).recordings_without_classes == 0


def test_damaged_files_are_skipped_not_fatal(tmp_path):
    labels_dir, work_dir = tmp_path / "labels", tmp_path / "work"
    write_recording(labels_dir, work_dir, "a", [("clip", 30.0), ("no", 60.0)])
    write_recording(labels_dir, work_dir, "b", [("clip", 30.0)])
    (labels_dir / "b" / "labels.json").write_text("{broken", encoding="utf-8")
    np.savez(embedding_path(labels_dir, "a", "main/02_00-00-02.mp4"),
             version=np.int16(EMB_VERSION), peak_time=np.float64(60.0))  # missing parts
    ds = load_dataset(labels_dir, work_dir, 2, ["Laughter"])
    assert len(ds.examples) == 1
    assert ds.skipped == {"recording with unreadable clip list, labels or score file": 1,
                          "saved data incomplete": 1}
