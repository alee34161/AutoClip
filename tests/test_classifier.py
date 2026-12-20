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
         "pitch": rng.random(8), "timing": np.array([signal + 0.1 * rng.random(), 0, 0, 0, 0]),
         "level": rng.random(5)}  # feature set v2 (REQ-12): mic/friends abs + vs-speech, friends share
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


def write_recording(labels_dir, work_dir, stem, moments, csv=True, duration=100.0, db=None):
    """Synthetic saved data for one recording: candidates, labels, v2 npz, optional score file.

    moments: (label, peak) or (label, peak, set); set is "main" (default) or "unsure", and
    label None = a candidate in the clip list that isn't labeled. db: {track: per-frame dB array}
    for the score file (default -40 dB everywhere, 200 frames)."""
    d = labels_dir / stem
    d.mkdir(parents=True)
    clips, labels = [], {}
    for i, m in enumerate(moments, 1):
        label, peak, cset = (*m, "main") if len(m) == 2 else m
        fn = f"{i:02d}_00-00-{i:02d}.mp4"
        clips.append({"set": cset, "rank": i, "filename": fn, "start": peak - 10, "end": peak + 10,
                      "peak_time": peak, "score": 0.6})
        if label is None:
            continue
        labels[f"{cset}/{fn}"] = {"label": label, "set": cset, "filename": fn, "peak_time": peak, "score": 0.6}
        t = np.arange(42) * 0.48 + peak - 10
        z = {"version": np.int16(EMB_VERSION), "peak_time": np.float64(peak), "start": np.float64(peak - 10),
             "tracks": np.array([1, 2], dtype=np.int16), "mix_track": np.int16(0), "db_mix": np.zeros(42)}
        for a in (1, 2):
            z.update({f"emb_{a}": np.zeros((42, 1024), np.float16), f"db_{a}": np.full(42, -40.0),
                      f"times_{a}": t, f"pitch_{a}": np.zeros(42), f"pitch_range_{a}": np.zeros(42),
                      f"voiced_{a}": np.zeros(42)})
        p = embedding_path(labels_dir, stem, f"{cset}/{fn}")
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, **z)
    if csv:
        w = work_dir / stem
        w.mkdir(parents=True)
        rows = ["track,frame,start_s,center_s,db,Laughter,top_class,top_prob"]
        for a in (1, 2):
            levels = (db or {}).get(a, np.full(200, -40.0))
            rows += [f"{a},{k},{k*0.48:.3f},{k*0.48+0.4875:.3f},{v:g},0.5,Speech,0.9" for k, v in enumerate(levels)]
        (w / "scores.csv").write_text("\n".join(rows), encoding="utf-8")
    (d / "candidates.json").write_text(json.dumps({"version": 1, "recording": "x.mp4", "recording_size": 1,
                                                   "duration": duration, "score_tracks": [1, 2], "clips": clips}))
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


# ---------------------------------------------------------------------------
# REQ-12: level inputs for quiet sessions (synthetic dB arrays only)
# ---------------------------------------------------------------------------

def quiet_talk_track(peak_db=-30.0, talk_db=-50.0, n=200, active=100, peak=30.0):
    """Whole-track dB: talking for the first `active` frames, digital silence after, louder near peak."""
    db = np.full(n, -100.0)
    db[:active] = talk_db
    centers = np.arange(n) * 0.48 + 0.4875
    db[(np.abs(centers - peak) < 1.5) & (np.arange(n) < active)] = peak_db
    return db, centers


def test_req12_level_features_abs_peak_and_peak_vs_typical_speech():
    db, t = quiet_talk_track()
    abs_peak, vs_speech = F.level_features(db, t, 30.0)
    assert abs_peak == pytest.approx(-30.0)
    assert vs_speech == pytest.approx(20.0)  # median of active frames is the -50 dB talking
    assert F.LEVEL_NAMES == ("abs_peak_db", "peak_vs_speech")


def test_req12_quiet_session_differs_in_absolute_level_only():
    db, t = quiet_talk_track()
    loud = F.level_features(db, t, 30.0)
    quiet_db = np.where(db > -100, db - 20, db)  # same session, 20 dB quieter mic/Discord gain
    quiet = F.level_features(quiet_db, t, 30.0)
    assert loud[0] - quiet[0] == pytest.approx(20.0)  # absolute dBFS tells them apart
    assert quiet[1] == pytest.approx(loud[1])  # relative-to-speech is gain independent


def test_req12_digital_silence_frames_are_ignored():
    db, t = quiet_talk_track(active=100)
    more_silence = np.concatenate([db, np.full(400, -100.0)])
    t2 = np.arange(more_silence.size) * 0.48 + 0.4875
    np.testing.assert_allclose(F.level_features(more_silence, t2, 30.0), F.level_features(db, t, 30.0))
    assert F.active_share(db) == pytest.approx(0.5)
    assert F.active_share(more_silence) == pytest.approx(100 / 600)


def test_req12_all_silent_track_gives_missing_not_minus_100():
    t = np.arange(200) * 0.48 + 0.4875
    silent = np.full(200, -100.0)
    out = F.level_features(silent, t, 30.0)
    assert out.shape == (2,) and np.isnan(out).all()
    assert F.active_share(silent) == 0.0
    # empty track / peak window only silence: missing, no crash
    assert np.isnan(F.level_features(np.array([]), np.array([]), 30.0)).all()
    assert np.isnan(F.active_share(np.array([])))
    db, t = quiet_talk_track(active=100)
    assert np.isnan(F.level_features(db, t, 80.0)).all()  # 80 s is past the talking (silence)
    assert not F.above_silence(np.array([-100.0, np.nan])).any()


def test_req12_level_inputs_come_from_same_run_score_file(tmp_path):
    labels_dir, work_dir = tmp_path / "labels", tmp_path / "work"
    friends, _ = quiet_talk_track()  # track 1 = friends (mic_track 2)
    mic = np.full(200, -40.0)
    write_recording(labels_dir, work_dir, "a", [("clip", 30.0), ("no", 80.0)], db={1: friends, 2: mic})
    ds = load_dataset(labels_dir, work_dir, 2, ["Laughter"])
    assert ds.names["level"] == ["mic:abs_peak_db", "mic:peak_vs_speech", "friends:abs_peak_db",
                                 "friends:peak_vs_speech", "friends:active_share"]
    at_peak, in_silence = (ex.groups["level"] for ex in ds.examples)
    np.testing.assert_allclose(at_peak, [-40.0, 0.0, -30.0, 20.0, 0.5])
    # friends silent around 80 s: their level inputs are missing (not -100); share is whole-track
    assert in_silence[:2].tolist() == [-40.0, 0.0] and np.isnan(in_silence[2:4]).all()
    assert in_silence[4] == pytest.approx(0.5)


def test_req12_all_silent_friends_track_in_score_file(tmp_path):
    labels_dir, work_dir = tmp_path / "labels", tmp_path / "work"
    write_recording(labels_dir, work_dir, "a", [("clip", 30.0), ("no", 60.0)],
                    db={1: np.full(200, -100.0)})
    ds = load_dataset(labels_dir, work_dir, 2, ["Laughter"])
    lvl = ds.examples[0].groups["level"]
    assert np.isfinite(lvl[:2]).all() and np.isnan(lvl[2:4]).all() and lvl[4] == 0.0
    assert not (lvl == -100.0).any()


def test_req12_level_inputs_missing_without_same_run_score_file(tmp_path):
    import os

    labels_dir, work_dir = tmp_path / "labels", tmp_path / "work"
    write_recording(labels_dir, work_dir, "a", [("clip", 30.0), ("no", 60.0)])
    write_recording(labels_dir, work_dir, "b", [("include", 30.0), ("no", 60.0)], csv=False)
    t = (labels_dir / "a" / "candidates.json").stat().st_mtime
    os.utime(work_dir / "a" / "scores.csv", (t + 60, t + 60))  # rescored later: other run
    ds = load_dataset(labels_dir, work_dir, 2, ["Laughter"])
    assert len(ds.examples) == 4
    for ex in ds.examples:
        assert ex.groups["level"].shape == (5,) and np.isnan(ex.groups["level"]).all()


def test_req12_feature_set_version_bumped_and_level_group_used():
    from autoclip.classifier import FEATURE_SET_VERSION, GROUPS

    assert FEATURE_SET_VERSION == 2 and "level" in GROUPS


# ---------------------------------------------------------------------------
# REQ-11: report uncertainty, review budget, cross-recording numbers
# ---------------------------------------------------------------------------

def _result(rec_pairs=None, scores=None):
    from autoclip.classifier import Result

    r = Result("x")
    r.rec_pairs = dict(rec_pairs or {})
    r.scores = {k: np.asarray(v, dtype=float) for k, v in (scores or {}).items()}
    return r


def _examples(rec, labels, unsure=None):
    rng = np.random.default_rng(rec)
    exs = [fake_example(rec, lab, 0.0, rng) for lab in labels]
    for e, u in zip(exs, unsure or [False] * len(labels)):
        e.unsure = u
    return exs


def test_req11_spread_min_median_max_over_recordings():
    from autoclip.classifier import spread

    res = _result({1: (3, 4), 2: (1, 4), 3: (4, 4), 4: (0, 0)})  # rec 4: one label kind only
    assert spread(res) == (pytest.approx(0.25), pytest.approx(0.75), pytest.approx(1.0), 3)
    mn, med, mx, n = spread(_result())
    assert n == 0 and np.isnan([mn, med, mx]).all()


def test_req11_bootstrap_interval_reproducible_and_by_recording():
    from autoclip.classifier import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, bootstrap_interval

    assert BOOTSTRAP_SAMPLES == 1000 and isinstance(BOOTSTRAP_SEED, int)
    res = _result({1: (3, 4), 2: (1, 4), 3: (4, 4), 4: (0, 0)})
    first = bootstrap_interval(res)
    assert bootstrap_interval(res) == first  # fixed seed: reruns match
    lo, hi, n = first
    assert n == 3  # recordings without pairs don't count
    assert 0.25 <= lo <= 8 / 12 <= hi <= 1.0 and lo < hi
    same = _result({1: (2, 4), 2: (1, 2)})  # every recording at 0.5: no spread
    assert bootstrap_interval(same)[:2] == (pytest.approx(0.5), pytest.approx(0.5))
    assert bootstrap_interval(res, minus=res)[:2] == (0.0, 0.0)  # difference on the same pairs
    lo, hi, n = bootstrap_interval(_result())
    assert n == 0 and np.isnan(lo) and np.isnan(hi)


def test_req11_top_n_budget_bounds():
    from autoclip.classifier import top_n

    s = np.array([0.1, 0.9, 0.5, 0.3])
    assert top_n(s, 1.0, 2).tolist() == [False, True, True, False]
    assert top_n(s, 1.0, 1000).all()  # K larger than the candidate count: all of them
    assert top_n(s, 0.01, 5).sum() == 1  # short recording: at least one
    assert top_n(s, 0.5, 4).sum() == 2  # K per hour x hours


def test_req11_review_order_puts_main_before_unsure():
    from autoclip.classifier import review_order_scores

    order = review_order_scores(np.array([0.2, 0.9, 0.5, 0.95]), np.array([False, True, False, True]))
    assert np.argsort(-order).tolist() == [2, 0, 3, 1]


def test_req11_review_budget_counts_positives_in_top_k():
    from autoclip.classifier import Dataset, review_budget

    exs = _examples(1, ["clip", "no", "include", "no"], [False, False, True, True])
    exs += _examples(2, ["clip", "no"])  # not fully labeled: left out of the budget
    ds = Dataset(examples=exs, hours={1: 1.0, 2: 1.0}, fully_labeled={1})
    rules = _result(scores={1: [0.9, 0.8, 0.1, 0.5], 2: [1, 0]})
    clf = _result(scores={1: [3, 0, 2, 1], 2: [1, 0]})
    b2, b10 = review_budget(ds, rules, clf, (2.0, 10.0))
    assert (b2.positives, b2.rules_found, b2.clf_found) == (2, 1, 2)
    assert (b2.unsure_positives, b2.rules_unsure_found, b2.clf_unsure_found) == (1, 0, 1)
    assert (b10.positives, b10.rules_found, b10.clf_found) == (2, 2, 2)  # K > candidates: all
    assert (b10.rules_unsure_found, b10.clf_unsure_found) == (1, 1)


def test_req11_review_budget_needs_fully_labeled_recordings():
    from autoclip.classifier import Dataset, review_budget

    ds = Dataset(examples=_examples(1, ["clip", "no"]), hours={1: 1.0}, fully_labeled=set())
    (b,) = review_budget(ds, _result(scores={1: [1, 0]}), _result(scores={1: [1, 0]}), (5.0,))
    assert b.positives == 0 and b.rules_found == 0 and b.clf_found == 0


def test_req11_pooled_across_recordings():
    from autoclip.classifier import Dataset, pooled_across

    ds = Dataset(examples=_examples(1, ["clip", "no"]) + _examples(2, ["include", "no"]))
    res = _result(scores={1: [2.0, 1.0], 2: [0.5, 0.0]})  # each recording perfect on its own
    assert pooled_across(ds, res) == (pytest.approx(0.75), 4)  # but rec 2's yes < rec 1's No
    rate, n = pooled_across(ds, _result())
    assert n == 0 and np.isnan(rate)


def test_req11_false_positives_per_hour():
    from autoclip.classifier import Dataset, flagged_per_hour

    exs = _examples(1, ["clip", "no", "include", "no"], [False, False, True, False])
    ds = Dataset(examples=exs, hours={1: 0.5}, fully_labeled={1})
    clf = _result(scores={1: [1.0, -1.0, 2.0, 0.5]})
    rules = _result(scores={1: [0.9, 0.8, 0.1, 0.5]})
    assert flagged_per_hour(ds, rules, clf) == pytest.approx((4.0, 2.0, 2.0, 4.0))
    ds.fully_labeled = set()
    assert np.isnan(flagged_per_hour(ds, rules, clf)).all()


def test_req11_clip_and_include_weigh_the_same():
    from autoclip.config import parse_config
    from conftest import base_config_data

    # only the tracked config.toml, never the user's gitignored config.local.toml
    assert parse_config(base_config_data()).clip_weight == 1.0
    _, w = label_weights(["clip", "include", "no", "no"], 1.0)
    assert w[0] == pytest.approx(w[1])


def test_req11_load_dataset_marks_unsure_and_fully_labeled(tmp_path):
    labels_dir, work_dir = tmp_path / "labels", tmp_path / "work"
    write_recording(labels_dir, work_dir, "a", [("clip", 30.0), ("no", 60.0, "unsure")], duration=1800.0)
    write_recording(labels_dir, work_dir, "b", [("include", 30.0), ("no", 60.0), (None, 90.0, "unsure")])
    ds = load_dataset(labels_dir, work_dir, 2, ["Laughter"])
    assert [e.unsure for e in ds.examples if e.recording == 1] == [False, True]
    assert ds.fully_labeled == {1}  # b has an unlabeled Unsure candidate
    assert ds.hours[1] == pytest.approx(0.5)


SECRET_STEMS = ("Friday w Sam 2026-12-01 21-30-05", "Ranked night 2026-12-02 22-10-44",
                "Lobby 2026-12-03 19-00-01")


def _report_dataset(tmp_path, unlabeled=False, csv=True):
    labels_dir, work_dir = tmp_path / "labels", tmp_path / "work"
    for i, stem in enumerate(SECRET_STEMS):
        friends, _ = quiet_talk_track(peak_db=-30.0 + 5 * i)
        moments = [("clip", 30.0), ("no", 60.0), ("include", 90.0, "unsure"), ("no", 120.0, "unsure")]
        if unlabeled:
            moments.append((None, 150.0, "unsure"))
        write_recording(labels_dir, work_dir, stem, moments, csv=csv, duration=3600.0, db={1: friends})
    return load_dataset(labels_dir, work_dir, 2, ["Laughter"])


def test_req11_report_sections_and_header(tmp_path):
    ds = _report_dataset(tmp_path)
    assert ds.fully_labeled == {1, 2, 3}
    report = build_report(ds, 1.0, 1.0, 2, "abc123", (5.0, 10.0, 20.0))
    assert "feature set v2" in report
    assert "1000 resamples" in report and "seed" in report
    assert "review_per_hour 5, 10, 20" in report
    assert "Review budget (fully labeled recordings: 3)" in report
    assert "needs fully labeled recordings" not in report
    assert "Unsure" in report and "Across recordings" in report and "per hour" in report
    lines = report.splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith("yes>No across test recordings"))
    for row in lines[i + 1:i + 4]:  # every interval row shows the number of test recordings
        assert row.split()[-1] == "3"
    budget = [line for line in lines if line.strip().startswith(("5 ", "10 ", "20 "))]
    assert len(budget) == 3


def test_req11_report_has_no_recording_names_or_timestamps(tmp_path):
    ds = _report_dataset(tmp_path)
    report = build_report(ds, 1.0, 1.0, 2, "abc123")
    for stem in SECRET_STEMS:
        assert stem not in report
        for part in stem.split():
            if len(part) > 3:
                assert part not in report
    assert "00-00-0" not in report and ".mp4" not in report  # clip names carry timestamps
    for t in ("30.0", "60.0", "90.0", "120.0"):
        assert t not in report  # no per-moment times


def test_req11_report_zero_fully_labeled_recordings(tmp_path):
    ds = _report_dataset(tmp_path, unlabeled=True)
    assert ds.fully_labeled == set()
    report = build_report(ds, 1.0, 1.0, 2)
    assert "needs fully labeled recordings" in report
    assert "Not enough data" not in report  # the other sections still run


def test_req11_report_k_larger_than_candidates_and_missing_class_scores(tmp_path):
    ds = _report_dataset(tmp_path, csv=False)  # no score files: class + level inputs missing
    assert ds.recordings_without_classes == 3
    report = build_report(ds, 1.0, 1.0, 2, review_per_hour=(1000.0,))
    row = next(line for line in report.splitlines() if line.strip().startswith("1000"))
    assert row.count("6/6 100%") == 2  # every positive is within the budget, rules and classifier


def test_req11_report_recording_with_one_label_kind(tmp_path):
    labels_dir, work_dir = tmp_path / "labels", tmp_path / "work"
    write_recording(labels_dir, work_dir, "a", [("clip", 30.0), ("no", 60.0)])
    write_recording(labels_dir, work_dir, "b", [("include", 30.0), ("no", 60.0)])
    write_recording(labels_dir, work_dir, "c", [("no", 30.0), ("no", 60.0)])  # only No
    write_recording(labels_dir, work_dir, "d", [("clip", 30.0), ("include", 60.0)])  # only yes
    ds = load_dataset(labels_dir, work_dir, 2, ["Laughter"])
    report = build_report(ds, 1.0, 1.0, 2)
    assert "Review budget" in report and "Across recordings" in report
    assert "nan" not in report.lower()
