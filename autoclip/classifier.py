"""Step-8 classifier, phase 3: build training examples from labeled moments, train a logistic
regression, and test it recording by recording against the hand-set rule score.

Phase 3 produces a REPORT only (aggregate numbers); no model is saved and nothing changes how
clips are chosen. Run with `python scripts/train_classifier.py`.

Privacy (CLAUDE.md §1): everything is computed locally; the report contains counts and
metrics only, never per-moment values, file names or recording names.
"""

from __future__ import annotations

import json
import logging
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autoclip import features as F
from autoclip.labels import CANDIDATES_JSON, EMB_VERSION, LABELS_JSON, embedding_path
from autoclip.score import read_scores_csv

log = logging.getLogger(__name__)

FEATURE_SET_VERSION = 2  # v2: level inputs (quiet sessions, REQ-12)
GROUPS = ("rule", "classes", "loudness", "pitch", "timing", "level", "embeddings")
ROLES = ("mic", "friends")
SCORES_CSV = "scores.csv"
CSV_SAME_RUN_SECONDS = 900  # score file written at most this long before the candidate list
BOOTSTRAP_SAMPLES = 1000  # report error bars: resample recordings this many times (fixed seed)
BOOTSTRAP_SEED = 0


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------

@dataclass
class Example:
    recording: int  # index, never a name
    label: str  # clip | include | no
    groups: dict[str, np.ndarray]  # scalar feature groups
    emb: np.ndarray  # pooled embeddings, roles x segments x 1024
    unsure: bool = False  # the rules put this moment in Unsure (not a main clip)


@dataclass
class Dataset:
    examples: list[Example] = field(default_factory=list)
    names: dict[str, list[str]] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)
    recordings: int = 0
    recordings_without_classes: int = 0
    hours: dict[int, float] = field(default_factory=dict)  # recording index -> length in hours
    fully_labeled: set[int] = field(default_factory=set)  # every main + Unsure candidate usable

    def skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1


def track_roles(tracks: list[int], mic_track: int) -> dict[str, int | None]:
    """Which saved track is the user's mic and which is friends (track level only)."""
    if mic_track in tracks and len(tracks) == 2:
        other = next(t for t in tracks if t != mic_track)
        return {"mic": mic_track, "friends": other}
    return {"mic": None, "friends": None}  # unknown layout: role-based inputs left empty


def group_names(class_names: list[str]) -> dict[str, list[str]]:
    return {
        "rule": ["rule_score"],
        "classes": [f"{r}:{c}" for r in ROLES for c in class_names],
        "loudness": [f"{r}:{n}" for r in ROLES for n in F.LOUDNESS_NAMES],
        "pitch": [f"{r}:{n}" for r in ROLES for n in F.PITCH_NAMES],
        "timing": list(F.TIMING_NAMES),
        "level": [f"{r}:{n}" for r in ROLES for n in F.LEVEL_NAMES] + ["friends:active_share"],
    }


def example_from_arrays(z: dict[str, np.ndarray], label: dict, recording: int, mic_track: int,
                        class_data: dict | None, class_names: list[str]) -> Example:
    """Turn one moment's saved arrays (+ optional same-run score-file data) into an Example."""
    peak = float(z["peak_time"])
    roles = track_roles([int(t) for t in z["tracks"]], mic_track)
    nan = lambda k: np.full(k, np.nan)  # noqa: E731
    groups: dict[str, np.ndarray] = {"rule": np.array([float(label.get("score", np.nan))])}
    loud, pitch, cls, emb, level = [], [], [], [], []
    for r in ROLES:
        a = roles[r]
        if class_data and a in class_data:  # whole-track levels from the score file
            ct, _, cdb = class_data[a]
            level.append(F.level_features(cdb, ct, peak))
        else:
            level.append(nan(len(F.LEVEL_NAMES)))
        if a is None or f"emb_{a}" not in z:
            loud.append(nan(len(F.LOUDNESS_NAMES)))
            pitch.append(nan(len(F.PITCH_NAMES)))
            cls.append(nan(len(class_names)))
            emb.append(nan(3 * F.EMB_DIM))
            continue
        t = z[f"times_{a}"]
        loud.append(F.loudness_shape(z[f"db_{a}"], t, peak))
        pitch.append(F.pitch_features(z[f"pitch_{a}"], z[f"pitch_range_{a}"], z[f"voiced_{a}"], t, peak))
        emb.append(F.pooled_embeddings(z[f"emb_{a}"], t, peak))
        if class_data and a in class_data:
            ct, cp, _ = class_data[a]
            cls.append(F.class_peaks(cp, ct, peak, class_names))
        else:
            cls.append(nan(len(class_names)))
    groups["loudness"] = np.concatenate(loud)
    groups["pitch"] = np.concatenate(pitch)
    groups["classes"] = np.concatenate(cls)
    f_track = roles["friends"]
    share = F.active_share(class_data[f_track][2]) if class_data and f_track in class_data else np.nan
    groups["level"] = np.concatenate(level + [np.array([share])])
    m, f = roles["mic"], roles["friends"]
    groups["timing"] = (F.cross_track(z[f"db_{m}"], z[f"db_{f}"], z[f"times_{m}"], peak)
                        if m is not None and f"db_{m}" in z and f"db_{f}" in z else nan(len(F.TIMING_NAMES)))
    return Example(recording, label["label"], groups, np.concatenate(emb))


def _class_data(work_dir: Path, stem: str, candidates_mtime: float) -> dict | None:
    """Per-track (frame times, class probabilities, dB) from the score file of the SAME run."""
    csv = work_dir / stem / SCORES_CSV
    if not csv.is_file():
        return None
    gap = candidates_mtime - csv.stat().st_mtime
    if not 0 <= gap <= CSV_SAME_RUN_SECONDS:  # rescored or re-run since: don't mix runs
        return None
    try:
        return {t.audio_index: (t.center_s, t.class_probs, t.db) for t in read_scores_csv(csv)}
    except Exception:  # malformed score file: no class inputs for this recording
        return None


def load_dataset(labels_dir: Path, work_dir: Path, mic_track: int, class_names: list[str]) -> Dataset:
    ds = Dataset(names=group_names(class_names))
    stems = sorted(d.name for d in labels_dir.iterdir() if (d / LABELS_JSON).is_file()
                   and (d / CANDIDATES_JSON).is_file()) if labels_dir.is_dir() else []
    for rec, stem in enumerate(stems, start=1):
        d = labels_dir / stem
        try:
            cands = json.loads((d / CANDIDATES_JSON).read_text(encoding="utf-8"))
            peaks = {f"{c['set']}/{c['filename']}": float(c["peak_time"]) for c in cands["clips"]}
            hours = float(cands["duration"]) / 3600
            labels = json.loads((d / LABELS_JSON).read_text(encoding="utf-8")).get("labels", {})
            class_data = _class_data(work_dir, stem, (d / CANDIDATES_JSON).stat().st_mtime)
        except Exception:  # damaged list/label/score file: skip this recording, keep going
            ds.skip("recording with unreadable clip list, labels or score file")
            continue
        used: set[str] = set()
        for key, lab in labels.items():
            if lab.get("label") not in ("clip", "include", "no"):
                continue
            if key not in peaks:
                ds.skip("label not in current clip list")
                continue
            path = embedding_path(labels_dir, stem, key)
            try:
                with np.load(path, allow_pickle=False) as npz:
                    z = {k: npz[k] for k in npz.files}
            except Exception:  # missing or unreadable: open the recording in the Label window
                ds.skip("saved data missing/unreadable")
                continue
            if int(z.get("version", 1)) < EMB_VERSION:
                ds.skip("saved data in old format")
                continue
            if abs(float(z["peak_time"]) - peaks[key]) > 0.01 or abs(float(lab.get("peak_time", -1)) - peaks[key]) > 0.01:
                ds.skip("saved data doesn't match the clip list")
                continue
            try:
                ex = example_from_arrays(z, lab, rec, mic_track, class_data, class_names)
            except (KeyError, ValueError, TypeError):  # saved data missing expected parts
                ds.skip("saved data incomplete")
                continue
            ex.unsure = key.startswith("unsure/")  # the clip list's set, not the label's copy
            ds.examples.append(ex)
            used.add(key)
        if used:
            ds.recordings += 1
            ds.recordings_without_classes += class_data is None
            if math.isfinite(hours) and hours > 0:
                ds.hours[rec] = hours
                if used == set(peaks):  # every main + Unsure candidate labeled and usable
                    ds.fully_labeled.add(rec)
    return ds


# ---------------------------------------------------------------------------
# Model (swappable: anything with fit(X, y, w) / decision(X))
# ---------------------------------------------------------------------------

class LogisticRegression:
    """L2-regularized logistic regression, fitted by Newton's method (deterministic)."""

    def __init__(self, l2: float, iterations: int = 50) -> None:
        self.l2, self.iterations = l2, iterations
        self.coef = np.zeros(0)
        self.bias = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> LogisticRegression:
        n, d = X.shape
        Xb = np.hstack([X, np.ones((n, 1))])
        beta = np.zeros(d + 1)
        reg = np.full(d + 1, self.l2)
        reg[-1] = 0.0  # bias is not penalized
        wsum = w.sum()
        for _ in range(self.iterations):
            p = 1 / (1 + np.exp(-np.clip(Xb @ beta, -30, 30)))
            grad = Xb.T @ (w * (p - y)) / wsum + reg * beta
            H = (Xb * (w * p * (1 - p))[:, None]).T @ Xb / wsum + np.diag(reg + 1e-9)
            step = np.linalg.solve(H, grad)
            beta -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        self.coef, self.bias = beta[:-1], float(beta[-1])
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef + self.bias


# ---------------------------------------------------------------------------
# Fold preparation: everything fitted on the training recordings only
# ---------------------------------------------------------------------------

def label_weights(labels: list[str], clip_weight: float) -> tuple[np.ndarray, np.ndarray]:
    """y (1 = Clip/Include) and weights: Clip counts clip_weight x Include; positives and No
    carry equal total weight."""
    y = np.array([lab != "no" for lab in labels], dtype=float)
    w = np.array([clip_weight if lab == "clip" else 1.0 for lab in labels])
    pos, neg = w[y == 1].sum(), w[y == 0].sum()
    if pos > 0 and neg > 0:
        w = np.where(y == 1, w * (pos + neg) / (2 * pos), w * (pos + neg) / (2 * neg))
    return y, w


def _matrix(exs: list[Example], groups: tuple[str, ...]) -> np.ndarray:
    cols = [np.stack([e.groups[g] for e in exs]) for g in groups if g != "embeddings"]
    return np.hstack(cols) if cols else np.zeros((len(exs), 0))


def prepare_fold(train: list[Example], test: list[Example], groups: tuple[str, ...],
                 pca_components: int) -> tuple[np.ndarray, np.ndarray]:
    Xtr, Xte = _matrix(train, groups), _matrix(test, groups)
    if "embeddings" in groups:
        Etr = np.stack([e.emb for e in train])
        Ete = np.stack([e.emb for e in test])
        mean = np.nanmean(Etr, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        Etr = np.where(np.isfinite(Etr), Etr, mean)
        Ete = np.where(np.isfinite(Ete), Ete, mean)
        _, _, vt = np.linalg.svd(Etr - mean, full_matrices=False)
        k = min(pca_components, vt.shape[0])
        Xtr = np.hstack([Xtr, (Etr - mean) @ vt[:k].T])
        Xte = np.hstack([Xte, (Ete - mean) @ vt[:k].T])
    with warnings.catch_warnings():  # all-missing columns (e.g. no class scores) are expected
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mu = np.nanmean(Xtr, axis=0) if Xtr.size else np.zeros(0)
        sd = np.nanstd(Xtr, axis=0) if Xtr.size else np.zeros(0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
    Ztr = np.nan_to_num((Xtr - mu) / sd)  # missing values -> the training mean
    Zte = np.nan_to_num((Xte - mu) / sd)
    return Ztr, Zte


# ---------------------------------------------------------------------------
# Metrics (within each held-out recording)
# ---------------------------------------------------------------------------

def pairwise(scores: np.ndarray, labels: list[str], positive: tuple[str, ...]) -> tuple[float, int]:
    """(wins, pairs): how often a positive moment scores above a No moment (ties count half)."""
    pos = scores[[lab in positive for lab in labels]]
    neg = scores[[lab == "no" for lab in labels]]
    if not pos.size or not neg.size:
        return 0.0, 0
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).sum() + 0.5 * (diff == 0).sum()), int(diff.size)


def average_precision(scores: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(-scores, kind="stable")
    hits = y[order]
    if hits.sum() == 0:
        return np.nan
    prec = np.cumsum(hits) / np.arange(1, hits.size + 1)
    return float((prec * hits).sum() / hits.sum())


@dataclass
class Result:
    name: str
    pair_wins: float = 0.0
    pairs: int = 0
    clip_wins: float = 0.0
    clip_pairs: int = 0
    aps: list[float] = field(default_factory=list)
    p_at_n: list[float] = field(default_factory=list)
    # per held-out recording (internal only; the report prints pooled numbers)
    scores: dict[int, np.ndarray] = field(default_factory=dict)
    rec_pairs: dict[int, tuple[float, int]] = field(default_factory=dict)

    def add(self, scores: np.ndarray, labels: list[str], rec: int = 0) -> None:
        w, n = pairwise(scores, labels, ("clip", "include"))
        self.pair_wins += w
        self.pairs += n
        self.scores[rec] = scores
        self.rec_pairs[rec] = (w, n)
        w, n = pairwise(scores, labels, ("clip",))
        self.clip_wins += w
        self.clip_pairs += n
        y = np.array([lab != "no" for lab in labels], dtype=float)
        if 0 < y.sum() < y.size:
            self.aps.append(average_precision(scores, y))
            top = np.argsort(-scores, kind="stable")[: int(y.sum())]
            self.p_at_n.append(float(y[top].mean()))

    def rate(self) -> float:
        return self.pair_wins / self.pairs if self.pairs else np.nan

    def clip_rate(self) -> float:
        return self.clip_wins / self.clip_pairs if self.clip_pairs else np.nan


def scorable_recordings(ds: Dataset) -> list[int]:
    """Recordings that can be held out: the OTHER recordings have both kinds of labels.
    The rules baseline uses the same list, so both are scored on the same moments."""
    out = []
    for r in sorted({e.recording for e in ds.examples}):
        rest = {e.label != "no" for e in ds.examples if e.recording != r}
        if rest == {True, False}:
            out.append(r)
    return out


def cross_validate(ds: Dataset, groups: tuple[str, ...], clip_weight: float, l2: float,
                   pca_components: int, name: str) -> Result:
    """Leave one recording out: train on the others, score the held-out one."""
    res = Result(name)
    for r in scorable_recordings(ds):
        train = [e for e in ds.examples if e.recording != r]
        test = [e for e in ds.examples if e.recording == r]
        ytr, wtr = label_weights([e.label for e in train], clip_weight)
        Ztr, Zte = prepare_fold(train, test, groups, pca_components)
        model = LogisticRegression(l2).fit(Ztr, ytr, wtr)
        res.add(model.decision(Zte), [e.label for e in test], r)
    return res


def rule_baseline(ds: Dataset) -> Result:
    res = Result("hand-set rules (today)")
    for r in scorable_recordings(ds):
        test = [e for e in ds.examples if e.recording == r]
        res.add(np.array([float(e.groups["rule"][0]) for e in test]), [e.label for e in test], r)
    return res


def feature_aucs(ds: Dataset) -> list[tuple[str, float, int]]:
    """Per scalar input: pooled within-recording pairwise rate (0.5 = no signal)."""
    out = []
    for g in ("rule", "classes", "loudness", "pitch", "timing", "level"):
        for j, name in enumerate(ds.names[g]):
            wins, pairs = 0.0, 0
            for r in sorted({e.recording for e in ds.examples}):
                test = [e for e in ds.examples if e.recording == r and np.isfinite(e.groups[g][j])]
                if test:
                    w, n = pairwise(np.array([e.groups[g][j] for e in test]), [e.label for e in test],
                                    ("clip", "include"))
                    wins, pairs = wins + w, pairs + n
            if pairs:
                out.append((name, wins / pairs, pairs))
    return sorted(out, key=lambda t: -abs(t[1] - 0.5))


# ---------------------------------------------------------------------------
# Uncertainty, review budget, cross-recording (REQ-11)
# ---------------------------------------------------------------------------

def spread(res: Result) -> tuple[float, float, float, int]:
    """(min, median, max, n) of the per-recording yes>No rate (recordings with pairs only)."""
    rates = [w / n for w, n in res.rec_pairs.values() if n]
    if not rates:
        return np.nan, np.nan, np.nan, 0
    return float(min(rates)), float(np.median(rates)), float(max(rates)), len(rates)


def bootstrap_interval(res: Result, minus: Result | None = None, samples: int = BOOTSTRAP_SAMPLES,
                       seed: int = BOOTSTRAP_SEED) -> tuple[float, float, int]:
    """95% interval of the pooled yes>No rate (or of res minus `minus`, scored on the same
    pairs), resampling whole recordings. Returns (low, high, recordings)."""
    recs = [r for r, (_, n) in res.rec_pairs.items() if n]
    if not recs:
        return np.nan, np.nan, 0
    w = np.array([res.rec_pairs[r][0] - (minus.rec_pairs[r][0] if minus else 0.0) for r in recs])
    n = np.array([res.rec_pairs[r][1] for r in recs], dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(recs), size=(samples, len(recs)))
    stats = w[idx].sum(axis=1) / n[idx].sum(axis=1)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)), len(recs)


def review_order_scores(rule: np.ndarray, unsure: np.ndarray) -> np.ndarray:
    """Today's review order as scores: every main clip (by rule score) before any Unsure one."""
    order = np.lexsort((rule, ~unsure))  # ascending; main (unsure False) sorts last = best
    out = np.empty(rule.size)
    out[order] = np.arange(rule.size)
    return out


def top_n(scores: np.ndarray, hours: float, k_per_hour: float) -> np.ndarray:
    """Mask of the top round(K x hours) moments (at least 1, at most all)."""
    n = min(scores.size, max(1, round(k_per_hour * hours)))
    mask = np.zeros(scores.size, dtype=bool)
    mask[np.argsort(-scores, kind="stable")[:n]] = True
    return mask


@dataclass
class Budget:
    """Pooled over fully labeled recordings: positives found within the review budget."""
    k: float
    positives: int = 0
    rules_found: int = 0
    clf_found: int = 0
    unsure_positives: int = 0
    rules_unsure_found: int = 0
    clf_unsure_found: int = 0


def review_budget(ds: Dataset, rules: Result, clf: Result, k_values: tuple[float, ...]) -> list[Budget]:
    out = [Budget(k) for k in k_values]
    for r in sorted(ds.fully_labeled & clf.scores.keys() & rules.scores.keys()):
        test = [e for e in ds.examples if e.recording == r]
        y = np.array([e.label != "no" for e in test])
        uns = np.array([e.unsure for e in test])
        rule_order = review_order_scores(rules.scores[r], uns)
        for b in out:
            top_r = top_n(rule_order, ds.hours[r], b.k)
            top_c = top_n(clf.scores[r], ds.hours[r], b.k)
            b.positives += int(y.sum())
            b.rules_found += int((y & top_r).sum())
            b.clf_found += int((y & top_c).sum())
            b.unsure_positives += int((y & uns).sum())
            b.rules_unsure_found += int((y & uns & top_r).sum())
            b.clf_unsure_found += int((y & uns & top_c).sum())
    return out


def pooled_across(ds: Dataset, res: Result) -> tuple[float, int]:
    """yes>No with every recording's positives compared against EVERY recording's No moments:
    shows whether scores mean the same thing in a quiet and a loud session."""
    recs = sorted(res.scores)
    if not recs:
        return np.nan, 0
    scores = np.concatenate([res.scores[r] for r in recs])
    labels = [e.label for r in recs for e in ds.examples if e.recording == r]
    w, n = pairwise(scores, labels, ("clip", "include"))
    return (w / n if n else np.nan), n


def flagged_per_hour(ds: Dataset, rules: Result, clf: Result) -> tuple[float, ...]:
    """On fully labeled recordings, per hour of footage: No moments and positives that the rules
    make main clips, and that the classifier scores above 0.5 probability."""
    recs = sorted(ds.fully_labeled & clf.scores.keys())
    hours = sum(ds.hours[r] for r in recs)
    if not recs or hours <= 0:
        return np.nan, np.nan, np.nan, np.nan
    rn = rp = cn = cp = 0
    for r in recs:
        test = [e for e in ds.examples if e.recording == r]
        y = np.array([e.label != "no" for e in test])
        main = ~np.array([e.unsure for e in test])
        hit = clf.scores[r] > 0  # decision > 0 <=> probability > 0.5
        rn, rp = rn + int((main & ~y).sum()), rp + int((main & y).sum())
        cn, cp = cn + int((hit & ~y).sum()), cp + int((hit & y).sum())
    return rn / hours, rp / hours, cn / hours, cp / hours


# ---------------------------------------------------------------------------
# Report (aggregate numbers only)
# ---------------------------------------------------------------------------

def _fmt(x: float) -> str:
    return "  -  " if not np.isfinite(x) else f"{x:5.2f}"


def build_report(ds: Dataset, clip_weight: float, l2: float, pca_components: int,
                 commit: str = "unknown", review_per_hour: tuple[float, ...] = (5.0, 10.0, 20.0)) -> str:
    counts = {k: sum(e.label == k for e in ds.examples) for k in ("clip", "include", "no")}
    lines = [
        "auto-clipper classifier report (phase 3, PROVISIONAL: few labels, mostly one session)",
        f"feature set v{FEATURE_SET_VERSION}, saved-data format v{EMB_VERSION}, code {commit}",
        f"settings: clip_weight {clip_weight:g}, l2_strength {l2:g}, pca_components {pca_components}, "
        f"review_per_hour {', '.join(f'{k:g}' for k in review_per_hour)}",
        f"error bars: 95% interval from {BOOTSTRAP_SAMPLES} resamples of whole recordings (seed {BOOTSTRAP_SEED})",
        f"examples: {len(ds.examples)} (Clip {counts['clip']}, Include {counts['include']}, No {counts['no']}) "
        f"from {ds.recordings} recording(s); {ds.recordings_without_classes} without class scores",
    ]
    if ds.skipped:
        lines.append("skipped: " + ", ".join(f"{k} {v}" for k, v in sorted(ds.skipped.items())))
    if ds.recordings < 2 or counts["no"] == 0 or counts["clip"] + counts["include"] == 0:
        lines.append("\nNot enough data to train and test yet (need 2+ recordings with both kinds of labels).")
        return "\n".join(lines)

    runs = [rule_baseline(ds),
            cross_validate(ds, GROUPS, clip_weight, l2, pca_components, "classifier, all inputs")]
    for g in GROUPS:
        rest = tuple(x for x in GROUPS if x != g)
        runs.append(cross_validate(ds, rest, clip_weight, l2, pca_components, f"  without {g}"))
    lines += [
        "",
        "Tested one recording at a time (trained on the others). Headline: how often a",
        "Clip/Include moment ranks above a No moment of the same recording (0.50 = random).",
        "",
        f"{'':34} {'yes>No':>7} {'pairs':>6} {'Clip>No':>8} {'pairs':>6} {'avg prec':>9} {'prec@N':>7}",
    ]
    for r in runs:
        lines.append(f"{r.name:34} {_fmt(r.rate()):>7} {r.pairs:6d} {_fmt(r.clip_rate()):>8} "
                     f"{r.clip_pairs:6d} {_fmt(np.mean(r.aps) if r.aps else np.nan):>9} "
                     f"{_fmt(np.mean(r.p_at_n) if r.p_at_n else np.nan):>7}")
    base, full = runs[0], runs[1]
    lines += [
        "",
        f"No moments ranked above a Clip: rules {base.clip_pairs - base.clip_wins:g} of {base.clip_pairs}, "
        f"classifier {full.clip_pairs - full.clip_wins:g} of {full.clip_pairs}",
        "('without X' rows: a LOWER number than the full classifier means X helps.)",
    ]
    lines += _uncertainty_lines(base, full)
    lines += _budget_lines(ds, base, full, review_per_hour)
    lines += _cross_recording_lines(ds, base, full)
    lines += ["", "Strongest single inputs (yes>No rate; far from 0.50 either way = informative):"]
    for name, auc, pairs in feature_aucs(ds)[:12]:
        lines.append(f"  {name:42} {auc:5.2f}  ({pairs} pairs)")
    lines += ["", "Nothing was changed: clips are still chosen by the hand-set rules."]
    return "\n".join(lines)


def _uncertainty_lines(base: Result, full: Result) -> list[str]:
    lines = ["", "yes>No across test recordings:   min  median   max   95% interval   recordings"]
    for name, res, minus in (("hand-set rules", base, None), ("classifier, all inputs", full, None),
                             ("classifier minus rules", full, base)):
        lo, hi, n = bootstrap_interval(res, minus)
        mn, med, mx, _ = spread(res) if minus is None else (np.nan, np.nan, np.nan, n)
        lines.append(f"  {name:28} {_fmt(mn)} {_fmt(med)} {_fmt(mx)}  {_fmt(lo)} to {_fmt(hi)}  {n:5d}")
    lines.append("  (an interval for 'classifier minus rules' that includes 0 means no clear difference)")
    return lines


def _budget_lines(ds: Dataset, base: Result, full: Result, k_values: tuple[float, ...]) -> list[str]:
    recs = len(ds.fully_labeled & full.scores.keys())
    lines = ["", f"Review budget (fully labeled recordings: {recs}): share of Clip/Include moments found"
                 " if you watch the top K per hour"]
    pos_unsure = sum(e.unsure and e.label != "no" for e in ds.examples)
    pos_all = sum(e.label != "no" for e in ds.examples)
    if not recs:
        lines += ["  needs fully labeled recordings (every main + Unsure clip of a recording labeled)",
                  f"  all labels: {pos_unsure} of {pos_all} Clip/Include moments were in Unsure"]
        return lines
    lines.append(f"  {'K per hour':>10} {'rules':>12} {'classifier':>12}   Unsure positives in top K: rules / classifier")
    for b in review_budget(ds, base, full, k_values):
        pct = lambda x: f"{x}/{b.positives} {100 * x / b.positives:3.0f}%" if b.positives else "  -  "  # noqa: E731
        lines.append(f"  {b.k:10g} {pct(b.rules_found):>12} {pct(b.clf_found):>12}   "
                     f"{b.rules_unsure_found} / {b.clf_unsure_found} of {b.unsure_positives}")
    lines.append(f"  all labels: {pos_unsure} of {pos_all} Clip/Include moments were in Unsure")
    return lines


def _cross_recording_lines(ds: Dataset, base: Result, full: Result) -> list[str]:
    (rb, nb), (rc, nc) = pooled_across(ds, base), pooled_across(ds, full)
    lines = ["", "Across recordings (quiet vs loud sessions): yes>No comparing moments of DIFFERENT recordings",
             f"  hand-set rules {_fmt(rb)} ({nb} pairs), classifier {_fmt(rc)} ({nc} pairs)",
             "  (classifier scores come from a different held-out model per recording: rough guide only)"]
    rn, rp, cn, cp = flagged_per_hour(ds, base, full)
    if np.isfinite(rn):
        lines.append(f"  per hour, fully labeled recordings: rules' main clips {rn:.1f} No + {rp:.1f} Clip/Include;"
                     f" classifier above 0.5: {cn:.1f} No + {cp:.1f} Clip/Include")
    else:
        lines.append("  per hour (No vs Clip/Include flagged): needs fully labeled recordings")
    return lines
