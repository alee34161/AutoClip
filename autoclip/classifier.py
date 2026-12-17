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
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autoclip import features as F
from autoclip.labels import CANDIDATES_JSON, EMB_VERSION, LABELS_JSON, embedding_path
from autoclip.score import read_scores_csv

log = logging.getLogger(__name__)

FEATURE_SET_VERSION = 1
GROUPS = ("rule", "classes", "loudness", "pitch", "timing", "embeddings")
ROLES = ("mic", "friends")
SCORES_CSV = "scores.csv"
CSV_SAME_RUN_SECONDS = 900  # score file written at most this long before the candidate list


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------

@dataclass
class Example:
    recording: int  # index, never a name
    label: str  # clip | include | no
    groups: dict[str, np.ndarray]  # scalar feature groups
    emb: np.ndarray  # pooled embeddings, roles x segments x 1024


@dataclass
class Dataset:
    examples: list[Example] = field(default_factory=list)
    names: dict[str, list[str]] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)
    recordings: int = 0
    recordings_without_classes: int = 0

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
    }


def example_from_arrays(z: dict[str, np.ndarray], label: dict, recording: int, mic_track: int,
                        class_data: dict | None, class_names: list[str]) -> Example:
    """Turn one moment's saved arrays (+ optional score-file class data) into an Example."""
    peak = float(z["peak_time"])
    roles = track_roles([int(t) for t in z["tracks"]], mic_track)
    nan = lambda k: np.full(k, np.nan)  # noqa: E731
    groups: dict[str, np.ndarray] = {"rule": np.array([float(label.get("score", np.nan))])}
    loud, pitch, cls, emb = [], [], [], []
    for r in ROLES:
        a = roles[r]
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
            ct, cp = class_data[a]
            cls.append(F.class_peaks(cp, ct, peak, class_names))
        else:
            cls.append(nan(len(class_names)))
    groups["loudness"] = np.concatenate(loud)
    groups["pitch"] = np.concatenate(pitch)
    groups["classes"] = np.concatenate(cls)
    m, f = roles["mic"], roles["friends"]
    groups["timing"] = (F.cross_track(z[f"db_{m}"], z[f"db_{f}"], z[f"times_{m}"], peak)
                        if m is not None and f"db_{m}" in z and f"db_{f}" in z else nan(len(F.TIMING_NAMES)))
    return Example(recording, label["label"], groups, np.concatenate(emb))


def _class_data(work_dir: Path, stem: str, candidates_mtime: float) -> dict | None:
    """Per-track (frame times, class probabilities) from the score file of the SAME run."""
    csv = work_dir / stem / SCORES_CSV
    if not csv.is_file():
        return None
    gap = candidates_mtime - csv.stat().st_mtime
    if not 0 <= gap <= CSV_SAME_RUN_SECONDS:  # rescored or re-run since: don't mix runs
        return None
    try:
        return {t.audio_index: (t.center_s, t.class_probs) for t in read_scores_csv(csv)}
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
            labels = json.loads((d / LABELS_JSON).read_text(encoding="utf-8")).get("labels", {})
            class_data = _class_data(work_dir, stem, (d / CANDIDATES_JSON).stat().st_mtime)
        except Exception:  # damaged list/label/score file: skip this recording, keep going
            ds.skip("recording with unreadable clip list, labels or score file")
            continue
        used = 0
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
                ds.examples.append(example_from_arrays(z, lab, rec, mic_track, class_data, class_names))
            except (KeyError, ValueError, TypeError):  # saved data missing expected parts
                ds.skip("saved data incomplete")
                continue
            used += 1
        if used:
            ds.recordings += 1
            ds.recordings_without_classes += class_data is None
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

    def add(self, scores: np.ndarray, labels: list[str]) -> None:
        w, n = pairwise(scores, labels, ("clip", "include"))
        self.pair_wins += w
        self.pairs += n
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
        res.add(model.decision(Zte), [e.label for e in test])
    return res


def rule_baseline(ds: Dataset) -> Result:
    res = Result("hand-set rules (today)")
    for r in scorable_recordings(ds):
        test = [e for e in ds.examples if e.recording == r]
        res.add(np.array([float(e.groups["rule"][0]) for e in test]), [e.label for e in test])
    return res


def feature_aucs(ds: Dataset) -> list[tuple[str, float, int]]:
    """Per scalar input: pooled within-recording pairwise rate (0.5 = no signal)."""
    out = []
    for g in ("rule", "classes", "loudness", "pitch", "timing"):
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
# Report (aggregate numbers only)
# ---------------------------------------------------------------------------

def _fmt(x: float) -> str:
    return "  -  " if not np.isfinite(x) else f"{x:5.2f}"


def build_report(ds: Dataset, clip_weight: float, l2: float, pca_components: int,
                 commit: str = "unknown") -> str:
    counts = {k: sum(e.label == k for e in ds.examples) for k in ("clip", "include", "no")}
    lines = [
        "auto-clipper classifier report (phase 3, PROVISIONAL: few labels, mostly one session)",
        f"feature set v{FEATURE_SET_VERSION}, saved-data format v{EMB_VERSION}, code {commit}",
        f"settings: clip_weight {clip_weight:g}, l2_strength {l2:g}, pca_components {pca_components}",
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
        "",
        "Strongest single inputs (yes>No rate; far from 0.50 either way = informative):",
    ]
    for name, auc, pairs in feature_aucs(ds)[:12]:
        lines.append(f"  {name:42} {auc:5.2f}  ({pairs} pairs)")
    lines += ["", "Nothing was changed: clips are still chosen by the hand-set rules."]
    return "\n".join(lines)
