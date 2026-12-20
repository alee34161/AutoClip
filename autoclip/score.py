"""Per-frame YAMNet class probabilities + loudness for one extracted WAV, and the score CSV.

Only the probabilities of the classes listed in config `class_weights`, the top-1 class
label, and loudness are kept. Scoring discards embeddings immediately; embeddings are saved
only for moments the user labels (step-8 classifier), by `autoclip/labels.py`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import warnings
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autoclip.extract import SAMPLE_RATE
from autoclip.paths import MODELS_DIR, TFHUB_CACHE_DIR, require_within

log = logging.getLogger(__name__)

YAMNET_HANDLE = "https://tfhub.dev/google/yamnet/1"
# SHA-256 of every cached model file, recorded after the first download (gitignored, models/).
YAMNET_MANIFEST = MODELS_DIR / "yamnet-manifest.json"
# tensorflow_hub reads these from the environment; ignored so nothing can turn off the
# download's certificate check or change how the model is loaded.
IGNORED_TFHUB_ENV = ("TFHUB_DISABLE_CERT_VALIDATION", "TFHUB_MODEL_LOAD_FORMAT")

# YAMNet framing (params: 0.96 s patch window, 0.48 s patch hop, 25 ms STFT window,
# 10 ms STFT hop). Frame k covers samples [k * HOP_SAMPLES, k * HOP_SAMPLES + MIN_SAMPLES);
# the patch hop is exact (48 STFT hops x 160 samples). The hub model zero-pads the end, giving
# nominally N = 1 + ceil((len - MIN_SAMPLES) / HOP_SAMPLES) frames. Measured on synthetic
# audio, N steps up at 15601, 23281, 30961, 38640, 46321 samples: float rounding in the
# padding sometimes adds ONE extra trailing (padded) frame. So every chunk's actual N must be
# the nominal value or nominal + 1; anything else stops scoring. Non-final chunks keep only
# their first C complete frames, so chunk boundaries never depend on that padding.
HOP_SAMPLES = 7680  # 0.48 s
MIN_SAMPLES = 15600  # 0.96 s + 0.025 s - 0.010 s
DB_FLOOR = -100.0


class ScoringError(RuntimeError):
    """YAMNet output didn't match expectations, or the WAV is unusable."""


def expected_num_frames(n_samples: int) -> int:
    """Nominal number of YAMNet frames for `n_samples` samples (actual may be this + 1)."""
    if n_samples <= MIN_SAMPLES:
        return 1
    return 1 + -(-(n_samples - MIN_SAMPLES) // HOP_SAMPLES)


def frame_count_ok(actual: int, n_samples: int) -> bool:
    expected = expected_num_frames(n_samples)
    return actual in (expected, expected + 1)


def frame_db(x: np.ndarray, n_frames: int) -> np.ndarray:
    """RMS level in dBFS of each frame's window (zero-padded tail like YAMNet)."""
    out = np.empty(n_frames, dtype=np.float64)
    for k in range(n_frames):
        seg = x[k * HOP_SAMPLES : k * HOP_SAMPLES + MIN_SAMPLES]
        if seg.size == 0:
            out[k] = DB_FLOOR
            continue
        energy = float(np.sum(np.square(seg, dtype=np.float64))) / MIN_SAMPLES
        out[k] = max(DB_FLOOR, 10.0 * np.log10(energy)) if energy > 0 else DB_FLOOR
    return out


@dataclass
class Yamnet:
    model: object
    class_names: list[str]

    def indices_for(self, names: list[str]) -> dict[str, int]:
        """Look up class indices by display name (never hardcoded)."""
        lookup = {n: i for i, n in enumerate(self.class_names)}
        unknown = [n for n in names if n not in lookup]
        if unknown:
            raise ScoringError(
                f"class name(s) not in YAMNet's class map: {unknown}. "
                "Check spelling in config.toml [class_weights] (e.g. 'Chuckle, chortle')."
            )
        return {n: lookup[n] for n in names}

    def frame_scores(self, waveform: np.ndarray) -> np.ndarray:
        """(N, 521) class scores for a float32 mono 16 kHz waveform in [-1, 1]."""
        import tensorflow as tf

        scores, _embeddings, _spec = self.model(tf.constant(waveform, dtype=tf.float32))
        return scores.numpy()

    def frame_embeddings(self, waveform: np.ndarray) -> np.ndarray:
        """(N, 1024) embeddings, used only for labeled moments (step-8 classifier)."""
        import tensorflow as tf

        _scores, embeddings, _spec = self.model(tf.constant(waveform, dtype=tf.float32))
        return embeddings.numpy()


class ModelIntegrityError(ScoringError):
    """The cached YAMNet files don't match the manifest recorded at download (REQ-19)."""


def hash_tree(folder: Path) -> dict[str, str]:
    """SHA-256 of every file under `folder`, keyed by its relative POSIX path."""
    out = {}
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        out[f.relative_to(folder).as_posix()] = h.hexdigest()
    return out


def verify_model_cache(cache_dir: Path, manifest: Path) -> None:
    """Stop unless every cached model file matches the manifest exactly (no file changed,
    added or missing). A cache without a manifest is refused: delete it and re-download."""
    redo = f"delete the folder {cache_dir} and run again to re-download YAMNet"
    if not manifest.is_file():
        raise ModelIntegrityError(f"no integrity manifest for the cached YAMNet model: {redo}")
    try:
        expected = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        if not isinstance(expected, dict) or not expected:
            raise ValueError("no files listed")
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ModelIntegrityError(f"unreadable YAMNet manifest {manifest.name} ({e}): {redo}") from e
    actual = hash_tree(cache_dir)
    if actual != expected:
        changed = sorted(set(actual) ^ set(expected) | {k for k in actual if expected.get(k) != actual[k]})
        raise ModelIntegrityError(
            f"cached YAMNet files don't match the manifest ({len(changed)} file(s) differ): {redo}"
        )


def write_model_manifest(cache_dir: Path, manifest: Path) -> None:
    files = hash_tree(cache_dir)
    if not files:
        raise ModelIntegrityError(f"YAMNet download left no files in {cache_dir}")
    manifest = require_within(manifest, MODELS_DIR)
    manifest.write_text(json.dumps({"handle": YAMNET_HANDLE, "files": files}, indent=1), encoding="utf-8")
    log.info("recorded YAMNet integrity manifest (%d files)", len(files))


def load_yamnet(cache_dir: Path = TFHUB_CACHE_DIR, manifest: Path = YAMNET_MANIFEST) -> Yamnet:
    """Load YAMNet from the official TF Hub handle, cached in models/tfhub/.

    TFHUB_CACHE_DIR is set before tensorflow_hub is imported. After the first download
    no network access is needed. An existing cache is checked against the SHA-256 manifest
    written after the first download; a mismatch or missing manifest stops (REQ-19).
    """
    cached = cache_dir.is_dir() and any(cache_dir.iterdir())
    if cached:
        verify_model_cache(cache_dir, manifest)
    os.environ["TFHUB_CACHE_DIR"] = str(cache_dir)
    for var in IGNORED_TFHUB_ENV:  # never skip certificate checks or change the load format
        os.environ.pop(var, None)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    with warnings.catch_warnings():
        # tensorflow_hub 0.16.1 imports the deprecated pkg_resources.
        warnings.simplefilter("ignore", category=UserWarning)
        warnings.simplefilter("ignore", category=DeprecationWarning)
        import tensorflow as tf
        import tensorflow_hub as hub

    tf.get_logger().setLevel("ERROR")  # hide TF/hub deprecation chatter in the CLI output
    model = hub.load(YAMNET_HANDLE)
    class_map = Path(model.class_map_path().numpy().decode("utf-8"))
    with class_map.open(newline="", encoding="utf-8") as f:
        names = [row["display_name"] for row in csv.DictReader(f)]
    if not cached:  # first download: record what was fetched over TLS
        write_model_manifest(cache_dir, manifest)
    log.info("loaded YAMNet (%d classes) from %s", len(names), cache_dir)
    return Yamnet(model=model, class_names=names)


@dataclass
class TrackScores:
    audio_index: int
    start_s: np.ndarray
    center_s: np.ndarray
    db: np.ndarray
    class_probs: dict[str, np.ndarray] = field(default_factory=dict)
    top_class: list[str] = field(default_factory=list)
    top_prob: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def n_frames(self) -> int:
        return int(self.start_s.size)


def score_waveform_chunks(
    chunks, yamnet: Yamnet, class_names: list[str], audio_index: int, chunk_frames: int
) -> TrackScores:
    """Score an iterable of (is_last, waveform) chunks laid out as `iter_wav_chunks` yields."""
    idx = yamnet.indices_for(class_names)
    probs: dict[str, list[np.ndarray]] = {n: [] for n in class_names}
    dbs: list[np.ndarray] = []
    tops: list[str] = []
    top_ps: list[np.ndarray] = []
    total = 0
    for is_last, x in chunks:
        scores = yamnet.frame_scores(x)
        n = scores.shape[0]
        if not frame_count_ok(n, x.size) or scores.shape[1] != len(yamnet.class_names) or (
            not is_last and n < chunk_frames
        ):
            raise ScoringError(
                f"YAMNet returned {scores.shape} for {x.size} samples; expected "
                f"({expected_num_frames(x.size)}[+1], {len(yamnet.class_names)}). "
                "Frame timing can't be trusted."
            )
        keep = n if is_last else chunk_frames
        scores = scores[:keep]
        for name in class_names:
            probs[name].append(scores[:, idx[name]].astype(np.float64))
        best = np.argmax(scores, axis=1)
        tops.extend(yamnet.class_names[i] for i in best)
        top_ps.append(scores[np.arange(keep), best].astype(np.float64))
        dbs.append(frame_db(x, keep))
        total += keep
        log.debug("track %d: scored %d frames (%.0f s)", audio_index, total, total * HOP_SAMPLES / SAMPLE_RATE)

    if total == 0:
        raise ScoringError("no audio to score")
    start = np.arange(total, dtype=np.float64) * HOP_SAMPLES / SAMPLE_RATE
    return TrackScores(
        audio_index=audio_index,
        start_s=start,
        center_s=start + (MIN_SAMPLES / 2) / SAMPLE_RATE,
        db=np.concatenate(dbs),
        class_probs={n: np.concatenate(v) for n, v in probs.items()},
        top_class=tops,
        top_prob=np.concatenate(top_ps),
    )


def chunk_layout(chunk_seconds: float) -> tuple[int, int]:
    """(frames kept per non-final chunk, samples read per non-final chunk).

    A chunk of (C-1)*HOP + MIN samples yields exactly C complete frames with no padding,
    and the next chunk starts C*HOP samples later, so chunked frames line up with a
    whole-file pass.
    """
    c = max(1, round(chunk_seconds * SAMPLE_RATE / HOP_SAMPLES))
    return c, (c - 1) * HOP_SAMPLES + MIN_SAMPLES


def iter_wav_chunks(wav_path: Path, chunk_frames: int, chunk_samples: int):
    """Yield (is_last, float32 waveform) chunks from a 16 kHz mono 16-bit WAV."""
    with wave.open(str(wav_path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != SAMPLE_RATE:
            raise ScoringError(
                f"{wav_path.name}: expected 16 kHz mono 16-bit WAV, got "
                f"{w.getframerate()} Hz, {w.getnchannels()} ch, {8 * w.getsampwidth()}-bit"
            )
        total = w.getnframes()
        if total == 0:
            raise ScoringError(f"{wav_path.name}: audio track is empty")
        step = chunk_frames * HOP_SAMPLES
        start = 0
        while True:
            last = total - start <= chunk_samples
            w.setpos(start)
            raw = w.readframes(total - start if last else chunk_samples)
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            yield last, x
            if last:
                return
            start += step


def score_wav(
    wav_path: Path, yamnet: Yamnet, class_names: list[str], audio_index: int, chunk_seconds: float
) -> TrackScores:
    c, n = chunk_layout(chunk_seconds)
    return score_waveform_chunks(iter_wav_chunks(wav_path, c, n), yamnet, class_names, audio_index, c)


# ---------------------------------------------------------------------------
# Score CSV (long format: one row per track per frame)
# ---------------------------------------------------------------------------

BASE_COLUMNS = ["track", "frame", "start_s", "center_s", "db"]
TAIL_COLUMNS = ["top_class", "top_prob"]


def write_scores_csv(path: Path, tracks: list[TrackScores], class_names: list[str], work_dir: Path) -> Path:
    path = require_within(path, work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(BASE_COLUMNS + class_names + TAIL_COLUMNS)
        for t in tracks:
            for i in range(t.n_frames):
                w.writerow(
                    [t.audio_index, i, f"{t.start_s[i]:.3f}", f"{t.center_s[i]:.3f}", f"{t.db[i]:.2f}"]
                    + [f"{t.class_probs[n][i]:.5f}" for n in class_names]
                    + [t.top_class[i], f"{t.top_prob[i]:.5f}"]
                )
    return path


def read_scores_csv(path: Path) -> list[TrackScores]:
    """Read a score CSV written by write_scores_csv back into TrackScores (one per track)."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        missing = [c for c in BASE_COLUMNS + TAIL_COLUMNS if c not in fields]
        if missing:
            raise ScoringError(f"{path.name}: not a score CSV (missing columns {missing})")
        class_names = [c for c in fields if c not in BASE_COLUMNS + TAIL_COLUMNS]
        rows_by_track: dict[int, list[dict]] = {}
        for row in reader:
            rows_by_track.setdefault(int(row["track"]), []).append(row)

    tracks = []
    for audio_index, rows in rows_by_track.items():
        rows.sort(key=lambda r: int(r["frame"]))
        tracks.append(TrackScores(
            audio_index=audio_index,
            start_s=np.array([float(r["start_s"]) for r in rows]),
            center_s=np.array([float(r["center_s"]) for r in rows]),
            db=np.array([float(r["db"]) for r in rows]),
            class_probs={n: np.array([float(r[n]) for r in rows]) for n in class_names},
            top_class=[r["top_class"] for r in rows],
            top_prob=np.array([float(r["top_prob"]) for r in rows]),
        ))
    return tracks
