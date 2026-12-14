"""Labels for the step-8 classifier, kept in data/labels/<recording>/ (private, gitignored):

- candidates.json   clip list written by a real run (timestamps, scores, file names)
- labels.json       the user's Clip / Include / No verdicts, keyed by "<set>/<filename>"
- embeddings/*.npz  YAMNet embeddings for labeled moments only (+-EMB_HALF_WINDOW around
                    the clip's peak, per scored track), computed from the recording itself

Labels describe moments, never who spoke.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from autoclip.extract import LOCAL_FILES_ONLY, NO_WINDOW, SAMPLE_RATE
from autoclip.paths import require_within, safe_unlink
from autoclip.score import HOP_SAMPLES, MIN_SAMPLES, Yamnet, frame_count_ok, frame_db

log = logging.getLogger(__name__)

CANDIDATES_JSON = "candidates.json"
LABELS_JSON = "labels.json"
EMB_DIR = "embeddings"
LABELS = ("clip", "include", "no")
EMB_HALF_WINDOW = 10.0  # seconds stored each side of the peak


class LabelError(RuntimeError):
    """Candidate list missing/invalid, or a moment can't be embedded."""


@dataclass(frozen=True)
class Candidate:
    set: str  # "main" | "unsure"
    rank: int
    filename: str
    start: float
    end: float
    peak_time: float
    score: float

    @property
    def key(self) -> str:
        return f"{self.set}/{self.filename}"


@dataclass(frozen=True)
class CandidateList:
    stem: str
    recording: Path
    recording_size: int
    duration: float
    score_tracks: tuple[int, ...]
    created: str
    clips: tuple[Candidate, ...]

    def by_key(self) -> dict[str, Candidate]:
        return {c.key: c for c in self.clips}


CLIP_SETS = ("main", "unsure")


def _check_candidates(cl: CandidateList, extensions: tuple[str, ...]) -> None:
    """Refuse a tampered/corrupt list: the clip paths built from it are opened with the default
    app and the recording path is handed to ffmpeg."""
    ext = cl.recording.suffix.lower()
    if ext not in extensions:
        raise ValueError(f"recording {cl.recording.name!r} is not a {'/'.join(extensions)} file")
    for c in cl.clips:
        if c.set not in CLIP_SETS:
            raise ValueError(f"unknown clip set {c.set!r}")
        # exactly the tool's own naming, <rank>_<HH-MM-SS><recording ext>: no separators, "..",
        # ":" (NTFS alternate data streams) or other characters
        if not re.fullmatch(r"[0-9]{2,}_[0-9]{2,}-[0-9]{2}-[0-9]{2}" + re.escape(ext), c.filename,
                            re.IGNORECASE):
            raise ValueError(f"invalid clip file name {c.filename!r}")
    if any(t < 0 for t in cl.score_tracks) or not cl.score_tracks:
        raise ValueError("invalid score_tracks")


def load_candidates(labels_dir: Path, stem: str, extensions: tuple[str, ...]) -> CandidateList:
    """Read and validate a candidate list; `extensions` = config recording_extensions."""
    path = labels_dir / stem / CANDIDATES_JSON
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        clips = tuple(
            Candidate(str(c["set"]), int(c["rank"]), str(c["filename"]), float(c["start"]),
                      float(c["end"]), float(c["peak_time"]), float(c["score"]))
            for c in raw["clips"]
        )
        cl = CandidateList(
            stem=stem, recording=Path(raw["recording"]), recording_size=int(raw["recording_size"]),
            duration=float(raw["duration"]), score_tracks=tuple(int(t) for t in raw["score_tracks"]),
            created=str(raw.get("created", "")), clips=clips,
        )
        _check_candidates(cl, tuple(e.lower() for e in extensions))
        return cl
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise LabelError(f"can't read candidate list {path}: {e}") from e


def list_recordings(labels_dir: Path) -> list[str]:
    """Recordings that have a candidate list, newest run first."""
    found = []
    if labels_dir.is_dir():
        for d in labels_dir.iterdir():
            p = d / CANDIDATES_JSON
            if p.is_file():
                found.append((p.stat().st_mtime, d.name))
    return [name for _, name in sorted(found, reverse=True)]


def _part_path(path: Path) -> Path:
    """Temp name unique per writer thread, so two writers never share a .part file."""
    return path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.part")


def _replace_with_retry(tmp: Path, path: Path, attempts: int = 20, wait: float = 0.05) -> None:
    """os.replace, retried briefly: on Windows it fails while another thread has `path` open
    for reading (the Label window's background worker re-reads labels.json)."""
    for i in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(wait)


def _read_text_with_retry(path: Path, attempts: int = 20, wait: float = 0.05) -> str:
    for i in range(attempts):
        try:
            return path.read_text(encoding="utf-8")
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(wait)
    raise AssertionError("unreachable")


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = _part_path(path)
    tmp.write_bytes(data)
    _replace_with_retry(tmp, path)


class LabelStore:
    """The user's verdicts for one recording. Saved on every change."""

    def __init__(self, labels_dir: Path, cands: CandidateList) -> None:
        self.labels_dir = labels_dir
        self.cands = cands
        self.path = require_within(labels_dir / cands.stem / LABELS_JSON, labels_dir)
        self.labels: dict[str, dict] = {}
        if self.path.is_file():
            try:
                raw = json.loads(_read_text_with_retry(self.path))
                self.labels = {k: v for k, v in raw.get("labels", {}).items()
                               if isinstance(v, dict) and v.get("label") in LABELS}
            except (OSError, ValueError, AttributeError) as e:
                raise LabelError(f"can't read {self.path}: {e}") from e

    def get(self, key: str) -> str | None:
        entry = self.labels.get(key)
        return entry["label"] if entry else None

    def set(self, cand: Candidate, label: str) -> None:
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}")
        self.labels[cand.key] = {
            "label": label, "set": cand.set, "filename": cand.filename,
            "peak_time": cand.peak_time, "score": cand.score,
            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self.save()

    def clear(self, key: str) -> None:
        if self.labels.pop(key, None) is not None:
            self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "recording": str(self.cands.recording), "labels": self.labels}
        _write_atomic(self.path, json.dumps(data, indent=2).encode("utf-8"))

    def current_keys(self) -> list[str]:
        """Labeled keys that belong to the current candidate list (a re-run can drop some)."""
        by_key = self.cands.by_key()
        return [k for k in self.labels if k in by_key]

    def counts(self) -> dict[str, int]:
        out = {label: 0 for label in LABELS}
        for k in self.current_keys():
            out[self.labels[k]["label"]] += 1
        return out


# ---------------------------------------------------------------------------
# Embeddings for labeled moments
# ---------------------------------------------------------------------------

def embedding_path(labels_dir: Path, stem: str, key: str) -> Path:
    return labels_dir / stem / EMB_DIR / (key.replace("/", "__") + ".npz")


def has_embedding(labels_dir: Path, stem: str, key: str) -> bool:
    return embedding_path(labels_dir, stem, key).is_file()


def read_audio_segment(src: Path, audio_index: int, start: float, duration: float) -> np.ndarray:
    """Decode [start, start+duration) of one audio track to 16 kHz mono float32, piped from
    ffmpeg (no temp file). Used only to compute embeddings; samples are never stored."""
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", *LOCAL_FILES_ONLY, "-i", str(src),
        "-map", f"0:a:{audio_index}", "-vn", "-sn", "-dn",
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "pipe:1",
    ]
    try:
        out = subprocess.run(cmd, check=True, capture_output=True, stdin=subprocess.DEVNULL,
                             creationflags=NO_WINDOW)
    except FileNotFoundError as e:
        raise LabelError("ffmpeg not found on PATH") from e
    except subprocess.CalledProcessError as e:
        msg = e.stderr.decode("utf-8", "replace").strip().splitlines()
        raise LabelError(f"ffmpeg failed: {msg[-1] if msg else e.returncode}") from e
    return np.frombuffer(out.stdout, dtype="<i2").astype(np.float32) / 32768.0


def embed_moment(yamnet: Yamnet, cands: CandidateList, cand: Candidate,
                 half_window: float = EMB_HALF_WINDOW) -> dict[str, np.ndarray]:
    """YAMNet embeddings (+ loudness) for +-half_window around the clip's peak, per scored track."""
    src = cands.recording
    if not src.is_file():
        raise LabelError(f"recording not found: {src}")
    if src.stat().st_size != cands.recording_size:
        raise LabelError(f"recording changed since it was clipped: {src.name}")
    start = max(0.0, cand.peak_time - half_window)
    end = min(cands.duration, cand.peak_time + half_window)
    if end - start < 1.0:
        raise LabelError(f"moment at {cand.peak_time:.1f} s is too close to the recording's end")
    arrays: dict[str, np.ndarray] = {
        "peak_time": np.float64(cand.peak_time),
        "start": np.float64(start),
        "tracks": np.array(cands.score_tracks, dtype=np.int16),
    }
    for a in cands.score_tracks:
        x = read_audio_segment(src, a, start, end - start)
        if x.size == 0:
            raise LabelError(f"no audio decoded for track {a} at {start:.1f} s")
        emb = yamnet.frame_embeddings(x)
        if not frame_count_ok(emb.shape[0], x.size) or emb.shape[1] != 1024:
            raise LabelError(f"unexpected YAMNet output {emb.shape} for {x.size} samples")
        n = emb.shape[0]
        arrays[f"emb_{a}"] = emb.astype(np.float16)
        arrays[f"db_{a}"] = frame_db(x, n).astype(np.float32)
        arrays[f"times_{a}"] = start + (np.arange(n) * HOP_SAMPLES + MIN_SAMPLES / 2) / SAMPLE_RATE
    return arrays


def save_embedding(labels_dir: Path, stem: str, key: str, arrays: dict[str, np.ndarray]) -> Path:
    path = require_within(embedding_path(labels_dir, stem, key), labels_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _part_path(path)
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    _replace_with_retry(tmp, path)
    return path


def delete_embedding(labels_dir: Path, stem: str, key: str) -> None:
    """Delete one moment's embedding file (CLAUDE.md §2: allowed only when its label is cleared)."""
    path = embedding_path(labels_dir, stem, key)
    try:
        safe_unlink(path, labels_dir / stem / EMB_DIR)
    except FileNotFoundError:  # already gone (e.g. the background worker deleted it first)
        pass


def clear_label(store: LabelStore, key: str) -> None:
    """Remove a label and, with it, that moment's stored embedding (keep only what's needed).

    Delete, clear, delete again, so no embedding is left without a label:
    - if clearing the label fails, the moment is still labeled (its embedding is recomputed);
    - if the background worker saves the embedding between the first delete and the clear,
      the second delete removes it; if it saves after the clear, the worker's own re-check
      (save_embedding_if_labeled) removes it."""
    delete_embedding(store.labels_dir, store.cands.stem, key)
    store.clear(key)
    delete_embedding(store.labels_dir, store.cands.stem, key)


def save_embedding_if_labeled(labels_dir: Path, cands: CandidateList, key: str,
                              arrays: dict[str, np.ndarray]) -> bool:
    """Save a freshly computed embedding only if the moment is still labeled; if the label was
    cleared while it was saving, delete it again. Returns True if it was kept."""
    if LabelStore(labels_dir, cands).get(key) is None:
        return False
    save_embedding(labels_dir, cands.stem, key, arrays)
    if LabelStore(labels_dir, cands).get(key) is None:
        delete_embedding(labels_dir, cands.stem, key)
        return False
    return True


def needs_embedding(labels_dir: Path, cands: CandidateList, key: str) -> bool:
    """True if the moment is labeled right now (re-read from disk) and has no embedding yet.
    Moments un-labeled after being queued are skipped: embeddings are kept only for labels."""
    still_labeled = LabelStore(labels_dir, cands).get(key) is not None
    return still_labeled and not has_embedding(labels_dir, cands.stem, key)


def pending_embeddings(store: LabelStore) -> list[Candidate]:
    """Labeled moments of this recording that have no embedding yet."""
    by_key = store.cands.by_key()
    return [by_key[k] for k in store.labels
            if k in by_key and not has_embedding(store.labels_dir, store.cands.stem, k)]
