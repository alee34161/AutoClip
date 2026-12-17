"""Re-cut the moments labeled Clip with a new pre/post window (Label window button).

Longer versions go to <review folder>/<recording>/recut/, same file names as the original
clips, all in that one folder (main and unsure alike). The original clips and the recording are
never touched; an existing file in recut/ is skipped, never overwritten. Each clip is written
under a temporary .part name first (random per clip, so no other run can share it) and renamed
when complete; if ffmpeg fails, only that temp file (created by this run) is deleted.
"""

from __future__ import annotations

import logging
import math
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from autoclip.cut import CutError, estimate_clip_bytes, cut_clip
from autoclip.detect import Clip
from autoclip.labels import CandidateList
from autoclip.paths import require_free_space, require_within, safe_unlink

log = logging.getLogger(__name__)

RECUT_DIR = "recut"
RECUT_LABEL = "clip"  # only moments labeled Clip are re-cut


class RecutError(RuntimeError):
    """The re-cut can't start (bad durations, recording missing or changed, no disk space)."""


@dataclass(frozen=True)
class RecutClip:
    filename: str
    start: float
    end: float


@dataclass
class RecutResult:
    out_dir: Path
    written: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # already in recut/
    errors: list[str] = field(default_factory=list)


def check_durations(pre: float, post: float) -> None:
    if not (math.isfinite(pre) and math.isfinite(post)):
        raise RecutError("seconds before and after the peak must be finite numbers")
    if pre < 0 or post < 0:
        raise RecutError("seconds before and after the peak must be >= 0")
    if pre + post <= 0:
        raise RecutError("seconds before + after the peak must be > 0 (clips would be empty)")


def recut_window(peak: float, pre: float, post: float, duration: float) -> tuple[float, float]:
    """[peak - pre, peak + post] clamped to the recording."""
    return max(0.0, peak - pre), min(duration, peak + post)


def plan_recut(cands: CandidateList, labels: Mapping[str, str], pre: float,
               post: float) -> list[RecutClip]:
    """One clip per moment labeled Clip, in candidate-list order."""
    check_durations(pre, post)
    out = []
    for c in cands.clips:
        if labels.get(c.key) == RECUT_LABEL:
            start, end = recut_window(c.peak_time, pre, post, cands.duration)
            out.append(RecutClip(c.filename, start, end))
    return out


def run_recut(cands: CandidateList, plan: list[RecutClip], review_dir: Path,
              margin_gb: float) -> RecutResult:
    """Cut `plan` from the recording into review_dir/<recording>/recut/. Existing files are
    skipped; one failing clip doesn't stop the rest."""
    review_dir = review_dir.resolve()
    out_dir = require_within(review_dir / cands.stem / RECUT_DIR, review_dir)
    result = RecutResult(out_dir=out_dir)
    todo = []
    for rc in plan:
        if (out_dir / rc.filename).exists():
            result.skipped.append(rc.filename)
        elif rc.end - rc.start <= 0:
            result.errors.append(f"{rc.filename}: peak is outside the recording")
        else:
            todo.append(rc)
    if not todo:
        return result

    src = cands.recording
    if not src.is_file():
        raise RecutError(f"recording not found (moved or renamed?): {src}")
    if src.stat().st_size != cands.recording_size:
        raise RecutError(f"recording changed since it was clipped: {src.name}")
    needed = estimate_clip_bytes([Clip(rc.start, rc.end, 0.0, 0.0) for rc in todo],
                                 cands.recording_size, cands.duration)
    require_free_space(out_dir, needed, margin_gb, "re-cut clips")

    out_dir.mkdir(parents=True, exist_ok=True)
    for rc in todo:
        try:
            _cut_one(src, out_dir, rc)
            result.written.append(rc.filename)
        except (CutError, OSError) as e:  # report and keep going with the next clip
            log.debug("re-cut failed", exc_info=True)
            result.errors.append(f"{rc.filename}: {e}")
    return result


def part_path(out_dir: Path, filename: str, token: str) -> Path:
    """Temporary name for a clip being written: <stem>.<pid>.<token>.part<ext> (keeps the
    extension so ffmpeg picks the format; `token` is random per clip)."""
    name = Path(filename)
    return out_dir / f"{name.stem}.{os.getpid()}.{token}.part{name.suffix}"


def _cut_one(src: Path, out_dir: Path, rc: RecutClip) -> None:
    dst = out_dir / rc.filename
    part = part_path(out_dir, rc.filename, secrets.token_hex(4))
    if part.exists():  # not ours: never touch it
        raise CutError(f"temporary file {part.name} already exists; not touching it")
    try:
        cut_clip(src, part, rc.start, rc.end, out_dir)
        if dst.exists():  # appeared meanwhile: keep it (Windows rename never overwrites anyway)
            raise CutError(f"{dst.name} already exists; not overwriting")
        part.rename(dst)
    finally:
        if part.exists():  # failed: delete only the temp file this run just wrote
            safe_unlink(part, out_dir)
