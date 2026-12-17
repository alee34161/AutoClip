"""Path safety: the tool writes only to data/ and the review folder, and deletes only its own
temp files in data/work/ plus, when the user clears a label, that moment's embedding file in
data/labels/<recording>/embeddings/, plus a re-cut's own temporary .part file in
<review folder>/<recording>/recut/ when ffmpeg fails (CLAUDE.md §2)."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
WORK_DIR = DATA_DIR / "work"
LABELS_DIR = DATA_DIR / "labels"
MODELS_DIR = REPO_ROOT / "models"
TFHUB_CACHE_DIR = MODELS_DIR / "tfhub"


class UnsafePathError(RuntimeError):
    """A write or delete was attempted outside the allowed locations."""


class DiskSpaceError(RuntimeError):
    """Not enough free disk space for the next step."""


def is_within(path: Path, root: Path) -> bool:
    """True if `path` resolves to `root` or something inside it."""
    p = path.resolve()
    r = root.resolve()
    return p == r or r in p.parents


def require_within(path: Path, *roots: Path) -> Path:
    """Return the resolved path, or raise if it isn't inside one of `roots`."""
    resolved = path.resolve()
    if not any(is_within(resolved, root) for root in roots):
        allowed = ", ".join(str(r) for r in roots)
        raise UnsafePathError(f"refusing to write {resolved}: outside allowed folders ({allowed})")
    return resolved


def safe_unlink(path: Path, work_dir: Path) -> None:
    """Delete a single file, only if it lies inside `work_dir` (the folder deletion is allowed
    in: data/work/, one recording's embeddings folder, or a recording's recut/ folder for a
    failed re-cut's own .part file). Never deletes folders."""
    resolved = path.resolve()
    if not is_within(resolved, work_dir) or resolved == work_dir.resolve():
        raise UnsafePathError(f"refusing to delete {resolved}: not a file inside {work_dir}")
    if resolved.is_file():
        resolved.unlink()
        log.debug("deleted temp file %s", resolved)


def safe_rmdir_if_empty(path: Path, work_dir: Path) -> None:
    """Remove an empty folder inside `work_dir` (never `work_dir` itself, never recursive)."""
    resolved = path.resolve()
    if resolved == work_dir.resolve() or not is_within(resolved, work_dir):
        raise UnsafePathError(f"refusing to remove folder {resolved}")
    if resolved.is_dir() and not any(resolved.iterdir()):
        resolved.rmdir()


def existing_ancestor(path: Path) -> Path:
    """Closest existing folder at or above `path` (for disk-usage checks before mkdir)."""
    p = path.resolve()
    for candidate in (p, *p.parents):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no existing parent folder for {path} (is the drive present?)")


def require_free_space(target: Path, needed_bytes: int, margin_gb: float, what: str) -> None:
    """Stop with a clear message if the drive holding `target` lacks needed + margin bytes."""
    where = existing_ancestor(target)
    free = shutil.disk_usage(where).free
    required = needed_bytes + int(margin_gb * 1024**3)
    if free < required:
        raise DiskSpaceError(
            f"not enough disk space for {what} on {where.anchor or where}: "
            f"{free / 1024**3:.1f} GB free, need about {required / 1024**3:.1f} GB "
            f"({needed_bytes / 1024**3:.1f} GB estimated + {margin_gb:g} GB margin)"
        )
