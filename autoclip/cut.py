"""Cut clips with ffmpeg stream copy (all tracks kept, no re-encode, never overwrite)."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from autoclip.detect import Clip
from autoclip.extract import NO_WINDOW, RECORDING_INPUT, media_input
from autoclip.paths import require_free_space, require_within

log = logging.getLogger(__name__)

# Keyframe snapping can extend a stream-copied clip a few seconds past the requested start.
KEYFRAME_SLACK_SECONDS = 10.0


class CutError(RuntimeError):
    """ffmpeg failed to write a clip, or the clip path already exists."""


def estimate_clip_bytes(clips: list[Clip], recording_bytes: int, recording_duration: float) -> int:
    """Average-bitrate estimate of the space the clips will take."""
    if recording_duration <= 0:
        return 0
    rate = recording_bytes / recording_duration
    return int(sum((c.end - c.start + KEYFRAME_SLACK_SECONDS) * rate for c in clips))


def check_cut_space(
    clips: list[Clip], recording_bytes: int, duration: float, out_dir: Path, margin_gb: float
) -> None:
    require_free_space(out_dir, estimate_clip_bytes(clips, recording_bytes, duration), margin_gb, "clips")


def cut_clip(src: Path, dst: Path, start: float, end: float, allowed_root: Path) -> Path:
    """Write [start, end] of src to dst by stream copy. Refuses to overwrite."""
    dst = require_within(dst, allowed_root)
    if dst.exists():
        raise CutError(f"{dst} already exists; not overwriting")
    if dst == src.resolve():
        raise CutError("clip path equals the source recording")
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
        *RECORDING_INPUT, "-i", media_input(src),
        "-map", "0", "-c", "copy",
        str(dst),
    ]
    log.debug("running %s", cmd)
    try:
        subprocess.run(
            cmd, check=True, capture_output=True, text=True, encoding="utf-8",
            stdin=subprocess.DEVNULL, creationflags=NO_WINDOW,
        )
    except FileNotFoundError as e:
        raise CutError("ffmpeg not found on PATH") from e
    except subprocess.CalledProcessError as e:
        lines = (e.stderr or "").strip().splitlines()
        raise CutError(f"ffmpeg failed for {dst.name}: {lines[-1] if lines else e.returncode}") from e
    log.info("wrote %s (%.1f-%.1f s)", dst.name, start, end)
    return dst
