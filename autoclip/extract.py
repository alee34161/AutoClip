"""ffprobe metadata and ffmpeg audio extraction (one 16 kHz mono WAV per audio track)."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from autoclip.paths import require_free_space, require_within

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
WAV_BYTES_PER_SECOND = SAMPLE_RATE * 2  # mono, 16-bit PCM
# Don't flash a console window per ffmpeg call when started from the GUI (Windows only).
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Input option for every ffmpeg/ffprobe call: only ever read local files, even if a file's
# contents (e.g. a playlist renamed .mp4) point at other files or URLs.
LOCAL_FILES_ONLY = ("-protocol_whitelist", "file")


class MediaError(RuntimeError):
    """ffprobe/ffmpeg failed or the file isn't a usable recording."""


@dataclass(frozen=True)
class AudioStream:
    audio_index: int  # position among audio streams: ffmpeg "0:a:N"
    stream_index: int  # absolute stream index in the container
    codec: str
    channels: int
    sample_rate: int
    title: str  # title / handler_name tag, if any


@dataclass(frozen=True)
class MediaInfo:
    path: Path
    duration: float
    size_bytes: int
    audio_streams: tuple[AudioStream, ...]


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    log.debug("running %s", cmd)
    try:
        return subprocess.run(
            cmd, check=True, capture_output=True, text=True, encoding="utf-8",
            stdin=subprocess.DEVNULL, creationflags=NO_WINDOW,
        )
    except FileNotFoundError as e:
        raise MediaError(f"{cmd[0]} not found on PATH (install with `winget install Gyan.FFmpeg`)") from e
    except subprocess.CalledProcessError as e:
        msg = (e.stderr or "").strip().splitlines()
        raise MediaError(f"{cmd[0]} failed: {msg[-1] if msg else f'exit code {e.returncode}'}") from e


def probe(path: Path) -> MediaInfo:
    """Read container/stream metadata with ffprobe (no audio is decoded)."""
    result = _run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", *LOCAL_FILES_ONLY, str(path),
    ])
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as e:
        raise MediaError(f"ffprobe returned unreadable output for {path.name}") from e

    duration = data.get("format", {}).get("duration")
    if duration is None:
        raise MediaError(f"{path.name}: ffprobe reports no duration")
    streams = []
    for s in data.get("streams", []):
        if s.get("codec_type") != "audio":
            continue
        tags = s.get("tags", {}) or {}
        streams.append(AudioStream(
            audio_index=len(streams),
            stream_index=int(s.get("index", -1)),
            codec=str(s.get("codec_name", "?")),
            channels=int(s.get("channels", 0) or 0),
            sample_rate=int(s.get("sample_rate", 0) or 0),
            title=str(tags.get("title") or tags.get("handler_name") or ""),
        ))
    return MediaInfo(
        path=path,
        duration=float(duration),
        size_bytes=path.stat().st_size,
        audio_streams=tuple(streams),
    )


def select_tracks(info: MediaInfo, score_tracks: tuple[int, ...]) -> tuple[int, ...]:
    """Audio tracks (0:a:N numbering) to score for this recording.

    - one audio stream  -> score it alone (no track config needed: nothing to confuse)
    - two or more       -> the configured score_tracks, which must be set and exist
    """
    n = len(info.audio_streams)
    if n == 0:
        raise MediaError(f"{info.path.name} has no audio stream")
    if n == 1:
        log.info("%s: single audio track, scoring it alone", info.path.name)
        return (0,)
    if not score_tracks:
        raise MediaError(
            f"{info.path.name} has {n} audio streams but [tracks] score_tracks is not set "
            "in config.toml. Run `python scripts/probe_tracks.py <recording>` and set it."
        )
    wanted = tuple(score_tracks)
    missing = [i for i in wanted if i >= n]
    if missing:
        raise MediaError(
            f"{info.path.name} has {n} audio stream(s) but config asks for audio track(s) "
            f"{missing}."
        )
    return wanted


def estimate_wav_bytes(duration: float, n_tracks: int) -> int:
    return int(duration * WAV_BYTES_PER_SECOND * n_tracks) + 4096 * n_tracks


def extract_track(src: Path, audio_index: int, dst: Path, work_dir: Path) -> Path:
    """Extract one audio track to a 16 kHz mono 16-bit WAV inside work_dir.

    ffmpeg does the downmix/resample (-ac 1 -ar 16000). -n: never overwrite.
    """
    dst = require_within(dst, work_dir)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
        *LOCAL_FILES_ONLY, "-i", str(src),
        "-map", f"0:a:{audio_index}", "-vn", "-sn", "-dn",
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
        str(dst),
    ])
    log.info("extracted audio track %d -> %s", audio_index, dst.name)
    return dst


def check_extract_space(info: MediaInfo, n_tracks: int, work_dir: Path, margin_gb: float) -> None:
    require_free_space(
        work_dir, estimate_wav_bytes(info.duration, n_tracks), margin_gb, "temporary audio files"
    )
