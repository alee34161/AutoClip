"""ffprobe metadata and ffmpeg audio extraction (one 16 kHz mono WAV per audio track)."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from autoclip.paths import UnsafePathError, require_free_space, require_local, require_within

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
WAV_BYTES_PER_SECOND = SAMPLE_RATE * 2  # mono, 16-bit PCM
# Don't flash a console window per ffmpeg call when started from the GUI (Windows only).
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Demuxers a recording may use (REQ-20): the MP4/MOV family and Matroska/WebM. ffmpeg picks
# the format from the file's contents, so without this a file of another type (e.g. a playlist
# renamed .mp4) could pull in other files.
RECORDING_FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm"
# Input options for every ffmpeg/ffprobe call on a recording: only local files, only the
# recording formats above.
RECORDING_INPUT = ("-protocol_whitelist", "file", "-format_whitelist", RECORDING_FORMATS)


def media_input(path: Path) -> str:
    """The recording path as passed to ffmpeg/ffprobe: resolved and absolute (so it can never
    be read as an option, e.g. a file named "-x.mp4") and never on a network share (REQ-15)."""
    try:
        return str(require_local(path))
    except UnsafePathError as e:
        raise MediaError(str(e)) from e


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
    try:
        result = _run([
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", *RECORDING_INPUT, media_input(path),
        ])
    except MediaError as e:  # REQ-20: say why, not just ffmpeg's "Invalid argument"
        raise MediaError(
            f"{path.name}: not an allowed recording format (MP4/MOV/MKV/WebM), or unreadable - {e}"
        ) from e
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
        *RECORDING_INPUT, "-i", media_input(src),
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
