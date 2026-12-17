"""Shared fixtures. Synthetic audio/video only (generated tones, noise, silence)."""

from __future__ import annotations

import shutil
import subprocess
import tomllib
import wave
from pathlib import Path

import numpy as np
import pytest

from autoclip.config import Config, parse_config
from autoclip.paths import REPO_ROOT, TFHUB_CACHE_DIR

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
HAVE_MODEL = TFHUB_CACHE_DIR.is_dir() and any(TFHUB_CACHE_DIR.iterdir())

needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not on PATH")
needs_model = pytest.mark.skipif(not HAVE_MODEL, reason="YAMNet not cached in models/tfhub")


def base_config_data() -> dict:
    with (REPO_ROOT / "config.toml").open("rb") as f:
        return tomllib.load(f)


def make_config(**overrides) -> Config:
    """Config from the repo's config.toml with test overrides (tracks/resources keys flat)."""
    data = base_config_data()
    if "score_tracks" in overrides:
        data["tracks"]["score_tracks"] = overrides.pop("score_tracks")
        st = data["tracks"]["score_tracks"]
        if isinstance(st, list) and data["tracks"]["mic_track"] not in st:
            data["tracks"]["mic_track"] = -1  # keep the config valid for other track layouts
    if "mic_track" in overrides:
        data["tracks"]["mic_track"] = overrides.pop("mic_track")
    for key in ("chunk_seconds", "disk_margin_gb"):
        if key in overrides:
            data["resources"][key] = overrides.pop(key)
    data.update(overrides)
    return parse_config(data)


def write_wav(path: Path, x: np.ndarray, sr: int = 16000) -> Path:
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def burst_expr(start: float, end: float, amp: float = 0.8) -> str:
    """aevalsrc expression: quiet noise with a loud 440 Hz tone between start and end."""
    return f"if(between(t,{start},{end}),{amp}*sin(2*PI*440*t),0.003*(random(0)-0.5))"


def quiet_expr() -> str:
    return "0.003*(random(1)-0.5)"


def make_video(path: Path, duration: float, audio_exprs: list[str], container_args: tuple = ()) -> Path:
    """Synthetic video (test pattern) with one audio stream per expression."""
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
        "-f", "lavfi", "-i", f"testsrc2=size=160x120:rate=10:duration={duration}",
    ]
    for expr in audio_exprs:
        cmd += ["-f", "lavfi", "-i", f"aevalsrc='{expr}':s=48000:d={duration}"]
    cmd += ["-map", "0:v"]
    for i in range(len(audio_exprs)):
        cmd += ["-map", f"{i + 1}:a"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-g", "10", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k", *container_args, str(path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


@pytest.fixture(scope="session")
def yamnet():
    from autoclip.score import load_yamnet

    return load_yamnet()
