"""REQ-20: only MP4/MOV-family and Matroska/WebM containers are read as recordings.

Synthetic media generated with ffmpeg lavfi sources into tmp_path only."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from autoclip import cli
from autoclip.cli import format_summary, run
from autoclip.cut import CutError, cut_clip
from autoclip.extract import RECORDING_FORMATS, RECORDING_INPUT, MediaError, extract_track, probe
from conftest import burst_expr, make_config, make_video, needs_ffmpeg, write_wav

EXPECTED_FORMATS = {"mov", "mp4", "m4a", "3gp", "3g2", "mj2", "matroska", "webm"}


def test_req20_whitelist_is_exactly_the_allowed_families():
    assert set(RECORDING_FORMATS.split(",")) == EXPECTED_FORMATS
    i = RECORDING_INPUT.index("-format_whitelist")
    assert RECORDING_INPUT[i + 1] == RECORDING_FORMATS
    j = RECORDING_INPUT.index("-protocol_whitelist")
    assert RECORDING_INPUT[j + 1] == "file"


def test_req20_every_ffmpeg_and_ffprobe_call_uses_the_whitelist(tmp_path, monkeypatch):
    """Format whitelist before the input in ffprobe/extract/cut/embedding calls; the CLAUDE.md
    §2 rules still hold (argument list, no shell, -nostdin, -n for files written)."""
    from autoclip import cut, extract, labels

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        raise subprocess.CalledProcessError(1, cmd, output=b"", stderr=b"stop")

    monkeypatch.setattr(subprocess, "run", fake_run)
    src = tmp_path / "s.mkv"
    src.write_bytes(b"x")
    for call in (lambda: extract.probe(src),
                 lambda: extract.extract_track(src, 0, tmp_path / "w" / "t.wav", tmp_path / "w"),
                 lambda: cut.cut_clip(src, tmp_path / "r" / "c.mkv", 0, 1, tmp_path / "r"),
                 lambda: labels.read_audio_segment(src, 0, 0, 1)):
        with pytest.raises(Exception):
            call()
    assert len(calls) == 4
    for cmd, kwargs in calls:
        assert isinstance(cmd, list) and all(isinstance(c, str) for c in cmd)
        assert not kwargs.get("shell")
        inp = cmd.index(str(src.resolve()))
        i = cmd.index("-format_whitelist")
        assert cmd[i + 1] == RECORDING_FORMATS and i < inp
        p = cmd.index("-protocol_whitelist")
        assert cmd[p + 1] == "file" and p < inp
        if cmd[0] == "ffmpeg":
            assert "-nostdin" in cmd
    writers = [cmd for cmd, _ in calls if cmd[0] == "ffmpeg" and "pipe:1" not in cmd]
    assert len(writers) == 2 and all("-n" in cmd for cmd in writers)


def test_req20_option_like_file_name_passed_as_absolute_path(tmp_path, monkeypatch):
    from autoclip import extract

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.CalledProcessError(1, cmd, output=b"", stderr=b"stop")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "-y.mp4").write_bytes(b"x")
    with pytest.raises(MediaError):
        extract.probe(Path("-y.mp4"))
    assert str((tmp_path / "-y.mp4").resolve()) in calls[0]
    assert "-y.mp4" not in calls[0]


# -- real ffmpeg on synthetic media ----------------------------------------------------------------

def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n", *args],
                   check=True, capture_output=True)


def plain_ffprobe_ok(path: Path) -> bool:
    """ffprobe WITHOUT the whitelist: proves a refused file is real media, not garbage."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-protocol_whitelist", "file", str(path)],
                       capture_output=True)
    return r.returncode == 0


TONE = "sine=frequency=440:sample_rate=48000:duration=4"
VIDEO = "testsrc2=size=160x120:rate=10:duration=4"


def make_other(path: Path, fmt: str) -> Path:
    """A real media file of a non-allowed container, under a recording extension."""
    if fmt == "wav":
        import numpy as np

        t = np.arange(4 * 16000) / 16000
        write_wav(path, 0.5 * np.sin(2 * np.pi * 440 * t))
    elif fmt == "mpegts":
        ffmpeg("-f", "lavfi", "-i", VIDEO, "-f", "lavfi", "-i", TONE, "-c:v", "libx264", "-preset",
               "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-f", "mpegts", str(path))
    elif fmt == "flv":
        ffmpeg("-f", "lavfi", "-i", VIDEO, "-f", "lavfi", "-i", TONE, "-c:v", "libx264", "-preset",
               "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-f", "flv", str(path))
    elif fmt == "avi":
        ffmpeg("-f", "lavfi", "-i", VIDEO, "-f", "lavfi", "-i", TONE, "-c:v", "mpeg4",
               "-c:a", "pcm_s16le", "-f", "avi", str(path))
    elif fmt == "hls":
        (path.parent / "seg.ts").write_bytes(b"")
        path.write_text("#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4,\nseg.ts\n#EXT-X-ENDLIST\n",
                        encoding="utf-8")
    return path


OTHER = [("wav", "fake.mp4"), ("mpegts", "fake.mp4"), ("flv", "fake.mkv"), ("avi", "fake.mp4"),
         ("hls", "playlist.mp4")]


@needs_ffmpeg
@pytest.mark.parametrize("ext, args", [
    (".mp4", ()), (".mkv", ()), (".mov", ()), (".mp4", ("-f", "mov")),  # MOV content in .mp4
])
def test_req20_mp4_mov_mkv_accepted(tmp_path, ext, args):
    rec = make_video(tmp_path / f"session{ext}", 6, [burst_expr(2, 3), burst_expr(3, 4)], args)
    info = probe(rec)
    assert len(info.audio_streams) == 2
    wav = extract_track(rec, 1, tmp_path / "work" / "s" / "t.wav", tmp_path / "work")
    assert wav.is_file()
    review = tmp_path / "review"
    (review / "session").mkdir(parents=True)
    clip = cut_clip(rec, review / "session" / f"01_00-00-03{ext}", 1.0, 4.0, review)
    assert len(probe(clip).audio_streams) == 2


@needs_ffmpeg
def test_req20_webm_accepted(tmp_path):
    rec = tmp_path / "session.webm"
    try:
        ffmpeg("-f", "lavfi", "-i", TONE, "-c:a", "libopus", str(rec))
    except subprocess.CalledProcessError:
        pytest.skip("this ffmpeg build cannot write WebM/Opus")
    assert len(probe(rec).audio_streams) == 1


@needs_ffmpeg
@pytest.mark.parametrize("fmt, name", OTHER)
def test_req20_other_formats_refused_by_every_reader(tmp_path, fmt, name):
    src = make_other(tmp_path / name, fmt)
    if fmt != "hls":
        assert plain_ffprobe_ok(src)  # it IS readable media, only the container is not allowed
    with pytest.raises(MediaError) as e:
        probe(src)
    assert str(e.value).strip()  # a message, not an empty error
    work = tmp_path / "work"
    with pytest.raises(MediaError):
        extract_track(src, 0, work / "s" / "t.wav", work)
    assert not list(work.rglob("*.wav"))
    review = tmp_path / "review"
    (review / "s").mkdir(parents=True)
    with pytest.raises(CutError):
        cut_clip(src, review / "s" / f"01_00-00-01{src.suffix}", 0.0, 2.0, review)
    assert not any((review / "s").iterdir())


@needs_ffmpeg
def test_req20_refused_format_message_is_clear(tmp_path):
    """Spec: refused 'with a clear message'. Expect the message to point at the file type."""
    src = make_other(tmp_path / "fake.mp4", "mpegts")
    with pytest.raises(MediaError) as e:
        probe(src)
    msg = str(e.value)
    assert "fake.mp4" in msg
    reason = msg.replace(str(src), "").replace(str(src.resolve()), "").lower()  # the path is not a reason
    assert any(w in reason for w in ("format", "whitelist", "not allowed", "container", "type")), msg


@needs_ffmpeg
def test_req20_batch_reports_error_and_continues(tmp_path, monkeypatch):
    def stub():
        raise RuntimeError("stub: model not loaded in this test")

    monkeypatch.setattr(cli, "load_yamnet", stub)
    bad = make_other(tmp_path / "renamed.mp4", "mpegts")
    good = make_video(tmp_path / "obs.mkv", 4, [burst_expr(1, 2)])
    results = run([bad, good], make_config(disk_margin_gb=0.0), tmp_path / "review", tmp_path / "work",
                  dry_run=True, keep_work=False, emit=lambda s: None)
    assert results[0].status == "error" and "MediaError" in results[0].message
    assert "stub" in results[1].message  # the MKV passed the format check and was processed
    assert "2 error(s)" in format_summary(results, True)
    assert not (tmp_path / "review").exists()
