import wave

import pytest

from autoclip.cut import CutError, cut_clip
from autoclip.detect import Clip
from autoclip.cut import estimate_clip_bytes
from autoclip.extract import MediaError, extract_track, probe, select_tracks
from autoclip.paths import UnsafePathError
from conftest import burst_expr, make_video, needs_ffmpeg, quiet_expr

pytestmark = needs_ffmpeg


@pytest.fixture(scope="module")
def two_track(tmp_path_factory):
    d = tmp_path_factory.mktemp("media")
    return make_video(d / "session.mp4", 20, [quiet_expr(), burst_expr(8, 10)])


@pytest.fixture(scope="module")
def one_track(tmp_path_factory):
    d = tmp_path_factory.mktemp("media1")
    return make_video(d / "single.mkv", 8, [quiet_expr()])


def test_probe_two_tracks(two_track):
    info = probe(two_track)
    assert info.duration == pytest.approx(20, abs=0.2)
    assert [a.audio_index for a in info.audio_streams] == [0, 1]
    assert all(a.codec == "aac" for a in info.audio_streams)


def test_probe_rejects_non_media(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(MediaError):
        probe(bad)


def test_select_tracks(two_track, one_track):
    two, one = probe(two_track), probe(one_track)
    assert select_tracks(one, ()) == (0,)  # single track: config not needed
    assert select_tracks(one, (1, 2)) == (0,)
    with pytest.raises(MediaError, match="not set"):
        select_tracks(two, ())
    assert select_tracks(two, (1, 0)) == (1, 0)
    assert select_tracks(two, (1,)) == (1,)
    with pytest.raises(MediaError, match=r"\[2\]"):
        select_tracks(two, (0, 2))


def test_extract_track_16k_mono_and_no_overwrite(two_track, tmp_path):
    work = tmp_path / "work"
    wav = extract_track(two_track, 1, work / "s" / "track1.wav", work)
    with wave.open(str(wav)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 16000, 2)
        assert w.getnframes() / 16000 == pytest.approx(20, abs=0.2)
    with pytest.raises(MediaError):
        extract_track(two_track, 1, wav, work)  # -n: refuses to overwrite
    with pytest.raises(UnsafePathError):
        extract_track(two_track, 0, tmp_path / "outside.wav", work)


def test_cut_keeps_all_tracks_and_never_overwrites(two_track, tmp_path):
    review = tmp_path / "review"
    (review / "session").mkdir(parents=True)
    dst = cut_clip(two_track, review / "session" / "01_00-00-09.mp4", 4.0, 14.0, review)
    info = probe(dst)
    assert len(info.audio_streams) == 2
    assert 9.0 <= info.duration <= 13.0  # keyframe snapping may extend the start slightly
    with pytest.raises(CutError, match="already exists"):
        cut_clip(two_track, dst, 0.0, 2.0, review)
    with pytest.raises(UnsafePathError):
        cut_clip(two_track, tmp_path / "x.mp4", 0.0, 2.0, review)


def test_every_ffmpeg_call_reads_local_files_only(tmp_path, monkeypatch):
    """-protocol_whitelist file comes before the input in ffprobe/extract/cut/embedding calls."""
    import subprocess

    from autoclip import cut, extract, labels

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.CalledProcessError(1, cmd, output=b"", stderr=b"stop")

    monkeypatch.setattr(subprocess, "run", fake_run)
    src = tmp_path / "s.mp4"
    src.write_bytes(b"x")
    for call in (lambda: extract.probe(src),
                 lambda: extract.extract_track(src, 0, tmp_path / "w" / "t.wav", tmp_path / "w"),
                 lambda: cut.cut_clip(src, tmp_path / "r" / "c.mp4", 0, 1, tmp_path / "r"),
                 lambda: labels.read_audio_segment(src, 0, 0, 1)):
        with pytest.raises(Exception):
            call()
    assert len(calls) == 4
    for cmd in calls:
        i = cmd.index("-protocol_whitelist")
        assert cmd[i + 1] == "file" and i < cmd.index(str(src))


def test_estimate_clip_bytes():
    assert estimate_clip_bytes([Clip(0, 30, 10, 1.0)], 3600 * 1000, 3600.0) == 40 * 1000
