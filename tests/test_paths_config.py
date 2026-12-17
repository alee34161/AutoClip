import pytest

from autoclip.config import ConfigError, load_config
from autoclip.paths import (
    DiskSpaceError, UnsafePathError, require_free_space, require_within, safe_rmdir_if_empty,
    safe_unlink,
)
from conftest import make_config


def test_require_within(tmp_path):
    root = tmp_path / "root"
    assert require_within(root / "a" / "b.txt", root) == (root / "a" / "b.txt").resolve()
    with pytest.raises(UnsafePathError):
        require_within(tmp_path / "other.txt", root)
    with pytest.raises(UnsafePathError):
        require_within(root / ".." / "escape.txt", root)


def test_safe_unlink_only_inside_work(tmp_path):
    work = tmp_path / "work"
    (work / "r").mkdir(parents=True)
    inside = work / "r" / "t.wav"
    inside.write_bytes(b"x")
    outside = tmp_path / "keep.mp4"
    outside.write_bytes(b"x")
    safe_unlink(inside, work)
    assert not inside.exists()
    with pytest.raises(UnsafePathError):
        safe_unlink(outside, work)
    assert outside.exists()
    with pytest.raises(UnsafePathError):
        safe_unlink(work, work)


def test_safe_rmdir_is_not_recursive(tmp_path):
    work = tmp_path / "work"
    full = work / "full"
    full.mkdir(parents=True)
    (full / "f").write_bytes(b"x")
    safe_rmdir_if_empty(full, work)
    assert (full / "f").exists()
    (work / "empty").mkdir()
    safe_rmdir_if_empty(work / "empty", work)
    assert not (work / "empty").exists()
    with pytest.raises(UnsafePathError):
        safe_rmdir_if_empty(work, work)


def test_disk_space_check(tmp_path):
    require_free_space(tmp_path / "not" / "yet", 0, 0.0, "test")
    with pytest.raises(DiskSpaceError, match="not enough disk space"):
        require_free_space(tmp_path, 0, 1e9, "test")


def test_repo_config_loads():
    cfg = load_config()
    assert cfg.recording_extensions == (".mp4", ".mkv")
    assert "Laughter" in cfg.class_weights


def test_config_validation_and_overrides():
    with pytest.raises(ConfigError):
        make_config(sensitivity=0)
    with pytest.raises(ConfigError):
        make_config(loudness_low_percentile=99, loudness_high_percentile=10)
    with pytest.raises(ConfigError, match="must be a number"):
        make_config(pre_seconds="20")
    cfg = make_config()
    assert cfg.with_overrides(pre_seconds=5.0, post_seconds=None).pre_seconds == 5.0
    with pytest.raises(ConfigError):
        cfg.with_overrides(sensitivity=-1.0)


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize("key", ["pre_seconds", "post_seconds"])
def test_non_finite_pre_post_seconds_refused(key, bad):
    """REQ-10 follow-up: inf/-inf/nan refused in config.toml and via --pre/--post overrides."""
    with pytest.raises(ConfigError, match="finite"):
        make_config(**{key: bad})
    with pytest.raises(ConfigError, match="finite"):
        make_config().with_overrides(**{key: bad})


def test_score_tracks_validation():
    assert make_config(score_tracks=[1, 2]).score_tracks == (1, 2)
    assert make_config(score_tracks=[]).score_tracks == ()
    for bad in ([-1], [1, 1], ["1"], 1, [True]):
        with pytest.raises(ConfigError, match="score_tracks"):
            make_config(score_tracks=bad)


def test_mix_track_validation():
    from conftest import base_config_data
    from autoclip.config import parse_config

    data = base_config_data()
    assert parse_config(data).mix_track == 0
    for bad in (-2, "0", 1.5, True):
        data["tracks"]["mix_track"] = bad
        with pytest.raises(ConfigError, match="mix_track"):
            parse_config(data)
    data["tracks"]["mix_track"] = -1
    assert parse_config(data).mix_track == -1


def test_old_track_keys_give_clear_error():
    from conftest import base_config_data
    from autoclip.config import parse_config

    data = base_config_data()
    data["tracks"] = {"system_track": 0, "mic_track": 1, "mix_track": 0}
    with pytest.raises(ConfigError, match="replaced by"):
        parse_config(data)
