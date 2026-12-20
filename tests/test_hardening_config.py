"""REQ-17: per-machine overrides in an untracked config.local.toml.

Every test works on a copy of the tracked config.toml in tmp_path; the user's real
config.local.toml is never read here."""

from __future__ import annotations

import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from autoclip import cli
from autoclip.cli import check_review_dir
from autoclip.config import LOCAL_CONFIG_NAME, ConfigError, load_config, parse_config
from autoclip.paths import REPO_ROOT


@pytest.fixture
def cfg_path(tmp_path) -> Path:
    p = tmp_path / "config.toml"
    shutil.copyfile(REPO_ROOT / "config.toml", p)
    return p


def write_local(cfg_path: Path, text: str) -> Path:
    p = cfg_path.with_name(LOCAL_CONFIG_NAME)
    p.write_text(text, encoding="utf-8")
    return p


def test_req17_local_file_name_is_config_local_toml():
    assert LOCAL_CONFIG_NAME == "config.local.toml"


def test_req17_absent_local_file_same_as_config_toml(cfg_path):
    assert not cfg_path.with_name(LOCAL_CONFIG_NAME).exists()
    with cfg_path.open("rb") as f:
        assert load_config(cfg_path) == parse_config(tomllib.load(f))


def test_req17_local_keys_override_and_others_keep_base(cfg_path, tmp_path):
    base = load_config(cfg_path)
    review = tmp_path / "my review"
    write_local(cfg_path, (
        f"review_dir = '{review}'\n"
        "pre_seconds = 7.5\n"
        "\n[tracks]\n"
        "mic_track = 1\n"
    ))
    cfg = load_config(cfg_path)
    assert cfg.review_dir == review
    assert cfg.pre_seconds == 7.5
    assert cfg.mic_track == 1
    # keys not set in config.local.toml keep the config.toml value, also inside a [table]
    assert cfg.post_seconds == base.post_seconds
    assert cfg.score_tracks == base.score_tracks
    assert cfg.mix_track == base.mix_track
    assert cfg.class_weights == base.class_weights
    assert cfg.recording_extensions == base.recording_extensions
    assert cfg.disk_margin_gb == base.disk_margin_gb


def test_req17_empty_local_file_changes_nothing(cfg_path):
    base = load_config(cfg_path)
    write_local(cfg_path, "# nothing set yet\n")
    assert load_config(cfg_path) == base


def test_req17_only_the_local_file_next_to_config_is_read(cfg_path, tmp_path):
    base = load_config(cfg_path)
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    (elsewhere / LOCAL_CONFIG_NAME).write_text("pre_seconds = 3.0\n", encoding="utf-8")
    assert load_config(cfg_path) == base


@pytest.mark.parametrize("value", ["inf", "-inf", "nan"])
@pytest.mark.parametrize("key", ["pre_seconds", "post_seconds"])
def test_req17_non_finite_local_values_refused(cfg_path, key, value):
    write_local(cfg_path, f"{key} = {value}\n")
    with pytest.raises(ConfigError, match="finite"):
        load_config(cfg_path)


def test_req17_other_validation_applies_to_merged_values(cfg_path):
    write_local(cfg_path, "sensitivity = 0\n")
    with pytest.raises(ConfigError):
        load_config(cfg_path)
    write_local(cfg_path, "[tracks]\nscore_tracks = [1, 1]\n")
    with pytest.raises(ConfigError, match="score_tracks"):
        load_config(cfg_path)


@pytest.mark.parametrize("review", ["clips", "REPO"])
def test_req17_req14_merged_review_dir_still_checked(cfg_path, review):
    if review == "REPO":
        review = str(REPO_ROOT / "clips")
    write_local(cfg_path, f"review_dir = '{review}'\n")
    cfg = load_config(cfg_path)
    with pytest.raises(ValueError):
        check_review_dir(cfg.review_dir)


@pytest.mark.parametrize("text", ["pre_seconds = = 3\n", "[tracks\nmic_track = 1\n", "review_dir = 'unterminated\n",
                                  "\x00\x01 not toml"])
def test_req17_malformed_local_file_clear_error(cfg_path, text):
    write_local(cfg_path, text)
    with pytest.raises(ConfigError, match="config.local.toml"):
        load_config(cfg_path)


def test_req17_malformed_local_file_cli_exit_no_traceback(cfg_path, tmp_path, monkeypatch, capsys):
    write_local(cfg_path, "pre_seconds = = 3\n")
    monkeypatch.setattr(cli, "load_config", lambda: load_config(cfg_path))
    inp = tmp_path / "recordings"
    inp.mkdir()
    assert cli.main([str(inp), "--out", str(tmp_path / "review")]) == 2
    err = capsys.readouterr().err
    assert "config.local.toml" in err and "Traceback" not in err
    assert not (tmp_path / "review").exists()


def test_req17_malformed_config_toml_still_named(cfg_path):
    cfg_path.write_text("review_dir = = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="config.toml"):
        load_config(cfg_path)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not on PATH")
def test_req17_local_config_is_gitignored():
    ignored = subprocess.run(["git", "check-ignore", "-q", "--no-index", "config.local.toml"],
                             cwd=REPO_ROOT, capture_output=True)
    assert ignored.returncode == 0
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", "config.local.toml"],
                             cwd=REPO_ROOT, capture_output=True)
    assert tracked.returncode != 0  # never committed


def test_req17_tracked_config_has_placeholder_review_dir():
    with (REPO_ROOT / "config.toml").open("rb") as f:
        review_dir = tomllib.load(f)["review_dir"]
    assert not Path(review_dir).is_absolute()  # placeholder, not a real personal path
    assert ":" not in review_dir and "\\" not in review_dir and "/" not in review_dir
