"""GUI helpers (no window is opened)."""

import json

import pytest

from autoclip.config import ConfigError
from autoclip.gui import (
    GuiState, apply_settings, clean_path_text, folder_to_open, load_state, save_state,
)
from autoclip.paths import UnsafePathError
from conftest import make_config


def test_state_roundtrip(tmp_path):
    p = tmp_path / "data" / "gui_state.json"
    s = GuiState(last_input_dir="D:\\Videos", review_dir="D:\\Clips", sensitivity=1.5,
                 pre_seconds=20.0, post_seconds=10.0)
    save_state(s, p, data_dir=tmp_path / "data")
    assert load_state(p) == s


def test_state_tolerates_missing_and_bad_files(tmp_path):
    assert load_state(tmp_path / "nope.json") == GuiState()
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert load_state(bad) == GuiState()
    odd = tmp_path / "odd.json"
    odd.write_text(json.dumps({"review_dir": 5, "sensitivity": "high", "pre_seconds": 3, "extra": 1}))
    assert load_state(odd) == GuiState(pre_seconds=3.0)


def test_state_only_saved_inside_data(tmp_path):
    with pytest.raises(UnsafePathError):
        save_state(GuiState(), tmp_path / "elsewhere.json", data_dir=tmp_path / "data")


def test_clean_path_text():
    assert clean_path_text('  "D:\\Videos\\a b.mp4"  ') == "D:\\Videos\\a b.mp4"


def test_apply_settings_validates():
    base = make_config()
    cfg = apply_settings(base, "2", "15", "5.5")
    assert (cfg.sensitivity, cfg.pre_seconds, cfg.post_seconds) == (2.0, 15.0, 5.5)
    with pytest.raises(ValueError, match="Sensitivity"):
        apply_settings(base, "lots", "15", "5")
    with pytest.raises(ConfigError):
        apply_settings(base, "0", "15", "5")


def test_folder_to_open(tmp_path):
    review = tmp_path / "review"
    (review / "game").mkdir(parents=True)
    assert folder_to_open(review, [tmp_path / "game.mp4"]) == review / "game"
    assert folder_to_open(review, [tmp_path / "other.mp4"]) == review
    assert folder_to_open(review, [tmp_path / "game.mp4", tmp_path / "b.mp4"]) == review
