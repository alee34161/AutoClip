"""Load and validate config.toml."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

from autoclip.paths import REPO_ROOT

DEFAULT_CONFIG_PATH = REPO_ROOT / "config.toml"
# Optional per-PC overrides next to config.toml (gitignored): personal paths such as review_dir.
LOCAL_CONFIG_NAME = "config.local.toml"


class ConfigError(ValueError):
    """config.toml is missing a key or has an invalid value."""


@dataclass(frozen=True)
class Config:
    review_dir: Path
    recording_extensions: tuple[str, ...]
    pre_seconds: float
    post_seconds: float
    recut_pre_seconds: float  # Label window re-cut dialog defaults
    recut_post_seconds: float
    merge_gap_seconds: float
    max_clip_seconds: float
    sensitivity: float
    threshold_percentile: float
    threshold_floor: float
    smooth_seconds: float
    unsure_percentile: float
    loudness_weight: float
    loudness_low_percentile: float
    loudness_high_percentile: float
    class_weights: dict[str, float] = field(default_factory=dict)
    score_tracks: tuple[int, ...] = ()  # audio stream positions; () = not confirmed
    mix_track: int = -1  # full-mix stream for labeled-moment game loudness; -1 = none
    mic_track: int = -1  # which scored track is the user's mic (classifier timing inputs)
    silent_track_active_share: float = 0.01  # run summary: friends track below this share = silent
    clip_weight: float = 1.0  # classifier: Clip label weight relative to Include
    l2_strength: float = 1.0  # classifier: L2 regularization
    pca_components: int = 12  # classifier: compressed size of the sound summaries
    review_per_hour: tuple[float, ...] = (5.0, 10.0, 20.0)  # report: review budgets (K per hour)
    chunk_seconds: float = 300.0
    disk_margin_gb: float = 5.0

    def with_overrides(self, **overrides: object) -> Config:
        """Return a copy with non-None overrides applied, re-validated."""
        changes = {k: v for k, v in overrides.items() if v is not None}
        cfg = replace(self, **changes)
        validate(cfg)
        return cfg


def _get(table: dict, key: str, where: str = "") -> object:
    if key not in table:
        raise ConfigError(f"config.toml: missing key '{where}{key}'")
    return table[key]


def _num(table: dict, key: str, where: str = "") -> float:
    value = _get(table, key, where)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"config.toml: '{where}{key}' must be a number, got {value!r}")
    return float(value)


def _int(table: dict, key: str, where: str = "") -> int:
    value = _get(table, key, where)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"config.toml: '{where}{key}' must be a whole number, got {value!r}")
    return value


def _review_per_hour(clf: dict) -> tuple[float, ...]:
    value = _get(clf, "review_per_hour", "classifier.")
    if (not isinstance(value, list) or not value
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value)):
        raise ConfigError(f"config.toml: 'classifier.review_per_hour' must be a list of numbers, got {value!r}")
    return tuple(float(v) for v in value)


def _mic_track(tracks: dict) -> int:
    value = _get(tracks, "mic_track", "tracks.")
    if isinstance(value, bool) or not isinstance(value, int) or value < -1:
        raise ConfigError(f"config.toml: 'tracks.mic_track' must be an audio stream number or -1, got {value!r}")
    return value


def _mix_track(tracks: dict) -> int:
    value = _get(tracks, "mix_track", "tracks.")
    if isinstance(value, bool) or not isinstance(value, int) or value < -1:
        raise ConfigError(f"config.toml: 'tracks.mix_track' must be an audio stream number or -1, got {value!r}")
    return value


def _track_list(tracks: dict) -> tuple[int, ...]:
    if "system_track" in tracks:  # old ShadowPlay layout (mic_track now has a new meaning)
        raise ConfigError(
            "config.toml: [tracks] system_track was replaced by score_tracks = [..] (list of "
            "audio stream numbers to score); mic_track now names your mic among them"
        )
    value = _get(tracks, "score_tracks", "tracks.")
    if not isinstance(value, list) or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in value):
        raise ConfigError(
            f"config.toml: 'tracks.score_tracks' must be a list of audio stream numbers "
            f"(0, 1, 2, ...), got {value!r}"
        )
    if len(set(value)) != len(value):
        raise ConfigError(f"config.toml: 'tracks.score_tracks' lists a track twice: {value!r}")
    return tuple(value)


def parse_config(data: dict) -> Config:
    """Build a Config from parsed TOML data (does not check tracks are confirmed)."""
    weights_raw = _get(data, "class_weights")
    if not isinstance(weights_raw, dict) or not weights_raw:
        raise ConfigError("config.toml: [class_weights] must list at least one class")
    weights = {}
    for name, w in weights_raw.items():
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise ConfigError(f"config.toml: class weight for {name!r} must be a number")
        weights[str(name)] = float(w)

    exts_raw = _get(data, "recording_extensions")
    if not isinstance(exts_raw, list) or not exts_raw:
        raise ConfigError("config.toml: recording_extensions must be a non-empty list")
    exts = tuple(str(e).lower() if str(e).startswith(".") else "." + str(e).lower() for e in exts_raw)

    tracks = _get(data, "tracks")
    resources = _get(data, "resources")
    clf = _get(data, "classifier")
    cfg = Config(
        review_dir=Path(str(_get(data, "review_dir"))),
        recording_extensions=exts,
        pre_seconds=_num(data, "pre_seconds"),
        post_seconds=_num(data, "post_seconds"),
        recut_pre_seconds=_num(data, "recut_pre_seconds"),
        recut_post_seconds=_num(data, "recut_post_seconds"),
        merge_gap_seconds=_num(data, "merge_gap_seconds"),
        max_clip_seconds=_num(data, "max_clip_seconds"),
        sensitivity=_num(data, "sensitivity"),
        threshold_percentile=_num(data, "threshold_percentile"),
        threshold_floor=_num(data, "threshold_floor"),
        smooth_seconds=_num(data, "smooth_seconds"),
        unsure_percentile=_num(data, "unsure_percentile"),
        loudness_weight=_num(data, "loudness_weight"),
        loudness_low_percentile=_num(data, "loudness_low_percentile"),
        loudness_high_percentile=_num(data, "loudness_high_percentile"),
        class_weights=weights,
        score_tracks=_track_list(tracks),
        mix_track=_mix_track(tracks),
        mic_track=_mic_track(tracks),
        silent_track_active_share=_num(tracks, "silent_track_active_share", "tracks."),
        clip_weight=_num(clf, "clip_weight", "classifier."),
        l2_strength=_num(clf, "l2_strength", "classifier."),
        pca_components=_int(clf, "pca_components", "classifier."),
        review_per_hour=_review_per_hour(clf),
        chunk_seconds=_num(resources, "chunk_seconds", "resources."),
        disk_margin_gb=_num(resources, "disk_margin_gb", "resources."),
    )
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    """Range checks. Raises ConfigError with a message the user can act on."""
    if not (math.isfinite(cfg.pre_seconds) and math.isfinite(cfg.post_seconds)):
        raise ConfigError("pre_seconds and post_seconds must be finite numbers")
    if cfg.pre_seconds < 0 or cfg.post_seconds < 0:
        raise ConfigError("pre_seconds and post_seconds must be >= 0")
    if cfg.pre_seconds + cfg.post_seconds <= 0:
        raise ConfigError("pre_seconds + post_seconds must be > 0 (clips would be empty)")
    if not (math.isfinite(cfg.recut_pre_seconds) and math.isfinite(cfg.recut_post_seconds)):
        raise ConfigError("recut_pre_seconds and recut_post_seconds must be finite numbers")
    if cfg.recut_pre_seconds < 0 or cfg.recut_post_seconds < 0:
        raise ConfigError("recut_pre_seconds and recut_post_seconds must be >= 0")
    if cfg.recut_pre_seconds + cfg.recut_post_seconds <= 0:
        raise ConfigError("recut_pre_seconds + recut_post_seconds must be > 0 (clips would be empty)")
    if cfg.merge_gap_seconds < 0:
        raise ConfigError("merge_gap_seconds must be >= 0")
    if cfg.max_clip_seconds < 0:
        raise ConfigError("max_clip_seconds must be >= 0 (0 = no limit)")
    if cfg.sensitivity <= 0:
        raise ConfigError("sensitivity must be > 0")
    if not 0 <= cfg.threshold_percentile <= 100:
        raise ConfigError("threshold_percentile must be between 0 and 100")
    if cfg.threshold_floor < 0:
        raise ConfigError("threshold_floor must be >= 0")
    if cfg.smooth_seconds < 0:
        raise ConfigError("smooth_seconds must be >= 0")
    if not 0 <= cfg.unsure_percentile <= 100:
        raise ConfigError("unsure_percentile must be between 0 and 100 (100 = no Unsure clips)")
    if not 0 <= cfg.loudness_low_percentile < cfg.loudness_high_percentile <= 100:
        raise ConfigError("need 0 <= loudness_low_percentile < loudness_high_percentile <= 100")
    if cfg.chunk_seconds < 10:
        raise ConfigError("resources.chunk_seconds must be >= 10")
    if cfg.disk_margin_gb < 0:
        raise ConfigError("resources.disk_margin_gb must be >= 0")
    if cfg.mic_track >= 0 and cfg.score_tracks and cfg.mic_track not in cfg.score_tracks:
        raise ConfigError("tracks.mic_track must be one of tracks.score_tracks (or -1)")
    if cfg.clip_weight <= 0 or cfg.l2_strength <= 0:
        raise ConfigError("classifier.clip_weight and classifier.l2_strength must be > 0")
    if cfg.pca_components < 1:
        raise ConfigError("classifier.pca_components must be >= 1")
    if not all(math.isfinite(k) and k > 0 for k in cfg.review_per_hour):
        raise ConfigError("classifier.review_per_hour values must be > 0")
    if not (math.isfinite(cfg.silent_track_active_share) and 0 <= cfg.silent_track_active_share <= 1):
        raise ConfigError("tracks.silent_track_active_share must be between 0 and 1")


def _read_toml(path: Path) -> dict:
    with path.open("rb") as f:
        try:
            return tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{path.name} is not valid TOML: {e}") from e


def merge_local(base: dict, local: dict, where: str = "") -> dict:
    """config.toml values with config.local.toml's on top (REQ-17). A local key must exist in
    config.toml (catches typos that would otherwise be ignored silently)."""
    out = dict(base)
    for key, value in local.items():
        if key not in base:
            raise ConfigError(f"{LOCAL_CONFIG_NAME}: unknown key '{where}{key}' (not in config.toml)")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ConfigError(f"{LOCAL_CONFIG_NAME}: '{where}{key}' must be a [table] like in config.toml")
            out[key] = merge_local(base[key], value, f"{where}{key}.")
        else:
            out[key] = value
    return out


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    """Read config.toml, plus the optional gitignored config.local.toml next to it."""
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    data = _read_toml(path)
    local = path.with_name(LOCAL_CONFIG_NAME)
    if local.is_file():
        data = merge_local(data, _read_toml(local))
    return parse_config(data)
