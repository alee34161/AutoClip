"""Per-recording pipeline: probe -> extract -> score -> detect -> cut.

Writes only to work_dir (temp WAVs, score CSV) and review_dir/<recording name>/ (clips).
Never modifies the source recording.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from autoclip.config import Config
from autoclip.cut import CutError, check_cut_space, cut_clip
from autoclip.detect import DetectParams, Detection, PlannedClip, detect, rank_clips
from autoclip.extract import MediaInfo, check_extract_space, extract_track, probe, select_tracks
from autoclip.paths import require_within, safe_rmdir_if_empty, safe_unlink
from autoclip.score import TrackScores, Yamnet, score_wav, write_scores_csv

log = logging.getLogger(__name__)

SCORES_CSV = "scores.csv"


@dataclass
class RecordingResult:
    recording: Path
    status: str  # "ok" | "planned" | "skipped" | "error"
    message: str = ""
    planned: list[PlannedClip] = field(default_factory=list)
    clips_written: int = 0
    threshold: float | None = None


def detect_params(cfg: Config) -> DetectParams:
    return DetectParams(
        class_weights=cfg.class_weights,
        loudness_weight=cfg.loudness_weight,
        loudness_low_percentile=cfg.loudness_low_percentile,
        loudness_high_percentile=cfg.loudness_high_percentile,
        smooth_seconds=cfg.smooth_seconds,
        threshold_percentile=cfg.threshold_percentile,
        threshold_floor=cfg.threshold_floor,
        sensitivity=cfg.sensitivity,
        merge_gap_seconds=cfg.merge_gap_seconds,
        pre_seconds=cfg.pre_seconds,
        post_seconds=cfg.post_seconds,
        max_clip_seconds=cfg.max_clip_seconds,
    )


def run_detection(tracks: list[TrackScores], duration: float, cfg: Config) -> Detection:
    longest = max(tracks, key=lambda t: t.n_frames)
    return detect(
        [t.class_probs for t in tracks],
        [t.db for t in tracks],
        longest.center_s,
        duration,
        detect_params(cfg),
    )


def review_subfolder(review_dir: Path, recording: Path) -> Path:
    return review_dir / recording.stem


def has_files(folder: Path) -> bool:
    return folder.is_dir() and any(folder.iterdir())


def score_recording(
    src: Path,
    cfg: Config,
    get_yamnet: Callable[[], Yamnet],
    work_dir: Path,
    keep_work: bool,
    write_csv: bool,
) -> tuple[MediaInfo, list[TrackScores], Path | None]:
    """Extract + score every selected track. Temp WAVs are deleted after scoring unless
    keep_work; on any failure, every temp file created here is deleted."""
    info = probe(src)
    track_indices = select_tracks(info, cfg.system_track, cfg.mic_track)
    work = require_within(work_dir / src.stem, work_dir)
    check_extract_space(info, len(track_indices), work_dir, cfg.disk_margin_gb)

    created: list[Path] = []
    tracks: list[TrackScores] = []
    csv_path: Path | None = None
    ok = False
    try:
        yamnet = get_yamnet()
        class_names = list(cfg.class_weights)
        for a in track_indices:
            wav = work / f"track{a}.wav"
            safe_unlink(wav, work_dir)  # stale temp file from an earlier --keep-work run
            created.append(wav)
            extract_track(src, a, wav, work_dir)
            log.info("scoring %s audio track %d (%.0f s)...", src.name, a, info.duration)
            tracks.append(score_wav(wav, yamnet, class_names, a, cfg.chunk_seconds))
            if not keep_work:
                safe_unlink(wav, work_dir)
        if write_csv:
            csv_path = work / SCORES_CSV
            created.append(csv_path)
            write_scores_csv(csv_path, tracks, class_names, work_dir)
            log.info("scores saved to %s", csv_path)
        ok = True
    finally:
        if not ok:
            for p in created:
                safe_unlink(p, work_dir)
        if work.exists():
            safe_rmdir_if_empty(work, work_dir)
    return info, tracks, csv_path


def process_recording(
    src: Path,
    cfg: Config,
    get_yamnet: Callable[[], Yamnet],
    review_dir: Path,
    work_dir: Path,
    dry_run: bool,
    keep_work: bool,
) -> RecordingResult:
    out_dir = review_subfolder(review_dir, src)
    if has_files(out_dir):
        return RecordingResult(src, "skipped", f"review subfolder already has files: {out_dir}")

    # Dry-run persists nothing (no score CSV) unless --keep-work asks to keep work files.
    info, tracks, _csv = score_recording(
        src, cfg, get_yamnet, work_dir, keep_work, write_csv=(not dry_run) or keep_work
    )
    det = run_detection(tracks, info.duration, cfg)
    planned = rank_clips(det.clips, src.suffix.lower())
    result = RecordingResult(src, "planned" if dry_run else "ok", planned=planned, threshold=det.threshold)
    if dry_run or not planned:
        if not planned:
            result.message = "no moments above threshold"
        return result

    check_cut_space(det.clips, info.size_bytes, info.duration, review_dir, cfg.disk_margin_gb)
    out_dir = require_within(out_dir, review_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for pc in planned:
        try:
            cut_clip(src, out_dir / pc.filename, pc.clip.start, pc.clip.end, review_dir)
        except CutError as e:
            result.status = "error"
            result.message = f"{e} ({result.clips_written}/{len(planned)} clips written)"
            return result
        result.clips_written += 1
    return result
