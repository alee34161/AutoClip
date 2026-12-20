"""Per-recording pipeline: probe -> extract -> score -> detect -> cut.

Writes only to work_dir (temp WAVs, score CSV), the labels dir next to it (candidate list for
labeling) and review_dir/<recording name>/ (clips, plus an unsure/ subfolder).
Never modifies the source recording.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from autoclip.config import Config
from autoclip.cut import CutError, check_cut_space, cut_clip
from autoclip.detect import DetectParams, Detection, PlannedClip, detect, rank_clips
from autoclip.extract import MediaInfo, check_extract_space, extract_track, probe, select_tracks
from autoclip.features import active_share
from autoclip.paths import require_within, safe_rmdir_if_empty, safe_unlink
from autoclip.score import TrackScores, Yamnet, score_wav, write_scores_csv

log = logging.getLogger(__name__)

SCORES_CSV = "scores.csv"
CANDIDATES_JSON = "candidates.json"
UNSURE_DIR = "unsure"


@dataclass
class RecordingResult:
    recording: Path
    status: str  # "ok" | "planned" | "skipped" | "error"
    message: str = ""
    planned: list[PlannedClip] = field(default_factory=list)
    clips_written: int = 0
    threshold: float | None = None
    planned_unsure: list[PlannedClip] = field(default_factory=list)
    unsure_written: int = 0
    unsure_threshold: float | None = None
    note: str = ""  # run-summary remark that changes nothing (e.g. silent friends track)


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
        unsure_percentile=cfg.unsure_percentile,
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


def silent_friends_note(tracks: list[TrackScores], mic_track: int, min_share: float) -> str:
    """Run-summary note when the friends track (the scored track that isn't mic_track) is above
    digital silence less than min_share of the time. Empty when the layout is unknown."""
    if mic_track < 0 or len(tracks) != 2 or mic_track not in [t.audio_index for t in tracks]:
        return ""
    friends = next(t for t in tracks if t.audio_index != mic_track)
    share = active_share(friends.db)
    if not share < min_share:  # NaN (empty track) or at/above the threshold: no note
        return ""
    return (f"friends track (audio #{friends.audio_index}) silent {100 * (1 - share):.0f}% of the time"
            " - likely a solo session")


# Names Windows treats as devices, not files (with any extension): "NUL.mp4" -> folder "NUL".
WINDOWS_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"} | {f"{p}{i}" for p in ("COM", "LPT") for i in range(10)}
)


def bad_stem_reason(stem: str) -> str:
    """Why a recording name can't be used for its folders, or "" if it's fine (REQ-16). "." and
    ".." would point at the parent folders; Windows drops a trailing space or dot, so two
    recordings could share one folder; Windows device names (CON, NUL, COM1, ...) aren't files."""
    if stem in (".", "..") or not stem.strip():
        return "unusable recording name (rename the file)"
    if stem.endswith((" ", ".")):
        return "recording name ends in a space or dot (rename the file)"
    if stem.split(".")[0].strip().upper() in WINDOWS_DEVICE_NAMES:
        return "recording name is a reserved Windows device name (rename the file)"
    return ""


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
    bad = bad_stem_reason(src.stem)
    if bad:
        raise ValueError(f"{src.name}: {bad}")
    info = probe(src)
    track_indices = select_tracks(info, cfg.score_tracks)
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
    ext = src.suffix.lower()
    planned = rank_clips(det.clips, ext)
    planned_unsure = rank_clips(det.unsure_clips, ext)
    result = RecordingResult(
        src, "planned" if dry_run else "ok", planned=planned, threshold=det.threshold,
        planned_unsure=planned_unsure, unsure_threshold=det.unsure_threshold,
        note=silent_friends_note(tracks, cfg.mic_track, cfg.silent_track_active_share),
    )
    if not planned:
        result.message = "no moments above threshold"
    if dry_run or not (planned or planned_unsure):
        return result

    check_cut_space(det.clips + det.unsure_clips, info.size_bytes, info.duration, review_dir, cfg.disk_margin_gb)
    out_dir = require_within(out_dir, review_dir)
    labels_dir = labels_dir_for(work_dir)
    write_candidates(labels_dir / src.stem / CANDIDATES_JSON, src, info,
                     [t.audio_index for t in tracks], planned, planned_unsure, labels_dir)

    for folder, clips, counter in ((out_dir, planned, "clips_written"),
                                   (out_dir / UNSURE_DIR, planned_unsure, "unsure_written")):
        if not clips:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        for pc in clips:
            try:
                cut_clip(src, folder / pc.filename, pc.clip.start, pc.clip.end, review_dir)
            except CutError as e:
                result.status = "error"
                result.message = (f"{e} ({result.clips_written}/{len(planned)} clips, "
                                  f"{result.unsure_written}/{len(planned_unsure)} unsure written)")
                return result
            setattr(result, counter, getattr(result, counter) + 1)
    return result


def labels_dir_for(work_dir: Path) -> Path:
    """data/labels next to data/work (tests pass a temporary work_dir)."""
    return work_dir.parent / "labels"


def write_candidates(
    path: Path,
    src: Path,
    info: MediaInfo,
    scored_tracks: list[int],
    planned: list[PlannedClip],
    planned_unsure: list[PlannedClip],
    labels_dir: Path,
) -> Path:
    """Save the clip list (timestamps, scores, file names only) for the Label view."""
    path = require_within(path, labels_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    clips = [
        {"set": name, "rank": pc.rank, "filename": pc.filename, "start": round(pc.clip.start, 3),
         "end": round(pc.clip.end, 3), "peak_time": round(pc.clip.peak_time, 3), "score": round(pc.clip.score, 4)}
        for name, group in (("main", planned), (UNSURE_DIR, planned_unsure)) for pc in group
    ]
    data = {
        "version": 1,
        "recording": str(src.resolve()),
        "recording_size": info.size_bytes,
        "duration": info.duration,
        "score_tracks": scored_tracks,  # tracks actually scored (single-track files: [0])
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "clips": clips,
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    log.info("candidate list saved to %s", path)
    return path
