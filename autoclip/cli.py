"""Command line: python -m autoclip <file-or-folder> [--out DIR] [--sensitivity X]
[--pre S] [--post S] [--dry-run] [--keep-work]"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Callable

from autoclip.config import Config, ConfigError, load_config
from autoclip.detect import format_timestamp
from autoclip.paths import WORK_DIR, is_within
from autoclip.pipeline import RecordingResult, process_recording
from autoclip.score import Yamnet, load_yamnet

log = logging.getLogger("autoclip")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m autoclip",
        description="Cut candidate highlight clips where voice chat erupts. "
        "Source recordings are only read, never modified.",
    )
    p.add_argument("path", type=Path, help="a recording, or a folder (only files directly inside it)")
    p.add_argument("--out", type=Path, help="review folder (default: review_dir in config.toml)")
    p.add_argument("--sensitivity", type=float, help="higher = more candidate clips (config default)")
    p.add_argument("--pre", type=float, help="seconds before the peak (default: pre_seconds)")
    p.add_argument("--post", type=float, help="seconds after the peak (default: post_seconds)")
    p.add_argument("--dry-run", action="store_true", help="print planned clips; write no clips, keep no files")
    p.add_argument("--keep-work", action="store_true", help="keep temp WAVs in data/work/")
    return p


def find_recordings(path: Path, extensions: tuple[str, ...]) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() not in extensions:
            raise ValueError(f"{path.name}: not a recording type from config ({', '.join(extensions)})")
        return [path]
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    raise FileNotFoundError(f"not found: {path}")


def check_review_dir(review_dir: Path) -> None:
    """The review folder must not be inside data/work (only temp files live there)."""
    if is_within(review_dir, WORK_DIR):
        raise ValueError(f"review folder must not be inside {WORK_DIR}")


def _plan_lines(planned) -> list[str]:
    return [
        f"  #{pc.rank:<3} {pc.filename:<24} peak {format_timestamp(pc.clip.peak_time)}  "
        f"score {pc.clip.score:.3f}  window {pc.clip.start:8.1f}-{pc.clip.end:8.1f} s "
        f"({pc.clip.end - pc.clip.start:.0f} s)"
        for pc in planned
    ]


def format_plan(result: RecordingResult) -> str:
    lines = [f"{result.recording.name}: {len(result.planned)} clip(s), threshold {result.threshold:.3f}"]
    lines += _plan_lines(result.planned)
    if result.unsure_threshold is not None:
        lines.append(f"  unsure/: {len(result.planned_unsure)} clip(s), bar {result.unsure_threshold:.3f}")
        lines += ["  " + line for line in _plan_lines(result.planned_unsure)]
    return "\n".join(lines)


def format_summary(results: list[RecordingResult], dry_run: bool) -> str:
    lines = ["", "Summary" + (" (dry run, nothing written)" if dry_run else "") + ":"]
    for r in results:
        if r.status == "planned":
            detail = f"{len(r.planned)} clip(s) + {len(r.planned_unsure)} unsure planned"
        elif r.status == "ok":
            detail = f"{r.clips_written} clip(s) + {r.unsure_written} unsure written"
        else:
            detail = r.status
        if r.message:
            detail += f" - {r.message}"
        if r.note:
            detail += f" (note: {r.note})"
        lines.append(f"  [{r.status.upper():7}] {r.recording.name}: {detail}")
    counts = {s: sum(r.status == s for r in results) for s in ("ok", "planned", "skipped", "error")}
    written = sum(r.clips_written for r in results)
    unsure = sum(r.unsure_written for r in results)
    lines.append(
        f"  {len(results)} recording(s): {counts['ok'] + counts['planned']} done, "
        f"{counts['skipped']} skipped, {counts['error']} error(s); {written} clip(s) + "
        f"{unsure} unsure written"
    )
    return "\n".join(lines)


def run(
    recordings: list[Path],
    cfg: Config,
    review_dir: Path,
    work_dir: Path,
    dry_run: bool,
    keep_work: bool,
    emit: Callable[[str], None] = print,
) -> list[RecordingResult]:
    """Process recordings one by one. `emit` receives user-facing text (dry-run plans)."""
    yamnet_holder: list[Yamnet] = []

    def get_yamnet() -> Yamnet:
        if not yamnet_holder:
            yamnet_holder.append(load_yamnet())
        return yamnet_holder[0]

    results: list[RecordingResult] = []
    seen_stems: dict[str, Path] = {}
    for i, src in enumerate(recordings, start=1):
        log.info("[%d/%d] %s", i, len(recordings), src)
        stem_key = src.stem.lower()
        if stem_key in seen_stems:
            results.append(RecordingResult(
                src, "skipped", f"same name as {seen_stems[stem_key].name} (review subfolder would clash)"
            ))
            continue
        seen_stems[stem_key] = src
        try:
            result = process_recording(src, cfg, get_yamnet, review_dir, work_dir, dry_run, keep_work)
        except Exception as e:  # one bad recording must not stop the batch
            log.debug("failure details", exc_info=True)
            result = RecordingResult(src, "error", f"{type(e).__name__}: {e}")
        if result.status == "skipped":
            log.warning("skipping %s: %s", src.name, result.message)
        elif result.status == "error":
            log.error("%s: %s", src.name, result.message)
        if dry_run and result.threshold is not None:
            emit(format_plan(result))
        results.append(result)
    return results


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config().with_overrides(
            sensitivity=args.sensitivity, pre_seconds=args.pre, post_seconds=args.post
        )
        recordings = find_recordings(args.path, cfg.recording_extensions)
    except (ConfigError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    review_dir = (args.out or cfg.review_dir).resolve()
    try:
        check_review_dir(review_dir)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not recordings:
        print(f"no recordings ({', '.join(cfg.recording_extensions)}) found in {args.path}")
        return 0
    log.info("review folder: %s", review_dir)

    results = run(recordings, cfg, review_dir, WORK_DIR, args.dry_run, args.keep_work)
    print(format_summary(results, args.dry_run))
    return 1 if any(r.status == "error" for r in results) else 0
