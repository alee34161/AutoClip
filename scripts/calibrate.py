"""Roadmap step 5: calibration aid. Scores a recording (or re-reads a saved score CSV), then
writes a plot and prints the top moments so you can hand-check them in a video player.

Usage:
  python scripts/calibrate.py <recording>                 # extract + score, keep scores.csv
  python scripts/calibrate.py data/work/<name>/scores.csv  # re-plot saved scores, no rescoring
  options: --sensitivity X  --top N (default 25)

Outputs stay in data/work/<name>/ (private, gitignored): scores.csv, calibration.png.
No clips are cut. The plot and table contain scores/timestamps only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from autoclip.config import load_config  # noqa: E402
from autoclip.detect import format_timestamp, normalize_loudness, top_moments, weighted_score  # noqa: E402
from autoclip.paths import WORK_DIR, require_within  # noqa: E402
from autoclip.pipeline import run_detection, score_recording  # noqa: E402
from autoclip.score import MIN_SAMPLES, read_scores_csv, load_yamnet  # noqa: E402
from autoclip.extract import SAMPLE_RATE  # noqa: E402

TRACK_COLORS = ["#257de0", "#f47230"]  # validated categorical slots 1-2
INK, INK_2, GRID, SHADE = "#191919", "#666666", "#e7e7e7", "#efefef"


def plot(det, tracks, per_track, out_png: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    minutes = det.times / 60.0
    width = max(12.0, min(60.0, minutes[-1] / 6.0)) if minutes.size else 12.0
    fig, ax = plt.subplots(figsize=(width, 4.5), dpi=110)
    for c in det.clips:
        ax.axvspan(c.start / 60, c.end / 60, color=SHADE, lw=0, zorder=0)
    for i, (t, s) in enumerate(zip(tracks, per_track)):
        n = s.size
        ax.plot(minutes[:n], s, lw=0.6, alpha=0.8, color=TRACK_COLORS[i % 2],
                label=f"audio track {t.audio_index} (raw)", zorder=1)
    ax.plot(minutes, det.smoothed, lw=2, color=INK, label="combined, smoothed", zorder=2)
    ax.axhline(det.threshold, color=INK_2, lw=1.2, ls="--", label=f"threshold {det.threshold:.3f}", zorder=3)
    for rank, c in enumerate(sorted(det.clips, key=lambda c: -c.score)[:10], start=1):
        ax.annotate(f"#{rank}", (c.peak_time / 60, c.score), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=8, color=INK)
    ax.set_xlabel("minutes into recording", color=INK_2)
    ax.set_ylabel("score", color=INK_2)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=INK_2)
    ax.margins(x=0.005)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(0, -0.14), frameon=False, fontsize=8, ncols=4)
    for handle in leg.legend_handles:
        handle.set_linewidth(2)
        handle.set_alpha(1)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", type=Path, help="recording, or a scores.csv from data/work")
    ap.add_argument("--sensitivity", type=float)
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args(argv)

    cfg = load_config().with_overrides(sensitivity=args.sensitivity)
    target = args.target
    if target.suffix.lower() == ".csv":
        csv_path = require_within(target, WORK_DIR)
        tracks = read_scores_csv(csv_path)
        duration = max(t.start_s[-1] for t in tracks) + MIN_SAMPLES / SAMPLE_RATE
        name = csv_path.parent.name
    else:
        info, tracks, csv_path = score_recording(
            target, cfg, load_yamnet, WORK_DIR, keep_work=False, write_csv=True
        )
        duration, name = info.duration, target.stem
    tracks.sort(key=lambda t: t.audio_index)

    det = run_detection(tracks, duration, cfg)
    per_track = [
        weighted_score(t.class_probs, cfg.class_weights,
                       normalize_loudness(t.db, cfg.loudness_low_percentile, cfg.loudness_high_percentile),
                       cfg.loudness_weight)
        for t in tracks
    ]

    # Top moments regardless of threshold (near-misses included) for hand-checking.
    candidates = top_moments(det.smoothed, det.times, args.top, cfg.merge_gap_seconds)
    frame_of = {float(t): i for i, t in enumerate(det.times)}

    print(f"\n{name}: {duration / 60:.1f} min, tracks {[t.audio_index for t in tracks]}")
    print(f"threshold {det.threshold:.3f} (floor {cfg.threshold_floor}, p{cfg.threshold_percentile:g} "
          f"= {np.percentile(det.smoothed, cfg.threshold_percentile):.3f}, sensitivity {cfg.sensitivity:g})")
    print(f"clips at this setting: {len(det.clips)}")
    print(f"smoothed score percentiles: p50 {np.percentile(det.smoothed, 50):.3f}  "
          f"p90 {np.percentile(det.smoothed, 90):.3f}  p99 {np.percentile(det.smoothed, 99):.3f}  "
          f"max {det.smoothed.max():.3f}")
    print(f"\nTop {args.top} moments (check each in your player; note which are real reactions):")
    print(f"  {'#':>3}  {'time':>8}  {'score':>6}  {'clip?':5}  {'won':>4}  top YAMNet class per track (prob, dB)")
    for i, p in enumerate(candidates, start=1):
        f = frame_of[p.time]
        won = tracks[int(det.winner[f])].audio_index
        per = "  |  ".join(
            f"t{t.audio_index}: {t.top_class[f]} ({t.top_prob[f]:.2f}, {t.db[f]:.0f})"
            for t in tracks if f < t.n_frames
        )
        print(f"  {i:>3}  {format_timestamp(p.time).replace('-', ':'):>8}  {p.score:6.3f}  "
              f"{'yes' if p.score > det.threshold else 'no':5}  {won:>4}  {per}")

    out_png = require_within(WORK_DIR / name / "calibration.png", WORK_DIR)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plot(det, tracks, per_track, out_png, f"{name} - score over time (shaded = clip windows)")
    print(f"\nplot: {out_png}")
    if csv_path:
        print(f"scores: {csv_path}  (re-plot with: python scripts/calibrate.py \"{csv_path}\")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
