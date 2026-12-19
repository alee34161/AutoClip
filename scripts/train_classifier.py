"""Roadmap step 8, phase 3: train the classifier on your labels and report how it compares with
today's hand-set rules, testing one recording at a time.

Usage:  python scripts/train_classifier.py

Report only: prints it and saves a copy to data/classifier/report-<date-time>.txt (aggregate
numbers only, private, gitignored). No model is saved and clip selection doesn't change.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoclip.classifier import build_report, load_dataset  # noqa: E402
from autoclip.config import load_config  # noqa: E402
from autoclip.extract import NO_WINDOW  # noqa: E402
from autoclip.paths import DATA_DIR, LABELS_DIR, REPO_ROOT, WORK_DIR, require_within  # noqa: E402


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], check=True,
                             capture_output=True, text=True, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    cfg = load_config()
    ds = load_dataset(LABELS_DIR, WORK_DIR, cfg.mic_track, list(cfg.class_weights))
    report = build_report(ds, cfg.clip_weight, cfg.l2_strength, cfg.pca_components, git_commit(),
                          cfg.review_per_hour)
    print(report)
    out_dir = DATA_DIR / "classifier"
    path = require_within(out_dir / f"report-{datetime.now():%Y%m%d-%H%M%S}.txt", out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report + "\n", encoding="utf-8")
    print(f"\nsaved: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
