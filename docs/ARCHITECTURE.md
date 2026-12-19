<!-- last-documented-commit: 20108ad -->
# Architecture

## Overview
auto-clipper is a local tool that scans game session recordings (OBS) and cuts highlight clips
where voice chat erupts. It runs after a session on the user's PC; nothing leaves the PC. A
custom classifier on YAMNet embeddings (roadmap step 8) is being built; phases 1-3 are done and
clip selection still uses the hand-set rules.

## How to run/test
- GUI: double-click `AutoClip.bat`. CLI: `python -m autoclip <file-or-folder> [--out DIR] ...`.
- Tests: `.venv\Scripts\python.exe -m pytest -q` (synthetic audio only). Smoke test:
  `scripts/check_setup.py`. Classifier report: `scripts/train_classifier.py`.

## Folder map
See "Repo layout" in `docs/technical-notes.md`. In short: `autoclip/` (code), `tests/`,
`scripts/`, `config.toml`, `data/` (gitignored: work files, labels, classifier reports),
`docs/`.

## How it works
1. `pipeline.py` per recording: probe -> `extract` (ffmpeg, 16 kHz mono WAV per scored track) ->
   `score` (YAMNet + loudness, per-frame CSV, max over tracks) -> `detect` (threshold, smoothing,
   merge, padding, ranking) -> `cut` (ffmpeg stream copy) into
   `<review folder>/<recording>/` (+ `unsure/`). A `candidates.json` is written to
   `data/labels/<recording>/`.
   Config validation refuses non-finite `pre_seconds`/`post_seconds`; loading a candidate list
   refuses non-finite duration or clip start/end/peak_time/score.
2. `cli.py` / `gui.py` drive the pipeline; batch runs report per-recording written/skipped/errors.
3. Label window (`label_gui.py`, `labels.py`): the user labels moments Clip / Include / No;
   labeled moments get saved embeddings (+ pitch, loudness) in `data/labels/`. `classifier.py`,
   `features.py`, `pitch.py` and `scripts/train_classifier.py` train and report (aggregate only).
4. Re-cut (REQ-10): the Label window's "Re-cut Clip labels..." button opens a dialog (seconds
   before/after peak, pre-filled from `recut_pre_seconds`/`recut_post_seconds`). A background
   thread calls `recut.run_recut`, which cuts each Clip-labeled moment (peak - pre to peak + post
   from `candidates.json`, clamped) from the original recording into
   `<review folder>/<recording>/recut/`, flat, same names as the originals. Existing names are
   skipped; each clip goes to a `.part` temp file and is renamed when complete. A lock owned by
   the main window allows one re-cut at a time. A summary dialog reports written/skipped/errors.
   `paths.py` enforces write/delete confinement throughout.
5. Training report (`scripts/train_classifier.py`, `classifier.py`; report-only, aggregate numbers
   only; REQ-11). Clip and Include count equally (`clip_weight = 1.0`); the Clip-only column is
   kept. Sections: spread (min/median/max) and a bootstrap interval by recording (1000 resamples,
   fixed seed) with the number of test recordings; review-budget recall per hour of footage at
   each K in `review_per_hour` (rules vs classifier, fully labeled recordings only, plus a
   "classifier minus rules" interval); main/Unsure breakdown; pooled yes>No and flagged moments
   per hour (a rough guide, since each recording's scores come from a different held-out model).
6. Level inputs (REQ-12, feature set v2, `features.py`): absolute peak dBFS, peak vs the
   recording's typical speech level, and the friends track's active share, computed from the
   same run's score file (no saved-embedding format change). Digital silence is ignored.
7. Run-summary note (REQ-13, `pipeline.silent_friends_note`): when the friends track (the scored
   track that is not `mic_track`) is active less than `[tracks] silent_track_active_share` of the
   time, `RecordingResult.note` is shown in the summary. It changes no clips.

## Key decisions
See `docs/decisions.md`.

## Known limitations
- Stream copy snaps to keyframes, so clip starts may shift slightly.
- A stray `.part` file can remain in `recut/` if the app is closed mid-re-cut (safe to delete).
- Closing the Label window mid-re-cut hides its summary.
- Classifier results are provisional (few labels); the go/no-go bar for phase 4 is in
  `docs/decisions.md` (2026-12-19).
- The silent-friends note only works with exactly two scored tracks and a known `mic_track`.
