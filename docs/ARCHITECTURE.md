<!-- last-documented-commit: ca1ff57 -->
# Architecture

## Overview
auto-clipper is a local tool that scans game session recordings (OBS) and cuts highlight clips
where voice chat erupts. It runs after a session on the user's PC; nothing leaves the PC. A
custom classifier on YAMNet embeddings (roadmap step 8) is being built; phases 1-3 are done and
clip selection still uses the hand-set rules.

## How to run/test
- Install: `pip install --require-hashes -r requirements.txt` (every package is locked with
  hashes). Set `review_dir` in the gitignored `config.local.toml`; the tracked `config.toml`
  has an empty placeholder.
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
   Hidden moments (REQ-21): `deleted_unlabeled()` in `label_gui.py` lists unlabeled moments
   whose clip file is gone from the review folder (existence check only, via `clip_path()`).
   `fill()` leaves them out of the list and the status bar shows "N hidden: clip deleted"
   (`self.hidden`); the "X/Y labeled" total still counts them. Nothing is stored: a clip that
   reappears shows again on the next fill or Refresh. Labeled moments always stay listed. If the
   review folder itself is missing or unreadable, nothing is hidden. This lets the user delete
   clips in Explorer to free space (the tool never deletes them).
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

8. Go-public hardening (REQ-14 to REQ-20; `docs/changes/2026-12-20-go-public-hardening.md`):
   - Config: `config.py` reads `config.toml`, then merges the optional gitignored
     `config.local.toml` on top (unknown keys refused).
   - Paths: `paths.is_network_path` is an allowlist (relative and drive-letter paths only);
     `require_local` also checks the resolved path. `cli.check_review_dir` returns a resolved
     review folder that is absolute, local and outside the repo. `find_recordings` and candidate
     lists refuse network paths. `pipeline.bad_stem_reason` skips unusable recording names
     (`.`/`..`, trailing space or dot, Windows device names). `cli.cloud_warnings` warns (does
     not refuse) when the repo, real `data/`/`models/`, review folder or input is in OneDrive,
     Google Drive or Dropbox.
   - ffmpeg/ffprobe: every call on a recording passes `extract.RECORDING_INPUT` (local files
     only, `-format_whitelist` for the MP4/MOV family and Matroska/WebM) and
     `extract.media_input(path)` (resolved absolute local path).
   - YAMNet: `score.load_yamnet` checks the cache against a SHA-256 manifest
     (`models/yamnet-manifest.json`, written after the first download); mismatch, extra or
     missing file, or no manifest stops the run (delete `models/tfhub/` and re-download). The
     two `TFHUB_*` environment overrides are removed before loading.
   - Agents: `.claude/settings.json` has deny rules only (media, `.part`, `.npz`, embeddings,
     `models/`); web-capable agents have no shell; `.github/CODEOWNERS` owns every path.
     Rationale and layers are described in `WORKFLOW.md`.

## Key decisions
See `docs/decisions.md` (agent and privacy setup also in `WORKFLOW.md`).

## Known limitations
- Stream copy snaps to keyframes, so clip starts may shift slightly.
- A stray `.part` file can remain in `recut/` if the app is closed mid-re-cut (safe to delete).
- Closing the Label window mid-re-cut hides its summary.
- Hidden (deleted-clip) moments are re-checked only on Refresh or when a recording is loaded;
  Refresh rebuilds the list and selects the first row, and clearing a label on a moment whose
  clip is deleted leaves it listed until the next Refresh.
- Classifier results are provisional (few labels); the go/no-go bar for phase 4 is in
  `docs/decisions.md` (2026-12-19).
- The silent-friends note only works with exactly two scored tracks and a known `mic_track`.
- A `data/` folder that is a junction or symlink is not refused (only the cloud warning looks at
  where it really is).
- The YAMNet manifest is stored locally: it catches a swapped cache or a mirror, not an attacker
  who can already write to `models/` or `.venv`. Deny rules in `.claude/settings.json` are
  best-effort for shell commands.
- `setuptools` 80.10.2 has two known advisories, accepted until `tensorflow-hub` drops
  `pkg_resources` (see `docs/decisions.md`).
