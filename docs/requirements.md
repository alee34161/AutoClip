# Requirements

Read by `test-writer`, `reviewer` and `planner` when needed (not loaded into every session).
IDs are stable: tests reference them, so don't renumber; mark removed ones REMOVED.
Status: TODO / IN PROGRESS / DONE / REMOVED. Statuses below are a first guess from the
roadmap (steps 1–7 done, step 8 in progress). **Check and correct them.**
Safety behavior (read-only sources, no overwrite, batch handling) is defined in CLAUDE.md §2;
REQ-7 and REQ-8 restate it so it gets tests.

---

## REQ-1: Input is one recording or a folder
**Status:** DONE
**Acceptance criteria:**
- The CLI accepts a single recording file, or a folder.
- For a folder, only the video files directly inside it are processed, not subfolders.

## REQ-2: Output goes to the review folder, one subfolder per recording
**Status:** DONE
**Acceptance criteria:**
- Clips are written under `review_dir` from `config.toml`; `--out <dir>` overrides it for that run.
- Each recording gets its own subfolder named after the recording's file name without extension.
- The tool writes all plausible candidate clips there (default sensitivity leans permissive).

## REQ-3: Unsure candidates
**Status:** DONE
**Acceptance criteria:**
- Inside each recording's subfolder, `unsure/` holds weaker candidates: the top
  `unsure_percentile` moments that are not in the main results, for the user to label for
  the step-8 classifier.
- `unsure_percentile = 100` turns this off.

## REQ-4: Clip naming is rank + timestamp
**Status:** DONE
**Acceptance criteria:**
- Clip names are `<rank>_<HH-MM-SS>.mp4`, e.g. `03_00-41-12.mp4` = 3rd-highest score, peak
  at 00:41:12 in the recording.
- Rank is zero-padded so files sort correctly in Explorer.

## REQ-5: The tool never touches clips or originals after writing
**Status:** DONE
**Acceptance criteria:**
- There is no sort/move/review command; the user reviews, renames, edits and moves clips
  themselves in Explorer.
- The tool never modifies clips after writing them.
- The original recording is never modified or deleted, before or after review.

## REQ-6: CLI shape
**Status:** DONE
**Acceptance criteria:**
- `python -m autoclip <file-or-folder> [--out DIR] [--sensitivity X] [--pre S] [--post S] [--dry-run] [--keep-work]`
- `--dry-run` prints planned clips (rank, timestamp, score, window) and writes nothing.
- `--keep-work` keeps intermediate WAVs in `data/work/`; otherwise they are deleted after scoring.

## REQ-7: Batch runs survive failures
**Status:** DONE
**Acceptance criteria:**
- One failing recording doesn't stop the batch and leaves no partial temp files.
- A per-recording summary is printed at the end: clips written / skipped / errors.

## REQ-8: No overwriting existing output
**Status:** DONE
**Acceptance criteria:**
- If a recording's review subfolder already exists and contains files, that recording is
  skipped with a message, and the rest of the batch continues.

## REQ-9: Step 8 custom classifier
**Status:** IN PROGRESS
**Description:** classifier on YAMNet embeddings, trained on the user's own labels.
**Phases:** Unsure clips + candidate list (done) → GUI Label view + embeddings →
training + cross-validation report (aggregate numbers only) → classifier mode, switched on
only after reviewing results with the user.
**Acceptance criteria:** to be written with the user per phase, before that phase is built.

## REQ-10: Re-cut Clip labels longer from the Label window
**Status:** DONE
**Description:** The user labels with short clips (e.g. pre 5 s / post 10 s) to save time, then
wants longer versions of the moments labeled Clip. A "Re-cut Clip labels" button in the Label
window (`autoclip/label_gui.py`) cuts them.
**Acceptance criteria:**
- Only moments labeled `Clip` are re-cut; `Include`, `No` and unlabeled moments are not.
- Clicking the button opens a dialog with "Seconds before peak:" and "Seconds after peak:", pre-filled from the
  new `config.toml` keys `recut_pre_seconds` (default 20) and `recut_post_seconds` (default 10).
  The values are editable each time; invalid input (non-numeric, negative, non-finite such as inf/nan) is refused with a
  message and nothing is cut. Each new key has an explanatory comment in `config.toml`; non-finite values in the two config keys are rejected at config load.
- Window = peak time - pre to peak time + post, using the peak time from `candidates.json`
  (not the original clip's start/end), clamped to 0 and the recording's length.
- Output goes to `<review folder>/<recording>/recut/`, using the original clip's file name
  (`<rank>_<HH-MM-SS><ext>`). All re-cut clips go in that one folder, including moments that
  came from `unsure/`; there is no `recut/unsure/`. `recut/` is created only if at least one
  clip will be written.
- The original short clips and everything else in the review folder are never modified, moved,
  renamed or deleted.
- Scope is only the recording currently open in the Label window.
- If a file with the same name already exists in `recut/`, that clip is skipped (never
  overwritten) and the rest are still cut. A summary (written / skipped / errors) is shown at
  the end. One clip failing does not stop the others.
- Partial files: each clip is written to a temporary file in `recut/` named
  `<clip stem>.<pid>.<token>.part<ext>` (random 8-hex token per clip), then renamed to the final name when ffmpeg succeeds (never
  overwriting: if the final name exists by then, it is reported as an error and the temp file
  deleted). If ffmpeg fails, only that run's own temp file is deleted. A pre-existing `.part`
  file with that name is never touched (reported as error). This is a new deletion exception
  (CLAUDE.md section 2).
- Source is the recording path stored in `candidates.json`. If it is missing, or its size
  differs from `recording_size`, the re-cut is refused with a message and nothing is written.
- Free disk space is checked before cutting; if too low, nothing is written and a message is
  shown.
- Cutting is stream copy like the main cut (`-map 0 -c copy`, all tracks kept), with the same
  ffmpeg safety rules (argument list, `-nostdin`, `-n`, local files only).
- The cut runs in a background thread so the window stays responsive.
- Only one re-cut runs at a time: a second start is refused with a message, even from a
  reopened Label window (the lock is owned by the main window). The lock is released if a
  re-cut fails to start.
- Write-location change: `<review folder>/<recording>/recut/` is an additional allowed write
  location (CLAUDE.md section 2 is updated by the main session).
- Testable with synthetic media: generate a short video with audio tracks, a matching
  `candidates.json` and labels; check the window math (clamping), output names/location,
  Clip-only selection, skip-on-existing, refusal on missing/size-mismatched source, and that
  the originals are unchanged.

## REQ-11: Classifier training report improvements (report-only)
**Status:** DONE
**Description:** The training report (`scripts/train_classifier.py`) gets better uncertainty and
review-budget numbers so the phase-4 go/no-go can be judged. Report-only: no change to what is
trained, to the clips, or to any output other than the report.
**Acceptance criteria:**
- Aggregate numbers only: no recording names, timestamps or per-moment values in the report.
- Spread (min / median / max) of the headline metrics across test recordings, plus a bootstrap
  interval by recording (1000 resamples, fixed seed, so reruns match; stated in the report
  header). The number of test recordings is shown next to every interval.
- Review-budget recall: for each K in `[classifier] review_per_hour` (default `[5, 10, 20]`),
  the share of positives (Clip + Include) found in the top K candidates per hour of footage,
  rules vs classifier. Computed only on fully labeled recordings (every main + Unsure candidate
  labeled). If there are none, the report prints "needs fully labeled recordings".
- Main/Unsure breakdown: positives the rules left in Unsure, and how many of those the
  classifier ranks into the top K.
- Pooled cross-recording metric: yes>No pooled across recordings, and false positives per hour.
  "Flagged": the classifier flags a moment when its probability is above 0.5 (decision > 0);
  the rules flag their main clips. Clip/Include flagged per hour is reported too, so the No rate
  cannot be read alone.
- Top K per hour = round(K x recording hours) (Python `round`, halves to even), at least 1, at
  most all candidates. "Today's order" for the rules = all main clips by rule score, then Unsure
  by rule score.
- The report also shows a bootstrap interval for "classifier minus rules" on the same pairs
  (an interval including 0 = no clear difference).
- Clip and Include count equally in training (`clip_weight = 1.0`); the Clip-only column stays
  and is report-only.
- Edge cases: a recording with only one label kind; zero fully labeled recordings; K larger
  than the candidate count; missing class scores. None may crash the report.
- Tests use synthetic arrays/audio only.

## REQ-12: Classifier inputs for quiet sessions (report-only)
**Status:** DONE
**Description:** New classifier inputs so the report can show whether quiet recordings (normal
talking stretched to "fully loud" by relative loudness) can be told apart. Feature-set version
is bumped; report-only, no change to clip detection or output.
**Acceptance criteria:**
- Per track: absolute peak dBFS; peak versus the recording's typical speech level (median of
  the active frames); and the friends track's active share over the recording.
- Computed from the same run's `scores.csv` dB column; no change to the saved-embedding format.
- Digital-silence frames are ignored ("active" = more than 0.5 dB above the -100 dBFS floor).
  An all-silent track gives missing abs_peak_db / peak_vs_speech (not -100) and does not crash;
  its active share is 0, not missing.
- Tests use synthetic arrays/audio only.

## REQ-13: Silent friends track note in the run summary
**Status:** DONE
**Description:** When a recording's friends (Discord) track is active less than
`[tracks] silent_track_active_share` (default 0.01, i.e. 1%) of the time, the run summary
notes it. "Active" means above digital silence.
**Acceptance criteria:**
- The note appears in the run summary only; which clips are cut does not change.
- Edge cases: an all-silent track is noted; a missing track is handled without crash (no false
  note, or a clear "track missing" message); a track at exactly the threshold is not "silent".
- The config key is `[tracks] silent_track_active_share` (default 0.01), documented in
  `config.toml`. It sits under `[tracks]`, not `[classifier]`: it is a track-layout / run-summary
  setting.
- Tests use synthetic audio only.
