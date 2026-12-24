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

---

## Go-public hardening (REQ-14 to REQ-20)
Added 2026-12-20 before the repo is made public. Behavioral only; implementation is split
into two code steps (REQ-14 to REQ-18 first, REQ-19 and REQ-20 second).

## REQ-14: The review folder must be absolute and outside the repo
**Status:** DONE
**Description:** Clips are derived from private recordings, so they must never be written
where git could pick them up.
**Acceptance criteria:**
- `review_dir` (from config or `--out`) must be an absolute path. A relative path is refused
  with a clear message and nothing is written.
- `review_dir` must not be the repo folder or inside it (checked after resolving the path, so
  `..` segments and links cannot get around it). If it is, the run is refused with a clear
  message and nothing is written.
- The same checks apply to `--out`.
- A review folder on a network share or a non-drive path (see REQ-15) is refused, including a
  mapped network drive that resolves to a network path.
- The tracked `config.toml` holds only a placeholder `review_dir` (see REQ-17), so a fresh
  clone must be configured before it can write clips.

## REQ-15: Recordings on network shares are refused
**Status:** DONE
**Description:** Reading recordings from a network location could expose them to other
machines or make path checks unreliable.
**Acceptance criteria:**
- A recording path (an input file, an input folder, or a `recording` entry in a candidate
  list) on a Windows network share (`\\host\share` form, or the extended `\\?\UNC\` form) is
  refused with a clear message.
- The check is an allowlist, done on the path text before anything is opened: only relative
  paths and drive-letter paths (`X:\`, `\\?\X:\`, `\\.\X:\`) count as local. Everything else
  that starts with a slash or backslash is refused: UNC, volume-GUID, device, `\??\` and
  root-relative paths. A mapped network drive that resolves to a network path is refused too.
- For a batch, a refused recording is reported and the rest of the batch continues; a refused
  input folder refuses the whole input.
- A refused candidate-list entry means that list is not loaded and nothing is written from it.
- Local drive paths are unaffected.

## REQ-16: Unusable recording names are skipped
**Status:** DONE
**Description:** Some file names break the per-recording output and work folders or collide on
Windows.
**Acceptance criteria:**
- A recording whose name without extension (stem) is `.` or `..`, or ends in a space or a
  dot, is skipped with a message that says why.
- The batch continues with the remaining recordings; the skip appears in the per-recording
  summary as skipped (REQ-7).
- No work or output folder is created for a skipped recording.
- A stem that is a Windows device name (CON, PRN, AUX, NUL, COM0-9, LPT0-9, with any
  extension after it) is skipped the same way.
- Ordinary names (including ones with spaces or dots in the middle) are unaffected.

## REQ-17: Per-machine overrides in an untracked `config.local.toml`
**Status:** DONE
**Description:** Machine-specific values (such as `review_dir`) live outside git.
**Acceptance criteria:**
- An optional `config.local.toml` next to `config.toml` is read if present. Its keys override
  the same keys in `config.toml`; keys it does not set keep the `config.toml` value.
- If the file is absent, behavior is unchanged from using `config.toml` alone.
- `config.local.toml` is gitignored. The tracked `config.toml` contains a placeholder
  `review_dir`, not a real personal path.
- The same validation applies to the merged values (for example REQ-14 for `review_dir`,
  and the existing rejection of non-finite numbers).
- A key in `config.local.toml` that does not exist in `config.toml` (a typo), or a single
  value where `config.toml` has a table, is refused with a message naming the key.
- A malformed `config.local.toml` produces a clear error naming the file, not a crash trace.

## REQ-18: Warning when data is in a cloud-synced folder
**Status:** DONE
**Description:** The privacy rules keep recordings, `data/` and clips out of cloud-synced
folders. This makes a violation visible at startup.
**Acceptance criteria:**
- At startup, a warning (not a refusal) is printed if the repo folder, the review folder or
  an input path is inside a OneDrive folder (including the locations named by the
  `OneDrive` and `OneDriveConsumer` environment variables), a Google Drive folder, or a
  Dropbox folder.
- OneDrive detection also covers the `OneDriveCommercial` environment variable.
- The warning names which location triggered it (auto-clipper folder, data folder, models
  folder, review folder, or input), and the run continues. The real (resolved) `data/` and
  `models/` folders are checked as well, so a link pointing into a synced folder is noticed.
- No warning when none of them is in such a folder.
- The check makes no network call and reads no file contents.

## REQ-19: YAMNet model files are integrity-checked
**Status:** DONE
**Description:** The only allowed download is the official YAMNet model (CLAUDE.md section
2). After that download, the cached files must not change unnoticed.
**Acceptance criteria:**
- After the first successful download, a SHA-256 manifest of the cached model files is
  recorded inside `models/` (gitignored).
- Every model load verifies the cached files against the manifest. On a mismatch, a missing
  listed file, or an unreadable manifest, the load stops with a clear message and the tool
  does not use the model. An extra file in the cache that the manifest does not list also
  fails the check.
- If the cache exists with no manifest (for example from before this feature), the load is
  refused with a clear message telling the user to delete `models/tfhub/` and re-download
  the model (which records a new manifest). There is no silent load and no command that
  records a manifest for an existing cache.
- Environment overrides that weaken the model download are ignored: certificate-check
  disabling (`TFHUB_DISABLE_CERT_VALIDATION`) and model-load-format overrides
  (`TFHUB_MODEL_LOAD_FORMAT`) have no effect on loading YAMNet.
- Works fully offline after the first download (no new network access).
- Tests use synthetic stand-in files, never the real model download.

## REQ-20: Only expected container formats are accepted for recordings
**Status:** DONE
**Description:** ffmpeg and ffprobe normally detect an input's format from its content, so a
file with a misleading extension could be parsed by an unexpected demuxer.
**Acceptance criteria:**
- Every ffmpeg and ffprobe call that reads a recording accepts only the MP4/MOV family
  (MP4, MOV, M4A, 3GP, 3G2, MJ2) and Matroska/WebM formats.
- A file that is some other format (including one renamed to a media extension) is refused
  with a clear message that names the allowed formats (MP4/MOV/MKV/WebM); in a batch, the recording is reported as an error and the rest
  continue (REQ-7).
- Normal OBS (MKV/MP4) and ShadowPlay (MP4) recordings are unaffected.
- The ffmpeg safety rules in CLAUDE.md section 2 still apply (argument list, `-nostdin`, `-n`,
  local files only).
- Testable with synthetic media: a generated MP4 and a generated MKV are accepted; a generated
  file of another format is refused.

## REQ-21: Deleted clips of unlabeled moments are hidden in the Label window
**Status:** DONE
**Description:** To free disk space, the user deletes clip files from the review folder
themselves (in Explorer), keeping only the original recordings, scores (`data/work/`) and
labels (`data/labels/`). Labels, embeddings and re-cuts are computed from the original
recording, so labeled clips are already safe to delete. The tool itself still never deletes
clips (CLAUDE.md section 2 unchanged). Decided with the user 2026-12-23.
**Acceptance criteria (user decisions):**
- When the clip file of an UNLABELED moment is missing from the review folder, the Label
  window hides that moment from its list.
- Nothing is written to `labels.json` for a hidden moment, and it never becomes training data.
  A deleted clip is not counted as a "No" label, and no "ignored" mark is stored.
- No state is stored: if the clip file reappears, the moment shows again.
- The status bar shows how many moments are hidden because their clip was deleted (for
  example "12 hidden: clip deleted").
- (Added 2026-12-23, after review.) If the review folder itself does not exist (drive
  unplugged, folder renamed), nothing is hidden. A missing per-recording subfolder still hides
  all of its unlabeled moments.
- (Added 2026-12-23, after review.) The Label window's Refresh button re-checks the current
  recording for deleted clips.
- (Added 2026-12-23, after review.) The "X/Y labeled" total Y keeps counting hidden moments;
  the hidden count is shown separately (e.g. "20/30 labeled | 10 hidden: clip deleted").
**Acceptance criteria (implementation details from the main session, not user decisions):**
- Labeled moments (clip / include / no) are always listed even if their clip is missing;
  opening one keeps showing the existing "Clip not found" message.
- Hiding applies regardless of the "Only unlabeled" checkbox.
- If the review folder cannot be resolved (invalid or not set), or cannot be read
  (permission/OS error), nothing is hidden.
- Only existence checks (`Path.is_file`) are used, on paths built by `clip_path()` inside the
  recording's clip folder; no clip file is opened or read.
- Code touched: `autoclip/label_gui.py`: new `deleted_unlabeled()`, `fill()`,
  `update_status()`, `refresh_recordings()`, and a `self.hidden` attribute. `open_clip()` and
  `clip_path()` are unchanged.
