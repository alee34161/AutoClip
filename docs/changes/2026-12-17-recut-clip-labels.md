# 2026-12-17 – Re-cut Clip labels (REQ-10)

## Summary
The Label window has a new "Re-cut Clip labels..." button. It cuts longer versions of the moments
labeled Clip in the open recording into `<review folder>/<recording>/recut/`, with a
user-editable seconds-before/after-peak dialog. The original short clips are never touched.
Reviewer: PASS. Security reviewer: PASS (one lock-hardening tweak accepted). Full suite: 180 passed.

## Why
The user labels with short clips (e.g. 5 s before / 10 s after) to save time, then wants longer
versions of the kept moments.

## What changed
- `autoclip/recut.py` (new): `check_durations`, `recut_window` (peak - pre to peak + post, clamped
  to the recording), `plan_recut` (Clip labels only), `run_recut` (skip existing names; refuse if
  the recording is missing or its size differs from `recording_size`; disk-space check; stream
  copy via the main cut function; one failing clip does not stop the rest), `part_path`.
  Each clip is cut to `<stem>.<pid>.<token>.part<ext>` (random 8-hex token) and renamed to the
  final name; on failure only that temp file is deleted.
- `autoclip/label_gui.py`: button, dialog ("Seconds before peak:" / "Seconds after peak:",
  pre-filled from config), background thread, summary (written / skipped / errors).
- `autoclip/gui.py`: owns the re-cut lock and passes config defaults and disk margin to the Label
  window.
- `autoclip/config.py`, `config.toml`: new keys `recut_pre_seconds = 20.0`,
  `recut_post_seconds = 10.0` (finite, >= 0, sum > 0).
- `autoclip/paths.py`: docstrings for the new deletion exception. `CLAUDE.md` section 2 updated
  by the main session (`recut/` is an allowed write location; failed re-cut temp-file deletion).
- `tests/test_recut.py` (new, 36 test functions / 58 cases, synthetic media).

## Decisions made
All recorded in `docs/decisions.md` (section "Re-cut Clip labels (2026-12-17)"): Clip-only, dialog
with config defaults, flat `recut/` (no `recut/unsure/`), window around the peak, current
recording only, skip never overwrite, source check, temp file + rename, unique temp names + one
re-cut at a time, dialog wording, final-file-appeared counts as error, lock released on failed
start, non-finite check scope.

## Tests
`tests/test_recut.py`: window math and clamping, Clip-only selection, output names/location,
skip on existing, refusal on missing or size-mismatched source, temp-file handling, lock
behavior (including 3 tests for releasing the lock when a re-cut fails to start), non-finite input. Dialog pre-fill and messages were checked by hand (needs a Tk
display).

## User-facing notes
- If the whole app is closed in the middle of a re-cut, a stray `.part` file can remain in
  `recut/`. It is safe to delete by hand; later runs never touch it.
- If the Label window is closed in the middle of a re-cut, the summary is not shown; the result
  is visible in the recut folder.

## Follow-ups
- Planned small change: refuse non-finite values for the main `pre_seconds`/`post_seconds` and
  for `candidates.json` `peak_time`/`duration`.
