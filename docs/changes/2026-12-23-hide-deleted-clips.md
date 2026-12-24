# 2026-12-23 – Hide deleted clips in the Label window (REQ-21)

## Summary
The Label window now hides unlabeled moments whose clip file was deleted from the review folder,
so the user can free disk space by deleting clips in Explorer and keep only recordings, scores
and labels. Nothing is stored or labeled for hidden moments. Reviewer: PASS. Security reviewer:
PASS. Full suite: 487 passed.

## Why
The user is short on disk space. Labels, embeddings and re-cuts come from the original
recording, so labeled clips were already safe to delete; unlabeled ones needed to stop
cluttering the list (and failing with "Clip not found") once deleted.

## What changed
- `autoclip/label_gui.py`: new `deleted_unlabeled(review_dir, cands, store)` (existence checks
  with `Path.is_file` on `clip_path()` paths inside the recording's folder; no file is opened);
  `fill()` skips hidden moments (also when "Only unlabeled" is off) and sets `self.hidden`;
  `update_status()` appends "N hidden: clip deleted"; `refresh_recordings()` re-runs `fill()`
  when the current recording stays selected. `open_clip()` and `clip_path()` unchanged.
- `tests/test_labels.py`: REQ-21 tests using empty placeholder files (no real media).
- `docs/requirements.md`: REQ-21, status DONE. No config keys added.

## Decisions made
- Hide only, no label, no stored state; reappearing clips show again. Rejected: an "ignored"
  mark in `labels.json`; counting a deleted clip as "No" (may be deleted for space).
- The user deletes clips; the tool never does. Rejected: tool/Claude deleting.
- Status bar shows the hidden count; the X/Y total keeps hidden moments.
- Missing review folder hides nothing; a missing recording subfolder hides its unlabeled moments.
- Refresh re-checks the open recording.
- Implementation details (main session, not user decisions): labeled moments always listed;
  unreadable review folder or an unsafe path hides nothing.
See `docs/decisions.md` (2026-12-23).

## Tests
487 passed (full suite), including REQ-21 tests for hidden/not hidden, labeled-but-missing,
unsure subfolder, same filename in main and unsure, reappearing clips, missing recording
folder, no writes to `labels.json`, and missing review folder.

## Follow-ups
- Known minor behavior: Refresh rebuilds the list and selects the first row; clearing a label
  on a moment whose clip is deleted leaves it listed until the next Refresh.
