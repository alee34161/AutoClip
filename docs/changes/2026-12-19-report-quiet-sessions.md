# 2026-12-19 - Training report improvements, quiet-session inputs, silent-friends note (REQ-11 to REQ-13)

## Summary
Clip and Include now count equally in training (`clip_weight = 1.0`, commit 20108ad). The
training report gained uncertainty and review-budget sections, the classifier gained level inputs
(feature set v2) so quiet sessions can be judged, and the run summary notes recordings whose
friends track is silent. All of it is report-only or note-only: no change to which clips are cut.
Reviewer: PASS. Security reviewer: PASS. Full suite: 239 passed.

## Why
- Clip vs Include differs by language context and humor, which non-semantic inputs cannot
  capture. Results did not decide it (yes>No 0.70 at both weights; average precision 0.76 vs 0.78,
  precision@N 0.63 vs 0.67, within noise for 7 recordings / 10 Clips).
- Today's gain over the rules is within noise except on Clips; the report needs to make the
  phase-4 go/no-go measurable.
- Relative loudness stretches normal talking in quiet recordings to "fully loud"; two short quiet
  recordings with a silent friends track gave 3 main clips, all labeled No.

## What changed
- `autoclip/classifier.py`, `scripts/train_classifier.py` (REQ-11): spread (min/median/max) and a
  bootstrap interval by recording (1000 resamples, fixed seed, fixed in code, with the number of
  test recordings); review-budget recall per hour of footage at each K in `review_per_hour`, rules
  vs classifier, on fully labeled recordings only ("needs fully labeled recordings" if none), with
  a bootstrap interval for classifier minus rules; main/Unsure breakdown; pooled yes>No and
  flagged moments per hour (classifier flags above probability 0.5, rules flag main clips;
  Clip/Include flagged per hour shown too). The report says the cross-recording classifier figure
  is a rough guide (different held-out model per recording).
- `autoclip/features.py` (REQ-12): `abs_peak_db`, `peak_vs_speech`, friends-track active share,
  from the same run's score file; digital silence (within 0.5 dB of the -100 dBFS floor) ignored;
  an all-silent track gives missing peak inputs and active share 0.
- `autoclip/pipeline.py`, `autoclip/cli.py` (REQ-13): `silent_friends_note`, shown in the run
  summary via `RecordingResult.note`.
- `autoclip/config.py`, `config.toml`: `[classifier] clip_weight = 1.0` (config.py fallback
  fixed too), `[classifier] review_per_hour = [5, 10, 20]`, `[tracks] silent_track_active_share
  = 0.01`.
- Tests: `tests/test_classifier.py`, `tests/test_paths_config.py`, new
  `tests/test_run_summary_note.py` (synthetic arrays/audio only).
- Docs: `docs/requirements.md` (REQ-11 to REQ-13 DONE), `docs/decisions.md`,
  `docs/technical-notes.md`, `docs/ARCHITECTURE.md`.

## Decisions made
See `docs/decisions.md`, "Classifier planning (2026-12-19)". Main ones: clip_weight 1.0
(supersedes 2x); K = 5/10/20 reported, K = 10 for the phase-4 go/no-go; 1000 bootstrap resamples
fixed in code; silent track = active under 1% of the time, note only; the key lives under
`[tracks]`; top K per hour = round(K x hours), at least 1, at most all candidates; no rule changes
for quiet sessions until the report is seen.

## Tests
239 passed (full suite), synthetic data only.

## Follow-ups
- Label more, including 2 fully labeled shorter sessions; re-open recordings with missing saved
  data.
- Rerun the report and judge against the go/no-go bar; then decide on quiet-session rule changes
  (speech-level reference or absolute floor).
- Security reviewer suggested adding `*.npz` to `.gitignore`; pending the user's decision, not
  done.
- Feature set v2 broader inputs, language/humor, phase 4 leanings: later (see decisions).
