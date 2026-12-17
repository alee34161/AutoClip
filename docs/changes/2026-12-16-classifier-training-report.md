# 2026-12-16 – Classifier training and report (roadmap step 8, phase 3)

## Summary
Added a script that builds training examples from the labeled moments, trains a logistic
regression, tests it one recording at a time against the hand-set rule score, and prints an
aggregate-only report. It produces a report only: no model is saved and clip selection is
unchanged. Results are provisional. Reviewer: PASS. Security reviewer: PASS. 122 tests pass.

## Why
Phase 3 of the classifier plan (training + cross-validation report) must exist before the user
decides whether to switch classifier mode on in phase 4. The labels so far are few and mostly
from one session, so the report is marked provisional.

## What changed
- `autoclip/features.py` (new, pure numpy, no I/O): inputs per labeled moment from its saved
  +-10 s data, split into before (-10 to -2 s), peak (+-2 s), after (2 to 10 s). Pooled YAMNet
  embeddings per segment; loudness shape (jump, peak vs window, share still active after,
  bursts); relative pitch features; track-level timing between the mic track and the other
  scored track (friends before/after, overlap, switches, mic active at peak); highest YAMNet
  class probability within +-2 s of the peak. All loudness and pitch inputs are relative within
  the window.
- `autoclip/classifier.py` (new): `load_dataset` (skips and counts moments with missing, old-
  format, mismatching or incomplete saved data; recordings are indexed, never named), L2
  logistic regression via Newton's method (swappable fit/decision interface), per-fold
  standardization and PCA fitted on training recordings only, leave-one-recording-out
  cross-validation, hand-set rule baseline on the same moments, per-input pairwise rates, and
  `build_report`. Class scores are read from the score file of the same run (accepted only if
  written within 900 s before the candidate list); otherwise class inputs are left empty.
- `scripts/train_classifier.py` (new): loads config, builds the report, prints it and saves a
  copy to `data/classifier/report-<date-time>.txt` (path confined to that folder).
- `config.toml` / `autoclip/config.py`: `[tracks] mic_track = 2` (which scored track is the
  user's mic; -1 = unknown, timing inputs left out; must be one of `score_tracks`); new
  `[classifier]` table with `clip_weight = 2.0`, `l2_strength = 1.0`, `pca_components = 12`
  (validated > 0 / >= 1). The old `mic_track` rejection in config was narrowed to
  `system_track` only, since `mic_track` now has a new meaning.
- `tests/test_classifier.py` (new), `tests/conftest.py`, `tests/test_paths_config.py`: synthetic
  data tests and config validation.
- `CLAUDE.md` and `README.md` updated (repo layout, `mic_track`, small-change reviewer model,
  classifier script note).

## Decisions made
- **Build training now; results marked provisional; keep labeling.** Reason: 72 of 96 labels
  come from one session. Especially label Unsure clips in other sessions.
- **Weights:** Clip counts 2x Include; positives and No carry equal total weight. Reason: not
  recorded beyond the user's choice.
- **Headline metric:** within-recording pairwise rate (how often a Clip/Include moment ranks
  above a No moment of the same recording), also reported for Clip only; average precision and
  precision@N shown as well. Reason: scores are only compared inside one recording.
- **YAMNet class scores come from the same run's score file** (not stored per moment). Saving
  them per moment is left for saved-data format v3 later.
- **Embeddings compressed to 12 numbers** with PCA, fitted per training fold. Reason: few
  labels.
- **Script and report only** (`data/classifier/`); no model is saved until phase 4.
- **Settings fixed in advance** in config (`clip_weight`, `l2_strength`, `pca_components`,
  `mic_track`), so the report is not tuned to these few sessions.
- **Agents are constant per conversation:** one instance per role, resumed.

## Results (first provisional run, aggregate only)
- 96 examples from 4 recordings. Classifier 0.67 vs hand-set rules 0.65 (within-recording
  pairwise rate).
- Class scores carry most of the signal: 0.52 without them.
- Friends' reaction classes are the strongest single inputs.
- Pitch and timing do not help yet.

## Tests
122 tests pass (synthetic audio/data only).

## Follow-ups
- Keep labeling, especially Unsure clips in other sessions; rerun the report as labels grow.
- Saved-data format v3 to store class scores per moment.
- Phase 4 (classifier mode) only after the user reviews the results.
