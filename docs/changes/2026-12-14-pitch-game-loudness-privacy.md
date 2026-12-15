# 2026-12-14 – Relative pitch, game loudness, saved-data v2, privacy reframe

## Summary
Labeled moments now also save relative pitch per scored track and the full-mix loudness, in a
new saved-data format (version 2). Older saved files are recomputed automatically when their
recording is opened in the Label window. Eight more YAMNet classes are logged at weight 0 for
analysis. CLAUDE.md section 1 was reframed around "nothing leaves this PC". Reviewer: PASS.
Security reviewer: PASS.

## Why
Inputs for the phase 3 classifier (training + cross-validation) need to be saved while the user
labels, because the saved data cannot be recreated later if a recording is moved or deleted.
Pitch and game loudness were the extra inputs the user chose to collect now, before more
labeling. The privacy rule was reworded because the user's concern is data leaving the PC,
not internal non-semantic analysis.

## What changed
- `autoclip/pitch.py` (new): pure-numpy YIN pitch estimator (`yin_f0`, 10 ms hop, 40 ms window,
  75-600 Hz, threshold 0.15, frames under about -60 dBFS unvoiced) and `frame_summary`, which
  reduces it per YAMNet frame to `pitch` (semitones relative to the track's own median in the
  window, never absolute), `pitch_range` (p90 - p10) and `voiced` (fraction voiced). No new
  dependency. Settings are constants in code.
- `autoclip/labels.py`: `EMB_VERSION = 2`. `embed_moment` takes a `mix_track` argument and saves
  `version`, per scored track `pitch_<a>`, `pitch_range_<a>`, `voiced_<a>`, plus `db_mix` and
  `mix_track` (the full-mix track is skipped if it is -1, a scored track, or absent from the
  file). New `embedding_version` and `has_current_embedding`; `needs_embedding` and
  `pending_embeddings` treat missing, unreadable or older-format files as pending, so they are
  recomputed and replaced.
- `autoclip/config.py`, `config.toml`: new `[tracks] mix_track = 0` (full-mix audio stream;
  -1 = off; validated as an integer >= -1). Never used to trigger clips. Eight classes added to
  `class_weights` at 0.0: Speech, Conversation, Whoop, Gasp, Snicker, Groan, Bellow, Hubbub/
  speech noise/speech babble. Weight 0 means no effect on scoring.
- `autoclip/label_gui.py`, `autoclip/gui.py`: `LabelWindow` takes `mix_track`; status and
  queueing use `has_current_embedding`.
- `CLAUDE.md` section 1 (privacy) reframed, `.claude/agents/*.md` and `README.md` updated to
  match (see decisions below).
- Tests: new `tests/test_pitch.py` (synthetic signals); `tests/test_labels.py` (v2 contents,
  outdated and corrupt files pending recompute, mix track skip cases);
  `tests/test_paths_config.py` (`mix_track` validation).

## Decisions made
- **Privacy rule reframed.** The line is "nothing leaves this PC", not "nothing is analyzed".
  Allowed internally: non-semantic analysis (sound classes, loudness, relative pitch, mic-vs-
  Discord track timing, the project's own trained models). Transcription and identifying
  individual friends' voices are not part of the tool; they could only ever be separately
  approved, fully offline features, with friends told first. Claude (an online service) never
  reads recordings, audio, embeddings, transcripts or voice data; it may read scores,
  candidates, labels and metadata. `data/`, the review folder and recordings must stay out of
  cloud-synced or backed-up folders. Reports are aggregate-only. Reason: the user's concern is
  leaks outside the PC.
- **Phase 3 classifier inputs.** Accepted: track-level "your mic vs Discord track" timing (never
  per friend); features from saved data (back-and-forth between tracks, loudness shape,
  before/during/after the peak); relative pitch; game loudness only as a fixed tiny
  tie-breaker, not learned. Rejected for now: session-rarity features, OBS chapter markers.
  Judge the inputs after about 3 labeled sessions (about 30 Clip/Include, about 30 No).
- **Built now, before more labeling:** relative pitch, full-mix loudness per labeled moment,
  saved-data format v2, 8 extra classes logged at weight 0. Reason: collect inputs while the
  user labels so they do not have to relabel.
- **Pitch is pure numpy with settings fixed in code.** Reason: no new dependency; the settings
  define the stored format, so changing them requires bumping `EMB_VERSION`.
- **Automatic recompute of older saved files** when a recording is opened; the user approved
  replacing files in `data/labels/<recording>/embeddings/`. Alternative of leaving v1 files
  without pitch/mix loudness was not chosen.
- **Agent models.** Small-change reviews run the reviewer on Sonnet; large changes and
  re-reviews use the main model. Doc writer stays on Sonnet; planner and security reviewer stay
  on the main model.

## Tests
New and updated tests use synthetic audio only (tones, noise, silence). Reviewer and
security reviewer passed the change; 108 tests pass and `scripts/check_setup.py` passes.

## Follow-ups
- Phase 3: training and cross-validation report; judge the new inputs after about 3 labeled
  sessions. Give a weight-0 class a weight only if that report shows it helps.
- Recompute of older saved files only works while the original recording still exists.
- Still open from earlier: clean up `.part` files after a failed save, refuse symlinked
  folders in `data/`, refuse network-share recording paths.
