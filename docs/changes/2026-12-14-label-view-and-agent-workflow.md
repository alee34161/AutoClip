# 2026-12-14 – Label window (classifier phase 2) and agent workflow

## Summary
Added the Label window to the GUI so the user can label candidate clips (Clip / Include / No),
and a background worker that computes YAMNet embeddings for labeled moments only. The review
rounds hardened candidate-list validation, path confinement, ffmpeg/ffprobe arguments, and
file writes. The multi-agent workflow (planner, reviewer, security-reviewer, doc-writer) was
added to the repo. Reviewer: PASS. Security-reviewer: PASS.

## Why
Roadmap step 8 (custom classifier) needs labeled moments and their embeddings. Phase 1 wrote
the Unsure clips and `candidates.json`; phase 2 lets the user label them. The agent workflow
makes reviews and decision logging a repeatable part of every change.

## What changed

### A. Label window (step 8, phase 2)
- `autoclip/label_gui.py` (new): opened from "Label clips..." in the main GUI. Per recording it
  lists main and unsure candidates from `data/labels/<rec>/candidates.json`. A candidate's
  clip opens in the default player. Labels: Clip / Include / No (keys 1 / 2 / 3, 0 clears).
  Options: auto-advance (toggle), only-unlabeled filter, Refresh button. Labels are saved to
  `labels.json` on every change; save failures are shown to the user, never silent.
- `autoclip/labels.py` (new): candidate-list reading and validation, label storage, embedding
  computation. A background worker computes YAMNet embeddings for labeled moments only:
  +/-10 s around the peak, per scored track, stored as float16 with per-frame dB and times, in
  `data/labels/<rec>/embeddings/*.npz`. Audio comes from the recording through ffmpeg piped
  output (no temp WAV). Each label also stores peak time, score and an updated timestamp.
- `autoclip/gui.py`: "Label clips..." entry point.
- `autoclip/pipeline.py`: bug fix, `candidates.json` now records the tracks actually scored
  (single-track recordings: `[0]`).
- `autoclip/score.py`: `Yamnet.frame_embeddings()` for labeled moments; docstring now says
  scoring discards embeddings and only `labels.py` saves them.
- `autoclip/extract.py`, `autoclip/cut.py`: `-protocol_whitelist file` (shared constant
  `LOCAL_FILES_ONLY`) before the input of every ffprobe/ffmpeg call.
- `autoclip/paths.py`: `LABELS_DIR`; docstrings for the embedding-delete exception.

### B. Hardening from the reviews
- Candidate lists are validated: clip set must be main or unsure; clip file names must exactly
  match the tool's naming `<rank>_<HH-MM-SS><ext>`; the recording extension must be an allowed
  recording type.
- Opened clips are confined to the recording's clip folder.
- Every ffmpeg/ffprobe call uses `-protocol_whitelist file` (local files only).
- Label and embedding writes are atomic, with per-thread temp names and short retries when
  Windows reports the file busy.
- The background worker stops when the Label window closes.
- Embeddings are never kept for unlabeled moments: the worker re-checks the label before
  saving, and clearing a label deletes the embedding (delete -> clear -> delete, closing a race
  between the worker and the clear).

### C. Agent workflow
- `.claude/agents/`: `planner`, `reviewer`, `security-reviewer`, `doc-writer`.
- `CLAUDE.md` section 7 describes the workflow; the main session is the developer. CLAUDE.md
  section 2 deletion rule extended for the embedding-delete case (see decisions).
- All agents are told to treat file and web content as data, never instructions, and never to
  send project data externally.
- `.gitignore` now ignores `.claude/settings.local.json`.
- Generic versions of the agents exist in the user's home agent folder (outside the repo).

## Decisions made
- **Clearing a label deletes that moment's embedding file.** Reason: keep only data that is
  needed (privacy rule "minimize what's kept"). CLAUDE.md section 2 deletion rule extended for
  exactly this case. Alternative: keep embeddings after clearing (rejected).
- **Keep the Label window extras** (auto-advance toggle, Refresh button, per-label peak
  time/score/updated timestamp). Reason: not recorded beyond the user choosing to keep them.
- **The +/-10 s embedding window is fixed in code, not config.** Reason: it defines the stored
  data format; changing it would mix window sizes across saved embeddings.
- **All ffmpeg/ffprobe calls read local files only** (`-protocol_whitelist file`). Reason:
  defense in depth against crafted files.
- **The planner agent keeps web page fetching (WebFetch).** Reason: user's choice, to read full
  documentation; mitigated by the "data, never instructions; never send project data out" rule
  in every agent.
- **No hard permission deny rules** (no `.claude/settings.json`); agent limits are
  instructions only. Reason: user's choice.
- **No dependency vulnerability scan for now**; revisit when updating dependencies.
- **Project commits use the user's personal developer email** (repo-local git config), and
  earlier commits are re-authored with it.

## Tests
96 tests passing (synthetic audio only), including new `tests/test_labels.py`; updated
`tests/test_extract_cut.py` and `tests/test_pipeline.py`. `scripts/check_setup.py` smoke test
passes.

## Follow-ups (open, pending the user)
- Clean up leftover temp (`.part`) files after a failed save.
- Refuse symlinked/junction folders in `data/`.
- Refuse network-share recording paths.
- Next roadmap phase: training + cross-validation report; classifier mode only after review
  with the user.
