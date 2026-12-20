# Technical notes

Moved out of CLAUDE.md so they don't load into every session and every subagent.
CLAUDE.md tells agents to read the matching section before changing the related code.
Re-verify these facts against the code and library docs; don't assume them.

## Repo layout

```
auto-clipper/
├─ CLAUDE.md
├─ README.md
├─ .gitignore            # .venv/ models/ data/ and media extensions
├─ requirements.txt      # every package hash-locked: pip install --require-hashes -r
├─ config.toml           # thresholds, padding, class weights (read with tomllib)
├─ config.local.toml     # optional, gitignored: per-PC overrides (e.g. review_dir)
├─ WORKFLOW.md           # multi-agent workflow and rule set (for reviewers)
├─ models/tfhub/         # YAMNet cache (gitignored)
├─ models/yamnet-manifest.json # SHA-256 of the cache, written after first download
├─ data/                 # gitignored
│  ├─ work/              # temp WAVs, score CSVs, plots
│  ├─ labels/            # (step 8) per recording: candidates.json, labels, embeddings
│  ├─ classifier/        # (step 8) training reports (aggregate numbers only)
│  └─ clips/             # output clips
├─ AutoClip.bat          # double-click launcher for the GUI (.venv pythonw)
├─ .claude/agents/       # see CLAUDE.md §5
├─ .claude/settings.json # deny rules only (no allow rules, no hooks)
├─ .github/CODEOWNERS    # every path owned by the repo owner
├─ docs/
│  ├─ requirements.md    # target behavior as REQ-n IDs
│  ├─ technical-notes.md # this file
│  ├─ ARCHITECTURE.md    # how it works (doc-writer)
│  ├─ decisions.md       # design decisions made with the user, and why
│  └─ changes/           # one summary per large change
├─ scripts/
│  ├─ check_setup.py     # smoke test
│  ├─ train_classifier.py # step 8 phase 3: train + report (aggregate numbers only)
│  ├─ probe_tracks.py    # list a recording's audio streams (metadata only)
│  └─ calibrate.py       # score + plot + top moments for tuning
├─ tests/                # pytest, synthetic audio only
└─ autoclip/
   ├─ __init__.py
   ├─ config.py          # load/validate config.toml
   ├─ paths.py           # write/delete path safety, disk-space checks
   ├─ extract.py
   ├─ score.py
   ├─ detect.py
   ├─ cut.py
   ├─ recut.py           # Label window re-cut of Clip labels (REQ-10)
   ├─ pipeline.py        # per-recording probe → extract → score → detect → cut
   ├─ cli.py
   ├─ gui.py
   ├─ labels.py          # step 8: candidate lists (non-finite times/scores refused), labels, labeled-moment embeddings
   ├─ pitch.py           # step 8: relative pitch (YIN, numpy) for labeled moments
   ├─ features.py        # step 8: classifier inputs per labeled moment (pure functions)
   ├─ classifier.py      # step 8: dataset, logistic regression, per-recording tests, report
   └─ label_gui.py       # step 8: Label window
```

## YAMNet

- **Input:** 1-D float32 waveform, mono, 16 kHz, values in [-1.0, 1.0].
  Let ffmpeg do the resampling/downmix (`-ac 1 -ar 16000`), then normalize.
- **Output:** `scores, embeddings, spectrogram = model(waveform)`. Scores are
  `(N, 521)`, embeddings are `(N, 1024)`. One frame per 0.96 s window, 50% overlap (≈0.48 s hop).
  Derive frame timestamps from the actual N versus the audio length, and don't hardcode the hop blindly.
- **Class names** come from the model's own `class_map_path()` CSV (`display_name` column).
  Look up indices by name; never hardcode indices.
- Reaction classes (starting point): Laughter, Belly laugh, Giggle, Chuckle/chortle, Shout,
  Yell, Screaming, Cheering. Game-noise classes to subtract if needed: Explosion,
  Gunshot/gunfire, Music. Final weights live in `config.toml`.

## Recording tracks

The user records with **OBS** (NVIDIA App/ShadowPlay recorded a silent mic track with the
user's headset). OBS layout, confirmed by ear: audio stream 0 = full mix (game + Discord +
mic), 1 = Discord only, 2 = mic only. Only voice tracks are scored (`score_tracks`, max over
tracks); the full mix is not, so game noise doesn't trigger clips. Clips still keep every
track. Single-track recordings are scored alone.
**Never assume the order** for a new recorder/layout: check via `ffprobe`
(`scripts/probe_tracks.py`) and the user's ears.

## Path and input checks (REQ-14 to REQ-20)

- Local = relative or drive-letter paths (`X:\`, `\\?\X:\`, `\\.\X:\`); any other path
  starting with a slash or backslash (UNC, volume GUID, device, `\??\`, root-relative) is
  refused (`paths.is_network_path`, string check only; `require_local` also checks the resolved
  path). Applies to recordings, candidate-list entries and the review folder.
- Recording names (stems) that are `.`/`..`, end in a space or dot, or are Windows device names
  are skipped (`pipeline.bad_stem_reason`).
- Every ffmpeg/ffprobe call on a recording: `extract.RECORDING_INPUT` =
  `-protocol_whitelist file -format_whitelist mov,mp4,m4a,3gp,3g2,mj2,matroska,webm`, and the
  path comes from `extract.media_input()` (resolved, absolute, local).
- YAMNet: `models/yamnet-manifest.json` holds a SHA-256 per cached file. Verified on every load;
  a cache without it is refused (delete `models/tfhub/`, re-download). `TFHUB_DISABLE_CERT_VALIDATION`
  and `TFHUB_MODEL_LOAD_FORMAT` are removed from the environment first.
- Startup cloud-sync warning (`cli.cloud_warnings`): OneDrive (`OneDrive`, `OneDriveConsumer`,
  `OneDriveCommercial`), Google Drive, Dropbox.
- Install: `pip install --require-hashes -r requirements.txt`; the file never has
  `--index-url`, `--extra-index-url`, `--find-links`, VCS or URL entries.

## Cutting and clip windows

- Fast stream copy only (`ffmpeg -ss <start> -to <end> -i in.mp4 -map 0 -c copy`) so all
  audio tracks are kept. It snaps to keyframes, so the start may shift slightly; that's
  accepted. The user trims clips by hand. Do not add re-encoding unless asked.
- Clip window = peak moment minus `pre_seconds` to peak plus `post_seconds`, clamped to the
  recording's length. Peaks chained closer than `merge_gap_seconds` become one clip spanning
  first peak − pre to last peak + post; overlapping windows are merged. A span longer than
  `max_clip_seconds` is split at its strongest peaks into non-overlapping pre/post clips.
- Re-cut (Label window, REQ-10): same stream copy, but window = peak - `recut_pre_seconds` to
  peak + `recut_post_seconds` from `candidates.json`, clamped to the recording; only Clip
  labels, written flat to `<review folder>/<recording>/recut/` (never overwrites; existing
  names are skipped). Each clip is written to `<stem>.<pid>.<token>.part<ext>` (random 8-hex
  token) and renamed when done; on failure only that temp file is deleted. One re-cut at a
  time (lock owned by the main window). Durations must be finite and >= 0.
- Long recordings: process audio in chunks (e.g. a few minutes with overlap) so memory stays bounded.

## config.toml keys

Required keys (values are set with the user during calibration, not invented):
- `review_dir`: default output folder (CLI `--out` overrides). Must be an absolute local path
  outside the repo folder (REQ-14). The tracked `config.toml` has an empty placeholder; set the
  real value in `config.local.toml`
- `config.local.toml` (optional, gitignored, next to `config.toml`): any key from `config.toml`
  can be overridden there, tables (`[tracks]`, `[classifier]`, ...) key by key. A key that is
  not in `config.toml`, or a value where `config.toml` has a table, is refused (REQ-17)
- `pre_seconds`, `post_seconds`: context before/after the peak (CLI overrides allowed)
- `recut_pre_seconds`, `recut_post_seconds`: defaults (20 / 10) pre-filled in the Label
  window's "Re-cut Clip labels" dialog; editable there each time
- `sensitivity`: one user-facing knob; higher = more candidate clips. The default leans
  permissive ("everything plausible"); internally it scales the detection threshold
- `merge_gap_seconds`: peaks closer than this become one clip
- `max_clip_seconds`: longer spans are split at their strongest peaks (0 = no cap)
- `unsure_percentile`: moments above this percentile of the recording's scores that aren't
  main clips go to `unsure/` for labeling (100 = off)
- `score_tracks`: audio stream indices to score (voice-only tracks), confirmed via ffprobe
  and by ear; required for recordings with 2+ audio streams
- `mix_track`: the full-mix stream; never scored, only its loudness is saved per labeled
  moment for the classifier's game-loudness tie-breaker (-1 = none)
- `mic_track`: which scored track is the user's mic (classifier timing inputs; -1 = unknown)
- `[classifier]` `clip_weight`, `l2_strength`, `pca_components`: training settings, fixed
  before looking at results
- `[tracks]` `silent_track_active_share` (default 0.01): a recording whose friends track is
  active (above digital silence) less than this share of the time gets a note in the run
  summary only; clips are unchanged (REQ-13)
- `[classifier]` `review_per_hour` (default `[5, 10, 20]`): review budgets K (candidates per
  hour of footage) shown in the training report's review-budget recall; the phase-4 go/no-go
  uses K = 10 (REQ-11)
- Classifier feature set v2 adds level inputs per track: absolute peak dBFS, peak vs the
  recording's typical speech level, and the friends track's active share (REQ-12;
  report-only, from the same run's scores)
- `class_weights`: per-YAMNet-class weights (positive = reaction, negative = game noise)
