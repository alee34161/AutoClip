# auto-clipper

Local tool that scans game session recordings (OBS, or ShadowPlay) and cuts highlight clips
where the voice chat erupts (laughter, shouting, cheering). It runs **after** a session, on the
user's own PC, and it never runs during gameplay.

Pipeline: `extract` (ffmpeg → 16 kHz mono WAV per audio track) → `score` (YAMNet + loudness
→ per-frame CSV) → `detect` (thresholds, smoothing, merge, padding) → `cut` (ffmpeg clips) → `cli`
(command line) / `gui` (tkinter window, launched by `AutoClip.bat`).

### User workflow (the target behavior)

1. User runs the CLI on **one recording or a folder of recordings** (folder = the video files
   directly inside it, not subfolders).
2. The tool writes **all plausible candidate clips** into the **review folder** set in
   `config.toml` (`review_dir`), overridable per run with `--out <dir>`.
   Each recording gets its own subfolder named after the recording's file name (without extension).
   Inside it, an `unsure/` subfolder holds weaker candidates (top `unsure_percentile` moments
   not in the main results) for the user to label for the step-8 classifier.
3. Clips are named **rank + timestamp**: `03_00-41-12.mp4` = 3rd-highest score, peak moment at
   00:41:12 in the recording. Rank is zero-padded so files sort correctly.
4. The user reviews, renames, edits, and **moves clips themselves** in Explorer. The tool has no
   sort/move/review command and never touches clips after writing them.
5. The original recording is **never modified or deleted** by the tool, before or after review.

---

## 1. Privacy rules (non-negotiable)

Recordings contain the voices of friends who are not using this tool. Treat all audio,
video, and anything derived from them as private data.

**The line is "nothing leaves this PC", not "nothing is analyzed".** The tool's own offline
processing and the user's own trained models may analyze recordings as the user approves.
What must never happen is data reaching anything outside this PC, and Claude (an online
service) counts as outside.

- **Everything stays local.** No uploads, cloud APIs, telemetry, analytics, crash reporters,
  or "share" features. Do not add any network call. The only network access allowed is the
  one-time YAMNet download into `models/tfhub/` (see §3). Keep `data/`, the review folder and
  the recordings out of cloud-synced or cloud-backed-up folders (OneDrive, Google Drive,
  Dropbox, backup to cloud/network). Sharing a clip is the user's own choice.
- **Allowed internally (non-semantic):** sound classes, loudness, pitch relative to a track's
  own level, timing between tracks ("the user's mic track vs the Discord track", from OBS
  track routing), and models the user trains on their own labels.
- **Transcription / speech recognition and identifying individual friends' voices:** not part
  of the tool now. They may only ever be added as fully offline features, each planned and
  approved by the user separately; their output stays in `data/` and Claude never reads it.
- Before any transcription or voice-identification feature is ever used, update the README
  note and tell friends first.
- Training/classifier reports show aggregate numbers only, never per-frame stored data.
- **Never commit private data.** `data/`, `models/`, and all media (`*.mp4 *.mkv *.wav *.m4a
  *.flac`) are gitignored. Score CSVs, plots, labeled examples, and saved embeddings are
  derived from friends' voices: they also stay in `data/` and are never committed.
- **Minimize what's kept.** Intermediate WAVs in `data/work/` are deleted after scoring
  unless `--keep-work` is passed. Keep only scores/timestamps needed for detection and tuning.
- **Claude (the coding assistant) must not open, play, print, decode, or paste the contents
  of real recordings, WAVs, clips, embedding files, or any transcript / voice-identity data**
  into the conversation, and must not run anything that prints them. Claude may read derived
  numbers and metadata: score CSVs, `candidates.json`, `labels.json`, ffprobe metadata, file
  sizes, and error messages. If debugging truly needs audio inspection, ask the user to do it
  themselves (e.g. in Audacity) and report back.
- Logs contain timestamps, scores, and file paths only, never audio samples or embeddings.
- Tests use **synthetic audio only** (generated tones/noise/silence), never real recordings.
- User-facing note (README): tell friends that voice chat is being auto-clipped before sharing clips.

## 2. Safety rules

- **Source recordings are read-only.** Never modify, move, rename, or delete files in the
  user's recordings folder (OBS / ShadowPlay output). The tool only *reads* them.
- **Write only to two places:** the project's `data/` directory (temp files and scores in
  `data/work/`; candidate lists, labels and labeled-moment embeddings in `data/labels/`; GUI
  state) and the review folder (`review_dir` from config, or `--out`), where only new
  per-recording subfolders (with their `unsure/` subfolder) and clip files are created.
  Resolve paths and refuse to write anywhere else.
- **Deletion is limited** to temp files this tool created in `data/work/`, plus one case the user
  approved: when the user clears a label in the Label window, that moment's embedding file in
  `data/labels/<recording>/embeddings/` is deleted. The tool never deletes,
  moves, or renames anything in the review folder or the user's sorted clip folders. Never call
  `rm -rf`-style deletes on user-supplied paths. Never use `shutil.rmtree` outside `data/work/`.
- **No overwriting.** If a recording's review subfolder already exists and contains files, stop
  for that recording and print a message (and continue with the rest of the batch). Do not add
  merge/overwrite behavior without asking the user first.
- **Batch runs:** one failing recording must not stop the batch or leave partial temp files;
  report a per-recording summary at the end (clips written / skipped / errors).
- **Subprocesses:** call ffmpeg/ffprobe with `subprocess.run([...], check=True)` and an
  argument list. Never `shell=True`, never build commands by string concatenation.
  Pass `-nostdin` and `-n` (no overwrite) to ffmpeg unless overwrite is explicitly requested.
- **Disk space:** before extracting or cutting, check free space with `shutil.disk_usage` and
  stop with a clear message if it's too low. Session recordings can be tens of GB.
- **Dependencies:** install only from official PyPI into the project `.venv`. Do not add a new
  dependency without asking first; pin versions in `requirements.txt` once they work.
- **Models:** load YAMNet only from the official TF Hub handle
  `https://tfhub.dev/google/yamnet/1` (or a local copy of it). Never load model files from
  mirrors or third-party sources. Never use `pickle` to load anything not produced by this
  project; prefer `.npz`/`.csv`/`.json` for saved data.
- Commands that delete files, install packages, or touch anything outside the repo require the
  user's confirmation first.

## 3. Environment

- Windows 11 (native, not WSL), NVIDIA GPU, PowerShell. Python 3.12 (fall back to 3.11 if TensorFlow has no wheel).
  Virtual env at `.venv` (`.\.venv\Scripts\Activate.ps1`).
- TensorFlow on native Windows is CPU-only above 2.10: that's expected and fine (offline batch job).
- ffmpeg/ffprobe installed via `winget install Gyan.FFmpeg`, found on PATH.
- Set `TFHUB_CACHE_DIR` to `<repo>/models/tfhub` **before** importing `tensorflow_hub`.
  After the first download the tool must work fully offline. Verify by running with the
  network disconnected.
- `scripts/check_setup.py` is the smoke test; it must keep passing.

## 4. Repo layout

```
auto-clipper/
├─ CLAUDE.md
├─ README.md
├─ .gitignore            # .venv/ models/ data/ and media extensions
├─ requirements.txt
├─ config.toml           # thresholds, padding, class weights (read with tomllib)
├─ models/tfhub/         # YAMNet cache (gitignored)
├─ data/                 # gitignored
│  ├─ work/              # temp WAVs, score CSVs, plots
│  ├─ labels/            # (step 8) per recording: candidates.json, labels, embeddings
│  ├─ classifier/        # (step 8) training reports (aggregate numbers only)
│  └─ clips/             # output clips
├─ AutoClip.bat          # double-click launcher for the GUI (.venv pythonw)
├─ .claude/agents/       # planner, reviewer, security-reviewer, doc-writer (§7)
├─ docs/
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
   ├─ pipeline.py        # per-recording probe → extract → score → detect → cut
   ├─ cli.py
   ├─ gui.py
   ├─ labels.py          # step 8: candidate lists, labels, labeled-moment embeddings
   ├─ pitch.py           # step 8: relative pitch (YIN, numpy) for labeled moments
   ├─ features.py        # step 8: classifier inputs per labeled moment (pure functions)
   ├─ classifier.py      # step 8: dataset, logistic regression, per-recording tests, report
   └─ label_gui.py       # step 8: Label window
```

## 5. Facts to rely on (and to re-verify, not assume)

- **YAMNet input:** 1-D float32 waveform, mono, 16 kHz, values in [-1.0, 1.0].
  Let ffmpeg do the resampling/downmix (`-ac 1 -ar 16000`), then normalize.
- **YAMNet output:** `scores, embeddings, spectrogram = model(waveform)`. Scores are
  `(N, 521)`, embeddings are `(N, 1024)`. One frame per 0.96 s window, 50% overlap (≈0.48 s hop).
  Derive frame timestamps from the actual N versus the audio length, and don't hardcode the hop blindly.
- **Class names** come from the model's own `class_map_path()` CSV (`display_name` column).
  Look up indices by name; never hardcode indices.
- Reaction classes (starting point): Laughter, Belly laugh, Giggle, Chuckle/chortle, Shout,
  Yell, Screaming, Cheering. Game-noise classes to subtract if needed: Explosion,
  Gunshot/gunfire, Music. Final weights live in `config.toml`.
- **Recording tracks:** the user records with **OBS** (NVIDIA App/ShadowPlay recorded a
  silent mic track with the user's headset). OBS layout, confirmed by ear: audio stream 0 =
  full mix (game + Discord + mic), 1 = Discord only, 2 = mic only. Only voice tracks are
  scored (`score_tracks`, max over tracks); the full mix is not, so game noise doesn't
  trigger clips. Clips still keep every track. Single-track recordings are scored alone.
  **Never assume the order** for a new recorder/layout: check via `ffprobe`
  (`scripts/probe_tracks.py`) and the user's ears.
- **Cutting:** fast stream copy only (`ffmpeg -ss <start> -to <end> -i in.mp4 -map 0 -c copy`)
  so all audio tracks are kept. It snaps to keyframes, so the start may shift slightly; that's
  accepted. The user trims clips by hand. Do not add re-encoding unless asked.
- Clip window = peak moment minus `pre_seconds` to peak plus `post_seconds`, clamped to the
  recording's length. Peaks chained closer than `merge_gap_seconds` become one clip spanning
  first peak − pre to last peak + post; overlapping windows are merged. A span longer than
  `max_clip_seconds` is split at its strongest peaks into non-overlapping pre/post clips.
- Long recordings: process audio in chunks (e.g. a few minutes with overlap) so memory stays bounded.

## 6. How to work in this repo

- Follow the roadmap one step at a time; don't jump ahead or build later steps early.
  1. setup + smoke test → 2. test recording (OBS) / ffprobe track check → 3. extract →
  4. score → 5. calibration (plots, hand-check top moments) → 6. detect + cut → 7. cli →
  8. custom classifier on YAMNet embeddings (in progress, phases: Unsure clips + candidate
  list ✓ → GUI Label view + embeddings → training + cross-validation report → classifier
  mode, switched on only after reviewing results with the user)
- **Verify, don't assume.** Before claiming something works, check it against the actual
  library source/docs or run it. State uncertainty plainly. If an API detail is unverified, say so.
- **Minimal diffs.** For small changes, describe the line(s) and make a targeted edit;
  don't rewrite whole files.
- **No speculative or diagnostic code changes without asking.** Propose the change and why,
  then wait for a go-ahead.
- Code style: Python 3.11+, type hints, `pathlib.Path`, `logging` (not prints) in library code,
  small pure functions in `detect.py` so they're easy to unit-test. No global state.
- Config values go in `config.toml`, not in code. Required keys (values are set with the user
  during calibration, not invented):
  - `review_dir`: default output folder (CLI `--out` overrides)
  - `pre_seconds`, `post_seconds`: context before/after the peak (CLI overrides allowed)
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
  - `class_weights`: per-YAMNet-class weights (positive = reaction, negative = game noise)
- Every config value must be documented with a comment in `config.toml` explaining what
  raising/lowering it does, so the user can tune without reading code.
- Every new module gets a pytest test using synthetic signals (e.g. a loud burst inside
  silence should produce one detected segment at the right time).
- CLI shape: `python -m autoclip <file-or-folder> [--out DIR] [--sensitivity X]
  [--pre S] [--post S] [--dry-run] [--keep-work]`. `--dry-run` prints planned clips
  (rank, timestamp, score, window) without writing anything.

## 7. Agent workflow

**The main session is the developer.** It talks with the user, writes all code, tests and
config (minimal diffs, nothing beyond the request or approved plan, synthetic tests, never
commits without the user's OK), and hands work to four subagents in `.claude/agents/`, which
the user authorizes it to use as described here. Subagents can't start other subagents or ask
the user questions, so the main session relays every `NEEDS CLARIFICATION` / open question to
the user and never answers design questions itself.

| Who | Role | Edits files? |
|---|---|---|
| main session | developer: writes all code/tests/config; talks with the user | yes |
| `planner` | plans large changes with the user (optional, when the user wants a plan) | no |
| `reviewer` | checks scope, CLAUDE.md rules, recorded decisions, correctness, tests | no |
| `security-reviewer` | code, privacy, git, docs, dependencies, agent/settings safety | no |
| `doc-writer` | change summaries in `docs/changes/`, decision log `docs/decisions.md` | docs only |

**Small change** (a few lines, no new behavior, config key, file, dependency or data handling,
and not touching privacy/safety-sensitive code): main session writes it → `reviewer`.
Small-change reviews run the `reviewer` on `sonnet` (passed per call); large-change reviews
and re-reviews of fixes use its default (the main model).

**Large change** (anything else, including any change to path handling, subprocesses,
deletion, network, stored data, git/agent settings, dependencies): optional `planner` (with
the user) → user approves the plan → main session writes it → `reviewer` +
`security-reviewer` → main session fixes findings → re-review until both pass → `doc-writer`.

- **Constant agents:** within a conversation, each role is ONE agent instance. Start it the
  first time it's needed, then resume that same instance (SendMessage) for every later review,
  re-review or task, instead of starting a new one. Instances don't survive into a new
  conversation; each conversation starts its own set once.
- The main session states whether it classifies a change as small or large, and why.
- Findings the main session disagrees with, and any reviewer/security disagreement, go to the
  user.
- Agents never commit or push. The main session commits only after the reviews pass and the
  user says so.
- Decisions the user makes are recorded by the `doc-writer` in `docs/decisions.md`; the
  reviewers check changes against that log.
