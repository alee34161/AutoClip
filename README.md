# auto-clipper

Scans ShadowPlay session recordings **after** a session and cuts candidate highlight clips
where the voice chat erupts (laughter, shouting, cheering). Runs entirely on your PC.

This was created as a project to practice multi-agent development environments and safe
LLM usage regarding handling of sensitive data, addressing security layers, and planning
requirements/features. Claude Code was used exclusively for these purposes.

> **Tell your friends.** Recordings contain your friends' voices. Before you share any
> clip, let the people in it know that voice chat is being auto-clipped, and get their OK.
> The tool itself never uploads anything, never transcribes speech, and never identifies
> who is speaking: it only looks at sound types (laughter, shouting...), loudness, and voice
> pitch relative to each track's normal level.

## Setup (Windows 11, PowerShell)

```powershell
winget install Gyan.FFmpeg            # then restart the terminal / VS Code so PATH updates
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/check_setup.py         # smoke test; must end with "All checks passed."
```

The first `check_setup.py` run downloads YAMNet once from the official TF Hub handle into
`models/tfhub/`. After that the tool works fully offline. To confirm, disconnect from the
network and run `python scripts/check_setup.py` again.

## Recording with OBS (recommended)

Detection works best when your friends' voices (Discord) and your mic are on their own
tracks, without game sound mixed in. OBS Studio (28 or newer) can record that:

| Track | Contains | Purpose |
|---|---|---|
| 1 | Everything (game + Discord + mic) | Watching/editing (players use track 1 by default) |
| 2 | Discord only | Detection: friends' reactions |
| 3 | Your mic only | Detection: your reactions |

1. **Settings > Audio**: *Desktop Audio* = your headset (or Default); *Mic/Auxiliary Audio*
   = your microphone.
2. **Settings > Output**: *Output Mode* = **Advanced**. On the **Recording** tab: choose the
   *Recording Path*, *Recording Format* = **Matroska Video (.mkv)**, tick **Audio Track 1, 2
   and 3**, *Video Encoder* = an NVIDIA NVENC encoder.
3. With Discord running, add a source: **Sources > + > Application Audio Capture**, name it
   "Discord", and pick the Discord window (`[Discord.exe]`).
4. Add your game as usual (*Game Capture* or *Display Capture*).
5. **Edit > Advanced Audio Properties**, set the *Tracks* boxes:
   - Desktop Audio: **1** only
   - Mic/Aux: **1** and **3**
   - Discord: **2** only, and *Audio Monitoring* = **Monitor Off**

   (Desktop Audio already includes Discord, so Discord must not also go to track 1.)
6. **Settings > Hotkeys**: set *Start Recording* / *Stop Recording*.

Test it: start a recording, open Discord's *Voice & Video* settings, press **Let's Check**,
and talk for a few seconds (Discord plays your voice back, so it lands on track 2). Stop,
then check the file as described below. Expected: track 1 = everything, track 2 = Discord
only, track 3 = your mic only. Then set `score_tracks = [1, 2]` in `config.toml`.

If you remux recordings to .mp4 in OBS, keep only one of the two files in the folder you
point the tool at: a .mkv and .mp4 with the same name would share a clip folder, so the
second one is skipped.

## Checking a recording's audio tracks

```powershell
python scripts/probe_tracks.py "D:\Videos\<game>\<recording>.mkv"
```

This only reads metadata and lists the audio streams by **audio #** (0, 1, 2...). Open the
same file in a player that can switch audio tracks (VLC: *Audio > Audio Track*; VLC's
"Track 1" is audio # 0) and listen to each. Then list the voice-only tracks to score in
`config.toml`: `[tracks] score_tracks = [..]`. Don't include tracks with game sound or a
full mix: game noise would trigger clips.

Recordings with a **single** audio track work without this; that track is scored alone.
Recordings with 2+ tracks are refused until `score_tracks` is set.

## Window (no typing paths)

Double-click **`AutoClip.bat`** in the project folder (or run `python -m autoclip.gui`).

- **File...** / **Folder...** pick a recording or a folder of recordings with the normal
  Windows picker. You can also paste a path (Explorer's *Copy as path* quotes are fine).
- **Review folder** defaults to `review_dir` from `config.toml`; **Browse...** to change it.
- **Sensitivity / Seconds before / after peak**: same as the command-line options.
  **Reset to config.toml** restores the defaults.
- **Dry run (preview)** lists the clips it would make; **Make clips** writes them.
- **Open review folder** opens the clip folder in Explorer (the recording's own subfolder
  after a single-recording run).

The window remembers the last folder you browsed, the review folder and the three settings
in `data/gui_state.json` (gitignored). It follows the same rules as the command line:
recordings are only read, and existing clip folders are never overwritten.

## Labeling clips (for the custom classifier)

Click **Label clips...** in the window. Pick a recording (only recordings clipped with a real
run, not a dry run, appear). For each clip:

1. **Open clip** (Enter, or double-click) plays it in your default player.
2. Mark it **Clip** (1), **Include** (2) or **No** (3); **Clear** (0) removes the label and
   deletes that moment's saved embedding.
   - *Clip*: clip-worthy.
   - *Include*: not a clip, but you want moments like it in the results.
   - *No*: you don't want it.
3. The next clip is selected automatically. Tick **Only unlabeled** to see what's left.

Labels are saved immediately to `data/labels/<recording>/labels.json`. For each labeled
moment the window also computes, from the **recording itself** and in the background, a
numeric summary of 20 s of sound around the peak: YAMNet embeddings, loudness and pitch
(relative to each track's own level, never absolute) per scored track, plus the loudness of
the full-mix track (`mix_track` in `config.toml`). The status line shows progress. When the
saved format is extended, opening a recording in the Label window recomputes its older saved
data automatically.
So keep the recording until its labeled moments show as saved. Clips can be renamed or moved
freely; labeling only needs them to watch. Labels describe moments, never who spoke, and all
of it stays in `data/` (never committed).

## Training the classifier (report only, for now)

```powershell
python scripts/train_classifier.py
```

Trains on your labels and tests one recording at a time (trained on the others), comparing
with today's hand-set rules. It prints a report and saves a copy in `data/classifier/`
(aggregate numbers only). Nothing changes how clips are chosen until you decide to switch the
classifier on. Settings are in `[classifier]` in `config.toml`. Labels from several sessions,
including Unsure clips, make the report more reliable.

## Command line

```powershell
python -m autoclip <recording-or-folder> [--out DIR] [--sensitivity X] [--pre S] [--post S] [--dry-run] [--keep-work]
```

- A folder means the `.mp4`/`.mkv` files directly inside it (not subfolders).
- Clips go to `review_dir` from `config.toml` (or `--out DIR`), one subfolder per recording,
  named after the recording.
- Clip names are **rank + peak time**: `03_00-41-12.mp4` = 3rd-strongest moment, peaking at
  00:41:12 in the recording.
- Clips are cut by stream copy (fast, all audio tracks kept). The start can snap a few
  seconds earlier to a keyframe; trim by hand.
- `--dry-run` prints the planned clips (rank, name, peak, score, window) and keeps nothing.
- `--sensitivity`: higher = more candidate clips (2.0 halves the threshold).
- `--keep-work` keeps the temporary WAVs in `data/work/` (normally deleted after scoring).

Besides the main clips, each recording also gets an **`unsure\`** subfolder: every other
loudness spike or weak reaction (the top 5% of the recording's moments, `unsure_percentile`
in `config.toml`). These are for labeling, so a classifier can learn what *your* clip-worthy
moments sound like (in progress). The run also saves the list of clips it made (timestamps,
scores, file names only) to `data/labels/<recording>/candidates.json`; dry runs don't.

What the tool will **not** do:
- It never modifies, moves or deletes your recordings.
- It never touches clips after writing them. Review, rename and move them yourself.
- If a recording's review subfolder already contains files, that recording is skipped
  (nothing is overwritten). Delete or move the folder yourself to re-run it.

Every run ends with a per-recording summary (clips written / skipped / errors). One bad
recording doesn't stop the batch. Each run rescores from scratch; the score CSV for each
recording stays in `data/work/<recording>/scores.csv` (private, gitignored).

## Calibration

Values marked **UNCALIBRATED** in `config.toml` are starting points. To tune them on your
own sessions:

```powershell
python scripts/calibrate.py "D:\Videos\<game>\<recording>.mp4"        # score + plot
python scripts/calibrate.py "data\work\<recording>\scores.csv" --sensitivity 1.5   # re-plot, no rescoring
```

It prints the threshold, score percentiles, and the **top moments** (including near-misses
below the threshold) with the timestamp, which track won, and YAMNet's top class per track.
It also writes `data/work/<recording>/calibration.png` (score over time, threshold line,
shaded clip windows).

1. Open the recording in your player and check each listed timestamp: real reaction or not?
2. Real reactions below the threshold: raise `sensitivity`, or lower `threshold_floor` /
   `threshold_percentile`.
3. Junk above the threshold: look at the top-class column. Game noise (gunfire, explosions,
   music) is fixed by giving that class a negative weight in `[class_weights]`. Loud but
   non-reaction moments are fixed by lowering `loudness_weight`.
4. Re-plot from the CSV after each change (fast). Class-weight changes take effect without
   rescoring only for classes already in the CSV, i.e. those listed in `[class_weights]`
   when the recording was scored.

Every setting in `config.toml` has a comment explaining what raising or lowering it does.

## Tests

```powershell
python -m pytest
```

Tests use synthetic audio only (generated tones, noise, silence), never real recordings.
Tests that need ffmpeg or the cached YAMNet model are skipped if those are missing.

## Privacy

- No network access except the one-time YAMNet download.
- No speech recognition, transcription or speaker identification.
- `data/`, `models/` and all media files are gitignored. Score CSVs, plots, labels and the
  per-moment data in `data/labels/` are derived from your friends' voices: keep them local.
- Keep this project's `data/` folder, your review folder and your recordings out of OneDrive,
  Google Drive, Dropbox or any other cloud-synced/backed-up folder.
