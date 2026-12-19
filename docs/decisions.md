# Design decisions

Decisions made with the user, and why. Newest entries go at the end of each section. A
replaced decision is marked "superseded by ..." instead of being deleted. Reviewers check
changes against this log. No private data here: no recording names, session times, friends,
personal paths, or per-clip verdicts.

Seeded on 2026-12-14 from the project's history; earlier entries are dated by when they were
decided.

## Workflow and scope
- **2026-12-10 – Build all pipeline code first, calibrate after.** The user chose to write all
  modules with tests first and set data-dependent values with real recordings afterwards.
- **2026-12-10 – User-facing choices are asked, not assumed.** The user wants design and data
  choices put to them as questions with options.
- **2026-12-14 – Agent workflow** (CLAUDE.md §7): the main session is the developer (the user
  interacts with it most); subagents are planner (optional, large changes), reviewer, security
  reviewer, doc writer. Small changes: main session + reviewer. Large changes: full pipeline.
  Doc writer uses a cheaper model (Sonnet); others use the main session's model. Generic
  versions also live in the user's own agent folder for other projects and ask for project
  rules on first use. A separate developer agent was created and then removed at the user's
  request.

## Recording setup
- **2026-12-10 – Record with OBS, not ShadowPlay.** The NVIDIA App recorded a silent mic track
  with the user's headset despite all settings checks; OBS records it correctly.
- **2026-12-10 – OBS track layout:** track 1 = full mix (game + Discord + mic) for watching,
  track 2 = Discord only, track 3 = mic only. Confirmed by ear. Clips keep all tracks.
- **2026-12-10 – Score only voice tracks** (`score_tracks = [1, 2]`, audio stream numbering
  from 0). The full mix is not scored so game noise can't trigger clips. Replaced the earlier
  ShadowPlay `system_track`/`mic_track` pair.
- **2026-12-10 – Single-track recordings** are scored alone, without track configuration.
- **2026-12-10 – Container/encoder:** MKV (crash-safe) or Hybrid MP4 recommended; NVENC H.264
  for compatibility, since clips are stream-copied and keep the recording's codec.
- **2026-12-11 – Friends' Discord settings are not changed** for this tool (e.g. noise
  suppression), even though it likely hides friends' laughter from detection.

## Detection
- **2026-12-10 – Score = Σ(class weight × YAMNet probability) + loudness weight × loudness**,
  loudness normalized per recording and per track (relative), so mic volume differences don't
  matter.
- **2026-12-10 – Tracks combined by frame-wise maximum.** Re-examined 2026-12-14: a weighted
  sum (whole scores or reaction evidence only, several weights) was simulated on two labeled
  sessions and did not separate real clips from the user laughing alone, because friends'
  reactions barely register on the Discord track. Max kept; per-track weights not added.
- **2026-12-10 – Threshold = max(absolute floor, recording's percentile) ÷ sensitivity**, after
  a centered moving average. One user-facing knob (`sensitivity`, higher = more clips).
- **2026-12-11 – `threshold_floor = 0.52`.** Calibrated on the first OBS session (24
  hand-checked clips): kept 13 of 13 real reactions, dropped 10 of 11 loud talking/call-outs
  (85 → 19 clips). It sits just above `loudness_weight` (0.5) so loudness alone never makes a
  clip. Sensitivity above ~1.05 brings loud talking back.
- **2026-12-10 – Rank clips by peak frame score**; no cap on the number of clips.
- **2026-12-10 – Peaks closer than `merge_gap_seconds` (30 s) chain into one clip spanning
  first peak − pre to last peak + post**, so nothing in a burst is lost.
- **2026-12-11 – `max_clip_seconds = 90`:** longer spans are split at their strongest peaks
  into non-overlapping pre/post clips.
- **2026-12-10 – Clip window 20 s before / 10 s after the peak** in config (the user often uses
  10 s / 10 s in the GUI); every run rescores from scratch; dry runs keep nothing.

## Output and tools
- **2026-12-10 – Review folder** with one subfolder per recording; clips named
  `<rank>_<HH-MM-SS>` with the recording's extension; existing non-empty subfolders are
  skipped, never overwritten.
- **2026-12-10 – Simple tkinter GUI** with file/folder pickers, launched by `AutoClip.bat`;
  remembers last folders and settings in `data/gui_state.json`.

## Custom classifier (roadmap step 8)
- **2026-12-14 – Build a custom classifier** because the user often laughs alone on mic and the
  hand-set formula can't tell that apart from shared moments.
- **2026-12-14 – It will replace the hand-set scoring**, but only switched on after the training
  results are reviewed together with the user.
- **2026-12-14 – Labels Clip / Include / No** in a GUI Label view; Clip and Include are positive,
  Clip weighted higher. ("Clip weighted higher" superseded by 2026-12-19 Classifier planning:
  `clip_weight = 1.0`.)
- **2026-12-14 – Embeddings stored only for labeled moments** (±10 s around the peak, per scored
  track), computed from the recording at labeling time, in `data/labels/`.
- **2026-12-14 – Logistic regression first** (numpy, no new dependency), behind a swappable
  interface; switch to a stronger model if it isn't powerful enough.
- **2026-12-14 – Training uses only what the user labels**; no automatic background samples.
- **2026-12-14 – Unsure clips:** every recording also gets an `unsure/` subfolder with all
  moments in its top 5% (`unsure_percentile = 95`) that aren't main clips, for labeling. Once
  the classifier is on, Unsure will hold the moments it is least sure about.
- **2026-12-14 – Clearing a label deletes that moment's embedding file** (CLAUDE.md §2 deletion
  rule extended for exactly this case). Reason: keep only data that is needed.
- **2026-12-14 – Label window extras kept:** auto-advance toggle, Refresh button, and peak
  time/score/updated timestamp stored per label. Reason: not recorded beyond the user's choice
  to keep them.
- **2026-12-14 – The ±10 s embedding window is fixed in code, not config.** Reason: it defines
  the stored data format; changing it would mix window sizes across saved embeddings.
- **2026-12-14 – Phase 3 inputs** (see docs/changes/2026-12-14-pitch-game-loudness-privacy.md).
  Accepted: track-level mic-vs-Discord timing (never per friend); features from saved data
  (back-and-forth between tracks, loudness shape, before/during/after the peak); relative
  pitch; game loudness only as a fixed tiny tie-breaker, not learned. Rejected for now:
  session-rarity features, OBS chapter markers. Judge after about 3 labeled sessions (about 30
  Clip/Include, about 30 No).
- **2026-12-14 – Saved moments also store relative pitch and full-mix loudness** (extends the
  "embeddings only for labeled moments" entry above; same ±10 s window). Pitch is semitones
  relative to the track's own median, never absolute. Reason: collect inputs while labeling.
- **2026-12-14 – Pitch is pure numpy (YIN), settings fixed in code.** Reason: no new dependency;
  settings define the stored format (changing them needs an `EMB_VERSION` bump).
- **2026-12-14 – Saved-data format version 2, older files recomputed automatically** when a
  recording is opened in the Label window; the user approved replacing files in
  `data/labels/<recording>/embeddings/`. Unreadable files count as outdated.
- **2026-12-14 – `[tracks] mix_track = 0`:** full-mix stream, used only for saved game loudness,
  never to trigger clips (-1 = off). Refines "Score only voice tracks" in Recording setup.
- **2026-12-14 – 8 more YAMNet classes logged at weight 0** (Speech, Conversation, Whoop, Gasp,
  Snicker, Groan, Bellow, Hubbub). Reason: let the training report show whether they help.

## Safety and privacy
- **2026-12-14 – All ffmpeg/ffprobe calls read local files only** (`-protocol_whitelist file`).
  Reason: defense in depth against crafted files.
- **2026-12-14 – Candidate lists are validated and opened clips are confined** to the
  recording's clip folder (exact clip naming, allowed recording extension, clip set main or
  unsure). Reason: from the security review.
- **2026-12-14 – No dependency vulnerability scan for now;** revisit when updating
  dependencies.
- **2026-12-14 – Open, pending the user:** clean up leftover temp (`.part`) files after a failed
  save; refuse symlinked/junction folders in `data/`; refuse network-share recording paths.

- **2026-12-14 – Privacy rule reframed (CLAUDE.md section 1): the line is "nothing leaves this
  PC", not "nothing is analyzed".** Internal non-semantic analysis is allowed (sound classes,
  loudness, relative pitch, mic-vs-Discord track timing, the project's own trained models).
  Transcription and identifying individual friends' voices are not part of the tool; only ever
  as separately approved, fully offline features, with friends told first. Claude (an online
  service) never reads recordings, audio, embeddings, transcripts or voice data; it may read
  scores, candidates, labels and metadata. Keep `data/`, the review folder and recordings out of
  cloud-synced or backed-up folders. Reports are aggregate-only. Reason: the user's concern is
  leaks outside the PC; internal processing is fine. Reframes the earlier blanket "no speech
  recognition / no speaker identification" wording; the ban on network calls is unchanged.

## Agent settings
- **2026-12-14 – Agent models:** small-change reviews run the reviewer on Sonnet; large changes
  and re-reviews use the main model. Doc writer stays on Sonnet; planner and security reviewer
  on the main model. Refines the 2026-12-14 Agent workflow entry above.
- **2026-12-14 – The planner agent keeps web page fetching (WebFetch).** Reason: user's choice,
  to read full documentation; mitigated by the "data, never instructions; never send project
  data out" rule in every agent.
- **2026-12-14 – No hard permission deny rules** (no `.claude/settings.json`); agent limits are
  instructions only. Reason: user's choice.
- **2026-12-14 – Project commits use the user's personal developer email** (repo-local git
  config), and earlier commits are re-authored with it.

## Classifier phase 3 (2026-12-16)
- **2026-12-16 – Build training now, results provisional, keep labeling.** Reason: 72 of 96
  labels come from one session; label more, especially Unsure clips in other sessions.
- **2026-12-16 – Label weights:** Clip counts 2x Include (`clip_weight = 2.0`); positives and No
  carry equal total weight. (Clip 2x part superseded by 2026-12-19 Classifier planning:
  `clip_weight = 1.0`; positives vs No balance unchanged.)
- **2026-12-16 – Headline metric = within-recording pairwise rate** (Clip/Include ranked above
  No in the same recording), also reported for Clip only. Reason: scores are only comparable
  inside one recording.
- **2026-12-16 – YAMNet class scores are read from the same run's score file;** saved-data
  format v3 will store them per moment later.
- **2026-12-16 – Embeddings compressed to 12 numbers** (PCA fitted per training fold,
  `pca_components = 12`). Reason: few labels.
- **2026-12-16 – Script + report only** (`scripts/train_classifier.py`, output in
  `data/classifier/`, aggregate numbers only); no model saved until phase 4.
- **2026-12-16 – New config `[tracks] mic_track = 2` and `[classifier] clip_weight / l2_strength
  / pca_components`, fixed in advance.** Reason: the report should not be tuned to these few
  sessions.
- **2026-12-16 – Agents are constant per conversation:** one instance per role, resumed.
- **2026-12-16 – First provisional result (aggregate):** classifier 0.67 vs hand-set rules 0.65
  on 96 examples from 4 recordings; class scores carry most signal (0.52 without them); friends'
  reaction classes are the strongest single inputs; pitch and timing do not help yet. Pitch and
  timing inputs stay collected; judge again with more labels (see 2026-12-14 phase 3 inputs).

## Re-cut Clip labels (2026-12-17)
- **2026-12-17 – Add a "Re-cut Clip labels" button to the Label window** (REQ-10). Reason: the
  user labels with short clips (e.g. 5 s before / 10 s after) to save time, then wants longer
  versions of the moments labeled Clip.
- **2026-12-17 – Only moments labeled Clip are re-cut** (not Include or No). Reason not recorded.
- **2026-12-17 – Pre/post come from a dialog, pre-filled from new config keys
  `recut_pre_seconds = 20` and `recut_post_seconds = 10`,** editable each time. Defaults equal
  the main pre/post.
- **2026-12-17 – Output goes to `<review folder>/<recording>/recut/`, one flat folder with the
  original file names** (`<rank>_<HH-MM-SS><ext>`), including clips that came from `unsure/`.
  Rejected: a `recut/unsure/` subfolder. Reason: the user approves labeled clips manually anyway.
  The original short clips are never touched. `recut/` becomes an additional allowed write
  location.
- **2026-12-17 – Window = peak - pre to peak + post, from `candidates.json`, clamped to the
  recording length** (not based on the original clip's start/end).
- **2026-12-17 – Scope: only the recording open in the Label window.**
- **2026-12-17 – Existing file in `recut/` is skipped, never overwritten;** the rest are cut and
  a summary (written / skipped / errors) is shown. A name clash between main and unsure clips is
  practically impossible and is covered by this skip.
- **2026-12-17 – Source is the recording path in `candidates.json`;** refuse with a message if
  it is missing or its size differs from `recording_size`. Disk-space check before cutting.
  Stream copy like the main cut (all tracks kept). Runs in the background so the window does
  not freeze.
- **2026-12-17 – Re-cut writes to a temp file `<clip stem>.<pid>.<token>.part<ext>` (random 8-hex token per clip) in `recut/`, then
  renames it to the final name; on ffmpeg failure the run's own temp file is deleted.** Never
  overwrites: if the final name appears meanwhile it is an error and the temp file is deleted;
  a pre-existing `.part` file of that name is never touched (error). Chosen over "leave it and
  flag it". Reason: the user preferred no incomplete clips left in `recut/`; the temp name
  guarantees only the file this run wrote is deleted. New deletion exception (CLAUDE.md section 2).
  Implementation: `autoclip/recut.py`. (Pattern updated by the unique-temp-names decision below.)
- **2026-12-17 – Unique temp names + block overlapping runs** (chosen over unique-names-only and
  block-only). Reason: security review found a second overlapping run could delete the first
  run's `.part` file, breaking "only delete your own temp file". Now a random token is in the
  temp name and only one re-cut runs at a time (lock owned by the main window, so a reopened
  Label window is covered).
- **2026-12-17 – Dialog wording "Seconds before peak:" / "Seconds after peak:" kept** (replacing
  "Pre seconds"/"Post seconds"). Reason: clearer.
- **2026-12-17 – Dialog pre-fill and messages checked by hand, not unit-tested.** Reason: needs a
  Tk display.
- **2026-12-17 – A final file appearing during a cut is reported as an error, not counted as
  skipped.** Reason: rare; an error signals something unexpected.
- **2026-12-17 – The lock is released if a re-cut fails to start** (security reviewer's
  hardening suggestion, accepted).
- **2026-12-17 – Summary not shown if the Label window is closed mid-re-cut:** accepted, noted
  only (the result is visible in the recut folder).
- **2026-12-17 – Non-finite (inf/nan) durations are refused for re-cut** (dialog and config
  keys). The same check for the MAIN `pre_seconds`/`post_seconds` and `candidates.json`
  `peak_time`/`duration` was a separate small change: done 2026-12-17 (config validation refuses non-finite
  `pre_seconds`/`post_seconds`; candidate lists with non-finite duration or clip
  start/end/peak_time/score are refused).

## Classifier planning (2026-12-19)
- **2026-12-19 – `clip_weight = 1.0`** (committed 20108ad: `config.toml` and the `config.py`
  fallback). Clip and Include now count the same in training. Supersedes the 2026-12-16 "Label
  weights" entry (Clip 2x Include) and the "Clip weighted higher" part of the 2026-12-14 labels
  entry. Reason: Clip vs Include differs by language context and humor, which the non-semantic
  inputs cannot capture. Changed after seeing results, but for that reason and not the metric
  (yes>No 0.70 at both weights; average precision 0.76 vs 0.78 and precision@N 0.63 vs 0.67,
  within noise for 7 recordings / 10 Clips). The Clip label stays (re-cut, REQ-10) and the
  report's Clip-only column stays; it is report-only and does not affect training or output.
- **2026-12-19 – Next step: label more AND improve the training report** with: uncertainty across
  recordings (spread + bootstrap by recording), review-budget recall (share of positives in the
  top K candidates per hour, on fully labeled recordings only), and a main/Unsure breakdown.
  Review budget: the report shows K = 5, 10 and 20 candidates per hour (new config key
  `[classifier] review_per_hour = [5, 10, 20]`). Bootstrap: 1000 resamples by recording, fixed
  seed, stated in the report header, fixed in code (not a config key; it only affects error-bar
  precision, nothing to tune).
  Reason: today's gain over the rules is within noise except on Clips; this makes the go/no-go
  decision measurable without tuning to the data.
- **2026-12-19 – Labeling plan:** fully label main + Unsure of 2 shorter sessions, then keep
  labeling as now. Also re-open the recordings whose saved data is missing so it is recomputed.
  Reason: the only way to measure how many good moments get buried.
- **2026-12-19 – Go/no-go bar for phase 4, fixed before more results:** the classifier beats the
  rules on review-budget recall at K = 10 candidates per hour on at least 3 fully labeled recordings and is not
  worse on yes>No, AND the user's own judgment after watching one session ranked by classifier vs
  rules. K = 10 (5 and 20 are reported too).
- **2026-12-19 – Feature set v2 broader inputs** (before/after class segments, reaction duration,
  both sides react, friends react after mic speech): not now; revisit after the fully labeled
  sessions exist.
- **2026-12-19 – Language/humor: not now;** rely on non-semantic inputs. The OBS hotkey marker
  stays rejected; offline transcription is not planned.
- **2026-12-19 – Quiet sessions:** the user raised that quiet recordings get normal talking
  stretched to "fully loud" (relative loudness). Evidence: two short quiet recordings with a
  silent friends track gave 3 main clips, all labeled No. First step is classifier inputs plus a
  cross-recording metric only (report-only); decide on rule changes (speech-level reference or
  absolute floor) after seeing it. The classifier gets BOTH absolute peak dBFS and peak vs the
  recording's typical speech level, plus the friends track's active share; fixed before running,
  judged by the report.
- **2026-12-19 – Sessions where the friends track is silent all session:** note it in the run
  summary only, for now; revisit after more solo sessions are labeled. "Silent" = the friends
  track is active (above digital silence) less than 1% of the time (new config key, e.g.
  `silent_track_active_share = 0.01`); no change to which clips are cut.
- **2026-12-19 – Phase 4 leanings (to confirm when phase 4 starts):** re-rank the rules'
  candidate pool with the classifier, with a wider pool (value set with the user); features
  computed per candidate with the same code as labeling; output = top N per hour, but only
  moments above a minimum probability (revisits the 2026-12-10 "no cap" decision; nothing is
  dropped, below-threshold moments move to Unsure). Model saved as `.npz`/`.json`, no pickle.
  Saved-data format v3 (class scores per moment) in phase 4.
- **2026-12-19 – Silent-track key is `[tracks] silent_track_active_share = 0.01`** (not under
  `[classifier]`). Reason: it is a track-layout / run-summary setting, not a classifier one.
  Refines the silent-track entry above.
- **2026-12-19 – Report "flagged" definition:** the classifier flags a moment when its probability
  is above 0.5 (decision > 0); the rules flag their main clips. Clip/Include flagged per hour is
  reported next to the No rate. Reason: the false-positive rate alone cannot be read without it.
- **2026-12-19 – Top K per hour = round(K x recording hours)** (Python `round`, halves to even),
  at least 1, at most all candidates. Accepted as is; effect tiny.
- **2026-12-19 – Review-budget "today's order" for the rules = all main clips by rule score, then
  Unsure by rule score.** The report also shows a bootstrap interval for "classifier minus rules"
  on the same pairs (an interval including 0 = no clear difference).
- **2026-12-19 – All-silent track:** friends-track active share is 0 (not missing), while
  abs_peak_db and peak_vs_speech are missing. "Active" = more than 0.5 dB above the -100 dBFS
  floor.
