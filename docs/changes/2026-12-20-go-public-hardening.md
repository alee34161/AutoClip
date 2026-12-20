# 2026-12-20 - Go-public hardening (REQ-14 to REQ-20)

## Summary
Before making the repository public, a security review of its public attack surface (13
findings) was turned into code, config and rule changes: stricter path and file checks, an
integrity check for the YAMNet model, deny-only agent settings, a hash-locked dependency
list, and a per-PC config file kept out of git. Reviewer: PASS (after one round of fixes).
Security reviewer: PASS (after one round of fixes). Full suite: 461 passed; `scripts/check_setup.py` OK.

## Why
The repo goes public for resume reviewers, so anything committed, any agent prompt, any
outside pull request and any dependency becomes an attack point on a PC that holds friends'
voice recordings. Rules that only existed as wording were not enough.

## What changed
- `autoclip/paths.py`: `is_network_path` (allowlist: relative and drive-letter paths only),
  `require_local`, `cloud_sync_folder`; module docstring now lists three write places.
- `autoclip/cli.py`, `gui.py`, `label_gui.py`: `check_review_dir` returns the resolved review
  folder and refuses relative, network and in-repo folders (REQ-14); `find_recordings` refuses
  network paths (REQ-15); `cloud_warnings` warns per location (REQ-18); unusable stems are
  skipped (REQ-16).
- `autoclip/pipeline.py`: `bad_stem_reason` (`.`/`..`, trailing space or dot, Windows device
  names) with a guard in `score_recording` (REQ-16).
- `autoclip/labels.py`: a candidate list with a network recording path is refused (REQ-15).
- `autoclip/config.py`: reads optional gitignored `config.local.toml` over `config.toml`
  (`merge_local`); unknown keys and scalar-for-table are refused (REQ-17).
- `config.toml`: `review_dir = ''` placeholder with a comment; the user's real value moved to
  `config.local.toml`.
- `autoclip/extract.py`, `cut.py`, `labels.py`: `RECORDING_INPUT` (`-protocol_whitelist file`
  plus `-format_whitelist mov,mp4,m4a,3gp,3g2,mj2,matroska,webm`) and `media_input()` (resolved
  absolute path, local only) on every ffmpeg/ffprobe call on a recording (REQ-20).
- `autoclip/score.py`: `hash_tree`, `verify_model_cache`, `write_model_manifest`; manifest at
  `models/yamnet-manifest.json`; `TFHUB_DISABLE_CERT_VALIDATION` and `TFHUB_MODEL_LOAD_FORMAT`
  removed from the environment before loading (REQ-19).
- `.claude/settings.json` (new): deny rules only, repo-relative and absolute (`//**`) for media,
  `.part`, `.npz`, embedding folders and `models/`. `.claude/agents/planner.md` (no `Bash`),
  `researcher.md` (read scope, no file content in URLs).
- `.github/CODEOWNERS` (new): every path owned by the repository owner.
- `CLAUDE.md`: rules added or tightened (no phone-home dependencies, deny rules, agents with web
  get no shell, total pickle ban, untrusted contributions and protected files, hash-locked
  install, YAMNet manifest wording, three write places).
- `.gitignore`: more media extensions, `*.part`, derived-data file names, `config.local.toml`,
  `temp.md`.
- `requirements.txt`: all 47 packages upgraded and locked with SHA-256 hashes; install with
  `pip install --require-hashes -r requirements.txt`. Held: `setuptools` 80.10.2 and `h5py`
  3.14.0 (reasons in `docs/decisions.md`).
- Tests (new): `tests/test_hardening_paths.py`, `test_hardening_config.py`,
  `test_model_integrity.py`, `test_format_whitelist.py`; updated `test_classifier.py`,
  `test_paths_config.py`. Synthetic data only.
- Docs: `README.md` restructured for reviewers, new root `WORKFLOW.md`, `docs/requirements.md`
  (REQ-14 to REQ-20 DONE), `docs/decisions.md`, `docs/ARCHITECTURE.md`,
  `docs/technical-notes.md`.

## Decisions made
All with reasons in `docs/decisions.md` ("Go public hardening", 2026-12-20). In short: no
outside contributions; deny-only agent settings and no shell for web-capable agents; noreply
email as the git default with history rewritten; review folder absolute, local and outside the
repo; per-PC `config.local.toml`; allowlist for local paths; YAMNet manifest, with a manifest-less
cache refused (delete and re-download); upgrade all then hash-lock; `setuptools` 80.10.2
advisories accepted and documented; `data/` junction a known limit; branch protection blocks
force pushes and deletions only.

## Tests
461 passed (synthetic audio only; the real-YAMNet tests ran after the model was re-downloaded
and its manifest recorded). `scripts/check_setup.py`: all checks passed. The package lock was
checked with `pip install --dry-run --ignore-installed --require-hashes` and against public
advisories (only `setuptools` 80.10.2 had any).

## Follow-ups
- Not yet done, each needs the user's OK: commit, rewrite past commits to the noreply email and
  force-push, make the repo public, then branch protection (`gh`) and the web-only settings
  checklist (private email and push protection, secret scanning, vulnerability reporting,
  optionally disabling Issues).
- Revisit the `setuptools` advisories when `tensorflow-hub` drops `pkg_resources`.
- Known limits: a `data/` junction or symlink is not refused; the manifest does not stop an
  attacker who can already write to `models/` or `.venv`; deny rules are best-effort for shell
  commands and were verified on the `C:` drive only.
- Leftover `.part` cleanup after a failed save (2026-12-14) is still open.
