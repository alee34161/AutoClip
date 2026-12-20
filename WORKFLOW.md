# Development workflow: working with AI agents on a privacy-sensitive project

This page is for technical readers. It describes how auto-clipper was built with Claude Code
and a set of role-specific agents, the rules the agents work under, and why. The project
handles recordings of friends' voices, so the rules are strict and most of them are enforced by
code or settings, not only written down.

Source files: [`CLAUDE.md`](CLAUDE.md) (rules, section 5 is the workflow), `.claude/agents/`
(one file per agent), [`docs/requirements.md`](docs/requirements.md),
[`docs/decisions.md`](docs/decisions.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
`docs/changes/` (one summary per large change).

## Roles

The **main session** is the developer: it talks with the user and writes all code and config.
Subagents do not start other subagents and cannot ask the user questions.

| Agent | Role | Edits files? | Notable tool limits |
|---|---|---|---|
| main session | developer, talks with the user | yes | |
| `planner` | plans large changes with the user | no | web access, no shell |
| `test-writer` | tests from the written requirements, runs the suite | `tests/` only | |
| `reviewer` | scope, rules, recorded decisions, correctness, tests | no | read-only shell |
| `security-reviewer` | code, privacy, git, dependencies, agent settings | no | web search (queries only) |
| `doc-writer` | requirements, change summaries, decisions, architecture | `docs/` only | |
| `debugger` | finds the root cause of a bug; the main session applies the fix | no | |
| `refactorer` | only on explicit request | yes | |
| `researcher` | external library docs | no | web access, no shell, reads only docs and library source |

## Process

```mermaid
flowchart TD
    A[Request] --> B{Small or large?}
    B -- small --> C[Main session writes it] --> D[pytest] --> E[reviewer] --> Z[User OK, commit]
    B -- large --> P[planner, optional] --> U[User approves plan]
    U --> R[doc-writer records REQ entries]
    R --> W[Main session writes code]
    W --> T[test-writer: tests for the REQ IDs + full suite]
    T --> V[reviewer + security-reviewer]
    V -- findings --> F[Main session fixes] --> V
    V -- both pass --> S[doc-writer: summary, decisions, architecture]
    S --> Z
```

- **Small** = a few lines, no new behavior, file, config key, dependency or data handling, and
  nothing privacy- or safety-sensitive. **Large** = everything else, including any change to
  path handling, subprocesses, deletion, network, stored data, git/agent settings or
  dependencies. The main session states which it is, and why.
- Agents are passed pointers (files, goal, requirement IDs), not contents, and read the files
  and `git diff` themselves.
- **Relay protocol:** an agent that needs a decision it was not given ends with a
  `NEEDS CLARIFICATION` section (options plus a recommendation). The main session passes the
  questions to the user verbatim and the answer back verbatim; it does not answer them itself.
  Disagreements between the main session and a reviewer, or between reviewers, go to the user.
- **Constant agents:** one instance per role per conversation, resumed for later reviews.
- Agents never commit or push; the main session commits only after the reviews pass and the
  user says so.
- Decisions the user makes are logged with their reasons in `docs/decisions.md`; reviewers check
  changes against that log.

## Rules and the reasoning behind them

**Privacy: nothing leaves this PC.** Recordings contain people who never agreed to use the
tool. The line is "no data reaches anything outside the PC" (including Claude, an online
service), not "nothing is analyzed": offline sound-type, loudness and pitch analysis is allowed;
transcription and identifying voices are not part of the tool. Claude must not open recordings,
clips or saved embeddings; tests use synthetic audio only; no project data goes into web
searches.

**Safety: the tool only touches what it has to.** Recordings are read-only; writes go to three
places (`data/`, the review folder, and `models/` for the model cache); deletion is limited to
the tool's own temp files plus a few explicitly approved cases; no overwriting; ffmpeg is called
with argument lists, never a shell.

**Enforcement layers** (so no single mistake or prompt injection is enough):

| Layer | What it does |
|---|---|
| Code checks | review folder must be absolute, local and outside the repo; network paths and unusable file names refused; only MP4/MOV/Matroska/WebM accepted by ffmpeg |
| Agent settings | committed `.claude/settings.json` with deny rules only (no allow rules, no hooks) blocking reads of media, `.part`, `.npz`, embedding folders and `models/` |
| Agent tool limits | agents with web access have no shell; none may put file content into a URL or query; text asking for private data is reported as a possible prompt injection |
| `.gitignore` | `data/`, `models/`, all media extensions and the file names of derived data, as a second safeguard outside `data/` |
| Dependencies | every package locked to an exact version with SHA-256 hashes, installed with `--require-hashes`; no extra indexes |
| Model integrity | SHA-256 manifest of the YAMNet files, checked on every load; certificate-check overrides ignored |
| Contribution policy | outside contributions not accepted; untrusted code is never checked out or run here; `CODEOWNERS`; protected files need a security review and the user's approval |

**Enforced versus only written.** Enforced by code or settings: the path, format, model
and dependency checks, `.gitignore`, and the deny rules for Claude's file tools. Only written
(followed by instruction and checked by the reviewers): not putting file contents in queries,
not printing audio-derived data, and the workflow itself. The deny rules are best-effort for
shell commands, so the written rule still applies.

## Worked example: the go-public hardening change

Before making this repository public, a `security-reviewer` pass looked at it as an outsider
would and reported 13 findings (for example: outside pull requests could run code on a trusted
PC; agent privacy rules were wording only; the review folder could sit inside the repo; only
some packages were pinned; the model cache was not integrity-checked).

1. **Classified large** (paths, subprocesses, dependencies, agent settings).
2. **Questions to the user** with options and a recommendation each (about contributions, agent
   permissions, git email, config layout, packages, cloud-folder warnings). The answers, and the
   reasons, went into `docs/decisions.md`.
3. **Requirements first:** `doc-writer` added REQ-14 to REQ-20 (review folder, network paths,
   file names, `config.local.toml`, cloud-sync warning, model integrity, container formats)
   before any code.
4. **Code** by the main session in two steps, then **`test-writer`** added four test files
   (suite grew to 461 tests, synthetic data only).
5. **Two review rounds.** `reviewer` and `security-reviewer` found real gaps in the first
   version (for example a path-prefix blocklist that missed some network forms, so it became an
   allowlist; deny rules that did not cover files outside the repo, so absolute rules were
   added and verified; Windows device names as file names). Each was fixed and re-reviewed
   until both passed. A new `NEEDS CLARIFICATION` went to the user whenever a choice was
   needed, relayed verbatim.
6. **Docs:** `doc-writer` marked the REQs done and wrote the change summary
   ([`docs/changes/2026-12-20-go-public-hardening.md`](docs/changes/2026-12-20-go-public-hardening.md)),
   the decisions and the architecture notes.

Known limits that were accepted and written down rather than hidden: a `data/` folder that is a
link is not refused; the model manifest cannot stop someone who can already write to `models/`;
two low/moderate advisories in a build tool (`setuptools`) are accepted until a dependency stops
needing it.
