"""Go-public hardening, path rules: REQ-14 (review folder), REQ-15 (network shares),
REQ-16 (unusable recording names), REQ-18 (cloud-sync warning).

Synthetic media only. Network paths are never touched: a guard records any filesystem or
subprocess access to a \\\\host path, and the tests assert that list stays empty."""

from __future__ import annotations

import logging
import os
import socket
import subprocess
from pathlib import Path

import pytest

from autoclip import cli
from autoclip.cli import check_review_dir, cloud_warnings, find_recordings, format_summary, run
from autoclip.extract import MediaError, media_input, probe
from autoclip.labels import LabelError, load_candidates, read_audio_segment
from autoclip.paths import REPO_ROOT, UnsafePathError, cloud_sync_folder, is_network_path, require_local
from autoclip.pipeline import bad_stem_reason, score_recording
from conftest import burst_expr, make_config, make_video, needs_ffmpeg

EXTS = (".mp4", ".mkv")
UNC_FILE = r"\\nas-host\share\recordings\session.mp4"
UNC_DIR = r"\\nas-host\share\recordings"
LONG_UNC_FILE = "\\\\?\\UNC\\nas-host\\share\\recordings\\session.mp4"
LONG_UNC_DIR = "\\\\?\\UNC\\nas-host\\share\\recordings"
SLASH_UNC_FILE = "//nas-host/share/recordings/session.mp4"
CLOUD_ENV = ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")


# -- helpers -------------------------------------------------------------------------------

@pytest.fixture
def network_guard(monkeypatch):
    """Record (and block) any filesystem/subprocess access to a network path."""
    touched: list[tuple[str, str]] = []
    for name in ("resolve", "absolute", "stat", "lstat", "exists", "is_file", "is_dir", "iterdir",
                 "open", "read_text", "read_bytes", "mkdir", "glob", "rglob"):
        orig = getattr(Path, name)

        def guarded(self, *a, _orig=orig, _name=name, **k):
            if is_network_path(self):
                touched.append((_name, str(self)))
                raise OSError(f"test guard: {_name} on a network path")
            return _orig(self, *a, **k)

        monkeypatch.setattr(Path, name, guarded)
    real_run = subprocess.run

    def guarded_run(cmd, *a, **k):
        if any(isinstance(c, (str, Path)) and is_network_path(c) for c in cmd):
            touched.append(("subprocess.run", " ".join(map(str, cmd))))
            raise OSError("test guard: subprocess on a network path")
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(subprocess, "run", guarded_run)
    return touched


@pytest.fixture
def no_model(monkeypatch):
    """Scoring is never reached for refused recordings; for accepted ones this stub error
    proves the batch got that far (no real YAMNet needed)."""
    def stub():
        raise RuntimeError("stub: model not loaded in this test")

    monkeypatch.setattr(cli, "load_yamnet", stub)


@pytest.fixture
def no_cloud_env(monkeypatch):
    for var in CLOUD_ENV:
        monkeypatch.delenv(var, raising=False)


def run_cfg():
    return make_config(disk_margin_gb=0.0)


# -- REQ-14: review folder absolute and outside the repo -------------------------------------

@pytest.mark.parametrize("rel", ["clips", "review\\clips", ".", "..\\outside", ""])
def test_req14_relative_review_dir_refused(rel):
    with pytest.raises(ValueError, match="absolute"):
        check_review_dir(Path(rel))


def test_req14_review_dir_outside_repo_accepted_and_resolved(tmp_path):
    out = check_review_dir(tmp_path / "x" / ".." / "review")
    assert out == (tmp_path / "review").resolve()
    assert not out.exists()  # the check itself writes nothing


@pytest.mark.parametrize("inside", [
    lambda: REPO_ROOT,
    lambda: REPO_ROOT / "review",
    lambda: REPO_ROOT / "data" / "work" / "clips",
    lambda: REPO_ROOT / "tests",
    lambda: REPO_ROOT / "sub" / ".." / "clips",
    lambda: REPO_ROOT.parent / REPO_ROOT.name / "clips",
    lambda: Path(str(REPO_ROOT).upper()) / "clips",  # Windows paths are case-insensitive
])
def test_req14_review_dir_inside_repo_refused(inside):
    with pytest.raises(ValueError, match="outside"):
        check_review_dir(inside())


def test_req14_dotdot_cannot_escape_check(tmp_path):
    """A path that starts outside the repo but `..`-walks back into it is still refused."""
    sneaky = Path(str(REPO_ROOT.parent)) / "elsewhere" / ".." / REPO_ROOT.name / "clips"
    with pytest.raises(ValueError, match="outside"):
        check_review_dir(sneaky)


def test_req14_link_into_repo_refused(tmp_path, monkeypatch):
    """Checked after resolving: a directory junction pointing into the (stand-in) repo folder
    is refused. Uses a fake repo under tmp_path so no link ever points at the real repo."""
    _winapi = pytest.importorskip("_winapi")
    if not hasattr(_winapi, "CreateJunction"):
        pytest.skip("directory junctions not available")
    fake_repo = tmp_path / "fake repo"
    fake_repo.mkdir()
    monkeypatch.setattr(cli, "REPO_ROOT", fake_repo)
    link = tmp_path / "link"
    _winapi.CreateJunction(str(fake_repo), str(link))
    try:
        with pytest.raises(ValueError, match="outside"):
            check_review_dir(link / "clips")
        assert check_review_dir(tmp_path / "real review") == (tmp_path / "real review").resolve()
    finally:
        os.rmdir(link)  # removes the junction only


def test_req14_tracked_config_placeholder_needs_configuring():
    from conftest import base_config_data

    placeholder = base_config_data()["review_dir"]
    assert not Path(placeholder).is_absolute()  # no real personal path in the tracked file
    with pytest.raises(ValueError):
        check_review_dir(make_config().review_dir)


def _main(monkeypatch, tmp_path, argv, review_dir):
    """cli.main with config.toml stand-in values (never the user's config.local.toml)."""
    monkeypatch.setattr(cli, "load_config", lambda: make_config(review_dir=review_dir))

    def no_run(*a, **k):
        raise AssertionError("run() must not be reached")

    monkeypatch.setattr(cli, "run", no_run)
    inp = tmp_path / "recordings"
    inp.mkdir(exist_ok=True)
    return cli.main([str(inp), *argv])


@pytest.mark.parametrize("out", ["relative review", "."])
def test_req14_main_refuses_relative_out(tmp_path, monkeypatch, capsys, no_cloud_env, out):
    code = _main(monkeypatch, tmp_path, ["--out", out], str(tmp_path / "ok"))
    assert code == 2
    assert "absolute" in capsys.readouterr().err
    assert not (tmp_path / "ok").exists()


def test_req14_main_refuses_out_inside_repo(tmp_path, monkeypatch, capsys, no_cloud_env):
    target = REPO_ROOT / "req14-should-not-exist"
    code = _main(monkeypatch, tmp_path, ["--out", str(target)], str(tmp_path / "ok"))
    assert code == 2
    assert "outside" in capsys.readouterr().err
    assert not target.exists()


@pytest.mark.parametrize("cfg_review", ["", "clips", "REPO"])
def test_req14_main_refuses_bad_config_review_dir(tmp_path, monkeypatch, capsys, no_cloud_env, cfg_review):
    if cfg_review == "REPO":
        cfg_review = str(REPO_ROOT / "clips")
    code = _main(monkeypatch, tmp_path, [], cfg_review)
    assert code == 2
    err = capsys.readouterr().err
    assert "error:" in err and "Traceback" not in err


def test_req14_main_accepts_absolute_out_outside_repo(tmp_path, monkeypatch, no_cloud_env):
    # empty input folder: main stops after the checks with "no recordings" (exit 0)
    code = _main(monkeypatch, tmp_path, ["--out", str(tmp_path / "review")], "")
    assert code == 0
    assert not (tmp_path / "review").exists()


# -- REQ-15: network shares refused ---------------------------------------------------------

@pytest.mark.parametrize("p", [
    UNC_FILE, UNC_DIR, LONG_UNC_FILE, LONG_UNC_DIR, SLASH_UNC_FILE,
    "\\\\?\\unc\\nas-host\\share\\x.mp4", r"\\192.168.1.20\videos\x.mkv",
    # allowlist (review round 2): everything starting with a slash/backslash except \\?\X:\ and \\.\X:\
    r"\??\UNC\h\s\x.mp4", r"\??\UNC\h\s", r"\??\C:\x.mp4",
    "\\\\?\\GLOBALROOT\\Device\\HarddiskVolume3\\x.mp4",
    "\\\\?\\Volume{12345678-1234-1234-1234-123456789abc}\\x.mp4",
    "\\\\.\\PhysicalDrive0", "\\\\.\\pipe\\x", r"\x.mp4", r"\recordings\x.mkv", "/recordings/x.mkv",
    "\\\\?\\C", "\\\\?\\CC:\\x",
])
def test_req15_network_paths_detected(p):
    assert is_network_path(p)
    assert is_network_path(Path(p))


@pytest.mark.parametrize("p", [
    r"C:\Videos\session.mp4", r"D:\rec", "session.mp4", r"recordings\a.mkv",
    "\\\\?\\C:\\Videos\\session.mp4", "\\\\.\\D:\\Videos\\x.mkv", "",
    "C:\\", "\\\\?\\C:\\", "\\\\?\\C:", "\\\\?\\c:\\x", r"..\rec\x.mp4", "C:rel.mp4",
])
def test_req15_local_paths_not_network(p):
    assert not is_network_path(p)


@pytest.mark.parametrize("p", [UNC_FILE, UNC_DIR, LONG_UNC_FILE, SLASH_UNC_FILE])
def test_req15_require_local_refuses_before_touching(p, network_guard):
    with pytest.raises(UnsafePathError, match="network"):
        require_local(Path(p))
    assert network_guard == []


@pytest.mark.parametrize("p", [UNC_FILE, UNC_DIR, LONG_UNC_FILE, LONG_UNC_DIR, SLASH_UNC_FILE])
def test_req15_find_recordings_refuses_network_file_or_folder(p, network_guard):
    """A network input file or input folder refuses the whole input, with a clear message."""
    with pytest.raises(ValueError, match="network"):
        find_recordings(Path(p), EXTS)
    assert network_guard == []


def test_req15_mapped_drive_resolving_to_share_refused(tmp_path, monkeypatch):
    """A drive letter that resolves to \\\\host\\share (mapped network drive) is refused too."""
    rec = tmp_path / "mapped.mp4"
    real_resolve = Path.resolve

    def fake_resolve(self, *a, **k):
        if self == rec:
            return Path(r"\\nas-host\share\mapped.mp4")
        return real_resolve(self, *a, **k)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    with pytest.raises(UnsafePathError, match="network"):
        require_local(rec)
    with pytest.raises(ValueError, match="network"):
        find_recordings(rec, EXTS)


def test_req15_local_paths_unaffected(tmp_path):
    folder = tmp_path / "recs"
    folder.mkdir()
    (folder / "a.mp4").write_bytes(b"x")
    (folder / "b.mkv").write_bytes(b"x")
    assert [p.name for p in find_recordings(folder, EXTS)] == ["a.mp4", "b.mkv"]
    assert find_recordings(folder / "a.mp4", EXTS) == [(folder / "a.mp4").resolve()]
    assert require_local(folder / "a.mp4") == (folder / "a.mp4").resolve()
    long_form = Path("\\\\?\\" + str((folder / "a.mp4").resolve()))  # local long-path form
    assert [p.name for p in find_recordings(long_form, EXTS)] == ["a.mp4"]


@pytest.mark.parametrize("p", [UNC_FILE, LONG_UNC_FILE])
def test_req15_ffmpeg_never_given_network_path(p, network_guard, tmp_path):
    with pytest.raises(MediaError, match="network"):
        media_input(Path(p))
    with pytest.raises(MediaError, match="network"):
        probe(Path(p))
    with pytest.raises(LabelError, match="network"):
        read_audio_segment(Path(p), 0, 0.0, 1.0)
    assert network_guard == []


def _write_candidates(labels: Path, stem: str, recording: str) -> Path:
    import json

    d = labels / stem
    d.mkdir(parents=True)
    path = d / "candidates.json"
    path.write_text(json.dumps({
        "recording": recording, "recording_size": 1, "duration": 60.0, "score_tracks": [1, 2],
        "created": "2026-12-20", "clips": [{"set": "main", "rank": 1, "filename": "01_00-00-30.mp4",
                                            "start": 20.0, "end": 40.0, "peak_time": 30.0, "score": 0.9}],
    }), encoding="utf-8")
    return path


@pytest.mark.parametrize("rec", [UNC_FILE, LONG_UNC_FILE, SLASH_UNC_FILE])
def test_req15_candidate_list_with_network_recording_not_loaded(tmp_path, network_guard, rec):
    labels = tmp_path / "labels"
    path = _write_candidates(labels, "session", rec)
    before = sorted(p.name for p in labels.rglob("*"))
    with pytest.raises(LabelError, match="network"):
        load_candidates(labels, "session", EXTS)
    assert network_guard == []
    assert sorted(p.name for p in labels.rglob("*")) == before  # nothing written from it
    assert path.is_file()


def test_req15_candidate_list_with_local_recording_still_loads(tmp_path):
    labels = tmp_path / "labels"
    _write_candidates(labels, "session", str(tmp_path / "session.mp4"))
    assert load_candidates(labels, "session", EXTS).recording == tmp_path / "session.mp4"


@needs_ffmpeg
def test_req15_batch_reports_network_recording_and_continues(tmp_path, network_guard, no_model):
    good = make_video(tmp_path / "local.mkv", 4, [burst_expr(1, 2)])
    review, work = tmp_path / "review", tmp_path / "work"
    results = run([Path(UNC_FILE), good], run_cfg(), review, work, dry_run=True, keep_work=False,
                  emit=lambda s: None)
    assert [r.status for r in results] == ["error", "error"]
    assert "network" in results[0].message
    assert "stub" in results[1].message  # the local recording was still processed
    assert network_guard == []
    assert not review.exists()
    assert "2 error(s)" in format_summary(results, True)


# -- REQ-16: unusable recording names skipped ------------------------------------------------

@pytest.mark.parametrize("stem", [".", "..", "session ", "session.", "session. ", "session..", " "])
def test_req16_bad_stems_have_reason(stem):
    assert bad_stem_reason(stem)


@pytest.mark.parametrize("stem", [
    "session", "game 2026.12.01", "a b c", "v1.2 final", ".hidden", "x", " leading space",
])
def test_req16_ordinary_names_unaffected(stem):
    assert bad_stem_reason(stem) == ""


def test_req16_reason_says_why():
    assert "space or dot" in bad_stem_reason("session ")
    assert "space or dot" in bad_stem_reason("session.")
    assert "name" in bad_stem_reason("..")


@needs_ffmpeg
def test_req16_batch_skips_bad_names_and_continues(tmp_path, no_model):
    src = tmp_path / "recs"
    src.mkdir()
    bad_names = ["..mp4", "...mp4", "trail .mp4", "trail..mp4"]  # stems ".", "..", "trail ", "trail."
    created = []
    for name in bad_names:
        try:
            (src / name).write_bytes(b"x")
            created.append(name)
        except OSError:
            pass
    make_video(src / "mid. dot name.mp4", 4, [burst_expr(1, 2)])
    recs = find_recordings(src, EXTS)
    assert "mid. dot name.mp4" in [r.name for r in recs]
    review, work = tmp_path / "review", tmp_path / "work"
    before_tmp = sorted(p.name for p in tmp_path.iterdir())
    # also pass names directly, in case Windows would not create some of them on disk
    extra = [src / n for n in bad_names if n not in created]
    results = {r.recording.name: r for r in run(recs + extra, run_cfg(), review, work,
                                                  dry_run=False, keep_work=False, emit=lambda s: None)}
    for name in bad_names:
        assert results[name].status == "skipped", name
        assert results[name].message and ("name" in results[name].message)
    good = results["mid. dot name.mp4"]
    assert good.status == "error" and "stub" in good.message  # processed, not skipped
    assert sorted(p.name for p in tmp_path.iterdir()) == before_tmp  # no review/work folder made
    assert not review.exists()
    assert not work.exists() or not any(work.iterdir())
    summary = format_summary(list(results.values()), False)
    assert "[SKIPPED]" in summary and "4 skipped" in summary


def test_req16_score_recording_guard_before_any_work(tmp_path, monkeypatch):
    import autoclip.pipeline as pipeline

    def no_probe(p):
        raise AssertionError("probe must not run for a bad name")

    monkeypatch.setattr(pipeline, "probe", no_probe)
    work = tmp_path / "work"
    for name in ("trail..mp4", "trail .mp4", "..mp4", "...mp4"):
        with pytest.raises(ValueError, match="rename"):
            score_recording(tmp_path / name, run_cfg(), lambda: None, work, False, True)
    assert not work.exists()


# -- REQ-18: cloud-synced folder warning -------------------------------------------------------

@pytest.mark.parametrize("p", [
    r"C:\Users\u\OneDrive\Videos\session.mp4",
    r"C:\Users\u\OneDrive - Contoso Ltd\clips",
    r"C:\Users\u\onedrive\x",
    r"G:\My Drive\recordings",
    r"C:\Users\u\Google Drive\recordings",
    r"C:\Users\u\GoogleDrive\recordings",
    r"C:\Users\u\Dropbox\AutoClip",
    r"C:\Users\u\DROPBOX\AutoClip",
    r"C:\Users\u\Dropbox (Personal)\AutoClip",
])
def test_req18_cloud_folders_detected(p):
    assert cloud_sync_folder(Path(p), env={})


@pytest.mark.parametrize("var", ["OneDrive", "OneDriveConsumer"])
def test_req18_onedrive_env_locations_detected(var):
    env = {var: r"E:\Sync\Personal"}  # folder name alone would not match
    assert cloud_sync_folder(Path(r"E:\Sync\Personal\clips"), env=env)
    assert cloud_sync_folder(Path(r"E:\Sync\Personal"), env=env)
    assert cloud_sync_folder(Path(r"e:\sync\personal\clips"), env=env)  # case-insensitive
    assert cloud_sync_folder(Path(r"E:\Sync\PersonalOther\clips"), env=env) is None
    assert cloud_sync_folder(Path(r"E:\Sync\Personal\clips"), env={}) is None


@pytest.mark.parametrize("p", [
    r"D:\Videos\Review", r"C:\Users\u\Documents\GitHub\AutoClip", r"C:\Users\u\Videos",
    r"D:\Dropboxes-archive\x", r"D:\my drivers\x",
])
def test_req18_ordinary_folders_not_flagged(p):
    assert cloud_sync_folder(Path(p), env={}) is None


def test_req18_no_warning_when_nothing_is_cloud_synced(tmp_path, no_cloud_env):
    assert cloud_warnings(roles(tmp_path / "repo", tmp_path / "review", tmp_path / "in")) == []


def roles(repo: Path, review: Path, inp: Path) -> dict[str, Path]:
    """The three startup locations, keyed by the role labels cli.main/gui use."""
    return {"auto-clipper folder": repo, "review folder": review, "input": inp}


def test_req18_only_the_triggering_location_is_warned(tmp_path, no_cloud_env):
    repo, review, inp = tmp_path / "repo", tmp_path / "Dropbox" / "review", tmp_path / "in"
    warnings = cloud_warnings(roles(repo, review, inp))
    assert len(warnings) == 1 and str(review) in warnings[0]
    assert warnings[0].startswith("review folder")  # names which location triggered it
    warnings = cloud_warnings(roles(tmp_path / "OneDrive" / "repo", tmp_path / "r", tmp_path / "Google Drive" / "in"))
    assert len(warnings) == 2
    assert warnings[0].startswith("auto-clipper folder") and str(tmp_path / "OneDrive" / "repo") in warnings[0]
    assert warnings[1].startswith("input") and str(tmp_path / "Google Drive" / "in") in warnings[1]


def test_req18_env_onedrive_used_by_warning(tmp_path, monkeypatch, no_cloud_env):
    monkeypatch.setenv("OneDriveConsumer", str(tmp_path / "Sync"))
    warnings = cloud_warnings({"review folder": tmp_path / "Sync" / "clips"})
    assert len(warnings) == 1 and warnings[0].startswith("review folder")


def test_req18_check_makes_no_network_call_and_reads_no_files(tmp_path, monkeypatch, no_cloud_env):
    import builtins
    import io

    def blocked(*a, **k):
        raise AssertionError("cloud check must not open files or sockets")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(builtins, "open", blocked)
    monkeypatch.setattr(io, "open", blocked)
    monkeypatch.setattr(Path, "open", blocked)
    monkeypatch.setattr(Path, "read_text", blocked)
    monkeypatch.setattr(Path, "read_bytes", blocked)
    monkeypatch.setenv("OneDrive", str(tmp_path / "od"))
    paths = {"auto-clipper folder": tmp_path / "od" / "x", "review folder": tmp_path / "Dropbox" / "y",
             "input": tmp_path / "plain", "input 2": Path(UNC_FILE)}
    assert len(cloud_warnings(paths)) == 2


@pytest.mark.parametrize("where", ["repo", "data", "models", "review", "input"])
def test_req18_main_warns_and_continues(tmp_path, monkeypatch, caplog, no_cloud_env, where):
    """One warning, labeled with the location that triggered it. data/ and models/ are
    monkeypatched to folders that resolve into a cloud folder (review round 2)."""
    def loc(name: str, cloud_name: str, sub: str) -> Path:
        return tmp_path / (cloud_name if where == name else "plain") / sub

    repo = loc("repo", "Dropbox", "autoclip")
    data = loc("data", "Dropbox", "data")
    models = loc("models", "OneDrive", "models")
    review = loc("review", "OneDrive", "review")
    inp = loc("input", "Google Drive", "recordings")
    inp.mkdir(parents=True)
    monkeypatch.setattr(cli, "REPO_ROOT", repo)
    monkeypatch.setattr(cli, "DATA_DIR", data)
    monkeypatch.setattr(cli, "MODELS_DIR", models)
    monkeypatch.setattr(cli, "load_config", lambda: make_config(review_dir=str(review)))
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        code = cli.main([str(inp)])
    assert code == 0  # a warning, not a refusal (empty input folder: nothing to do)
    cloud = [r.getMessage() for r in caplog.records if "cloud-synced" in r.getMessage()]
    assert len(cloud) == 1
    expected = {"repo": repo, "data": data, "models": models, "review": review, "input": inp}[where]
    label = {"repo": "auto-clipper folder", "data": "data folder", "models": "models folder",
             "review": "review folder", "input": "input"}[where]
    assert str(expected.resolve() if where in ("data", "models") else expected) in cloud[0]
    assert cloud[0].startswith(label)  # names which location triggered it


def test_req18_main_warns_when_data_folder_resolves_into_cloud(tmp_path, monkeypatch, caplog, no_cloud_env):
    """data/ itself has an ordinary name, but resolves (here: a junction) into a Dropbox folder."""
    _winapi = pytest.importorskip("_winapi")
    if not hasattr(_winapi, "CreateJunction"):
        pytest.skip("directory junctions not available")
    target = tmp_path / "Dropbox" / "autoclip-data"
    target.mkdir(parents=True)
    link = tmp_path / "repo" / "data"
    link.parent.mkdir()
    _winapi.CreateJunction(str(target), str(link))
    inp = tmp_path / "recordings"
    inp.mkdir()
    try:
        monkeypatch.setattr(cli, "REPO_ROOT", tmp_path / "repo")
        monkeypatch.setattr(cli, "DATA_DIR", link)
        monkeypatch.setattr(cli, "MODELS_DIR", tmp_path / "repo" / "models")
        monkeypatch.setattr(cli, "load_config", lambda: make_config(review_dir=str(tmp_path / "review")))
        with caplog.at_level(logging.WARNING, logger="autoclip"):
            assert cli.main([str(inp)]) == 0
    finally:
        os.rmdir(link)  # removes the junction only
    cloud = [r.getMessage() for r in caplog.records if "cloud-synced" in r.getMessage()]
    assert len(cloud) == 1 and cloud[0].startswith("data folder") and "Dropbox" in cloud[0]


def test_req18_main_no_warning_when_clean(tmp_path, monkeypatch, caplog, no_cloud_env):
    inp = tmp_path / "recordings"
    inp.mkdir()
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path / "autoclip")
    monkeypatch.setattr(cli, "DATA_DIR", tmp_path / "autoclip" / "data")
    monkeypatch.setattr(cli, "MODELS_DIR", tmp_path / "autoclip" / "models")
    monkeypatch.setattr(cli, "load_config", lambda: make_config(review_dir=str(tmp_path / "review")))
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        assert cli.main([str(inp)]) == 0
    assert not [r for r in caplog.records if "cloud-synced" in r.getMessage()]


# -- review round 2 ------------------------------------------------------------------------------

@pytest.mark.parametrize("p", [UNC_DIR, LONG_UNC_DIR, SLASH_UNC_FILE, r"\??\UNC\h\s\review",
                               "\\\\?\\Volume{12345678-1234-1234-1234-123456789abc}\\review"])
def test_req14_req15_network_review_dir_refused_without_touching(p, network_guard):
    with pytest.raises(ValueError, match="review folder"):
        check_review_dir(Path(p))
    assert network_guard == []


def test_req14_req15_review_dir_resolving_to_share_refused(tmp_path, monkeypatch):
    """A mapped network drive (D:\\... that resolves to \\\\host\\share) is refused too."""
    review = tmp_path / "mapped review"
    real_resolve = Path.resolve

    def fake_resolve(self, *a, **k):
        if self == review:
            return Path(r"\\nas-host\share\review")
        return real_resolve(self, *a, **k)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    with pytest.raises(ValueError, match="network"):
        check_review_dir(review)


def test_req14_req15_main_refuses_network_out(tmp_path, monkeypatch, capsys, network_guard, no_cloud_env):
    code = _main(monkeypatch, tmp_path, ["--out", UNC_DIR], str(tmp_path / "ok"))
    assert code == 2
    err = capsys.readouterr().err
    assert "review folder" in err and "Traceback" not in err
    assert network_guard == []


@pytest.mark.parametrize("stem", [
    "CON", "con", "Prn", "aux", "NUL", "nul.backup", "NUL.part.2", "com1", "COM9", "COM0", "lpt1",
    "LPT9", "LPT0", "Aux.session",
])
def test_req16_windows_device_names_refused(stem):
    assert "device" in bad_stem_reason(stem)


@pytest.mark.parametrize("stem", [
    "CONsole", "aux_cam", "console.log", "nullify", "COM10", "LPT", "COM", "my con", "prn-scan",
    "session.nul",
])
def test_req16_names_like_device_names_allowed(stem):
    assert bad_stem_reason(stem) == ""


def test_req16_device_named_recording_skipped_in_batch(tmp_path, no_model):
    """Device names are never created on disk here (Windows would open the device)."""
    review, work = tmp_path / "review", tmp_path / "work"
    recs = [tmp_path / "NUL.mp4", tmp_path / "con.backup.mkv", tmp_path / "COM1.mp4"]
    results = run(recs, run_cfg(), review, work, dry_run=False, keep_work=False, emit=lambda s: None)
    assert [r.status for r in results] == ["skipped"] * 3
    assert all("device" in r.message for r in results)
    assert not review.exists() and not work.exists()


# -- REQ-14 in the Label window (no Tk window: bare LabelWindow, stubbed messagebox) --------------

def _bare_label_window(tmp_path, get_review_dir):
    from autoclip.label_gui import LabelWindow

    labels = tmp_path / "labels"
    _write_candidates(labels, "session", str(tmp_path / "session.mp4"))
    cands = load_candidates(labels, "session", EXTS)
    w = LabelWindow.__new__(LabelWindow)  # skip the tkinter UI setup
    w.cands = cands
    w.store = {c.key: "clip" for c in cands.clips}  # .get(key) like LabelStore
    w.get_review_dir = get_review_dir
    w.recut_lock = __import__("threading").Lock()
    w.win = None

    class NoTk:
        def __getattr__(self, name):
            raise AssertionError(f"no dialog may open after a refused review folder ({name})")

    w.tk = NoTk()
    w.current = lambda: cands.clips[0]
    return w


@pytest.fixture
def messages(monkeypatch):
    from tkinter import messagebox

    shown = []
    for kind in ("showerror", "showinfo", "showwarning"):
        monkeypatch.setattr(messagebox, kind, lambda title, text, _k=kind, **kw: shown.append((_k, text)))
    return shown


@pytest.mark.parametrize("review", ["relative review", UNC_DIR, "REPO"])
def test_req14_label_window_recut_refuses_bad_review_dir(tmp_path, messages, network_guard, review):
    if review == "REPO":
        review = str(REPO_ROOT / "clips")
    w = _bare_label_window(tmp_path, lambda: check_review_dir(Path(review)))
    w.ask_recut()  # returns after the error, no dialog (NoTk would raise)
    assert len(messages) == 1 and messages[0][0] == "showerror"
    assert "review folder" in messages[0][1]
    assert network_guard == []


@pytest.mark.parametrize("review", ["relative review", UNC_DIR])
def test_req14_label_window_open_clip_refuses_bad_review_dir(tmp_path, messages, network_guard, monkeypatch, review):
    def no_open(*a, **k):
        raise AssertionError("must not open anything")

    monkeypatch.setattr(os, "startfile", no_open, raising=False)
    w = _bare_label_window(tmp_path, lambda: check_review_dir(Path(review)))
    w.open_clip()
    assert len(messages) == 1 and messages[0][0] == "showerror" and "review folder" in messages[0][1]
    assert network_guard == []
