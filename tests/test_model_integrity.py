"""REQ-19: YAMNet model files are integrity-checked (SHA-256 manifest).

Synthetic stand-in files in tmp_path only: never models/, never the real model download.
tensorflow / tensorflow_hub are replaced by fakes so nothing is imported or fetched."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import socket
import subprocess
import sys
import types
from pathlib import Path

import pytest

from autoclip import score
from autoclip.paths import MODELS_DIR, REPO_ROOT, UnsafePathError, is_within
from autoclip.score import (
    IGNORED_TFHUB_ENV, YAMNET_HANDLE, ModelIntegrityError, hash_tree, load_yamnet, verify_model_cache,
    write_model_manifest,
)

CLASS_MAP = "index,mid,display_name\n0,/m/1,Speech\n1,/m/2,Laughter\n"


@pytest.fixture
def models(tmp_path, monkeypatch) -> Path:
    """A stand-in models/ folder: manifests may only be written inside it."""
    m = tmp_path / "models"
    m.mkdir()
    monkeypatch.setattr(score, "MODELS_DIR", m)
    return m


def fill_cache(cache: Path) -> None:
    """Synthetic files shaped like a TF Hub cache entry (no real model content)."""
    d = cache / "abc123"
    (d / "variables").mkdir(parents=True)
    (d / "assets").mkdir()
    (d / "saved_model.pb").write_bytes(bytes(range(256)) * 10)
    (d / "variables" / "variables.data-00000-of-00001").write_bytes(b"\x01\x02" * 5000)
    (d / "variables" / "variables.index").write_bytes(b"index")
    (d / "assets" / "yamnet_class_map.csv").write_text(CLASS_MAP, encoding="utf-8")
    (cache / "abc123.descriptor.txt").write_text("Module: https://tfhub.dev/google/yamnet/1\n", encoding="utf-8")


@pytest.fixture
def cache(models) -> Path:
    c = models / "tfhub"
    fill_cache(c)
    return c


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# -- hashing / manifest -----------------------------------------------------------------------

def test_req19_hash_tree_sha256_of_every_file(cache):
    tree = hash_tree(cache)
    files = [p for p in cache.rglob("*") if p.is_file()]
    assert len(tree) == len(files) == 5
    for p in files:
        assert tree[p.relative_to(cache).as_posix()] == sha(p)
    assert "abc123/variables/variables.index" in tree  # relative POSIX keys


def test_req19_manifest_recorded_inside_models(cache, models):
    manifest = models / "yamnet-manifest.json"
    write_model_manifest(cache, manifest)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["files"] == hash_tree(cache)
    assert data["handle"] == YAMNET_HANDLE
    verify_model_cache(cache, manifest)  # matches right after recording


def test_req19_manifest_never_written_outside_models(cache, tmp_path, models):
    with pytest.raises(UnsafePathError):
        write_model_manifest(cache, tmp_path / "elsewhere.json")
    assert not (tmp_path / "elsewhere.json").exists()


def test_req19_default_manifest_location_is_models_and_gitignored():
    assert is_within(score.YAMNET_MANIFEST, MODELS_DIR)
    if shutil.which("git"):
        rel = score.YAMNET_MANIFEST.relative_to(REPO_ROOT).as_posix()
        ignored = subprocess.run(["git", "check-ignore", "-q", "--no-index", rel], cwd=REPO_ROOT,
                                 capture_output=True)
        assert ignored.returncode == 0


def test_req19_empty_download_refused(models):
    empty = models / "tfhub"
    empty.mkdir()
    with pytest.raises(ModelIntegrityError):
        write_model_manifest(empty, models / "m.json")


# -- verification failures ----------------------------------------------------------------------

@pytest.fixture
def recorded(cache, models) -> Path:
    m = models / "yamnet-manifest.json"
    write_model_manifest(cache, m)
    return m


def assert_redo_message(e: pytest.ExceptionInfo, cache: Path) -> None:
    msg = str(e.value)
    assert "delete" in msg and str(cache) in msg and "download" in msg


def test_req19_changed_file_refused(cache, recorded):
    f = cache / "abc123" / "saved_model.pb"
    data = bytearray(f.read_bytes())
    data[100] ^= 0xFF
    f.write_bytes(bytes(data))
    with pytest.raises(ModelIntegrityError, match="match") as e:
        verify_model_cache(cache, recorded)
    assert_redo_message(e, cache)


def test_req19_same_size_same_name_different_content_refused(cache, recorded):
    f = cache / "abc123" / "variables" / "variables.index"
    f.write_bytes(b"INDEX")
    with pytest.raises(ModelIntegrityError):
        verify_model_cache(cache, recorded)


def test_req19_missing_listed_file_refused(cache, recorded):
    (cache / "abc123" / "variables" / "variables.index").unlink()
    with pytest.raises(ModelIntegrityError) as e:
        verify_model_cache(cache, recorded)
    assert_redo_message(e, cache)


def test_req19_added_file_refused(cache, recorded):
    (cache / "abc123" / "extra.pb").write_bytes(b"x")
    with pytest.raises(ModelIntegrityError):
        verify_model_cache(cache, recorded)


@pytest.mark.parametrize("content", [
    "{not json", "", "[]", "{}", '{"files": []}', '{"files": {}}', '{"files": null}', '{"files": "x"}',
    '"files"',
])
def test_req19_unreadable_manifest_refused(cache, models, content):
    m = models / "yamnet-manifest.json"
    m.write_text(content, encoding="utf-8")
    with pytest.raises(ModelIntegrityError) as e:
        verify_model_cache(cache, m)
    assert_redo_message(e, cache)


def test_req19_binary_garbage_manifest_refused(cache, models):
    m = models / "yamnet-manifest.json"
    m.write_bytes(b"\xff\xfe\x00\x81garbage")
    with pytest.raises(ModelIntegrityError):
        verify_model_cache(cache, m)


def test_req19_manifest_that_is_a_folder_refused(cache, models):
    m = models / "yamnet-manifest.json"
    m.mkdir()
    with pytest.raises(ModelIntegrityError):
        verify_model_cache(cache, m)


def test_req19_cache_without_manifest_refused_with_redownload_hint(cache, models):
    with pytest.raises(ModelIntegrityError, match="manifest") as e:
        verify_model_cache(cache, models / "yamnet-manifest.json")
    assert_redo_message(e, cache)
    assert not (models / "yamnet-manifest.json").exists()  # never recorded silently


def test_req19_no_command_records_manifest_for_existing_cache():
    """Only load_yamnet's first-download path writes a manifest; no CLI option does."""
    from autoclip.cli import build_parser

    options = {s for a in build_parser()._actions for s in a.option_strings}
    assert not {o for o in options if "manifest" in o or "trust" in o or "model" in o}


# -- load_yamnet with fake tensorflow / tensorflow_hub ---------------------------------------------

class FakeModel:
    def __init__(self, class_map: Path):
        self._class_map = class_map

    def class_map_path(self):
        return types.SimpleNamespace(numpy=lambda: str(self._class_map).encode("utf-8"))


@pytest.fixture
def fake_tf(monkeypatch, models):
    """Fake tensorflow + tensorflow_hub. `calls` records each hub.load with the env it saw;
    on an empty cache the fake 'downloads' synthetic files into it."""
    calls: list[dict] = []
    cache = models / "tfhub"

    def hub_load(handle):
        import os

        calls.append({"handle": handle, **{v: os.environ.get(v) for v in IGNORED_TFHUB_ENV},
                      "TFHUB_CACHE_DIR": os.environ.get("TFHUB_CACHE_DIR")})
        if not (cache.is_dir() and any(cache.iterdir())):
            fill_cache(cache)
        return FakeModel(cache / "abc123" / "assets" / "yamnet_class_map.csv")

    fake_hub = types.ModuleType("tensorflow_hub")
    fake_hub.load = hub_load
    fake_tensorflow = types.ModuleType("tensorflow")
    fake_tensorflow.get_logger = lambda: logging.getLogger("fake-tf")
    monkeypatch.setitem(sys.modules, "tensorflow_hub", fake_hub)
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tensorflow)
    # load_yamnet edits os.environ; monkeypatch restores whatever was there before
    monkeypatch.setenv("TFHUB_CACHE_DIR", "unset-by-test")
    monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", "2")
    for var in IGNORED_TFHUB_ENV:
        monkeypatch.delenv(var, raising=False)
    return calls


def test_req19_load_refuses_cache_without_manifest(cache, models, fake_tf):
    with pytest.raises(ModelIntegrityError):
        load_yamnet(cache, models / "yamnet-manifest.json")
    assert fake_tf == []  # the model was never loaded
    assert not (models / "yamnet-manifest.json").exists()


def test_req19_load_refuses_tampered_cache(cache, recorded, fake_tf):
    (cache / "abc123" / "saved_model.pb").write_bytes(b"swapped")
    with pytest.raises(ModelIntegrityError):
        load_yamnet(cache, recorded)
    assert fake_tf == []


def test_req19_load_refuses_unreadable_manifest(cache, models, fake_tf):
    m = models / "yamnet-manifest.json"
    m.write_text("{broken", encoding="utf-8")
    with pytest.raises(ModelIntegrityError):
        load_yamnet(cache, m)
    assert fake_tf == []


def test_req19_load_verified_cache_offline_and_manifest_unchanged(cache, recorded, fake_tf, monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("no network access expected after the first download")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    before = recorded.read_bytes()
    y = load_yamnet(cache, recorded)
    assert y.class_names == ["Speech", "Laughter"]
    assert len(fake_tf) == 1 and fake_tf[0]["handle"] == YAMNET_HANDLE
    assert recorded.read_bytes() == before  # an existing manifest is never rewritten


def test_req19_first_download_records_manifest(models, fake_tf):
    cache = models / "tfhub"
    m = models / "yamnet-manifest.json"
    assert not cache.exists()
    load_yamnet(cache, m)
    assert len(fake_tf) == 1
    assert fake_tf[0]["TFHUB_CACHE_DIR"] == str(cache)
    assert json.loads(m.read_text(encoding="utf-8"))["files"] == hash_tree(cache)
    verify_model_cache(cache, m)
    load_yamnet(cache, m)  # the next load verifies against it and succeeds
    (cache / "abc123" / "variables" / "variables.index").write_bytes(b"changed")
    with pytest.raises(ModelIntegrityError):
        load_yamnet(cache, m)  # ...and a later change is noticed
    assert len(fake_tf) == 2


def test_req19_first_download_into_empty_existing_folder(models, fake_tf):
    cache = models / "tfhub"
    cache.mkdir()
    m = models / "yamnet-manifest.json"
    load_yamnet(cache, m)
    verify_model_cache(cache, m)


@pytest.mark.parametrize("first_download", [True, False])
def test_req19_weakening_env_overrides_ignored(models, fake_tf, monkeypatch, first_download):
    m = models / "yamnet-manifest.json"
    if not first_download:
        fill_cache(models / "tfhub")
        write_model_manifest(models / "tfhub", m)
    monkeypatch.setenv("TFHUB_DISABLE_CERT_VALIDATION", "true")
    monkeypatch.setenv("TFHUB_MODEL_LOAD_FORMAT", "UNCOMPRESSED")
    load_yamnet(models / "tfhub", m)
    assert fake_tf[0]["TFHUB_DISABLE_CERT_VALIDATION"] is None
    assert fake_tf[0]["TFHUB_MODEL_LOAD_FORMAT"] is None


def test_req19_ignored_env_list_covers_both_overrides():
    assert set(IGNORED_TFHUB_ENV) >= {"TFHUB_DISABLE_CERT_VALIDATION", "TFHUB_MODEL_LOAD_FORMAT"}
