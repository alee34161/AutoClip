"""Smoke test: environment, ffmpeg, config, and YAMNet (from the local cache) on synthetic audio.

Usage:  python scripts/check_setup.py
Exit code 0 = all checks passed. Uses synthetic noise only, never real recordings.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'OK' if ok else 'FAIL':4}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def main() -> int:
    from autoclip.paths import REPO_ROOT, TFHUB_CACHE_DIR

    v = sys.version_info
    check("Python 3.11/3.12", (v.major, v.minor) in {(3, 11), (3, 12)}, sys.version.split()[0])
    in_venv = Path(sys.prefix).resolve() == (REPO_ROOT / ".venv").resolve()
    check("running inside .venv", in_venv, sys.prefix)

    for tool in ("ffmpeg", "ffprobe"):
        exe = shutil.which(tool)
        if exe:
            out = subprocess.run([exe, "-hide_banner", "-version"], check=True, capture_output=True, text=True)
            check(f"{tool} on PATH", True, out.stdout.splitlines()[0])
        else:
            check(f"{tool} on PATH", False, "install with `winget install Gyan.FFmpeg`, then restart the terminal")

    from autoclip.config import ConfigError, load_config

    cfg = None
    try:
        cfg = load_config()
        check("config.toml valid", True)
    except ConfigError as e:
        check("config.toml valid", False, str(e))
    if cfg is not None:
        confirmed = cfg.system_track >= 0 and cfg.mic_track >= 0
        print(f"[{'OK' if confirmed else 'NOTE':4}] audio tracks confirmed: "
              + (f"system={cfg.system_track}, mic={cfg.mic_track}" if confirmed
                 else "not yet (run scripts/probe_tracks.py); single-track recordings still work"))

    cached = TFHUB_CACHE_DIR.is_dir() and any(TFHUB_CACHE_DIR.iterdir())
    print(f"[{'OK' if cached else 'NOTE':4}] YAMNet cache in models/tfhub: "
          + ("present" if cached else "empty - first run downloads it once from tfhub.dev"))

    try:
        import numpy as np

        from autoclip.score import frame_count_ok, load_yamnet

        yamnet = load_yamnet()
        check("YAMNet loads", True, f"{len(yamnet.class_names)} classes")
        rng = np.random.default_rng(0)
        wav = (0.1 * rng.standard_normal(3 * 16000)).astype(np.float32)  # 3 s synthetic noise
        import tensorflow as tf

        scores, emb, _spec = yamnet.model(tf.constant(wav))
        n = int(scores.shape[0])
        ok = frame_count_ok(n, wav.size) and tuple(scores.shape) == (n, 521) and tuple(emb.shape) == (n, 1024)
        check("YAMNet output shapes", ok, f"scores {tuple(scores.shape)}, embeddings {tuple(emb.shape)}")
        if cfg is not None:
            try:
                yamnet.indices_for(list(cfg.class_weights))
                check("config class names exist in YAMNet class map", True)
            except Exception as e:
                check("config class names exist in YAMNet class map", False, str(e))
    except Exception as e:
        check("YAMNet loads", False, f"{type(e).__name__}: {e}")

    print()
    if FAILED:
        print(f"{len(FAILED)} check(s) failed: {', '.join(FAILED)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
