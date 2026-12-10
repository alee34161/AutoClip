"""Roadmap step 2: show a recording's audio streams (metadata only, via ffprobe).

Usage:  python scripts/probe_tracks.py <recording>

Nothing is decoded or played. To tell which stream is which, open the recording in a
player that can switch audio tracks (e.g. VLC: Audio > Audio Track) and listen yourself,
then set [tracks] score_tracks in config.toml to the "audio #" values to score.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoclip.extract import MediaError, probe  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    path = Path(argv[0])
    if not path.is_file():
        print(f"error: not a file: {path}")
        return 2
    try:
        info = probe(path)
    except MediaError as e:
        print(f"error: {e}")
        return 1

    h, rem = divmod(int(info.duration), 3600)
    print(f"{path.name}: duration {h}:{rem // 60:02d}:{rem % 60:02d}, {info.size_bytes / 1024**3:.2f} GB")
    print(f"{len(info.audio_streams)} audio stream(s):")
    print(f"  {'audio #':>7}  {'stream #':>8}  {'codec':<8} {'ch':>3} {'rate':>6}  title/handler")
    for a in info.audio_streams:
        print(f"  {a.audio_index:>7}  {a.stream_index:>8}  {a.codec:<8} {a.channels:>3} {a.sample_rate:>6}  {a.title or '-'}")
    if len(info.audio_streams) == 1:
        print("\nSingle audio track: it will be scored alone; [tracks] settings are not needed for it.")
    elif len(info.audio_streams) >= 2:
        print("\nCheck each track by ear (VLC: Audio > Audio Track; track 1 there = audio # 0), "
              "then list the voice-only tracks in config.toml, e.g. score_tracks = [1, 2].")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
