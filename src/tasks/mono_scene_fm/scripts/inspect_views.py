"""Write the movies and the 3D of the three-camera clips for a person to judge (CPU).

The output holds ``index.json``, ``d/<clip>.json`` and ``v/<clip>.mp4``, and with
``--plain`` the same movie without the drawings. Clips in the index are complete and are
kept, so that a stopped run continues. With ``--other`` the movies compare the detections of
two versions of the observations instead.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2

from ..features.inputs import Row
from ..multiview.inputs import MeijiInputs
from ..multiview.inspection import Versions, document, read, shown_views, summary
from ..multiview.people import Videos
from ..visualization.multicamera import render

LIMIT = 3_000_000  # bytes per movie


def compact(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    part.write_text(text)
    part.replace(path)


def export(
    versions: Versions, name: str, output: Path, *, plain: bool, drawn: bool
) -> Row:
    """``drawn``: the movies of this version are complete and stay as they are."""
    clip = read(versions, name)
    views = shown_views(clip)
    movie, raw = f"v/{name}.mp4", f"v/{name}-raw.mp4" if plain else None
    paths = output / movie, output / raw if raw else None
    if not drawn:
        render(name, views, *paths, limit=LIMIT)
    data = f"d/{name}.json"
    compact(document(clip), output / data)
    return dict(
        summary(clip, views),
        video=movie,
        plain=raw,
        data=data,
        version=versions.label,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "videos",
        "inputs",
        "players",
        "observations",
        "ball2d",
        "ball3d",
        "events",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--videos-sha256", required=True)
    parser.add_argument("--other", type=Path, help="a second version to compare")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--clips", nargs="*", help="default: all")
    parser.add_argument(
        "--rewrite", action="store_true", help="the data again, but no finished movie"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    versions = Versions(
        Videos(args.videos, args.videos_sha256),
        MeijiInputs(args.inputs),
        args.players,
        args.observations,
        args.ball2d,
        args.ball3d,
        json.loads((args.events / "events.json").read_bytes()),
        json.loads((args.events / "points.json").read_bytes()),
        args.other,
    )
    index = args.output / "index.json"
    done: dict[str, Row] = (
        {r["id"]: r for r in json.loads(index.read_bytes())} if index.exists() else {}
    )
    if any(r["version"] != versions.label for r in done.values()):
        raise ValueError(f"{args.output} holds another version of the players")
    for name in args.clips or versions.names:
        start = time.monotonic()
        drawn = name in done and (done[name]["plain"] is not None) == args.plain
        if drawn and not args.rewrite:
            continue
        done[name] = export(versions, name, args.output, plain=args.plain, drawn=drawn)
        compact([done[n] for n in sorted(done)], index)
        size = (args.output / done[name]["video"]).stat().st_size
        print(
            f"{name} {done[name]['frames']} frames {time.monotonic() - start:.0f} s"
            f" {size / 1e6:.1f} MB",
            flush=True,
        )


if __name__ == "__main__":
    main()
