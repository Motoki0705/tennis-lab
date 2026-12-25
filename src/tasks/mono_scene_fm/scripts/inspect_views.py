"""Write the movies and the 3D of the three-camera clips for a person to judge (CPU).

``multiview.inspection_files`` describes the output. With ``--other`` the movies compare
the detections of two versions of the observations instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.utils.paths import PROJECT_ROOT

from ..multiview.inputs import MeijiInputs
from ..multiview.inspect_meiji3 import Versions
from ..multiview.inspection_files import Writer, write_set
from ..multiview.people import Videos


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
    parser.add_argument("--bodies", type=Path, help="the output of placement")
    parser.add_argument("--checkpoints", type=Path, default=PROJECT_ROOT / "ckpt")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--clips", nargs="*", help="default: all")
    parser.add_argument(
        "--rewrite", action="store_true", help="the data again, but no finished movie"
    )
    parser.add_argument("--jobs", type=int, default=1, help="clips at the same time")
    args = parser.parse_args()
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
        args.bodies,
    )
    writer = Writer(
        versions,
        args.output,
        args.checkpoints if args.bodies else None,
        args.plain,
        limit=3_000_000,
        quality=25,
    )
    write_set(
        writer, args.clips or versions.names, rewrite=args.rewrite, jobs=args.jobs
    )


if __name__ == "__main__":
    main()
