"""Write the movies and the 3D of a post-processed match for a person to judge (CPU).

The output is one set of ``multiview.inspection_files``, without the page.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.utils.paths import PROJECT_ROOT

from ..multiview import match_clips
from ..multiview.inspect_placed import PlacedMatch
from ..multiview.inspection_files import Writer, write_set
from .inspect_match import LIMIT, QUALITY


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    match_clips.add_arguments(parser)
    parser.add_argument("--players", type=Path, required=True)
    parser.add_argument("--bodies", type=Path, required=True, help="placed")
    parser.add_argument("--balls", type=Path, required=True, help="from match_ball")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, default=PROJECT_ROOT / "ckpt")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--limit", type=int, default=LIMIT, help="bytes per movie")
    parser.add_argument("--quality", type=int, default=QUALITY, help="CRF")
    parser.add_argument(
        "--rewrite", action="store_true", help="the data again, but no finished movie"
    )
    parser.add_argument("--jobs", type=int, default=1, help="clips at the same time")
    args = parser.parse_args()
    clips = match_clips.from_arguments(args)
    match = PlacedMatch(clips, args.players, args.bodies, args.balls)
    writer = Writer(
        match, args.output, args.checkpoints, args.plain, args.limit, args.quality
    )
    write_set(writer, args.clip or match.names, rewrite=args.rewrite, jobs=args.jobs)


if __name__ == "__main__":
    main()
