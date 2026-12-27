"""Write the movies and the 3D of a match of the standard pipeline to judge (CPU).

The output is ``<site>/<match>``, a set of ``multiview.inspection_files``, and the page
of the site. Clips of the final test are left out.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.utils.paths import PROJECT_ROOT

from ..multiview.inspect_match import Reconstruction
from ..multiview.inspection_files import Writer, write_page, write_set

# Four cameras fill 2560 x 680 pixels. The skeletons stay as clear as at CRF 25.
LIMIT, QUALITY = 2_000_000, 31


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", type=Path, required=True)
    parser.add_argument(
        "--undecided-split",
        metavar="MATCH",
        help="name the match if nobody has decided on its split yet",
    )
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument(
        "--teacher", type=Path, help="FM teacher with the reviewed tosses of the match"
    )
    parser.add_argument("--checkpoints", type=Path, default=PROJECT_ROOT / "ckpt")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--clips", nargs="*", help="match_NNN-clip_NNN, default: all")
    parser.add_argument(
        "--rewrite", action="store_true", help="the data again, but no finished movie"
    )
    parser.add_argument("--jobs", type=int, default=1, help="clips at the same time")
    args = parser.parse_args()
    match = Reconstruction.open(args.match, args.teacher, args.undecided_split)
    output = args.site / match.layout.match_id
    writer = Writer(match, output, args.checkpoints, args.plain, LIMIT, QUALITY)
    write_set(writer, args.clips or match.names, rewrite=args.rewrite, jobs=args.jobs)
    write_page(args.site)


if __name__ == "__main__":
    main()
