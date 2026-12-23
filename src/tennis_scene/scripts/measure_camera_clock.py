"""Print the camera clock of a published match and its effect on ball and players."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.tennis_scene.evaluation.camera_clock import evaluate_match
from src.tennis_scene.match_layout import MatchLayout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match_directory", type=Path)
    parser.add_argument(
        "--player-clip",
        action="append",
        default=[],
        metavar="CLIP_NAME",
        help="Also rebuild and track the players' 3D joints of this clip",
    )
    args = parser.parse_args(argv)
    match = MatchLayout(args.match_directory.expanduser().resolve(strict=True))
    print(json.dumps(evaluate_match(match, args.player_clip), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
