"""Serve a local point outcome review for a published match."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.tennis_scene.match_manifest import read_match_inventory, register_point_review
from src.tennis_scene.point_outcome_review.server import (
    DEFAULT_REVIEW_PORT,
    add_review_port_argument,
    serve_review,
)
from src.tennis_scene.point_outcomes import read_match_point_outcomes
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.paths import PROJECT_ROOT

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.point_outcome_review",
    fields=(
        BoundaryPathField(
            "match_directory", PathRole.DATA, PathDirection.INPUT, PathKind.DIRECTORY,
            must_exist=True, allow_role_root=True,
        ),
    ),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-directory", required=True, type=Path)
    parser.add_argument("--clip", action="append", default=[])
    add_review_port_argument(parser)
    args = parser.parse_args()
    match = args.match_directory.expanduser().resolve()
    resolver = PathResolver(RuntimePathRoots(
        project_root=PROJECT_ROOT, data_root=match, output_root=PROJECT_ROOT,
        artifact_root=PROJECT_ROOT, checkpoint_root=PROJECT_ROOT,
        cache_root=PROJECT_ROOT, external_asset_root=PROJECT_ROOT,
    ))
    try:
        paths = PATH_BOUNDARY.validate({"match_directory": match}, resolver=resolver)
        inventory = read_match_inventory(paths.declared("match_directory").path)
        layout = inventory.layout
        outcome = read_match_point_outcomes(layout, allow_missing_review=True)
        serve_review(
            layout, outcome, tuple(args.clip) or layout.clip_names(),
            port=DEFAULT_REVIEW_PORT if args.review_port is None else args.review_port,
        )
        register_point_review(inventory)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
