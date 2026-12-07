"""Generate a local point outcome review page and its videos."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.tennis_scene.human_annotation.point_outcome_review import build_review
from src.tennis_scene.match_layout import MatchLayout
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
        BoundaryPathField("output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.DIRECTORY),
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-directory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--clip", action="append", default=[])
    args = parser.parse_args()
    match = args.match_directory.expanduser().resolve()
    output = args.output.expanduser().resolve()
    resolver = PathResolver(RuntimePathRoots(
        project_root=PROJECT_ROOT, data_root=match, output_root=output.parent,
        artifact_root=PROJECT_ROOT, checkpoint_root=PROJECT_ROOT,
        cache_root=PROJECT_ROOT, external_asset_root=PROJECT_ROOT,
    ))
    paths = PATH_BOUNDARY.validate({"match_directory": match, "output": output}, resolver=resolver)
    print(build_review(
        MatchLayout(paths.declared("match_directory").path), paths.declared("output").path, tuple(args.clip),
    ))


if __name__ == "__main__":
    main()
