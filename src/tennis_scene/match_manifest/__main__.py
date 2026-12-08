"""Generate or verify the portable inventory of a reconstructed match."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from src.tennis_scene.match_manifest import (
    generate_match_manifest,
    verify_match_manifest,
)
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
    name="tennis_scene.match_manifest",
    fields=(
        BoundaryPathField(
            "match_directory", PathRole.DATA, PathDirection.INPUT, PathKind.DIRECTORY, must_exist=True,
        ),
    ),
)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "verify"))
    parser.add_argument("match_directory", type=Path)
    args = parser.parse_args(argv)
    directory = args.match_directory.expanduser().absolute()
    resolver = PathResolver(
        RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=directory.resolve().parent,
            checkpoint_root=PROJECT_ROOT,
            artifact_root=PROJECT_ROOT,
            output_root=PROJECT_ROOT,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
    )
    command = generate_match_manifest if args.action == "generate" else verify_match_manifest
    try:
        paths = PATH_BOUNDARY.validate({"match_directory": directory}, resolver=resolver)
        print(json.dumps(command(paths.declared("match_directory").path), sort_keys=True))
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
