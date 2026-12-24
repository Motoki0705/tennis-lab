"""Path arguments shared by the two command entry points."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.tasks.ball_detection.configuration import require_external_outputs
from src.utils.configuration import (
    NonHydraPathBoundary,
    PathResolver,
    RuntimePathRoots,
)
from src.utils.configuration.paths import ResolvedBoundaryPaths


def declared_paths(
    boundary: NonHydraPathBoundary, args: argparse.Namespace
) -> tuple[dict[str, Path], PathResolver]:
    """The given paths. Each input has its own read scope, so the roots only bound the output."""
    names = [field.name for field in boundary.fields]
    declared = {name: value for name in names if (value := getattr(args, name, None)) is not None}
    root = declared["output"].parent.resolve()
    roots = RuntimePathRoots(
        project_root=root, data_root=root, artifact_root=root, checkpoint_root=root,
        output_root=root, cache_root=root, external_asset_root=root,
    )
    return declared, PathResolver(roots)


def new_output(resolved: ResolvedBoundaryPaths) -> dict[str, Path]:
    """The validated paths by name; the output is new and outside every input directory."""
    paths = {item.field.name: item.path for item in resolved.entries}
    output = paths["output"]
    if output.exists():
        raise FileExistsError(output)
    require_external_outputs(
        [path for name, path in paths.items() if name != "output" and path.is_dir()], output
    )
    return paths
