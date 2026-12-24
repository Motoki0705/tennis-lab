"""Path arguments and provenance shared by the command entry points."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from src.tasks.ball_detection.checkpoints.provenance import git_commit
from src.tasks.ball_detection.configuration import require_external_outputs
from src.tasks.ball_detection.evaluation.top_point.cases import Pins
from src.utils.configuration import (
    NonHydraPathBoundary,
    PathResolver,
    RuntimePathRoots,
)
from src.utils.configuration.paths import ResolvedBoundaryPaths
from src.utils.paths import PROJECT_ROOT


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


def run_provenance(dataset: Pins) -> dict[str, object]:
    """The inputs, the code and the queue job of a training run."""
    status = subprocess.check_output(
        ["git", "-C", str(PROJECT_ROOT), "status", "--porcelain", "--", "src"], text=True
    )
    return dict(
        dataset_digest=dataset.dataset_digest, timeline_sha256=dataset.timeline_sha256,
        commit=git_commit(), uncommitted_source=bool(status), run_id=os.environ.get("TENNIS_RUN_ID"),
    )
