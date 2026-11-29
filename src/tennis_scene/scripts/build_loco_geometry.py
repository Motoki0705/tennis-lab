"""Build fixed Meiji LOCO geometry from pinned court and player-only ancestors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.tennis_scene.evaluation.ball3d.loco_geometry import (
    SCHEMA,
    GeometryInventory,
    build_geometry_inventory,
)
from src.tennis_scene.evaluation.ball3d.loco_reference import load_meiji_benchmark
from src.tennis_scene.evaluation.ball3d.storage import save_typed
from src.tennis_scene.pipeline.video_court.diagnostics import (
    DriftReference,
    load_video_drift,
)
from src.tennis_scene.pipeline.video_court.store import VideoCourtStore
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
    name="tennis_scene.ball_loco_geometry",
    fields=(
        BoundaryPathField(
            "benchmark",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
        ),
        BoundaryPathField(
            "archived_clips",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "court_store",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "drift_store",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
        ),
    ),
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("benchmark", "archived-clips", "court-store", "drift-store", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("benchmark-sha256", "court-sha256", "drift-sha256"):
        parser.add_argument(f"--{flag}", required=True)
    args = parser.parse_args(argv)
    benchmark_path = args.benchmark.expanduser().resolve()
    output_argument = args.output.expanduser().absolute()
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=benchmark_path.parent,
        checkpoint_root=PROJECT_ROOT,
        artifact_root=PROJECT_ROOT,
        output_root=output_argument.resolve(),
        cache_root=PROJECT_ROOT,
        external_asset_root=PROJECT_ROOT,
    )
    paths = PATH_BOUNDARY.validate(
        {
            "benchmark": benchmark_path,
            "archived_clips": args.archived_clips.expanduser().absolute(),
            "court_store": args.court_store.expanduser().absolute(),
            "drift_store": args.drift_store.expanduser().absolute(),
            "output": output_argument,
        },
        resolver=PathResolver(roots),
        independent_artifact_inputs=True,
    )
    output = paths.declared("output").path
    if output.exists() or output_argument.is_symlink():
        raise FileExistsError(f"LOCO geometry output must be a new directory: {output}")

    benchmark = load_meiji_benchmark(
        paths.declared("benchmark").path, expected_sha256=args.benchmark_sha256
    )
    base = VideoCourtStore(paths.declared("court_store").path).load(args.court_sha256)
    court = load_video_drift(
        base, DriftReference(paths.declared("drift_store").path, args.drift_sha256)
    )
    archived_clips = paths.declared("archived_clips").path
    inventory = build_geometry_inventory(
        benchmark,
        {
            clip: archived_clips / clip.split("/")[-1] / "annotations/tennis_scene"
            for clip in benchmark.splits
        },
        court,
    )
    sha = save_typed(output, inventory, GeometryInventory, schema=SCHEMA)
    print(
        json.dumps(
            {"geometry_inventory_sha256": sha, **inventory.summary()}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
