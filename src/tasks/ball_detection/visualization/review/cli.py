"""Run the local ball_detection review UI."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.tasks.base.visualization.detection.cli import (
    add_path_arguments,
    resolve_paths,
    serve,
)
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathRole,
)

PATH_BOUNDARY = NonHydraPathBoundary(
    name="ball_detection.review_dataset",
    fields=(
        BoundaryPathField(
            "play_poses",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            required=False,
        ),
        BoundaryPathField(
            "project_root",
            PathRole.PROJECT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "data_root",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "outputs_root",
            PathRole.OUTPUT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "checkpoints_root",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
        ),
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser, task="ball_detection", port=8776)
    parser.add_argument(
        "--play-poses",
        type=Path,
        help="Pose dataset under data-root; review approved clips from its digest-pinned dataset",
    )
    parser.add_argument(
        "--points", action="store_true", help="Edit Web point intervals locally"
    )
    parser.add_argument(
        "--fetch-originals",
        action="store_true",
        help="Enable explicit video-only source restoration in the point editor",
    )
    args = parser.parse_args()
    if args.fetch_originals and not args.points:
        parser.error("--fetch-originals requires --points")
    if args.points and args.play_poses is not None:
        parser.error("--points does not use --play-poses")
    values, resolver = resolve_paths(args, task="ball_detection")
    if args.play_poses is not None:
        values["play_poses"] = args.play_poses
    PATH_BOUNDARY.validate(values, resolver=resolver)
    if args.points:
        import uvicorn

        from src.tasks.ball_detection.visualization.points.app import create_app

        app = create_app(
            values["data_root"] / "ball_detection" / "web",
            values["outputs_root"] / "point-review",
            fetch=args.fetch_originals,
        )
        uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
        return
    serve("ball_detection", "review", port=args.port, values=values)
