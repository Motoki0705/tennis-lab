"""Rebuild or verify the frozen V4 teacher pilot from saved evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathContractError,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.paths import PROJECT_ROOT

from .campaign import run
from .report import verify_release

VERSION = "meiji-v4-teachers-v1"
PATH_BOUNDARY = NonHydraPathBoundary(
    name="event_vlm.teacher",
    fields=(
        BoundaryPathField(
            "dataset",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "release",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "output",
            PathRole.ARTIFACT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            required=False,
        ),
        BoundaryPathField(
            "work",
            PathRole.OUTPUT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
        ),
    ),
)


def project_path(path: str) -> Path:
    root: Path = PROJECT_ROOT
    return (root / Path(path).expanduser()).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("run", help="rebuild from the saved pilot responses")
    verify = commands.add_parser("verify")
    for command in (start, verify):
        command.add_argument("--dataset", required=True, type=project_path)
        command.add_argument("--manifest-sha256", required=True)
        command.add_argument("--scope", choices=("pilot",), required=True)
        command.add_argument(
            "--output", type=project_path, default=f"data/event_vlm/{VERSION}"
        )
    start.add_argument(
        "--work", type=project_path, default=f"outputs/event_vlm/{VERSION}"
    )
    start.add_argument("--workers", type=int, default=1, help="local replay workers")
    args = parser.parse_args(argv)
    values = {"dataset": args.dataset}
    release = args.output / args.scope
    if args.command == "verify":
        values["release"] = release
    else:
        values.update(output=release, work=args.work / args.scope)
    try:
        roots = RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=args.dataset,
            artifact_root=args.output,
            output_root=args.work if args.command == "run" else PROJECT_ROOT,
            checkpoint_root=PROJECT_ROOT,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
        paths = PATH_BOUNDARY.validate(
            values,
            resolver=PathResolver(roots),
            independent_artifact_inputs=True,
        )
    except PathContractError as exc:
        parser.error(str(exc))
    dataset = paths.declared("dataset").path
    if args.command == "verify":
        print(
            json.dumps(
                verify_release(
                    dataset, args.manifest_sha256, paths.declared("release").path
                )
            )
        )
        return
    run(
        dataset,
        args.manifest_sha256,
        paths.declared("work").path,
        paths.declared("output").path,
        args.workers,
    )


if __name__ == "__main__":
    main()
