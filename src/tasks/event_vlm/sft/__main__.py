"""Build, verify and measure the fixed Event VLM SFT dataset."""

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
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

from . import VERSION
from .measure import measure
from .release import FrozenInputs, Release, assemble, verify
from .web_windows import WebArchive, build_web_windows

_INPUT_ROOT = "data/event_vlm"
_DATASET = f"{_INPUT_ROOT}/{VERSION}"

# The configuration catalog reads these declarations directly from source.
PATH_BOUNDARY = NonHydraPathBoundary(
    name="event_vlm.sft",
    fields=(
        BoundaryPathField(
            "dataset",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "campaign",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "prepared",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "evidence_cache",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "web_windows",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "inputs",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "meiji_raw",
            PathRole.EXTERNAL_ASSET,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "cache",
            PathRole.CACHE,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            required=False,
        ),
        BoundaryPathField(
            "token_output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.FILE,
            required=False,
        ),
    ),
)


def _project_path(value: str) -> Path:
    root: Path = PROJECT_ROOT
    return (root / Path(value).expanduser()).resolve()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    windows = commands.add_parser("web-windows", help="cut the frozen Web JPEG clips")
    for name in ("dataset", "campaign", "prepared", "evidence-cache", "output"):
        windows.add_argument(f"--{name}", required=True, type=_project_path)
    windows.add_argument("--workers", type=int, default=1)
    windows.add_argument("--clip-id")

    build = commands.add_parser("assemble", help="publish the integrated dataset")
    check = commands.add_parser(
        "verify", help="check source membership and media hashes"
    )
    probe = commands.add_parser(
        "measure", help="count tokens with the pinned processors"
    )
    for command in (build, check, probe):
        command.add_argument("--inputs", default=_INPUT_ROOT, type=_project_path)
    for command in (build, check):
        command.add_argument("--campaign", required=True, type=_project_path)

    build.add_argument("--web-windows", required=True, type=_project_path)
    build.add_argument("--web-windows-sha256", required=True)
    build.add_argument("--meiji-raw", required=True, type=_project_path)
    build.add_argument("--output", type=_project_path, default=_DATASET)

    check.add_argument("--dataset", type=_project_path, default=_DATASET)
    check.add_argument("--sha256", required=True)

    probe.add_argument("--dataset", required=True, type=_project_path)
    probe.add_argument("--sha256", required=True)
    probe.add_argument("--cache", required=True, type=_project_path)
    probe.add_argument(
        "--output", dest="token_output", required=True, type=_project_path
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    values = {
        name: value for name, value in vars(args).items() if isinstance(value, Path)
    }
    output = next(
        (values[name] for name in ("output", "token_output") if name in values), None
    )
    input_root = values.get("inputs")
    cache_root = values.get("cache")
    raw_root = values.get("meiji_raw")
    try:
        roots = RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=input_root if input_root is not None else PROJECT_ROOT,
            checkpoint_root=PROJECT_ROOT,
            artifact_root=PROJECT_ROOT,
            output_root=output.parent if output is not None else PROJECT_ROOT,
            cache_root=cache_root if cache_root is not None else PROJECT_ROOT,
            external_asset_root=raw_root if raw_root is not None else PROJECT_ROOT,
        )
        paths = PATH_BOUNDARY.validate(
            values, resolver=PathResolver(roots), independent_artifact_inputs=True
        )
    except PathContractError as exc:
        parser.error(str(exc))

    if args.command == "web-windows":
        archive = WebArchive.load(
            paths.declared("dataset").path,
            paths.declared("campaign").path,
            paths.declared("prepared").path,
            paths.declared("evidence_cache").path,
        )
        build_web_windows(
            archive,
            paths.declared("output").path,
            workers=args.workers,
            clip_id=args.clip_id,
        )
        return

    inputs = paths.declared("inputs").path
    if args.command == "assemble":
        sources = FrozenInputs.load(inputs, paths.declared("campaign").path)
        assemble(
            sources,
            paths.declared("web_windows").path,
            args.web_windows_sha256,
            paths.declared("meiji_raw").path,
            paths.declared("output").path,
        )
    elif args.command == "verify":
        sources = FrozenInputs.load(inputs, paths.declared("campaign").path)
        release = Release.load(paths.declared("dataset").path, inputs, args.sha256)
        print(json.dumps(verify(sources, release, args.sha256), sort_keys=True))
    else:
        destination = paths.declared("token_output").path
        if destination.exists():
            raise FileExistsError(destination)
        release = Release.load(paths.declared("dataset").path, inputs, args.sha256)
        write_json_atomic(destination, measure(release, paths.declared("cache").path))


if __name__ == "__main__":
    main()
