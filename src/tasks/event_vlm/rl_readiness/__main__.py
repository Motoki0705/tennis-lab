"""Command-line entry point for fixed val generation."""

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

from .generation import generate
from .profile import DEFAULT_SEED

PATH_BOUNDARY = NonHydraPathBoundary(
    name="event_vlm.rl_readiness",
    fields=(
        BoundaryPathField(
            "dataset",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "inputs_root",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "db_qa_jsonl",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "db_qa_bundle",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "cache",
            PathRole.CACHE,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "checkpoint",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.DIRECTORY
        ),
    ),
)


def _project_path(value: str) -> Path:
    root: Path = PROJECT_ROOT
    return (root / Path(value).expanduser()).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generation = commands.add_parser("generate", help="generate fixed val completions")
    generation.add_argument("--dataset", type=_project_path, required=True)
    generation.add_argument(
        "--inputs", dest="inputs_root", type=_project_path, required=True
    )
    generation.add_argument("--db-qa-jsonl", type=_project_path, required=True)
    generation.add_argument("--db-qa-bundle", type=_project_path, required=True)
    generation.add_argument("--cache", type=_project_path, required=True)
    generation.add_argument("--checkpoint", type=_project_path)
    generation.add_argument("--expected-model-files-sha256")
    generation.add_argument("--split", choices=("val",), default="val")
    generation.add_argument(
        "--subset", choices=("full", "pilot", "smoke"), default="full"
    )
    generation.add_argument("--seed", type=int, default=DEFAULT_SEED)
    generation.add_argument("--output", type=_project_path, required=True)
    args = vars(parser.parse_args(argv))
    values = {name: value for name, value in args.items() if isinstance(value, Path)}
    try:
        roots = RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=values["inputs_root"],
            artifact_root=PROJECT_ROOT,
            checkpoint_root=values.get("checkpoint", PROJECT_ROOT),
            output_root=values["output"].parent,
            cache_root=values["cache"],
            external_asset_root=PROJECT_ROOT,
        )
        paths = PATH_BOUNDARY.validate(
            values, resolver=PathResolver(roots), independent_artifact_inputs=True
        )
    except PathContractError as error:
        parser.error(str(error))
    args.update({name: paths.declared(name).path for name in paths})
    del args["command"]
    print(json.dumps(generate(**args), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
