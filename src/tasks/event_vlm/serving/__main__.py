"""Fetch, prepare and verify local event VLM weights."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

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

from .registry import DEFAULT_REGISTRY, Registry
from .weights import fetch_adapter, fingerprint_adapter, prepare_weights

PATH_BOUNDARY = NonHydraPathBoundary(
    name="event_vlm.serving.weights",
    fields=(
        BoundaryPathField(
            "registry",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "rclone_config",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "checkpoint",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "hub_snapshot",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "merged_source",
            PathRole.ARTIFACT,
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
            "prepare_root",
            PathRole.CHECKPOINT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            required=False,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "checkpoint_root",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
    ),
)


def _project_path(value: str) -> Path:
    root: Path = PROJECT_ROOT
    return (root / Path(value).expanduser()).resolve()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fingerprint = commands.add_parser("fingerprint-adapter")
    fingerprint.add_argument("checkpoint", type=_project_path)
    fetch = commands.add_parser("fetch-adapter")
    fetch.add_argument("--rclone-config", type=_project_path, required=True)
    fetch.add_argument("--output", type=_project_path, required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument(
        "--checkpoint-root", dest="prepare_root", type=_project_path, required=True
    )
    prepare.add_argument("--hub-snapshot", type=_project_path)
    prepare.add_argument("--checkpoint", type=_project_path)
    prepare.add_argument("--merged-source", type=_project_path)
    prepare.add_argument("--candidate", action="store_true")
    verify = commands.add_parser("verify")
    verify.add_argument(
        "--checkpoint-root",
        type=_project_path,
        required=True,
        help=(
            "Single root for all registered weights. "
            "For serving, use the E: mirror's ckpt directory."
        ),
    )
    verify.add_argument(
        "--format", choices=("bf16", "lora", "lora-training-base"), default="bf16"
    )
    for cmd in (fetch, prepare, verify):
        cmd.add_argument("--registry", type=_project_path, default=DEFAULT_REGISTRY)
        cmd.add_argument("--model-id", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    values = {
        name: value for name, value in vars(args).items() if isinstance(value, Path)
    }
    checkpoint_root = next(
        (
            values[name]
            for name in ("prepare_root", "checkpoint_root")
            if name in values
        ),
        PROJECT_ROOT,
    )
    output = values.get("output")
    try:
        roots = RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=PROJECT_ROOT,
            checkpoint_root=checkpoint_root,
            artifact_root=PROJECT_ROOT,
            output_root=output.parent if output is not None else PROJECT_ROOT,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
        paths = PATH_BOUNDARY.validate(
            values, resolver=PathResolver(roots), independent_artifact_inputs=True
        )
        if args.command == "fingerprint-adapter":
            digest, artifact = fingerprint_adapter(paths.declared("checkpoint").path)
            result = {"checkpoint_sha256": digest, "adapter": asdict(artifact)}
        else:
            registry = Registry.load(paths.declared("registry").path)
            if args.command == "fetch-adapter":
                artifact = fetch_adapter(
                    registry,
                    args.model_id,
                    paths.declared("output").path,
                    rclone_config=paths.declared("rclone_config").path,
                )
                result = asdict(artifact)
            elif args.command == "prepare":
                inputs = {
                    name: paths.declared(name).path
                    for name in ("hub_snapshot", "checkpoint", "merged_source")
                    if name in paths
                }
                artifact = prepare_weights(
                    registry,
                    args.model_id,
                    paths.declared("prepare_root").path,
                    hub_snapshot=inputs.get("hub_snapshot"),
                    checkpoint=inputs.get("checkpoint"),
                    merged_source=inputs.get("merged_source"),
                    candidate=args.candidate,
                )
                result = {
                    "status": "candidate" if args.candidate else "verified",
                    **asdict(artifact),
                }
            else:
                weights = registry.verify_weights(
                    args.model_id,
                    checkpoint_root=paths.declared("checkpoint_root").path,
                    format=args.format,
                )
                result = asdict(weights)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
