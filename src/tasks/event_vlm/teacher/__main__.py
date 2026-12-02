"""Run a train-only event teacher campaign or reconcile a published teacher layer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.tasks.event_vlm.inputs import InputSettings
from src.utils.paths import PROJECT_ROOT

from .campaign import run
from .report import verify_release

DEFAULT_SHARED = InputSettings(
    before_s=1.0,
    after_s=1.0,
    sample_fps=(8, 1),
    camera_ids=("cam0", "cam3"),
    size=(640, 360),
)
VERSION = "meiji-v4-teachers-v1"


def project_path(path: str) -> Path:
    root: Path = PROJECT_ROOT
    return (root / Path(path).expanduser()).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("run")
    verify = commands.add_parser("verify")
    for command in (start, verify):
        command.add_argument("--dataset", required=True, type=project_path)
        command.add_argument("--manifest-sha256", required=True)
        command.add_argument("--scope", choices=("pilot", "full"), required=True)
        command.add_argument(
            "--output", type=project_path, default=f"data/event_vlm/{VERSION}"
        )
    start.add_argument(
        "--work", type=project_path, default=f"outputs/event_vlm/{VERSION}"
    )
    start.add_argument(
        "--settings", type=project_path, help="Shared InputSettings JSON"
    )
    start.add_argument("--pilot-size", type=int, default=40)
    start.add_argument("--seed", type=int, default=3142)
    start.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    output = args.output / args.scope
    if args.command == "verify":
        print(json.dumps(verify_release(args.dataset, args.manifest_sha256, output)))
        return
    settings = (
        InputSettings.model_validate_json(args.settings.read_bytes())
        if args.settings
        else DEFAULT_SHARED
    )
    if settings.context != "shared":
        parser.error("The teacher campaign requires shared VLM input settings")
    run(
        args.dataset,
        args.manifest_sha256,
        args.work / args.scope,
        output,
        args.scope,
        args.workers,
        args.seed,
        args.pilot_size,
        settings,
    )


if __name__ == "__main__":
    main()
