"""Prepare, time and export the fine-tuning of X3D/CSN + DPT on match_001 (#4894).

Training itself is ``scripts.train --stage temporal --phase finetune --adapt-to-other-data``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.tasks.ball_detection.data.windows.all_frames import AllFrameWindowConfig
from src.tasks.ball_detection.training.temporal.match_windows import (
    prepare_match_windows,
)
from src.tasks.ball_detection.training.temporal.scene_export import (
    export_scene_checkpoint,
)
from src.tasks.ball_detection.training.temporal.throughput import summarize_updates
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)

# argparse requires each command's own paths; the shared boundary lists them all.
PATH_BOUNDARY = NonHydraPathBoundary(
    name="ball_detection.adapt_to_match",
    fields=(
        BoundaryPathField("dataset", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("timeline", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("run", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.ANY, required=False),
    ),
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, description: str, *paths: str) -> argparse.ArgumentParser:
        child = commands.add_parser(name, help=description, description=description)
        for path in paths:
            child.add_argument(f"--{path}", type=Path, required=True)
        return child

    prepare = command("prepare", "Write the train and val windows with their 30 Hz teachers",
                      "dataset", "timeline", "output")
    prepare.add_argument("--window-length", type=int, required=True)
    summarize = command("summarize", "Speed, input wait, memory and training loss of a run", "run")
    summarize.add_argument("--warmup", type=int, required=True, help="First updates left out of the rates")
    command("export-scene", "Write the last update of a completed run for the scene pipeline", "run", "output")
    return parser


def main() -> None:
    args = _parser().parse_args()
    declared = {
        field.name: value for field in PATH_BOUNDARY.fields
        if (value := getattr(args, field.name, None)) is not None
    }
    # Every input has its own read scope, so the shared roots only bound the output.
    root = declared.get("output", declared.get("run", Path())).parent.resolve()
    roots = RuntimePathRoots(
        project_root=root, data_root=root, artifact_root=root, checkpoint_root=root,
        output_root=root, cache_root=root, external_asset_root=root,
    )
    resolved = PATH_BOUNDARY.validate(
        declared, resolver=PathResolver(roots), independent_artifact_inputs=True
    )
    paths = {name: resolved.declared(name).path for name in declared}
    if args.command == "prepare":
        result: object = prepare_match_windows(
            paths["dataset"], paths["timeline"], paths["output"],
            config=AllFrameWindowConfig(args.window_length),
        )
    elif args.command == "summarize":
        result = summarize_updates(paths["run"], warmup=args.warmup)
    else:
        result = export_scene_checkpoint(paths["run"], paths["output"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
