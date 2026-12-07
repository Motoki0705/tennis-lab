"""Replay coverage-r2, generate match event windows, or render their selected frames."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

from src.tasks.event_vlm.context import context_report
from src.tasks.event_vlm.dataset import find_window, generate_dataset
from src.tasks.event_vlm.inputs import InputSettings, derive_input, render_frame_sheets
from src.tasks.event_vlm.schema import Ratio, Size
from src.tasks.event_vlm.sources import MATCH_ROOT, read_match_events
from src.tasks.event_vlm.upstream import replay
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

PATH_BOUNDARY = NonHydraPathBoundary(
    name="event_vlm.inputs",
    fields=(
        BoundaryPathField(
            "match",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "dataset",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "prepared",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "prediction_manifest",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "archived_run",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "checkpoint",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
        ),
        BoundaryPathField(
            "output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            required=False,
        ),
    ),
)


def _rate(value: str) -> Ratio:
    try:
        fps = Fraction(value)
        if fps <= 0:
            raise ValueError(value)
    except (ZeroDivisionError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "Use a positive FPS, e.g. 8 or 60000/1001"
        ) from exc
    return fps.numerator, fps.denominator


def _size(value: str) -> Size:
    try:
        width, height = map(int, value.split("x"))
        if min(width, height) <= 0:
            raise ValueError(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use positive WIDTHxHEIGHT") from exc
    return width, height


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    upstream = commands.add_parser(
        "replay", help="replay the fixed coverage-r2 model on CUDA"
    )
    upstream.add_argument("--prepared", required=True, type=Path)
    upstream.add_argument("--checkpoint", required=True, type=Path)
    upstream.add_argument("--archived-run", required=True, type=Path)
    upstream.add_argument("--output", required=True, type=Path)
    generate = commands.add_parser("generate", help="publish windows from match annotations")
    generate.add_argument("--match", default=MATCH_ROOT, type=Path)
    generate.add_argument("--prediction-manifest", required=True, type=Path)
    generate.add_argument("--prediction-sha256", required=True)
    generate.add_argument("--output", required=True, type=Path)
    generate.add_argument("--workers", type=int, default=1)
    generate.add_argument(
        "--clip-id", action="append", default=[], help="publish a marked pilot only"
    )
    context = commands.add_parser(
        "context", help="measure annotated event spacing and evidence spans"
    )
    context.add_argument("--match", default=MATCH_ROOT, type=Path)
    sheet = commands.add_parser(
        "sheet", help="render the declared VLM input of a train candidate as PNG pages"
    )
    sheet.add_argument("--dataset", required=True, type=Path)
    sheet.add_argument("--manifest-sha256", required=True)
    sheet.add_argument("--candidate-id", required=True)
    sheet.add_argument("--view", action="append", required=True)
    sheet.add_argument("--before-s", required=True, type=float)
    sheet.add_argument("--after-s", required=True, type=float)
    sheet.add_argument("--fps", required=True, type=_rate)
    sheet.add_argument(
        "--size", type=_size, help="resize to WIDTHxHEIGHT; default is native"
    )
    sheet.add_argument("--teacher-only", action="store_true")
    sheet.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    values = {
        name: (PROJECT_ROOT / value.expanduser()).resolve()
        for name, value in vars(args).items()
        if isinstance(value, Path)
    }
    data_root = next(
        values[name] for name in ("match", "dataset", "prepared") if name in values
    )
    checkpoint = values.get("checkpoint")
    output = values.get("output")
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=data_root,
        checkpoint_root=checkpoint.parent if checkpoint is not None else PROJECT_ROOT,
        output_root=output.parent if output is not None else PROJECT_ROOT,
        artifact_root=PROJECT_ROOT,
        cache_root=PROJECT_ROOT,
        external_asset_root=PROJECT_ROOT,
    )
    try:
        paths = PATH_BOUNDARY.validate(
            values,
            resolver=PathResolver(roots),
            independent_artifact_inputs=True,
        )
    except PathContractError as exc:
        parser.error(str(exc))

    if args.command == "context":
        _, clips = read_match_events(paths.declared("match").path, split="train")
        print(
            json.dumps(
                context_report(clips), ensure_ascii=False, sort_keys=True, indent=2
            )
        )
    elif args.command == "generate":
        generate_dataset(
            paths.declared("match").path,
            paths.declared("prediction_manifest").path,
            args.prediction_sha256,
            paths.declared("output").path,
            workers=args.workers,
            clip_ids=args.clip_id,
        )
    elif args.command == "replay":
        replay(
            paths.declared("prepared").path,
            paths.declared("checkpoint").path,
            paths.declared("archived_run").path,
            paths.declared("output").path,
        )
    else:
        dataset = paths.declared("dataset").path
        window = find_window(dataset, args.manifest_sha256, args.candidate_id)
        plan = derive_input(
            window,
            InputSettings(
                before_s=args.before_s,
                after_s=args.after_s,
                sample_fps=args.fps,
                camera_ids=tuple(args.view),
                size=args.size,
                context="teacher_only" if args.teacher_only else "shared",
            ),
        )
        pages = render_frame_sheets(plan, dataset, paths.declared("output").path)
        print(f"{plan.sha256}  input, {len(pages)} pages")


if __name__ == "__main__":
    main()
