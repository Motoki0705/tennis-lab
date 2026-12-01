"""Render prediction-blind multiview evidence and evaluate the V4 hitter rule."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from src.tennis_scene.analytics.hitter_eval.evaluation import (
    EVALUATION_SPLITS,
    evaluate,
)
from src.tennis_scene.analytics.hitter_v4 import V4Benchmark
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
    name="tennis_scene.hitter_evaluation",
    fields=(
        BoundaryPathField(
            "benchmark",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "ground_truth",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
            required=False,
        ),
    ),
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("render", help="render shot panels for visual review")
    render.add_argument("--output", required=True, type=Path)
    render.add_argument("--clip-id", action="append")
    score = commands.add_parser(
        "evaluate", help="evaluate the frozen rule on one split"
    )
    score.add_argument("--ground-truth", required=True, type=Path)
    score.add_argument("--split", choices=EVALUATION_SPLITS, required=True)
    args = parser.parse_args(argv)
    try:
        benchmark_root = args.benchmark.resolve()
        path_arguments = {"benchmark": benchmark_root}
        output_root = PROJECT_ROOT
        if args.command == "render":
            output_root = args.output.resolve()
            if output_root.is_relative_to(benchmark_root):
                raise ValueError("Audit output must be outside the frozen benchmark")
            path_arguments["output"] = output_root
        else:
            path_arguments["ground_truth"] = args.ground_truth.resolve()
        roots = RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=PROJECT_ROOT,
            checkpoint_root=PROJECT_ROOT,
            artifact_root=PROJECT_ROOT,
            output_root=output_root,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
        paths = PATH_BOUNDARY.validate(
            path_arguments,
            resolver=PathResolver(roots),
            independent_artifact_inputs=True,
        )
        benchmark = V4Benchmark.load(
            paths.declared("benchmark").path, args.manifest_sha256
        )
        if args.command == "render":
            from src.tennis_scene.analytics.hitter_audit import render_audit

            clip_ids = args.clip_id or [
                clip.clip_id
                for clip in benchmark.clips.values()
                if clip.split in EVALUATION_SPLITS
            ]
            render_audit(benchmark, paths.declared("output").path, clip_ids)
        else:
            print(
                json.dumps(
                    evaluate(
                        benchmark, paths.declared("ground_truth").path, args.split
                    ),
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"hitter_eval: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
