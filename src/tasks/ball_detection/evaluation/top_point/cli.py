"""Create, score and compare one-point-per-frame ball predictions.

    python -m src.tasks.ball_detection.scripts.evaluate --mode top_point <command> --help
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from src.tasks.ball_detection.configuration import require_external_outputs
from src.tasks.ball_detection.evaluation.top_point import position_prior, scoring
from src.tasks.ball_detection.evaluation.top_point.cases import (
    load_audit,
    load_cases,
    load_strata,
)
from src.tasks.ball_detection.evaluation.top_point.predictions import (
    read_predictions,
    write_predictions,
)
from src.tasks.ball_detection.evaluation.top_point.saved_candidates import (
    SavedCandidates,
)
from src.tennis_scene.analytics.ingest.input_files import FileRef, sha256_value
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.io import write_json_atomic

# argparse requires each command's own paths; the shared boundary lists them all.
PATH_BOUNDARY = NonHydraPathBoundary(
    name="ball_detection.evaluate_top_point",
    fields=(
        BoundaryPathField("dataset", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("timeline", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True),
        BoundaryPathField("evidence", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("videos", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("checkpoint", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("teacher", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("audit", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("predictions", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("baseline", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, many=True, required=False),
        BoundaryPathField("candidate", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, many=True, required=False),
        BoundaryPathField("reference", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, required=False),
        BoundaryPathField("also_missed_by", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
                          must_exist=True, allow_role_root=True, many=True, required=False),
        BoundaryPathField("output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.ANY),
    ),
)
PATHS = tuple(field.name for field in PATH_BOUNDARY.fields)
RUNS = ("baseline", "candidate", "also_missed_by")  # the fields that list several predictions


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, description: str, *paths: str) -> argparse.ArgumentParser:
        child = commands.add_parser(name, help=description, description=description)
        for path in ("dataset", "timeline", *paths, "output"):
            child.add_argument(f"--{path}", type=Path, required=True)
        return child

    command("saved-candidates", "Top saved i935 candidate of every 30 Hz frame", "evidence")
    command("position-prior", "Most frequent training cell of each camera")
    scene = command("scene-detector", "X3D/CSN + DPT inference (CUDA, through the training queue)",
                    "videos", "checkpoint")
    scene.add_argument("--checkpoint-sha256", required=True)
    scene.add_argument("--model", required=True, help="Name recorded in the manifest")
    command("score", "Metrics of one prediction directory", "teacher", "audit", "predictions")
    compare = command("compare", "Paired differences and recovered misses", "teacher")
    for side in ("baseline", "candidate"):
        compare.add_argument(f"--{side}", type=Path, nargs="+", required=True, metavar="DIR",
                             help="Predictions of one detector, one directory per training seed")
    compare.add_argument("--reference", type=Path, help="Prediction whose recovery is subtracted, e.g. the prior")
    compare.add_argument("--also-missed-by", type=Path, nargs="+", metavar="DIR",
                         help="Also report the points that the baseline and all of these detectors miss")
    return parser


def _cell(name: str, entry: dict[str, Any], scale: float = 100) -> str:
    low, high = entry["ci95"] or (None, None)
    value, low, high = ("-" if v is None else f"{v * scale:.1f}" for v in (entry["value"], low, high))
    return f"{name}={value} [{low}, {high}]"


def _line(name: str, row: dict[str, Any]) -> str:
    scales = (("within_64px", 100), ("within_20px", 100), ("median_px", 1), ("p90_px", 1))
    return f"{name} (n={row['points']}): " + ", ".join(
        _cell(metric, row["clip_mean"][metric], scale) for metric, scale in scales
    )


def _comparison_line(name: str, row: dict[str, Any]) -> str:
    cells = [_cell(f"{metric} difference", row["difference"][metric]) for metric in ("within_64px", "within_20px")]
    for label, part in (("", row), ("joint-miss ", row.get("joint_misses"))):
        if part is None:
            continue
        cells.append(_cell(f"{label}recovery", part["recovery"]["clip_mean"]))
        if "recovery_minus_reference" in part:
            cells.append(_cell(f"{label}recovery minus reference", part["recovery_minus_reference"]))
    return f"{name} (n={row['points']}): " + ", ".join(cells)


def main() -> None:
    args = _parser().parse_args()
    declared = {name: value for name in PATHS if (value := getattr(args, name, None)) is not None}
    # Every input has its own read scope, so the shared roots only bound the output.
    root = declared["output"].parent.resolve()
    roots = RuntimePathRoots(
        project_root=root, data_root=root, artifact_root=root, checkpoint_root=root,
        output_root=root, cache_root=root, external_asset_root=root,
    )
    resolved = PATH_BOUNDARY.validate(
        declared, resolver=PathResolver(roots), independent_artifact_inputs=True
    )
    paths = {name: resolved.declared(name).path for name in declared if name not in RUNS}
    output = paths["output"]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if output.exists():
        raise FileExistsError(output)
    inputs = [entry.path for entry in resolved.entries if entry.field.name != "output"]
    require_external_outputs([path for path in inputs if path.is_dir()], output)
    dataset, timeline = paths["dataset"], paths["timeline"]
    cases = load_cases(dataset, timeline, "val")

    if args.command == "saved-candidates":
        saved = SavedCandidates(paths["evidence"])
        write_predictions(output, saved.predict(cases), model="i935", checkpoint=saved.checkpoint,
                          settings=saved.settings)
    elif args.command == "position-prior":
        train = load_cases(dataset, timeline, "train")
        write_predictions(output, position_prior.predict(train, cases), model="position_prior",
                          checkpoint=None, settings=position_prior.describe(train))
    elif args.command == "scene-detector":
        # The scene pipeline is only needed, and only imported, for inference.
        from src.tasks.ball_detection.evaluation.top_point import scene_detector

        checkpoint = FileRef(paths["checkpoint"], sha256_value(args.checkpoint_sha256, "checkpoint"))
        detector, settings = scene_detector.scene_configuration(checkpoint)
        write_predictions(
            output, scene_detector.predict(detector, paths["videos"], cases), model=args.model,
            checkpoint=dict(path=str(checkpoint.path), sha256=checkpoint.sha256), settings=settings,
        )
    elif args.command == "score":
        result = scoring.report(
            read_predictions(paths["predictions"], cases), cases,
            load_strata(paths["teacher"], timeline, cases), load_audit(paths["audit"], cases),
        )
        write_json_atomic(output, result)
        for name, row in (("overall", result["overall"]), *result["groups"].items(), *result["cameras"].items(),
                          ("visual_audit", result["visual_audit"]["overall"])):
            print(_line(name, row))
    else:
        reference = paths.get("reference")
        baseline, candidate, others = (
            [read_predictions(entry.path, cases) for entry in resolved.declared_many(name)]
            if name in declared else [] for name in RUNS
        )
        result = scoring.compare(
            baseline, candidate, cases, load_strata(paths["teacher"], timeline, cases),
            reference=None if reference is None else read_predictions(reference, cases), also_missed_by=others,
        )
        write_json_atomic(output, result)
        for name, row in result["groups"].items():
            print(_comparison_line(name, row))
    print(f"Wrote {output}")
