"""Generate a frozen automatic event stream or evaluate point outcomes."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import get_args

from sqlalchemy.exc import SQLAlchemyError

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.export import export_records, write_csv, write_json
from src.tennis_scene.analytics.geometry import MatchFormat
from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.ingest.score_adapter import (
    ScoredVideo,
    read_scores,
)
from src.tennis_scene.analytics.point_outcome.evaluation import evaluate, infer_mode
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    MatchGroundTruth,
    load_match_ground_truth,
    scored_clip_timeline,
)
from src.tennis_scene.analytics.point_outcome.inputs import (
    auto_event_provenance,
    generate_automatic_rows,
    reconstruction_row,
)
from src.tennis_scene.analytics.point_outcome.rules import RULE_VERSION, InputMode
from src.tennis_scene.analytics.point_outcome.store import persist_predictions
from src.tennis_scene.analytics.point_outcome.stored import (
    evaluate_persisted,
    read_persisted_run,
)
from src.tennis_scene.analytics.profiles import resolve_profile
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import read_match_inventory
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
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

MODES: tuple[InputMode, ...] = get_args(InputMode)
PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.analytics.point_outcome",
    fields=(
        BoundaryPathField(
            "match_directory",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
        ),
        BoundaryPathField(
            "rows_csv",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.FILE,
            required=False,
        ),
    ),
)


def _evaluate(
    args: argparse.Namespace, resolver: PathResolver
) -> None:
    if (args.ingest_run is None) != (args.owner_team is None):
        raise ValueError("--ingest-run and --owner-team must be supplied together")
    if args.rows_csv is not None and args.rows_csv.exists():
        raise FileExistsError(f"CSV destination already exists: {args.rows_csv}")
    release = read_annotated_match(args.match_directory, manifest_sha256=args.manifest_sha256)
    video = read_scores(
        release, args.match_directory, resolver, annotation_sha256=args.annotation_sha256
    )
    gt = None
    if args.scope == "full" or args.terminal_gt_sha256 is not None:
        gt = _match_references(args, video).reference
    profile = resolve_profile(
        dataset_id=release.dataset_id,
        sport_type=video.match.rules.sport,
    )
    scene_rows = {clip.clip_id: reconstruction_row(clip) for clip in release.clips}
    inventory = read_match_inventory(args.match_directory, manifest_sha256=release.manifest_sha256)
    counts = {
        inventory.read_json(inventory.layout.root / clip.provenance["scene_metadata"]["path"])["players_per_side"]
        for clip in release.clips
    }
    if counts == {1}:
        match_format: MatchFormat = "singles"
    elif counts == {2}:
        match_format = "doubles"
    else:
        raise ValueError("The reconstruction must use a consistent match format")
    splits = (
        ("train", "val") if args.scope == "development" else ("train", "val", "test")
    )
    code_commit = source_commit()
    match_point_keys = {clip.annotated_clip.clip_id: clip.match_point_key for clip in video.clips}
    predictions = {
        mode: infer_mode(
            release,
            match_point_keys,
            inventory.layout.root,
            scene_rows,
            splits,
            mode,
            profile,
            match_format,
            code_commit=code_commit,
        )
        for mode in MODES
        if args.mode in ("both", mode)
    }
    report = evaluate(video, predictions, splits, gt)
    scores = report.pop("estimated_scores")
    if args.ingest_run is not None:
        engine = analytics_engine()
        try:
            report["stored"] = persist_predictions(
                engine,
                args.owner_team,
                args.ingest_run,
                video,
                predictions,
                scores,
                splits=splits,
            )
        finally:
            engine.dispose()
    rows = report["rows"]
    for row in rows:
        by_mode = row["predictions"]
        for mode, outcome in by_mode.items():
            prediction = predictions[mode][row["clip_id"]]
            by_mode[mode] = {
                **outcome,
                "input_sha256": prediction.input_sha256,
                "provenance": prediction.provenance,
                "input_events": [asdict(event) for event in prediction.input_events],
            }
    if args.rows_csv is not None:
        with args.rows_csv.open("x", encoding="utf-8", newline="") as stream:
            write_csv(stream, tuple(rows[0]), rows)
    write_json(
        sys.stdout,
        {
            "schema": "tennis_point_outcome_evaluation",
            "version": 1,
            "scope": args.scope,
            "splits": splits,
            "estimator_version": RULE_VERSION,
            "code_commit": code_commit,
            "match_manifest_sha256": release.manifest_sha256,
            "projects_sha256": video.projects_sha256,
            "terminal_gt_sha256": gt.sha256 if gt is not None else None,
            "terminal_gt_protocol": gt.protocol if gt is not None else None,
            **report,
        },
    )


def _match_references(args: argparse.Namespace, video: ScoredVideo) -> MatchGroundTruth:
    reference = load_match_ground_truth(
        MatchLayout(args.match_directory), (scored_clip_timeline(clip) for clip in video.clips),
        release_dataset_id=video.release.dataset_id,
    )
    if args.terminal_gt_sha256 is not None and args.terminal_gt_sha256 != reference.reference.sha256:
        raise ValueError("--terminal-gt-sha256 differs from the composed match outcomes")
    return reference


def _evaluate_stored(args: argparse.Namespace, resolver: PathResolver) -> None:
    """Score the rule points one Auto ingest persisted against the annotated reference."""
    release = read_annotated_match(args.match_directory, manifest_sha256=args.manifest_sha256)
    video = read_scores(
        release, args.match_directory, resolver, annotation_sha256=args.annotation_sha256
    )
    reference = _match_references(args, video)
    gt = reference.reference
    serve_observations, serve_pin = reference.serve_observations, reference.serve_observations_sha256
    engine = analytics_engine()
    try:
        with engine.connect() as connection:
            connection.execution_options(isolation_level="REPEATABLE READ")
            records = export_records(
                connection,
                ingest_run_id=args.ingest_run,
                owner_team_id=args.owner_team,
                include_metric_snapshots=False,
                mode="auto",
            )
    finally:
        engine.dispose()
    run = read_persisted_run(records)
    write_json(
        sys.stdout,
        {
            "schema": "tennis_point_outcome_stored_evaluation",
            "version": 2,
            "code_commit": source_commit(),
            "ingest_run_id": run.ingest_run_id,
            "auto_manifest_sha256": run.manifest_sha256,
            "point_inference": run.point_inference,
            "match_manifest_sha256": release.manifest_sha256,
            "projects_sha256": video.projects_sha256,
            "terminal_gt_sha256": gt.sha256,
            "terminal_gt_protocol": gt.protocol,
            "serve_observations_sha256": serve_pin,
            **evaluate_persisted(run, video, gt, serve_observations=serve_observations),
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    raw = commands.add_parser(
        "auto-events", help="generate raw automatic events from the match"
    )
    run = commands.add_parser(
        "evaluate", help="estimate points and compare score chains"
    )
    stored = commands.add_parser(
        "evaluate-stored",
        help="score the rule points persisted by one Auto ingest on every split",
    )
    for command in (raw, run, stored):
        command.add_argument("--match-directory", required=True, type=Path)
        command.add_argument("--manifest-sha256")
    for command in (run, stored):
        command.add_argument("--annotation-sha256")
        command.add_argument("--terminal-gt-sha256")
    run.add_argument("--scope", choices=("development", "full"), default="development")
    run.add_argument("--mode", choices=(*MODES, "both"), default="both")
    run.add_argument("--rows-csv", type=Path)
    run.add_argument("--ingest-run", type=int)
    run.add_argument("--owner-team", type=int)
    stored.add_argument("--ingest-run", required=True, type=int)
    stored.add_argument("--owner-team", required=True, type=int)
    args = parser.parse_args(argv)
    try:
        values = {
            name: path.expanduser().resolve()
            for name in ("match_directory", "rows_csv")
            if (path := getattr(args, name, None)) is not None
        }
        roots = RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=values["match_directory"].parent,
            artifact_root=PROJECT_ROOT,
            output_root=values["rows_csv"].parent
            if "rows_csv" in values
            else PROJECT_ROOT,
            checkpoint_root=PROJECT_ROOT,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
        resolver = PathResolver(roots)
        paths = PATH_BOUNDARY.validate(values, resolver=resolver)
        for name in values:
            setattr(args, name, paths.declared(name).path)
        if args.command == "auto-events":
            inventory = read_match_inventory(args.match_directory, manifest_sha256=args.manifest_sha256)
            write_json(
                sys.stdout,
                {
                    "schema": "tennis_point_auto_events",
                    "version": 1,
                    "match_manifest_sha256": inventory.manifest_sha256,
                    "code_commit": source_commit(),
                    "provenance": auto_event_provenance(),
                    "clips": list(generate_automatic_rows(inventory)),
                },
            )
        elif args.command == "evaluate-stored":
            _evaluate_stored(args, resolver)
        else:
            _evaluate(args, resolver)
    except (KeyError, OSError, SQLAlchemyError, TypeError, ValueError) as error:
        print(f"point-outcome: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
