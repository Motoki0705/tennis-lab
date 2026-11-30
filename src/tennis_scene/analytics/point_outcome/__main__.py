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
from src.tennis_scene.analytics.geometry_v4 import MEIJI_V4_MANIFEST_SHA256
from src.tennis_scene.analytics.ingest.score_adapter import read_scores
from src.tennis_scene.analytics.ingest.v4_reader import read_v4
from src.tennis_scene.analytics.outcome_gt.serve_evidence import read_serve_observations
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_SHA256
from src.tennis_scene.analytics.point_outcome.evaluation import evaluate, infer_mode
from src.tennis_scene.analytics.point_outcome.ground_truth import load_ground_truth
from src.tennis_scene.analytics.point_outcome.inputs import (
    auto_event_provenance,
    generate_automatic_rows,
    manifest_rows,
)
from src.tennis_scene.analytics.point_outcome.rules import RULE_VERSION, InputMode
from src.tennis_scene.analytics.point_outcome.store import persist_predictions
from src.tennis_scene.analytics.point_outcome.stored import (
    evaluate_persisted,
    read_persisted_run,
)
from src.tennis_scene.analytics.profiles import resolve_profile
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
from src.utils.tennis_scoring import SoftTennisRules

MODES: tuple[InputMode, ...] = get_args(InputMode)
MEIJI_PROJECTS_SHA256 = (
    "950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0"
)
PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.analytics.point_outcome",
    fields=(
        BoundaryPathField(
            "benchmark",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
            must_exist=True,
        ),
        BoundaryPathField(
            "projects",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
        ),
        BoundaryPathField(
            "terminal_gt",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
        ),
        BoundaryPathField(
            "serve_observations",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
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
    args: argparse.Namespace, benchmark: Path, resolver: PathResolver
) -> None:
    if (args.ingest_run is None) != (args.owner_team is None):
        raise ValueError("--ingest-run and --owner-team must be supplied together")
    if args.scope == "full" and args.terminal_gt is None:
        raise ValueError("Full evaluation requires the frozen --terminal-gt")
    if args.terminal_gt is None and args.terminal_gt_sha256 is not None:
        raise ValueError("--terminal-gt-sha256 requires --terminal-gt")
    _check_gt_pin(args)
    if args.rows_csv is not None and args.rows_csv.exists():
        raise FileExistsError(f"CSV destination already exists: {args.rows_csv}")
    release = read_v4(benchmark, verify_scene_exports=False)
    video = read_scores(
        release, args.projects, resolver, projects_sha256=args.projects_sha256
    )
    gt = (
        load_ground_truth(args.terminal_gt, video)
        if args.terminal_gt is not None
        else None
    )
    profile = resolve_profile(
        dataset_id=release.dataset_id,
        sport_type="soft_tennis"
        if isinstance(video.match.rules, SoftTennisRules)
        else "tennis",
    )
    manifest = manifest_rows(benchmark)
    splits = (
        ("train", "val") if args.scope == "development" else ("train", "val", "test")
    )
    code_commit = source_commit()
    match_point_keys = {clip.v4.clip_id: clip.match_point_key for clip in video.clips}
    predictions = {
        mode: infer_mode(
            release,
            match_point_keys,
            benchmark,
            manifest,
            splits,
            mode,
            profile,
            "doubles",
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
            "v4_manifest_sha256": release.manifest_sha256,
            "projects_sha256": video.projects_sha256,
            "terminal_gt_sha256": gt.sha256 if gt is not None else None,
            "terminal_gt_protocol": gt.protocol if gt is not None else None,
            **report,
        },
    )


def _check_gt_pin(args: argparse.Namespace) -> None:
    if (
        args.terminal_gt_sha256 is not None
        and args.terminal_gt_sha256 != TERMINAL_GT_SHA256
    ):
        raise ValueError("--terminal-gt-sha256 differs from the frozen Meiji pin")


def _evaluate_stored(args: argparse.Namespace, resolver: PathResolver) -> None:
    """Score the rule points one Auto ingest persisted against the V4 reference."""
    _check_gt_pin(args)
    release = read_v4(args.benchmark, verify_scene_exports=False)
    video = read_scores(
        release, args.projects, resolver, projects_sha256=args.projects_sha256
    )
    gt = load_ground_truth(args.terminal_gt, video)
    serve_observations, serve_pin = read_serve_observations(
        args.serve_observations, args.serve_observations_sha256,
        gt_sha256=gt.sha256, video_id=release.video_id,
    )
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
            "v4_manifest_sha256": release.manifest_sha256,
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
        "auto-events", help="generate 69 clips of raw automatic events"
    )
    run = commands.add_parser(
        "evaluate", help="estimate points and compare score chains"
    )
    stored = commands.add_parser(
        "evaluate-stored",
        help="score the rule points persisted by one Auto ingest on every split",
    )
    for command in (raw, run, stored):
        command.add_argument("--benchmark", required=True, type=Path)
    for command in (run, stored):
        command.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
        command.add_argument("--projects", required=True, type=Path)
        command.add_argument("--projects-sha256", default=MEIJI_PROJECTS_SHA256)
        command.add_argument("--terminal-gt-sha256")
    run.add_argument("--scope", choices=("development", "full"), default="development")
    run.add_argument("--mode", choices=(*MODES, "both"), default="both")
    run.add_argument("--terminal-gt", type=Path)
    run.add_argument("--rows-csv", type=Path)
    run.add_argument("--ingest-run", type=int)
    run.add_argument("--owner-team", type=int)
    stored.add_argument("--terminal-gt", required=True, type=Path)
    stored.add_argument("--serve-observations", type=Path)
    stored.add_argument("--serve-observations-sha256")
    stored.add_argument("--ingest-run", required=True, type=int)
    stored.add_argument("--owner-team", required=True, type=int)
    args = parser.parse_args(argv)
    try:
        values = {
            name: path.expanduser().resolve()
            for name in ("benchmark", "projects", "terminal_gt", "serve_observations", "rows_csv")
            if (path := getattr(args, name, None)) is not None
        }
        roots = RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=getattr(args, "data_root", PROJECT_ROOT / "data")
            .expanduser()
            .resolve(),
            artifact_root=values["benchmark"],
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
            write_json(
                sys.stdout,
                {
                    "schema": "tennis_point_auto_events",
                    "version": 1,
                    "v4_manifest_sha256": MEIJI_V4_MANIFEST_SHA256,
                    "code_commit": source_commit(),
                    "provenance": auto_event_provenance(),
                    "clips": list(generate_automatic_rows(args.benchmark)),
                },
            )
        elif args.command == "evaluate-stored":
            _evaluate_stored(args, resolver)
        else:
            _evaluate(args, args.benchmark, resolver)
    except (KeyError, OSError, SQLAlchemyError, TypeError, ValueError) as error:
        print(f"point-outcome: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
