"""Inspect the tennis scene analytics store and metric definitions."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from alembic import command
from alembic.util import CommandError
from sqlalchemy.exc import SQLAlchemyError

from src.tennis_scene.analytics.db.connection import analytics_engine, migration_config
from src.tennis_scene.analytics.export import (
    DOMAIN_TABLES,
    export_records,
    json_export_bytes,
    query_records,
    write_csv_export,
    write_json,
    write_records,
)
from src.tennis_scene.analytics.facts.policy import (
    FactPolicy,
    Thresholds,
    derive_policy,
)
from src.tennis_scene.analytics.facts.readings import ReadingMode, read_view
from src.tennis_scene.analytics.identity.attribution import SHOT_ATTRIBUTION_FIELDS
from src.tennis_scene.analytics.ingest import cli as ingest_cli
from src.tennis_scene.analytics.ingest.input_files import json_object
from src.tennis_scene.analytics.input_policy import MODES, SEQUENCE_MODES
from src.tennis_scene.analytics.metrics import (
    ANNOTATED_SEQUENCE,
    METRIC_DEFINITION_FIELDS,
    METRIC_DEFINITIONS,
    REVIEWED_SEQUENCE,
)
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    GT_CONFIDENCES,
    GT_SOURCE_KINDS,
)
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

if TYPE_CHECKING:
    from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.analytics",
    fields=(
        BoundaryPathField(
            "output_dir",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "build_match_directory",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            required=False,
        ),
        BoundaryPathField(
            "build_fact_policy",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
        ),
    ),
)


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _gt_sources(text: str) -> tuple[str, ...]:
    sources = tuple(text.split(","))
    if not sources or any(source not in GT_SOURCE_KINDS for source in sources):
        raise argparse.ArgumentTypeError(
            f"expected comma-separated values from {','.join(GT_SOURCE_KINDS)}"
        )
    return sources


_DEFAULT_GT_POLICY_ARGS = (
    "--terminal-gt-sha256 MATCH_OUTCOME_SHA256 "
    f"--terminal-gt-sources {','.join(GT_SOURCE_KINDS)} "
    "--terminal-gt-min-confidence high"
)


def _gt_policy_args(parser: argparse.ArgumentParser, *, required: bool) -> None:
    group = parser.add_argument_group(
        "outcome GT policy",
        (
            "All three options are required."
            if required
            else "Give all three options to use the stored outcome GT, or none to "
            "use no GT. Reviewed sequence generation defaults to high when a "
            "GT digest and sources are supplied."
        )
        + " A run never falls back to a default policy. The documented default is "
        + _DEFAULT_GT_POLICY_ARGS
        + ".",
    )
    group.add_argument(
        "--terminal-gt-sha256", required=required, help="SHA-256 of the stored GT file"
    )
    group.add_argument(
        "--terminal-gt-sources",
        required=required,
        type=_gt_sources,
        help=f"comma-separated label source kinds from {','.join(GT_SOURCE_KINDS)}",
    )
    group.add_argument(
        "--terminal-gt-min-confidence",
        required=required,
        choices=GT_CONFIDENCES,
        help="lowest admitted confidence. Held labels become unknown with a reason.",
    )


def _outcome_gt_policy(
    args: argparse.Namespace, *, reference_below_high: bool = False
) -> OutcomeGtPolicy | None:
    from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy

    confidence = args.terminal_gt_min_confidence
    if (
        confidence is None and getattr(args, "mode", None) == REVIEWED_SEQUENCE
        and args.terminal_gt_sha256 is not None and args.terminal_gt_sources is not None
    ):
        confidence = "high"
    values = (
        args.terminal_gt_sha256,
        args.terminal_gt_sources,
        confidence,
    )
    if all(value is None for value in values):
        if reference_below_high:
            raise ValueError("--terminal-gt-reference-below-high requires an outcome GT selection")
        return None
    if any(value is None for value in values):
        raise ValueError(
            "Give --terminal-gt-sha256, --terminal-gt-sources and "
            "--terminal-gt-min-confidence together, or none of them"
        )
    return OutcomeGtPolicy.from_args(*values, reference_below_high=reference_below_high)


def _format_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--format", choices=("json", "csv"), default="json")


def _parser() -> argparse.ArgumentParser:
    from src.tennis_scene.analytics.geometry_cli import add_geometry_arguments
    from src.tennis_scene.analytics.match_build import cli as match_build_cli

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    match_build_cli.add_commands(commands)

    geometry = commands.add_parser(
        "geometry", help="extract and audit pinned shot geometry"
    )
    add_geometry_arguments(geometry, _positive_int)

    positioning = commands.add_parser(
        "positioning", help="store positions from a pinned reviewed doubles sequence"
    )
    positioning.add_argument("--match-directory", required=True, type=Path)
    positioning.add_argument("--manifest-sha256", required=True)
    positioning.add_argument("--match-context", required=True, type=_positive_int)
    positioning.add_argument("--owner-team", required=True, type=_positive_int)
    _gt_policy_args(positioning, required=True)

    shot_pose = commands.add_parser(
        "shot-pose", help="store hitter posture at shot contacts of a pinned reviewed sequence"
    )
    shot_pose.add_argument("--match-directory", required=True, type=Path)
    shot_pose.add_argument("--manifest-sha256", required=True)
    shot_pose.add_argument("--match-context", required=True, type=_positive_int)
    shot_pose.add_argument("--owner-team", required=True, type=_positive_int)
    _gt_policy_args(shot_pose, required=True)

    body_motion = commands.add_parser(
        "body-motion", help="store the players' body motion of an ingested match for 3D replay"
    )
    body_motion.add_argument("--match-directory", required=True, type=Path)
    body_motion.add_argument("--manifest-sha256", required=True)
    body_motion.add_argument("--ingest-run", required=True, type=_positive_int)
    body_motion.add_argument("--owner-team", required=True, type=_positive_int)
    body_motion.add_argument(
        "--body-model", type=Path, default=PROJECT_ROOT / "ckpt/body_models/smplx/SMPLX_NEUTRAL.npz",
        help="SMPL-X model that gives the bone lengths of each track's shape",
    )

    db = commands.add_parser("db", help="manage the Alembic schema")
    db_commands = db.add_subparsers(dest="db_command", required=True)
    for name, default in (("upgrade", "head"), ("downgrade", "base")):
        migration = db_commands.add_parser(name)
        migration.add_argument("revision", nargs="?", default=default)
    db_commands.add_parser(
        "check", help="check the revision and model for schema drift"
    )

    metrics = commands.add_parser(
        "metrics", help="read definitions, generate snapshots or inspect evidence"
    )
    metric_commands = metrics.add_subparsers(dest="metrics_command", required=True)
    metric_commands.add_parser("list")
    _format_arg(metric_commands.add_parser("export"))
    generate = metric_commands.add_parser(
        "generate", help="build statistics from an ingested match"
    )
    generate.add_argument("--match-context", type=_positive_int, required=True)
    generate.add_argument("--owner-team", type=_positive_int, required=True)
    generate.add_argument("--manifest-sha256", required=True)
    generate.add_argument("--identity-manifest-sha256")
    generate.add_argument("--mode", choices=MODES, default="gt")
    generate.add_argument("--input-policy", type=Path, help="JSON object mapping facts to allowed sources")
    reading = generate.add_mutually_exclusive_group()
    reading.add_argument("--fact-policy", type=Path, help="Train-derived policy for the practical fact reading")
    reading.add_argument("--best-estimate", action="store_true", help="Apply and record best-estimate rules")
    compare = metric_commands.add_parser("compare-holds", help="Compare two statistics.json reports")
    compare.add_argument("strict_report", type=Path)
    compare.add_argument("best_report", type=Path)
    _gt_policy_args(generate, required=False)
    generate.add_argument(
        "--terminal-gt-reference-below-high", action="store_true",
        help="mark scalar results using medium or low outcome GT as reference estimates",
    )
    generate.add_argument(
        "--geometry-line-call-reference", action="store_true",
        help="use observed S4 line calls for supported GT rates as reference estimates",
    )
    evidence = metric_commands.add_parser(
        "evidence", help="read a snapshot's source rows"
    )
    evidence.add_argument("--id", type=_positive_int, required=True)
    evidence.add_argument("--owner-team", type=_positive_int, required=True)
    _format_arg(evidence)

    query = commands.add_parser("query", help="read rows from a domain table")
    query.add_argument("table", choices=sorted(DOMAIN_TABLES))
    query.add_argument("--owner-team", type=_positive_int)
    query.add_argument("--id", type=_positive_int)
    query.add_argument("--limit", type=_positive_int)
    _format_arg(query)

    export = commands.add_parser(
        "export", help="export a run or match and its evidence"
    )
    scope = export.add_mutually_exclusive_group(required=True)
    scope.add_argument("--ingest-run", type=_positive_int)
    scope.add_argument("--match-context", type=_positive_int)
    export.add_argument("--owner-team", type=_positive_int)
    export.add_argument(
        "--output-dir",
        type=Path,
        help="new directory for CSV tables (relative paths use the working directory)",
    )
    _format_arg(export)

    facts = commands.add_parser("facts", help="read the analytics fact ledger")
    fact_commands = facts.add_subparsers(dest="facts_command", required=True)
    fact_export = fact_commands.add_parser("export", help="export JSON and its SHA-256")
    fact_audit = fact_commands.add_parser("audit", help="compare facts against a pinned reference")
    fact_read = fact_commands.add_parser("read", help="read facts admitted by one reading")
    fact_read.add_argument("--mode", type=ReadingMode, choices=list(ReadingMode), required=True)
    fact_read.add_argument("--policy", type=Path)
    for fact_command in (fact_export, fact_audit, fact_read):
        fact_scope = fact_command.add_mutually_exclusive_group(required=True)
        fact_scope.add_argument("--ingest-run", type=_positive_int)
        fact_scope.add_argument("--match-context", type=_positive_int)
        fact_command.add_argument("--owner-team", type=_positive_int)
        fact_command.add_argument(
            "--statistics-mode", choices=SEQUENCE_MODES,
            help="select the reviewed or annotation-only sequence when both are stored",
        )
    for fact_command in (fact_export, fact_read):
        fact_command.add_argument("--terminal-gt-sha256", help="select the reviewed sequence binding")
    fact_audit.add_argument("--reference-match-context", type=_positive_int)
    fact_audit.add_argument("--match-directory", type=Path, required=True)
    fact_audit.add_argument("--manifest-sha256", required=True)
    fact_audit.add_argument("--terminal-gt-sha256", required=True)
    fact_audit.add_argument("--terminal-gt-sources", default="human_reviewed,human_corrected")
    fact_audit.add_argument("--terminal-gt-min-confidence", choices=("high", "medium", "low"), default="high")
    fact_audit.add_argument("--scenes-output", type=Path)
    fact_audit.add_argument("--policy", type=Path)
    fact_audit.add_argument("--comparison-output", type=Path)
    fact_audit.add_argument("--score-test", metavar="POLICY_SHA256", help="score test once with the supplied policy digest")

    fact_policy = fact_commands.add_parser("policy", help="manage a frozen hold policy")
    policy_commands = fact_policy.add_subparsers(dest="policy_command", required=True)
    derive = policy_commands.add_parser("derive", help="derive a policy from a fact audit's train split")
    defaults = Thresholds()
    derive.add_argument("--audit", type=Path, required=True)
    derive.add_argument("--output", type=Path, required=True)
    derive.add_argument("--relax-min-accuracy", type=float, default=defaults.relax_min_accuracy)
    derive.add_argument("--reject-below-accuracy", type=float, default=defaults.reject_below_accuracy)
    derive.add_argument("--min-comparisons", type=_positive_int, default=defaults.min_comparisons)

    attributions = commands.add_parser(
        "attributions", help="read shot attribution for an ingest run or match"
    )
    attribution_scope = attributions.add_mutually_exclusive_group(required=True)
    attribution_scope.add_argument("--ingest-run", type=_positive_int)
    attribution_scope.add_argument("--match-context", type=_positive_int)
    attributions.add_argument("--owner-team", type=_positive_int)
    _format_arg(attributions)

    ingest_cli.add_commands(commands, _positive_int)

    hitter = commands.add_parser(
        "hitter", help="store hitter estimates for a pinned ingest"
    )
    hitter.add_argument("--match-directory", required=True, type=Path)
    hitter.add_argument("--manifest-sha256", help="expected match manifest SHA-256")
    hitter.add_argument("--ingest-run", required=True, type=_positive_int)
    hitter.add_argument("--owner-team", required=True, type=_positive_int)

    outcome_gt = commands.add_parser(
        "outcome-gt",
        help="store and evaluate against the frozen point outcome GT (never read by Auto)",
    )
    gt_commands = outcome_gt.add_subparsers(dest="outcome_gt_command", required=True)
    store = gt_commands.add_parser("store", help="store the GT beside an ingest run")
    store.add_argument(
        "--terminal-gt-sha256", help="expected digest of the composed match outcomes",
    )
    store.add_argument("--manifest-sha256", required=True)
    store.add_argument("--ingest-run", required=True, type=_positive_int)
    store.add_argument("--owner-team", required=True, type=_positive_int)
    store.add_argument("--match-directory", required=True, type=Path, help="Match with AI estimates and human reviews")
    store.add_argument("--annotation-sha256", help="SHA-256 of the four match annotation files")
    line_calls = gt_commands.add_parser(
        "line-calls",
        help="evaluate geometric line calls by reference source under a GT policy",
    )
    line_calls.add_argument("--match-context", type=_positive_int, required=True)
    line_calls.add_argument("--owner-team", type=_positive_int, required=True)
    _gt_policy_args(line_calls, required=True)

    identity = commands.add_parser(
        "identity", help="store v5 identities, court pairs and confirmed serve attempts"
    )
    identity.add_argument("--match-directory", required=True, type=Path)
    identity.add_argument("--manifest-sha256", required=True)
    identity.add_argument("--ingest-run", required=True, type=_positive_int)
    identity.add_argument("--owner-team", required=True, type=_positive_int)
    _format_arg(identity)
    return parser


def _run_metric_snapshots(args: argparse.Namespace) -> None:
    engine = analytics_engine()
    try:
        from src.tennis_scene.analytics.db.statistics import (
            generate_statistics,
            statistics_evidence,
        )

        if args.metrics_command == "generate":
            write_json(
                sys.stdout,
                generate_statistics(
                    engine,
                    match_context_id=args.match_context,
                    owner_team_id=args.owner_team,
                    manifest_sha256=args.manifest_sha256,
                    outcome_gt=_outcome_gt_policy(
                        args, reference_below_high=args.terminal_gt_reference_below_high
                    ),
                    identity_manifest_sha256=args.identity_manifest_sha256,
                    mode=args.mode,
                    input_sources=json_object(args.input_policy.read_bytes(), "input policy")
                    if args.input_policy is not None else None,
                    geometry_line_call_reference=args.geometry_line_call_reference,
                    best_estimate=args.best_estimate,
                    fact_policy_payload=args.fact_policy.read_bytes() if args.fact_policy is not None else None,
                ),
            )
        else:
            with engine.connect() as connection:
                connection.execution_options(isolation_level="REPEATABLE READ")
                report = statistics_evidence(
                    connection, owner_team_id=args.owner_team, snapshot_id=args.id
                )
            if args.format == "csv":
                write_records(
                    sys.stdout,
                    ("group", "table", "id", "record"),
                    [
                        {
                            "group": "snapshot",
                            "table": "metric_snapshots",
                            "id": args.id,
                            "record": report["metric_snapshot"],
                        },
                        *report["evidence"],
                    ],
                    args.format,
                )
            else:
                write_json(sys.stdout, report)
    finally:
        engine.dispose()


def _run(args: argparse.Namespace) -> None:
    if args.command in ("audit", "ingest"):
        ingest_cli.run(args)
        return
    if args.command == "db":
        config = migration_config()
        if args.db_command == "upgrade":
            command.upgrade(config, args.revision)
        elif args.db_command == "downgrade":
            command.downgrade(config, args.revision)
        else:
            command.check(config)
        return

    if args.command == "metrics":
        if args.metrics_command == "compare-holds":
            from src.tennis_scene.analytics.statistics_estimates import compare_holds

            write_json(sys.stdout, compare_holds(
                json_object(args.strict_report.read_bytes(), "strict statistics"),
                json_object(args.best_report.read_bytes(), "best-estimate statistics"),
            ))
            return
        if args.metrics_command in ("generate", "evidence"):
            _run_metric_snapshots(args)
            return
        definitions = sorted(
            METRIC_DEFINITIONS.values(), key=lambda item: item.metric_id
        )
        if args.metrics_command == "list":
            for definition in definitions:
                print(f"{definition.metric_id}\t{definition.definition_version}")
        else:
            rows = [definition.to_record() for definition in definitions]
            write_records(sys.stdout, METRIC_DEFINITION_FIELDS, rows, args.format)
        return

    if args.command == "geometry":
        from src.tennis_scene.analytics.geometry_cli import run_geometry_command

        run_geometry_command(args)
        return

    if args.command == "facts" and args.facts_command == "policy":
        thresholds = Thresholds(
            args.relax_min_accuracy, args.reject_below_accuracy, args.min_comparisons
        )
        policy_payload = derive_policy(args.audit.read_bytes(), thresholds)
        args.output.write_bytes(policy_payload)
        print(f"sha256={sha256(policy_payload).hexdigest()}", file=sys.stderr)
        return

    engine = analytics_engine()
    try:
        if args.command == "facts":
            if args.facts_command == "audit":
                from src.tennis_scene.analytics.facts import audit_cli

                audit_cli.run(args, engine)
                return
            from src.tennis_scene.analytics.facts.reader import read_facts

            with engine.connect() as connection:
                connection.execution_options(
                    isolation_level="REPEATABLE READ", postgresql_readonly=True,
                )
                ledger = read_facts(
                    connection, ingest_run_id=args.ingest_run,
                    match_context_id=args.match_context, owner_team_id=args.owner_team,
                    reviewed=(
                        args.statistics_mode != ANNOTATED_SEQUENCE
                        if args.statistics_mode is not None else None
                    ),
                    reviewed_gt_sha256=args.terminal_gt_sha256,
                )
            if args.facts_command == "read":
                policy = FactPolicy.load(args.policy.read_bytes()) if args.policy is not None else None
                records = read_view(ledger, args.mode, policy).to_record()
            else:
                records = ledger.to_record()
            payload = json_export_bytes(records)
            sys.stdout.buffer.write(payload)
            print(f"sha256={sha256(payload).hexdigest()}", file=sys.stderr)
            return
        if args.command == "positioning":
            from src.tennis_scene.analytics.db.positioning import store_positioning

            policy = _outcome_gt_policy(args)
            assert policy is not None
            write_json(sys.stdout, store_positioning(
                engine, args.match_directory, owner_team_id=args.owner_team,
                match_context_id=args.match_context, manifest_sha256=args.manifest_sha256,
                outcome_gt=policy,
            ))
            return
        if args.command == "shot-pose":
            from src.tennis_scene.analytics.db.shot_pose import store_shot_pose

            policy = _outcome_gt_policy(args)
            assert policy is not None
            write_json(sys.stdout, store_shot_pose(
                engine, args.match_directory, owner_team_id=args.owner_team,
                match_context_id=args.match_context, manifest_sha256=args.manifest_sha256,
                outcome_gt=policy,
            ))
            return
        if args.command == "body-motion":
            from src.tennis_scene.analytics.db.body_motion import store_body_motion

            write_json(sys.stdout, store_body_motion(
                engine, args.match_directory, owner_team_id=args.owner_team, ingest_run_id=args.ingest_run,
                manifest_sha256=args.manifest_sha256, body_model=args.body_model,
            ))
            return
        if args.command == "identity":
            from src.tennis_scene.analytics.db.identity import store_identity

            with engine.begin() as transaction:
                report = store_identity(
                    transaction, args.match_directory,
                    manifest_sha256=args.manifest_sha256, ingest_run_id=args.ingest_run,
                    owner_team_id=args.owner_team,
                )
            if args.format == "json":
                write_json(sys.stdout, report)
            else:
                rows = [
                    {"section": "summary", "key": key, "data": value}
                    for key, value in report.items()
                    if key != "clips"
                ]
                rows.extend(
                    {"section": "clip", "key": clip["clip_id"], "data": clip}
                    for clip in report["clips"]
                )
                write_records(sys.stdout, ("section", "key", "data"), rows, args.format)
            return
        if args.command == "outcome-gt" and args.outcome_gt_command == "line-calls":
            from src.tennis_scene.analytics.outcome_gt.line_calls import (
                evaluate_line_calls,
            )

            policy = _outcome_gt_policy(args)
            assert policy is not None
            with engine.connect() as connection:
                connection.execution_options(isolation_level="REPEATABLE READ")
                tables = export_records(
                    connection,
                    match_context_id=args.match_context,
                    owner_team_id=args.owner_team,
                    include_metric_snapshots=False,
                )
            write_json(sys.stdout, evaluate_line_calls(tables, policy))
            return
        if args.command == "outcome-gt":
            from src.tennis_scene.analytics.db.outcome_gt import store_outcome_gt

            with engine.begin() as transaction:
                report = store_outcome_gt(
                    transaction,
                    args.match_directory,
                    gt_sha256=args.terminal_gt_sha256,
                    manifest_sha256=args.manifest_sha256,
                    ingest_run_id=args.ingest_run,
                    owner_team_id=args.owner_team,
                    annotation_sha256=args.annotation_sha256,
                )
            write_json(sys.stdout, report)
            return
        if args.command == "hitter":
            from src.tennis_scene.analytics.db.hitters import store_hitters

            with engine.begin() as transaction:
                report = store_hitters(
                    transaction,
                    args.match_directory,
                    ingest_run_id=args.ingest_run,
                    owner_team_id=args.owner_team,
                    manifest_sha256=args.manifest_sha256,
                )
            write_json(sys.stdout, report)
            return
        with engine.connect() as connection:
            if args.command == "query":
                table = DOMAIN_TABLES[args.table]
                rows = query_records(
                    connection,
                    table,
                    owner_team_id=args.owner_team,
                    row_id=args.id,
                    limit=args.limit,
                )
                write_records(sys.stdout, table.c.keys(), rows, args.format)
                return

            connection.execution_options(isolation_level="REPEATABLE READ")
            records = export_records(
                connection,
                ingest_run_id=args.ingest_run,
                match_context_id=args.match_context,
                owner_team_id=args.owner_team,
                include_metric_snapshots=args.command == "export",
            )
    finally:
        engine.dispose()

    if args.command == "attributions":
        write_records(
            sys.stdout,
            SHOT_ATTRIBUTION_FIELDS,
            records.get("shot_attributions", []),
            args.format,
        )
    elif args.format == "csv":
        write_csv_export(args.output_dir, records)
    else:
        write_json(sys.stdout, records)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "export" and (args.format == "csv") != (
        args.output_dir is not None
    ):
        parser.error("--output-dir is required for CSV exports and only applies to CSV")
    try:
        if args.command == "match-build":
            from src.tennis_scene.analytics.match_build import cli as match_build_cli

            if args.build_command != "start-database":
                values = match_build_cli.path_arguments(args)
                policy = values.get("build_fact_policy")
                roots = RuntimePathRoots(
                    project_root=PROJECT_ROOT,
                    data_root=values["build_match_directory"].parent,
                    checkpoint_root=PROJECT_ROOT,
                    artifact_root=PROJECT_ROOT if policy is None else policy.parent,
                    output_root=values["output_dir"],
                    cache_root=PROJECT_ROOT,
                    external_asset_root=PROJECT_ROOT,
                )
                paths = PATH_BOUNDARY.validate(values, resolver=PathResolver(roots))
                args = argparse.Namespace(**{**vars(args), **paths})
            status: int = match_build_cli.run_command(args)
            return status
        if args.command == "export" and args.output_dir is not None:
            destination = args.output_dir
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(
                    f"Export destination already exists: {destination}"
                )
            output_dir = destination.parent.resolve() / destination.name
            roots = RuntimePathRoots(
                project_root=PROJECT_ROOT,
                data_root=PROJECT_ROOT,
                checkpoint_root=PROJECT_ROOT,
                artifact_root=PROJECT_ROOT,
                output_root=output_dir,
                cache_root=PROJECT_ROOT,
                external_asset_root=PROJECT_ROOT,
            )
            paths = PATH_BOUNDARY.validate(
                {"output_dir": output_dir}, resolver=PathResolver(roots)
            )
            args.output_dir = paths.declared("output_dir").path
        _run(args)
    except (
        CommandError,
        KeyError,
        OSError,
        SQLAlchemyError,
        TypeError,
        ValueError,
    ) as error:
        print(f"analytics: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
