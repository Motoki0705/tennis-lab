"""Read a match for audit or PostgreSQL ingest."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.export import write_json
from src.tennis_scene.analytics.input_policy import INGEST_MODES
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE
from src.tennis_scene.analytics.point_outcome.sequence.contracts import TERMINAL_MODES
from src.tennis_scene.analytics.point_outcome.sequence_settings import SEQUENCE_RULES
from src.tennis_scene.match_manifest import read_match_inventory
from src.tennis_scene.player_identity.sidecars import read_match_identity_sidecars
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
    name="tennis_scene.analytics.ingest",
    fields=(
        BoundaryPathField(
            "match_directory", PathRole.DATA, PathDirection.INPUT, PathKind.DIRECTORY, must_exist=True,
        ),
        BoundaryPathField(
            "manual_supplement", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
            must_exist=True, allow_role_root=True, required=False,
        ),
        BoundaryPathField(
            "match_settings", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
            must_exist=True, allow_role_root=True, required=False,
        ),
        BoundaryPathField(
            "model_events", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
            must_exist=True, allow_role_root=True, required=False,
        ),
        BoundaryPathField(
            "sequence_player_output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.FILE, required=False,
        ),
    ),
)


def add_commands(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
    positive_int: Callable[[str], int],
) -> None:
    for name, help_text in (
        ("audit", "audit the reconstructed match and score inputs"),
        ("ingest", "store checked match observations in PostgreSQL"),
    ):
        parser = commands.add_parser(name, help=help_text)
        parser.add_argument("--match-directory", required=True, type=Path)
        parser.add_argument("--manifest-sha256", help="expected match manifest SHA-256")
        parser.add_argument("--annotation-sha256", help="expected match annotation SHA-256")
        parser.add_argument("--manual-supplement", type=Path)
        if name == "ingest":
            parser.add_argument("--owner-team", required=True, type=positive_int)
            parser.add_argument("--mode", choices=INGEST_MODES, default="gt")
            parser.add_argument("--match-settings", type=Path)
            parser.add_argument("--match-settings-sha256")
            parser.add_argument("--clip-boundaries", choices=("oracle", "observed"))
            parser.add_argument("--model-events", type=Path)
            parser.add_argument("--model-events-sha256")
            parser.add_argument("--sequence-identity", choices=("match_default", "gt_id"))
            parser.add_argument("--sequence-terminal-mode", choices=TERMINAL_MODES)
            parser.add_argument("--sequence-rules", choices=SEQUENCE_RULES)
            parser.add_argument("--sequence-player-output", type=Path, help="export the generated player observations")
        else:
            parser.add_argument("--format", choices=("json", "csv"), default="json")
            parser.add_argument(
                "--report-score-chain-hold",
                action="store_true",
                help="Record a score chain mismatch as a JSON input wait",
            )


def _validate_ingest_options(args: argparse.Namespace) -> None:
    if args.mode == ANNOTATED_SEQUENCE:
        from src.tennis_scene.analytics.ingest.sequence import validate_options

        validate_options(args)
        return
    if any(value is not None for value in (
        args.sequence_identity, args.sequence_terminal_mode, args.sequence_rules, args.sequence_player_output,
    )):
        raise ValueError("Sequence options require --mode annotated_sequence")
    if args.mode == "auto":
        if args.annotation_sha256 is not None or args.manual_supplement is not None:
            raise ValueError("Auto ingest uses independent match settings and observed events")
        if args.match_settings is None or args.clip_boundaries is None:
            raise ValueError("Auto ingest requires --match-settings and --clip-boundaries")
        if (args.model_events is None) != (args.model_events_sha256 is None):
            raise ValueError("Supply both --model-events and --model-events-sha256")
        return
    if any(value is not None for value in (
        args.match_settings, args.match_settings_sha256, args.clip_boundaries, args.model_events, args.model_events_sha256,
    )):
        raise ValueError("Automatic settings and model events require --mode auto")


def _run_auto(args: argparse.Namespace) -> None:
    from src.tennis_scene.analytics.ingest.auto import (
        ModelEvents,
        read_auto_match,
        read_settings,
    )
    from src.tennis_scene.analytics.ingest.auto_store import persist_auto_ingest
    inventory = read_match_inventory(args.match_directory, manifest_sha256=args.manifest_sha256)
    settings = read_settings(args.match_settings, expected_sha256=args.match_settings_sha256)
    identities = read_match_identity_sidecars(inventory)
    model = None if args.model_events is None else ModelEvents.load(
        args.model_events, args.model_events_sha256, inventory.manifest_sha256
    )
    release = read_auto_match(inventory, settings, identities, model)
    engine = analytics_engine()
    try:
        result = persist_auto_ingest(
            engine, args.owner_team, release, settings, identities,
            oracle_clip_boundaries=args.clip_boundaries == "oracle",
        )
    finally:
        engine.dispose()
    write_json(sys.stdout, result)


def run(args: argparse.Namespace) -> None:
    if args.command == "ingest":
        _validate_ingest_options(args)
    values = {
        name: value.expanduser().absolute()
        for name, value in vars(args).items() if isinstance(value, Path)
    }
    output = values.get("sequence_player_output")
    resolver = PathResolver(
        RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=values["match_directory"].resolve().parent,
            checkpoint_root=PROJECT_ROOT,
            artifact_root=PROJECT_ROOT,
            output_root=output.parent.resolve() if output is not None else PROJECT_ROOT,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
    )
    paths = PATH_BOUNDARY.validate(values, resolver=resolver, independent_artifact_inputs=True)
    args = argparse.Namespace(**{**vars(args), **paths})
    if args.command == "ingest":
        if args.mode == ANNOTATED_SEQUENCE:
            from src.tennis_scene.analytics.ingest.sequence import run as run_sequence

            run_sequence(args)
            return
        if args.mode == "auto":
            _run_auto(args)
            return

    from src.tennis_scene.analytics.ingest.audit import (
        audit_report,
        prepare_ingest,
        write_audit,
    )
    from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
    from src.tennis_scene.analytics.ingest.score_adapter import (
        ScoreChainMismatch,
        read_scores,
    )
    from src.tennis_scene.analytics.ingest.store import persist_ingest
    from src.tennis_scene.analytics.ingest.supplement import read_supplement

    inventory = read_match_inventory(args.match_directory, manifest_sha256=args.manifest_sha256)
    layout = inventory.layout
    for path in layout.annotation_files:
        inventory.verify_file(path)
    release = read_annotated_match(layout.root, manifest_sha256=inventory.manifest_sha256)
    report_hold = args.command == "audit" and args.report_score_chain_hold
    if report_hold and args.format != "json":
        raise ValueError("--report-score-chain-hold requires JSON output")
    try:
        video = read_scores(
            release, layout.root, resolver, annotation_sha256=args.annotation_sha256
        )
    except ScoreChainMismatch as error:
        if not report_hold:
            raise
        write_json(
            sys.stdout,
            {
                "status": "waiting_for_input",
                "reason_code": "human_score_chain_mismatch",
                "reason": str(error),
                "clip_id": layout.clip_id(error.clip_name),
                "manifest_sha256": inventory.manifest_sha256,
                "input_hashes": {
                    "match_manifest_sha256": inventory.manifest_sha256,
                    "match_sha256sums_sha256": inventory.checksums_sha256,
                },
                "resume": (
                    "Confirm the intervening points and the score and server order "
                    "in Human Annotation. Publish the corrected inputs to a new "
                    "match and use a new statistics output."
                ),
            },
        )
        return
    batch = prepare_ingest(video, *read_supplement(args.manual_supplement))
    if args.command == "audit":
        write_audit(sys.stdout, audit_report(batch), args.format)
        return
    identity_pin = (
        read_match_identity_sidecars(inventory).links_sha256 if args.mode == "hybrid" else None
    )
    engine = analytics_engine()
    try:
        result = persist_ingest(engine, args.owner_team, batch, identity_links_sha256=identity_pin)
    finally:
        engine.dispose()
    write_json(sys.stdout, result)
