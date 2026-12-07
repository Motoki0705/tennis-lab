"""Command line arguments shared by the audit and PostgreSQL ingest."""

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
            "v4_root",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "match_directory",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
        ),
        BoundaryPathField(
            "manual_supplement",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
    ),
)


def add_commands(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
    positive_int: Callable[[str], int],
) -> None:
    for name, help_text in (
        ("audit", "audit the frozen V4 annotation and score inputs"),
        ("ingest", "store checked V4 annotation and score inputs in PostgreSQL"),
    ):
        parser = commands.add_parser(name, help=help_text)
        parser.add_argument("--release-root", dest="v4_root", required=True, type=Path)
        parser.add_argument("--match-directory", required=name == "audit", type=Path)
        parser.add_argument(
            "--data-root",
            type=Path,
            default=PROJECT_ROOT / "data",
            help="root for Human Annotation's data-relative camera paths",
        )
        parser.add_argument("--manual-supplement", type=Path)
        parser.add_argument(
            "--manifest-sha256",
            help="expected release manifest SHA-256 (required for v5, defaults to frozen Meiji V4)",
        )
        parser.add_argument("--annotation-sha256", help="expected match annotation SHA-256")
        if name == "ingest":
            parser.add_argument("--owner-team", required=True, type=positive_int)
            parser.add_argument("--mode", choices=INGEST_MODES, default="gt")
            parser.add_argument("--match-settings", type=Path)
            parser.add_argument("--clip-boundaries", choices=("oracle", "observed"))
            parser.add_argument("--auto-identity-dir", type=Path)
            parser.add_argument("--identity-links-sha256")
            parser.add_argument("--model-events", type=Path)
            parser.add_argument("--model-events-sha256")
            parser.add_argument("--sequence-identity", choices=("match_default", "gt_id"))
            parser.add_argument("--sequence-terminal-mode", choices=TERMINAL_MODES)
            parser.add_argument("--sequence-rules", choices=SEQUENCE_RULES)
            parser.add_argument("--sequence-player-observations", type=Path)
            parser.add_argument("--sequence-player-observations-sha256")
        else:
            parser.add_argument("--format", choices=("json", "csv"), default="json")


def _run_auto(args: argparse.Namespace) -> None:
    from src.tennis_scene.analytics.ingest.auto import (
        ModelEvents,
        read_auto_identities,
        read_auto_release,
        read_settings,
    )
    from src.tennis_scene.analytics.ingest.auto_store import persist_auto_ingest

    if any(value is not None for value in (args.match_directory, args.annotation_sha256, args.manual_supplement)):
        raise ValueError("Auto ingest rejects match annotation and manual supplement inputs")
    if any(value is None for value in (
        args.manifest_sha256, args.match_settings, args.clip_boundaries,
        args.auto_identity_dir, args.identity_links_sha256,
    )):
        raise ValueError(
            "Auto ingest requires --manifest-sha256, --match-settings, --clip-boundaries, "
            "--auto-identity-dir and --identity-links-sha256"
        )
    if (args.model_events is None) != (args.model_events_sha256 is None):
        raise ValueError("Supply both --model-events and --model-events-sha256")
    settings = read_settings(args.match_settings)
    identities = read_auto_identities(args.auto_identity_dir, args.identity_links_sha256)
    model = None if args.model_events is None else ModelEvents.load(
        args.model_events, args.model_events_sha256, args.manifest_sha256
    )
    release = read_auto_release(args.v4_root, args.manifest_sha256, settings, identities, model)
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
    identity_pin = None
    if args.command == "ingest":
        if args.mode == ANNOTATED_SEQUENCE:
            from src.tennis_scene.analytics.ingest.sequence import run as run_sequence

            run_sequence(args)
            return
        if any(value is not None for value in (
            args.sequence_identity, args.sequence_player_observations,
            args.sequence_player_observations_sha256, args.sequence_terminal_mode,
            args.sequence_rules,
        )):
            raise ValueError("Sequence observations require --mode annotated_sequence")
        if args.mode == "auto":
            _run_auto(args)
            return
        if any(value is not None for value in (
            args.match_settings, args.clip_boundaries, args.model_events, args.model_events_sha256,
        )):
            raise ValueError("Automatic match settings and model events require --mode auto")
        if args.match_directory is None:
            raise ValueError("GT and Hybrid ingest require --match-directory")
        if args.mode == "hybrid":
            from src.tennis_scene.analytics.ingest.auto import read_auto_identities

            if any(value is None for value in (args.auto_identity_dir, args.identity_links_sha256, args.manifest_sha256)):
                raise ValueError("Hybrid ingest requires pinned auto_link sidecars and a release manifest")
            sidecars = read_auto_identities(args.auto_identity_dir, args.identity_links_sha256, args.manifest_sha256)
            identity_pin = sidecars.links_sha256
        elif args.auto_identity_dir is not None or args.identity_links_sha256 is not None:
            raise ValueError("Detached auto_link sidecars require --mode hybrid or --mode auto")

    from src.tennis_scene.analytics.ingest.audit import (
        audit_report,
        prepare_ingest,
        write_audit,
    )
    from src.tennis_scene.analytics.ingest.score_adapter import read_scores
    from src.tennis_scene.analytics.ingest.store import persist_ingest
    from src.tennis_scene.analytics.ingest.supplement import read_supplement
    from src.tennis_scene.analytics.ingest.v4_reader import read_v4

    values = {
        name: value.expanduser().resolve()
        for name in ("v4_root", "match_directory", "manual_supplement")
        if (value := getattr(args, name)) is not None
    }
    resolver = PathResolver(
        RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=args.data_root.expanduser().resolve(),
            checkpoint_root=PROJECT_ROOT,
            artifact_root=PROJECT_ROOT,
            output_root=PROJECT_ROOT,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
    )
    paths = PATH_BOUNDARY.validate(
        values, resolver=resolver, independent_artifact_inputs=True
    )
    release = read_v4(
        paths.declared("v4_root").path,
        manifest_sha256=args.manifest_sha256,
        allow_scene_v5=True,
    )
    if identity_pin is not None and release.scene_schema_version != 5:
        raise ValueError("Hybrid auto_link sidecars require a native SceneResult v5 ingest")
    video = read_scores(
        release,
        paths.declared("match_directory").path,
        resolver,
        annotation_sha256=args.annotation_sha256,
    )
    supplement_path = (
        paths.declared("manual_supplement").path
        if "manual_supplement" in paths
        else None
    )
    batch = prepare_ingest(video, *read_supplement(supplement_path))
    if args.command == "audit":
        write_audit(sys.stdout, audit_report(batch), args.format)
        return
    engine = analytics_engine()
    try:
        result = persist_ingest(engine, args.owner_team, batch, identity_links_sha256=identity_pin)
    finally:
        engine.dispose()
    write_json(sys.stdout, result)
