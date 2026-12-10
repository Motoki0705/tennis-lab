"""Infer and persist a whole match from its adopted reconstruction."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.export import json_export_bytes, write_json
from src.tennis_scene.analytics.player_observations.candidates import build_observations
from src.tennis_scene.analytics.player_observations.inputs import (
    FrozenInputs,
    IdentityCondition,
)
from src.tennis_scene.analytics.point_outcome.sequence.match import observe_match
from src.tennis_scene.analytics.point_outcome.sequence.opening import first_server_as_a
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    project_player_evidence,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import (
    project_sequence,
)
from src.tennis_scene.pipeline.provenance.source_identity import source_commit


def validate_options(args: argparse.Namespace) -> None:
    if any(
        value is not None
        for value in (
            args.annotation_sha256,
            args.manual_supplement,
            args.match_settings,
            args.match_settings_sha256,
            args.model_events,
            args.model_events_sha256,
        )
    ):
        raise ValueError("Annotated sequence ingest uses the adopted match observations")
    if args.clip_boundaries != "observed":
        raise ValueError("Annotated sequence ingest requires --clip-boundaries observed")
    if args.sequence_terminal_mode is None or args.sequence_rules is None:
        raise ValueError("Specify --sequence-terminal-mode and --sequence-rules")


def run(args: argparse.Namespace) -> None:
    condition: IdentityCondition = args.sequence_identity or "match_default"
    inputs = FrozenInputs.read(args.match_directory, args.manifest_sha256)
    identity = inputs.identity(condition)
    observed = observe_match(inputs, identity, boundaries="observed", opening="unknown")
    # Label pairs by their opening ends so the solver can determine the team order.
    document = build_observations(inputs, identity, opening_a_end=1)
    payload = json_export_bytes(document)
    digest = sha256(payload).hexdigest()
    observed = replace(observed, pins={**observed.pins, "c16": digest})
    evidence = project_player_evidence(
        document,
        observed.match,
        dataset=inputs.release.dataset_id,
        video=inputs.release.video_id,
        manifest=inputs.release.manifest_sha256,
        sums=inputs.release.sha256sums_sha256,
        condition=condition,
    )
    opening = None
    if args.sequence_rules == "bounded_single_point":
        match, opening = first_server_as_a(
            observed.match, sequence_rules=args.sequence_rules
        )
        observed = replace(observed, match=match)
    result = project_sequence(
        observed.match,
        evidence,
        terminal_mode=args.sequence_terminal_mode,
        sequence_rules=args.sequence_rules,
    )
    from src.tennis_scene.analytics.ingest.sequence_store import (
        persist_annotated_sequence,
    )

    engine = analytics_engine()
    try:
        report = persist_annotated_sequence(
            engine,
            args.owner_team,
            observed,
            result,
            identity_condition=condition,
            source_head=source_commit(),
            opening=opening,
        )
    finally:
        engine.dispose()
    if args.sequence_player_output is not None:
        destination = args.sequence_player_output
        with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(payload)
                handle.flush()
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
    write_json(sys.stdout, report)
