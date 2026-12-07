"""The pinned detailed-annotation entry point for whole-match inference."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.export import write_json
from src.tennis_scene.analytics.point_outcome.sequence.contracts import TERMINAL_MODES
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    V6_MANIFEST,
    read_meiji_observations,
)
from src.tennis_scene.analytics.point_outcome.sequence.opening import first_server_as_a
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    load_player_evidence,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import (
    PLAYER_PINS,
    project_sequence,
)
from src.tennis_scene.analytics.point_outcome.sequence_settings import SEQUENCE_RULES
from src.tennis_scene.pipeline.provenance.source_identity import source_commit


def run(args: argparse.Namespace) -> None:
    if any(
        value is not None
        for value in (
            args.match_directory,
            args.annotation_sha256,
            args.manual_supplement,
            args.match_settings,
            args.model_events,
            args.model_events_sha256,
            args.auto_identity_dir,
            args.identity_links_sha256,
        )
    ):
        raise ValueError(
            "Annotated sequence ingest accepts pinned observations only. "
            "Remove projects, manual supplements, match settings and legacy stream/identity overrides."
        )
    condition = args.sequence_identity
    if (
        args.manifest_sha256 != V6_MANIFEST
        or args.clip_boundaries != "observed"
        or condition not in PLAYER_PINS
        or args.sequence_player_observations is None
        or args.sequence_player_observations_sha256 is None
    ):
        raise ValueError(
            "Annotated sequence ingest requires the V6 manifest, observed boundaries, "
            "and a pinned sequence identity and player observation file"
        )
    if args.sequence_player_observations_sha256 != PLAYER_PINS[condition]:
        raise ValueError(
            "Player observation digest disagrees with the sequence identity condition"
        )
    if args.sequence_terminal_mode not in TERMINAL_MODES:
        raise ValueError("Annotated sequence ingest requires --sequence-terminal-mode")
    if args.sequence_rules not in SEQUENCE_RULES:
        raise ValueError("Annotated sequence ingest requires --sequence-rules")
    release_root = args.v4_root.expanduser().resolve()
    if (release_root.parent.name, release_root.name) != ("benchmarks", "multiview-v6"):
        raise ValueError("Select the native Meiji benchmarks/multiview-v6 release")
    observed = read_meiji_observations(
        release_root.parent.parent,
        boundaries="observed",
        opening="unknown",
        identity=condition,
    )
    evidence = load_player_evidence(
        args.sequence_player_observations,
        PLAYER_PINS[condition],
        observed.match,
        dataset=observed.release.dataset_id,
        video=observed.release.video_id,
        manifest=observed.release.manifest_sha256,
        sums=observed.release.sha256sums_sha256,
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
    write_json(sys.stdout, report)
