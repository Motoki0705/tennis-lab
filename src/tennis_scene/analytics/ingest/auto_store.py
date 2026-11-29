"""Commit an automatic observation graph to the shared analytics store."""

from __future__ import annotations

from dataclasses import replace
from math import ceil
from typing import Any

from sqlalchemy import Connection, Engine, RowMapping, insert, select

from src.tennis_scene.analytics.db.events import insert_stream
from src.tennis_scene.analytics.db.geometry import (
    persist_observed_geometry,
    save_court_net_profile,
)
from src.tennis_scene.analytics.db.identity import store_auto_linked_clips
from src.tennis_scene.analytics.db.models import SCHEMA_VERSION, Base
from src.tennis_scene.analytics.events import stream_coverage
from src.tennis_scene.analytics.hitter import estimate_hitter
from src.tennis_scene.analytics.ingest.auto import (
    AutoClip,
    AutoRelease,
    AutoSettings,
)
from src.tennis_scene.analytics.ingest.store import _insert, ensure_ingest_run
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.profiles import CourtNetProfile, resolve_profile
from src.tennis_scene.player_identity.sidecars import PlayerIdentitySidecars

_TABLES = Base.metadata.tables
_AUTO_INGEST_VERSION = "analytics.auto_ingest.v1"


def _store_auto_clip(
    connection: Connection,
    release: AutoRelease,
    clip: AutoClip,
    *,
    match_id: int,
    owner: int,
    settings: AutoSettings,
    profile: CourtNetProfile,
    profile_id: int,
) -> RowMapping:
    clip_table = _TABLES["clips"]
    row = (
        connection.execute(
            insert(clip_table)
            .values(
                owner_team_id=owner,
                match_context_id=match_id,
                clip_id=clip.clip.clip_id,
                clip_name=clip.clip.clip_name,
                split=clip.split,
                global_start_sec=clip.start,
                global_end_sec=clip.end,
                fps=clip.observed.fps,
                num_frames=clip.observed.frames,
                scene_schema_version=release.scene_version,
                metadata_json=clip.provenance,
            )
            .returning(clip_table)
        )
        .mappings()
        .one()
    )
    stream_id = insert_stream(
        connection, owner_team_id=owner, clip_id=row["id"], stream=clip.stream
    )
    event_table = _TABLES["ball_events"]
    scene = clip.observed.hitter_scene()
    lineage = {
        "scene_assembly_sha256": clip.observed.assembly_sha256,
        "manifest_sha256": release.manifest_sha256,
        "scene_schema_version": release.scene_version,
    }
    geometry_events = []
    event_ids: dict[str, int] = {}
    for record in clip.stream.events:
        event = record.contact
        player_side = event.court_side
        estimate = None
        if event.kind == "shot" and record.statistical_eligible:
            estimate = estimate_hitter(
                scene,
                frame=event.frame,
                frame_uncertainty=ceil(event.frame_uncertainty or 0),
                court_side=player_side,
            )
            if estimate.resolution_status == "resolved" and not player_side:
                player_side = int(estimate.evidence_json["best_contact"]["player_side"])
        event_id = _insert(
            connection,
            event_table,
            {
                "owner_team_id": owner,
                "clip_id": row["id"],
                "event_stream_id": stream_id,
                "source_event_id": event.source_event_id,
                "frame": event.frame,
                "time_s": event.frame / scene.fps,
                "frame_uncertainty": ceil(event.frame_uncertainty or 0),
                "kind": event.kind,
                "subtype": event.subtype,
                "status": event.status,
                "court_side": event.court_side,
                "event_source": clip.stream.source_kind,
                "statistical_eligible": record.statistical_eligible,
                "confidence": record.confidence,
                "in_point": False,
                "excluded_reason": None
                if record.statistical_eligible
                else "event_not_statistically_eligible",
                "provenance_json": {**lineage, "event_evidence": record.evidence},
            },
        )
        event_ids[event.source_event_id] = event_id
        if estimate is not None:
            hitter_row = estimate.to_record()
            hitter_row["evidence_json"].update({**lineage, "source": "rule"})
            connection.execute(
                insert(_TABLES["shot_hitter_estimates"]).values(
                    owner_team_id=owner,
                    ball_event_id=event_id,
                    **hitter_row,
                )
            )
        geometry_events.append(
            replace(
                event,
                court_side=player_side,
                # S4 uses this flag to keep the selected contacts in flight arcs.
                # The point linkage of the stored event stays unknown.
                in_point=record.statistical_eligible,
            )
        )
    persist_observed_geometry(
        connection,
        clip=row,
        manifest_sha256=release.manifest_sha256,
        trajectory=clip.observed.trajectory(stream_coverage(clip.stream)),
        events=tuple(geometry_events),
        event_ids=event_ids,
        profile=profile,
        profile_id=profile_id,
        match_format=settings.match_format,
    )
    return row


def persist_auto_ingest(
    engine: Engine,
    owner: int,
    release: AutoRelease,
    settings: AutoSettings,
    sidecars: PlayerIdentitySidecars,
    *,
    oracle_clip_boundaries: bool,
) -> dict[str, Any]:
    raw_match = settings.match.to_dict()
    sport = raw_match["rules"]["type"]
    summary = {
        "input_mode": "auto",
        "oracle_clip_boundaries": oracle_clip_boundaries,
        "event_source": release.clips[0].stream.source_kind,
        "identity_links_sha256": sidecars.links_sha256,
        "match_settings_sha256": settings.sha256,
        "match_format": settings.match_format,
        "initial_score": settings.initial_score,
        "team_a_court_side": settings.team_a_court_side,
        "point_missing_reason": "point_inference_unavailable",
        "serve_attempt_missing_reason": "point_and_serve_inference_unavailable",
        "streams": [
            {
                "clip_id": clip.clip.clip_id,
                "producer": clip.stream.producer,
                "producer_version": clip.stream.producer_version,
                "input_sha256": clip.stream.input_sha256,
                "provenance": clip.stream.provenance,
            }
            for clip in release.clips
        ],
    }
    identity = {
        "owner_team_id": owner,
        "dataset_id": release.dataset_id,
        "video_id": release.video_id,
        "v4_manifest_sha256": release.manifest_sha256,
        "projects_json_sha256": None,
        "manual_supplement_sha256": None,
        "derived_inputs_sha256": digest_json(summary),
        "schema_version": SCHEMA_VERSION,
        "definition_version": _AUTO_INGEST_VERSION,
    }
    matches = _TABLES["match_contexts"]
    profile = resolve_profile(dataset_id=release.dataset_id, sport_type=sport)
    with engine.begin() as connection:
        run_id, created = ensure_ingest_run(connection, identity, summary)
        if created:
            profile_id = save_court_net_profile(connection, owner, profile)
            match_id = _insert(
                connection,
                matches,
                {
                    "owner_team_id": owner,
                    "ingest_run_id": run_id,
                    "dataset_id": release.dataset_id,
                    "video_id": release.video_id,
                    "match_key": release.video_id,
                    "sport_type": sport,
                    "rules_json": raw_match["rules"],
                    "first_server": settings.match.first_server,
                    "court_net_profile_id": profile_id,
                    "time_conversion_json": {
                        "convention": "local_time = global_time + offset_sec"
                    },
                },
            )
            loaded = [
                (
                    _store_auto_clip(
                        connection,
                        release,
                        clip,
                        match_id=match_id,
                        owner=owner,
                        settings=settings,
                        profile=profile,
                        profile_id=profile_id,
                    ),
                    clip.scene,
                )
                for clip in release.clips
            ]
            store_auto_linked_clips(
                connection,
                loaded,
                sidecars,
                manifest_sha256=release.manifest_sha256,
                team_a_court_side=settings.team_a_court_side,
            )
        else:
            match_id = connection.execute(
                select(matches.c.id).filter_by(
                    owner_team_id=owner, ingest_run_id=run_id
                )
            ).scalar_one()
    return {
        "ingest_run_id": run_id,
        "match_context_id": match_id,
        "event_source": summary["event_source"],
        "identity_links_sha256": sidecars.links_sha256,
        "serve_attempt_missing_reason": summary["serve_attempt_missing_reason"],
    }
