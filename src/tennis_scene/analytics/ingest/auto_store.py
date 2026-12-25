"""Commit an automatic observation graph to the shared analytics store."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import ceil
from typing import Any

from sqlalchemy import Connection, Engine, RowMapping, insert, select, update

from src.tennis_scene.analytics.ball_observation import assembly_observation_pins
from src.tennis_scene.analytics.db.auto_points import (
    assign_rule_teams,
    store_rule_attempts,
    store_rule_points,
)
from src.tennis_scene.analytics.db.events import insert_stream
from src.tennis_scene.analytics.db.geometry import (
    persist_observed_geometry,
    save_court_net_profile,
)
from src.tennis_scene.analytics.db.identity import store_auto_linked_clips
from src.tennis_scene.analytics.db.models import SCHEMA_VERSION, Base
from src.tennis_scene.analytics.events import (
    stream_coverage,
    validate_contact_refinement_scope,
)
from src.tennis_scene.analytics.geometry import (
    DEFINITION_VERSION,
    FittedRacketContact,
)
from src.tennis_scene.analytics.hitter import (
    HitterScene,
    estimate_hitter,
    fitted_court_side,
)
from src.tennis_scene.analytics.identity.pairs import ASSIGNMENT_VERSION
from src.tennis_scene.analytics.ingest.auto import (
    AutoClip,
    AutoRelease,
    AutoSettings,
)
from src.tennis_scene.analytics.ingest.input_files import sha256_value
from src.tennis_scene.analytics.ingest.store import _insert, ensure_ingest_run
from src.tennis_scene.analytics.metrics import POINT_RULE_SOURCE
from src.tennis_scene.analytics.point_outcome.auto_point import (
    AutoPointInference,
    BoundaryKind,
    infer_points,
    point_inference_settings,
)
from src.tennis_scene.analytics.point_outcome.auto_score import (
    SCORE_EVIDENCE,
    reconstruct_auto_ledger,
    score_columns,
    score_configuration,
    score_evidence,
)
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.profiles import CourtNetProfile, resolve_profile
from src.tennis_scene.player_identity.sidecars import PlayerIdentitySidecars

_TABLES = Base.metadata.tables
_AUTO_INGEST_VERSION = "analytics.auto_ingest.v5"


def _infer_clip_points(
    clip: AutoClip,
    scene: HitterScene,
    profile: CourtNetProfile,
    settings: AutoSettings,
    boundaries: BoundaryKind,
) -> tuple[tuple[AutoPointInference, ...], dict[str, Any]]:
    record: dict[str, Any] = {
        "source": POINT_RULE_SOURCE,
        "boundaries": boundaries,
        "settings": point_inference_settings(boundaries),
    }
    if clip.stream.source_kind != "rule":
        # The state machine reads the V3 detector evidence kept in rule streams.
        return (), {
            **record,
            "points": 0,
            "missing_reason": "point_inference_requires_rule_stream",
        }
    inferences = infer_points(
        scene,
        clip.observed.trajectory(stream_coverage(clip.stream)),
        clip.stream,
        profile=profile,
        match_format=settings.match_format,
        boundaries=boundaries,
    )
    return inferences, {
        **record,
        "points": len(inferences),
        "missing_reason": None if inferences else "no_point_segment_detected",
    }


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
    boundaries: BoundaryKind,
    unique_source_time: bool,
) -> RowMapping:
    clip_table = _TABLES["clips"]
    pins = assembly_observation_pins(clip.provenance)
    if (
        pins["scene_assembly_sha256"] != clip.observed.assembly_sha256
        or pins.get("ball_observation_sha256") != clip.observed.projected_ball_sha256
        or clip.stream.input_sha256 != clip.observed.observation_sha256
    ):
        raise ValueError("Auto clip observations and stream do not share their pinned inputs")
    scene = clip.observed.hitter_scene()
    inferences, point_record = _infer_clip_points(
        clip, scene, profile, settings, boundaries
    )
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
                metadata_json={
                    **clip.provenance, "input_mode": "auto", "point_inference": point_record,
                },
            )
            .returning(clip_table)
        )
        .mappings()
        .one()
    )
    stream_id = insert_stream(
        connection, owner_team_id=owner, clip_id=row["id"], stream=clip.stream
    )
    points = store_rule_points(
        connection,
        row,
        stream_id,
        inferences,
        [
            f"auto:{clip.clip.clip_id}:{inference.point_key}"
            if unique_source_time
            else None
            for inference in inferences
        ],
    )
    event_table = _TABLES["ball_events"]
    lineage = {
        **pins,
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
            fit = event.fit if isinstance(event, FittedRacketContact) else None
            estimate = estimate_hitter(
                scene,
                frame=event.frame,
                frame_uncertainty=ceil(event.frame_uncertainty or 0),
                court_side=player_side,
                contact_fit=fit,
            )
            if fit is not None:
                player_side = fitted_court_side(estimate, fit)
            elif estimate.resolution_status == "resolved" and not player_side:
                player_side = int(estimate.evidence_json["best_contact"]["player_side"])
        point = next((item for item in points if item.contains(event.frame)), None)
        event_id = _insert(
            connection,
            event_table,
            {
                "owner_team_id": owner,
                "clip_id": row["id"],
                "event_stream_id": stream_id,
                "source_event_id": event.source_event_id,
                "frame": event.frame,
                "time_s": event.center / scene.fps,
                "frame_uncertainty": ceil(event.frame_uncertainty or 0),
                "kind": event.kind,
                "subtype": event.subtype,
                "status": event.status,
                "court_side": event.court_side,
                "event_source": clip.stream.source_kind,
                "statistical_eligible": record.statistical_eligible,
                "confidence": record.confidence,
                "point_id": point.id if point is not None else None,
                "in_point": point is not None and record.statistical_eligible,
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
                # Arcs do not cite the inferred point rows.
                in_point=record.statistical_eligible,
            )
        )
    store_rule_attempts(connection, row, points, event_ids)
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


def _store_scores(
    connection: Connection, summary: dict[str, Any], clips: Sequence[RowMapping], match_id: int
) -> None:
    points = _TABLES["points"]
    rows = connection.execute(
        select(points).where(points.c.match_context_id == match_id)
    ).mappings().all()
    pairs = _TABLES["team_pair_assignments"]
    assignments = connection.execute(
        select(pairs).where(pairs.c.clip_id.in_([clip["id"] for clip in clips]))
    ).mappings().all()
    ledger = reconstruct_auto_ledger(summary, clips, rows, assignments)
    for row in rows:
        state = ledger.points[row["id"]]
        connection.execute(
            update(points).where(points.c.id == row["id"]).values(
                **score_columns(state),
                evidence_json={
                    **row["evidence_json"], SCORE_EVIDENCE: score_evidence(state)
                },
            )
        )
    table = _TABLES["clips"]
    for clip in clips:
        if (clip_state := ledger.empty_clips.get(clip["id"])) is not None:
            connection.execute(
                update(table).where(table.c.id == clip["id"]).values(
                    metadata_json={
                        **clip["metadata_json"], SCORE_EVIDENCE: score_evidence(clip_state)
                    },
                )
            )


def persist_auto_ingest(
    engine: Engine,
    owner: int,
    release: AutoRelease,
    settings: AutoSettings,
    sidecars: PlayerIdentitySidecars,
    *,
    oracle_clip_boundaries: bool,
    condition_sha256: str | None = None,
) -> dict[str, Any]:
    if release.windowed and oracle_clip_boundaries:
        raise ValueError("A detector window release requires observed point boundaries")
    validate_contact_refinement_scope(
        (clip.stream.producer, clip.stream.producer_version) for clip in release.clips
    )
    raw_match = settings.match.to_dict()
    sport = raw_match["rules"]["type"]
    boundaries: BoundaryKind = "oracle_clip" if oracle_clip_boundaries else "observed"
    rule_streams = all(clip.stream.source_kind == "rule" for clip in release.clips)
    spans = [(clip.start, clip.end) for clip in release.clips]
    unique_source_time = [
        not any(
            index != other and start < other_end and other_start < end
            for other, (other_start, other_end) in enumerate(spans)
        )
        for index, (start, end) in enumerate(spans)
    ]
    summary = {
        "input_mode": "auto",
        "oracle_clip_boundaries": oracle_clip_boundaries,
        "event_source": release.clips[0].stream.source_kind,
        "identity_links_sha256": sidecars.links_sha256,
        "court_pair_assignment_version": ASSIGNMENT_VERSION,
        # The ingest measures the shots itself. No later stage would refresh them.
        "geometry_definition_version": DEFINITION_VERSION,
        "match_settings_sha256": settings.sha256,
        "match_format": settings.match_format,
        "initial_score": settings.initial_score,
        "team_a_court_side": settings.team_a_court_side,
        "point_inference": {
            "source": POINT_RULE_SOURCE,
            "boundaries": boundaries,
            "settings": point_inference_settings(boundaries) if rule_streams else None,
            "missing_reason": None
            if rule_streams
            else "point_inference_requires_rule_stream",
        },
        SCORE_EVIDENCE: score_configuration(raw_match["rules"], settings.match.first_server),
        "match_settings_use": {
            "match_format": "point_state_machine_geometry",
            "team_a_court_side": "pair_team_anchor_and_score_reconstruction",
            "rules": "score_reconstruction",
            "initial_score": "score_reconstruction",
            "first_server": "score_reconstruction",
        },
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
    if release.windowed:
        summary["detector_window_release"] = True
    if release.score_gap_before_clip is not None:
        summary["score_gap_before_clip"] = release.score_gap_before_clip
    if condition_sha256 is not None:
        summary["condition_sha256"] = sha256_value(condition_sha256, "replay condition")
    identity = {
        "owner_team_id": owner,
        "dataset_id": release.dataset_id,
        "video_id": release.video_id,
        "match_manifest_sha256": release.manifest_sha256,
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
                        boundaries=boundaries,
                        unique_source_time=unique,
                    ),
                    clip.scene,
                )
                for clip, unique in zip(release.clips, unique_source_time, strict=True)
            ]
            store_auto_linked_clips(
                connection,
                loaded,
                sidecars,
                manifest_sha256=release.manifest_sha256,
                team_a_court_side=settings.team_a_court_side,
            )
            clips = [row for row, _ in loaded]
            assign_rule_teams(connection, [row["id"] for row in clips])
            _store_scores(connection, summary, clips, match_id)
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
        "point_inference": summary["point_inference"],
        SCORE_EVIDENCE: summary[SCORE_EVIDENCE],
    }
