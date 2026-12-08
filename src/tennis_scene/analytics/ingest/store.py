"""Persist one checked release in a transaction keyed by the input hashes."""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import asdict
from typing import Any

from sqlalchemy import Connection, Engine, Table, insert, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.tennis_scene.analytics.db.events import insert_stream
from src.tennis_scene.analytics.db.models import SCHEMA_VERSION, Base
from src.tennis_scene.analytics.events import (
    EventStream,
    StreamEvent,
    coverage_intervals,
)
from src.tennis_scene.analytics.geometry import GeometryEvent
from src.tennis_scene.analytics.ingest.annotation import AnnotatedClip
from src.tennis_scene.analytics.ingest.audit import (
    INGEST_DEFINITION_VERSION,
    PreparedClip,
    PreparedIngest,
    audit_report,
)
from src.tennis_scene.analytics.ingest.score_adapter import POINT_KEY
from src.tennis_scene.human_annotation.project import count_to_dict

_TABLES = Base.metadata.tables


def _insert(connection: Connection, table: Table, values: dict[str, Any]) -> int:
    return int(
        connection.execute(
            insert(table).values(values).returning(table.c.id)
        ).scalar_one()
    )


def annotation_clip_fields(clip: AnnotatedClip, scene_schema_version: int) -> dict[str, Any]:
    return {
        "clip_id": clip.clip_id,
        "clip_name": clip.clip.clip_name,
        "split": clip.split,
        "global_start_sec": clip.global_start_sec,
        "global_end_sec": clip.global_end_sec,
        "fps": clip.clip.fps,
        "num_frames": clip.clip.num_frames,
        "scene_schema_version": scene_schema_version,
        "scene_npz_sha256": clip.provenance["scene_npz"]["sha256"],
        "annotation_sha256": clip.provenance["annotation_provenance"]["annotation_sha256"],
    }


def annotation_clip_metadata(clip: AnnotatedClip) -> dict[str, Any]:
    return {
        **clip.provenance,
        "camera_origins": [
            {
                key: camera[key]
                for key in (
                    "camera_id", "offset_sec", "source_fps",
                    "source_frame_start", "source_frame_end",
                )
                if key in camera
            }
            for camera in clip.clip.cameras
        ],
    }


def _store_clip(
    connection: Connection,
    owner: int,
    match_id: int,
    item: PreparedClip,
    *,
    scene_schema_version: int,
    manifest_sha256: str,
) -> None:
    scored = item.scored
    clip = scored.annotated_clip
    score = scored.confirmed
    local_review = item.manual_attempts
    metadata = {
        **annotation_clip_metadata(clip),
        "human_annotation_score": scored.recorded_score.to_dict()
        if scored.recorded_score is not None
        else None,
        "terminal_annotation_evidence": {
            "cause": item.terminal.cause,
            "clip_id": item.terminal_clip_id,
            "source_event_ids": list(item.terminal.event_ids),
            "missing_reason": item.terminal.missing_reason,
        },
    }
    if scored.point_identity_hold is not None:
        metadata["point_identity_hold"] = scored.point_identity_hold.to_dict()
    if item.manual_point is not None:
        metadata["manual_point_supplement"] = {
            "clip_id": item.manual_point.clip_id,
            "point_key": item.manual_point.point_key,
            "reviewer": item.manual_point.reviewer,
            "note": item.manual_point.note,
            "terminal_cause": item.manual_point.terminal_cause,
            "error_assessment": item.manual_point.error_assessment,
            "start_frame": item.manual_point.start_frame,
            "end_frame": item.manual_point.end_frame,
        }
    clip_pk = _insert(
        connection,
        _TABLES["clips"],
        {
            **annotation_clip_fields(clip, scene_schema_version),
            "owner_team_id": owner,
            "match_context_id": match_id,
            "metadata_json": metadata,
        },
    )
    point_pk = None
    if score is not None:
        assert score.before is not None and scored.score_after is not None
        start = local_review.start_frame if local_review else None
        end = local_review.end_frame if local_review else None
        point_pk = _insert(
            connection,
            _TABLES["points"],
            {
                "owner_team_id": owner,
                "clip_id": clip_pk,
                "match_context_id": match_id,
                "point_key": POINT_KEY,
                "match_point_key": scored.match_point_key,
                "start_frame": start,
                "end_frame": end,
                "completeness": "complete"
                if start is not None and end is not None
                else "unknown",
                "score_status": score.status,
                "score_before_json": count_to_dict(score.before),
                "score_after_json": count_to_dict(scored.score_after),
                "server_team": score.server,
                "winner_team": score.winner,
                "score_source": "projects_json",
                "terminal_cause": item.terminal_cause,
                "terminal_cause_source": item.terminal_cause_source,
                "error_assessment": item.error_assessment,
                "error_assessment_source": item.error_assessment_source,
                "note": score.note,
            },
        )
    point_events = {
        event.source_event_id for event in clip.events
        if event.in_point and scored.score_status != "not_point"
    }
    event_ids = store_annotation_events(
        connection, owner, clip_pk, clip, point_events,
        dict.fromkeys(point_events, point_pk),
        manifest_sha256=manifest_sha256, scene_schema_version=scene_schema_version,
        not_point=scored.score_status == "not_point",
    )
    manual = item.manual_attempts
    if manual is not None and manual.serve_attempts:
        assert point_pk is not None
        values = []
        for index, attempt in enumerate(manual.serve_attempts):
            details = asdict(attempt)
            event_id = details.pop("source_event_id")
            values.append(
                {
                    **details,
                    "owner_team_id": owner,
                    "clip_id": clip_pk,
                    "point_id": point_pk,
                    "ball_event_id": event_ids[event_id]
                    if event_id is not None
                    else None,
                    "attempt_index": index,
                    "source_kind": "manual_confirmed",
                    "evidence_json": {
                        "reviewer": manual.reviewer,
                        "note": manual.note,
                        "source_event_id": event_id,
                    },
                }
            )
        connection.execute(insert(_TABLES["serve_attempts"]), values)


def store_annotation_events(
    connection: Connection,
    owner: int,
    clip_pk: int,
    clip: AnnotatedClip,
    point_events: Set[str],
    points_by_event: Mapping[str, int | None],
    *,
    manifest_sha256: str,
    scene_schema_version: int,
    not_point: bool = False,
) -> dict[str, int]:
    annotation_pin = clip.provenance["event_detection"]["sha256"]
    stream = EventStream(
        "annotation", "detailed_annotation", "2", annotation_pin,
        clip.clip.num_frames, coverage_intervals(clip.coverage),
        tuple(
            StreamEvent(
                GeometryEvent(
                    event.source_event_id, event.frame, event.kind,
                    event.subtype, event.frame_uncertainty, event.court_side or 0,
                    event.status, in_point=event.in_point,
                    excluded_reason=event.excluded_reason,
                ),
                statistical_eligible=event.adopted,
                adopted=event.adopted,
            )
            for event in clip.events
        ),
        provenance={
            "manifest_sha256": manifest_sha256,
            "annotation_sha256": clip.provenance["annotation_provenance"]["annotation_sha256"],
        },
    )
    stream_id = insert_stream(connection, owner_team_id=owner, clip_id=clip_pk, stream=stream)
    event_values = []
    for event, normalized in zip(clip.events, stream.events, strict=True):
        in_point = event.source_event_id in point_events
        event_values.append(
            {
                "owner_team_id": owner,
                "clip_id": clip_pk,
                "point_id": points_by_event.get(event.source_event_id),
                "source_event_id": event.source_event_id,
                "frame": event.frame,
                "time_s": event.frame / clip.clip.fps,
                "frame_uncertainty": event.frame_uncertainty,
                "kind": event.kind,
                "subtype": event.subtype,
                "status": event.status,
                "court_side": event.court_side,
                "event_source": stream.source_kind,
                "event_stream_id": stream_id,
                "statistical_eligible": normalized.statistical_eligible,
                "adopted": event.adopted,
                "in_point": in_point,
                "excluded_reason": event.excluded_reason,
                "provenance_json": {
                    "manifest_sha256": manifest_sha256,
                    "scene_schema_version": scene_schema_version,
                    "scene_npz_sha256": clip.provenance["scene_npz"]["sha256"],
                    "event_component_sha256": clip.provenance["event_detection"][
                        "sha256"
                    ],
                    "event_evidence": event.evidence,
                    "annotation_in_point": event.in_point,
                    "outside_point_reason": (
                        "projects_not_point"
                        if event.adopted and not_point
                        else event.outside_point_reason
                    ),
                },
            }
        )
    event_ids = {}
    if event_values:
        events = _TABLES["ball_events"]
        event_ids = dict(
            connection.execute(
                insert(events).returning(events.c.source_event_id, events.c.id),
                event_values,
            )
            .tuples()
            .all()
        )
    return event_ids


def ensure_ingest_run(
    connection: Connection, identity: dict[str, Any], summary: dict[str, Any]
) -> tuple[int, bool]:
    """Reserve the pinned ingest graph in the caller's transaction."""
    owner = identity["owner_team_id"]
    if connection.scalar(select(_TABLES["teams"].c.id).filter_by(id=owner)) is None:
        raise ValueError(f"Unknown owner team {owner}")
    run = _TABLES["ingest_runs"]
    run_id = connection.scalar(
        pg_insert(run)
        .values(**identity, status="complete", summary_json=summary)
        .on_conflict_do_nothing(constraint="uq_ingest_runs_inputs")
        .returning(run.c.id)
    )
    if run_id is not None:
        return int(run_id), True
    # The unique constraint waits for an identical concurrent transaction.
    existing = connection.execute(select(run).filter_by(**identity)).mappings().one()
    if existing["status"] != "complete" or existing["summary_json"] != summary:
        raise ValueError("Stored ingest run disagrees with the verified input summary")
    return int(existing["id"]), False


def persist_ingest(
    engine: Engine, owner_team_id: int, batch: PreparedIngest, *,
    identity_links_sha256: str | None = None,
) -> dict[str, int]:
    """Insert all rows exactly once, even when identical runs start concurrently."""
    video, release = batch.video, batch.video.release
    summary = audit_report(batch)
    if identity_links_sha256 is not None:
        summary.update(input_mode="hybrid", identity_links_sha256=identity_links_sha256)
    identity = {
        "owner_team_id": owner_team_id,
        "dataset_id": release.dataset_id,
        "video_id": release.video_id,
        "match_manifest_sha256": release.manifest_sha256,
        "projects_json_sha256": video.projects_sha256,
        "manual_supplement_sha256": batch.manual_supplement_sha256,
        "derived_inputs_sha256": identity_links_sha256,
        "schema_version": SCHEMA_VERSION,
        "definition_version": INGEST_DEFINITION_VERSION,
    }
    matches = _TABLES["match_contexts"]
    with engine.begin() as connection:
        run_id, created = ensure_ingest_run(connection, identity, summary)
        if not created:
            match_id = connection.execute(
                select(matches.c.id).where(
                    matches.c.owner_team_id == owner_team_id,
                    matches.c.ingest_run_id == run_id,
                    matches.c.match_key == release.video_id,
                )
            ).scalar_one_or_none()
            if match_id is None:
                raise ValueError(f"Stored ingest run {run_id} has no match context")
        else:
            raw_match = video.match.to_dict()
            match_id = _insert(
                connection,
                matches,
                {
                    "owner_team_id": owner_team_id,
                    "ingest_run_id": run_id,
                    "dataset_id": release.dataset_id,
                    "video_id": release.video_id,
                    "match_key": release.video_id,
                    "sport_type": raw_match["rules"]["type"],
                    "rules_json": raw_match["rules"],
                    "side_a_name": video.match.side_a,
                    "side_b_name": video.match.side_b,
                    "first_server": video.match.first_server,
                    "time_conversion_json": {
                        "convention": "local_time = global_time + offset_sec",
                        "sources": list(video.sources),
                    },
                },
            )
            for clip in batch.clips:
                _store_clip(
                    connection,
                    owner_team_id,
                    match_id,
                    clip,
                    scene_schema_version=release.scene_schema_version,
                    manifest_sha256=release.manifest_sha256,
                )
    return {"ingest_run_id": int(run_id), "match_context_id": int(match_id)}
