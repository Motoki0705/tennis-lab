"""Resolve persisted C5 stream evidence by clip identity and observation content."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from sqlalchemy import Connection, select

from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.point_outcome.inputs import digest_json

_TABLES = Base.metadata.tables
_STREAM_CONTENT = (
    "source_kind",
    "producer",
    "producer_version",
    "input_sha256",
    "confidence",
    "status",
    "coverage",
    "provenance_json",
)
_EVENT_CONTENT = (
    "source_event_id",
    "frame",
    "time_s",
    "frame_uncertainty",
    "kind",
    "subtype",
    "status",
    "court_side",
    "event_source",
    "statistical_eligible",
    "confidence",
    "adopted_in_v4",
    "in_point",
    "excluded_reason",
    "provenance_json",
)

StreamFingerprint = tuple[str, str, str]
EvidenceReference = tuple[str, ...]
ExcludedUnitReferences = dict[str, dict[int, EvidenceReference]]


def _read_point_references(
    connection: Connection, match_context_id: int, owner_team_id: int,
) -> dict[int, EvidenceReference]:
    points, clips = _TABLES["points"], _TABLES["clips"]
    return {
        row["id"]: (row["clip_id"], row["point_key"])
        for row in connection.execute(
            select(points.c.id, clips.c.clip_id, points.c.point_key)
            .join(clips, points.c.clip_id == clips.c.id)
            .where(
                points.c.match_context_id == match_context_id,
                points.c.owner_team_id == owner_team_id,
            )
        ).mappings()
    }


def read_stream_fingerprints(
    connection: Connection,
    *,
    match_context_id: int,
    owner_team_id: int,
) -> dict[int, StreamFingerprint]:
    """Hash each stream and its logical event sequence in a database snapshot."""
    streams, clips, events = (
        _TABLES[name] for name in ("event_streams", "clips", "ball_events")
    )
    stream_rows = {
        row["id"]: dict(row)
        for row in connection.execute(
            select(
                streams.c.id,
                clips.c.clip_id,
                *(streams.c[name] for name in _STREAM_CONTENT),
            )
            .select_from(streams.join(clips, streams.c.clip_id == clips.c.id))
            .where(
                clips.c.match_context_id == match_context_id,
                streams.c.owner_team_id == owner_team_id,
            )
        ).mappings()
    }
    point_refs = _read_point_references(connection, match_context_id, owner_team_id)
    stream_events: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in connection.execute(
        select(
            events.c.event_stream_id, events.c.point_id,
            *(events.c[name] for name in _EVENT_CONTENT),
        )
        .where(
            events.c.event_stream_id.in_(stream_rows),
            events.c.owner_team_id == owner_team_id,
        )
        .order_by(events.c.frame, events.c.kind, events.c.source_event_id)
    ).mappings():
        point = row["point_id"]
        if point is not None and point not in point_refs:
            raise ValueError(f"Unresolved stream event point ID: {point}")
        stream_events[row["event_stream_id"]].append({
            **{name: row[name] for name in _EVENT_CONTENT},
            "point": point_refs[point] if point is not None else None,
        })

    return {
        stream_id: (
            row["clip_id"],
            row["source_kind"],
            digest_json(
                {
                    "stream": {name: row[name] for name in _STREAM_CONTENT},
                    "events": stream_events[stream_id],
                }
            ),
        )
        for stream_id, row in stream_rows.items()
    }


def read_excluded_unit_references(
    connection: Connection, *, match_context_id: int, owner_team_id: int,
) -> ExcludedUnitReferences:
    """Resolve C5's point, game, serve and contact exclusions in one ingest scope."""
    clips, events, attempts = (
        _TABLES[name] for name in ("clips", "ball_events", "serve_attempts")
    )
    scope = (
        clips.c.match_context_id == match_context_id,
        clips.c.owner_team_id == owner_team_id,
    )
    point_refs = _read_point_references(connection, match_context_id, owner_team_id)
    shot_refs: dict[int, EvidenceReference] = {
        row["id"]: (row["clip_id"], row["source_event_id"])
        for row in connection.execute(
            select(events.c.id, clips.c.clip_id, events.c.source_event_id)
            .join(clips, events.c.clip_id == clips.c.id)
            .where(*scope, events.c.owner_team_id == owner_team_id, events.c.kind == "shot")
        ).mappings()
    }
    serve_refs: dict[int, EvidenceReference] = {
        row["id"]: (*point_refs[row["point_id"]], str(row["attempt_index"]))
        for row in connection.execute(
            select(attempts.c.id, attempts.c.point_id, attempts.c.attempt_index)
            .where(attempts.c.point_id.in_(point_refs), attempts.c.owner_team_id == owner_team_id)
        ).mappings()
    }
    return {
        "point": point_refs, "game": point_refs, "serve_attempt": serve_refs,
        "shot_attempt": shot_refs, "clip_local_predicted_contact": shot_refs,
    }


def resolve_stream_evidence(
    value: Any, references: Mapping[int, EvidenceReference],
    excluded_unit_references: ExcludedUnitReferences | None = None,
) -> Any:
    """Replace C5 stream and excluded-unit IDs with stable references before comparison."""
    if isinstance(value, list):
        return [
            resolve_stream_evidence(item, references, excluded_unit_references) for item in value
        ]
    if not isinstance(value, dict):
        return value

    result = {
        key: resolve_stream_evidence(item, references, excluded_unit_references)
        for key, item in value.items()
    }
    evidence = result.get("confirmation_evidence")
    if not isinstance(evidence, dict):
        return result
    if "excluded_units" in evidence:
        excluded = evidence["excluded_units"]
        unit = evidence.get("unit")
        if (
            not isinstance(excluded, dict)
            or excluded_unit_references is None
            or not isinstance(unit, str)
            or unit not in excluded_unit_references
        ):
            raise ValueError(f"Invalid C5 excluded unit references for {unit}")
        if excluded:
            unit_references = excluded_unit_references[unit]
            units = {}
            for key, item in excluded.items():
                if not isinstance(key, str) or not key.isascii() or not key.isdecimal() or int(key) not in unit_references:
                    raise ValueError(f"Unresolved C5 excluded {unit} ID: {key}")
                reference = unit_references[int(key)]
                if reference in units:
                    raise ValueError(f"Duplicate C5 excluded {unit} reference")
                units[reference] = item
            evidence["excluded_units"] = [
                {"reference": reference, "evidence": item} for reference, item in sorted(units.items())
            ]
        else:
            evidence["excluded_units"] = []
    if "stream_coverage" not in evidence:
        return result
    coverage = evidence["stream_coverage"]
    if not isinstance(coverage, dict) or not isinstance(
        ids := coverage.get("event_stream_ids"), list
    ):
        raise ValueError("Invalid C5 stream coverage references")
    for stream_id in ids:
        if type(stream_id) is not int or stream_id not in references:
            raise ValueError(f"Unresolved C5 event stream ID: {stream_id}")
    resolved = [references[stream_id] for stream_id in ids]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Duplicate C5 stream coverage reference")
    evidence["stream_coverage"] = {**coverage, "event_stream_ids": sorted(resolved)}
    return result
