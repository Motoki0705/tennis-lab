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
    stream_events: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in connection.execute(
        select(events.c.event_stream_id, *(events.c[name] for name in _EVENT_CONTENT))
        .where(
            events.c.event_stream_id.in_(stream_rows),
            events.c.owner_team_id == owner_team_id,
        )
        .order_by(events.c.frame, events.c.kind, events.c.source_event_id)
    ).mappings():
        stream_events[row["event_stream_id"]].append(
            {name: row[name] for name in _EVENT_CONTENT}
        )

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


def resolve_stream_evidence(
    value: Any, references: Mapping[int, tuple[str, ...]]
) -> Any:
    """Replace C5 stream-coverage IDs with sorted stable references."""
    if isinstance(value, list):
        return [resolve_stream_evidence(item, references) for item in value]
    if not isinstance(value, dict):
        return value

    result = {
        key: resolve_stream_evidence(item, references) for key, item in value.items()
    }
    evidence = result.get("confirmation_evidence")
    if not isinstance(evidence, dict) or "stream_coverage" not in evidence:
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
