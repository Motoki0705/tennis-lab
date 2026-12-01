"""Relational storage for the selected contact stream of an ingested clip."""

from __future__ import annotations

from sqlalchemy import Connection, insert

from src.tennis_scene.analytics.db.models import EventStream as StreamRow
from src.tennis_scene.analytics.events import EventStream


def insert_stream(
    connection: Connection, *, owner_team_id: int, clip_id: int, stream: EventStream
) -> int:
    table = StreamRow.__table__
    return int(
        connection.execute(
            insert(table)
            .values(
                owner_team_id=owner_team_id,
                clip_id=clip_id,
                source_kind=stream.source_kind,
                producer=stream.producer,
                producer_version=stream.producer_version,
                input_sha256=stream.input_sha256,
                confidence=stream.confidence,
                status=stream.status,
                coverage=[list(bounds) for bounds in stream.coverage],
                provenance_json=stream.provenance,
            )
            .returning(table.c.id)
        ).scalar_one()
    )
