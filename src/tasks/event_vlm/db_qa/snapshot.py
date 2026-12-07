"""Read a single match for offline QA generation."""

from __future__ import annotations

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from src.tennis_scene.analytics.facts.contracts import Scope

if TYPE_CHECKING:
    from src.tennis_scene.analytics.export import Record

SNAPSHOT_VERSION = "event_vlm.analytics_db_snapshot.v2"


def export_snapshot(match_context_id: int, owner_team_id: int | None) -> bytes:
    from src.tennis_scene.analytics.db.connection import analytics_engine
    from src.tennis_scene.analytics.export import json_export_bytes
    from src.tennis_scene.analytics.facts.reader import read_fact_tables

    engine = analytics_engine()
    try:
        with engine.connect() as connection:
            connection.execution_options(
                isolation_level="REPEATABLE READ", postgresql_readonly=True
            )
            tables, scope = read_fact_tables(
                connection,
                match_context_id=match_context_id,
                owner_team_id=owner_team_id,
            )
    finally:
        engine.dispose()
    return json_export_bytes(
        {"schema_version": SNAPSHOT_VERSION, "scope": asdict(scope), "tables": tables}
    )


def load_snapshot(path: Path) -> tuple[dict[str, list[Record]], Scope, str]:
    payload = path.read_bytes()
    data = json.loads(payload)
    if data.get("schema_version") != SNAPSHOT_VERSION:
        raise ValueError(f"Expected a {SNAPSHOT_VERSION} snapshot")
    scope = Scope(**data["scope"])
    if scope.match_context_id is None:
        raise ValueError("A QA snapshot must select a single match context")
    tables: dict[str, list[Record]] = data["tables"]
    return tables, scope, sha256(payload).hexdigest()
