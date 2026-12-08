"""Persist estimates against the adopted shots of a pinned ingest run."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, RowMapping, func, or_, select
from sqlalchemy.dialects.postgresql import insert

from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.hitter import (
    DEFAULT_THRESHOLDS,
    HitterScene,
    estimate_hitter,
)
from src.tennis_scene.analytics.identity.benchmark import (
    IdentityBenchmark,
    IdentityClip,
)

_TABLES = Base.metadata.tables
_KEY_FIELDS = ("owner_team_id", "ball_event_id", "rule_version")


def _make_clip_rows(
    clip: IdentityClip,
    events: dict[str, RowMapping],
    owner_team_id: int,
    manifest_sha256: str,
) -> list[dict[str, Any]]:
    with clip.open_archive() as archive:
        shots = [event for event in clip.event_signatures(archive) if event[2] == "shot"]
        scene = HitterScene.from_archive(archive)
    component_sha256 = clip.component.sha256
    if len(scene.ball) != clip.frames or events.keys() != {shot[0] for shot in shots}:
        raise ValueError(f"{clip.clip_id}: ingested shot IDs or timeline differ from the adopted scene")
    rows = []
    for event_id, frame, _, subtype, status, uncertainty, side in shots:
        event = events[event_id]
        source = f"{clip.clip_id}/{event_id}"
        expected = {
            "frame": frame,
            "kind": "shot",
            "subtype": subtype,
            "status": status,
            "frame_uncertainty": uncertainty,
            "court_side": side,
        }
        mismatches = [
            field for field, value in expected.items() if event[field] != value
        ]
        if mismatches:
            raise ValueError(
                f"{source}: ingested shot differs from adopted scene: {', '.join(mismatches)}"
            )
        provenance = event["provenance_json"]
        if (
            "event_component_sha256" in provenance
            and provenance["event_component_sha256"] != component_sha256
        ):
            raise ValueError(
                f"{source}: ingested shot event component SHA-256 differs from adopted scene"
            )
        estimate = estimate_hitter(
            scene,
            frame=frame,
            frame_uncertainty=uncertainty,
            court_side=side,
        ).to_record()
        estimate["evidence_json"].update(
            {
                "source": "rule",
                "clip_id": clip.clip_id,
                "source_event_id": event_id,
                "v4_manifest_sha256": manifest_sha256,
                "scene_npz_sha256": clip.scene.sha256,
                "event_component_sha256": component_sha256,
            }
        )
        rows.append(
            {
                "owner_team_id": owner_team_id,
                "ball_event_id": event["id"],
                "visibility": event["visibility"],
                **estimate,
            }
        )
    return rows


def _upsert(connection: Connection, rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    table = _TABLES["shot_hitter_estimates"]
    statement = insert(table)
    updates = {
        name: statement.excluded[name] for name in rows[0] if name not in _KEY_FIELDS
    }
    statement = statement.on_conflict_do_update(
        index_elements=list(_KEY_FIELDS),
        set_={**updates, "updated_at": func.now()},
        where=or_(
            *(table.c[name].is_distinct_from(value) for name, value in updates.items())
        ),
    )
    return len(
        connection.execute(statement.returning(table.c.id), rows).scalars().all()
    )


def store_hitters(
    connection: Connection,
    benchmark_root: Path,
    *,
    ingest_run_id: int,
    owner_team_id: int,
    manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a run and store the current rule's rows in the caller's transaction."""
    runs = _TABLES["ingest_runs"]
    matches = _TABLES["match_contexts"]
    clips = _TABLES["clips"]
    events = _TABLES["ball_events"]
    run = (
        connection.execute(
            select(runs)
            .where(runs.c.id == ingest_run_id, runs.c.owner_team_id == owner_team_id)
            .with_for_update()
        )
        .mappings()
        .one_or_none()
    )
    if run is None:
        raise ValueError(
            f"Ingest run {ingest_run_id} was not found for team {owner_team_id}"
        )
    if run["summary_json"].get("input_mode") == "auto":
        raise ValueError("Auto hitters are derived from the pinned observation stream at ingest")
    ingest_pin = run["v4_manifest_sha256"]
    if manifest_sha256 is not None and manifest_sha256 != ingest_pin:
        raise ValueError("The hitter manifest SHA-256 must match the ingest run")
    clip_rows = (
        connection.execute(
            select(clips)
            .join(matches, matches.c.id == clips.c.match_context_id)
            .where(
                matches.c.ingest_run_id == ingest_run_id,
                clips.c.owner_team_id == owner_team_id,
            )
            .order_by(clips.c.id)
            .with_for_update(read=True)
        )
        .mappings()
        .all()
    )
    identity = IdentityBenchmark.load(benchmark_root, ingest_pin)
    if identity.dataset_id != run["dataset_id"] or identity.dataset_id != run["video_id"]:
        raise ValueError("Ingest and hitters must belong to the same match")
    if len(clip_rows) != len(identity.clips) or {row["clip_id"] for row in clip_rows} != identity.clips.keys():
        raise ValueError("Ingest clips differ from the match hitter inventory")
    shot_rows = connection.execute(
        select(events)
        .where(
            events.c.owner_team_id == owner_team_id,
            events.c.clip_id.in_([row["id"] for row in clip_rows]),
            events.c.kind == "shot",
            events.c.adopted_in_v4.is_(True),
        )
        .order_by(events.c.id)
        .with_for_update(read=True)
    ).mappings()
    by_clip: dict[int, dict[str, RowMapping]] = defaultdict(dict)
    for event in shot_rows:
        by_clip[event["clip_id"]][event["source_event_id"]] = event

    rows = []
    for row in clip_rows:
        clip_id = row["clip_id"]
        clip = identity.clips[clip_id]
        clip.validate_ingest(row)
        rows.extend(_make_clip_rows(clip, by_clip[row["id"]], owner_team_id, ingest_pin))

    changed = _upsert(connection, rows)
    counts = Counter(row["resolution_status"] for row in rows)
    return {
        "ingest_run_id": ingest_run_id,
        "owner_team_id": owner_team_id,
        "clips": len(clip_rows),
        "total_shots": len(rows),
        "rows_changed": changed,
        "rule_version": DEFAULT_THRESHOLDS.rule_version,
        "resolved_count": counts["resolved"],
        "ambiguous_count": counts["ambiguous"],
        "unresolved_count": counts["unresolved"],
    }
