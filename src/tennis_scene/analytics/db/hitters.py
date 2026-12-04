"""Persist estimates against the adopted shots of a pinned ingest run."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import Connection, RowMapping, func, or_, select
from sqlalchemy.dialects.postgresql import insert

from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.hitter import (
    DEFAULT_THRESHOLDS,
    HitterScene,
    estimate_hitter,
)
from src.tennis_scene.analytics.hitter_v4 import V4Benchmark, V4Clip, V4Shot
from src.tennis_scene.analytics.identity.benchmark import (
    IdentityBenchmark,
    IdentityClip,
)

_TABLES = Base.metadata.tables
_KEY_FIELDS = ("owner_team_id", "ball_event_id", "rule_version")


def _make_clip_rows(
    clip: V4Clip | IdentityClip,
    events: dict[str, RowMapping],
    owner_team_id: int,
    manifest_sha256: str,
) -> list[dict[str, Any]]:
    if isinstance(clip, IdentityClip):
        with clip.open_archive() as archive:
            shots = [
                V4Shot(event_id, frame, subtype, status, uncertainty, side)
                for event_id, frame, kind, subtype, status, uncertainty, side in clip.event_signatures(
                    archive
                )
                if kind == "shot"
            ]
            scene = HitterScene.from_archive(archive)
    else:
        with np.load(clip.scene.verify(), allow_pickle=False) as archive:
            shots = clip.shots(archive)
            scene = HitterScene.from_archive(archive)
    return _rows_from_scene(clip, scene, shots, events, owner_team_id, manifest_sha256)


def _rows_from_scene(
    clip: V4Clip | IdentityClip,
    scene: HitterScene,
    shots: list[V4Shot],
    events: dict[str, RowMapping],
    owner_team_id: int,
    manifest_sha256: str,
) -> list[dict[str, Any]]:
    if isinstance(clip, IdentityClip):
        source_version = "v5"
        component_sha256 = clip.component.sha256
    else:
        source_version = "V4"
        component_sha256 = clip.event_component.sha256
    if len(scene.ball) != clip.frames or events.keys() != {
        shot.source_event_id for shot in shots
    }:
        raise ValueError(
            f"{clip.clip_id}: ingested shot IDs or scene timeline disagree with {source_version}"
        )
    rows = []
    for shot in shots:
        event = events[shot.source_event_id]
        source = f"{clip.clip_id}/{shot.source_event_id}"
        expected = {
            "frame": shot.frame,
            "kind": "shot",
            "subtype": shot.subtype,
            "status": shot.status,
            "frame_uncertainty": shot.frame_uncertainty,
            "court_side": shot.court_side,
        }
        mismatches = [
            field for field, value in expected.items() if event[field] != value
        ]
        if mismatches:
            raise ValueError(
                f"{source}: ingested shot differs from {source_version}: {', '.join(mismatches)}"
            )
        provenance = event["provenance_json"]
        if (
            "event_component_sha256" in provenance
            and provenance["event_component_sha256"] != component_sha256
        ):
            raise ValueError(
                f"{source}: ingested shot event component SHA-256 differs from {source_version}"
            )
        estimate = estimate_hitter(
            scene,
            frame=shot.frame,
            frame_uncertainty=shot.frame_uncertainty,
            court_side=shot.court_side,
        ).to_record()
        estimate["evidence_json"].update(
            {
                "source": "rule",
                "clip_id": clip.clip_id,
                "source_event_id": shot.source_event_id,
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
    video_id = run["video_id"]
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
    versions = {row["scene_schema_version"] for row in clip_rows}
    clips_by_name: dict[str, V4Clip | IdentityClip]
    if versions == {5}:
        if manifest_sha256 is None:
            raise ValueError(
                "SceneResult v5 hitter requires an explicit --manifest-sha256"
            )
        identity = IdentityBenchmark.load(benchmark_root, ingest_pin)
        dataset_id = identity.dataset_id
        clips_by_name = dict(identity.clips)
    else:
        benchmark = V4Benchmark.load(benchmark_root, ingest_pin)
        dataset_id = benchmark.benchmark_id.split("/")[0]
        clips_by_name = dict(benchmark.clips)
    if dataset_id != run["dataset_id"]:
        raise ValueError("Ingest run and hitter manifest have different dataset IDs")
    expected_clips = {
        clip_id: clip
        for clip_id, clip in clips_by_name.items()
        if clip_id.split("/")[0] == video_id
    }
    if not expected_clips:
        raise ValueError(f"Hitter manifest has no clips for video {video_id!r}")
    actual_clips = {row["clip_id"] for row in clip_rows}
    if len(actual_clips) != len(clip_rows):
        raise ValueError("An ingest run must have distinct V4 clip IDs")
    if actual_clips != expected_clips.keys():
        missing = sorted(expected_clips.keys() - actual_clips)
        extra = sorted(actual_clips - expected_clips.keys())
        raise ValueError(
            f"Ingested clips differ from V4 for {video_id!r}: missing={missing}, extra={extra}"
        )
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
        clip = expected_clips[clip_id]
        if isinstance(clip, IdentityClip):
            clip.validate_ingest(row)
            rows.extend(
                _make_clip_rows(clip, by_clip[row["id"]], owner_team_id, ingest_pin)
            )
            continue
        if (
            row["scene_schema_version"],
            row["scene_npz_sha256"],
            row["annotation_sha256"],
        ) != (4, clip.scene.sha256, clip.annotation_sha256) or (
            row["num_frames"],
            row["fps"],
            row["split"],
        ) != (clip.frames, clip.fps, clip.split):
            raise ValueError(
                f"{clip_id}: ingested clip does not match the pinned V4 manifest"
            )
        metadata = row["metadata_json"]
        if "event_detection" in metadata:
            component = metadata["event_detection"]
            if (
                not isinstance(component, dict)
                or component.get("sha256") != clip.event_component.sha256
            ):
                raise ValueError(
                    f"{clip_id}: ingested clip event component SHA-256 differs from V4"
                )
        rows.extend(
            _make_clip_rows(clip, by_clip[row["id"]], owner_team_id, ingest_pin)
        )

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
