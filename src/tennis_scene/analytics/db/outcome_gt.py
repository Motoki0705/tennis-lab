"""Persist the frozen point outcome GT against the points of a pinned ingest run.

The reference is a development and evaluation input. Its rows keep their GT
source kind and are never stored as manual or Auto observations.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, RowMapping, insert, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.ingest.input_files import json_object, sha256_value
from src.tennis_scene.analytics.ingest.score_adapter import POINT_KEY
from src.tennis_scene.analytics.outcome_gt.serve_evidence import (
    ServeObservation,
    classify_serve_attempts,
    read_serve_observations,
)
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    GT_FAULT_CAUSES,
    GT_SCHEMA,
    GT_TERMINAL_CAUSES,
    GT_VERSION,
)
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    ClipTimeline,
    GroundTruthFile,
    GroundTruthPoint,
    parse_ground_truth,
)

ADAPTER_VERSION = "point_outcome_gt_store.v2"
_TABLES = Base.metadata.tables
_LABEL_FIELDS = (
    "point_id",
    "point_key",
    "match_point_key",
    "terminal_cause",
    "cause_detail",
    "undetermined_reason",
    "deciding_contact_event_id",
    "deciding_contact_side",
    "terminal_event_id",
    "terminal_frame",
    "terminal_time_s",
    "winner_team",
    "winner_side",
    "winner_consistency",
    "confidence",
    "label_source_kind",
    "reviewer",
    "rationale",
    "evidence_json",
)
_ATTEMPT_FIELDS = (
    "attempt_index",
    "serve_number",
    "replay_index",
    "result",
    "fault_cause",
    "ball_event_id",
    "result_basis",
    "result_evidence_json",
)


@dataclass(frozen=True, slots=True)
class _StoredEvent:
    id: int
    source_event_id: str
    frame: int
    kind: str
    subtype: str | None
    in_point: bool
    court_side: int | None


@dataclass(frozen=True, slots=True)
class _StoredClip:
    row: RowMapping
    point: RowMapping
    events: dict[str, _StoredEvent]
    timeline: ClipTimeline


def _release_lineage(
    benchmark: Path, manifest_sha256: str, annotation_manifest_sha256: str
) -> str:
    """Resolve the GT's annotation pin against the pinned release manifest."""
    raw = (benchmark / "manifest.json").read_bytes()
    if sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("Release manifest SHA-256 differs from --manifest-sha256")
    if annotation_manifest_sha256 == manifest_sha256:
        return "same_release"
    manifest = json_object(raw, "release manifest")
    base = manifest.get("base")
    if isinstance(base, dict):
        if base.get("manifest_sha256") == annotation_manifest_sha256:
            return "base_release"
        if (
            manifest.get("benchmark_id") == "meiji_4cam/multiview-v6"
            and manifest.get("pilot") is False
            and manifest.get("scene_schema_version") == 5
            and base.get("v4_manifest_sha256") == annotation_manifest_sha256
        ):
            return "base_release"
    raise ValueError(
        "Outcome GT annotation pin is neither the ingested release nor its base"
    )


def _stored_clips(
    connection: Connection, owner_team_id: int, ingest_run_id: int
) -> dict[str, _StoredClip]:
    matches, clips, points, events = (
        _TABLES[name] for name in ("match_contexts", "clips", "points", "ball_events")
    )
    clip_rows = (
        connection.execute(
            select(clips)
            .join(matches, matches.c.id == clips.c.match_context_id)
            .where(
                matches.c.owner_team_id == owner_team_id,
                matches.c.ingest_run_id == ingest_run_id,
                clips.c.owner_team_id == owner_team_id,
            )
            .order_by(clips.c.id)
        )
        .mappings()
        .all()
    )
    if not clip_rows:
        raise ValueError(f"Ingest run {ingest_run_id} has no clips")
    ids = [row["id"] for row in clip_rows]
    point_rows = (
        connection.execute(
            select(points).where(
                points.c.owner_team_id == owner_team_id,
                points.c.clip_id.in_(ids),
                points.c.point_key == POINT_KEY,
            )
        )
        .mappings()
        .all()
    )
    by_clip_point = {row["clip_id"]: row for row in point_rows}
    by_clip_events: dict[int, dict[str, _StoredEvent]] = {key: {} for key in ids}
    for row in connection.execute(
        select(events).where(
            events.c.owner_team_id == owner_team_id,
            events.c.clip_id.in_(ids),
            events.c.adopted_in_v4.is_(True),
        )
    ).mappings():
        by_clip_events[row["clip_id"]][row["source_event_id"]] = _StoredEvent(
            row["id"],
            row["source_event_id"],
            row["frame"],
            row["kind"],
            row["subtype"],
            row["in_point"],
            row["court_side"],
        )
    stored = {}
    for clip in clip_rows:
        point = by_clip_point.get(clip["id"])
        if point is None:
            raise ValueError(f"{clip['clip_id']}: no ingested point for the GT row")
        cameras = frozenset(
            camera["camera_id"] for camera in clip["metadata_json"]["camera_origins"]
        )
        clip_events = by_clip_events[clip["id"]]
        stored[clip["clip_id"]] = _StoredClip(
            clip,
            point,
            clip_events,
            ClipTimeline(
                clip["clip_id"],
                clip["num_frames"],
                clip["fps"],
                cameras,
                point["match_point_key"],
                point["winner_team"] if point["score_status"] == "confirmed" else None,
                tuple(sorted(clip_events.values(), key=lambda event: event.frame)),
            ),
        )
    return stored


def _event_id(clip: _StoredClip, source_event_id: str | None) -> int | None:
    return clip.events[source_event_id].id if source_event_id is not None else None


def _label_values(point: GroundTruthPoint, clip: _StoredClip) -> dict[str, Any]:
    return {
        "point_id": clip.point["id"],
        "point_key": point.point_key,
        "match_point_key": point.match_point_key,
        "terminal_cause": GT_TERMINAL_CAUSES[point.terminal_cause],
        "cause_detail": point.cause_detail,
        "undetermined_reason": point.undetermined_reason,
        "deciding_contact_event_id": _event_id(clip, point.deciding_contact_event_id),
        "deciding_contact_side": point.deciding_contact_side,
        "terminal_event_id": _event_id(clip, point.terminal_event_id),
        "terminal_frame": point.terminal_frame,
        "terminal_time_s": point.terminal_time_s,
        "winner_team": point.winner_team,
        "winner_side": point.winner_side,
        "winner_consistency": point.winner_consistency,
        "confidence": point.confidence,
        "label_source_kind": point.provenance,
        "reviewer": point.reviewer,
        "rationale": point.rationale,
        "evidence_json": {
            "cameras": list(point.evidence_cameras),
            "frames": list(point.evidence_frames),
        },
    }


def _attempt_values(
    point: GroundTruthPoint,
    clip: _StoredClip,
    observed: dict[str, ServeObservation] | None,
) -> list[dict[str, Any]]:
    return [
        {
            "attempt_index": index,
            "serve_number": attempt.serve_number,
            "replay_index": attempt.replay_index,
            "result": attempt.result,
            "fault_cause": GT_FAULT_CAUSES[attempt.fault_cause]
            if attempt.fault_cause is not None
            else None,
            "ball_event_id": _event_id(clip, attempt.source_event_id),
            "result_basis": evidence.basis.value,
            "result_evidence_json": {
                "ball_event_ids": [
                    clip.events[event_id].id for event_id in evidence.event_ids
                ],
                **({"reason": evidence.reason} if evidence.reason else {}),
            },
        }
        for index, (attempt, evidence) in enumerate(
            zip(
                point.serve_attempts,
                classify_serve_attempts(point, clip.timeline, observed),
                strict=True,
            )
        )
    ]


def _summary(reference: GroundTruthFile, lineage: str) -> dict[str, Any]:
    points = reference.reference.points.values()
    attempts = [attempt for point in points for attempt in point.serve_attempts]
    return {
        "points": len(points),
        "lineage": lineage,
        "terminal_causes": dict(
            sorted(Counter(point.terminal_cause for point in points).items())
        ),
        "cause_details": dict(
            sorted(
                Counter(
                    point.cause_detail for point in points if point.cause_detail
                ).items()
            )
        ),
        "label_source_kinds": dict(
            sorted(Counter(point.provenance for point in points).items())
        ),
        "confidence": dict(
            sorted(Counter(point.confidence for point in points).items())
        ),
        "terminal_causes_by_confidence": {
            confidence: dict(
                sorted(
                    Counter(
                        point.terminal_cause
                        for point in points
                        if point.confidence == confidence
                    ).items()
                )
            )
            for confidence in sorted({point.confidence for point in points})
        },
        "serve_attempts": len(attempts),
        "serve_results": dict(
            sorted(Counter(attempt.result for attempt in attempts).items())
        ),
        "serve_fault_causes": dict(
            sorted(
                Counter(
                    GT_FAULT_CAUSES[attempt.fault_cause]
                    for attempt in attempts
                    if attempt.fault_cause is not None
                ).items()
            )
        ),
    }


def _stored_rows(
    connection: Connection, owner_team_id: int, release_id: int
) -> dict[int, tuple[dict[str, Any], list[dict[str, Any]]]]:
    labels = _TABLES["point_outcome_gt_labels"]
    attempts = _TABLES["point_outcome_gt_serve_attempts"]
    stored: dict[int, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    label_ids = {}
    for row in connection.execute(
        select(labels).where(
            labels.c.owner_team_id == owner_team_id, labels.c.release_id == release_id
        )
    ).mappings():
        stored[row["point_id"]] = ({key: row[key] for key in _LABEL_FIELDS}, [])
        label_ids[row["id"]] = row["point_id"]
    for row in connection.execute(
        select(attempts)
        .where(
            attempts.c.owner_team_id == owner_team_id,
            attempts.c.label_id.in_(label_ids),
        )
        .order_by(attempts.c.label_id, attempts.c.attempt_index)
    ).mappings():
        stored[label_ids[row["label_id"]]][1].append(
            {key: row[key] for key in _ATTEMPT_FIELDS}
        )
    return stored


def store_outcome_gt(
    connection: Connection,
    gt_path: Path,
    *,
    gt_sha256: str,
    benchmark: Path,
    manifest_sha256: str,
    ingest_run_id: int,
    owner_team_id: int,
    serve_observations: Path | None = None,
    serve_observations_sha256: str | None = None,
) -> dict[str, Any]:
    """Store one row per ingested clip once, or confirm that the stored copy matches."""
    expected_gt = sha256_value(gt_sha256, "terminal-gt-sha256")
    pin = sha256_value(manifest_sha256, "manifest-sha256")
    raw = gt_path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected_gt:
        raise ValueError("Outcome GT SHA-256 differs from --terminal-gt-sha256")
    runs = _TABLES["ingest_runs"]
    run = (
        connection.execute(
            select(runs).where(
                runs.c.id == ingest_run_id, runs.c.owner_team_id == owner_team_id
            )
        )
        .mappings()
        .one_or_none()
    )
    if run is None:
        raise ValueError(f"No ingest run {ingest_run_id} in the requested scope")
    if run["v4_manifest_sha256"] != pin:
        raise ValueError("Manifest SHA-256 disagrees with the selected ingest run")
    clips = _stored_clips(connection, owner_team_id, ingest_run_id)
    reference = parse_ground_truth(
        raw, gt_path.name, (clip.timeline for clip in clips.values())
    )
    if (reference.dataset_id, reference.video_id) != (
        run["dataset_id"],
        run["video_id"],
    ):
        raise ValueError("Outcome GT dataset or video differs from the ingest run")
    if reference.projects_sha256 != run["projects_json_sha256"]:
        raise ValueError("Outcome GT projects.json pin differs from the ingest run")
    lineage = _release_lineage(benchmark, pin, reference.annotation_manifest_sha256)
    observations, observations_pin = read_serve_observations(
        serve_observations,
        serve_observations_sha256,
        gt_sha256=digest,
        video_id=reference.video_id,
    )
    if observations is not None and not observations.keys() <= clips.keys():
        raise ValueError("Serve observations contain an unknown GT clip")
    expected = {
        clips[clip_id].point["id"]: (
            _label_values(point, clips[clip_id]),
            _attempt_values(
                point,
                clips[clip_id],
                observations.get(clip_id, {}) if observations is not None else None,
            ),
        )
        for clip_id, point in reference.reference.points.items()
    }
    summary = _summary(reference, lineage)
    summary["serve_result_bases"] = dict(
        sorted(
            Counter(
                attempt["result_basis"]
                for _, attempts in expected.values()
                for attempt in attempts
            ).items()
        )
    )
    identity = {
        "owner_team_id": owner_team_id,
        "ingest_run_id": ingest_run_id,
        "gt_schema": GT_SCHEMA,
        "gt_version": GT_VERSION,
    }
    content = {
        "dataset_id": run["dataset_id"],
        "video_id": run["video_id"],
        "gt_sha256": digest,
        "protocol": reference.reference.protocol,
        "annotation_manifest_sha256": reference.annotation_manifest_sha256,
        "projects_json_sha256": reference.projects_sha256,
        "serve_observations_sha256": observations_pin,
        "release_manifest_sha256": pin,
        "release_lineage": lineage,
        "adapter_version": ADAPTER_VERSION,
        "summary_json": summary,
    }
    releases = _TABLES["point_outcome_gt_releases"]
    # The unique version waits for an identical concurrent transaction.
    release_id = connection.execute(
        pg_insert(releases)
        .values(**identity, **content)
        .on_conflict_do_nothing(constraint="uq_point_outcome_gt_releases_version")
        .returning(releases.c.id)
    ).scalar_one_or_none()
    created = release_id is not None
    if release_id is None:
        existing = (
            connection.execute(select(releases).filter_by(**identity)).mappings().one()
        )
        changed = sorted(
            key for key, value in content.items() if existing[key] != value
        )
        if changed:
            raise ValueError(
                "Stored outcome GT of the same version differs: " + ", ".join(changed)
            )
        release_id = existing["id"]
        if _stored_rows(connection, owner_team_id, release_id) != expected:
            raise ValueError("Stored outcome GT rows differ from the pinned file")
    else:
        labels = _TABLES["point_outcome_gt_labels"]
        attempts = _TABLES["point_outcome_gt_serve_attempts"]
        for clip_id in sorted(reference.reference.points):
            clip = clips[clip_id]
            label, serve_attempts = expected[clip.point["id"]]
            label_id = connection.execute(
                insert(labels)
                .values(
                    owner_team_id=owner_team_id,
                    release_id=release_id,
                    clip_id=clip.row["id"],
                    **label,
                )
                .returning(labels.c.id)
            ).scalar_one()
            if serve_attempts:
                connection.execute(
                    insert(attempts),
                    [
                        {
                            "owner_team_id": owner_team_id,
                            "label_id": label_id,
                            "clip_id": clip.row["id"],
                            **attempt,
                        }
                        for attempt in serve_attempts
                    ],
                )
    return {
        "point_outcome_gt_release_id": int(release_id),
        "created": created,
        "ingest_run_id": ingest_run_id,
        "gt_sha256": digest,
        "release_manifest_sha256": pin,
        "annotation_manifest_sha256": reference.annotation_manifest_sha256,
        "projects_json_sha256": reference.projects_sha256,
        "serve_observations_sha256": observations_pin,
        "adapter_version": ADAPTER_VERSION,
        **summary,
    }
