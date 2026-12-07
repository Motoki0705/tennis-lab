"""Export record-indexed scene windows with the archive's native coordinates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.audit import Judgment
from src.tennis_scene.analytics.facts.context import Tables
from src.tennis_scene.analytics.facts.contracts import (
    Decision,
    FactKind,
    FactLedger,
    FactRecord,
)
from src.tennis_scene.analytics.facts.readings import Admission
from src.tennis_scene.analytics.facts.score_points import ScorePoints
from src.tennis_scene.analytics.identity.benchmark import (
    IdentityBenchmark,
    IdentityClip,
)
from src.tennis_scene.analytics.ingest.input_files import FileRef

SCENE_EXPORT_VERSION = "analytics_fact_audit_scenes.v1"
_PADDING_SECONDS = 0.5
_INTERVALS = frozenset(
    (FactKind.PLAYER_IDENTITY, FactKind.COURT_PAIR, FactKind.SCORING_TEAM)
)
_LANDINGS = frozenset(
    (
        FactKind.LANDING_RESULT,
        FactKind.LANDING_COURSE,
        FactKind.LANDING_DEPTH,
        FactKind.LANDING_LANE,
    )
)


def masked_coordinates(
    coordinates: NDArray[np.floating],
    valid: NDArray[np.bool_],
) -> list[list[float] | None]:
    if coordinates.shape != (len(valid), 3) or valid.dtype != np.bool_:
        raise ValueError(
            "Expected one SceneResult XYZ vector and validity flag per frame"
        )
    if not np.isfinite(coordinates[valid]).all():
        raise ValueError("Valid SceneResult coordinates must be finite")
    return [
        xyz.tolist() if present else None
        for xyz, present in zip(coordinates, valid, strict=True)
    ]


def _window(
    record: FactRecord,
    clip: Record,
    points: Mapping[int, Record],
    geometry: Mapping[int, Record],
) -> tuple[int, int]:
    subject = record.subject
    point = points.get(subject.point_id, {}) if subject.point_id is not None else {}
    first, last = subject.frame, subject.end_frame
    if first is None:
        first, last = point.get("start_frame"), point.get("end_frame")
    elif last is not None and record.kind in _INTERVALS:
        last -= 1
    elif record.kind in _LANDINGS:
        last = geometry[record.source.row_id].get("first_bounce_frame")
    if first is None:
        first = last if last is not None else 0
        last = last if last is not None else clip["num_frames"] - 1
    if last is None:
        last = first
    if not 0 <= first <= last < clip["num_frames"]:
        raise ValueError(f"{record.id}: invalid scene window {first}..{last}")
    pad = round(clip["fps"] * _PADDING_SECONDS)
    return max(0, first - pad), min(clip["num_frames"], last + pad + 1)


def _video(
    benchmark_root: Path,
    data_root: Path,
    clip: Record,
    cameras: Sequence[Record],
) -> list[Record]:
    origins = {
        row["camera_id"]: row for row in clip["metadata_json"].get("camera_origins", ())
    }
    videos = []
    for camera in sorted(cameras, key=lambda row: row["camera_id"]):
        FileRef.from_manifest(benchmark_root.resolve(), camera)
        source = benchmark_root / camera["path"]
        if camera["num_frames"] != clip["num_frames"] or camera["fps"] != clip["fps"]:
            raise ValueError(f"{clip['clip_id']}: movie and scene timebases differ")
        origin = origins.get(camera["camera_id"])
        videos.append(
            {
                "camera_id": camera["camera_id"],
                "path": source.relative_to(data_root).as_posix(),
                "fps": camera["fps"],
                "frame_offset": 0,
                **({"source_clip_origin": origin} if origin is not None else {}),
            }
        )
    return videos


def _clip_context(
    source: IdentityClip,
    clip: Record,
    events: Sequence[Record],
    videos: list[Record],
) -> Record:
    with source.open_archive() as archive:
        track_ids = archive["player_track_ids"]
        positions = archive["player_position"]
        player_valid = archive["player_valid"]
        if (
            track_ids.shape != (len(positions),)
            or player_valid.shape != positions.shape[:2]
        ):
            raise ValueError(f"{source.clip_id}: invalid SceneResult player arrays")
        players = [
            {
                "local_player_id": int(track_id),
                "xyz_m": masked_coordinates(position, valid),
            }
            for track_id, position, valid in zip(
                track_ids, positions, player_valid, strict=True
            )
        ]
        ball = masked_coordinates(archive["ball_3d"], archive["ball_3d_valid"])
    return {
        "fps": clip["fps"],
        "num_frames": clip["num_frames"],
        "source_start_s": clip["global_start_sec"],
        "scene_sha256": source.scene.sha256,
        "ball_xyz_m": ball,
        "players": players,
        "videos": videos,
        "events": [
            {
                "id": event["id"],
                "source_event_id": event["source_event_id"],
                "kind": event["kind"],
                "subtype": event["subtype"],
                "frame": event["frame"],
                "status": event["status"],
                "in_point": event["in_point"],
            }
            for event in sorted(events, key=lambda row: (row["frame"], row["id"]))
        ],
    }


def _scene_row(
    record: FactRecord,
    result: Judgment | None,
    clip: Record,
    start: int,
    stop: int,
) -> Record:
    subject = record.subject
    return {
        "clip_id": subject.clip_id,
        "split": subject.split,
        "kind": record.kind,
        "decision": record.decision,
        "hold_reason": record.hold_reason,
        **({"hold_origin": asdict(record.hold_origin)} if record.hold_origin is not None else {}),
        **({"hold_origin_missing_reason": record.hold_origin_missing_reason}
           if record.hold_origin_missing_reason is not None else {}),
        "chain": record.chain,
        "blocking_dependencies": record.blocking_dependencies,
        "value": record.value,
        "prediction": asdict(record.prediction)
        if record.prediction is not None
        else None,
        "candidates": [asdict(item) for item in record.candidates],
        "prediction_missing_reason": record.prediction_missing_reason,
        "fact_frame": subject.frame,
        "fact_end_frame": subject.end_frame,
        "fact_event_id": subject.event_id,
        "frame_start": start,
        "frame_stop_exclusive": stop,
        "clip_time_start_s": start / clip["fps"],
        "clip_time_end_s": (stop - 1) / clip["fps"],
        "source_time_start_s": clip["global_start_sec"] + start / clip["fps"],
        "source_time_end_s": clip["global_start_sec"] + (stop - 1) / clip["fps"],
        **(
            {"reference": asdict(result.reference), "correct": result.correct}
            if result
            else {}
        ),
    }


def export_scenes(
    ledger: FactLedger,
    judgments: Mapping[str, Judgment],
    tables: Tables,
    benchmark: IdentityBenchmark,
    clip_videos: Mapping[str, Sequence[Record]],
    benchmark_root: Path,
    data_root: Path,
    *,
    admissions: Mapping[str, Admission] | None = None,
) -> dict[str, Any]:
    clips = {row["id"]: row for row in tables["clips"]}
    score_points = ScorePoints(tables)
    points = {row["id"]: row for row in tables["points"]}
    geometry = {row["id"]: row for row in tables["shot_geometry_features"]}
    by_clip: dict[int, list[Record]] = defaultdict(list)
    for event in tables["ball_events"]:
        by_clip[event["clip_id"]].append(event)
    scenes, contexts = {}, {}
    for record in sorted(ledger.records, key=lambda row: row.id):
        judgment = judgments.get(record.id)
        if record.decision != Decision.HELD and (
            judgment is None or judgment.correct is not False
        ):
            continue
        clip = clips[record.subject.clip_db_id]
        clip_id = record.subject.clip_id
        start, stop = _window(record, clip, points, geometry)
        scenes[record.id] = _scene_row(record, judgment, clip, start, stop)
        if (key := score_points.key(record)) is not None:
            table, row_id = key
            scenes[record.id]["score_sequence_point_id"] = f"{table}/{row_id}"
        if admissions is not None:
            scenes[record.id]["policy"] = admissions[record.id].to_record()
        if clip_id not in contexts:
            videos = _video(
                benchmark_root, data_root, clip, clip_videos[clip_id]
            )
            contexts[clip_id] = _clip_context(
                benchmark.clips[clip_id], clip, by_clip[clip["id"]], videos
            )
    return {
        "schema_version": SCENE_EXPORT_VERSION,
        "scope": asdict(ledger.scope),
        "coordinate_system": "tennis_court_world_m",
        "benchmark_sha256": benchmark.manifest_sha256,
        "records": scenes,
        "clips": contexts,
        "score_sequence_points": score_points.scenes(clips),
    }
