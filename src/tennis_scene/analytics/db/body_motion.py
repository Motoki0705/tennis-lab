"""Persist and read the replay motion of an ingested match's clips."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

from sqlalchemy import Connection, Engine, select

from src.tennis_scene.analytics.body_motion import (
    BODY_MOTION_TABLE,
    BODY_MOTION_VERSION,
    RestSkeleton,
    compress_blocks,
    read_clip_body_motion,
)
from src.tennis_scene.analytics.db.models import Base, Clip, MatchContext
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.statistics_attribution import Row
from src.utils.checksum import dual_sha256

_MOTIONS = Base.metadata.tables[BODY_MOTION_TABLE]


def read_body_motions(connection: Connection, match: Row, clip_ids: Collection[int]) -> dict[int, Row]:
    """The stored motion of each clip that has one, by clip ID."""
    statement = select(_MOTIONS).where(
        _MOTIONS.c.owner_team_id == match["owner_team_id"],
        _MOTIONS.c.match_context_id == match["id"],
        _MOTIONS.c.motion_version == BODY_MOTION_VERSION,
        _MOTIONS.c.clip_id.in_(list(clip_ids)),
    )
    return {row["clip_id"]: dict(row) for row in connection.execute(statement).mappings()}


def store_body_motion(
    engine: Engine,
    benchmark_path: Path,
    *,
    owner_team_id: int,
    ingest_run_id: int,
    manifest_sha256: str,
    body_model: Path,
) -> Row:
    """Extract each ingested clip once and verify a repeated extraction against the saved motion."""
    benchmark = IdentityBenchmark.load(benchmark_path, manifest_sha256)
    skeleton = RestSkeleton.read(body_model)
    model_sha256 = dual_sha256(body_model)
    frames = payload_bytes = stored = 0
    with engine.begin() as connection:
        matches = connection.execute(
            select(MatchContext.id)
            .where(MatchContext.ingest_run_id == ingest_run_id, MatchContext.owner_team_id == owner_team_id)
            .with_for_update()
        ).scalars().all()
        if not matches:
            raise ValueError(f"Ingest run {ingest_run_id} has no match of owner team {owner_team_id}")
        clips = connection.execute(
            select(Clip.__table__).where(Clip.match_context_id.in_(matches)).order_by(Clip.id)
        ).mappings().all()
        for clip in clips:
            source = benchmark.clips[clip["clip_id"]]
            source.validate_ingest(clip)
            if clip["scene_schema_version"] != 5:
                raise ValueError("Body motion requires the ingested SceneResult v5")
            extracted = read_clip_body_motion(source, skeleton)
            motion = extracted.motion
            if motion.frames != clip["num_frames"]:
                raise ValueError(f"{source.clip_id}: body motion and the ingested clip have different lengths")
            row = {
                "owner_team_id": owner_team_id,
                "visibility": clip["visibility"],
                "match_context_id": clip["match_context_id"],
                "clip_id": clip["id"],
                "motion_version": BODY_MOTION_VERSION,
                "frames": motion.frames,
                "players": motion.players,
                "tracks_json": extracted.tracks,
                "evidence_json": {
                    "manifest_sha256": benchmark.manifest_sha256,
                    "scene_sha256": source.scene.sha256,
                    "scene_metadata_sha256": source.metadata.sha256,
                    "body_model_sha256": model_sha256,
                },
                "motion_sha256": extracted.sha256,
            }
            saved = connection.execute(
                select(*(column for column in _MOTIONS.c if column.name in row)).where(
                    _MOTIONS.c.owner_team_id == owner_team_id, _MOTIONS.c.clip_id == clip["id"],
                    _MOTIONS.c.motion_version == BODY_MOTION_VERSION,
                )
            ).mappings().one_or_none()
            if saved is None:
                payload = compress_blocks([motion])
                connection.execute(_MOTIONS.insert().values(**row, payload=payload))
                payload_bytes += len(payload)
                stored += 1
            elif dict(saved) != row:
                raise ValueError(f"{source.clip_id}: saved body motion disagrees with the same pinned inputs")
            frames += motion.frames
    return {
        "motion_version": BODY_MOTION_VERSION,
        "table": BODY_MOTION_TABLE,
        "ingest_run_id": ingest_run_id,
        "clips": len(clips),
        "stored": stored,
        "frames": frames,
        "stored_payload_bytes": payload_bytes,
        "body_model_sha256": model_sha256,
    }
