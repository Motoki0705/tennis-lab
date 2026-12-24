"""Persist and read shot pose samples under the reviewed sequence policy."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from pathlib import Path

from sqlalchemy import Connection, Engine, case, cast, func, select
from sqlalchemy.dialects.postgresql import JSONB, JSONPATH

from src.tennis_scene.analytics.db.models import Base, MatchContext
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.analytics.shot_pose import (
    ShotPoseScene,
    shot_pose_coverage,
    shot_pose_groups,
    shot_pose_rows,
)
from src.tennis_scene.analytics.shot_pose_contract import (
    SHOT_POSE_TABLE,
    SHOT_POSE_VERSION,
)
from src.tennis_scene.analytics.statistics_attribution import Row, Tables
from src.tennis_scene.analytics.statistics_inputs import statistics_input
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.utils.schema.player import COCO_KP_IDX

_SAMPLES = Base.metadata.tables[SHOT_POSE_TABLE]
# The windowed skeleton is read only for the shots a caller draws.
SUMMARY_COLUMNS = tuple(column for column in _SAMPLES.c if column.name != "skeleton_json")
_SKELETON = _SAMPLES.c.skeleton_json
_HIP_PATH = f"$.frames[*][{COCO_KP_IDX['left_hip']}, {COCO_KP_IDX['right_hip']}]"
# The contact form needs the hips of every shot, a small part of the skeleton.
_HIP_WINDOW = case(
    (_SKELETON.is_not(None), func.jsonb_build_object(
        "start_frame", _SKELETON["start_frame"],
        "positions", func.jsonb_path_query_array(_SKELETON, cast(_HIP_PATH, JSONPATH), type_=JSONB),
        type_=JSONB,
    )),
).label("hip_window")


def read_shot_pose_rows(
    connection: Connection, match: Row, input_sha256: str, *,
    ball_event_ids: Collection[int] | None = None, include_skeleton: bool = False,
) -> list[Row]:
    """Saved rows in event order, each with the ``hip_window`` that ``contact_form`` reads."""
    columns = tuple(_SAMPLES.c) if include_skeleton else SUMMARY_COLUMNS
    statement = select(*columns, _HIP_WINDOW).where(
        _SAMPLES.c.owner_team_id == match["owner_team_id"],
        _SAMPLES.c.match_context_id == match["id"],
        _SAMPLES.c.input_sha256 == input_sha256,
    )
    if ball_event_ids is not None:
        statement = statement.where(_SAMPLES.c.ball_event_id.in_(list(ball_event_ids)))
    return [dict(row) for row in connection.execute(statement.order_by(_SAMPLES.c.ball_event_id)).mappings()]


def _extract(tables: Tables, benchmark: IdentityBenchmark, policy: InputPolicy) -> tuple[list[Row], int]:
    data = statistics_input(tables, input_policy=policy)

    def scene(clip: Row) -> ShotPoseScene:
        source = benchmark.clips[clip["clip_id"]]
        source.validate_ingest(clip)
        if clip["scene_schema_version"] != 5:
            raise ValueError("Shot pose requires the ingested SceneResult v5")
        return ShotPoseScene.read(source)

    rows, secondary = shot_pose_rows(tables, data.contacts, scene)
    clips = {row["id"]: row for row in tables["clips"]}
    hitters = {str(row["id"]): row for row in tables["shot_hitter_estimates"]}
    for row in rows:
        clip = clips[row["clip_id"]]
        source = benchmark.clips[clip["clip_id"]]
        estimate = row["evidence_json"]["hitter_estimate_id"]
        if row["hitter_slot"] is not None and hitters[estimate]["evidence_json"].get(
            "scene_npz_sha256"
        ) != source.scene.sha256:
            # A slot index is meaningful only in the archive the hitter was chosen from.
            raise ValueError(f"{source.clip_id}: hitter estimate {estimate} was made from another SceneResult")
        row["visibility"] = clip["visibility"]
        row["pose_version"] = SHOT_POSE_VERSION
        row["evidence_json"]["input"] = {
            "manifest_sha256": benchmark.manifest_sha256,
            "scene_schema_version": clip["scene_schema_version"],
            "scene_sha256": source.scene.sha256,
            "scene_index_sha256": source.scene_index.sha256,
            "scene_metadata_sha256": source.metadata.sha256,
            "pose_version": SHOT_POSE_VERSION,
        }
    return rows, secondary


def store_shot_pose(
    engine: Engine,
    benchmark_path: Path,
    *,
    owner_team_id: int,
    match_context_id: int,
    manifest_sha256: str,
    outcome_gt: OutcomeGtPolicy,
) -> Row:
    """Extract once per pinned input and verify a repeated extraction against the saved rows."""
    from src.tennis_scene.analytics.db.statistics import (
        read_statistics_tables,
        shot_pose_input_sha256,
    )

    benchmark = IdentityBenchmark.load(benchmark_path, manifest_sha256)
    with engine.connect() as connection:
        connection.execution_options(isolation_level="REPEATABLE READ")
        with connection.begin():
            match = connection.execute(
                select(MatchContext.__table__)
                .where(MatchContext.id == match_context_id, MatchContext.owner_team_id == owner_team_id)
                .with_for_update()
            ).mappings().one()
            tables, policy = read_statistics_tables(
                connection, match_context_id, owner_team_id, REVIEWED_SEQUENCE, None, outcome_gt, manifest_sha256,
            )
            input_sha = shot_pose_input_sha256(tables, policy)
            extracted, secondary = _extract(tables, benchmark, policy)
            requested = [
                {**row, "owner_team_id": owner_team_id, "input_sha256": input_sha} for row in extracted
            ]
            existing = read_shot_pose_rows(connection, dict(match), input_sha, include_skeleton=True)
            if existing:
                if len(existing) != len(requested) or any(
                    any(saved[key] != value for key, value in new.items())
                    for saved, new in zip(existing, sorted(requested, key=lambda row: row["ball_event_id"]), strict=True)
                ):
                    raise ValueError("Saved shot pose disagrees with the same pinned inputs")
            elif requested:
                connection.execute(_SAMPLES.insert(), requested)
    return {
        "pose_version": SHOT_POSE_VERSION,
        "table": SHOT_POSE_TABLE,
        "input_sha256": input_sha,
        "match_context_id": match_context_id,
        "secondary_contact_views": secondary,
        "scene_player_mismatches": sum(
            row["player_id"] is not None and row["evidence_json"]["scene_player_id"] not in (None, row["player_id"])
            for row in requested
        ),
        "coverage": shot_pose_coverage(requested),
        "by_stroke": {
            stroke: shot_pose_coverage(row for row in requested if row["stroke"] == stroke)
            for stroke in sorted(Counter(row["stroke"] for row in requested if row["stroke"] is not None))
        },
        "groups": shot_pose_groups(requested),
    }
