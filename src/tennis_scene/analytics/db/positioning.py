"""Persist and read positioning evidence under the reviewed sequence policy."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import Connection, Engine, select

from src.tennis_scene.analytics.db.models import MatchContext, PlayerPositionSample
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.analytics.positioning import (
    PositionScene,
    clip_positions,
    position_coverage,
)
from src.tennis_scene.analytics.positioning_contract import (
    POSITION_OBSERVATION_VERSION,
    POSITION_TABLE,
    POSITION_VERSION,
    ZONE_VERSION,
)
from src.tennis_scene.analytics.statistics_attribution import Row, Tables, group_rows
from src.tennis_scene.analytics.statistics_inputs import statistics_input
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy

_POSITIONS = PlayerPositionSample.__table__


def read_position_rows(
    connection: Connection, match: Row, input_sha256: str
) -> list[Row]:
    return [
        dict(row)
        for row in connection.execute(
            select(_POSITIONS)
            .where(
                _POSITIONS.c.owner_team_id == match["owner_team_id"],
                _POSITIONS.c.match_context_id == match["id"],
                _POSITIONS.c.input_sha256 == input_sha256,
            )
            .order_by(_POSITIONS.c.id)
        ).mappings()
    ]


def _extract(
    tables: Tables, benchmark: IdentityBenchmark, policy: InputPolicy
) -> list[Row]:
    data = statistics_input(tables, input_policy=policy)
    clips = {row["id"]: row for row in tables["clips"]}
    events = group_rows(tables["ball_events"], "clip_id")
    labels = {row["clip_id"]: row for row in tables["point_outcome_gt_labels"]}
    identities = group_rows(tables["player_identity_maps"], "clip_id")
    pairs = group_rows(tables["team_pair_assignments"], "clip_id")
    output = []
    for point in data.points:
        clip = clips[point.clip_id]
        clip_id = clip["id"]
        source = benchmark.clips[clip["clip_id"]]
        source.validate_ingest(clip)
        if clip["scene_schema_version"] != 5:
            raise ValueError("Positioning requires the ingested SceneResult v5")
        input_evidence = {
            "manifest_sha256": benchmark.manifest_sha256,
            "scene_schema_version": clip["scene_schema_version"],
            "scene_sha256": source.scene.sha256,
            "scene_index_sha256": source.scene_index.sha256,
            "position_version": POSITION_OBSERVATION_VERSION,
            "zone_version": ZONE_VERSION,
        }
        clip_identities = identities.get(clip_id, [])
        clip_pairs = pairs.get(clip_id, [])
        for row in (*clip_identities, *clip_pairs):
            evidence = row["evidence_json"]
            if (
                evidence.get("scene_npz_sha256") != source.scene.sha256
                or evidence.get("benchmark_manifest_sha256")
                != benchmark.manifest_sha256
                or not evidence.get("links_sha256")
            ):
                raise ValueError(
                    f"{source.clip_id}: S3 lineage differs from the positioning input"
                )
        for row in clip_positions(
            point,
            PositionScene.read(source),
            events.get(clip_id, []),
            clip_identities,
            clip_pairs,
            outcome_label=labels[clip_id],
        ):
            output.append(
                {
                    **row,
                    "visibility": clip["visibility"],
                    "evidence_json": {**row["evidence_json"], "input": input_evidence},
                }
            )
    return output


def store_positioning(
    engine: Engine,
    benchmark_path: Path,
    *,
    owner_team_id: int,
    match_context_id: int,
    manifest_sha256: str,
    outcome_gt: OutcomeGtPolicy,
) -> Row:
    from src.tennis_scene.analytics.db.statistics import (
        positioning_input_sha256,
        read_statistics_tables,
    )

    benchmark = IdentityBenchmark.load(benchmark_path, manifest_sha256)
    with engine.connect() as connection:
        connection.execution_options(isolation_level="REPEATABLE READ")
        with connection.begin():
            connection.execute(
                select(MatchContext.id)
                .where(
                    MatchContext.id == match_context_id,
                    MatchContext.owner_team_id == owner_team_id,
                )
                .with_for_update()
            ).scalar_one()
            tables, policy = read_statistics_tables(
                connection,
                match_context_id,
                owner_team_id,
                REVIEWED_SEQUENCE,
                None,
                outcome_gt,
                manifest_sha256,
            )
            input_sha = positioning_input_sha256(tables, policy)
            requested = [
                {
                    **row,
                    "owner_team_id": owner_team_id,
                    "match_context_id": match_context_id,
                    "input_sha256": input_sha,
                }
                for row in _extract(tables, benchmark, policy)
            ]
            existing = tables.get(POSITION_TABLE, [])
            if existing:
                if len(existing) != len(requested):
                    raise ValueError("Saved positioning disagrees with the same pinned inputs")
                for saved, new in zip(existing, requested, strict=True):
                    changed = {key for key, value in new.items() if saved[key] != value}
                    if not changed:
                        continue
                    # Earlier v3 extractions lack private samples for uncited ends.
                    # Never replace an observation or previously saved support.
                    if (
                        changed != {"estimation_support"} or saved["estimation_support"] is not None
                        or saved["missing_reason"] != "point_end_unresolved"
                        or "point_end" not in new["estimation_support"]
                    ):
                        raise ValueError("Saved positioning disagrees with the same pinned inputs")
                    connection.execute(
                        _POSITIONS.update().where(_POSITIONS.c.id == saved["id"])
                        .values(estimation_support=new["estimation_support"])
                    )
            elif requested:
                connection.execute(_POSITIONS.insert(), requested)
    by_phase = group_rows(requested, "phase")
    return {
        "position_version": POSITION_VERSION,
        "zone_version": ZONE_VERSION,
        "input_sha256": input_sha,
        "match_context_id": match_context_id,
        "coverage": position_coverage(requested),
        "by_phase": {
            phase: position_coverage(rows) for phase, rows in by_phase.items()
        },
    }
