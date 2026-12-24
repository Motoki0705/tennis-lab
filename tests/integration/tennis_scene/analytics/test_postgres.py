from __future__ import annotations

import csv
import json
import subprocess
import sys
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from psycopg import Error
from sqlalchemy import Connection, Engine, MetaData, Table, inspect, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.tasks.event_vlm.db_qa.snapshot import export_snapshot
from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.models import Base, MetricSnapshot
from src.tennis_scene.analytics.db.snapshots import insert_metric_snapshot
from src.tennis_scene.analytics.export import (
    DOMAIN_TABLES,
    MATCH_SEQUENCE_TABLES,
    export_records,
    json_export_bytes,
)
from src.tennis_scene.analytics.facts.policy import FactPolicy, derive_policy
from src.tennis_scene.analytics.geometry import LEGACY_BIN_VERSION
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import (
    MatchPointId,
    MetricRecord,
    unique_point_bins,
)
from src.tennis_scene.ball_event_labels import (
    EVENT_CLASSES_V4,
    EVENT_SUBTYPES_BY_KIND_V4,
    EVENT_SUBTYPES_V4,
)

pytestmark = [pytest.mark.integration, pytest.mark.postgres]
TABLES = Base.metadata.tables
ALEMBIC_INI = Path(__file__).resolve().parents[4] / "alembic.ini"


@pytest.fixture
def migrated_db(postgres_db: Engine) -> Engine:
    command.upgrade(Config(ALEMBIC_INI), "head")
    return postgres_db


def _insert(connection: Connection, table_name: str, **values: Any) -> int:
    table = TABLES[table_name]
    return int(
        connection.execute(
            table.insert().values(**values).returning(table.c.id)
        ).scalar_one()
    )


def _row(connection: Connection, table: Table, row_id: int) -> dict[str, Any]:
    return dict(
        connection.execute(select(table).where(table.c.id == row_id)).mappings().one()
    )


def _access_rows(connection: Connection) -> dict[str, int]:
    org = _insert(connection, "organizations", slug="club", name="Club")
    team = _insert(
        connection, "teams", organization_id=org, slug="data-team", name="Data team"
    )
    user = _insert(
        connection, "users", external_subject="issuer:user-1", display_name="Reviewer"
    )
    member = _insert(
        connection, "team_memberships", team_id=team, user_id=user, role="member"
    )
    return {
        "organizations": org,
        "teams": team,
        "users": user,
        "team_memberships": member,
    }


def _profile(connection: Connection, team: int, key: str) -> int:
    return _insert(
        connection,
        "court_net_profiles",
        owner_team_id=team,
        profile_key=key,
        sport_type="soft_tennis",
        net_profile_kind="flat",
        net_height_center_m=1.07,
        net_height_post_m=1.07,
        net_post_offset_x_m=5.485,
        ball_radius_m=0.033,
        source_kind="rule_default",
    )


def _match(connection: Connection, team: int, run: int, profile: int, key: str) -> int:
    return _insert(
        connection,
        "match_contexts",
        owner_team_id=team,
        ingest_run_id=run,
        dataset_id="meiji_4cam",
        video_id="video-1",
        match_key=key,
        court_net_profile_id=profile,
        sport_type="soft_tennis",
        rules_json={"format": "doubles"},
        time_conversion_json={"unit": "seconds"},
    )


def _clip(
    connection: Connection,
    team: int,
    match: int,
    clip_key: str = "clip_012",
    *,
    num_frames: int = 90,
) -> int:
    return _insert(
        connection,
        "clips",
        owner_team_id=team,
        match_context_id=match,
        clip_id=clip_key,
        clip_name=clip_key,
        split="val",
        global_start_sec=91.5,
        global_end_sec=91.5 + num_frames / 30,
        fps=30,
        num_frames=num_frames,
        scene_schema_version=4,
        scene_npz_sha256="a" * 64,
        annotation_sha256="b" * 64,
    )


def _point(
    connection: Connection,
    team: int,
    match: int,
    clip: int,
    key: str,
    match_point_key: str,
    **details: Any,
) -> int:
    return _insert(
        connection,
        "points",
        owner_team_id=team,
        match_context_id=match,
        clip_id=clip,
        point_key=key,
        match_point_key=match_point_key,
        **details,
    )


def _event_stream(
    connection: Connection, owner_team: int, clip: int, source: str = "annotation"
) -> int:
    frames = connection.scalar(select(TABLES["clips"].c.num_frames).where(TABLES["clips"].c.id == clip))
    return _insert(
        connection, "event_streams", owner_team_id=owner_team, clip_id=clip,
        source_kind=source, producer="fixture", producer_version="2",
        input_sha256="f" * 64, status="complete", coverage=[[0, frames]], provenance_json={},
    )


def _unresolved_position(
    connection: Connection, team: int, match: int, clip: int, point: int,
) -> int:
    return _insert(
        connection, "player_position_samples", owner_team_id=team, match_context_id=match,
        clip_id=clip, point_id=point, input_sha256="a" * 64, phase="point_end", slot=0,
        missing_reason="point_end_unresolved", zone_missing_reason="point_end_unresolved",
        outcome_missing_reason="point_end_unresolved", quality_json={}, evidence_json={},
    )


def _held_shot_pose(
    connection: Connection, team: int, match: int, clip: int, point: int, shot: int, **values: Any,
) -> int:
    return _insert(
        connection, "shot_pose_samples", **{
            "owner_team_id": team, "match_context_id": match, "clip_id": clip, "point_id": point,
            "ball_event_id": shot, "input_sha256": "a" * 64, "pose_version": "shot_pose.v1", "frame": 9,
            "pose_missing_reason": "hitter_unresolved", "outcome": "held",
            "outcome_held_reason": "outcome_unconfirmed", "trunk_lean_missing_reason": "hitter_unresolved",
            "knee_flexion_missing_reason": "hitter_unresolved", "quality_json": {}, "evidence_json": {},
            **values,
        },
    )


def _body_motion(connection: Connection, team: int, match: int, clip: int, **values: Any) -> int:
    return _insert(
        connection, "clip_body_motions", **{
            "owner_team_id": team, "match_context_id": match, "clip_id": clip, "motion_version": "body_motion.v1",
            "frames": 43, "players": 4, "tracks_json": [], "evidence_json": {}, "motion_sha256": "a" * 64,
            "payload": b"x", **values,
        },
    )


def _graph(connection: Connection, team: int, *, include_positioning: bool = False) -> dict[str, int]:
    profile = _profile(connection, team, "soft_tennis_standard")
    run = _insert(
        connection,
        "ingest_runs",
        owner_team_id=team,
        dataset_id="meiji_4cam",
        video_id="video-1",
        match_manifest_sha256="c" * 64,
        projects_json_sha256="d" * 64,
        schema_version=1,
        definition_version="1",
        status="complete",
    )
    match = _match(connection, team, run, profile, "match-1")
    clip = _clip(connection, team, match)
    point = _point(
        connection,
        team,
        match,
        clip,
        "clip-point-1",
        "match-point-11",
        start_frame=1,
        end_frame=43,
        completeness="complete",
        score_status="confirmed",
        score_before_json={"a": 1, "b": 2},
        server_team="A",
        winner_team="B",
        terminal_cause="double_fault",
        terminal_cause_source="derived_annotation_score",
        note="",
    )
    event_stream = _event_stream(connection, team, clip)
    shot = _insert(
        connection,
        "ball_events",
        owner_team_id=team,
        clip_id=clip,
        point_id=point,
        source_event_id="annotation,event-027",
        frame=9,
        time_s=0.3,
        frame_uncertainty=1,
        kind="shot",
        subtype="serve_overhead",
        status="certain",
        court_side=-1,
        event_source="annotation",
        event_stream_id=event_stream,
        statistical_eligible=True,
        adopted=True,
        in_point=True,
        provenance_json={"frame": 9, "label": "確認済み"},
    )
    hitter = _insert(
        connection,
        "shot_hitter_estimates",
        owner_team_id=team,
        ball_event_id=shot,
        rule_version="hitter-v1",
        resolution_status="resolved",
        local_player_index=0,
        local_player_id=5,
        selected_landmark="left_wrist",
        best_score=0.2,
        margin_to_second=0.1,
        candidates_json=[{"local_player_id": 5}],
        evidence_json={"source": "rule"},
    )
    arc = _insert(
        connection,
        "flight_arcs",
        owner_team_id=team,
        clip_id=clip,
        point_id=point,
        shot_event_id=shot,
        arc_index=0,
        start_event_id=shot,
        start_frame=9,
        end_frame=16,
        valid_frame_count=6,
        total_frame_count=8,
        source_kind="observed",
    )
    geometry = _insert(
        connection,
        "shot_geometry_features",
        owner_team_id=team,
        clip_id=clip,
        ball_event_id=shot,
        flight_arc_id=arc,
        profile_id=profile,
        definition_version="geom-v1",
        contact_frame=9,
        contact_time_s=0.3,
        contact_frame_uncertainty=1,
        contact_height_m=1.4,
        outgoing_speed_mps=14.5,
        landing_missing_reason="tracking_gap",
    )
    crossing = _insert(
        connection,
        "net_plane_crossings",
        owner_team_id=team,
        clip_id=clip,
        flight_arc_id=arc,
        ball_event_id=shot,
        crossing_index=0,
        status="unknown_gap",
        source_kind="observed",
        used_frames_json=[9, 10, 11],
    )
    player = _insert(
        connection,
        "player_identity_maps",
        owner_team_id=team,
        clip_id=clip,
        local_player_id=5,
        global_player_id="p17",
        start_frame=0,
        end_frame=89,
        mapping_version="identity-v1",
        resolution_status="resolved",
        source_sha256="e" * 64,
    )
    pair = _insert(
        connection,
        "team_pair_assignments",
        owner_team_id=team,
        clip_id=clip,
        pair_key="pair-4",
        scoring_team="A",
        court_side=-1,
        first_identity_map_id=player,
        start_frame=0,
        end_frame=43,
        assignment_version="pair-v1",
        resolution_status="ambiguous",
    )
    attempt = _insert(
        connection,
        "serve_attempts",
        owner_team_id=team,
        clip_id=clip,
        point_id=point,
        ball_event_id=shot,
        attempt_index=1,
        serve_number=2,
        replay_index=0,
        result="fault",
        fault_cause="net",
        source_kind="manual_confirmed",
    )
    metric = insert_metric_snapshot(
        connection,
        owner_team_id=team,
        match_context_id=match,
        record=MetricRecord(
            metric_id="serve.double_fault_count",
            definition_version="1",
            subject_type="team",
            subject_id="A",
            filters={"mode": "gt", "input_policy": InputPolicy.for_mode("gt").to_record()},
            bin_version=None,
            numerator=1,
            denominator=1,
            value=1,
            candidate_count=1,
            resolved_count=1,
            unknown_count=0,
            excluded_by_reason={},
            status="complete",
            estimate_kind="exact",
            source_ids={
                "numerator_point_ids": [point],
                "denominator_point_ids": [point],
            },
        ),
    )
    outcome = _insert(
        connection,
        "point_outcome_predictions",
        owner_team_id=team,
        clip_id=clip,
        point_key="clip-point-1",
        match_point_key="match-point-11",
        estimator_version="outcome-v1",
        input_mode="annotation_oracle",
        input_sha256="a" * 64,
        provenance_json={"source": "fixture"},
        terminal_cause="net_error",
        winner_side=-1,
        terminal_frame=15,
        terminal_time_s=0.5,
        evidence_json={},
    )
    score = _insert(
        connection,
        "point_score_predictions",
        owner_team_id=team,
        clip_id=clip,
        prediction_id=outcome,
        anchor_policy="P0",
        estimator_version="score-v1",
        input_sha256="b" * 64,
        provenance_json={"source": "fixture"},
        server_team="A",
        winner_team="B",
        score_before_json={"games": [0, 0], "points": [0, 0]},
        score_after_json={"games": [0, 0], "points": [0, 1]},
        evidence_json={},
    )
    gt_release = _insert(
        connection,
        "point_outcome_gt_releases",
        owner_team_id=team,
        ingest_run_id=run,
        dataset_id="meiji_4cam",
        video_id="video-1",
        gt_schema="tennis_point_outcome_gt",
        gt_version=1,
        gt_sha256="e" * 64,
        protocol="knowledge/runs/fixture/README.md",
        annotation_manifest_sha256="c" * 64,
        projects_json_sha256="d" * 64,
        release_manifest_sha256="c" * 64,
        release_lineage="same_release",
        adapter_version="fixture",
        summary_json={},
    )
    gt_label = _insert(
        connection,
        "point_outcome_gt_labels",
        owner_team_id=team,
        release_id=gt_release,
        clip_id=clip,
        point_id=point,
        point_key="clip-point-1",
        match_point_key="match-point-11",
        terminal_cause="double_fault",
        deciding_contact_event_id=shot,
        deciding_contact_side=-1,
        winner_team="B",
        winner_side=1,
        winner_consistency="consistent",
        confidence="high",
        label_source_kind="human_reviewed",
        reviewer="human:fixture",
        rationale="Second serve into the net.",
        evidence_json={"cameras": ["cam0"], "frames": [9]},
    )
    gt_attempt = _insert(
        connection,
        "point_outcome_gt_serve_attempts",
        owner_team_id=team,
        label_id=gt_label,
        clip_id=clip,
        ball_event_id=shot,
        attempt_index=0,
        serve_number=2,
        replay_index=0,
        result="fault",
        fault_cause="net_fault",
        result_basis="selected_visual_observation",
        result_evidence_json={"ball_event_ids": []},
    )
    graph = {
        "court_net_profiles": profile,
        "ingest_runs": run,
        "match_contexts": match,
        "clips": clip,
        "points": point,
        "point_outcome_predictions": outcome,
        "point_score_predictions": score,
        "ball_events": shot,
        "event_streams": event_stream,
        "shot_hitter_estimates": hitter,
        "flight_arcs": arc,
        "shot_geometry_features": geometry,
        "net_plane_crossings": crossing,
        "player_identity_maps": player,
        "team_pair_assignments": pair,
        "serve_attempts": attempt,
        "metric_snapshots": metric,
        "point_outcome_gt_releases": gt_release,
        "point_outcome_gt_labels": gt_label,
        "point_outcome_gt_serve_attempts": gt_attempt,
    }
    if include_positioning:
        graph["player_position_samples"] = _unresolved_position(connection, team, match, clip, point)
        graph["shot_pose_samples"] = _held_shot_pose(connection, team, match, clip, point, shot)
        graph["clip_body_motions"] = _body_motion(connection, team, match, clip)
    return graph


def test_alembic_upgrade_downgrade_upgrade_and_metadata_match(
    postgres_db: Engine,
) -> None:
    config = Config(ALEMBIC_INI)
    command.upgrade(config, "head")
    assert set(inspect(postgres_db).get_table_names()) == {*TABLES, "alembic_version"}
    assert main(["db", "check"]) == 0
    command.downgrade(config, "base")
    assert set(inspect(postgres_db).get_table_names()) == {"alembic_version"}
    assert main(["db", "check"]) == 1
    assert main(["db", "upgrade"]) == 0
    inspector = inspect(postgres_db)
    assert set(inspector.get_table_names()) == {*TABLES, "alembic_version"}
    for name in DOMAIN_TABLES:
        assert any(
            index["column_names"][0] == "owner_team_id"
            and len(index["column_names"]) > 1
            for index in inspector.get_indexes(name)
        )
    assert main(["db", "check"]) == 0
    assert main(["db", "downgrade"]) == 0
    assert set(inspect(postgres_db).get_table_names()) == {"alembic_version"}


def test_annotation_rename_migrates_stored_provenance_and_keeps_row_ids(
    migrated_db: Engine,
) -> None:
    config = Config(ALEMBIC_INI)
    predecessor = "0016_outcome_gt_generations"
    policy_bytes = json_export_bytes({"groups": [{"prediction_source": "derived_annotation_score"}]})
    with migrated_db.begin() as connection:
        team = _access_rows(connection)["teams"]
        graph = _graph(connection, team)
        updates: dict[str, dict[str, Any]] = {
            "event_streams": {"producer": "detailed_annotation"},
            "clips": {"metadata_json": {
                "terminal_annotation_evidence": {"source": "derived_annotation_score"},
            }},
            "ball_events": {"provenance_json": {
                "annotation_in_point": True, "reason": "excluded_by_annotation",
            }},
            "serve_attempts": {"source_kind": "derived_annotation_score"},
            "shot_hitter_estimates": {"evidence_json": {
                "source": "rule", "match_manifest_sha256": "c" * 64,
            }},
            "metric_snapshots": {
                "excluded_by_reason": {"excluded_by_annotation": 1, "excluded_annotation": 2},
                "filters": {
                    "mode": "gt",
                    "input_policy": InputPolicy.for_mode("gt").to_record(),
                    "fact_policy_sha256": sha256(policy_bytes).hexdigest(),
                    "fact_policy": policy_bytes.decode(),
                },
            },
        }
        for name, fields in updates.items():
            table = TABLES[name]
            connection.execute(table.update().where(table.c.id == graph[name]).values(**fields))
        before = {name: _row(connection, TABLES[name], key) for name, key in graph.items()}

    command.downgrade(config, predecessor)
    predecessor_metadata = MetaData()
    with migrated_db.connect() as connection:
        assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == predecessor
        predecessor_metadata.reflect(connection, only=tuple(graph), resolve_fks=False)
        predecessor_rows = {
            name: _row(connection, predecessor_metadata.tables[name], key)
            for name, key in graph.items()
        }
    assert "adopted" not in predecessor_rows["ball_events"]
    assert "match_manifest_sha256" not in predecessor_rows["ingest_runs"]
    assert predecessor_rows["points"]["terminal_cause_source"] != "derived_annotation_score"
    assert predecessor_rows["point_outcome_predictions"]["input_mode"] != "annotation_oracle"
    assert predecessor_rows["metric_snapshots"]["excluded_by_reason"] == {
        "excluded_in_v4": 1, "excluded_annotation": 2,
    }

    command.upgrade(config, "head")
    assert main(["db", "check"]) == 0
    with migrated_db.connect() as connection:
        assert {name: _row(connection, TABLES[name], key) for name, key in graph.items()} == before
        for name, constraint, changes in (
            ("ingest_runs", "ck_ingest_runs_match_manifest_sha256", {"match_manifest_sha256": "bad digest"}),
            ("ball_events", "ck_ball_events_adoption_source", {"adopted": None}),
            ("ball_events", "ck_ball_events_annotation_resolution", {"subtype": None}),
            ("ball_events", "ck_ball_events_exclusion", {"excluded_reason": "contradictory exclusion"}),
            ("points", "ck_points_terminal_cause_provenance", {"terminal_cause": "out_wide"}),
            ("points", "ck_points_rule_point", {"terminal_cause_source": "point_rule"}),
            ("point_outcome_predictions", "ck_point_outcome_predictions_input_mode", {"input_mode": "unsupported"}),
            ("point_outcome_predictions", "ck_point_outcome_predictions_stream_input", {"event_stream_id": graph["event_streams"]}),
            ("metric_snapshots", "ck_metric_snapshots_new_snapshots_active", {"archived": True}),
        ):
            assert _rejected(connection, name, graph[name], "23514", **changes) == constraint

        for name, constraint in (
            ("ingest_runs", "uq_ingest_runs_inputs"),
            ("point_outcome_predictions", "uq_point_outcome_predictions_inputs"),
        ):
            duplicate = {field: value for field, value in before[name].items() if field != "id"}
            with pytest.raises(IntegrityError) as error, connection.begin_nested():
                connection.execute(TABLES[name].insert().values(**duplicate))
            assert isinstance(error.value.orig, Error)
            assert error.value.orig.diag.constraint_name == constraint

    command.downgrade(config, predecessor)
    with migrated_db.connect() as connection:
        assert {
            name: _row(connection, predecessor_metadata.tables[name], key)
            for name, key in graph.items()
        } == predecessor_rows


def test_annotation_rename_preserves_events_without_backfill_evidence(postgres_db: Engine) -> None:
    config = Config(ALEMBIC_INI)
    command.upgrade(config, "0004")
    with postgres_db.begin() as connection:
        team = _access_rows(connection)["teams"]
        profile = _profile(connection, team, "soft_tennis_standard")
        legacy = MetaData()
        runs = Table("ingest_runs", legacy, autoload_with=connection)
        run = connection.execute(runs.insert().values(
            owner_team_id=team, dataset_id="meiji_4cam", video_id="video-1",
            v4_manifest_sha256="c" * 64, projects_json_sha256="d" * 64,
            schema_version=1, definition_version="1", status="complete",
        ).returning(runs.c.id)).scalar_one()
        clip = _clip(connection, team, _match(connection, team, run, profile, "match-1"))
        events = Table("ball_events", legacy, autoload_with=connection)
        event = connection.execute(events.insert().values(
            owner_team_id=team, clip_id=clip, source_event_id="historical-contact",
            frame=3, time_s=0.1, kind="shot", subtype="serve_overhead",
            status="certain", court_side=1, frame_uncertainty=0,
            event_source="annotation", adopted_in_v4=True, in_point=True,
            provenance_json={"v4_point_eligibility": True},
        ).returning(events.c.id)).scalar_one()
        hitters = Table("shot_hitter_estimates", legacy, autoload_with=connection)
        hitter = connection.execute(hitters.insert().values(
            owner_team_id=team, ball_event_id=event, rule_version="court-hitter-v2.fixture",
            resolution_status="unresolved", evidence_json={"v4_manifest_sha256": "c" * 64},
        ).returning(hitters.c.id)).scalar_one()

    command.upgrade(config, "0016_outcome_gt_generations")
    command.upgrade(config, "head")
    with postgres_db.connect() as connection:
        row = _row(connection, TABLES["ball_events"], event)
        assert row["provenance_json"] == {"annotation_in_point": True}
        assert row["event_stream_id"] is row["statistical_eligible"] is None
        assert _row(connection, TABLES["shot_hitter_estimates"], hitter)["evidence_json"] == {
            "match_manifest_sha256": "c" * 64,
        }
        for name, key, constraint in (
            ("ball_events", event, "ck_ball_events_stream_eligibility"),
            ("shot_hitter_estimates", hitter, "ck_shot_hitter_estimates_source"),
        ):
            invalid = {field: value for field, value in _row(connection, TABLES[name], key).items() if field != "id"}
            invalid["source_event_id" if name == "ball_events" else "rule_version"] = "new-unproven-row"
            with pytest.raises(IntegrityError) as error, connection.begin_nested():
                connection.execute(TABLES[name].insert().values(**invalid))
            assert isinstance(error.value.orig, Error)
            assert error.value.orig.diag.constraint_name == constraint

    command.downgrade(config, "0016_outcome_gt_generations")
    with postgres_db.connect() as connection:
        assert _row(connection, events, event)["provenance_json"] == {"v4_point_eligibility": True}
        assert _row(connection, hitters, hitter)["evidence_json"] == {"v4_manifest_sha256": "c" * 64}


def test_annotation_rename_roundtrips_exact_fact_policy_bytes(migrated_db: Engine) -> None:
    config = Config(ALEMBIC_INI)
    snapshots = TABLES["metric_snapshots"]
    with migrated_db.begin() as connection:
        graph = _graph(connection, _access_rows(connection)["teams"])
    command.downgrade(config, "0016_outcome_gt_generations")
    canonical = derive_policy(json_export_bytes({
        "scored_splits": ["train"], "scope": {}, "inputs": {"ingest": {"input_mode": "gt"}},
        "held_prediction_groups": [{
            "split": "train", "kind": "point_terminal_cause", "hold_reason": "not_confirmed",
            "prediction_source_kind": "derived_v4_score", "count": 10,
            "held_prediction_correct": 10, "held_prediction_wrong": 0, "held_prediction_evaluated": 10,
        }],
    }))
    compact = b"\xef\xbb\xbf" + json.dumps(json.loads(canonical), separators=(",", ":")).encode().replace(
        b"derived_v4_score", rb"derived_\u00764_score",
    )
    predecessor_filters = {}
    with migrated_db.begin() as connection:
        snapshot = _row(connection, snapshots, graph["metric_snapshots"])
        fields = {key: value for key, value in snapshot.items() if key not in ("id", "filters")}
        for document in (canonical, compact):
            digest = FactPolicy.load(document).sha256
            for envelope in (
                {"fact_policy": document.decode(), "fact_policy_sha256": digest},
                {"fact_policy_sha256": digest},
            ):
                filters = {**snapshot["filters"], **envelope}
                row_id = connection.execute(
                    snapshots.insert().values(**fields, filters=filters).returning(snapshots.c.id)
                ).scalar_one()
                predecessor_filters[row_id] = filters

    command.upgrade(config, "head")
    with migrated_db.connect() as connection:
        upgraded = [_row(connection, snapshots, row_id)["filters"] for row_id in predecessor_filters]
        [digest] = {filters["fact_policy_sha256"] for filters in upgraded}
        for filters in (upgraded[0], upgraded[2]):
            policy = FactPolicy.load(filters["fact_policy"].encode())
            assert policy.sha256 == digest
            assert set(policy.decisions) == {
                ("point_terminal_cause", "not_confirmed", "derived_annotation_score"),
            }
    command.downgrade(config, "0016_outcome_gt_generations")
    with migrated_db.connect() as connection:
        assert {
            row_id: _row(connection, snapshots, row_id)["filters"]
            for row_id in predecessor_filters
        } == predecessor_filters


def test_positioning_upgrade_from_0012_preserves_existing_analytics_rows(
    postgres_db: Engine, capsys: pytest.CaptureFixture[str],
) -> None:
    config = Config(ALEMBIC_INI)
    head = ScriptDirectory.from_config(config).get_current_head()
    assert head is not None
    command.upgrade(config, "head")
    with postgres_db.begin() as connection:
        team = _access_rows(connection)["teams"]
        graph = _graph(connection, team)
        before = {name: _row(connection, TABLES[name], key) for name, key in graph.items()}
    command.downgrade(config, "0012")
    assert "player_position_samples" not in inspect(postgres_db).get_table_names()
    with postgres_db.connect() as connection:
        assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0012"

    assert main(["db", "check"]) == 1
    assert "Target database is not up to date" in capsys.readouterr().err
    command.upgrade(config, "head")
    assert main(["db", "check"]) == 0
    assert "player_position_samples" in inspect(postgres_db).get_table_names()
    positions = TABLES["player_position_samples"]
    with postgres_db.begin() as connection:
        assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == head
        assert {name: _row(connection, TABLES[name], key) for name, key in graph.items()} == before
        position_id = _unresolved_position(connection, team, graph["match_contexts"], graph["clips"], graph["points"])
        position = _row(connection, positions, position_id)
        assert position["estimation_support"] is None

    assert main(["db", "downgrade", "0012"]) == 1
    assert "require analytics revision 0013_positioning" in capsys.readouterr().err
    with postgres_db.connect() as connection:
        assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == head
        assert _row(connection, positions, position_id) == position
    with postgres_db.begin() as connection:
        connection.execute(positions.update().where(positions.c.id == position_id).values(
            estimation_support={"window": {"valid_frames": [9]}}
        ))
    assert main(["db", "downgrade", "0018_nullable_gt_winner"]) == 1
    assert "0019_position_support" in capsys.readouterr().err
    with postgres_db.connect() as connection:
        assert _row(connection, positions, position_id)["estimation_support"]["window"]["valid_frames"] == [9]


def test_shot_pose_downgrade_refuses_saved_samples(
    postgres_db: Engine, capsys: pytest.CaptureFixture[str],
) -> None:
    config = Config(ALEMBIC_INI)
    command.upgrade(config, "head")
    with postgres_db.begin() as connection:
        team = _access_rows(connection)["teams"]
        graph = _graph(connection, team)
        pose = _held_shot_pose(
            connection, team, graph["match_contexts"], graph["clips"], graph["points"], graph["ball_events"],
        )
    assert main(["db", "downgrade", "0019_position_support"]) == 1
    assert "0020_shot_pose" in capsys.readouterr().err
    samples = TABLES["shot_pose_samples"]
    with postgres_db.begin() as connection:
        assert _row(connection, samples, pose)["outcome"] == "held"
        connection.execute(samples.delete())
    assert main(["db", "downgrade", "0019_position_support"]) == 0
    assert "shot_pose_samples" not in inspect(postgres_db).get_table_names()
    assert main(["db", "upgrade"]) == 0
    assert main(["db", "check"]) == 0


def test_body_motion_belongs_to_a_clip_and_blocks_its_downgrade(
    postgres_db: Engine, capsys: pytest.CaptureFixture[str],
) -> None:
    command.upgrade(Config(ALEMBIC_INI), "head")
    with postgres_db.begin() as connection:
        teams = _access_rows(connection)
        graph = _graph(connection, teams["teams"])
        motion = _body_motion(connection, teams["teams"], graph["match_contexts"], graph["clips"])
        for changes in (
            {"motion_version": "body_motion.v0"}, {"motion_sha256": "A" * 64}, {"players": 5}, {"frames": 0},
            {"payload": b""}, {"visibility": "shared"},
        ):
            _rejected(connection, "clip_body_motions", motion, "23514", **changes)
        _rejected(connection, "clip_body_motions", motion, "23503", clip_id=999999)
        with pytest.raises(IntegrityError), connection.begin_nested():
            _body_motion(connection, teams["teams"], graph["match_contexts"], graph["clips"])
        # A binary replay asset is not a readable record: exports and queries do not list it.
        assert "clip_body_motions" not in export_records(connection, match_context_id=graph["match_contexts"])
    assert main(["db", "downgrade", "0020_shot_pose"]) == 1
    assert "0021_clip_body_motion" in capsys.readouterr().err
    motions = TABLES["clip_body_motions"]
    with postgres_db.begin() as connection:
        assert _row(connection, motions, motion)["payload"] == b"x"
        connection.execute(motions.delete())
    assert main(["db", "downgrade", "0020_shot_pose"]) == 0
    assert "clip_body_motions" not in inspect(postgres_db).get_table_names()
    assert main(["db", "upgrade"]) == 0
    assert main(["db", "check"]) == 0


def test_prepared_database_instance_is_checked_on_each_connection(
    postgres_db: Engine, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with postgres_db.connect() as connection:
        cluster = connection.exec_driver_sql("SHOW cluster_name").scalar_one()
    monkeypatch.setenv("TENNIS_ANALYTICS_EXPECTED_CLUSTER", f"{cluster}other")
    rejected = analytics_engine(postgres_db.url)
    try:
        with pytest.raises(ValueError, match="differs from the prepared PostgreSQL cluster"):
            rejected.connect()
    finally:
        rejected.dispose()
    monkeypatch.setenv("TENNIS_ANALYTICS_EXPECTED_CLUSTER", cluster)
    accepted = analytics_engine(postgres_db.url)
    try:
        with accepted.connect() as connection:
            assert connection.exec_driver_sql("SELECT 1").scalar_one() == 1
    finally:
        accepted.dispose()


def test_qa_snapshot_selects_one_position_generation_after_pair_upgrade(migrated_db: Engine) -> None:
    def store_positions(connection: Connection, input_sha: str, pair_id: int) -> list[int]:
        return [
            _insert(
                connection, "player_position_samples", owner_team_id=team,
                match_context_id=match, clip_id=graph["clips"], point_id=graph["points"],
                event_id=graph["ball_events"], phase="shot_contact", frame=9, slot=slot,
                input_sha256=input_sha, player_id=f"p{slot}", side="A", x=0.0, y=4.0,
                zone="net_to_service_line", outcome_missing_reason="winner_unresolved",
                quality_json={}, evidence_json={"pair": {"id": str(pair_id)}},
            )
            for slot in range(4)
        ]

    pairs = TABLES["team_pair_assignments"]
    with migrated_db.begin() as connection:
        team = _access_rows(connection)["teams"]
        graph = _graph(connection, team)
        match, old_pair = graph["match_contexts"], graph["team_pair_assignments"]
        connection.execute(update(pairs).where(pairs.c.id == old_pair)
                           .values(assignment_version="s3_court_pairs.v1"))
        old_ids = store_positions(connection, "f" * 64, old_pair)

    saved = json.loads(export_snapshot(match, team))["tables"]["player_position_samples"]
    assert [row["id"] for row in saved] == old_ids

    with migrated_db.begin() as connection:
        current = {key: value for key, value in _row(connection, pairs, old_pair).items()
                   if key not in ("id", "created_at", "updated_at")}
        current["assignment_version"] = "s3_court_pairs.v2"
        new_pair = _insert(connection, "team_pair_assignments", **current)

    assert json.loads(export_snapshot(match, team))["tables"]["player_position_samples"] == []

    with migrated_db.begin() as connection:
        new_ids = store_positions(connection, "1" * 64, new_pair)
    saved = json.loads(export_snapshot(match, team))["tables"]["player_position_samples"]
    assert [row["id"] for row in saved] == new_ids
    assert [row["slot"] for row in saved] == [0, 1, 2, 3]
    with migrated_db.connect() as connection:
        assert set(connection.scalars(select(TABLES["player_position_samples"].c.id))) == set(old_ids + new_ids)


def test_postgres_crud_and_visibility_for_every_table(migrated_db: Engine) -> None:
    access_updates: dict[str, dict[str, Any]] = {
        "organizations": {"name": "Club revised"},
        "teams": {"name": "Team revised"},
        "users": {"is_active": False},
        "team_memberships": {"role": "editor"},
    }
    with migrated_db.begin() as connection:
        access = _access_rows(connection)
        ids = {**access, **_graph(connection, access["teams"], include_positioning=True)}
        dedicated = {*MATCH_SEQUENCE_TABLES, "published_match_summaries", "fact_test_score_receipts"}
        assert set(ids) == set(TABLES) - dedicated
        for table in Base.metadata.sorted_tables:
            if table.name in dedicated:
                continue
            row_id = ids[table.name]
            row = _row(connection, table, row_id)
            assert row["created_at"].utcoffset() is not None
            assert row["updated_at"].utcoffset() is not None
            if "owner_team_id" in table.c:
                assert row["owner_team_id"] == access["teams"]
                assert row["visibility"] == "team"
                values = {"visibility": "private"}
            else:
                values = access_updates[table.name]
            connection.execute(
                table.update().where(table.c.id == row_id).values(**values)
            )
            updated = _row(connection, table, row_id)
            assert all(updated[key] == value for key, value in values.items())

        for table in reversed(Base.metadata.sorted_tables):
            if table.name in ids:
                connection.execute(table.delete().where(table.c.id == ids[table.name]))
            assert connection.execute(select(table)).first() is None


def _rejected(
    connection: Connection, table_name: str, row_id: int, sqlstate: str, **changes: Any
) -> str | None:
    table = TABLES[table_name]
    with pytest.raises(IntegrityError) as error, connection.begin_nested():
        connection.execute(table.update().where(table.c.id == row_id).values(**changes))
    assert isinstance(error.value.orig, Error)
    assert error.value.orig.sqlstate == sqlstate
    constraint_name: str | None = error.value.orig.diag.constraint_name
    return constraint_name


def test_postgres_rejects_bad_ownership_and_invalid_domain_states(
    migrated_db: Engine,
) -> None:
    with migrated_db.begin() as connection:
        access = _access_rows(connection)
        team = access["teams"]
        other_team = _insert(
            connection,
            "teams",
            organization_id=access["organizations"],
            slug="other",
            name="Other",
        )
        graph = _graph(connection, team, include_positioning=True)
        foreign_profile = _profile(connection, other_team, "foreign")
        other_match = _match(
            connection,
            team,
            graph["ingest_runs"],
            graph["court_net_profiles"],
            "sibling",
        )
        other_clip = _clip(connection, team, other_match)
        other_point = _point(
            connection, team, other_match, other_clip, "p2", "match-point-11"
        )
        predicted_stream = _event_stream(connection, team, other_clip, "rule")
        other_shot = _insert(
            connection,
            "ball_events",
            owner_team_id=team,
            clip_id=other_clip,
            point_id=other_point,
            source_event_id="serve-1",
            frame=10,
            time_s=10 / 30,
            kind="shot",
            event_source="rule",
            event_stream_id=predicted_stream,
            statistical_eligible=True,
            in_point=True,
        )
        other_arc = _insert(
            connection,
            "flight_arcs",
            owner_team_id=team,
            clip_id=other_clip,
            point_id=other_point,
            shot_event_id=other_shot,
            arc_index=0,
            start_frame=10,
            end_frame=20,
            valid_frame_count=11,
            total_frame_count=11,
            source_kind="observed",
        )
        same_clip_other_point = _point(
            connection,
            team,
            graph["match_contexts"],
            graph["clips"],
            "p2",
            "match-point-12",
        )
        for name in DOMAIN_TABLES:
            if name in MATCH_SEQUENCE_TABLES:
                continue
            _rejected(connection, name, graph[name], "23514", visibility="shared")
            _rejected(connection, name, graph[name], "23502", owner_team_id=None)
            _rejected(connection, name, graph[name], "23503", owner_team_id=999999)
        _rejected(
            connection,
            "point_score_predictions",
            graph["point_score_predictions"],
            "23503",
            clip_id=other_clip,
        )
        _rejected(
            connection,
            "match_contexts",
            graph["match_contexts"],
            "23503",
            court_net_profile_id=foreign_profile,
        )
        _rejected(
            connection,
            "match_contexts",
            graph["match_contexts"],
            "23503",
            dataset_id="foreign-dataset",
        )
        _rejected(
            connection, "ball_events", graph["ball_events"], "23503", clip_id=other_clip
        )
        pose = graph["shot_pose_samples"]
        _rejected(connection, "shot_pose_samples", pose, "23503", ball_event_id=other_shot)
        _rejected(connection, "shot_pose_samples", pose, "23503", point_id=other_point)
        for changes in (
            {"trunk_lean_deg": 12.0},
            {"trunk_lean_deg": 181.0, "trunk_lean_missing_reason": None},
            {"knee_flexion_missing_reason": None},
            {"skeleton_json": {"start_frame": 0, "frames": [], "ball": []}},
            {"pose_missing_reason": None},
            {"hitter_slot": 4, "local_track_id": 1},
            {"hitter_slot": 0},
            {"outcome": "miss", "outcome_held_reason": None, "outcome_basis": "reviewed_terminal_error"},
            {"outcome_basis": "continued_play"},
            {"miss_kind": "serve_fault"},
            {"outcome": "success", "outcome_held_reason": None, "outcome_basis": "reviewed_serve_fault"},
            {"pose_version": "shot_pose.v0"},
            {"frame_uncertainty": -1},
        ):
            _rejected(connection, "shot_pose_samples", pose, "23514", **changes)
        _rejected(
            connection, "ball_events", graph["ball_events"], "23514", subtype="bounce"
        )
        _rejected(connection, "ball_events", graph["ball_events"], "23514", event_stream_id=None)
        _rejected(connection, "ball_events", graph["ball_events"], "23514", statistical_eligible=None)
        _rejected(connection, "shot_hitter_estimates", graph["shot_hitter_estimates"], "23514", evidence_json={})
        for mode in ("gt", "hybrid"):
            _rejected(
                connection, "ingest_runs", graph["ingest_runs"], "23514",
                projects_json_sha256=None, summary_json={"input_mode": mode},
            )
            for pin in ("annotation_sha256", "scene_npz_sha256"):
                _rejected(
                    connection, "clips", graph["clips"], "23514",
                    metadata_json={"input_mode": mode}, **{pin: None},
                )
        for table_name in ("shot_geometry_features", "net_plane_crossings"):
            _rejected(
                connection,
                table_name,
                graph[table_name],
                "23503",
                flight_arc_id=other_arc,
            )
            _rejected(
                connection,
                table_name,
                graph[table_name],
                "23503",
                ball_event_id=other_shot,
            )
        _rejected(
            connection,
            "serve_attempts",
            graph["serve_attempts"],
            "23503",
            ball_event_id=other_shot,
        )
        _rejected(
            connection,
            "serve_attempts",
            graph["serve_attempts"],
            "23503",
            point_id=other_point,
        )
        _rejected(
            connection,
            "serve_attempts",
            graph["serve_attempts"],
            "23503",
            point_id=same_clip_other_point,
        )
        _rejected(
            connection, "points", graph["points"], "23503", match_context_id=other_match
        )
        _rejected(
            connection,
            "points",
            graph["points"],
            "23514",
            terminal_cause_source="unknown",
        )
        _rejected(
            connection,
            "net_plane_crossings",
            graph["net_plane_crossings"],
            "23514",
            time_s=0,
        )
        _rejected(
            connection,
            "shot_geometry_features",
            graph["shot_geometry_features"],
            "23514",
            landing_depth_m=0,
        )
        _rejected(
            connection,
            "metric_snapshots",
            graph["metric_snapshots"],
            "23514",
            value=None,
        )
        assert (
            _row(connection, TABLES["serve_attempts"], graph["serve_attempts"])[
                "fault_cause"
            ]
            == "net"
        )
        assert (
            _row(connection, TABLES["points"], graph["points"])["terminal_cause"]
            == "double_fault"
        )
        for cause in (
            "out_long",
            "out_wide",
            "out_both",
            "unreturned",
            "other",
            "unknown",
        ):
            _rejected(
                connection, "points", graph["points"], "23514", terminal_cause=cause
            )
        confirmed = _point(
            connection,
            team,
            other_match,
            other_clip,
            "p3",
            "match-point-13",
            terminal_cause="out_long",
            terminal_cause_source="manual_confirmed",
        )
        assert (
            _row(connection, TABLES["points"], confirmed)["terminal_cause"]
            == "out_long"
        )


def test_postgres_preserves_ingest_and_annotation_source_identity(migrated_db: Engine) -> None:
    with migrated_db.begin() as connection:
        access = _access_rows(connection)
        team = access["teams"]
        graph = _graph(connection, team)

        for table_name, fields in (
            ("organizations", ("slug", "name")),
            ("teams", ("organization_id", "slug", "name")),
            ("users", ("external_subject", "display_name")),
            ("team_memberships", ("team_id", "user_id", "role")),
            (
                "ingest_runs",
                (
                    "owner_team_id",
                    "dataset_id",
                    "video_id",
                    "schema_version",
                    "definition_version",
                    "match_manifest_sha256",
                    "projects_json_sha256",
                    "manual_supplement_sha256",
                    "status",
                ),
            ),
            (
                "ball_events",
                (
                    "owner_team_id",
                    "clip_id",
                    "source_event_id",
                    "frame",
                    "time_s",
                    "frame_uncertainty",
                    "kind",
                    "subtype",
                    "status",
                    "event_source",
                    "event_stream_id",
                    "statistical_eligible",
                    "adopted",
                    "court_side",
                    "in_point",
                ),
            ),
        ):
            original = _row(
                connection, TABLES[table_name], (access | graph)[table_name]
            )
            with pytest.raises(IntegrityError) as error, connection.begin_nested():
                _insert(
                    connection,
                    table_name,
                    **{field: original[field] for field in fields},
                )
            assert isinstance(error.value.orig, Error)
            assert error.value.orig.sqlstate == "23505"

        cases = [
            (kind, EVENT_SUBTYPES_V4[subtype])
            for kind, subtypes in zip(
                EVENT_CLASSES_V4, EVENT_SUBTYPES_BY_KIND_V4, strict=True
            )
            for subtype in subtypes
        ]
        values = [
            {
                "owner_team_id": team,
                "clip_id": graph["clips"],
                "source_event_id": f"e-{index}",
                "frame": 1 + index,
                "time_s": (1 + index) / 30,
                "frame_uncertainty": 1,
                "kind": kind,
                "subtype": subtype,
                "status": "probable",
                "court_side": 0,
                "event_source": "annotation",
                "event_stream_id": graph["event_streams"],
                "statistical_eligible": True,
                "adopted": True,
                "in_point": True,
            }
            for index, (kind, subtype) in enumerate(cases)
        ]
        events = TABLES["ball_events"]
        rows = connection.execute(
            events.insert().returning(
                events.c.source_event_id, events.c.kind, events.c.subtype
            ),
            values,
        ).all()
        assert {(row.kind, row.subtype) for row in rows} == set(cases)
        assert {row.source_event_id for row in rows} == {
            row["source_event_id"] for row in values
        }

        excluded = _insert(
            connection,
            "ball_events",
            owner_team_id=team,
            clip_id=graph["clips"],
            source_event_id="excluded-annotation-id",
            frame=64,
            time_s=64 / 30,
            kind="shot",
            event_source="annotation",
            event_stream_id=graph["event_streams"],
            statistical_eligible=False,
            adopted=False,
            in_point=False,
            excluded_reason="Outside point.",
            provenance_json={"old_subtype": "other"},
        )
        lineage = _row(connection, events, excluded)
        assert lineage["adopted"] is False and lineage["in_point"] is False
        assert lineage["subtype"] is None and lineage["status"] is None
        assert lineage["provenance_json"] == {"old_subtype": "other"}
        _rejected(connection, "ball_events", excluded, "23514", excluded_reason=None)
        _rejected(connection, "ball_events", excluded, "23514", excluded_reason=" ")
        _rejected(connection, "ball_events", excluded, "23514", in_point=True)

        # The first bounce after a let in the adopted-event ledger.
        let_clip = _clip(
            connection, team, graph["match_contexts"], "clip_009", num_frames=200
        )
        let_stream = _event_stream(connection, team, let_clip)
        bounce = _insert(
            connection,
            "ball_events",
            owner_team_id=team,
            clip_id=let_clip,
            source_event_id="e003",
            frame=132,
            time_s=132 / 30,
            frame_uncertainty=1,
            kind="bounce",
            subtype="bounce",
            status="probable",
            court_side=0,
            event_source="annotation",
            event_stream_id=let_stream,
            statistical_eligible=True,
            adopted=True,
            in_point=False,
            provenance_json={"review_source": "service_let_first_bounce"},
        )
        recorded = _row(connection, events, bounce)
        assert recorded["adopted"] is True and recorded["in_point"] is False
        assert recorded["excluded_reason"] is None
        _rejected(connection, "ball_events", bounce, "23514", adopted=None)
        _rejected(connection, "ball_events", bounce, "23514", status=None)
        _rejected(
            connection, "ball_events", bounce, "23514", excluded_reason="not adopted"
        )


def _check_same_rows(
    json_rows: list[dict[str, Any]], csv_rows: list[dict[str, str]]
) -> None:
    assert len(csv_rows) == len(json_rows)
    for csv_row, json_row in zip(csv_rows, json_rows, strict=True):
        assert set(csv_row) == set(json_row)
        for key, value in json_row.items():
            if value is None:
                assert csv_row[key] == r"\N"
            elif isinstance(value, str):
                assert csv_row[key] == value
            else:
                assert json.loads(csv_row[key]) == value


def test_cli_query_and_scoped_exports_agree_with_the_persisted_rows(
    migrated_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migrated_db.begin() as connection:
        access = _access_rows(connection)
        team = access["teams"]
        other_team = _insert(
            connection,
            "teams",
            organization_id=access["organizations"],
            slug="other",
            name="Other",
        )
        own = _graph(connection, team)
        foreign = _graph(connection, other_team)
        added_profile = _profile(connection, team, "same-team-unreferenced")
        used_profile = _profile(connection, team, "venue-profile")
        crossing_profile = _profile(connection, team, "crossing-only-profile")
        geometry = TABLES["shot_geometry_features"]
        connection.execute(
            geometry.update()
            .where(geometry.c.id == own[geometry.name])
            .values(profile_id=used_profile, definition_version="s4_geometry.v4", bin_version=LEGACY_BIN_VERSION)
        )
        crossings = TABLES["net_plane_crossings"]
        connection.execute(
            crossings.update()
            .where(crossings.c.id == own[crossings.name])
            .values(
                court_net_profile_id=crossing_profile,
                profile_source_kind="rule_default",
            )
        )
        sibling = _match(
            connection, team, own["ingest_runs"], own["court_net_profiles"], "match-2"
        )
        sibling_clip = _clip(connection, team, sibling)

    command_prefix = [sys.executable, "-m", "src.tennis_scene.analytics"]
    query = ["query", "ball_events", "--owner-team", str(team)]
    completed = subprocess.run(
        [*command_prefix, *query], capture_output=True, text=True, check=True, timeout=120
    )
    json_events = json.loads(completed.stdout)
    assert len(json_events) == 1
    assert json_events[0]["id"] == own["ball_events"]
    assert json_events[0]["point_id"] == own["points"]
    assert json_events[0]["source_event_id"] == "annotation,event-027"
    assert json_events[0]["provenance_json"] == {"frame": 9, "label": "確認済み"}
    assert main([*query, "--format", "csv"]) == 0
    _check_same_rows(
        json_events, list(csv.DictReader(StringIO(capsys.readouterr().out)))
    )

    assert main([*query, "--id", str(foreign["ball_events"])]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert main(["query", "ball_events", "--limit", "1"]) == 0
    assert json.loads(capsys.readouterr().out) == json_events

    match_export = [
        "export",
        "--match-context",
        str(own["match_contexts"]),
        "--owner-team",
        str(team),
    ]
    assert main(match_export) == 0
    json_export = capsys.readouterr().out
    assert main(match_export) == 0
    assert capsys.readouterr().out == json_export
    data = json.loads(json_export)
    assert set(data) == set(DOMAIN_TABLES) - {*MATCH_SEQUENCE_TABLES, "player_position_samples", "shot_pose_samples"}
    assert data["ball_events"] == json_events
    assert [row["id"] for row in data["court_net_profiles"]] == [
        own["court_net_profiles"],
        used_profile,
        crossing_profile,
    ]
    assert added_profile not in [row["id"] for row in data["court_net_profiles"]]
    assert all(
        [row["id"] for row in data[name]] == [row_id]
        for name, row_id in own.items()
        if name != "court_net_profiles"
    )
    assert data["shot_geometry_features"][0]["landing_depth_m"] is None
    assert data["net_plane_crossings"][0]["time_s"] is None
    assert data["net_plane_crossings"][0]["court_net_profile_id"] == crossing_profile
    assert data["ingest_runs"][0]["manual_supplement_sha256"] is None
    assert data["metric_snapshots"][0]["source_ids"]["numerator_point_ids"] == [
        own["points"]
    ]
    assert main(["query", "metric_snapshots", "--owner-team", str(team)]) == 0
    assert json.loads(capsys.readouterr().out) == data["metric_snapshots"]

    destination = tmp_path / "match"
    with monkeypatch.context() as cwd:
        cwd.chdir(tmp_path)
        assert main([*match_export, "--format", "csv", "--output-dir", "match"]) == 0
    assert {file.stem for file in destination.glob("*.csv")} == set(data)
    for name, json_rows in data.items():
        with (destination / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            _check_same_rows(json_rows, list(csv.DictReader(stream)))

    assert main(["export", "--ingest-run", str(own["ingest_runs"])]) == 0
    run = json.loads(capsys.readouterr().out)
    assert [row["id"] for row in run["match_contexts"]] == [
        own["match_contexts"],
        sibling,
    ]
    assert [row["id"] for row in run["clips"]] == [own["clips"], sibling_clip]
    assert run["ball_events"] == json_events
    assert (
        main(
            [
                "export",
                "--ingest-run",
                str(foreign["ingest_runs"]),
                "--owner-team",
                str(team),
            ]
        )
        == 1
    )
    output = capsys.readouterr()
    assert output.out == "" and "No ingest_runs record" in output.err

    match_facts = [*command_prefix, "facts", *match_export]
    first_facts, second_facts = [
        subprocess.run(match_facts, capture_output=True, check=True, timeout=120)
        for _ in range(2)
    ]
    assert first_facts.stdout == second_facts.stdout
    assert first_facts.stderr == second_facts.stderr
    assert first_facts.stderr == f"sha256={sha256(first_facts.stdout).hexdigest()}\n".encode("ascii")
    ledger = json.loads(first_facts.stdout)
    assert ledger["schema_version"] == "analytics_facts.v1"
    assert ledger["scope"]["match_context_id"] == own["match_contexts"]
    assert {fact["subject"]["clip_db_id"] for fact in ledger["records"]} == {own["clips"]}
    observed = {
        (fact["kind"], fact["source"]["table"]): fact
        for fact in ledger["records"]
    }
    assert observed["contact_subtype", "ball_events"]["value"] == "serve_overhead"
    assert observed["landing_result", "shot_geometry_features"]["hold_reason"] == "tracking_gap"
    assert observed["terminal_cause", "point_outcome_gt_labels"]["source"]["kind"] == "outcome_gt"
    assert main(["facts", "export", "--ingest-run", str(own["ingest_runs"])]) == 0
    assert json.loads(capsys.readouterr().out)["records"] == ledger["records"]
    assert main(["facts", "export", "--match-context", str(foreign["match_contexts"]), "--owner-team", str(team)]) == 1
    assert "No match_contexts record" in capsys.readouterr().err


def test_landing_states_and_crossing_profile_are_enforced(migrated_db: Engine) -> None:
    with migrated_db.begin() as connection:
        access = _access_rows(connection)
        team = access["teams"]
        graph = _graph(connection, team)
        other_team = _insert(
            connection,
            "teams",
            organization_id=access["organizations"],
            slug="other",
            name="Other",
        )
        foreign_profile = _profile(connection, other_team, "foreign")
        geometry = TABLES["shot_geometry_features"]
        missing = graph[geometry.name]
        assert _row(connection, geometry, missing)["landing_source_kind"] is None
        _rejected(
            connection, geometry.name, missing, "23514", landing_missing_reason=None
        )
        _rejected(connection, geometry.name, missing, "23514", first_bounce_time_s=0.6)
        _rejected(
            connection, geometry.name, missing, "23514", landing_result="out_long"
        )
        _rejected(
            connection,
            geometry.name,
            missing,
            "23514",
            first_bounce_frame=18,
            landing_depth_m=2.1,
        )
        _rejected(
            connection,
            geometry.name,
            missing,
            "23514",
            landing_source_kind="observed",
            first_bounce_frame=18,
            landing_depth_m=2.1,
        )
        _rejected(
            connection,
            geometry.name,
            missing,
            "23514",
            landing_source_kind="observed",
            landing_missing_reason=None,
        )

        ids = {}
        for source, depth in (("observed", -0.45), ("estimated", 1.2)):
            ids[source] = _insert(
                connection,
                geometry.name,
                owner_team_id=team,
                clip_id=graph["clips"],
                ball_event_id=graph["ball_events"],
                profile_id=graph["court_net_profiles"],
                definition_version=f"geometry-{source}",
                contact_frame=9,
                contact_time_s=0.3,
                first_bounce_frame=18,
                first_bounce_time_s=0.6,
                first_bounce_x_m=0.7,
                first_bounce_y_m=4.0,
                first_bounce_z_m=0.033,
                landing_source_kind=source,
                landing_depth_m=depth,
            )
        observed = connection.execute(
            select(geometry.c.id, geometry.c.landing_depth_m).where(
                geometry.c.landing_source_kind == "observed"
            )
        ).one()
        assert tuple(observed) == (ids["observed"], -0.45)
        assert _row(connection, geometry, ids["estimated"])["landing_depth_m"] == 1.2
        _rejected(
            connection,
            geometry.name,
            ids["observed"],
            "23514",
            landing_missing_reason="tracking_gap",
        )

        crossings = TABLES["net_plane_crossings"]
        crossing_id = graph[crossings.name]
        crossing = {
            "status": "crossed",
            "fractional_frame": 12.5,
            "time_s": 12.5 / 30,
            "x_m": 0.7,
            "y_m": 0.0,
            "z_center_m": 1.42,
            "crossing_in_net_span": True,
            "direction_y": 1,
            "net_height_m": 1.07,
            "net_clearance_center_m": 0.35,
            "net_clearance_bottom_m": 0.317,
        }
        _rejected(connection, crossings.name, crossing_id, "23514", **crossing)
        _rejected(
            connection,
            crossings.name,
            crossing_id,
            "23503",
            **crossing,
            court_net_profile_id=foreign_profile,
            profile_source_kind="rule_default",
        )
        profile = graph["court_net_profiles"]
        _rejected(
            connection,
            crossings.name,
            crossing_id,
            "23503",
            **crossing,
            court_net_profile_id=profile,
            profile_source_kind="measured",
        )
        connection.execute(
            crossings.update()
            .where(crossings.c.id == crossing_id)
            .values(
                **crossing,
                court_net_profile_id=profile,
                profile_source_kind="rule_default",
            )
        )
        observed_crossing = _row(connection, crossings, crossing_id)
        assert observed_crossing["court_net_profile_id"] == profile
        assert observed_crossing["net_clearance_center_m"] == 0.35


def test_canonical_match_points_deduplicate_overlapping_clips(
    migrated_db: Engine,
) -> None:
    with migrated_db.begin() as connection:
        team = _access_rows(connection)["teams"]
        graph = _graph(connection, team)
        match = graph["match_contexts"]
        overlap_clip = _clip(connection, team, match, "clip_overlap")
        overlap = _point(connection, team, match, overlap_clip, "p2", "match-point-11")
        other_point = _point(
            connection, team, match, overlap_clip, "p3", "match-point-12"
        )
        other_match = _match(
            connection,
            team,
            graph["ingest_runs"],
            graph["court_net_profiles"],
            "match-2",
        )
        other_clip = _clip(connection, team, other_match)
        other_match_point = _point(
            connection, team, other_match, other_clip, "p1", "match-point-11"
        )
        points = TABLES["points"]
        rows = connection.execute(
            select(points.c.id, points.c.match_context_id, points.c.match_point_key)
        ).all()
        assert {row.id for row in rows} == {
            graph["points"],
            overlap,
            other_point,
            other_match_point,
        }
        assert unique_point_bins(
            (MatchPointId(row.match_context_id, row.match_point_key), "A", "low")
            for row in rows
        ) == {
            (MatchPointId(match, "match-point-11"), "A", "low"),
            (MatchPointId(match, "match-point-12"), "A", "low"),
            (MatchPointId(other_match, "match-point-11"), "A", "low"),
        }


def test_snapshot_writes_and_cli_validate_metric_evidence(
    migrated_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    table = TABLES["metric_snapshots"]
    with migrated_db.begin() as connection:
        team = _access_rows(connection)["teams"]
        graph = _graph(connection, team)
        snapshot_id = graph["metric_snapshots"]
        match = graph["match_contexts"]
        good_row = _row(connection, table, snapshot_id)
        good_record = MetricRecord.from_record(good_row)
        _rejected(connection, table.name, snapshot_id, "23514", source_ids={})
        _rejected(
            connection, table.name, snapshot_id, "23514",
            estimate_kind="bounds", value=None, lower_bound=0.9, upper_bound=0.5,
        )
        _rejected(
            connection, table.name, snapshot_id, "23514",
            estimate_kind="bounds", value=None, lower_bound=0.0, upper_bound=1.0,
        )
        _rejected(
            connection, table.name, snapshot_id, "23502", estimate_kind=None,
        )
        _rejected(connection, table.name, snapshot_id, "23514", filters={})
        _rejected(connection, table.name, snapshot_id, "23514", archived=True)
        _rejected(
            connection,
            table.name,
            snapshot_id,
            "23514",
            metric_id="point.played_count",
            numerator=3,
            value=3,
        )
        changed_record = MetricRecord.from_record(_row(connection, table, snapshot_id))
        changed_record.source_ids.clear()
        with pytest.raises(ValueError, match="Missing source_ids"):
            insert_metric_snapshot(
                connection,
                owner_team_id=team,
                match_context_id=match,
                record=changed_record,
            )
        assert connection.scalars(select(table.c.id)).all() == [snapshot_id]

    with Session(migrated_db) as session:
        snapshot = session.get(MetricSnapshot, snapshot_id)
        assert snapshot is not None
        snapshot.source_ids = {}
        with pytest.raises(ValueError, match="Missing source_ids"):
            session.flush()
        session.rollback()

        invalid = good_record.to_record()
        invalid.update(metric_id="point.played_count", definition_version="2", numerator=3, value=3)
        session.add(
            MetricSnapshot(owner_team_id=team, match_context_id=match, **invalid)
        )
        with pytest.raises(ValueError, match="Exact count"):
            session.flush()
        session.rollback()

    with migrated_db.begin() as connection:
        assert connection.scalars(select(table.c.id)).all() == [snapshot_id]
        # Insert malformed evidence through Core to exercise the defensive read path.
        point = graph["points"]
        connection.execute(
            table.update()
            .where(table.c.id == snapshot_id)
            .values(
                source_ids={
                    "numerator_point_ids": [point],
                    "denominator_point_ids": [point, point],
                }
            )
        )

    destination = tmp_path / "invalid-export"
    for args in (
        ["query", "metric_snapshots"],
        ["query", "metric_snapshots", "--format", "csv"],
        ["export", "--match-context", str(match)],
        [
            "export",
            "--match-context",
            str(match),
            "--format",
            "csv",
            "--output-dir",
            str(destination),
        ],
    ):
        assert main(args) == 1
        output = capsys.readouterr()
        assert output.out == ""
        assert f"Invalid metric_snapshots row {snapshot_id}" in output.err
        assert "must contain unique IDs" in output.err
    assert not destination.exists()
