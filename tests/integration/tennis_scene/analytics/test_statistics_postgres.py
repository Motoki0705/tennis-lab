"""Replay statistics from a checked ingest and persisted S3/S4 evidence."""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, select, update
from sqlalchemy.orm import Session

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db.geometry import save_court_net_profile
from src.tennis_scene.analytics.db.models import (
    BallEvent,
    Clip,
    FlightArc,
    MetricSnapshot,
    NetPlaneCrossing,
    Organization,
    PlayerIdentityMap,
    Point,
    ServeAttempt,
    ShotGeometryFeature,
    ShotHitterEstimate,
    Team,
    TeamPairAssignment,
)
from src.tennis_scene.analytics.db.statistics import generate_statistics
from src.tennis_scene.analytics.geometry import BIN_VERSION, DEFINITION_VERSION
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.profiles import resolve_profile
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


def _cli(capsys: pytest.CaptureFixture[str], *args: str) -> str:
    result = main(args)
    capture = capsys.readouterr()
    assert result == 0, capture.err
    output: str = capture.out
    return output


def _owners(db: Engine) -> tuple[int, int]:
    with Session(db) as session, session.begin():
        org = Organization(slug="stats", name="Stats")
        session.add(org)
        session.flush()
        teams = [
            Team(organization_id=org.id, slug=slug, name=slug)
            for slug in ("one", "two")
        ]
        session.add_all(teams)
        session.flush()
        return teams[0].id, teams[1].id


def _persist_fixture_attribution(db: Engine, owner: int) -> int:
    with Session(db) as session, session.begin():
        profile_id = save_court_net_profile(
            session.connection(),
            owner,
            resolve_profile(dataset_id="meiji_4cam", sport_type="soft_tennis"),
        )
        return_id = 0
        for clip in session.scalars(select(Clip).order_by(Clip.id)):
            if clip.clip_name not in ("clip_009", "clip_010"):
                continue
            shots = {
                row.source_event_id: row
                for row in session.scalars(
                    select(BallEvent).where(BallEvent.clip_id == clip.id)
                )
            }
            serve, returned = shots["e004"], shots["e006"]
            assert serve.point_id is not None
            if clip.clip_name == "clip_009":
                return_id = returned.id
            # The two fixture copies carry the same roles and canonical point.
            session.execute(
                update(BallEvent)
                .where(BallEvent.clip_id == clip.id)
                .values(frame_uncertainty=0)
            )
            session.add_all(
                [
                    ServeAttempt(
                        owner_team_id=owner,
                        clip_id=clip.id,
                        point_id=serve.point_id,
                        ball_event_id=shot.id,
                        attempt_index=index,
                        serve_number=1,
                        replay_index=index,
                        result=result,
                        source_kind="manual_confirmed",
                        evidence_json={"designated_receiver_global_id": "B2"},
                    )
                    for index, (shot, result) in enumerate(
                        ((shots["e001"], "let"), (serve, "in"))
                    )
                ]
            )
            for team, side, base, shot in (
                ("A", -1, 10, serve),
                ("B", 1, 20, returned),
            ):
                mappings = [
                    PlayerIdentityMap(
                        owner_team_id=owner,
                        clip_id=clip.id,
                        start_frame=0,
                        end_frame=35,
                        local_player_id=base + index,
                        global_player_id=f"{team}{index}",
                        mapping_version="fixture",
                        resolution_status="resolved",
                    )
                    for index in (1, 2)
                ]
                session.add_all(mappings)
                session.flush()
                session.add(
                    TeamPairAssignment(
                        owner_team_id=owner,
                        clip_id=clip.id,
                        pair_key=f"pair-{team}",
                        scoring_team=team,
                        court_side=side,
                        start_frame=0,
                        end_frame=35,
                        first_identity_map_id=mappings[0].id,
                        second_identity_map_id=mappings[1].id,
                        assignment_version="fixture",
                        resolution_status="resolved",
                    )
                )
                session.add(
                    ShotHitterEstimate(
                        owner_team_id=owner,
                        ball_event_id=shot.id,
                        rule_version=DEFAULT_THRESHOLDS.rule_version,
                        resolution_status="resolved",
                        local_player_index=0,
                        local_player_id=base + 1,
                        selected_landmark="left_wrist",
                    )
                )
            arc = FlightArc(
                owner_team_id=owner,
                clip_id=clip.id,
                point_id=serve.point_id,
                arc_index=0,
                shot_event_id=returned.id,
                start_event_id=returned.id,
                end_event_id=shots["e007"].id,
                start_frame=returned.frame,
                end_frame=shots["e007"].frame,
                valid_frame_count=3,
                total_frame_count=6,
                source_kind="observed",
            )
            session.add(arc)
            session.flush()
            session.add(
                ShotGeometryFeature(
                    owner_team_id=owner,
                    clip_id=clip.id,
                    ball_event_id=returned.id,
                    flight_arc_id=arc.id,
                    profile_id=profile_id,
                    definition_version=DEFINITION_VERSION,
                    bin_version=BIN_VERSION,
                    contact_frame=returned.frame,
                    contact_time_s=returned.time_s,
                    bins_json={"contact_height": "1.0-1.5m"},
                    contact_height_m=1.2,
                    landing_missing_reason="net_stopped",
                )
            )
            session.add(
                NetPlaneCrossing(
                    owner_team_id=owner,
                    clip_id=clip.id,
                    flight_arc_id=arc.id,
                    ball_event_id=returned.id,
                    crossing_index=0,
                    is_primary=True,
                    status="crossed",
                    crossing_in_net_span=False,
                    fractional_frame=23.5,
                    time_s=23.5 / 30,
                    x_m=6,
                    y_m=0,
                    z_center_m=0.8,
                    direction_y=-1,
                    court_net_profile_id=profile_id,
                    profile_source_kind="rule_default",
                    source_kind="observed",
                    used_frames_json=[23, 24],
                )
            )
        assert return_id
        return return_id


def _find(
    report: dict[str, Any], metric_id: str, subject: tuple[str, str], **filters: Any
) -> dict[str, Any]:
    return next(
        row
        for row in report["metric_snapshots"]
        if row["metric_id"] == metric_id
        and (row["subject_type"], row["subject_id"]) == subject
        and row["filters"] == {"generation": report["generation"], **filters}
    )


def test_statistics_cli_replays_counts_and_retraces_source_frames(
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli(capsys, "db", "upgrade")
    owner, other = _owners(postgres_db)
    inputs = make_ingest_fixture(tmp_path, duplicate="shared_serve")
    ids = json.loads(
        _cli(capsys, "ingest", *inputs.cli_args(), "--owner-team", str(owner))
    )
    returned = _persist_fixture_attribution(postgres_db, owner)
    args = [
        "metrics",
        "generate",
        "--owner-team",
        str(owner),
        "--match-context",
        str(ids["match_context_id"]),
        "--manifest-sha256",
        inputs.manifest_sha256,
    ]
    build = partial(
        generate_statistics,
        postgres_db,
        owner_team_id=owner,
        match_context_id=ids["match_context_id"],
        manifest_sha256=inputs.manifest_sha256,
    )
    with ThreadPoolExecutor(max_workers=2) as workers:
        pending = [workers.submit(build) for _ in range(2)]
        assert pending[0].result(timeout=10) == pending[1].result(timeout=10)

    first = _cli(capsys, *args)
    data = json.loads(first)
    assert _cli(capsys, *args) == first
    assert data["clip_count"] == 4
    assert (
        data["availability"]["points.winner_team"]["available"],
        len(data["coverage"]),
    ) == (4, 3)
    score = _find(data, "point.win_rate", ("team", "A"))
    assert (score["numerator"], score["denominator"]) == (1, 3)
    pair = _find(data, "serve.first_in_rate", ("pair", "pair-A"))
    assert (pair["numerator"], pair["denominator"]) == (1, 1)
    receiver = _find(data, "return.in_play_rate", ("player", "B2"))
    assert (receiver["numerator"], receiver["denominator"]) == (0, 1)
    rate = _find(
        data,
        "conditional.shot_error_rate",
        ("player", "B1"),
        bins={"contact_height": "1.0-1.5m"},
        shot_role="return",
    )
    assert rate["source_ids"]["numerator_ball_event_ids"] == [returned]
    assert rate["source_ids"]["denominator_ball_event_ids"] == [returned]
    evidence = ["metrics", "evidence", "--id", str(rate["id"])]
    output = json.loads(_cli(capsys, *evidence, "--owner-team", str(owner)))
    entry = next(
        row["record"]
        for row in output["evidence"]
        if row["group"] == "numerator_ball_event_ids"
    )
    assert entry["event"]["source_event_id"] == "e006"
    assert entry["source"]["clip_frame"] == 21 and entry["source"][
        "global_time_s"
    ] == pytest.approx(10.7)
    assert entry["source"]["cameras"][0]["source_frame"] == 358
    assert entry["clip"]["provenance"]["scene_npz"]["path"].endswith(
        "/adopted/scene.npz"
    )
    assert entry["hitter_estimates"][0]["selected_landmark"] == "left_wrist"
    assert entry["identity_maps"][0]["global_player_id"] == "B1"
    assert entry["geometry"][0]["landing_missing_reason"] == "net_stopped"
    assert entry["net_crossings"][0]["crossing_in_net_span"] is False
    assert entry["net_crossings"][0]["used_frames_json"] == [23, 24]
    point = entry["event"]["point_id"]
    terminal_annotation = next(
        row["event"]["source_event_id"]
        for row in entry["annotation_evidence"]
        if row["event"]["point_id"] == point
    )
    assert terminal_annotation == "e007"

    rows = list(
        csv.DictReader(
            StringIO(
                _cli(capsys, *evidence, "--owner-team", str(owner), "--format", "csv")
            )
        )
    )
    assert [(row["group"], int(row["id"])) for row in rows] == [
        ("snapshot", rate["id"]),
        ("denominator_ball_event_ids", returned),
        ("numerator_ball_event_ids", returned),
    ]
    assert main([*evidence, "--owner-team", str(other)]) == 1
    assert "requested scope" in capsys.readouterr().err
    assert main([*args[:-1], "f" * 64]) == 1
    assert "disagrees" in capsys.readouterr().err

    with postgres_db.begin() as connection:
        connection.execute(
            update(Point).where(Point.id == point).values(note="additional review")
        )
        count = len(connection.execute(select(MetricSnapshot.id)).all())
        assert count == len(data["metric_snapshots"])
    assert main([*evidence, "--owner-team", str(owner)]) == 1
    assert "does not match the current input rows" in capsys.readouterr().err
    regenerated = json.loads(_cli(capsys, *args))
    assert regenerated["generation"] != data["generation"]
    assert _find(regenerated, "point.win_rate", ("team", "A"))["id"] != score["id"]
    _cli(capsys, "db", "check")
