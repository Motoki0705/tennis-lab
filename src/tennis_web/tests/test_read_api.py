from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from psycopg.errors import ReadOnlySqlTransaction
from sqlalchemy import Engine, select, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db.geometry import save_court_net_profile
from src.tennis_scene.analytics.db.models import (
    BallEvent,
    Clip,
    FlightArc,
    MetricSnapshot,
    Organization,
    PlayerIdentityMap,
    Point,
    ShotGeometryFeature,
    Team,
    TeamPairAssignment,
)
from src.tennis_scene.analytics.db.statistics import (
    generate_statistics,
    statistics_evidence,
)
from src.tennis_scene.analytics.geometry import BIN_VERSION, DEFINITION_VERSION
from src.tennis_scene.analytics.geometry_v4 import geometry_provenance
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSION,
    MAPPING_VERSION,
    pair_key,
)
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.profiles import resolve_profile
from src.tennis_web.backend.app import create_app, read_engine
from tests.integration.tennis_scene.analytics.conftest import postgres_db as postgres_db
from tests.integration.tennis_scene.analytics.test_auto_postgres import (
    _call as _analytics_cli,
)
from tests.integration.tennis_scene.analytics.test_auto_postgres import (
    _observations as _auto_observations,
)
from tests.integration.tennis_scene.analytics.test_auto_postgres import (
    _owner as _auto_owner,
)
from tests.support.tennis_scene.analytics_ingest import (
    IngestFixture,
    make_ingest_fixture,
)

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


def _persist_observations(db: Engine, owner: int, manifest: str) -> dict[str, int]:
    """Give three derived shots measured positions. One has an unresolved end."""
    by_event = {
        "e004": (-1, -7.0, 6.0),
        "e090": (1, 7.0, -6.0),
        "e206": (None, -7.0, 6.0),
    }
    with Session(db) as session, session.begin():
        profile = save_court_net_profile(
            session.connection(),
            owner,
            resolve_profile(dataset_id="meiji_4cam", sport_type="soft_tennis"),
        )
        result = {}
        for source_id, (end, contact_y, bounce_y) in by_event.items():
            event, clip = session.execute(
                select(BallEvent, Clip)
                .join(Clip, Clip.id == BallEvent.clip_id)
                .where(BallEvent.source_event_id == source_id)
            ).one()
            common = {"owner_team_id": owner, "clip_id": clip.id}
            if end is not None:
                maps = [
                    PlayerIdentityMap(
                        **common,
                        local_player_id=index,
                        global_player_id=player,
                        start_frame=0,
                        end_frame=clip.num_frames,
                        mapping_version=MAPPING_VERSION,
                        resolution_status="resolved",
                        evidence_json={"source": "annotation"},
                    )
                    for index, player in enumerate(("test-a1", "test-a2"))
                ]
                session.add_all(maps)
                session.flush()
                session.add(
                    TeamPairAssignment(
                        **common,
                        pair_key=pair_key(("test-a1", "test-a2")),
                        scoring_team="A",
                        court_side=end,
                        start_frame=0,
                        end_frame=clip.num_frames,
                        first_identity_map_id=maps[0].id,
                        second_identity_map_id=maps[1].id,
                        assignment_version=ASSIGNMENT_VERSION,
                        resolution_status="resolved",
                        evidence_json={
                            "source": "annotation",
                            "identity_scope": "fixture",
                        },
                    )
                )
            source = geometry_provenance(vars(clip), manifest)
            arc = FlightArc(
                **common,
                point_id=event.point_id,
                arc_index=0,
                shot_event_id=event.id,
                start_event_id=event.id,
                start_frame=event.frame,
                end_frame=event.frame + 3,
                valid_frame_count=4,
                total_frame_count=4,
                source_kind="observed",
                quality_json=source,
            )
            session.add(arc)
            session.flush()
            session.add(
                ShotGeometryFeature(
                    **common,
                    ball_event_id=event.id,
                    flight_arc_id=arc.id,
                    profile_id=profile,
                    definition_version=DEFINITION_VERSION,
                    bin_version=BIN_VERSION,
                    contact_frame=event.frame,
                    contact_time_s=event.time_s,
                    contact_x_m=2.0,
                    contact_y_m=contact_y,
                    contact_height_m=1.0,
                    first_bounce_frame=event.frame + 3,
                    first_bounce_time_s=(event.frame + 3) / clip.fps,
                    first_bounce_x_m=-3.0,
                    first_bounce_y_m=bounce_y,
                    first_bounce_z_m=0.03,
                    landing_source_kind="observed",
                    landing_result="in",
                    quality_json=source,
                )
            )
            result[source_id] = event.id
        return result


def _ingest_match(
    db: Engine,
    fixture: IngestFixture,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, int]:
    assert main(["db", "upgrade"]) == 0
    capsys.readouterr()
    with Session(db) as session, session.begin():
        org = Organization(slug="web-fixture", name="Web Fixture")
        session.add(org)
        session.flush()
        team = Team(organization_id=org.id, slug="test", name="Test")
        session.add(team)
        session.flush()
        owner = team.id
    assert main(["ingest", *fixture.cli_args(), "--owner-team", str(owner)]) == 0
    match_id: int = json.loads(capsys.readouterr().out)["match_context_id"]
    return owner, match_id


def test_read_api_uses_saved_generation_and_resolves_ends(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = make_ingest_fixture(
        tmp_path, duplicate="ambiguous", duplicate_split="test"
    )
    owner, match_id = _ingest_match(postgres_db, fixture, capsys)
    with Session(postgres_db) as session, session.begin():
        duplicate = session.scalars(
            select(Point)
            .join(Clip, Clip.id == Point.clip_id)
            .where(Clip.clip_id == "video_000/clip_010")
        ).one()
        assert duplicate.match_point_key is None
        assert (duplicate.score_status, duplicate.winner_team) == ("confirmed", "A")
        # The ambiguous fixture leaves the V4 events probable. Supply a reviewed
        # local cause to isolate the unresolved cross-clip identity.
        duplicate.terminal_cause = "net_error"
        duplicate.terminal_cause_source = "manual_confirmed"
    shots = _persist_observations(postgres_db, owner, fixture.manifest_sha256)
    report = generate_statistics(
        postgres_db,
        match_context_id=match_id,
        owner_team_id=owner,
        manifest_sha256=fixture.manifest_sha256,
    )

    with TestClient(create_app(postgres_db.url)) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        route = f"/v0/matches/m-{match_id}"
        response = client.get(route)
        assert response.status_code == 200, response.text
        detail = response.json()
        assert client.get("/v0/matches").json() == [
            {
                key: value
                for key, value in detail.items()
                if key
                not in {
                    "metricDefinitions",
                    "metrics",
                    "insights",
                    "games",
                    "pointEndings",
                    "points",
                }
            }
        ]
        assert client.get("/v0/matches/m-9999").status_code == 404
        assert client.get("/v0/matches/demo-001").status_code == 404
        assert detail["source"]["generation"] == report["generation"]
        assert detail["metricsStatus"] == "current"
        assert detail["coverage"]["pointsWithConfirmedWinner"] == 4
        assert detail["points"][0]["scoreBefore"] == {
            "games": {"A": 0, "B": 0},
            "points": {"A": 0, "B": 0},
        }
        assert detail["games"][0]["index"] == 0
        assert detail["sides"][0]["labelIsPlaceholder"] is True
        assert [player["id"] for player in detail["sides"][0]["players"]] == [
            "test-a1",
            "test-a2",
        ]
        assert all(player["nameIsPlaceholder"] for player in detail["players"])
        assert all(not point["media"]["videoAvailable"] for point in detail["points"])
        assert detail["insights"] == []
        duplicate_detail = next(
            point
            for point in detail["points"]
            if point["media"]["clipId"] == "video_000/clip_010"
        )
        assert duplicate_detail["winner"] == {"side": "A", "status": "confirmed", "source": "projects_json"}
        assert duplicate_detail["terminalCause"] == "net_error"
        assert detail["pointEndings"]["excludedPoints"] == 2
        by_cause = {
            row["cause"]: row["lost"] for row in detail["pointEndings"]["causes"]
        }
        assert by_cause["net_error"] == {"A": 0, "B": 1}
        assert by_cause["double_fault"] == {"A": 1, "B": 0}

        by_id = {
            shot["id"]: shot for point in detail["points"] for shot in point["shots"]
        }
        before, after, unresolved = (
            by_id[f"s-{shots[key]}"] for key in ("e004", "e090", "e206")
        )
        assert before["contact"] == {"x": 2.0, "y": -7.0, "heightM": 1.0}
        assert after["contact"] == {"x": -2.0, "y": -7.0, "heightM": 1.0}
        assert (
            before["landing"]["x"],
            before["landing"]["y"],
            before["landing"]["source"],
        ) == (-3.0, 6.0, "observed")
        assert (after["landing"]["x"], after["landing"]["y"]) == (3.0, 6.0)
        assert unresolved["contact"] is None and unresolved["landing"] is None
        assert before["courtEndSource"] == after["courtEndSource"] == "pair_assignment"
        assert unresolved["courtEndSource"] is None
        assert (
            unresolved["contactMissingReason"]
            == unresolved["landingMissingReason"]
            == "team_end_unresolved"
        )

        _assert_saved_metrics(detail, report)
        with postgres_db.begin() as writable:
            writable.execute(
                update(MetricSnapshot).values(
                    definition_version="unknown-fixture-version"
                )
            )
        response = client.get(route)
        assert response.status_code == 500
        assert response.json() == {"detail": "Invalid persisted analytics"}


def _assert_saved_metrics(detail: dict[str, Any], report: dict[str, Any]) -> None:
    by_id = {cell["evidence"]["snapshotId"]: cell for cell in detail["metrics"]}
    definitions = {
        definition["id"]: definition for definition in detail["metricDefinitions"]
    }
    assert len(by_id) == len(detail["metrics"]) == len(report["metric_snapshots"])
    assert len(
        {(cell["metricId"], cell["side"], cell["condition"]) for cell in by_id.values()}
    ) == len(by_id)
    assert definitions["rally.contact_count"]["scope"] == "match"
    assert definitions["point.terminal_cause_count"]["scope"] == "side"
    assert definitions["point.terminal_cause_count:match"]["scope"] == "match"
    causes = {
        json.loads(cell["condition"])["filters"]["terminal_cause"]
        for cell in by_id.values()
        if cell["metricId"] == "point.terminal_cause_count" and cell["side"] == "A"
    }
    assert {"net_error", "double_fault"} <= causes
    for snapshot in report["metric_snapshots"]:
        cell = by_id[str(snapshot["id"])]
        evidence = cell["evidence"]
        assert cell["metricId"].removesuffix(":match") == snapshot["metric_id"]
        assert (evidence["subjectType"], evidence["subjectId"]) == (
            snapshot["subject_type"],
            snapshot["subject_id"],
        )
        if snapshot["subject_type"] == "team":
            assert (definitions[cell["metricId"]]["scope"], cell["side"]) == (
                "side",
                snapshot["subject_id"],
            )
            if snapshot["metric_id"] == "point.win_rate":
                assert cell["condition"] is None
        else:
            assert (definitions[cell["metricId"]]["scope"], cell["side"]) == (
                "match",
                None,
            )
            assert json.loads(cell["condition"])["subject"] == [
                snapshot["subject_type"],
                snapshot["subject_id"],
            ]
        assert (evidence["numerator"], evidence["denominator"]) == (
            snapshot["numerator"],
            snapshot["denominator"],
        )
        value = cell["value"]
        assert value.get("value") == snapshot["value"]
        assert (value.get("low"), value.get("high")) == (
            snapshot["lower_bound"],
            snapshot["upper_bound"],
        )


@pytest.mark.parametrize("mode", ("gt", "hybrid"))
def test_read_api_rejects_a_saved_generation_after_geometry_changes(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    fixture = make_ingest_fixture(tmp_path)
    owner, match_id = _ingest_match(postgres_db, fixture, capsys)
    shots = _persist_observations(postgres_db, owner, fixture.manifest_sha256)
    generation = generate_statistics(
        postgres_db,
        match_context_id=match_id,
        owner_team_id=owner,
        manifest_sha256=fixture.manifest_sha256,
        mode=mode,
        input_sources=dict(InputPolicy.for_mode("gt").sources)
        if mode == "hybrid"
        else None,
    )
    snapshot_id = generation["metric_snapshots"][0]["id"]
    route = f"/v0/matches/m-{match_id}"
    with TestClient(create_app(postgres_db.url)) as client:
        assert client.get(route).json()["metricsStatus"] == "current"
        with postgres_db.begin() as connection:
            assert statistics_evidence(
                connection, owner_team_id=owner, snapshot_id=snapshot_id
            )
            connection.execute(
                update(ShotGeometryFeature)
                .where(ShotGeometryFeature.ball_event_id == shots["e004"])
                .values(contact_x_m=3.0)
            )
        _assert_stale_generation(postgres_db, client, route, owner, snapshot_id)


def test_read_api_rejects_stale_auto_generation(
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _analytics_cli(capsys, "db", "upgrade")
    owner = _auto_owner(postgres_db)
    root, pin, _, links, links_pin, settings = _auto_observations(tmp_path)
    receipt = _analytics_cli(
        capsys,
        "ingest",
        "--mode",
        "auto",
        "--owner-team",
        owner,
        "--release-root",
        str(root),
        "--manifest-sha256",
        pin,
        "--match-settings",
        str(settings),
        "--auto-identity-dir",
        str(links),
        "--identity-links-sha256",
        links_pin,
        "--clip-boundaries",
        "observed",
    )
    generation = generate_statistics(
        postgres_db,
        match_context_id=receipt["match_context_id"],
        owner_team_id=int(owner),
        manifest_sha256=pin,
        identity_manifest_sha256=pin,
        mode="auto",
    )
    route = f"/v0/matches/m-{receipt['match_context_id']}"
    snapshot_id = generation["metric_snapshots"][0]["id"]
    with TestClient(create_app(postgres_db.url)) as client:
        assert client.get(route).json()["metricsStatus"] == "current"
        with Session(postgres_db) as session, session.begin():
            clip = session.scalars(select(Clip)).one()
            clip.metadata_json = {**clip.metadata_json, "review_state": "updated"}
        _assert_stale_generation(postgres_db, client, route, int(owner), snapshot_id)


def _assert_stale_generation(
    db: Engine,
    client: TestClient,
    route: str,
    owner: int,
    snapshot_id: int,
) -> None:
    with (
        db.connect() as connection,
        pytest.raises(ValueError, match="does not match the current input rows"),
    ):
        statistics_evidence(connection, owner_team_id=owner, snapshot_id=snapshot_id)
    response = client.get(route)
    assert response.status_code == 409
    assert response.json() == {"detail": "metrics_stale"}
    [summary] = client.get("/v0/matches").raise_for_status().json()
    assert summary["metricsStatus"] == "stale"


def test_read_engine_rejects_writes_even_with_a_writable_login(
    postgres_db: Engine,
) -> None:
    with postgres_db.begin() as connection:
        connection.execute(text("CREATE TABLE write_probe (id integer)"))
    engine = read_engine(postgres_db.url)
    try:
        with engine.connect() as connection:
            assert connection.scalar(text("SHOW transaction_read_only")) == "on"
            with pytest.raises(DBAPIError) as exc:
                connection.execute(text("INSERT INTO write_probe VALUES (1)"))
            assert isinstance(exc.value.orig, ReadOnlySqlTransaction)
    finally:
        engine.dispose()
    with postgres_db.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM write_probe")) == 0
