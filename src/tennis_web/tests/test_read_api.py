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
    ShotGeometryFeature,
    Team,
    TeamPairAssignment,
)
from src.tennis_scene.analytics.db.statistics import generate_statistics
from src.tennis_scene.analytics.geometry import BIN_VERSION, DEFINITION_VERSION
from src.tennis_scene.analytics.geometry_v4 import geometry_provenance
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSION,
    MAPPING_VERSION,
    pair_key,
)
from src.tennis_scene.analytics.profiles import resolve_profile
from src.tennis_web.backend.app import create_app, read_engine
from tests.integration.tennis_scene.analytics.conftest import postgres_db as postgres_db
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture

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


def test_read_api_uses_saved_generation_and_resolves_ends(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["db", "upgrade"]) == 0
    capsys.readouterr()
    with Session(postgres_db) as session, session.begin():
        org = Organization(slug="web-fixture", name="Web Fixture")
        session.add(org)
        session.flush()
        team = Team(organization_id=org.id, slug="test", name="Test")
        session.add(team)
        session.flush()
        owner = team.id
    fixture = make_ingest_fixture(tmp_path)
    assert main(["ingest", *fixture.cli_args(), "--owner-team", str(owner)]) == 0
    match_id = json.loads(capsys.readouterr().out)["match_context_id"]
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
        assert detail["coverage"]["pointsWithConfirmedWinner"] == 3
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
        assert detail["pointEndings"]["excludedPoints"] == 1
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
    assert len(by_id) == len(detail["metrics"]) == len(report["metric_snapshots"])
    for snapshot in report["metric_snapshots"]:
        cell = by_id[str(snapshot["id"])]
        evidence = cell["evidence"]
        assert (cell["metricId"], evidence["subjectType"], evidence["subjectId"]) == (
            snapshot["metric_id"],
            snapshot["subject_type"],
            snapshot["subject_id"],
        )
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
