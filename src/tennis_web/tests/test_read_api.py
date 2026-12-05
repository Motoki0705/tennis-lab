from __future__ import annotations

import json
import time
from base64 import urlsafe_b64encode
from collections.abc import Iterator
from contextlib import contextmanager
from hmac import digest
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from psycopg.errors import ReadOnlySqlTransaction
from sqlalchemy import Engine, inspect, select, text, update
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
from src.tennis_web.backend.admin import main as web_admin
from src.tennis_web.backend.app import create_app, read_engine
from tests.integration.tennis_scene.analytics.conftest import postgres_db as postgres_db
from tests.support.tennis_scene.analytics_ingest import (
    IngestFixture,
    make_ingest_fixture,
)

pytestmark = [pytest.mark.integration, pytest.mark.postgres]
_SECRET = "example integration-test signing key"
_GOOGLE = "tennis-web-google"
_API = "tennis-web-api"
_EMAIL = "player@example.test"
_SCOPE = "fixture/match"


def _token(subject: str, audience: str = _API, *, issued_delta: int = 0) -> str:
    now = int(time.time()) + issued_delta
    claims: dict[str, object] = {
        "aud": audience,
        "sub": subject,
        "iat": now,
        "exp": now + 60,
    }
    if audience == _GOOGLE:
        claims.update(email=_EMAIL, name="Fixture Player")
    encoded = urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=")
    message = b"v1." + encoded
    signature = urlsafe_b64encode(digest(_SECRET.encode(), message, "sha256")).rstrip(
        b"="
    )
    return (message + b"." + signature).decode()


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@contextmanager
def _web_client(postgres_db: Engine) -> Iterator[tuple[TestClient, str]]:
    schema = f"tennis_web_test_{uuid4().hex}"
    assert web_admin(["db", "upgrade"], url=postgres_db.url, schema=schema) == 0
    try:
        with TestClient(
            create_app(
                postgres_db.url,
                request_url=postgres_db.url,
                token_secret=_SECRET,
                web_schema=schema,
            )
        ) as client:
            yield client, schema
    finally:
        assert web_admin(["db", "downgrade"], url=postgres_db.url, schema=schema) == 0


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
                .where(
                    BallEvent.owner_team_id == owner,
                    BallEvent.source_event_id == source_id,
                )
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
                        evidence_json={
                            "source": "annotation",
                            "identity_scope": _SCOPE,
                        },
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
                            "identity_scope": _SCOPE,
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


def _match_fixture(
    db: Engine,
    fixture: IngestFixture,
    capsys: pytest.CaptureFixture[str],
    team_slug: str,
) -> tuple[int, int, dict[str, Any], dict[str, int]]:
    with Session(db) as session, session.begin():
        org = Organization(slug=team_slug, name=team_slug)
        session.add(org)
        session.flush()
        team = Team(organization_id=org.id, slug=team_slug, name=team_slug)
        session.add(team)
        session.flush()
        owner = team.id
    assert main(["ingest", *fixture.cli_args(), "--owner-team", str(owner)]) == 0
    match_id = json.loads(capsys.readouterr().out)["match_context_id"]
    shots = _persist_observations(db, owner, fixture.manifest_sha256)
    report = generate_statistics(
        db,
        match_context_id=match_id,
        owner_team_id=owner,
        manifest_sha256=fixture.manifest_sha256,
    )
    return owner, match_id, report, shots


def test_read_api_uses_saved_generation_and_resolves_ends(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["db", "upgrade"]) == 0
    capsys.readouterr()
    _, match_id, report, shots = _match_fixture(
        postgres_db, make_ingest_fixture(tmp_path), capsys, "web-fixture"
    )

    with _web_client(postgres_db) as (client, schema):
        assert client.get("/healthz").json() == {"status": "ok"}
        account = client.post(
            "/v0/account/requests", headers=_headers(_token("projection", _GOOGLE))
        ).json()
        for admin_command in (
            ["approve", account["id"], "--by", "test-operator"],
            ["grant-match", account["id"], str(match_id)],
        ):
            assert web_admin(admin_command, url=postgres_db.url, schema=schema) == 0
        client.headers.update(_headers(_token(account["id"])))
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


def test_web_migration_rolls_back_independently(
    postgres_db: Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["db", "upgrade"]) == 0
    capsys.readouterr()
    with postgres_db.begin() as connection:
        analytics_revision = connection.scalar(
            text("SELECT version_num FROM alembic_version")
        )
        connection.execute(
            text(
                "INSERT INTO organizations (slug, name) VALUES ('web-migration-test', 'Unchanged')"
            )
        )
    with _web_client(postgres_db) as (_, schema):
        assert web_admin(["db", "upgrade"], url=postgres_db.url, schema=schema) == 0
        with postgres_db.connect() as connection:
            assert (
                connection.scalar(
                    text(f"SELECT version_num FROM {schema}.alembic_version")
                )
                == "0001_web_access"
            )
            assert set(inspect(connection).get_table_names(schema=schema)) == {
                "accounts",
                "access_requests",
                "account_players",
                "match_grants",
                "media_consents",
                "alembic_version",
            }
            assert (
                connection.scalar(text("SELECT version_num FROM alembic_version"))
                == analytics_revision
            )
    with postgres_db.connect() as connection:
        assert not inspect(connection).has_schema(schema)
        assert analytics_revision is not None
        assert (
            connection.scalar(text("SELECT version_num FROM alembic_version"))
            == analytics_revision
        )
        assert (
            connection.scalar(
                text("SELECT name FROM organizations WHERE slug = 'web-migration-test'")
            )
            == "Unchanged"
        )


def test_invitation_and_scoped_point_and_media_access(
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["db", "upgrade"]) == 0
    capsys.readouterr()
    fixture = make_ingest_fixture(tmp_path)
    owner, match, _, _ = _match_fixture(postgres_db, fixture, capsys, "web-first")
    _, foreign, _, _ = _match_fixture(postgres_db, fixture, capsys, "web-second")
    route = f"/v0/matches/m-{match}"
    foreign_route = f"/v0/matches/m-{foreign}"
    missing_route = "/v0/matches/m-999999"
    requests = "/v0/account/requests"
    with _web_client(postgres_db) as (client, schema):
        assert client.get("/v0/matches").status_code == 401
        assert client.get(f"{route}/points/p-1/media").status_code == 401
        assert (
            client.post(
                requests, json={"sub": "unverified", "email": _EMAIL}
            ).status_code
            == 401
        )
        google = _headers(_token("requested-player", _GOOGLE))
        assert client.get("/v0/account", headers=google).status_code == 404
        response = client.post(requests, headers=google)
        assert response.status_code == 200, response.text
        account = response.json()
        assert account == {"id": account["id"], "status": "pending", "role": "player"}
        assert client.post(requests, headers=google).json() == account
        assert (
            client.get(
                "/v0/account", headers=_headers(_token("different-sub", _GOOGLE))
            ).status_code
            == 404
        )
        account_id = account["id"]
        server = _token(account_id)
        tampered = server[:-1] + ("A" if server[-1] != "A" else "B")
        assert client.get(route, headers=_headers(tampered)).status_code == 401
        assert (
            client.get(
                route, headers=_headers(_token(account_id, issued_delta=-60))
            ).status_code
            == 401
        )
        assert client.get(route, headers=google).status_code == 401
        assert client.post(requests, headers=_headers(server)).status_code == 401
        client.headers.update(_headers(server))
        assert client.get("/v0/matches").status_code == 403
        assert client.get(route).status_code == 403

        def admin(*arguments: str) -> None:
            assert web_admin(list(arguments), url=postgres_db.url, schema=schema) == 0

        admin("players", str(match))
        assert {
            row["identity_scope"] for row in json.loads(capsys.readouterr().out)
        } == {_SCOPE}
        admin("link-player", account_id, str(owner), _SCOPE, "test-a1")
        admin("approve", account_id, "--role", "admin", "--by", "test-approver")
        admin(
            "media-consent", account_id, str(foreign), "grant", "--by", "test-approver"
        )
        assert client.get("/v0/account", headers=google).json()["status"] == "approved"
        assert [row["id"] for row in client.get("/v0/matches").json()] == [f"m-{match}"]
        denied = client.get(foreign_route)
        assert (
            denied.status_code == 404
            and denied.json() == client.get(missing_route).json()
        )
        assert client.get(f"{foreign_route}/points/p-1/media").status_code == 404

        with postgres_db.begin() as connection:
            connection.execute(
                update(PlayerIdentityMap)
                .where(
                    PlayerIdentityMap.owner_team_id == owner,
                    PlayerIdentityMap.global_player_id == "test-a1",
                )
                .values(
                    evidence_json={
                        "source": "annotation",
                        "identity_scope": "different/match",
                    }
                )
            )
        assert client.get("/v0/matches").json() == []
        with postgres_db.begin() as connection:
            connection.execute(
                update(PlayerIdentityMap)
                .where(
                    PlayerIdentityMap.owner_team_id == owner,
                    PlayerIdentityMap.global_player_id == "test-a1",
                )
                .values(
                    evidence_json={"source": "annotation", "identity_scope": _SCOPE}
                )
            )
        response = client.get(route)
        assert response.status_code == 200, response.text
        assert response.headers["Cache-Control"] == "private, no-store"
        point = response.json()["points"][0]
        point_route = f"{route}/points/{point['id']}"
        assert client.get(point_route).json() == point
        assert point["media"] == {"videoAvailable": False, "clipId": None}
        assert client.get(f"{point_route}/media").status_code == 404
        admin("media-consent", account_id, str(match), "grant", "--by", "test-approver")
        media = client.get(f"{point_route}/media")
        assert media.status_code == 200 and media.json()["clipId"]
        assert client.get(point_route).json()["media"] == media.json()
        admin(
            "media-consent", account_id, str(match), "withdraw", "--by", "test-approver"
        )
        assert client.get(f"{point_route}/media").status_code == 404
        assert client.get(point_route).json()["media"]["clipId"] is None

        admin("grant-match", account_id, str(foreign))
        assert [row["id"] for row in client.get("/v0/matches").json()] == [
            f"m-{match}",
            f"m-{foreign}",
        ]
        foreign_point = client.get(foreign_route).json()["points"][0]["id"]
        assert (
            client.get(f"{foreign_route}/points/{foreign_point}/media").status_code
            == 200
        )
        assert client.get(f"{route}/points/{foreign_point}").status_code == 404
        assert client.get(f"{route}/points/{foreign_point}/media").status_code == 404

        admin("stop", account_id, "--by", "test-stopper")
        assert client.get("/v0/matches").status_code == 403
        assert (
            client.get(f"{foreign_route}/points/{foreign_point}/media").status_code
            == 403
        )
        assert client.post(requests, headers=google).json()["status"] == "stopped"
        capsys.readouterr()
        admin("requests", "--status", "stopped")
        (audit,) = json.loads(capsys.readouterr().out)
        assert audit["id"] == account_id and audit["email"] == _EMAIL
        assert audit["display_name"] == "Fixture Player"
        assert (
            audit["approved_by"] == "test-approver"
            and audit["stopped_by"] == "test-stopper"
        )
        assert audit["requested_at"] <= audit["approved_at"] <= audit["stopped_at"]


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
